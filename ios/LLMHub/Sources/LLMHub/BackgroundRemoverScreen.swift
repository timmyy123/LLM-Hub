import SwiftUI
import UIKit
import PhotosUI

// MARK: - Engine owner

/// Owns the loaded background remover model off the main thread; every call on it is serialized here.
private actor BackgroundRemoverHost {
    private var engine: LiteRTBackgroundRemover?

    /// Loads the model (closing another one first). Returns whether it runs on the GPU.
    func load(url: URL, modelId: String, useGpu: Bool) throws -> Bool {
        engine = nil
        let remover = try LiteRTBackgroundRemover(modelURL: url, modelId: modelId, useGpu: useGpu)
        engine = remover
        return remover.isGpu
    }

    /// Removes the background with the loaded model, loading it first if a different one (or none) is loaded.
    func remove(url: URL, modelId: String, useGpu: Bool, photo: RGBAImage,
                onLoaded: @Sendable (Bool) -> Void) throws -> (RGBAImage, Bool) {
        let remover: LiteRTBackgroundRemover
        if let current = engine, current.modelId == modelId {
            remover = current
        } else {
            engine = nil
            remover = try LiteRTBackgroundRemover(modelURL: url, modelId: modelId, useGpu: useGpu)
            engine = remover
        }
        onLoaded(remover.isGpu)
        let result = try remover.removeBackground(photo)
        return (result, remover.isGpu)
    }

    func close() { engine = nil }
}

// MARK: - View model

enum BackgroundRemoverStatus: Equatable {
    case idle
    case loading
    case removing
}

/// Background Remover state: the photo, the cut-out, the chosen model and the running removal. The model stays loaded
/// between photos; [release] (screen left) stops a running removal and closes it.
@MainActor
final class BackgroundRemoverViewModel: ObservableObject {
    private static let modelKey = "bg_removal_model_id"
    private static let gpuKey = "bg_removal_use_gpu"

    @Published private(set) var installed: [AIModel] = []
    @Published private(set) var installedChecked = false
    @Published var selectedModelId: String = UserDefaults.standard.string(forKey: BackgroundRemoverViewModel.modelKey) ?? "" {
        didSet {
            guard selectedModelId != oldValue else { return }
            UserDefaults.standard.set(selectedModelId, forKey: Self.modelKey)
            unloadModel()
        }
    }
    @Published var useGpu: Bool = UserDefaults.standard.object(forKey: BackgroundRemoverViewModel.gpuKey) as? Bool ?? true {
        didSet {
            guard useGpu != oldValue else { return }
            UserDefaults.standard.set(useGpu, forKey: Self.gpuKey)
            unloadModel()
        }
    }

    @Published private(set) var photo: RGBAImage?
    @Published private(set) var photoImage: UIImage?
    @Published private(set) var result: RGBAImage?
    @Published private(set) var resultImage: UIImage?
    @Published private(set) var isLoadingPhoto = false
    @Published private(set) var status: BackgroundRemoverStatus = .idle
    @Published private(set) var onCpu = false
    @Published private(set) var isModelLoaded = false
    @Published private(set) var isLoadingModel = false
    @Published var message: String?

    private let host = BackgroundRemoverHost()
    private var job: Task<Void, Never>?
    private var loadedModelId: String?

    var isBusy: Bool { status != .idle }
    var selectedModel: AIModel? { installed.first { $0.id == selectedModelId } }

    func refreshInstalled() {
        installed = ImageToolModels.installed(.backgroundRemoval)
        installedChecked = true
        if !installed.contains(where: { $0.id == selectedModelId }), let first = installed.first {
            selectedModelId = first.id
        }
    }

    func loadModel() {
        guard !isBusy, !isLoadingModel, let model = selectedModel, let url = ImageToolModels.fileURL(for: model) else { return }
        let gpu = useGpu
        isLoadingModel = true
        Task {
            do {
                let onGpu = try await host.load(url: url, modelId: model.id, useGpu: gpu)
                markLoaded(model.id, onGpu: onGpu)
            } catch {
                markUnloaded()
                message = String(format: AppSettings.shared.localized("bg_removal_failed"), error.localizedDescription)
            }
            isLoadingModel = false
        }
    }

    func unloadModel() {
        guard !isBusy else { return }
        markUnloaded()
        Task { await host.close() }
    }

    func loadPhoto(_ item: PhotosPickerItem) {
        guard !isBusy else { return }
        isLoadingPhoto = true
        Task {
            let data = try? await item.loadTransferable(type: Data.self)
            let decoded = await Task.detached(priority: .userInitiated) { data.flatMap { RGBAImage.decode($0) } }.value
            isLoadingPhoto = false
            guard let decoded, let image = decoded.uiImage() else {
                message = AppSettings.shared.localized("bg_removal_open_failed")
                return
            }
            photo = decoded
            photoImage = image
            result = nil
            resultImage = nil
        }
    }

    func removeBackground() {
        guard !isBusy, let source = photo, let model = selectedModel, let url = ImageToolModels.fileURL(for: model) else { return }
        let gpu = useGpu
        let host = host
        status = .loading
        job = Task {
            do {
                let (cutout, onGpu) = try await host.remove(
                    url: url, modelId: model.id, useGpu: gpu, photo: source,
                    onLoaded: { onGpu in
                        Task { @MainActor [weak self] in
                            guard let self, self.status != .idle else { return }
                            self.markLoaded(model.id, onGpu: onGpu)
                            self.status = .removing
                        }
                    }
                )
                try Task.checkCancellation()
                let image = await Task.detached(priority: .userInitiated) { cutout.uiImage() }.value
                onCpu = !onGpu
                result = cutout
                resultImage = image
            } catch is CancellationError {
            } catch {
                message = String(format: AppSettings.shared.localized("bg_removal_failed"), error.localizedDescription)
            }
            status = .idle
        }
    }

    /// Stops a running removal and closes the model once it returns.
    func release() {
        let running = job
        job = nil
        running?.cancel()
        status = .idle
        markUnloaded()
        let host = host
        Task {
            await running?.value
            await host.close()
        }
    }

    /// Saves the cut-out as a PNG, so the transparency is kept.
    func save() {
        guard let result else { return }
        Task {
            let data = await Task.detached(priority: .userInitiated) { result.pngData() }.value
            var saved = false
            if let data { saved = await PhotoLibrarySaver.save(data, type: .png) }
            message = AppSettings.shared.localized(saved ? "bg_removal_saved" : "bg_removal_save_failed")
        }
    }

    private func markLoaded(_ modelId: String, onGpu: Bool) {
        if let loadedModelId { ImageToolModelState.shared.loadedModelIds.remove(loadedModelId) }
        loadedModelId = modelId
        ImageToolModelState.shared.loadedModelIds.insert(modelId)
        isModelLoaded = true
        onCpu = !onGpu
    }

    private func markUnloaded() {
        if let loadedModelId { ImageToolModelState.shared.loadedModelIds.remove(loadedModelId) }
        loadedModelId = nil
        isModelLoaded = false
    }
}

// MARK: - Screen

/// Background Remover: pick a photo, cut out its subject on the device with ormbg, compare with the original, save the
/// PNG with its transparency or share it. Leaving the screen stops a running removal and closes the model.
struct BackgroundRemoverScreen: View {
    let onNavigateBack: () -> Void
    let onNavigateToModels: () -> Void

    @EnvironmentObject var settings: AppSettings
    @StateObject private var vm = BackgroundRemoverViewModel()
    @State private var showSettings = false
    @State private var pickedItem: PhotosPickerItem?
    @State private var showOriginal = false

    var body: some View {
        Group {
            if !vm.installedChecked {
                Color.clear
            } else if vm.installed.isEmpty {
                ImageToolGateView(
                    icon: "person.and.background.dotted",
                    titleKey: "bg_removal_download_model",
                    descriptionKey: "bg_removal_download_model_desc",
                    onDownload: onNavigateToModels
                )
            } else {
                content
            }
        }
        .navigationTitle(settings.localized("feature_bg_removal"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    vm.release()
                    onNavigateBack()
                } label: { Image(systemName: "arrow.left") }
                .accessibilityIdentifier("nav_back_button")
            }
            if !vm.installed.isEmpty {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button { showSettings = true } label: {
                        Image(systemName: "slider.horizontal.3")
                    }
                    .accessibilityLabel(settings.localized("feature_settings_title"))
                    .accessibilityIdentifier("feature_settings_button")
                }
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            ImageToolSettingsSheet(
                models: vm.installed,
                selectedModelId: $vm.selectedModelId,
                useGpu: $vm.useGpu,
                isLoaded: vm.isModelLoaded,
                isLoading: vm.isLoadingModel,
                isBusy: vm.isBusy,
                onLoad: vm.loadModel,
                onUnload: vm.unloadModel
            )
            .environmentObject(settings)
        }
        .onChange(of: pickedItem) { _, item in
            guard let item else { return }
            vm.loadPhoto(item)
            pickedItem = nil
        }
        .onAppear { vm.refreshInstalled() }
        .onDisappear { vm.release() }
        .overlay(alignment: .bottom) { ImageToolToast(message: $vm.message) }
    }

    private var content: some View {
        VStack(spacing: 10) {
            imageCard
                .frame(maxHeight: .infinity)

            if vm.photo != nil {
                HStack {
                    if vm.isBusy && vm.onCpu {
                        Text(settings.localized("bg_removal_cpu_note"))
                            .font(.footnote)
                            .foregroundStyle(.white.opacity(0.7))
                    }
                    Spacer()
                    PhotosPicker(selection: $pickedItem, matching: .images) {
                        Label(settings.localized("bg_removal_change_photo"), systemImage: "photo.on.rectangle")
                            .font(.subheadline)
                    }
                    .foregroundStyle(.white)
                    .disabled(vm.isBusy)
                    .accessibilityIdentifier("bg_removal_change_photo")
                }
            }

            if let result = vm.result {
                HStack(spacing: 12) {
                    Button(action: vm.save) {
                        Label(settings.localized("bg_removal_save"), systemImage: "square.and.arrow.down")
                            .frame(maxWidth: .infinity)
                            .frame(height: 46)
                    }
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                    .disabled(vm.isBusy)
                    .accessibilityIdentifier("bg_removal_save")

                    ShareLink(
                        item: ShareableImage(image: result, png: true),
                        preview: SharePreview(settings.localized("feature_bg_removal"),
                                              image: Image(uiImage: vm.resultImage ?? UIImage()))
                    ) {
                        Label(settings.localized("bg_removal_share"), systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity)
                            .frame(height: 46)
                    }
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                    .disabled(vm.isBusy)
                    .accessibilityIdentifier("bg_removal_share")
                }
            }

            removeButton
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }

    @ViewBuilder
    private var imageCard: some View {
        if let photoImage = vm.photoImage {
            let showsResult = vm.resultImage != nil && !showOriginal
            ZStack {
                if showsResult { CheckerboardBackground() }
                Image(uiImage: showsResult ? (vm.resultImage ?? photoImage) : photoImage)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(alignment: .topLeading) {
                if showOriginal {
                    Text(settings.localized("bg_removal_original"))
                        .font(.caption.bold())
                        .foregroundStyle(.white)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .imageToolGlassCard(cornerRadius: 8)
                        .padding(8)
                }
            }
            .overlay(alignment: .topTrailing) {
                if vm.resultImage != nil && !vm.isBusy {
                    HoldToCompareButton(labelKey: "bg_removal_compare", isPressed: $showOriginal)
                        .padding(8)
                }
            }
            .accessibilityIdentifier("bg_removal_image")
        } else {
            PhotosPicker(selection: $pickedItem, matching: .images) {
                VStack(spacing: 8) {
                    if vm.isLoadingPhoto {
                        ProgressView().tint(.white)
                    } else {
                        Image(systemName: "photo.badge.plus")
                            .font(.system(size: 40))
                        Text(settings.localized("bg_removal_pick_photo"))
                            .font(.subheadline)
                    }
                }
                .foregroundStyle(.white.opacity(0.75))
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(vm.isLoadingPhoto)
            .imageToolGlassCard(cornerRadius: 16)
            .accessibilityIdentifier("bg_removal_pick_photo")
        }
    }

    private var removeButton: some View {
        Button(action: vm.removeBackground) {
            HStack(spacing: 8) {
                switch vm.status {
                case .loading:
                    Text(settings.localized("model_loading"))
                case .removing:
                    ProgressView().tint(.white).scaleEffect(0.85)
                    Text(settings.localized("bg_removal_removing"))
                case .idle:
                    if vm.isLoadingModel {
                        Text(settings.localized("model_loading"))
                    } else {
                        Image(systemName: "person.and.background.dotted")
                        Text(settings.localized("bg_removal_remove"))
                    }
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 50)
        }
        .liquidGlassPrimaryButton(cornerRadius: 12)
        .disabled(vm.photo == nil || vm.isBusy || vm.isLoadingModel)
        .accessibilityIdentifier("bg_removal_remove")
    }
}
