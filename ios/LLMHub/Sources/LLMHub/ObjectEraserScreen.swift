import SwiftUI
import UIKit
import PhotosUI

// MARK: - Engine owner

/// Owns the loaded eraser model off the main thread; every call on it is serialized here.
private actor EraserEngineHost {
    private var engine: LiteRTInpainter?

    /// Loads the model (closing another one first). Returns whether it runs on the GPU.
    func load(url: URL, modelId: String, kind: InpaintKind, useGpu: Bool) throws -> Bool {
        engine = nil
        let inpainter = try LiteRTInpainter(modelURL: url, modelId: modelId, kind: kind, useGpu: useGpu)
        engine = inpainter
        return inpainter.isGpu
    }

    /// Erases with the loaded model, loading it first if a different one (or none) is loaded.
    func erase(url: URL, modelId: String, kind: InpaintKind, useGpu: Bool, photo: RGBAImage, strokes: [BrushStroke],
               onLoaded: @Sendable (Bool) -> Void,
               onProgress: @Sendable (Int, Int, Bool) -> Void) throws -> RGBAImage {
        let inpainter: LiteRTInpainter
        if let current = engine, current.modelId == modelId {
            inpainter = current
        } else {
            engine = nil
            inpainter = try LiteRTInpainter(modelURL: url, modelId: modelId, kind: kind, useGpu: useGpu)
            engine = inpainter
        }
        onLoaded(inpainter.isGpu)
        let mask = LiteRTInpainter.rasterize(strokes, width: photo.width, height: photo.height)
        return try inpainter.inpaint(photo, mask: mask) { done, total in
            onProgress(done, total, inpainter.isGpu)
        }
    }

    func close() { engine = nil }
}

// MARK: - View model

/// What the eraser is doing: loading the model, or erasing region [done] of [total].
enum EraserStatus: Equatable {
    case idle
    case loading
    case erasing(done: Int, total: Int)
}

/**
 * Object Eraser state: the photo, the brush strokes, the chosen model and the running erase. The model stays loaded
 * between erases; [release] (screen left) stops a running erase and closes it. Mirrors Android's ImageInpaintViewModel.
 */
@MainActor
final class ObjectEraserViewModel: ObservableObject {
    static let defaultBrush: CGFloat = 28
    static let minBrush: CGFloat = 8
    static let maxBrush: CGFloat = 80
    private static let modelKey = "object_eraser_model_id"
    private static let gpuKey = "object_eraser_use_gpu"
    private static let brushKey = "object_eraser_brush"

    @Published private(set) var installed: [AIModel] = []
    @Published private(set) var installedChecked = false
    @Published var selectedModelId: String = UserDefaults.standard.string(forKey: ObjectEraserViewModel.modelKey) ?? "" {
        didSet {
            guard selectedModelId != oldValue else { return }
            UserDefaults.standard.set(selectedModelId, forKey: Self.modelKey)
            unloadModel()
        }
    }
    @Published var useGpu: Bool = UserDefaults.standard.object(forKey: ObjectEraserViewModel.gpuKey) as? Bool ?? true {
        didSet {
            guard useGpu != oldValue else { return }
            UserDefaults.standard.set(useGpu, forKey: Self.gpuKey)
            unloadModel()
        }
    }

    /// The photo being edited (the latest erase result) and the photo before the latest erase.
    @Published private(set) var photo: RGBAImage?
    @Published private(set) var photoImage: UIImage?
    @Published private(set) var previousImage: UIImage?
    private var previous: RGBAImage?
    @Published private(set) var isLoadingPhoto = false
    /// True once the current photo has been erased at least once (Save and Share show then).
    @Published private(set) var hasEdits = false

    @Published private(set) var strokes: [BrushStroke] = []
    @Published var brushSize: CGFloat = {
        let saved = UserDefaults.standard.double(forKey: ObjectEraserViewModel.brushKey)
        return saved > 0 ? CGFloat(saved) : ObjectEraserViewModel.defaultBrush
    }() {
        didSet { UserDefaults.standard.set(Double(brushSize), forKey: Self.brushKey) }
    }

    @Published private(set) var status: EraserStatus = .idle
    /// True while the loaded model runs on the CPU (the GPU could not run it), which is much slower.
    @Published private(set) var onCpu = false
    @Published private(set) var isModelLoaded = false
    @Published private(set) var isLoadingModel = false
    @Published var message: String?

    private let host = EraserEngineHost()
    private var job: Task<Void, Never>?
    private var loadedModelId: String?

    var isBusy: Bool { status != .idle }
    var canUndo: Bool { !strokes.isEmpty || previous != nil }
    var selectedModel: AIModel? { installed.first { $0.id == selectedModelId } }

    /// Re-reads which models are downloaded (on appear, e.g. back from the download screen).
    func refreshInstalled() {
        installed = ImageToolModels.installed(.imageInpainting)
        installedChecked = true
        if !installed.contains(where: { $0.id == selectedModelId }), let first = installed.first {
            selectedModelId = first.id
        }
    }

    /// Loads the selected model on the chosen backend (the sheet's Load button).
    func loadModel() {
        guard !isBusy, !isLoadingModel, let model = selectedModel, let url = ImageToolModels.fileURL(for: model) else { return }
        let gpu = useGpu
        isLoadingModel = true
        Task {
            do {
                let onGpu = try await host.load(url: url, modelId: model.id, kind: InpaintKind.of(model), useGpu: gpu)
                markLoaded(model.id, onGpu: onGpu)
            } catch {
                markUnloaded()
                message = String(format: AppSettings.shared.localized("image_inpainting_failed"), error.localizedDescription)
            }
            isLoadingModel = false
        }
    }

    /// Closes the loaded model (the sheet's Unload button, or after a model or backend change).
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
                message = AppSettings.shared.localized("image_inpainting_open_failed")
                return
            }
            photo = decoded
            photoImage = image
            previous = nil
            previousImage = nil
            hasEdits = false
            strokes = []
        }
    }

    func addStroke(_ stroke: BrushStroke) {
        if !isBusy && !stroke.points.isEmpty { strokes.append(stroke) }
    }

    /// Removes the last stroke; with no strokes left, goes back to the photo before the latest erase.
    func undo() {
        guard !isBusy else { return }
        if !strokes.isEmpty {
            strokes.removeLast()
        } else if let previous {
            photo = previous
            photoImage = previousImage
            self.previous = nil
            previousImage = nil
        }
    }

    func clearStrokes() {
        if !isBusy { strokes = [] }
    }

    func erase() {
        guard !isBusy, let source = photo, let sourceImage = photoImage, !strokes.isEmpty,
              let model = selectedModel, let url = ImageToolModels.fileURL(for: model) else { return }
        let painted = strokes
        let gpu = useGpu
        let host = host
        status = .loading
        job = Task {
            do {
                let result = try await host.erase(
                    url: url, modelId: model.id, kind: InpaintKind.of(model), useGpu: gpu, photo: source, strokes: painted,
                    onLoaded: { onGpu in Task { @MainActor [weak self] in self?.markLoaded(model.id, onGpu: onGpu) } },
                    onProgress: { done, total, onGpu in
                        Task { @MainActor [weak self] in
                            guard let self, self.status != .idle else { return }
                            self.status = .erasing(done: done, total: total)
                            self.onCpu = !onGpu
                        }
                    }
                )
                try Task.checkCancellation()
                let image = await Task.detached(priority: .userInitiated) { result.uiImage() }.value
                previous = source
                previousImage = sourceImage
                photo = result
                photoImage = image
                hasEdits = true
                strokes = []
            } catch is CancellationError {
            } catch {
                message = String(format: AppSettings.shared.localized("image_inpainting_failed"), error.localizedDescription)
            }
            status = .idle
        }
    }

    /// Stops a running erase and closes the model once its current pass returns.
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

    func save() {
        guard let photo else { return }
        Task {
            let data = await Task.detached(priority: .userInitiated) { photo.jpegData() }.value
            var saved = false
            if let data { saved = await PhotoLibrarySaver.save(data, type: .jpeg) }
            message = AppSettings.shared.localized(saved ? "image_inpainting_saved" : "image_inpainting_save_failed")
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

/**
 * Object Eraser: pick a photo, paint over what to remove, erase it on the device with MI-GAN (Quick) or LaMa (HD),
 * compare, erase again, save or share. Leaving the screen stops a running erase and closes the model.
 */
struct ObjectEraserScreen: View {
    let onNavigateBack: () -> Void
    let onNavigateToModels: () -> Void

    @EnvironmentObject var settings: AppSettings
    @StateObject private var vm = ObjectEraserViewModel()
    @State private var showSettings = false
    @State private var pickedItem: PhotosPickerItem?
    @State private var showBefore = false

    var body: some View {
        Group {
            if !vm.installedChecked {
                Color.clear
            } else if vm.installed.isEmpty {
                ImageToolGateView(
                    icon: "eraser.fill",
                    titleKey: "image_inpainting_download_model",
                    descriptionKey: "image_inpainting_download_model_desc",
                    onDownload: onNavigateToModels
                )
            } else {
                content
            }
        }
        .navigationTitle(settings.localized("feature_image_inpainting"))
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
            canvasCard
                .frame(maxHeight: .infinity)

            if vm.photo != nil {
                Text(settings.localized(vm.isBusy && vm.onCpu ? "image_inpainting_cpu_note" : "image_inpainting_paint_hint"))
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.7))
                    .frame(maxWidth: .infinity, alignment: .leading)
                brushControls
            }

            if vm.photo != nil && vm.hasEdits {
                HStack(spacing: 12) {
                    Button(action: vm.save) {
                        Label(settings.localized("image_inpainting_save"), systemImage: "square.and.arrow.down")
                            .frame(maxWidth: .infinity)
                            .frame(height: 46)
                    }
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                    .disabled(vm.isBusy)
                    .accessibilityIdentifier("object_eraser_save")

                    if let photo = vm.photo {
                        ShareLink(
                            item: ShareableImage(image: photo, png: false),
                            preview: SharePreview(settings.localized("feature_image_inpainting"),
                                                  image: Image(uiImage: vm.photoImage ?? UIImage()))
                        ) {
                            Label(settings.localized("image_inpainting_share"), systemImage: "square.and.arrow.up")
                                .frame(maxWidth: .infinity)
                                .frame(height: 46)
                        }
                        .liquidGlassPrimaryButton(cornerRadius: 12)
                        .disabled(vm.isBusy)
                        .accessibilityIdentifier("object_eraser_share")
                    }
                }
            }

            eraseButton
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }

    @ViewBuilder
    private var canvasCard: some View {
        ZStack {
            if let image = vm.photoImage {
                let shown = showBefore ? (vm.previousImage ?? image) : image
                PaintCanvas(
                    image: shown,
                    strokes: showBefore ? [] : vm.strokes,
                    brushSize: vm.brushSize,
                    enabled: !vm.isBusy && !showBefore,
                    onStroke: vm.addStroke
                )
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(alignment: .topLeading) {
                    if showBefore {
                        Text(settings.localized("image_inpainting_before"))
                            .font(.caption.bold())
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .imageToolGlassCard(cornerRadius: 8)
                            .padding(8)
                    }
                }
                .overlay(alignment: .topTrailing) {
                    if vm.previousImage != nil && !vm.isBusy {
                        HoldToCompareButton(labelKey: "image_inpainting_compare", isPressed: $showBefore)
                            .padding(8)
                    }
                }
            } else {
                PhotosPicker(selection: $pickedItem, matching: .images) {
                    VStack(spacing: 8) {
                        if vm.isLoadingPhoto {
                            ProgressView().tint(.white)
                        } else {
                            Image(systemName: "photo.badge.plus")
                                .font(.system(size: 40))
                            Text(settings.localized("image_inpainting_pick_photo"))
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
                .accessibilityIdentifier("object_eraser_pick_photo")
            }
        }
    }

    private var brushControls: some View {
        HStack(spacing: 6) {
            Image(systemName: "paintbrush.pointed.fill")
                .foregroundStyle(.white.opacity(0.7))
                .accessibilityLabel(settings.localized("image_inpainting_brush_size"))
            Slider(value: $vm.brushSize, in: ObjectEraserViewModel.minBrush...ObjectEraserViewModel.maxBrush)
                .tint(ApolloPalette.accentStrong)
                .disabled(vm.isBusy)
                .accessibilityLabel(settings.localized("image_inpainting_brush_size"))
            Button(action: vm.undo) {
                Image(systemName: "arrow.uturn.backward").frame(width: 40, height: 40)
            }
            .disabled(vm.isBusy || !vm.canUndo)
            .accessibilityLabel(settings.localized("image_inpainting_undo"))
            Button(action: vm.clearStrokes) {
                Image(systemName: "xmark.circle").frame(width: 40, height: 40)
            }
            .disabled(vm.isBusy || vm.strokes.isEmpty)
            .accessibilityLabel(settings.localized("image_inpainting_clear"))
            PhotosPicker(selection: $pickedItem, matching: .images) {
                Image(systemName: "photo.on.rectangle").frame(width: 40, height: 40)
            }
            .disabled(vm.isBusy)
            .accessibilityLabel(settings.localized("image_inpainting_change_photo"))
        }
        .foregroundStyle(.white)
    }

    private var eraseButton: some View {
        VStack(spacing: 8) {
            if case .erasing(let done, let total) = vm.status, total > 0 {
                ProgressView(value: Double(done), total: Double(total))
                    .tint(ApolloPalette.accentStrong)
            }
            Button(action: vm.erase) {
                HStack(spacing: 8) {
                    switch vm.status {
                    case .loading:
                        Text(settings.localized("model_loading"))
                    case .erasing(let done, let total):
                        ProgressView().tint(.white).scaleEffect(0.85)
                        let all = max(total, 1)
                        Text(String(format: settings.localized("image_inpainting_erasing"), min(done + 1, all), all))
                    case .idle:
                        if vm.isLoadingModel {
                            Text(settings.localized("model_loading"))
                        } else {
                            Image(systemName: "eraser.fill")
                            Text(settings.localized("image_inpainting_erase"))
                        }
                    }
                }
                .frame(maxWidth: .infinity)
                .frame(height: 50)
            }
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .disabled(vm.photo == nil || vm.strokes.isEmpty || vm.isBusy || vm.isLoadingModel)
            .accessibilityIdentifier("object_eraser_erase")
        }
    }
}

// MARK: - Paint canvas

/// The photo with the brush strokes over it, in UIKit for exact touch handling: one finger paints (in photo pixels, so
/// the brush keeps its on-screen size at any zoom); two fingers zoom and pan, and cancel the stroke they interrupt.
private struct PaintCanvas: UIViewRepresentable {
    let image: UIImage
    let strokes: [BrushStroke]
    let brushSize: CGFloat
    let enabled: Bool
    let onStroke: (BrushStroke) -> Void

    func makeUIView(context: Context) -> PaintCanvasView {
        let view = PaintCanvasView()
        view.onStroke = onStroke
        return view
    }

    func updateUIView(_ view: PaintCanvasView, context: Context) {
        view.onStroke = onStroke
        view.brushSize = brushSize
        view.isPaintingEnabled = enabled
        view.setImage(image)
        view.setStrokes(strokes)
    }
}

private final class PaintCanvasView: UIView {
    var onStroke: ((BrushStroke) -> Void)?
    var brushSize: CGFloat = ObjectEraserViewModel.defaultBrush
    var isPaintingEnabled = true

    private let content = UIView()
    private let imageView = UIImageView()
    private let strokesLayer = CALayer()
    private let currentLayer = CAShapeLayer()
    private var imageSize: CGSize = .zero
    private var strokeCount = -1
    private var strokes: [BrushStroke] = []

    private var scale: CGFloat = 1
    private var offset: CGPoint = .zero
    private var activeTouches = Set<UITouch>()
    private var multiTouch = false
    private var current: [CGPoint] = []
    private var currentRadius: CGFloat = 0
    private var lastPinch: (center: CGPoint, distance: CGFloat)?
    private static let strokeColor = UIColor(red: 1, green: 0.23, blue: 0.36, alpha: 1).cgColor

    override init(frame: CGRect) {
        super.init(frame: frame)
        isMultipleTouchEnabled = true
        clipsToBounds = true
        imageView.contentMode = .scaleToFill
        content.addSubview(imageView)
        // Strokes are drawn opaque in their own layer and faded together, so overlaps do not darken.
        strokesLayer.opacity = 0.5
        strokesLayer.allowsGroupOpacity = true
        content.layer.addSublayer(strokesLayer)
        for layer in [currentLayer] {
            layer.strokeColor = Self.strokeColor
            layer.fillColor = nil
            layer.lineCap = .round
            layer.lineJoin = .round
            strokesLayer.addSublayer(layer)
        }
        addSubview(content)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    func setImage(_ image: UIImage) {
        guard imageView.image !== image else { return }
        let newSize = CGSize(width: image.size.width * image.scale, height: image.size.height * image.scale)
        imageView.image = image
        if newSize != imageSize {
            imageSize = newSize
            scale = 1
            offset = .zero
            strokeCount = -1
        }
        setNeedsLayout()
    }

    func setStrokes(_ strokes: [BrushStroke]) {
        guard strokes.count != strokeCount else { return }
        self.strokes = strokes
        strokeCount = strokes.count
        rebuildStrokeLayers()
    }

    // Fit: scale from photo pixels to the (unzoomed) view, and the photo's top-left corner in the view.
    private var fit: (scale: CGFloat, left: CGFloat, top: CGFloat) {
        guard imageSize.width > 0, imageSize.height > 0, bounds.width > 0, bounds.height > 0 else { return (1, 0, 0) }
        let s = min(bounds.width / imageSize.width, bounds.height / imageSize.height)
        return (s, (bounds.width - imageSize.width * s) / 2, (bounds.height - imageSize.height * s) / 2)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        content.transform = .identity
        content.frame = bounds
        let (s, left, top) = fit
        imageView.frame = CGRect(x: left, y: top, width: imageSize.width * s, height: imageSize.height * s)
        strokesLayer.frame = content.bounds
        currentLayer.frame = strokesLayer.bounds
        rebuildStrokeLayers()
        applyTransform()
    }

    private func applyTransform() {
        content.transform = CGAffineTransform(translationX: offset.x, y: offset.y).scaledBy(x: scale, y: scale)
    }

    private func path(_ points: [CGPoint]) -> CGPath {
        let (s, left, top) = fit
        let path = CGMutablePath()
        guard let first = points.first else { return path }
        let p0 = CGPoint(x: left + first.x * s, y: top + first.y * s)
        path.move(to: p0)
        if points.count == 1 {
            path.addLine(to: p0) // a round cap makes a dot
        } else {
            for point in points.dropFirst() { path.addLine(to: CGPoint(x: left + point.x * s, y: top + point.y * s)) }
        }
        return path
    }

    private func rebuildStrokeLayers() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        strokesLayer.sublayers?.filter { $0 !== currentLayer }.forEach { $0.removeFromSuperlayer() }
        let s = fit.scale
        for stroke in strokes {
            let layer = CAShapeLayer()
            layer.frame = strokesLayer.bounds
            layer.strokeColor = Self.strokeColor
            layer.fillColor = nil
            layer.lineCap = .round
            layer.lineJoin = .round
            layer.lineWidth = stroke.radius * 2 * s
            layer.path = path(stroke.points)
            strokesLayer.insertSublayer(layer, below: currentLayer)
        }
        updateCurrentLayer()
        CATransaction.commit()
    }

    private func updateCurrentLayer() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        currentLayer.lineWidth = currentRadius * 2 * fit.scale
        currentLayer.path = current.isEmpty ? nil : path(current)
        CATransaction.commit()
    }

    /// A point in this view to photo pixels, undoing the zoom and pan.
    private func toImage(_ p: CGPoint) -> CGPoint {
        let (s, left, top) = fit
        let cx = bounds.midX, cy = bounds.midY
        let qx = cx + (p.x - cx - offset.x) / scale
        let qy = cy + (p.y - cy - offset.y) / scale
        return CGPoint(x: min(max((qx - left) / s, 0), imageSize.width - 1),
                       y: min(max((qy - top) / s, 0), imageSize.height - 1))
    }

    private func pinchState() -> (center: CGPoint, distance: CGFloat)? {
        let points = activeTouches.prefix(2).map { $0.location(in: self) }
        guard points.count == 2 else { return nil }
        let center = CGPoint(x: (points[0].x + points[1].x) / 2, y: (points[0].y + points[1].y) / 2)
        return (center, hypot(points[0].x - points[1].x, points[0].y - points[1].y))
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        let wasEmpty = activeTouches.isEmpty
        activeTouches.formUnion(touches)
        if activeTouches.count >= 2 {
            if !multiTouch {
                multiTouch = true
                current = []
                updateCurrentLayer()
            }
            lastPinch = pinchState()
        } else if wasEmpty, isPaintingEnabled, let touch = touches.first, imageSize.width > 0 {
            multiTouch = false
            currentRadius = brushSize / 2 / (fit.scale * scale)
            current = [toImage(touch.location(in: self))]
            updateCurrentLayer()
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        if multiTouch {
            guard activeTouches.count >= 2, let now = pinchState(), let last = lastPinch else { return }
            let zoom = last.distance > 0 ? now.distance / last.distance : 1
            let newScale = min(max(scale * zoom, 1), 8)
            let maxX = bounds.width * (newScale - 1) / 2
            let maxY = bounds.height * (newScale - 1) / 2
            offset = CGPoint(x: min(max(offset.x + now.center.x - last.center.x, -maxX), maxX),
                             y: min(max(offset.y + now.center.y - last.center.y, -maxY), maxY))
            scale = newScale
            lastPinch = now
            applyTransform()
        } else if isPaintingEnabled, !current.isEmpty, let touch = touches.first {
            current.append(toImage(touch.location(in: self)))
            updateCurrentLayer()
        }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        finish(touches, cancelled: false)
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        finish(touches, cancelled: true)
    }

    private func finish(_ touches: Set<UITouch>, cancelled: Bool) {
        activeTouches.subtract(touches)
        if activeTouches.count >= 2 { lastPinch = pinchState() } else { lastPinch = nil }
        guard activeTouches.isEmpty else { return }
        if !multiTouch && !cancelled && isPaintingEnabled && !current.isEmpty {
            let stroke = BrushStroke(points: current, radius: currentRadius)
            // The stroke stays drawn as the current one until the new list arrives.
            strokes.append(stroke)
            strokeCount = strokes.count
            current = []
            rebuildStrokeLayers()
            onStroke?(stroke)
        } else {
            current = []
            updateCurrentLayer()
        }
        multiTouch = false
    }
}
