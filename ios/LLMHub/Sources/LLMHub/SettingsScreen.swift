import StoreKit
import SwiftUI
import UIKit

// MARK: - Settings Screen (mirroring Android SettingsScreen.kt)
struct SettingsScreen: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.openURL) var openURL
    @StateObject private var purchases = PurchaseManager.shared

    var onNavigateBack: () -> Void
    var onNavigateToModels: () -> Void
    var onShowPremium: (() -> Void)? = nil
    var onNavigateToStorage: (() -> Void)? = nil

    @State private var showLanguageDialog = false
    @State private var showLaunchFeatureDialog = false
    @State private var showMemoryDialog = false
    @State private var showAbout = false
    @State private var showTerms = false
    @State private var showTTSAlert = false
    @State private var showHfTokenDialog = false
    @State private var isSyncingModels = false
    @State private var syncedModelCount: Int?
    @State private var hasOpenSleep = OpenSleepApp.isInstalled

    private var syncModelsSubtitle: String {
        if isSyncingModels { return settings.localized("sync_models_running") }
        if let syncedModelCount {
            return String(format: settings.localized("sync_models_result"), syncedModelCount)
        }
        return settings.localized("sync_models_desc")
    }

    var body: some View {
        ZStack {
            ApolloLiquidBackground()

            List {
                // MARK: Models Section
                Section {
                    SettingsRow(
                        icon: "square.and.arrow.down.fill",
                        titleKey: "download_models",
                        subtitleKey: "browse_download_models"
                    ) {
                        onNavigateToModels()
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    SettingsRow(
                        icon: "internaldrive.fill",
                        titleKey: "storage_title",
                        subtitleKey: "storage_settings_subtitle"
                    ) {
                        onNavigateToStorage?()
                    }
                    .accessibilityIdentifier("settings_storage")
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    SettingsRow(
                        icon: "arrow.triangle.2.circlepath",
                        titleKey: "sync_models_title",
                        subtitleString: syncModelsSubtitle
                    ) {
                        guard !isSyncingModels else { return }
                        isSyncingModels = true
                        Task {
                            syncedModelCount = await ModelDownloadViewModel.shared.syncWithFiles()
                            isSyncingModels = false
                        }
                    }
                    .disabled(isSyncingModels)
                    .accessibilityIdentifier("settings_sync_models")
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    SettingsRow(
                        icon: "key.fill",
                        titleKey: "hf_token_title",
                        subtitleString: settings.hasCustomHfToken
                            ? settings.localized("hf_token_custom_active")
                            : settings.localized("hf_token_using_default")
                    ) {
                        showHfTokenDialog = true
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)
                } header: {
                    SectionHeader(titleKey: "models", icon: "cpu")
                }

                // MARK: RAG / Embedding Section
                Section {
                    // Embedding model selector
                    EmbeddingModelSelectorRow(onNavigateToModels: onNavigateToModels)
                        .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                        .listRowBackground(Color.clear)

                    // Memory toggle (requires embedding model)
                    SettingsToggleRow(
                        icon: "brain",
                        title: settings.localized("memory"),
                        subtitle: settings.selectedEmbeddingModelId != nil
                            ? settings.localized("memory_description_enabled")
                            : settings.localized("memory_requires_rag"),
                        isOn: Binding(
                            get: { settings.memoryEnabled && settings.selectedEmbeddingModelId != nil },
                            set: { newValue in
                                guard settings.selectedEmbeddingModelId != nil else { return }
                                settings.memoryEnabled = newValue
                            }
                        )
                    )
                    .disabled(settings.selectedEmbeddingModelId == nil)
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    // Memory manager row (only when memory enabled)
                    if settings.memoryEnabled && settings.selectedEmbeddingModelId != nil {
                        SettingsRow(
                            icon: "tray.full",
                            titleKey: "manage_memory",
                            subtitleKey: "manage_memory_subtitle"
                        ) {
                            Task {
                                await RagServiceManager.shared.initialize(modelId: settings.selectedEmbeddingModelId)
                                await MainActor.run {
                                    showMemoryDialog = true
                                }
                            }
                        }
                        .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                        .listRowBackground(Color.clear)
                    }

                    // RAG matching thresholds (memory and documents in chats)
                    if settings.selectedEmbeddingModelId != nil {
                        RagThresholdRow()
                            .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                            .listRowBackground(Color.clear)
                    }
                } header: {
                    SectionHeader(titleKey: "embedding_models", icon: "link.circle")
                }

                // MARK: Appearance Section
                Section {
                    SettingsToggleRow(
                        icon: "speaker.wave.2.fill",
                        title: settings.localized("auto_readout"),
                        subtitle: settings.localized("auto_readout_description"),
                        isOn: $settings.autoReadoutEnabled
                    )
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    SettingsRow(
                        icon: "waveform",
                        titleKey: "text_to_speech_voices",
                        subtitleKey: "text_to_speech_voices_description"
                    ) {
                        openTextToSpeechVoiceSettings()
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    SettingsRow(
                        icon: "globe",
                        titleKey: "language",
                        subtitleString: settings.localized(settings.selectedLanguage.displayNameKey)
                    ) {
                        showLanguageDialog = true
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    SettingsRow(
                        icon: "arrow.up.forward.app.fill",
                        titleKey: "open_at_launch",
                        subtitleKey: purchases.isPremium
                            ? HomeScreen.launchTitleKey(route: settings.launchFeature)
                            : "premium_tap_to_unlock",
                        isLocked: !purchases.isPremium
                    ) {
                        if purchases.isPremium {
                            showLaunchFeatureDialog = true
                        } else {
                            onShowPremium?()
                        }
                    }
                    .accessibilityIdentifier("settings_open_at_launch")
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)
                } header: {
                    SectionHeader(titleKey: "appearance", icon: "paintbrush")
                }

                // MARK: Information Section
                Section {
                    SettingsRow(
                        icon: "info.circle.fill",
                        titleKey: "about",
                        subtitleKey: "app_information_contact"
                    ) { showAbout = true }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    SettingsRow(
                        icon: "doc.text.fill",
                        titleKey: "terms_of_service",
                        subtitleKey: "legal_terms_conditions"
                    ) { showTerms = true }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)
                } header: {
                    SectionHeader(titleKey: "information", icon: "info.circle")
                }

                // MARK: More Apps Section
                if !hasOpenSleep {
                    Section {
                        OpenSleepCard()
                            .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                            .listRowBackground(Color.clear)
                    } header: {
                        SectionHeader(titleKey: "more_apps", icon: "square.grid.2x2")
                    }
                }

                // MARK: Premium Section
                Section {
                    SettingsRow(
                        icon: purchases.isPremium ? "crown.fill" : "crown",
                        titleKey: purchases.isPremium ? "premium_benefits_title" : "premium_go_premium",
                        subtitleKey: purchases.isPremium ? "premium_benefits_subtitle" : "premium_tap_to_unlock"
                    ) {
                        onShowPremium?()
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)
                } header: {
                    SectionHeader(titleKey: "premium_title", icon: "sparkles")
                }

                // MARK: Source Code Section
                Section {
                    SettingsRow(
                        icon: "chevron.left.forwardslash.chevron.right",
                        titleKey: "github_repository",
                        subtitleKey: "view_source_contribute"
                    ) {
                        if let url = URL(string: "https://github.com/timmyy123/LLM-Hub") {
                            openURL(url)
                        }
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)
                } header: {
                    SectionHeader(titleKey: "source_code_section", icon: "curlybraces")
                }
            }
            .listStyle(.insetGrouped)
            .scrollContentBackground(.hidden)
            .apolloTopScrollEdgeFade()
        }
        .navigationTitle(settings.localized("feature_settings_title"))
        // Coming back after installing or deleting OpenSleep.
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in
            hasOpenSleep = OpenSleepApp.isInstalled
        }
        .navigationBarTitleDisplayMode(.large)
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    onNavigateBack()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "chevron.left")
                        Text(settings.localized("back"))
                    }
                }
            }
        }
        // Language Dialog
        .apolloSheet(isPresented: $showLanguageDialog) {
            NavigationStack {
                LanguagePickerSheet()
                    .environmentObject(settings)
            }
        }
        // Open at Launch Dialog
        .apolloSheet(isPresented: $showLaunchFeatureDialog) {
            NavigationStack {
                LaunchFeaturePickerSheet()
                    .environmentObject(settings)
            }
        }
        // Memory Manager Sheet
        .apolloSheet(isPresented: $showMemoryDialog) {
            MemoryManagerSheet(onDismiss: { showMemoryDialog = false })
                .environmentObject(settings)
        }
        .apolloSheet(isPresented: $showAbout) {
            AboutScreen()
                .environmentObject(settings)
        }
        .apolloSheet(isPresented: $showTerms) {
            TermsOfServiceScreen()
                .environmentObject(settings)
        }
        .apolloSheet(isPresented: $showHfTokenDialog) {
            HuggingFaceTokenSheet(onDismiss: { showHfTokenDialog = false })
                .environmentObject(settings)
        }
        .onChange(of: settings.selectedEmbeddingModelId) { _, newId in
            // Initialization and re-embedding handled by EmbeddingModelSelectorRow.
            // This handles external changes (e.g. model deleted from download screen).
            Task {
                if newId == nil {
                    await RagServiceManager.shared.initialize(modelId: nil)
                }
            }
        }
        // TTS Voice Settings guidance alert
        .alert(settings.localized("text_to_speech_voices"), isPresented: $showTTSAlert) {
            Button(settings.localized("ok"), role: .cancel) {}
        } message: {
            Text(settings.localized("tts_voices_nav_hint"))
        }
    }

    private func openTextToSpeechVoiceSettings() {
        // prefs:root=ACCESSIBILITY is blocked by the iOS sandbox for App Store apps.
        // The only reliable deep-link is UIApplication.openSettingsURLString (app's own settings).
        // We guide the user with an alert instead.
        showTTSAlert = true
    }
}

// MARK: - RAG Matching Threshold Row

private struct RagThresholdRow: View {
    @EnvironmentObject var settings: AppSettings
    @State private var values: [RagMatchThreshold.Param: Float] = Dictionary(
        uniqueKeysWithValues: RagMatchThreshold.Param.allCases.map { ($0, RagMatchThreshold.value($0)) }
    )

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 14) {
                RoundedRectangle(cornerRadius: 8)
                    .fill(LinearGradient(colors: [ApolloPalette.accentSoft, ApolloPalette.accentMuted], startPoint: .topLeading, endPoint: .bottomTrailing))
                    .frame(width: 32, height: 32)
                    .overlay {
                        Image(systemName: "slider.horizontal.3")
                            .font(.system(size: 16))
                            .foregroundColor(.white)
                    }
                VStack(alignment: .leading, spacing: 2) {
                    Text(settings.localized("rag_threshold_title"))
                        .font(.subheadline).foregroundColor(.white)
                    Text(settings.localized("rag_threshold_subtitle"))
                        .font(.caption).foregroundColor(.white.opacity(0.65))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            ForEach(RagMatchThreshold.Param.allCases) { param in
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text(settings.localized(param.titleKey))
                            .font(.caption).foregroundColor(.white)
                        Spacer()
                        Text(param.format(values[param] ?? param.defaultValue))
                            .font(.caption.monospacedDigit().bold()).foregroundColor(.white)
                    }
                    Slider(
                        value: Binding(
                            get: { values[param] ?? param.defaultValue },
                            set: { values[param] = ($0 / param.step).rounded() * param.step }
                        ),
                        in: param.range,
                        onEditingChanged: { editing in
                            if !editing { RagMatchThreshold.set(param, values[param] ?? param.defaultValue) }
                        }
                    )
                    .tint(ApolloPalette.accentStrong)
                }
                .padding(.leading, 46)
            }
            // Always shown so the defaults can be restored at any time
            Button(settings.localized("rag_threshold_reset")) {
                RagMatchThreshold.reset()
                for param in RagMatchThreshold.Param.allCases { values[param] = param.defaultValue }
            }
            .font(.caption.bold())
            .foregroundColor(ApolloPalette.accentStrong)
            .buttonStyle(.plain)
            .padding(.leading, 46)
        }
        .padding(.horizontal, 12).padding(.vertical, 12)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.white.opacity(0.16), lineWidth: 1))
    }
}

// MARK: - Embedding Model Selector Row

private struct EmbeddingModelSelectorRow: View {
    @EnvironmentObject var settings: AppSettings
    let onNavigateToModels: () -> Void
    @State private var showPicker = false

    private var downloadedEmbeddingModels: [AIModel] {
        ModelData.allModels().filter { model in
            model.category == .embedding
                && ModelDownloadViewModel.shared.isDownloaded(model)
        }
    }

    private var selectedModel: AIModel? {
        guard let id = settings.selectedEmbeddingModelId else { return nil }
        return ModelData.allModels().first { $0.id == id }
    }

    var body: some View {
        Button {
            if downloadedEmbeddingModels.isEmpty {
                onNavigateToModels()
            } else {
                showPicker = true
            }
        } label: {
            HStack(spacing: 14) {
                RoundedRectangle(cornerRadius: 8)
                    .fill(LinearGradient(colors: [ApolloPalette.accentSoft, ApolloPalette.accentMuted], startPoint: .topLeading, endPoint: .bottomTrailing))
                    .frame(width: 32, height: 32)
                    .overlay {
                        Image(systemName: "link.circle.fill")
                            .font(.system(size: 16))
                            .foregroundColor(.white)
                    }
                VStack(alignment: .leading, spacing: 2) {
                    Text(settings.localized("embedding_model"))
                        .font(.subheadline).foregroundColor(.white)
                    Text(selectedModel?.name ?? settings.localized("no_embedding_model_selected"))
                        .font(.caption).foregroundColor(.white.opacity(0.65)).lineLimit(1)
                }
                Spacer()
                Image(systemName: "chevron.right")
                    .font(.caption.bold()).foregroundColor(.white.opacity(0.55))
            }
            .padding(.horizontal, 12).padding(.vertical, 12)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.white.opacity(0.16), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .confirmationDialog(settings.localized("select_embedding_model"), isPresented: $showPicker, titleVisibility: .visible) {
            ForEach(downloadedEmbeddingModels) { model in
                Button(model.name) {
                    let previousModelId = settings.selectedEmbeddingModelId
                    settings.selectedEmbeddingModelId = model.id
                    Task {
                        if previousModelId != nil && previousModelId != model.id {
                            print("[Memory] Embedding model changed from \(previousModelId ?? "nil") to \(model.id) — re-embedding global memory")
                            await RagServiceManager.shared.reembedGlobalMemory(newModelId: model.id)
                        } else {
                            await RagServiceManager.shared.initialize(modelId: model.id)
                        }
                    }
                }
            }
            if settings.selectedEmbeddingModelId != nil {
                Button(settings.localized("disable_embeddings"), role: .destructive) {
                    settings.selectedEmbeddingModelId = nil
                    settings.memoryEnabled = false
                }
            }
            Button(settings.localized("cancel"), role: .cancel) {}
        }
    }
}

// MARK: - Memory Manager Sheet

struct MemoryManagerSheet: View {
    @EnvironmentObject var settings: AppSettings
    let onDismiss: () -> Void

    @State private var pasteText = ""
    @State private var showDocPicker = false
    @State private var statusMessage: String? = nil
    @State private var showClearConfirm = false
    @State private var isSaving = false
    @State private var showChatImport = false
    @State private var editingDocument: MemoryDocument? = nil
    @StateObject private var memoryStore = MemoryStore.shared

    var body: some View {
        NavigationView {
            ZStack {
                ApolloLiquidBackground()
                ScrollView {
                    VStack(spacing: 16) {
                        // Paste text field
                        VStack(alignment: .leading, spacing: 8) {
                            Text(settings.localized("paste_or_upload_to_memory"))
                                .font(.subheadline).foregroundColor(.white.opacity(0.8))
                            ZStack(alignment: .topLeading) {
                                TextEditor(text: $pasteText)
                                    .frame(minHeight: 120)
                                    .padding(8)
                                    .background(.ultraThinMaterial)
                                    .clipShape(RoundedRectangle(cornerRadius: 12))
                                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.16), lineWidth: 1))
                                    .foregroundColor(.white)
                                if pasteText.isEmpty {
                                    Text(settings.localized("paste_memory_placeholder"))
                                        .foregroundColor(.white.opacity(0.35))
                                        .padding(.horizontal, 12).padding(.top, 16)
                                        .allowsHitTesting(false)
                                }
                            }
                        }
                        .padding(.horizontal)

                        HStack(spacing: 12) {
                            // Upload file button
                            Button {
                                showDocPicker = true
                            } label: {
                                Label(settings.localized("upload_file"), systemImage: "doc.badge.plus")
                                    .foregroundColor(.white)
                                    .padding(.horizontal, 16).padding(.vertical, 10)
                                    .background(.ultraThinMaterial)
                                    .clipShape(Capsule())
                                    .overlay(Capsule().stroke(Color.white.opacity(0.16), lineWidth: 1))
                            }

                            // Save pasted text button
                            Button {
                                let trimmed = pasteText.trimmingCharacters(in: .whitespacesAndNewlines)
                                guard !trimmed.isEmpty else { return }
                                isSaving = true
                                Task {
                                    let ts = Int(Date().timeIntervalSince1970)
                                    let ok = await RagServiceManager.shared.addGlobalMemory(
                                        text: trimmed,
                                        fileName: "pasted_memory_\(ts).txt",
                                        metadata: "pasted"
                                    )
                                    await MainActor.run {
                                        isSaving = false
                                        if ok {
                                            statusMessage = settings.localized("memory_save_success")
                                            pasteText = ""
                                        } else {
                                            statusMessage = settings.localized("memory_save_failed")
                                        }
                                    }
                                }
                            } label: {
                                if isSaving {
                                    ProgressView().tint(.white)
                                } else {
                                    Label(settings.localized("save_to_memory"), systemImage: "brain")
                                        .foregroundColor(.white)
                                }
                            }
                            .padding(.horizontal, 16).padding(.vertical, 10)
                            .background(ApolloPalette.accentStrong)
                            .clipShape(Capsule())
                            .disabled(pasteText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isSaving)
                        }
                        .padding(.horizontal)

                        // Import Chat History button
                        Button {
                            showChatImport = true
                        } label: {
                            Label(settings.localized("import_chat_history"), systemImage: "bubble.left.and.bubble.right")
                                .foregroundColor(.white)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 12)
                                .background(.ultraThinMaterial)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.16), lineWidth: 1))
                        }
                        .padding(.horizontal)

                        // Status
                        if let msg = statusMessage {
                            Text(msg)
                                .font(.caption).foregroundColor(.white.opacity(0.8))
                                .padding(.horizontal)
                        }

                        Divider().background(Color.white.opacity(0.12))

                        // Saved memories list
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text(settings.localized("saved_memories"))
                                    .font(.headline).foregroundColor(.white)
                                Spacer()
                                if !memoryStore.documents.isEmpty {
                                    Button {
                                        showClearConfirm = true
                                    } label: {
                                        Text(settings.localized("clear_all"))
                                            .font(.caption)
                                            .foregroundColor(.red.opacity(0.8))
                                    }
                                }
                            }
                            .padding(.horizontal)

                            if memoryStore.documents.isEmpty {
                                Text(settings.localized("no_memories"))
                                    .font(.caption).foregroundColor(.white.opacity(0.55))
                                    .padding(.horizontal)
                            } else {
                                ForEach(memoryStore.documents) { doc in
                                    MemoryDocumentRow(
                                        doc: doc,
                                        onEdit: { editingDocument = doc },
                                        onDelete: {
                                            Task { await RagServiceManager.shared.removeGlobalDocument(docId: doc.id) }
                                        }
                                    )
                                    .padding(.horizontal)
                                }
                            }
                        }
                    }
                    .padding(.vertical)
                }
                .apolloTopScrollEdgeFade()
            }
            .navigationTitle(settings.localized("manage_memory"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(settings.localized("done")) { onDismiss() }
                        .foregroundColor(.white)
                }
            }
            .confirmationDialog(settings.localized("confirm_replace_memory_title"), isPresented: $showClearConfirm, titleVisibility: .visible) {
                Button(settings.localized("clear_all"), role: .destructive) {
                    Task { await RagServiceManager.shared.clearGlobalMemory() }
                }
                Button(settings.localized("cancel"), role: .cancel) {}
            } message: {
                Text(settings.localized("confirm_replace_memory_message"))
            }
            .fileImporter(
                isPresented: $showDocPicker,
                allowedContentTypes: DocumentTextExtractor.supportedTypes,
                allowsMultipleSelection: false
            ) { result in
                guard case .success(let urls) = result, let url = urls.first else { return }
                let fileName = url.lastPathComponent
                isSaving = true
                Task {
                    let text: String
                    do {
                        text = try DocumentTextExtractor.extract(from: url)
                    } catch {
                        await MainActor.run {
                            isSaving = false
                            statusMessage = error.localizedDescription
                        }
                        return
                    }
                    let ok = await RagServiceManager.shared.addGlobalMemory(text: text, fileName: fileName, metadata: "uploaded")
                    await MainActor.run {
                        isSaving = false
                        statusMessage = ok
                            ? settings.localized("memory_upload_success")
                            : settings.localized("memory_upload_failed")
                    }
                }
            }
            .apolloSheet(isPresented: $showChatImport) {
                ChatImportSheet(
                    onDismiss: { showChatImport = false },
                    onImport: { _, success in
                        statusMessage = success
                            ? settings.localized("chat_imported_to_memory")
                            : (RagServiceManager.shared.embeddingNotReadyReason ?? settings.localized("memory_upload_failed"))
                    }
                )
                .environmentObject(settings)
            }
            .apolloSheet(item: $editingDocument) { doc in
                EditMemorySheet(document: doc, onDismiss: { editingDocument = nil })
                    .environmentObject(settings)
            }
        }
    }
}

// MARK: - MemoryDocumentRow

private struct MemoryDocumentRow: View {
    @EnvironmentObject var settings: AppSettings
    let doc: MemoryDocument
    let onEdit: () -> Void
    let onDelete: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                Text(displayTitle)
                    .font(.subheadline).foregroundColor(.white).lineLimit(2)
                Text(metaLabel + " • " + doc.createdAt.formatted(.dateTime.month().day().year()))
                    .font(.caption).foregroundColor(.white.opacity(0.55))
            }
            Spacer(minLength: 4)
            if doc.metadata == "pasted" {
                Button(action: onEdit) {
                    Image(systemName: "pencil")
                        .foregroundColor(.white.opacity(0.7))
                        .frame(width: 32, height: 32)
                }
            }
            Button(action: onDelete) {
                Image(systemName: "trash")
                    .foregroundColor(.red.opacity(0.7))
                    .frame(width: 32, height: 32)
            }
        }
        .padding(10)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private var displayTitle: String {
        if doc.metadata == "pasted" {
            return doc.content.trimmingCharacters(in: .whitespacesAndNewlines)
                .replacingOccurrences(of: "\n", with: " ")
                .prefix(120).description
        }
        return doc.fileName
    }

    private var metaLabel: String {
        switch doc.metadata {
        case "uploaded":    return settings.localized("global_memory_uploaded_by")
        case "pasted":      return settings.localized("global_memory_pasted_by")
        case "chat_import": return settings.localized("chat_imported_to_memory")
        default:            return doc.metadata
        }
    }
}

// MARK: - EditMemorySheet

private struct EditMemorySheet: View {
    @EnvironmentObject var settings: AppSettings
    let document: MemoryDocument
    let onDismiss: () -> Void

    @State private var editedContent: String
    @State private var isSaving = false

    init(document: MemoryDocument, onDismiss: @escaping () -> Void) {
        self.document = document
        self.onDismiss = onDismiss
        self._editedContent = State(initialValue: document.content)
    }

    var body: some View {
        NavigationView {
            ZStack {
                ApolloLiquidBackground()
                VStack(spacing: 16) {
                    TextEditor(text: $editedContent)
                        .frame(maxWidth: .infinity, minHeight: 200)
                        .padding(8)
                        .background(.ultraThinMaterial)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.16), lineWidth: 1))
                        .foregroundColor(.white)
                        .padding(.horizontal)
                    Spacer()
                }
                .padding(.top, 16)
            }
            .navigationTitle(settings.localized("edit_memory"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(settings.localized("cancel")) { onDismiss() }
                        .foregroundColor(.white)
                }
                ToolbarItem(placement: .confirmationAction) {
                    if isSaving {
                        ProgressView().tint(.white)
                    } else {
                        Button(settings.localized("save_changes")) {
                            let trimmed = editedContent.trimmingCharacters(in: .whitespacesAndNewlines)
                            guard !trimmed.isEmpty else { return }
                            isSaving = true
                            Task {
                                await RagServiceManager.shared.updateGlobalMemoryDocument(docId: document.id, newContent: trimmed)
                                await MainActor.run {
                                    isSaving = false
                                    onDismiss()
                                }
                            }
                        }
                        .foregroundColor(.white)
                        .disabled(editedContent.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                }
            }
        }
    }
}

// MARK: - ChatImportSheet

private struct ChatImportSheet: View {
    @EnvironmentObject var settings: AppSettings
    let onDismiss: () -> Void
    let onImport: ([ChatSession], Bool) -> Void

    @StateObject private var chatStore = ChatStore.shared
    @State private var selectedIds: Set<UUID> = []
    @State private var isImporting = false

    var body: some View {
        NavigationView {
            ZStack {
                ApolloLiquidBackground()
                if chatStore.chatSessions.isEmpty {
                    Text(settings.localized("no_memories"))
                        .foregroundColor(.white.opacity(0.55))
                } else {
                    List(chatStore.chatSessions) { session in
                        Button {
                            if selectedIds.contains(session.id) {
                                selectedIds.remove(session.id)
                            } else {
                                selectedIds.insert(session.id)
                            }
                        } label: {
                            HStack {
                                Image(systemName: selectedIds.contains(session.id) ? "checkmark.circle.fill" : "circle")
                                    .foregroundColor(selectedIds.contains(session.id) ? ApolloPalette.accentStrong : .white.opacity(0.4))
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(session.title.isEmpty ? settings.localized("drawer_new_chat") : session.title)
                                        .foregroundColor(.white).font(.subheadline)
                                    Text("\(session.messages.count) messages")
                                        .foregroundColor(.white.opacity(0.5)).font(.caption)
                                }
                            }
                        }
                        .listRowBackground(Color.clear)
                        .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    }
                    .listStyle(.insetGrouped)
                    .scrollContentBackground(.hidden)
                    .apolloTopScrollEdgeFade()
                }
            }
            .navigationTitle(settings.localized("select_chats_to_import"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(settings.localized("cancel")) { onDismiss() }
                        .foregroundColor(.white)
                }
                ToolbarItem(placement: .confirmationAction) {
                    if isImporting {
                        ProgressView().tint(.white)
                    } else {
                        Button(settings.localized("import_chat_history")) {
                            let toImport = chatStore.chatSessions.filter { selectedIds.contains($0.id) }
                            guard !toImport.isEmpty else { return }
                            isImporting = true
                            Task {
                                var allSucceeded = true
                                for session in toImport {
                                    let chatText = session.messages.map { msg in
                                        let role = msg.isFromUser ? "User" : "Assistant"
                                        return "\(role): \(msg.content)"
                                    }.joined(separator: "\n\n")
                                    guard !chatText.isEmpty else { continue }
                                    let title = session.title.isEmpty ? settings.localized("drawer_new_chat") : session.title
                                    let ok = await RagServiceManager.shared.addGlobalMemory(
                                        text: chatText,
                                        fileName: "Chat: \(title)",
                                        metadata: "chat_import"
                                    )
                                    if !ok { allSucceeded = false }
                                }
                                await MainActor.run {
                                    isImporting = false
                                    onImport(toImport, allSucceeded)
                                    onDismiss()
                                }
                            }
                        }
                        .foregroundColor(selectedIds.isEmpty ? .white.opacity(0.4) : .white)
                        .disabled(selectedIds.isEmpty)
                    }
                }
            }
        }
    }
}

// MARK: - Language Picker Sheet
struct LanguagePickerSheet: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) var dismiss

    var body: some View {
        ZStack {
            ApolloLiquidBackground()

            List {
                ForEach(AppLanguage.allCases) { lang in
                    Button {
                        settings.selectedLanguage = lang
                        dismiss()
                    } label: {
                        HStack {
                            Text(settings.localized(lang.displayNameKey))
                                .foregroundColor(.white)
                            Spacer()
                            if settings.selectedLanguage == lang {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundColor(ApolloPalette.accentStrong)
                            }
                        }
                    }
                    .listRowBackground(Color.clear)
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                }
            }
            .listStyle(.insetGrouped)
            .scrollContentBackground(.hidden)
            .apolloTopScrollEdgeFade()
        }
        .navigationTitle(settings.localized("select_language"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .confirmationAction) {
                Button(settings.localized("done")) { dismiss() }
            }
        }
    }
}

// MARK: - Open at Launch Picker Sheet
struct LaunchFeaturePickerSheet: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) var dismiss

    var body: some View {
        // Only Premium users get here.
        let selected = HomeScreen.launchTitleKey(route: settings.launchFeature)
        ZStack {
            ApolloLiquidBackground()

            List {
                row(titleKey: "open_at_launch_home", isSelected: selected == "open_at_launch_home") {
                    settings.launchFeature = ""
                    dismiss()
                }
                row(titleKey: "open_at_launch_last_used", isSelected: selected == "open_at_launch_last_used") {
                    settings.launchFeature = HomeScreen.lastUsedRoute
                    dismiss()
                }
                .accessibilityIdentifier("open_at_launch_last_used")
                ForEach(HomeScreen.features, id: \.route) { feature in
                    row(titleKey: feature.titleKey, isSelected: selected == feature.titleKey) {
                        settings.launchFeature = feature.route
                        dismiss()
                    }
                    .accessibilityIdentifier("open_at_launch_\(feature.route)")
                }
            }
            .listStyle(.insetGrouped)
            .scrollContentBackground(.hidden)
            .apolloTopScrollEdgeFade()
        }
        .navigationTitle(settings.localized("open_at_launch"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .confirmationAction) {
                Button(settings.localized("done")) { dismiss() }
            }
        }
    }

    private func row(titleKey: String, isSelected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack {
                Text(settings.localized(titleKey))
                    .foregroundColor(.white)
                Spacer()
                if isSelected {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundColor(ApolloPalette.accentStrong)
                }
            }
        }
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .listRowBackground(Color.clear)
        .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
    }
}


// MARK: - Reusable Components

struct SectionHeader: View {
    @EnvironmentObject var settings: AppSettings
    let titleKey: String
    let icon: String

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .foregroundColor(ApolloPalette.accentStrong)
            Text(settings.localized(titleKey))
        }

        .font(.footnote.bold())
        .foregroundColor(.white.opacity(0.74))
        .textCase(nil)
    }
}

struct SettingsRow: View {
    @EnvironmentObject var settings: AppSettings
    let icon: String
    let titleKey: String
    var subtitleKey: String? = nil
    var subtitleString: String? = nil
    /// Needs Premium: shows the lock of Home's locked cards in place of the arrow.
    var isLocked = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 14) {
                RoundedRectangle(cornerRadius: 8)
                    .fill(
                        LinearGradient(
                            colors: [ApolloPalette.accentSoft, ApolloPalette.accentMuted],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 32, height: 32)
                    .overlay {
                        Image(systemName: icon)
                            .font(.system(size: 16))
                            .foregroundColor(.white)
                    }

                VStack(alignment: .leading, spacing: 2) {
                    Text(settings.localized(titleKey))
                        .font(.subheadline)
                        .foregroundColor(.white)
                    if let sk = subtitleKey {
                        Text(settings.localized(sk))
                            .font(.caption)
                            .foregroundColor(.white.opacity(0.65))
                            .lineLimit(1)
                    } else if let ss = subtitleString {
                        Text(verbatim: ss)
                            .font(.caption)
                            .foregroundColor(.white.opacity(0.65))
                            .lineLimit(1)
                    }
                }

                Spacer()

                Image(systemName: isLocked ? "lock.fill" : "chevron.right")
                    .font(.caption.bold())
                    .foregroundColor(isLocked ? Color(hex: "FFD700") : .white.opacity(0.55))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 12)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.white.opacity(0.16), lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

/// OpenSleep, our sleep tracker.
enum OpenSleepApp {
    static let appStoreID = 6775201826

    @MainActor static var isInstalled: Bool {
        UIApplication.shared.canOpenURL(URL(string: "opensleep://")!)
    }
}

/// OpenSleep the way the App Store lists an app. A tap anywhere on it opens its App Store page.
struct OpenSleepCard: View {
    @EnvironmentObject var settings: AppSettings

    var body: some View {
        Button {
            AppStorePage.show(appID: OpenSleepApp.appStoreID)
        } label: {
            HStack(spacing: 14) {
                let iconShape = RoundedRectangle(cornerRadius: 14, style: .continuous)
                Image("OpenSleepIcon")
                    .resizable()
                    .frame(width: 60, height: 60)
                    .clipShape(iconShape)
                    .overlay { iconShape.strokeBorder(Color.white.opacity(0.14), lineWidth: 0.5) }
                    .accessibilityHidden(true)

                VStack(alignment: .leading, spacing: 3) {
                    Text(verbatim: "OpenSleep")
                        .font(.headline)
                        .foregroundColor(.white)
                    Text(settings.localized("opensleep_subtitle"))
                        .font(.footnote)
                        .foregroundColor(.white.opacity(0.65))
                        .multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Spacer(minLength: 0)

                Text(settings.localized("get_app"))
                    .font(.subheadline.bold())
                    .foregroundColor(.black.opacity(0.85))
                    .padding(.horizontal, 18)
                    .padding(.vertical, 7)
                    .background(ApolloPalette.accentStrong, in: Capsule())
                    .fixedSize()
            }
            .padding(14)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.white.opacity(0.16), lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("settings_opensleep")
    }
}

/// Another app's App Store page, opened over the current screen: the user can get the app without leaving LLM Hub.
@MainActor
final class AppStorePage: NSObject, SKStoreProductViewControllerDelegate {
    private static let shared = AppStorePage()

    static func show(appID: Int) {
        guard !ProcessInfo.processInfo.isiOSAppOnMac, let screen = topScreen else {
            // On a Mac the page belongs in the App Store app.
            UIApplication.shared.open(URL(string: "https://apps.apple.com/app/id\(appID)")!)
            return
        }
        let page = SKStoreProductViewController()
        page.delegate = shared
        page.loadProduct(withParameters: [SKStoreProductParameterITunesItemIdentifier: appID])
        screen.present(page, animated: true)
    }

    nonisolated func productViewControllerDidFinish(_ viewController: SKStoreProductViewController) {
        Task { @MainActor in viewController.dismiss(animated: true) }
    }

    private static var topScreen: UIViewController? {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        var screen = scenes.first { $0.activationState == .foregroundActive }?.keyWindow?.rootViewController
        while let next = screen?.presentedViewController { screen = next }
        return screen
    }
}

struct SettingsToggleRow: View {
    let icon: String
    let title: String
    let subtitle: String
    @Binding var isOn: Bool

    var body: some View {
        HStack(spacing: 14) {
            RoundedRectangle(cornerRadius: 8)
                .fill(
                    LinearGradient(
                        colors: [ApolloPalette.accentSoft, ApolloPalette.accentMuted],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .frame(width: 32, height: 32)
                .overlay {
                    Image(systemName: icon)
                        .font(.system(size: 16))
                        .foregroundColor(.white)
                }

            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.subheadline)
                    .foregroundColor(.white)
                Text(subtitle)
                    .font(.caption)
                    .foregroundColor(.white.opacity(0.65))
                    .lineLimit(2)
            }

            Spacer()

            Toggle("", isOn: $isOn)
                .labelsHidden()
                .tint(ApolloPalette.accentStrong)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 12)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(Color.white.opacity(0.16), lineWidth: 1)
        )
    }
}

// MARK: - About Screen

struct AboutScreen: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss

    private var appVersion: String {
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0"
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "1"
        return "\(version) (\(build))"
    }

    var body: some View {
        NavigationView {
            ZStack {
                ApolloLiquidBackground()

                List {
                    // App identity header row
                    Section {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(settings.localized("about_llm_hub"))
                                .font(.headline)
                                .foregroundColor(.white)
                            Text("v\(appVersion)")
                                .font(.subheadline)
                                .foregroundColor(.white.opacity(0.55))
                        }
                        .padding(.vertical, 4)
                        .listRowBackground(Color.clear)
                        .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    }

                    Section {
                        Text(settings.localized("about_description"))
                            .font(.body)
                            .foregroundColor(.white.opacity(0.85))
                            .listRowBackground(Color.clear)
                            .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    } header: {
                        SectionHeader(titleKey: "about", icon: "info.circle")
                    }

                    Section {
                        Text(settings.localized("about_privacy_info"))
                            .font(.body)
                            .foregroundColor(.white.opacity(0.85))
                            .listRowBackground(Color.clear)
                            .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    } header: {
                        HStack(spacing: 6) {
                            Image(systemName: "lock.shield")
                                .foregroundColor(ApolloPalette.accentStrong)
                            Text(settings.localized("about_privacy"))
                        }
                        .font(.footnote.bold())
                        .foregroundColor(.white.opacity(0.74))
                        .textCase(nil)
                    }

                    Section {
                        Text(settings.localized("about_tech_stack"))
                            .font(.body)
                            .foregroundColor(.white.opacity(0.85))
                            .listRowBackground(Color.clear)
                            .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    } header: {
                        HStack(spacing: 6) {
                            Image(systemName: "cpu")
                                .foregroundColor(ApolloPalette.accentStrong)
                            Text(settings.localized("about_technology"))
                        }
                        .font(.footnote.bold())
                        .foregroundColor(.white.opacity(0.74))
                        .textCase(nil)
                    }
                }
                .listStyle(.insetGrouped)
                .scrollContentBackground(.hidden)
                .apolloTopScrollEdgeFade()
            }
            .navigationTitle(settings.localized("about_llm_hub"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(settings.localized("done")) { dismiss() }
                        .foregroundColor(.white)
                }
            }
        }
    }
}

// MARK: - Terms of Service Screen

struct TermsOfServiceScreen: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss

    private let tosSections: [(titleKey: String, bodyKey: String)] = [
        ("tos_acceptance_title", "tos_acceptance_text"),
        ("tos_app_description_title", "tos_app_description_text"),
        ("tos_user_responsibilities_title", "tos_user_responsibilities_text"),
        ("tos_privacy_data_title", "tos_privacy_data_text"),
        ("tos_disclaimer_title", "tos_disclaimer_text"),
        ("tos_limitation_liability_title", "tos_limitation_liability_text"),
        ("tos_model_usage_title", "tos_model_usage_text"),
        ("tos_open_source_title", "tos_open_source_text"),
        ("tos_changes_title", "tos_changes_text"),
        ("tos_contact_title", "tos_contact_text"),
    ]

    var body: some View {
        NavigationView {
            ZStack {
                ApolloLiquidBackground()

                List {
                    Section {
                        VStack(alignment: .leading, spacing: 6) {
                            Text(settings.localized("tos_welcome_text"))
                                .font(.body)
                                .foregroundColor(.white.opacity(0.85))
                            Text(settings.localized("tos_last_updated"))
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.45))
                        }
                        .listRowBackground(Color.clear)
                        .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    }

                    ForEach(Array(tosSections.enumerated()), id: \.offset) { _, section in
                        Section {
                            Text(settings.localized(section.bodyKey))
                                .font(.body)
                                .foregroundColor(.white.opacity(0.85))
                                .listRowBackground(Color.clear)
                                .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                        } header: {
                            Text(settings.localized(section.titleKey))
                                .font(.footnote.bold())
                                .foregroundColor(.white.opacity(0.74))
                                .textCase(nil)
                        }
                    }
                }
                .listStyle(.insetGrouped)
                .scrollContentBackground(.hidden)
                .apolloTopScrollEdgeFade()
            }
            .navigationTitle(settings.localized("terms_of_service"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(settings.localized("done")) { dismiss() }
                        .foregroundColor(.white)
                }
            }
        }
    }
}

// MARK: - Hugging Face Token Sheet

private struct HuggingFaceTokenSheet: View {
    @EnvironmentObject var settings: AppSettings
    let onDismiss: () -> Void
    @State private var tokenText: String = ""
    @State private var isSecured: Bool = true

    var body: some View {
        NavigationStack {
            ZStack {
                ApolloLiquidBackground()

                ScrollView {
                    VStack(alignment: .leading, spacing: 18) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(settings.localized("hf_token_dialog_title"))
                                .font(.headline)
                                .foregroundColor(.white)

                            Text(settings.localized("hf_token_explanation"))
                                .font(.subheadline)
                                .foregroundColor(.white.opacity(0.8))
                                .fixedSize(horizontal: false, vertical: true)
                        }

                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                if isSecured {
                                    SecureField(settings.localized("hf_token_placeholder"), text: $tokenText)
                                } else {
                                    TextField(settings.localized("hf_token_placeholder"), text: $tokenText)
                                }
                                Button {
                                    isSecured.toggle()
                                } label: {
                                    Image(systemName: isSecured ? "eye.slash" : "eye")
                                        .foregroundColor(.white.opacity(0.6))
                                }
                            }
                            .textFieldStyle(.plain)
                            .padding(12)
                            .background(Color.white.opacity(0.08))
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                            .foregroundColor(.white)
                            .autocorrectionDisabled()
                            .textInputAutocapitalization(.never)

                            if settings.hasCustomHfToken {
                                HStack(spacing: 5) {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundColor(ApolloPalette.accentStrong)
                                        .font(.caption)
                                    Text(settings.localized("hf_token_custom_active"))
                                        .font(.caption)
                                        .foregroundColor(ApolloPalette.accentStrong)
                                }
                            } else {
                                HStack(spacing: 5) {
                                    Image(systemName: "info.circle")
                                        .foregroundColor(.white.opacity(0.6))
                                        .font(.caption)
                                    Text(settings.localized("hf_token_using_default"))
                                        .font(.caption)
                                        .foregroundColor(.white.opacity(0.6))
                                }
                            }
                        }

                        HStack(spacing: 12) {
                            if settings.hasCustomHfToken {
                                Button(role: .destructive) {
                                    settings.customHfToken = ""
                                    tokenText = ""
                                    onDismiss()
                                } label: {
                                    Text(settings.localized("hf_token_clear"))
                                        .font(.subheadline.bold())
                                        .frame(maxWidth: .infinity)
                                        .padding(.vertical, 12)
                                        .background(Color.red.opacity(0.2))
                                        .foregroundColor(.red)
                                        .clipShape(RoundedRectangle(cornerRadius: 10))
                                }
                            }

                            Button {
                                settings.customHfToken = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
                                onDismiss()
                            } label: {
                                Text(settings.localized("save"))
                                    .font(.subheadline.bold())
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 12)
                                    .background(ApolloPalette.accentStrong)
                                    .foregroundColor(.white)
                                    .clipShape(RoundedRectangle(cornerRadius: 10))
                            }
                        }

                        Spacer()
                    }
                    .padding(20)
                }
                .apolloTopScrollEdgeFade()
            }
            .navigationTitle(settings.localized("hf_token_title"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(settings.localized("close")) {
                        onDismiss()
                    }
                    .foregroundColor(.white)
                }
            }
            .onAppear {
                tokenText = settings.customHfToken
            }
        }
        .presentationDetents([.medium])
    }
}
