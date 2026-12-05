import SwiftUI
import UniformTypeIdentifiers
@preconcurrency import ModelZoo
import ImageGenerator

struct ModelFamilyGroup: Identifiable {
    let title: String
    let models: [AIModel]
    var id: String { title }
}

private extension URLError.Code {
    var isTransientDownloadFailure: Bool {
        switch self {
        case .networkConnectionLost,
            .notConnectedToInternet,
            .timedOut,
            .cannotConnectToHost,
            .cannotFindHost,
            .dnsLookupFailed,
            .resourceUnavailable,
            .internationalRoamingOff,
            .callIsActive,
            .dataNotAllowed:
            return true
        default:
            return false
        }
    }
}

// MARK: - Download ViewModel
@MainActor
class ModelDownloadViewModel: ObservableObject {
    static let shared = ModelDownloadViewModel()

    @Published var models: [AIModel] = ModelData.models
    @Published var selectedCategory: ModelCategory = .multimodal
    @Published var searchText: String = ""
    @Published var downloadStates: [String: DownloadState] = [:] {
        didSet { saveDownloadedRecordIfChanged() }
    }
    /// The ids of downloaded models, saved so the app knows what it has without checking files. Written whenever a
    /// model finishes downloading, is deleted or imported; read at launch instead of checking every catalog model.
    private static let downloadedRecordKey = "ios_downloaded_model_ids_v1"
    private var savedDownloadedRecord: Set<String>?
    private var isRestoringStates = false
    @Published var expandedModelId: String? = nil
    @Published var expandedFamilyTitle: String? = nil
    private let pendingDownloadsKey = "ios_pending_model_download_ids"

    nonisolated private func legacyModelDirectory(for model: AIModel) -> URL? {
        guard let documentsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        return documentsDir.appendingPathComponent("models").appendingPathComponent(model.id)
    }

    private func destinationDirectory(for model: AIModel) throws -> URL {
        if model.modelFormat == .drawthings {
            // Use Application Support/Models — survives Xcode reinstalls on physical device
            return ModelZoo.persistentModelsDirectory()
        }
        return try SimplifiedFileManager.shared.getModelFolderURL(modelId: model.id, framework: model.inferenceFramework)
    }

    nonisolated private func requiredFilesExist(in directory: URL, for model: AIModel) -> (allExist: Bool, totalBytes: Int64) {
        if model.modelFormat == .drawthings {
            let allFiles: [String]
            if let specification = ModelZoo.specificationForModel(model.id) {
                var seen = Set<String>()
                allFiles = ModelZoo.filesToDownload(specification).map(\.file).filter { seen.insert($0).inserted }
            } else {
                allFiles = [model.id]
            }
            var allExist = true
            var totalLocalBytes: Int64 = 0
            for f in allFiles {
                // Use filePathForModelDownloaded which checks AppSupport AND legacy Documents path
                let filePath = ModelZoo.filePathForModelDownloaded(f)
                if FileManager.default.fileExists(atPath: filePath) {
                    let attrs = try? FileManager.default.attributesOfItem(atPath: filePath)
                    totalLocalBytes += attrs?[.size] as? Int64 ?? 0
                } else {
                    allExist = false
                }
            }
            return (allExist, allExist ? model.sizeBytes : totalLocalBytes)
        }

        var allExist = true
        var totalLocalBytes: Int64 = 0

        if model.requiredFileNames.isEmpty {
            return (false, 0)
        }

        // ZIP files are extracted and deleted; check only the persisted files
        for fileName in model.requiredFileNames where !fileName.hasSuffix(".zip") {
            let filePath = directory.appendingPathComponent(fileName)
            if !FileManager.default.fileExists(atPath: filePath.path) {
                allExist = false
                break
            }
            if let attrs = try? FileManager.default.attributesOfItem(atPath: filePath.path),
               let fileSize = attrs[.size] as? Int64 {
                totalLocalBytes += fileSize
            }
        }

        return (allExist, totalLocalBytes)
    }

    nonisolated private func verifiedInstallMarkerExists(in directory: URL, for model: AIModel) -> Bool {
        if model.modelFormat == .drawthings {
            let allFiles: [String]
            if let specification = ModelZoo.specificationForModel(model.id) {
                var seen = Set<String>()
                allFiles = ModelZoo.filesToDownload(specification).map(\.file).filter { seen.insert($0).inserted }
            } else {
                allFiles = [model.id]
            }
            for f in allFiles {
                // Use filePathForModelDownloaded which checks AppSupport AND legacy Documents path
                let filePath = ModelZoo.filePathForModelDownloaded(f)
                if !FileManager.default.fileExists(atPath: filePath) {
                    return false
                }
            }
            return true
        }

        let markerURL = ModelDownloader.installMarkerURL(for: directory)
        guard let data = try? Data(contentsOf: markerURL) else { return false }

        struct ModelInstallMarker: Codable {
            let version: Int
            let modelId: String
            let totalBytes: Int64
            let fileNames: [String]
        }

        guard let marker = try? JSONDecoder().decode(ModelInstallMarker.self, from: data) else {
            return false
        }

        let expectedFileNames = model.requiredFileNames.filter { !$0.hasSuffix(".zip") }
        return marker.version == 1
            && marker.modelId == model.id
            && marker.fileNames == expectedFileNames
    }

    private func backfillVerifiedInstallMarker(in directory: URL, for model: AIModel, totalBytes: Int64) {
        struct ModelInstallMarker: Codable {
            let version: Int
            let modelId: String
            let totalBytes: Int64
            let fileNames: [String]
        }

        let marker = ModelInstallMarker(
            version: 1,
            modelId: model.id,
            totalBytes: totalBytes,
            fileNames: model.requiredFileNames.filter { !$0.hasSuffix(".zip") }
        )

        guard let data = try? JSONEncoder().encode(marker) else { return }
        let markerURL = ModelDownloader.installMarkerURL(for: directory)
        FileManager.default.createFile(atPath: markerURL.path, contents: data)
    }

    // MARK: - Imported models persistence
    private let importedModelsKey = "imported_models_ios"

    static var importedModelsDirectory: URL? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?
            .appendingPathComponent("ImportedModels", isDirectory: true)
    }

    static func customModelDirectory(for modelId: String) -> URL {
        (try? SimplifiedFileManager.shared.getModelFolderURL(modelId: modelId, framework: .llamaCpp))
            ?? FileManager.default.temporaryDirectory.appendingPathComponent(modelId, isDirectory: true)
    }

    private static func migrateCustomModelIntoAppStorage(_ model: AIModel) -> AIModel {
        guard model.source == "Custom" else { return model }
        // A Hugging Face import keeps its download links: its files download into the model's folder, where the file
        // lookups find them. Rewriting the link to a local path made an unfinished download fail on relaunch
        // ("unsupported URL"), so it could never be resumed.
        if model.url.hasPrefix("http://") || model.url.hasPrefix("https://") { return model }

        let destinationDir = customModelDirectory(for: model.id)
        try? FileManager.default.createDirectory(at: destinationDir, withIntermediateDirectories: true)

        let destinationModelURL = destinationDir.appendingPathComponent(URL(fileURLWithPath: model.url).lastPathComponent)
        if model.url != destinationModelURL.path,
           FileManager.default.fileExists(atPath: model.url),
           !FileManager.default.fileExists(atPath: destinationModelURL.path) {
            try? FileManager.default.copyItem(at: URL(fileURLWithPath: model.url), to: destinationModelURL)
        }

        let migratedAdditional = model.additionalFiles.map { path -> String in
            let sourceURL = URL(fileURLWithPath: path)
            let destinationURL = destinationDir.appendingPathComponent(sourceURL.lastPathComponent)
            if path != destinationURL.path,
               FileManager.default.fileExists(atPath: path),
               !FileManager.default.fileExists(atPath: destinationURL.path) {
                try? FileManager.default.copyItem(at: sourceURL, to: destinationURL)
            }
            return destinationURL.path
        }

        return AIModel(
            id: model.id, name: model.name, description: model.description,
            url: destinationModelURL.path, category: model.category, sizeBytes: model.sizeBytes,
            source: model.source, supportsVision: model.supportsVision,
            supportsAudio: model.supportsAudio, supportsThinking: model.supportsThinking,
            supportsGpu: model.supportsGpu, supportsMtp: model.supportsMtp, requirements: model.requirements,
            contextWindowSize: model.contextWindowSize, modelFormat: model.modelFormat,
            additionalFiles: migratedAdditional, promptTemplate: model.promptTemplate,
            chatTemplateFamily: model.chatTemplateFamily
        )
    }

    init() {
        isRestoringStates = true
        // Initialize with default states for built-in models
        for model in ModelData.models {
            downloadStates[model.id] = .notDownloaded
        }

        // Load custom imported models and mark them as downloaded
        loadImportedModels()

        let record = UserDefaults.standard.stringArray(forKey: Self.downloadedRecordKey)
        if let record {
            restoreStates(fromRecord: record)
        }
        isRestoringStates = false
        if record == nil {
            // Once, on the first launch with this version: build the record from the files. Saved even when no
            // state changed (nothing downloaded), so the check is not repeated.
            refreshStatuses()
            saveDownloadedRecordIfChanged()
        }
        resumePendingDownloads()
    }

    private func restoreStates(fromRecord record: [String]) {
        var states = downloadStates
        // Imported models were just set from their files (importedState): the record must not mark an import whose
        // download was cut off as downloaded again.
        let importedIDs = Set(models.filter { $0.source == "Custom" }.map(\.id))
        for id in record where states[id] != nil && !importedIDs.contains(id) {
            states[id] = .downloaded
        }
        // A download that was running when the app closed is resumed by resumePendingDownloads.
        for id in loadPendingDownloadIDs() where states[id] != nil && states[id] != .downloaded {
            states[id] = .paused
        }
        downloadStates = states
        savedDownloadedRecord = Set(downloadStates.compactMap { $0.value == .downloaded ? $0.key : nil })
    }

    private func saveDownloadedRecordIfChanged() {
        guard !isRestoringStates else { return }
        let downloaded = Set(downloadStates.compactMap { $0.value == .downloaded ? $0.key : nil })
        guard downloaded != savedDownloadedRecord else { return }
        savedDownloadedRecord = downloaded
        UserDefaults.standard.set(downloaded.sorted(), forKey: Self.downloadedRecordKey)
    }

    /// Settings > Sync downloaded models: checks every catalog model's files again, off the main thread, and updates
    /// the saved record (for files added or removed outside the app). Returns how many models are downloaded.
    func syncWithFiles() async -> Int {
        let scanned = models.filter { $0.source != "Custom" }
        let statuses = await Task.detached(priority: .userInitiated) { [self] in
            var statuses: [String: LocalModelStatus] = [:]
            for model in scanned { statuses[model.id] = self.localStatus(for: model) }
            return statuses
        }.value
        applyStatuses(statuses, for: scanned)
        return downloadStates.values.filter { $0 == .downloaded }.count
    }

    /// Checks one model's files (after its download finishes or it is added), not the whole catalog.
    func refreshStatus(for model: AIModel) {
        guard model.source != "Custom" else { return }
        applyStatuses([model.id: localStatus(for: model)], for: [model])
    }

    // MARK: - Import External Model

    /// Adds an externally imported GGUF model (source == "Custom") to the model list.
    /// Returns false if a model with the same name already exists.
    @discardableResult
    func addExternalModel(_ model: AIModel) -> Bool {
        guard !models.contains(where: { $0.name == model.name }) else { return false }
        models.append(model)
        // A picked file was copied in completely before this; a Hugging Face import is downloaded only once its
        // download finishes.
        let isRemote = model.url.hasPrefix("http://") || model.url.hasPrefix("https://")
        if !isRemote { setImportCompleted(model.id, true) }
        downloadStates[model.id] = isRemote ? .notDownloaded : .downloaded
        saveImportedModels()
        return true
    }

    func addDrawThingsModel(_ model: AIModel) -> Bool {
        guard !models.contains(where: { $0.id == model.id || $0.name == model.name }) else { return false }
        models.append(model)
        downloadStates[model.id] = .notDownloaded
        saveImportedModels()
        refreshStatus(for: model)
        if downloadStates[model.id] != .downloaded { startDownload(model) }
        return true
    }

    /// Updates prompt template for an imported model (source == "Custom").
    func updatePromptTemplate(for modelId: String, promptTemplate: String?) {
        guard let idx = models.firstIndex(where: { $0.id == modelId }) else { return }
        let model = models[idx]
        guard model.source == "Custom" else { return }

        let trimmed = promptTemplate?.trimmingCharacters(in: .whitespacesAndNewlines)
        let newTemplate = (trimmed?.isEmpty == false) ? trimmed : nil

        let updated = AIModel(
            id: model.id, name: model.name, description: model.description,
            url: model.url, category: model.category, sizeBytes: model.sizeBytes,
            source: model.source, supportsVision: model.supportsVision,
            supportsAudio: model.supportsAudio, supportsThinking: model.supportsThinking,
            supportsGpu: model.supportsGpu, supportsMtp: model.supportsMtp, requirements: model.requirements,
            contextWindowSize: model.contextWindowSize, modelFormat: model.modelFormat,
            additionalFiles: model.additionalFiles, promptTemplate: newTemplate,
            chatTemplateFamily: model.chatTemplateFamily
        )
        models[idx] = updated
        saveImportedModels()
        objectWillChange.send()
    }

    /// Imports a vision projector file for an already-added custom model.
    /// Copies the projector to the model's directory and updates additionalFiles.
    func importVisionProjector(for modelId: String, fileName: String, from sourceURL: URL) {
        guard let idx = models.firstIndex(where: { $0.id == modelId }) else { return }
        let model = models[idx]

        let destDir = Self.customModelDirectory(for: model.id)
        try? FileManager.default.createDirectory(at: destDir, withIntermediateDirectories: true)

        let destFile = destDir.appendingPathComponent(fileName)
        try? FileManager.default.removeItem(at: destFile)
        try? FileManager.default.copyItem(at: sourceURL, to: destFile)

        // Rebuild the model with updated additionalFiles
        var files = model.additionalFiles
        if !files.contains(destFile.path) { files.append(destFile.path) }
        let updated = AIModel(
            id: model.id, name: model.name, description: model.description,
            url: model.url, category: model.category, sizeBytes: model.sizeBytes,
            source: model.source, supportsVision: model.supportsVision,
            supportsAudio: model.supportsAudio, supportsThinking: model.supportsThinking,
            supportsGpu: model.supportsGpu, supportsMtp: model.supportsMtp, requirements: model.requirements,
            contextWindowSize: model.contextWindowSize, modelFormat: model.modelFormat,
            additionalFiles: files, promptTemplate: model.promptTemplate,
            chatTemplateFamily: model.chatTemplateFamily
        )
        models[idx] = updated
        saveImportedModels()
    }

    /// The context size a downloaded or imported model's own file declares: a GGUF's header, or what LiteRT-LM reads
    /// from a .litertlm.
    @MainActor static func fileContextLength(for model: AIModel) -> Int? {
        switch model.modelFormat {
        case .gguf: return LLMBackend.shared.ggufFileURL(for: model).flatMap { GGUFLayerLimits.readContextLength(from: $0) }
        case .litertlm: return LLMBackend.shared.liteRTContextLength(for: model)
        default: return nil
        }
    }

    /// Imported models whose download finished (a Hugging Face import) or whose file was copied in completely (a
    /// picked file). Written only at those two moments and cleared on delete, so an import is never marked downloaded
    /// before its download finishes: an import whose download was cut off (the app closed while iOS's background
    /// download ran) used to come back marked downloaded with no file, and loading it failed with "Model is not
    /// downloaded locally".
    private static let completedImportsKey = "ios_completed_import_ids_v1"

    private func completedImportIDs() -> Set<String> {
        if let ids = UserDefaults.standard.stringArray(forKey: Self.completedImportsKey) { return Set(ids) }
        // Once, on the first launch with this version: imports downloaded before it, whose file is in place and whose
        // download is not pending.
        let pending = loadPendingDownloadIDs()
        let decoded = (UserDefaults.standard.data(forKey: importedModelsKey))
            .flatMap { try? JSONDecoder().decode([AIModel].self, from: $0) } ?? []
        let seeded = Set(decoded.filter {
            $0.source == "Custom" && !pending.contains($0.id) &&
                ModelFileLookup.isModelAvailableLocally(Self.migrateCustomModelIntoAppStorage(ModelData.normalizeCustomModel($0)))
        }.map(\.id))
        UserDefaults.standard.set(seeded.sorted(), forKey: Self.completedImportsKey)
        return seeded
    }

    private func setImportCompleted(_ id: String, _ completed: Bool) {
        var ids = completedImportIDs()
        if completed { ids.insert(id) } else { ids.remove(id) }
        UserDefaults.standard.set(ids.sorted(), forKey: Self.completedImportsKey)
    }

    /// An import's state comes from its own download: downloaded only once it finished; paused while its download is
    /// pending (resumePendingDownloads picks it up and reattaches to the background transfer). No file is checked.
    private func importedState(_ model: AIModel) -> DownloadState {
        guard model.modelFormat != .drawthings else { return .notDownloaded }
        if loadPendingDownloadIDs().contains(model.id) { return .paused }
        return completedImportIDs().contains(model.id) ? .downloaded : .notDownloaded
    }

    private func loadImportedModels() {
        guard let data = UserDefaults.standard.data(forKey: importedModelsKey),
              let imported = try? JSONDecoder().decode([AIModel].self, from: data)
        else { return }

        var needsResave = false
        for raw in imported {
            guard !models.contains(where: { $0.id == raw.id }) else { continue }
            var model = Self.migrateCustomModelIntoAppStorage(ModelData.normalizeCustomModel(raw))
            if let realContext = Self.fileContextLength(for: model),
               realContext > 0 && realContext != model.contextWindowSize {
                model = AIModel(
                    id: model.id, name: model.name, description: model.description,
                    url: model.url, category: model.category, sizeBytes: model.sizeBytes,
                    source: model.source, supportsVision: model.supportsVision,
                    supportsAudio: model.supportsAudio, supportsThinking: model.supportsThinking,
                    supportsGpu: model.supportsGpu, supportsMtp: model.supportsMtp, requirements: model.requirements,
                    contextWindowSize: realContext, modelFormat: model.modelFormat,
                    additionalFiles: model.additionalFiles, promptTemplate: model.promptTemplate,
                    chatTemplateFamily: model.chatTemplateFamily
                )
                needsResave = true
            }
            if model.url != raw.url || model.additionalFiles != raw.additionalFiles { needsResave = true }
            models.append(model)
            downloadStates[model.id] = importedState(model)
        }
        if needsResave { saveImportedModels() }
    }

    /// Re-root absolute paths after iOS container relocation.
    private static func rerootCustomPaths(_ model: AIModel) -> AIModel {
        guard model.source == "Custom" else { return model }
        let fixedURL = rerootPath(model.url)
        let fixedAdditional = model.additionalFiles.map { rerootPath($0) }
        guard fixedURL != model.url || fixedAdditional != model.additionalFiles else { return model }
        return AIModel(
            id: model.id, name: model.name, description: model.description,
            url: fixedURL, category: model.category, sizeBytes: model.sizeBytes,
            source: model.source, supportsVision: model.supportsVision,
            supportsAudio: model.supportsAudio, supportsThinking: model.supportsThinking,
            supportsGpu: model.supportsGpu, supportsMtp: model.supportsMtp, requirements: model.requirements,
            contextWindowSize: model.contextWindowSize, modelFormat: model.modelFormat,
            additionalFiles: fixedAdditional, promptTemplate: model.promptTemplate,
            chatTemplateFamily: model.chatTemplateFamily
        )
    }

    private static func rerootPath(_ storedPath: String) -> String {
        guard let docsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return storedPath }
        if let marker = storedPath.range(of: "/Documents/ImportedModels/") {
            let relativeSuffix = String(storedPath[marker.upperBound...])
            return docsDir.appendingPathComponent("ImportedModels").appendingPathComponent(relativeSuffix).path
        }
        if let marker = storedPath.range(of: "/Documents/RunAnywhere/") {
            let relativeSuffix = String(storedPath[marker.upperBound...])
            return docsDir.appendingPathComponent("RunAnywhere").appendingPathComponent(relativeSuffix).path
        }
        return storedPath
    }

    private func saveImportedModels() {
        let builtinIDs = Set(ModelData.models.map(\.id))
        let imported = models.filter { $0.source == "Custom" || ($0.modelFormat == .drawthings && !builtinIDs.contains($0.id)) }
        if let data = try? JSONEncoder().encode(imported) {
            UserDefaults.standard.set(data, forKey: importedModelsKey)
        }
    }

    private func loadPendingDownloadIDs() -> Set<String> {
        let ids = UserDefaults.standard.stringArray(forKey: pendingDownloadsKey) ?? []
        return Set(ids)
    }

    private func savePendingDownloadIDs(_ ids: Set<String>) {
        UserDefaults.standard.set(Array(ids), forKey: pendingDownloadsKey)
    }

    private func markPending(_ id: String) {
        var ids = loadPendingDownloadIDs()
        ids.insert(id)
        savePendingDownloadIDs(ids)
    }

    private func clearPending(_ id: String) {
        var ids = loadPendingDownloadIDs()
        ids.remove(id)
        savePendingDownloadIDs(ids)
    }

    /// What is on disk for one model.
    private struct LocalModelStatus: Sendable {
        var allExist = false
        var totalBytes: Int64 = 0
        var hasVerifiedInstallMarker = false
        var markerDirectory: URL?
    }

    nonisolated private func localStatus(for model: AIModel) -> LocalModelStatus {
        var result = LocalModelStatus()
        // A read-only check: no folder is created for a model that was never downloaded.
        let runAnywhereDir: URL? = model.modelFormat == .drawthings
            ? ModelZoo.persistentModelsDirectory()
            : SimplifiedFileManager.shared.existingModelFolderURL(modelId: model.id, framework: model.inferenceFramework)
        if let runAnywhereDir, FileManager.default.fileExists(atPath: runAnywhereDir.path) {
            let status = requiredFilesExist(in: runAnywhereDir, for: model)
            result.allExist = status.allExist
            result.totalBytes = status.totalBytes
            if status.allExist {
                result.hasVerifiedInstallMarker = verifiedInstallMarkerExists(in: runAnywhereDir, for: model)
                result.markerDirectory = runAnywhereDir
            }
        }

        if !result.allExist, let legacyDir = legacyModelDirectory(for: model), FileManager.default.fileExists(atPath: legacyDir.path) {
            let status = requiredFilesExist(in: legacyDir, for: model)
            result.allExist = status.allExist
            result.totalBytes = max(result.totalBytes, status.totalBytes)
            if status.allExist {
                result.hasVerifiedInstallMarker = verifiedInstallMarkerExists(in: legacyDir, for: model)
                result.markerDirectory = legacyDir
            }
        }
        return result
    }

    func refreshStatuses() {
        let scanned = models.filter { $0.source != "Custom" }
        var statuses: [String: LocalModelStatus] = [:]
        for model in scanned { statuses[model.id] = localStatus(for: model) }
        applyStatuses(statuses, for: scanned)
    }

    /// Publishes all states at once: one change per model re-rendered every observing screen ~300 times.
    private func applyStatuses(_ statuses: [String: LocalModelStatus], for scanned: [AIModel]) {
        let pendingIDs = loadPendingDownloadIDs()
        var states = downloadStates

        for model in scanned {
            // Custom imported models manage their own state via loadImportedModels/addExternalModel
            guard var status = statuses[model.id] else { continue }

            // Be conservative after interruption: if a model is still marked pending, force it
            // back through the downloader's exact per-file verification instead of trusting a
            // near-complete local byte count.
            if pendingIDs.contains(model.id) {
                // If it's currently downloading in this session, don't overwrite.
                if case .downloading = states[model.id] {
                    continue
                }
                states[model.id] = status.totalBytes > 0 ? .paused : .notDownloaded
                continue
            }

            // Use the explicit verified install marker written only after full per-file validation.
            // For legacy installs created before this marker existed, backfill it only on exact
            // byte matches so near-complete interrupted downloads are never promoted to downloaded.
            if status.allExist && !status.hasVerifiedInstallMarker && status.totalBytes == model.sizeBytes, let markerDirectory = status.markerDirectory {
                backfillVerifiedInstallMarker(in: markerDirectory, for: model, totalBytes: status.totalBytes)
                status.hasVerifiedInstallMarker = true
            }

            if status.allExist && status.hasVerifiedInstallMarker {
                states[model.id] = .downloaded
            } else {
                // If it's currently downloading in this session, don't overwrite
                if case .downloading = states[model.id] {
                    continue
                }
                states[model.id] = status.totalBytes > 0 ? .paused : .notDownloaded
            }
        }

        if states != downloadStates {
            downloadStates = states
        }
    }

    /// Whether the model is downloaded, from the saved record: no file is checked.
    func isDownloaded(_ model: AIModel) -> Bool {
        downloadStates[model.id] == .downloaded
    }

    var filteredModels: [AIModel] {
        let categoryFiltered = models.filter { $0.category == selectedCategory }
        if searchText.isEmpty { return categoryFiltered }
        return categoryFiltered.filter { $0.name.localizedCaseInsensitiveContains(searchText) || $0.description.localizedCaseInsensitiveContains(searchText) }
    }

    var groupedFilteredModels: [ModelFamilyGroup] {
        let grouped = Dictionary(grouping: filteredModels, by: familyName(for:))
        return grouped
            .map { key, value in
                let sortedModels = value.sorted { lhs, rhs in
                    quantizationLabel(for: lhs).localizedCaseInsensitiveCompare(quantizationLabel(for: rhs)) == .orderedAscending
                }
                return ModelFamilyGroup(title: key, models: sortedModels)
            }
            .sorted { $0.title.localizedCaseInsensitiveCompare($1.title) == .orderedAscending }
    }

    func toggleFamily(_ title: String) {
        if expandedFamilyTitle == title {
            expandedFamilyTitle = nil
        } else {
            expandedFamilyTitle = title
        }
    }

    func quantizationLabel(for model: AIModel) -> String {
        guard let openIndex = model.name.lastIndex(of: "("),
              let closeIndex = model.name.lastIndex(of: ")"),
              openIndex < closeIndex else {
            return model.name
        }
        return String(model.name[model.name.index(after: openIndex)..<closeIndex]).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func familyName(for model: AIModel) -> String {
        guard let openIndex = model.name.lastIndex(of: "("),
              let closeIndex = model.name.lastIndex(of: ")"),
              openIndex < closeIndex else {
            return model.name
        }

        let suffix = model.name[model.name.index(after: openIndex)..<closeIndex]
        let suffixUpper = suffix.uppercased().replacingOccurrences(of: "-", with: "_")
        let likelyQuant = suffixUpper.contains("Q") || suffixUpper.contains("IQ") || suffixUpper.contains("F16") || suffixUpper.contains("BF16") || suffixUpper.contains("INT") || suffixUpper.contains("FP16") || suffixUpper.contains("FP8") || suffixUpper.contains("F32")
        if likelyQuant {
            return model.name[..<openIndex].trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return model.name
    }

    func toggleExpand(_ id: String) {
        if expandedModelId == id {
            expandedModelId = nil
        } else {
            expandedModelId = id
        }
    }

    private var downloadTasks: [String: Task<Void, Never>] = [:]
    private var autoResumableDownloads: Set<String> = []

    func startDownload(_ model: AIModel) {
        // Cancel existing task if any
        downloadTasks[model.id]?.cancel()
        markPending(model.id)
        
        let task = Task {
            let destinationDir: URL
            do {
                destinationDir = try destinationDirectory(for: model)
            } catch {
                await MainActor.run {
                    self.downloadStates[model.id] = .error(message: error.localizedDescription)
                    self.clearPending(model.id)
                }
                return
            }
            
            await MainActor.run {
                downloadStates[model.id] = .downloading(progress: 0, downloaded: "0 MB", speed: "0 KB/s")
            }
            
            do {
                try await ModelDownloader.shared.downloadModel(
                    model,
                    hfToken: huggingFaceToken,
                    destinationDir: destinationDir,
                    onProgress: { update in
                        Task { @MainActor in
                            let downloadedLabel = ByteCountFormatter.string(fromByteCount: update.bytesDownloaded, countStyle: .file)
                            let speedLabel = ByteCountFormatter.string(fromByteCount: Int64(update.speedBytesPerSecond), countStyle: .file) + "/s"
                            let progress = Double(update.bytesDownloaded) / Double(max(1, update.totalBytes))
                            self.downloadStates[model.id] = .downloading(progress: progress, downloaded: downloadedLabel, speed: speedLabel)
                        }
                    }
                )
                
                await MainActor.run {
                    if model.source == "Custom" { self.setImportCompleted(model.id, true) }
                    self.downloadStates[model.id] = .downloaded
                    self.downloadTasks.removeValue(forKey: model.id)
                    self.clearPending(model.id)
                    if let idx = self.models.firstIndex(where: { $0.id == model.id }) {
                        var m = self.models[idx]
                        if let realContext = Self.fileContextLength(for: m),
                           realContext > 0 {
                            m = AIModel(
                                id: m.id, name: m.name, description: m.description,
                                url: m.url, category: m.category, sizeBytes: m.sizeBytes,
                                source: m.source, supportsVision: m.supportsVision,
                                supportsAudio: m.supportsAudio, supportsThinking: m.supportsThinking,
                                supportsGpu: m.supportsGpu, supportsMtp: m.supportsMtp, requirements: m.requirements,
                                contextWindowSize: realContext, modelFormat: m.modelFormat,
                                additionalFiles: m.additionalFiles, promptTemplate: m.promptTemplate,
                                chatTemplateFamily: m.chatTemplateFamily
                            )
                            self.models[idx] = m
                            self.saveImportedModels()
                        }
                        #if canImport(LiteRTLM)
                        // A .litertlm imported from Hugging Face says itself whether it takes images and audio and
                        // has an MTP drafter; the import dialog no longer asks.
                        if m.source == "Custom", let info = LLMBackend.shared.liteRTFileInfo(for: m) {
                            m = AIModel(
                                id: m.id, name: m.name, description: m.description,
                                url: m.url, category: info.vision || info.audio ? .multimodal : .text, sizeBytes: m.sizeBytes,
                                source: m.source, supportsVision: info.vision,
                                supportsAudio: info.audio, supportsThinking: info.thinking,
                                supportsGpu: m.supportsGpu, supportsMtp: info.mtp, requirements: m.requirements,
                                contextWindowSize: info.contextTokens ?? m.contextWindowSize, modelFormat: m.modelFormat,
                                additionalFiles: m.additionalFiles, promptTemplate: m.promptTemplate,
                                chatTemplateFamily: m.chatTemplateFamily
                            )
                            self.models[idx] = m
                            self.saveImportedModels()
                        }
                        #endif
                    }
                    self.refreshStatus(for: model)
                }

            } catch is CancellationError {
                await MainActor.run {
                    self.downloadStates[model.id] = .paused
                }
            } catch let error as URLError where error.code == .cancelled {
                await MainActor.run {
                    self.downloadStates[model.id] = .paused
                }
            } catch let error as URLError where error.code.isTransientDownloadFailure {
                await MainActor.run {
                    // Treat temporary connection drops as recoverable; avoid surfacing noisy errors.
                    self.downloadStates[model.id] = .paused
                    self.autoResumableDownloads.insert(model.id)
                }
            } catch let error as NSError where error.domain == "ModelDownloader" && error.code == -2 {
                await MainActor.run {
                    // Incomplete file set after interruption is recoverable by resuming.
                    self.downloadStates[model.id] = .paused
                    self.autoResumableDownloads.insert(model.id)
                }
            } catch {
                await MainActor.run {
                    self.downloadStates[model.id] = .error(message: error.localizedDescription)
                    self.clearPending(model.id)
                }
            }
        }
        downloadTasks[model.id] = task
    }

    private var huggingFaceToken: String? {
        AppSettings.shared.effectiveHfToken
    }

    func pauseDownload(_ id: String) {
        downloadTasks[id]?.cancel()
        downloadTasks.removeValue(forKey: id)
        downloadStates[id] = .paused
        clearPending(id)
    }

    func resumeDownload(_ id: String) {
        if let model = models.first(where: { $0.id == id }) {
            autoResumableDownloads.remove(id)
            startDownload(model)
        }
    }

    func resumeAutoResumableDownloads() {
        let ids = autoResumableDownloads
        autoResumableDownloads.removeAll()
        for id in ids {
            if case .paused = downloadStates[id], let model = models.first(where: { $0.id == id }) {
                startDownload(model)
            }
        }
    }

    func resumePendingDownloads() {
        let ids = loadPendingDownloadIDs()
        for id in ids {
            guard downloadTasks[id] == nil,
                  let model = models.first(where: { $0.id == id }) else {
                continue
            }

            switch downloadStates[id] {
            case .downloaded:
                clearPending(id)
            case .downloading:
                continue
            case .paused, .notDownloaded, .error, .none:
                startDownload(model)
            }
        }
    }

    /// Every file a Draw Things model keeps in the shared models folder: its weights, text encoders and VAE.
    nonisolated static func drawThingsFiles(for model: AIModel) -> [String] {
        guard let specification = ModelZoo.specificationForModel(model.id) else { return [model.id] }
        var seen = Set<String>()
        return ModelZoo.filesToDownload(specification).map(\.file).filter { seen.insert($0).inserted }
    }

    func deleteModel(_ id: String) {
        downloadTasks[id]?.cancel()
        downloadTasks.removeValue(forKey: id)
        clearPending(id)

        let model = models.first(where: { $0.id == id })
        if let model = model {
            if model.source == "Custom" {
                setImportCompleted(model.id, false)
                let dir = Self.customModelDirectory(for: model.id)
                try? FileManager.default.removeItem(at: dir)
                models.removeAll { $0.id == id }
                saveImportedModels()
            } else if model.modelFormat == .drawthings {
                // Draw Things models share one directory and some files (text encoders, VAEs): delete only this
                // model's files that no other downloaded model uses, each with the "-tensordata" file Draw Things
                // may split large weights into.
                let usedByOthers = Set(models.filter {
                    $0.id != id && $0.modelFormat == .drawthings && downloadStates[$0.id] == .downloaded
                }.flatMap { Self.drawThingsFiles(for: $0) })
                for f in Self.drawThingsFiles(for: model) where !usedByOthers.contains(f) {
                    for name in [f, f + "-tensordata"] {
                        // Remove from both AppSupport and legacy Documents paths
                        let appSupportPath = ModelZoo.persistentModelsDirectory().appendingPathComponent(name).path
                        try? FileManager.default.removeItem(atPath: appSupportPath)
                        if let legacyDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent("Models") {
                            let legacyPath = legacyDir.appendingPathComponent(name).path
                            try? FileManager.default.removeItem(atPath: legacyPath)
                        }
                    }
                }
            } else {
                if let destinationDir = try? destinationDirectory(for: model) {
                    try? FileManager.default.removeItem(at: destinationDir)
                }
                if let legacyDir = legacyModelDirectory(for: model) {
                    try? FileManager.default.removeItem(at: legacyDir)
                }
            }
            downloadStates[id] = .notDownloaded
        }
    }
}

// MARK: - Model Row View
struct ModelRowView: View {
    @EnvironmentObject var settings: AppSettings
    let model: AIModel
    let state: DownloadState
    let isExpanded: Bool
    let onDownload: () -> Void
    let onPause: () -> Void
    let onResume: () -> Void
    let onDelete: () -> Void
    let onExpand: () -> Void
    var onEditPromptTemplate: (() -> Void)? = nil

    /// Removes an imported model that is not downloaded (download not started, cut off or failed).
    private var importDeleteButton: some View {
        Button(action: onDelete) {
            Image(systemName: "trash")
                .padding(.vertical, 10)
                .padding(.horizontal, 14)
                .modelActionGlass(tint: ApolloPalette.destructive)
        }
        .accessibilityIdentifier("model_delete_\(model.name)")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Header
            Button(action: onExpand) {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(model.name)
                            .font(.subheadline.bold())
                            .foregroundColor(.white)
                            .lineLimit(2)

                        HStack(spacing: 6) {
                            StatusBadge(state: state)
                            Text("•")
                                .foregroundColor(.secondary)
                            Text(model.sizeLabel)
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.62))
                            Text("•")
                                .foregroundColor(.white.opacity(0.52))
                            Text(model.requirements.minRamGB > 0
                                ? String(format: settings.localized("ram_requirement_format"), model.requirements.minRamGB)
                                : settings.localized("drawthings_ram_unknown"))
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.62))
                        }

                        // Capability badges
                        HStack(spacing: 4) {
                            if model.supportsVision {
                                capabilityBadge(settings.localized("vision"), color: ApolloPalette.accentStrong)
                            }
                            if model.supportsAudio {
                                capabilityBadge(settings.localized("audio"), color: ApolloPalette.warning)
                            }
                            if !model.supportsVision && !model.supportsAudio {
                                if model.category != .imageGeneration && model.category != .videoGeneration && model.category != .imageUpscale {
                                    capabilityBadge(settings.localized("text_only"), color: ApolloPalette.accent)
                                }
                            }
                        }
                    }

                    Spacer()

                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.56))
                }
                .padding(.vertical, 12)
                .padding(.horizontal, 16)
                .contentShape(Rectangle()) // Makes the whole area clickable
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("model_row_\(model.name)")
            .automationValue(state.automationValue)

            // Download progress
            if case .downloading(let progress, let downloaded, let speed) = state {
                VStack(spacing: 4) {
                    ProgressView(value: progress)
                        .tint(ApolloPalette.accentStrong)
                        .padding(.horizontal, 16)
                    HStack {
                        Text("\(settings.localized("downloading")) \(downloaded) / \(model.sizeLabel) (\(speed))")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Spacer()
                        Text("\(Int(progress * 100))%")
                            .font(.caption.bold())
                            .foregroundColor(ApolloPalette.accentStrong)
                    }
                    .padding(.horizontal, 16)
                }
                .padding(.bottom, 8)
            }

            // Expanded details
            if isExpanded {
                VStack(alignment: .leading, spacing: 12) {
                    Divider()
                        .padding(.horizontal, 16)


                    // Model description removed per user request


                    if model.source == "Custom" {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Label(settings.localized("prompt_template"), systemImage: "text.quote")
                                    .font(.caption.bold())
                                    .foregroundColor(.white.opacity(0.85))
                                Spacer()
                                Button(action: { onEditPromptTemplate?() }) {
                                    HStack(spacing: 4) {
                                        Image(systemName: "pencil")
                                        Text(settings.localized("edit"))
                                    }
                                    .font(.caption.bold())
                                    .foregroundColor(ApolloPalette.accentStrong)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4)
                                    .background(ApolloPalette.accentStrong.opacity(0.12))
                                    .clipShape(Capsule())
                                }
                                .buttonStyle(.plain)
                            }

                            if let template = model.promptTemplate, !template.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                Text(template)
                                    .font(.system(.caption2, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.7))
                                    .lineLimit(3)
                                    .padding(8)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(Color.white.opacity(0.06))
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                            } else {
                                Text(settings.localized("prompt_template_none"))
                                    .font(.caption2)
                                    .foregroundColor(.white.opacity(0.45))
                                    .italic()
                            }
                        }
                        .padding(.horizontal, 16)
                    }

                    Text(settings.localized("model_download_interrupted_warning"))
                        .font(.caption)
                        .foregroundColor(Color.orange.opacity(0.95))
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 16)

                    // Action buttons
                    HStack(spacing: 10) {
                        switch state {
                        case .notDownloaded:
                            Button(action: onDownload) {
                                Label(settings.localized("download"), systemImage: "arrow.down.circle.fill")
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 10)
                                    .modelActionGlass(tint: ApolloPalette.accentSoft, prominent: true)
                            }
                            .accessibilityIdentifier("model_download_\(model.name)")
                            // An import that is not downloaded (its download not started, cut off or failed) can be removed.
                            if model.source == "Custom" { importDeleteButton }
                        case .error:
                            Button(action: onDownload) {
                                Label(settings.localized("retry"), systemImage: "arrow.clockwise")
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 10)
                                    .modelActionGlass(tint: ApolloPalette.accentSoft, prominent: true)
                            }
                            .accessibilityIdentifier("model_download_\(model.name)")
                            if model.source == "Custom" { importDeleteButton }
                        case .downloading:
                            Button(action: onPause) {
                                Label(settings.localized("pause_download"), systemImage: "pause.circle.fill")
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 10)
                                    .modelActionGlass(tint: ApolloPalette.accentStrong)
                            }
                            Button(action: onDelete) {
                                Image(systemName: "xmark")
                                    .padding(.vertical, 10)
                                    .padding(.horizontal, 14)
                                    .modelActionGlass(tint: ApolloPalette.destructive)
                            }
                        case .paused:
                            Button(action: onResume) {
                                Label(settings.localized("resume_download"), systemImage: "play.circle.fill")
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 10)
                                    .modelActionGlass(tint: ApolloPalette.accentSoft, prominent: true)
                            }
                            .accessibilityIdentifier("model_download_\(model.name)")
                            Button(action: onDelete) {
                                Image(systemName: "trash")
                                    .padding(.vertical, 10)
                                    .padding(.horizontal, 14)
                                    .modelActionGlass(tint: ApolloPalette.destructive)
                            }
                        case .downloaded:
                            Button(action: onDelete) {
                                Label(settings.localized("action_delete"), systemImage: "trash")
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 10)
                                    .modelActionGlass(tint: ApolloPalette.destructive)
                            }
                            .accessibilityIdentifier("model_delete_\(model.name)")
                        }
                    }
                    .font(.subheadline.bold())
                    .padding(.horizontal, 16)
                }
                .padding(.bottom, 12)
            }
        }
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(Color.white.opacity(0.16), lineWidth: 1)
        )
        // The row's own layout change when it opens is never animated.
        .transaction(value: isExpanded) { transaction in
            transaction.animation = nil
            transaction.disablesAnimations = true
        }
    }

    private func capabilityBadge(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.15))
            .foregroundColor(color)
            .clipShape(Capsule())
    }
}

// MARK: - Status Badge
struct StatusBadge: View {
    @EnvironmentObject var settings: AppSettings
    let state: DownloadState

    var body: some View {
        HStack(spacing: 4) {
            Circle()
                .fill(dotColor)
                .frame(width: 6, height: 6)
            Text(label)
                .font(.caption)
                .foregroundColor(dotColor)
        }
    }

    private var label: String {
        switch state {
        case .notDownloaded: return settings.localized("not_downloaded")
        case .downloading: return settings.localized("downloading")
        case .paused: return settings.localized("paused")
        case .downloaded: return settings.localized("downloaded")
        case .error: return settings.localized("error")
        }
    }

    private var dotColor: Color {
        switch state {
        case .notDownloaded:  return .secondary
        case .downloading:    return ApolloPalette.accentStrong
        case .paused:         return ApolloPalette.warning
        case .downloaded:     return ApolloPalette.accentSoft
        case .error:          return ApolloPalette.destructive
        }
    }
}

// MARK: - ModelDownloadScreen
struct ModelDownloadScreen: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var vm = ModelDownloadViewModel.shared
    @StateObject private var purchases = PurchaseManager.shared
    @State private var showImportSheet = false
    @State private var showPremiumForImport = false
    @State private var editingTemplateModel: AIModel? = nil
    @State private var hasVerticalBar = false
    var onNavigateBack: () -> Void
    var onShowPremium: (() -> Void)? = nil

    private var backButton: some View {
        Button {
            onNavigateBack()
        } label: {
            Image(systemName: "arrow.left")
                .font(.headline)
        }
        .accessibilityIdentifier("nav_back_button")
    }

    private var importButton: some View {
        Button {
            if purchases.isPremium {
                showImportSheet = true
            } else {
                onShowPremium?()
            }
        } label: {
            HStack(spacing: 4) {
                if !purchases.isPremium {
                    Image(systemName: "crown.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(Color(hex: "FFD700"))
                }
                Image(systemName: "plus")
                    .font(.system(size: 14, weight: .semibold))
            }
        }
        .accessibilityLabel(settings.localized("import_external_model"))
    }

    var body: some View {
        ZStack {
            ApolloLiquidBackground()

            VStack(spacing: 0) {
                // Category Tabs
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 10) {
                        ForEach(ModelCategory.allCases, id: \.self) { cat in
                            CategoryTab(
                                category: cat,
                                isSelected: vm.selectedCategory == cat,
                                count: vm.models.filter { $0.category == cat }.count
                            ) {
                                withAnimation(.spring(response: 0.3)) {
                                    vm.selectedCategory = cat
                                }
                            }
                            .accessibilityIdentifier("model_category_\(cat.titleKey)")
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                }
                .apolloTopScrollEdgeHidden()
                // Scroll content otherwise draws into the horizontal safe areas, where
                // iPhone Duo places the status bar. Clip the chips to the safe area and
                // let only the material backdrop extend edge to edge.
                .clipped()
                .background(.ultraThinMaterial)
                .overlay(alignment: .bottom) {
                    Rectangle()
                        .fill(Color.white.opacity(0.08))
                        .frame(height: 1)
                }


                // Model list
                ScrollView {
                    LazyVStack(spacing: 12) {
                        if vm.filteredModels.isEmpty {
                            VStack(spacing: 16) {
                                Image(systemName: "magnifyingglass")
                                    .font(.system(size: 48))
                                    .foregroundColor(.white.opacity(0.45))
                                Text(settings.localized("no_models_available"))
                                    .foregroundColor(.white.opacity(0.72))
                            }
                            .padding(.top, 60)
                        } else {
                            ForEach(vm.groupedFilteredModels) { family in
                                VStack(alignment: .leading, spacing: 10) {
                                    Button {
                                        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
                                            vm.toggleFamily(family.title)
                                        }
                                    } label: {
                                        HStack(spacing: 10) {
                                            Text(family.title)
                                                .font(.subheadline.bold())
                                                .foregroundColor(.white)
                                            Text("(\(family.models.count))")
                                                .font(.caption)
                                                .foregroundColor(.white.opacity(0.6))
                                            Spacer()
                                            Image(systemName: vm.expandedFamilyTitle == family.title ? "chevron.up" : "chevron.down")
                                                .font(.caption)
                                                .foregroundColor(.white.opacity(0.55))
                                        }
                                        .padding(.horizontal, 14)
                                        .padding(.vertical, 12)
                                        .background(.ultraThinMaterial)
                                        .clipShape(RoundedRectangle(cornerRadius: 12))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 12)
                                                .stroke(Color.white.opacity(0.14), lineWidth: 1)
                                        )
                                    }
                                    .buttonStyle(.plain)
                                    .accessibilityIdentifier("model_family_\(family.title)")

                                    if vm.expandedFamilyTitle == family.title {
                                        ForEach(family.models) { model in
                                            VStack(alignment: .leading, spacing: 6) {
                                                Text(vm.quantizationLabel(for: model))
                                                    .font(.caption.bold())
                                                    .foregroundColor(.white.opacity(0.72))
                                                    .padding(.horizontal, 4)

                                                ModelRowView(
                                                    model: model,
                                                    state: vm.downloadStates[model.id] ?? .notDownloaded,
                                                    isExpanded: vm.expandedModelId == model.id,
                                                    onDownload: { vm.startDownload(model) },
                                                    onPause:    { vm.pauseDownload(model.id) },
                                                    onResume:   { vm.resumeDownload(model.id) },
                                                    onDelete:   { vm.deleteModel(model.id) },
                                                    onExpand: {
                                                        // Opens and closes at once: no fade or slide.
                                                        var transaction = Transaction()
                                                        transaction.disablesAnimations = true
                                                        withTransaction(transaction) { vm.toggleExpand(model.id) }
                                                    },
                                                    onEditPromptTemplate: { editingTemplateModel = model }
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 24)
                    .padding(.bottom, 24)
                }
                .apolloTopScrollEdgeFade()
            }
        }
        .navigationTitle(settings.localized("ai_models"))
        .navigationBarTitleDisplayMode(.inline)
        .toolbarBackground(.hidden, for: .navigationBar)
        .apolloTopScrollEdgeHidden()
        .toolbar {
            // In the iPhone Duo vertical bar the buttons sit at the bottom, clear of
            // the category header that spans the top of the screen.
            if hasVerticalBar {
                ToolbarItem(placement: .bottomBar) {
                    backButton
                }
                if #available(iOS 26.0, *) {
                    ToolbarSpacer(.fixed, placement: .bottomBar)
                }
                ToolbarItem(placement: .bottomBar) {
                    importButton
                }
            } else {
                ToolbarItem(placement: .navigationBarLeading) {
                    backButton
                }
                ToolbarItem(placement: .navigationBarTrailing) {
                    importButton
                }
            }
        }
        .apolloReadsVerticalBar($hasVerticalBar)
        .apolloSheet(isPresented: $showImportSheet) {
            ImportExternalModelSheet(vm: vm)
                .environmentObject(settings)
        }
        .apolloSheet(item: $editingTemplateModel) { model in
            EditPromptTemplateSheet(model: model, vm: vm)
                .environmentObject(settings)
        }
        .onAppear {
            // States come from the saved record and each download's own updates: no file check on open.
            Task {
                vm.resumePendingDownloads()
            }
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .active {
                vm.resumeAutoResumableDownloads()
                vm.resumePendingDownloads()
            }
        }
    }
}

// MARK: - Category Tab
struct CategoryTab: View {
    @EnvironmentObject var settings: AppSettings
    let category: ModelCategory
    let isSelected: Bool
    let count: Int
    let onTap: () -> Void

    var body: some View {
        Button(action: onTap) {
            HStack(spacing: 6) {
                Text(settings.localized(category.titleKey))
                    .font(.subheadline.bold())
                Text("\(count)")
                    .font(.caption)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(isSelected ? Color.white.opacity(0.25) : Color.secondary.opacity(0.15))
                    .foregroundColor(isSelected ? .white : .secondary)
                    .clipShape(Capsule())
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(
                isSelected
                    ? AnyShapeStyle(
                        LinearGradient(
                            colors: [ApolloPalette.accentSoft, ApolloPalette.accentMuted],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    : AnyShapeStyle(.ultraThinMaterial)
            )
            .foregroundColor(isSelected ? .white : .white.opacity(0.78))
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(Color.white.opacity(isSelected ? 0.24 : 0.12), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }
}

// MARK: - Edit Prompt Template Sheet

struct EditPromptTemplateSheet: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss
    let model: AIModel
    @ObservedObject var vm: ModelDownloadViewModel

    @State private var promptTemplate: String = ""

    init(model: AIModel, vm: ModelDownloadViewModel) {
        self.model = model
        self.vm = vm
        _promptTemplate = State(initialValue: model.promptTemplate ?? "")
    }

    var body: some View {
        NavigationStack {
            ZStack {
                ApolloLiquidBackground()

                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        // Model info header
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(model.name)
                                    .font(.headline)
                                    .foregroundColor(.white)
                                Spacer()
                                Text(model.modelFormat.rawValue.uppercased())
                                    .font(.caption2.bold())
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(ApolloPalette.accentStrong.opacity(0.2))
                                    .foregroundColor(ApolloPalette.accentStrong)
                                    .clipShape(Capsule())
                            }
                            Text(model.url)
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.6))
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                        .padding(14)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.ultraThinMaterial)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.12), lineWidth: 1))

                        // Prompt template editor
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text(settings.localized("prompt_template"))
                                    .font(.caption.bold())
                                    .foregroundColor(.white.opacity(0.6))
                                Spacer()
                                if !promptTemplate.isEmpty {
                                    Button(settings.localized("clear")) {
                                        promptTemplate = ""
                                    }
                                    .font(.caption.bold())
                                    .foregroundColor(ApolloPalette.destructive)
                                }
                            }

                            HStack {
                                TextField(settings.localized("prompt_template_placeholder"), text: $promptTemplate, axis: .vertical)
                                    .lineLimit(5...15)
                                    .foregroundColor(.white)
                                    .font(.system(.subheadline, design: .monospaced))
                            }
                            .padding(12)
                            .background(.ultraThinMaterial)
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.white.opacity(0.1), lineWidth: 1))

                            Text(settings.localized("prompt_template_hint"))
                                .font(.caption2)
                                .foregroundColor(.white.opacity(0.45))
                        }

                        Spacer(minLength: 20)
                    }
                    .padding(20)
                }
            }
            .navigationTitle(settings.localized("edit_prompt_template"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading) {
                    Button(settings.localized("cancel")) {
                        dismiss()
                    }
                    .foregroundColor(.white)
                }
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button(settings.localized("save")) {
                        vm.updatePromptTemplate(for: model.id, promptTemplate: promptTemplate)
                        dismiss()
                    }
                    .bold()
                    .foregroundColor(.white)
                }
            }
        }
    }
}

// MARK: - Import External Model Sheet

struct ImportExternalModelSheet: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss
    @ObservedObject var vm: ModelDownloadViewModel

    @State private var modelName = ""
    @State private var selectedFileName = ""
    @State private var selectedFileURL: URL? = nil
    @State private var supportsVision = false
    @State private var supportsGpu = true
    @State private var supportsMtp = false
    @State private var projectorFileName = ""
    @State private var projectorFileURL: URL? = nil
    @State private var contextWindowSize = "4096"
    @State private var showFilePicker = false
    @State private var showProjectorPicker = false
    @State private var showError = false
    @State private var errorMessage = ""
    @State private var isImporting = false
    @State private var promptTemplate = ""
    @State private var modelFormat: ModelFormat = .gguf
    @State private var importKind: ModelImportKind = .gguf
    // Image tab: nil imports a Draw Things model; otherwise a LoRA, encoder or prompt file for an installed model.
    @State private var imageAddonKind: ImageExtra.Kind?
    @State private var imageAddonModelID = ""
    @State private var showAddonPicker = false
    @State private var drawThingsQuery = ""
    @State private var drawThingsModels: [DrawThingsCatalogEntry] = []
    @State private var selectedDrawThingsModel: DrawThingsCatalogEntry?
    @State private var isLoadingDrawThings = false
    @State private var hasLoadedDrawThingsCatalog = false
    @State private var drawThingsLoadID = UUID()
    @State private var drawThingsSizeModelID: String?
    @State private var drawThingsSize: Int64?
    @State private var isCheckingDrawThingsSize = false
    @State private var hfQuery = ""
    @State private var hfFiles: [HuggingFaceImportFile] = []
    @State private var isSearchingHuggingFace = false
    @State private var selectedHuggingFaceModel: HuggingFaceImportFile?
    @State private var selectedHuggingFaceProjector: HuggingFaceImportFile?

    @ViewBuilder
    private var importFormFields: some View {
        // Model name
        importField(label: settings.localized("model_name")) {
            TextField(settings.localized("model_name"), text: $modelName)
                .foregroundColor(.white)
        }

        Picker(settings.localized("model_format"), selection: $importKind) {
            ForEach(ModelImportKind.allCases) { kind in
                Text(settings.localized(kind.title)).tag(kind)
            }
        }
        .pickerStyle(.segmented)
        .disabled(isImporting)
        .onChange(of: importKind) { _, kind in
            imageAddonKind = nil
            if kind == .gguf { modelFormat = .gguf }
            if kind == .liteRT { modelFormat = .litertlm }
            selectedDrawThingsModel = nil
            drawThingsSize = nil
            selectedHuggingFaceModel = nil
            hfFiles = []
            selectedFileURL = nil
            selectedFileName = ""
            modelName = ""
            showError = false
            supportsVision = false
            projectorFileURL = nil
            projectorFileName = ""
            selectedHuggingFaceProjector = nil
        }

        // Image imports are full models only; add-ons (LoRA, encoders, prompt lists) are added in
        // Image Generator's Image modifiers, attached to the model they modify.
        if importKind == .image, let addonKind = imageAddonKind {
            imageAddonFields(addonKind)
        } else if importKind.isMedia {
            DrawThingsSearchPanel(
                query: $drawThingsQuery,
                selectedModel: $selectedDrawThingsModel,
                modelName: $modelName,
                models: drawThingsModels,
                kind: importKind,
                importedIDs: Set(vm.models.map(\.id)),
                isLoading: isLoadingDrawThings,
                downloadSize: drawThingsSize,
                isCheckingSize: isCheckingDrawThingsSize,
                onRefresh: { await loadDrawThingsCatalog() }
            )
            .id(importKind)
        } else {
            HuggingFaceSearchPanel(
                query: $hfQuery,
                files: $hfFiles,
                isSearching: $isSearchingHuggingFace,
                selectedModel: $selectedHuggingFaceModel,
                modelName: $modelName,
                modelFormat: modelFormat,
                onSearch: { await searchHuggingFace() }
            )

            // File import remains available alongside Hugging Face search.
            importField(label: modelFormat == .gguf ? "GGUF File" : "LiteRT-LM File") {
                Button { showFilePicker = true } label: { selectedFileRow }
                    .buttonStyle(.plain)
            }
            .fileImporter(isPresented: $showFilePicker, allowedContentTypes: [UTType.data], allowsMultipleSelection: false) { result in
                handleFileSelected(result: result)
            }

            // GGUF and .litertlm files declare their own context length.
            if modelFormat != .gguf && modelFormat != .litertlm {
                importField(label: settings.localized("context_window_size")) {
                    TextField("4096", text: $contextWindowSize)
                        .keyboardType(.numberPad)
                        .foregroundColor(.white)
                }
            }

            // Prompt template (optional)
            VStack(alignment: .leading, spacing: 6) {
                Text(settings.localized("prompt_template_optional"))
                    .font(.caption.bold())
                    .foregroundColor(.white.opacity(0.55))
                VStack(alignment: .leading, spacing: 4) {
                    glassRow {
                        TextField(settings.localized("prompt_template_placeholder"), text: $promptTemplate, axis: .vertical)
                            .lineLimit(3...6)
                            .foregroundColor(.white)
                            .font(.system(.caption, design: .monospaced))
                    }
                    Text(settings.localized("prompt_template_hint"))
                        .font(.caption2)
                        .foregroundColor(.white.opacity(0.4))
                }
            }
        }
    }

    @ViewBuilder
    private var visionSection: some View {
        // GGUF vision needs a projector file, so it is asked for; a .litertlm says itself whether it takes images and
        // audio and has an MTP drafter (read on import).
        if modelFormat == .gguf {
            glassRow {
                Text(settings.localized("supports_vision"))
                    .font(.subheadline)
                    .foregroundColor(.white)
                Spacer()
                Toggle("", isOn: $supportsVision)
                    .labelsHidden()
                    .tint(ApolloPalette.accentStrong)
            }
        }

        if modelFormat == .litertlm {
            glassRow {
                Text(settings.localized("supports_gpu"))
                    .font(.subheadline)
                    .foregroundColor(.white)
                Spacer()
                Toggle("", isOn: $supportsGpu)
                    .labelsHidden()
                    .tint(ApolloPalette.accentStrong)
            }
        }

        // Vision projector file picker (only GGUF needs a separate mmproj file)
        if modelFormat == .gguf && supportsVision {
            importField(label: "Vision Projector") {
                Button { showProjectorPicker = true } label: {
                    HStack(spacing: 10) {
                        Image(systemName: "camera.badge.plus")
                            .font(.system(size: 15, weight: .medium))
                            .foregroundColor(.white.opacity(0.7))
                        Text(projectorFileName.isEmpty ? (settings.localized("select") + " Vision Projector") : projectorFileName)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .foregroundColor(projectorFileName.isEmpty ? .white.opacity(0.5) : .white)
                        Spacer()
                        if !projectorFileName.isEmpty {
                            Image(systemName: "checkmark")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundColor(.white.opacity(0.7))
                        }
                    }
                }
                .buttonStyle(.plain)
            }
            .fileImporter(isPresented: $showProjectorPicker, allowedContentTypes: [UTType.data], allowsMultipleSelection: false) { result in
                handleProjectorSelected(result: result)
            }
        }

        // Show HF projectors when a GGUF model is selected (auto-enables vision on pick)
        if modelFormat == .gguf, let selectedRepo = selectedHuggingFaceModel?.repo {
            let projectorFiles = hfFiles.filter { $0.isProjector && $0.repo == selectedRepo }
            if !projectorFiles.isEmpty {
                ForEach(projectorFiles) { file in
                    Button {
                        selectedHuggingFaceProjector = file
                        projectorFileURL = nil
                        projectorFileName = file.path
                        supportsVision = true
                    } label: {
                        Text(file.path).lineLimit(1)
                    }
                    .font(.caption).foregroundColor(.white.opacity(0.8))
                }
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
    }

    var body: some View {
        NavigationStack {
            ZStack {
                ApolloLiquidBackground()

                ScrollView {
                    VStack(spacing: 14) {

                        importFormFields

                        if !importKind.isMedia { visionSection }

                        // Error message
                        if showError {
                            Text(errorMessage)
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.8))
                                .padding(12)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(.ultraThinMaterial)
                                .clipShape(RoundedRectangle(cornerRadius: 10))
                                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.white.opacity(0.12), lineWidth: 1))
                        }

                        Spacer(minLength: 20)
                    }
                    .padding(20)
                    .animation(.spring(response: 0.3), value: supportsVision)
                }
            }
            .task(id: importKind) {
                if importKind.isMedia && !hasLoadedDrawThingsCatalog {
                    await loadDrawThingsCatalog()
                }
            }
            .task(id: selectedDrawThingsModel?.id) {
                drawThingsSize = nil
                drawThingsSizeModelID = nil
                isCheckingDrawThingsSize = false
                guard let selected = selectedDrawThingsModel else { return }
                isCheckingDrawThingsSize = true
                let size = await DrawThingsCatalogClient.downloadSize(for: selected)
                guard !Task.isCancelled, selectedDrawThingsModel?.id == selected.id else { return }
                drawThingsSize = size
                drawThingsSizeModelID = selected.id
                isCheckingDrawThingsSize = false
            }
            .navigationTitle(settings.localized("import_external_model"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading) {
                    Button(settings.localized("cancel")) { dismiss() }
                        .foregroundColor(.white)
                }
                ToolbarItem(placement: .navigationBarTrailing) {
                    if isImporting {
                        ProgressView().tint(.white)
                    } else {
                        Button(settings.localized("import_model")) { performImport() }
                            .bold()
                            .foregroundColor(canImport ? .white : .white.opacity(0.35))
                            .disabled(!canImport)
                    }
                }
            }
        }
    }

    private var selectedFileRow: some View {
        HStack(spacing: 10) {
            Image(systemName: "doc.badge.plus")
                .font(.system(size: 15, weight: .medium))
                .foregroundColor(.white.opacity(0.7))
            Text(selectedFileName.isEmpty ? settings.localized("select_model_file") : selectedFileName)
                .lineLimit(1)
                .truncationMode(.middle)
                .foregroundColor(selectedFileName.isEmpty ? .white.opacity(0.5) : .white)
            Spacer()
            if !selectedFileName.isEmpty {
                Image(systemName: "checkmark")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.white.opacity(0.7))
            }
        }
    }

    private var installedImageModels: [AIModel] {
        ModelData.allModels().filter { $0.isDrawThingsImageGeneration && StableDiffusionBackend.isModelDownloaded(modelId: $0.id) }
    }

    @ViewBuilder
    private func imageAddonFields(_ kind: ImageExtra.Kind) -> some View {
        // LoRAs, encoders and embeddings are converted for one installed model's architecture.
        if !kind.isPromptResource {
            importField(label: settings.localized("select_model")) {
                Picker(settings.localized("select_model"), selection: $imageAddonModelID) {
                    ForEach(installedImageModels, id: \.id) { model in Text(model.name).tag(model.id) }
                }
                .pickerStyle(.menu)
                .tint(.white)
                .frame(maxWidth: .infinity, alignment: .leading)
                .disabled(isImporting || installedImageModels.isEmpty)
            }
        }
        importField(label: settings.localized(kind.label)) {
            Button { showAddonPicker = true } label: { selectedFileRow }
                .buttonStyle(.plain)
                .accessibilityIdentifier("import.imageFile")
        }
        .fileImporter(isPresented: $showAddonPicker, allowedContentTypes: [UTType.data], allowsMultipleSelection: false) { result in
            guard case .success(let urls) = result, let url = urls.first else { return }
            selectedFileURL = url
            selectedFileName = url.lastPathComponent
            if modelName.trimmingCharacters(in: .whitespaces).isEmpty {
                modelName = url.deletingPathExtension().lastPathComponent
            }
            showError = false
        }
        Text(settings.localized(kind.isPromptResource ? "image_extras_resource_hint" : "image_extras_ios_help"))
            .font(.caption)
            .foregroundColor(.white.opacity(0.55))
            .frame(maxWidth: .infinity, alignment: .leading)
            .onAppear {
                if !installedImageModels.contains(where: { $0.id == imageAddonModelID }) {
                    imageAddonModelID = installedImageModels.first?.id ?? ""
                }
            }
    }

    private func importImageAddon(_ kind: ImageExtra.Kind) {
        guard let url = selectedFileURL else { return }
        let name = modelName
        let modelID = kind.isPromptResource ? nil : imageAddonModelID
        isImporting = true
        showError = false
        Task {
            do {
                try await ImageExtrasStore.shared.importFile(url, kind: kind, modelID: modelID, name: name)
                isImporting = false
                dismiss()
            } catch {
                NSLog("[ImageExtras] Import failed: %@", error.localizedDescription)
                isImporting = false
                showError = true
                errorMessage = settings.localized("image_extras_invalid")
            }
        }
    }

    @ViewBuilder
    private func importField<Content: View>(label: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label)
                .font(.caption.bold())
                .foregroundColor(.white.opacity(0.55))
            glassRow { content() }
        }
    }

    @ViewBuilder
    private func glassRow<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        HStack { content() }
            .padding(12)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.white.opacity(0.1), lineWidth: 1))
    }

    private var canImport: Bool {
        if importKind == .image, let kind = imageAddonKind {
            return selectedFileURL != nil
                && !modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                && (kind.isPromptResource || !imageAddonModelID.isEmpty)
        }
        if importKind.isMedia {
            return selectedDrawThingsModel != nil
                && drawThingsSizeModelID == selectedDrawThingsModel?.id
                && !isCheckingDrawThingsSize
                && !modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        return !modelName.trimmingCharacters(in: .whitespaces).isEmpty
            && (selectedFileURL != nil || selectedHuggingFaceModel != nil)
            && (!supportsVision || projectorFileURL != nil || selectedHuggingFaceProjector != nil)
    }

    private func handleFileSelected(result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let url = urls.first else { return }
            let ext = url.pathExtension.lowercased()
            guard ext == modelFormat.rawValue else {
                showError = true
                errorMessage = settings.localized("unsupported_file_format")
                return
            }
            if modelFormat == .gguf && url.lastPathComponent.lowercased().contains("mmproj") {
                showError = true
                errorMessage = "Select the main GGUF model file here, not the mmproj vision projector."
                selectedFileURL = nil
                selectedFileName = ""
                return
            }
            selectedFileURL = url
            let name = url.lastPathComponent
            selectedFileName = name.count > 40 ? String(name.prefix(37)) + "..." : name
            showError = false
        case .failure:
            break
        }
    }

    private func handleProjectorSelected(result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let url = urls.first else { return }
            guard url.pathExtension.lowercased() == "gguf" else {
                showError = true
                errorMessage = settings.localized("unsupported_file_format")
                return
            }
            guard url.lastPathComponent.lowercased().contains("mmproj") else {
                showError = true
                errorMessage = "Select the mmproj GGUF file as the vision projector."
                projectorFileURL = nil
                projectorFileName = ""
                return
            }
            projectorFileURL = url
            let name = url.lastPathComponent
            projectorFileName = name.count > 40 ? String(name.prefix(37)) + "..." : name
            showError = false
        case .failure:
            break
        }
    }

    /// The context length an imported file declares: a GGUF's header, or what LiteRT-LM reads from a .litertlm.
    nonisolated private static func importedContextLength(format: ModelFormat, file: URL) -> Int? {
        switch format {
        case .gguf: return GGUFLayerLimits.readContextLength(from: file)
        #if canImport(LiteRTLM)
        case .litertlm: return LiteRTLMBackend.maxContextTokens(path: file.path)
        #endif
        default: return nil
        }
    }

    private func performImport() {
        if importKind == .image, let kind = imageAddonKind {
            importImageAddon(kind)
            return
        }
        if importKind.isMedia {
            importDrawThingsModel()
            return
        }
        let name = modelName.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty, selectedFileURL != nil || selectedHuggingFaceModel != nil else { return }

        if vm.models.contains(where: { $0.name == name }) {
            showError = true
            errorMessage = String(format: settings.localized("model_name_already_exists"), name)
            return
        }

        // Remote GGUF and .litertlm files give their context length after download; the app reads it then.
        let contextSize = modelFormat == .gguf || modelFormat == .litertlm ? 4096 : (Int(contextWindowSize) ?? 4096)
        let templateValue = promptTemplate.trimmingCharacters(in: .whitespacesAndNewlines)

        let modelId = name.lowercased()
            .replacingOccurrences(of: " ", with: "_")
            .filter { $0.isLetter || $0.isNumber || $0 == "_" }
            + "_custom"

        if let remoteModel = selectedHuggingFaceModel {
            var additionalURLs: [String] = []
            if supportsVision, let remoteProjector = selectedHuggingFaceProjector {
                additionalURLs.append(remoteProjector.downloadURL.absoluteString)
            }
            let format = modelFormat
            let projectorSize = selectedHuggingFaceProjector?.size ?? 0
            let askedVision = supportsVision
            let askedMtp = supportsMtp
            let gpu = supportsGpu
            isImporting = true
            Task {
                // A .litertlm's header says whether it takes images and audio and has an MTP drafter: read it before
                // the download so the model shows its capabilities from the start (the context size follows after).
                let header = format == .litertlm ? await LiteRTLMHeader.remoteInfo(url: remoteModel.downloadURL) : nil
                let vision = header?.vision ?? askedVision
                let audio = header?.audio ?? false
                let model = AIModel(
                    id: modelId,
                    name: name,
                    description: "Imported \(format == .gguf ? "GGUF" : "LiteRT-LM") model",
                    url: remoteModel.downloadURL.absoluteString,
                    category: vision || audio ? .multimodal : .text,
                    sizeBytes: remoteModel.size + projectorSize,
                    source: "Custom",
                    supportsVision: vision,
                    supportsAudio: audio,
                    supportsThinking: header?.thinking ?? false,
                    supportsGpu: gpu,
                    supportsMtp: format == .litertlm ? (header?.mtp ?? askedMtp) : true,
                    requirements: ModelRequirements(minRamGB: max(2, Int(remoteModel.size / 1_073_741_824) + 1), recommendedRamGB: max(4, Int(remoteModel.size / 1_073_741_824) + 2)),
                    contextWindowSize: contextSize,
                    modelFormat: format,
                    additionalFiles: additionalURLs,
                    promptTemplate: templateValue.isEmpty ? nil : templateValue
                )
                isImporting = false
                if vm.addExternalModel(model) {
                    vm.downloadStates[model.id] = .notDownloaded
                    vm.startDownload(model)
                    dismiss()
                } else {
                    showError = true
                    errorMessage = String(format: settings.localized("model_name_already_exists"), name)
                }
            }
            return
        }

        // Local file import
        isImporting = true
        Task {
            let importDir = ModelDownloadViewModel.customModelDirectory(for: modelId)
            try? FileManager.default.createDirectory(at: importDir, withIntermediateDirectories: true)

            let sourceURL = selectedFileURL!
            let destFile = importDir.appendingPathComponent(sourceURL.lastPathComponent)
            try? FileManager.default.removeItem(at: destFile)
            do {
                let accessing = sourceURL.startAccessingSecurityScopedResource()
                defer { if accessing { sourceURL.stopAccessingSecurityScopedResource() } }
                try FileManager.default.copyItem(at: sourceURL, to: destFile)
            } catch {
                await MainActor.run {
                    isImporting = false
                    showError = true
                    errorMessage = "Failed to copy model file: \(error.localizedDescription)"
                }
                return
            }

            let fileSize = (try? FileManager.default.attributesOfItem(atPath: destFile.path)[.size] as? Int64) ?? 0

            // A .litertlm says itself whether it takes images and audio, has an MTP drafter and how much context it
            // holds; the dialog asks only for GGUF vision (which needs a projector file).
            var vision = supportsVision
            var audio = false
            var mtp = modelFormat == .litertlm ? supportsMtp : true
            var thinking = false
            var fileContext = Self.importedContextLength(format: modelFormat, file: destFile)
            #if canImport(LiteRTLM)
            if modelFormat == .litertlm, let info = LiteRTLMBackend.fileInfo(path: destFile.path) {
                vision = info.vision
                audio = info.audio
                mtp = info.mtp
                thinking = info.thinking
                fileContext = info.contextTokens ?? fileContext
            }
            #endif

            let model = AIModel(
                id: modelId,
                name: name,
                description: "Imported \(modelFormat == .gguf ? "GGUF" : "LiteRT-LM") model",
                url: destFile.path,
                category: vision || audio ? .multimodal : .text,
                sizeBytes: fileSize,
                source: "Custom",
                supportsVision: vision,
                supportsAudio: audio,
                supportsThinking: thinking,
                supportsGpu: supportsGpu,
                supportsMtp: mtp,
                requirements: ModelRequirements(minRamGB: max(2, Int(fileSize / 1_073_741_824) + 1), recommendedRamGB: max(4, Int(fileSize / 1_073_741_824) + 2)),
                contextWindowSize: fileContext ?? contextSize,
                modelFormat: modelFormat,
                additionalFiles: [],
                promptTemplate: templateValue.isEmpty ? nil : templateValue
            )

            await MainActor.run {
                let success = vm.addExternalModel(model)
                if success {
                    if supportsVision, let projURL = projectorFileURL {
                        let pAccessing = projURL.startAccessingSecurityScopedResource()
                        defer { if pAccessing { projURL.stopAccessingSecurityScopedResource() } }
                        vm.importVisionProjector(for: modelId, fileName: projURL.lastPathComponent, from: projURL)
                    }
                    isImporting = false
                    dismiss()
                } else {
                    isImporting = false
                    showError = true
                    errorMessage = String(format: settings.localized("model_name_already_exists"), name)
                }
            }
        }
    }

    private func loadDrawThingsCatalog() async {
        let loadID = UUID()
        drawThingsLoadID = loadID
        isLoadingDrawThings = true
        defer {
            if drawThingsLoadID == loadID { isLoadingDrawThings = false }
        }
        if drawThingsModels.isEmpty { drawThingsModels = DrawThingsCatalogClient.builtinModels() }
        do {
            let models = try await DrawThingsCatalogClient.load()
            guard !Task.isCancelled, drawThingsLoadID == loadID else { return }
            drawThingsModels = models
            hasLoadedDrawThingsCatalog = true
            showError = false
        } catch is CancellationError {
        } catch {
            guard !Task.isCancelled, drawThingsLoadID == loadID else { return }
            showError = true
            errorMessage = settings.localized("drawthings_catalog_load_error") + " " + error.localizedDescription
        }
    }

    private func importDrawThingsModel() {
        guard let entry = selectedDrawThingsModel, canImport else { return }
        let name = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !vm.models.contains(where: { $0.id == entry.id || $0.name == name }) else {
            showError = true
            errorMessage = String(format: settings.localized("model_name_already_exists"), name)
            return
        }
        do {
            try DrawThingsCatalogClient.register(entry, catalog: drawThingsModels)
            let size = drawThingsSize ?? 0
            let model = AIModel(
                id: entry.id, name: name,
                description: entry.specification.note ?? entry.name,
                url: "https://static.libnnc.org/" + entry.id,
                category: entry.isVideo ? .videoGeneration : .imageGeneration,
                sizeBytes: size, source: "Draw Things",
                supportsVision: false, supportsAudio: false, supportsThinking: false,
                supportsGpu: true,
                requirements: ModelRequirements(minRamGB: 0, recommendedRamGB: 0),
                contextWindowSize: 0, modelFormat: .drawthings
            )
            if vm.addDrawThingsModel(model) { dismiss() }
        } catch {
            showError = true
            errorMessage = error.localizedDescription
        }
    }

    private func searchHuggingFace() async {
        isSearchingHuggingFace = true
        defer { isSearchingHuggingFace = false }
        let kind = importKind
        do {
            let files = try await HuggingFaceImportClient.search(query: hfQuery, format: modelFormat, token: huggingFaceToken)
            guard importKind == kind else { return }
            hfFiles = files
        } catch {
            guard importKind == kind else { return }
            showError = true
            errorMessage = error.localizedDescription
        }
    }

    private var huggingFaceToken: String? {
        settings.effectiveHfToken
    }

    private func downloadHuggingFaceFile(_ file: HuggingFaceImportFile, to destination: URL) async throws {
        var currentToken: String? = nil // Try without token first
        while true {
            var request = URLRequest(url: file.downloadURL)
            if let currentToken { request.setValue("Bearer \(currentToken)", forHTTPHeaderField: "Authorization") }
            let (temporaryURL, response) = try await URLSession.shared.download(for: request)
            if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                if (http.statusCode == 401 || http.statusCode == 403) && currentToken == nil, let huggingFaceToken {
                    // Gated repo: retry with token
                    currentToken = huggingFaceToken
                    continue
                }
                if http.statusCode == 401 || http.statusCode == 403 {
                    throw NSError(domain: "HuggingFace", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "Access denied (HTTP \(http.statusCode)). This model may be gated — set a Hugging Face token in Settings."])
                }
                throw NSError(domain: "HuggingFace", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "Download failed (HTTP \(http.statusCode))"])
            }
            try FileManager.default.moveItem(at: temporaryURL, to: destination)
            break
        }
    }
}

private struct HuggingFaceImportFile: Identifiable {
    let repo: String
    let path: String
    let size: Int64
    var id: String { "\(repo)/\(path)" }
    var isProjector: Bool { path.lowercased().contains("mmproj") || path.lowercased().contains("projector") }
    var sizeLabel: String { ByteCountFormatter.string(fromByteCount: size, countStyle: .file) }
    var downloadURL: URL { URL(string: "https://huggingface.co/\(repo)/resolve/main/\(path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed)!)")! }
}

private struct HuggingFaceSearchPanel: View {
    @EnvironmentObject private var settings: AppSettings
    @Binding var query: String
    @Binding var files: [HuggingFaceImportFile]
    @Binding var isSearching: Bool
    @Binding var selectedModel: HuggingFaceImportFile?
    @Binding var modelName: String
    let modelFormat: ModelFormat
    let onSearch: () async -> Void

    @State private var currentPage = 0
    private let pageSize = 10

    private var nonProjectorFiles: [HuggingFaceImportFile] { files.filter { !$0.isProjector } }
    private var totalPages: Int { max(1, Int(ceil(Double(nonProjectorFiles.count) / Double(pageSize)))) }
    private var pagedFiles: [HuggingFaceImportFile] {
        let start = currentPage * pageSize
        let end = min(start + pageSize, nonProjectorFiles.count)
        guard start < nonProjectorFiles.count else { return [] }
        return Array(nonProjectorFiles[start..<end])
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(settings.localized("search_huggingface"))
                .font(.caption.bold()).foregroundColor(.white.opacity(0.55))
            HStack {
                TextField(settings.localized("search_huggingface_placeholder"), text: $query)
                    .foregroundColor(.white)
                    .submitLabel(.search)
                    .onSubmit {
                        guard !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !isSearching else { return }
                        Task {
                            currentPage = 0
                            await onSearch()
                        }
                    }
                Button {
                    Task {
                        currentPage = 0
                        await onSearch()
                    }
                } label: {
                    if isSearching { ProgressView().tint(.white) }
                    else { Image(systemName: "magnifyingglass") }
                }
                .disabled(query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isSearching)
            }
            .padding(12).background(.ultraThinMaterial).clipShape(RoundedRectangle(cornerRadius: 10))
            if !nonProjectorFiles.isEmpty {
                Text(settings.localized("huggingface_results"))
                    .font(.caption).foregroundColor(.white.opacity(0.55))
                ForEach(pagedFiles) { file in
                    Button {
                        selectedModel = file
                        modelName = file.path.replacingOccurrences(of: ".\(modelFormat.rawValue)", with: "")
                    } label: {
                        HStack { Text("\(file.repo)/\(file.path)").lineLimit(1); Spacer(); Text(file.sizeLabel).font(.caption) }
                            .foregroundColor(selectedModel?.id == file.id ? ApolloPalette.accentStrong : .white)
                    }
                    .buttonStyle(.plain)
                }
                if totalPages > 1 {
                    HStack {
                        Button { currentPage -= 1 } label: { Text("‹").foregroundColor(.white) }
                            .disabled(currentPage <= 0)
                        Spacer()
                        Text("\(currentPage + 1) / \(totalPages)")
                            .font(.caption).foregroundColor(.white.opacity(0.7))
                        Spacer()
                        Button { currentPage += 1 } label: { Text("›").foregroundColor(.white) }
                            .disabled(currentPage >= totalPages - 1)
                    }
                    .padding(.top, 4)
                }
            }
        }
    }
}

private enum HuggingFaceImportClient {
    private struct Repo: Decodable { let id: String }
    private struct TreeEntry: Decodable { let path: String; let size: Int64?; let type: String? }
    static func search(query: String, format: ModelFormat, token: String?) async throws -> [HuggingFaceImportFile] {
        let libraryFilter = format == .litertlm ? "litert-lm" : format.rawValue
        var request = URLRequest(url: URL(string: "https://huggingface.co/api/models?search=\(query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? query)&filter=\(libraryFilter)&limit=20")!)
        var (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, (http.statusCode == 401 || http.statusCode == 403), let token {
            // Gated/protected query: retry with token
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            (data, response) = try await URLSession.shared.data(for: request)
        }
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else { throw URLError(.badServerResponse) }
        let repos = try JSONDecoder().decode([Repo].self, from: data)
        var results: [HuggingFaceImportFile] = []
        for repo in repos {
            var treeRequest = URLRequest(url: URL(string: "https://huggingface.co/api/models/\(repo.id)/tree/main?recursive=true&expand=true")!)
            var treeResult = try? await URLSession.shared.data(for: treeRequest)
            if let (_, treeResp) = treeResult, let treeHTTP = treeResp as? HTTPURLResponse, (treeHTTP.statusCode == 401 || treeHTTP.statusCode == 403), let token {
                treeRequest.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
                treeResult = try? await URLSession.shared.data(for: treeRequest)
            }
            guard let (treeData, treeResponse) = treeResult, let treeHTTP = treeResponse as? HTTPURLResponse, (200...299).contains(treeHTTP.statusCode), let entries = try? JSONDecoder().decode([TreeEntry].self, from: treeData) else { continue }
            results += entries.filter { $0.type == "file" && $0.path.lowercased().hasSuffix(".\(format.rawValue)") }.map { HuggingFaceImportFile(repo: repo.id, path: $0.path, size: $0.size ?? 0) }
        }
        return results.sorted { $0.size < $1.size }
    }
}

private enum ModelImportKind: String, CaseIterable, Identifiable {
    case gguf, liteRT, image, video
    var id: String { rawValue }
    var title: String {
        switch self {
        case .gguf: return "GGUF"
        case .liteRT: return "LiteRT-LM"
        case .image: return "import_image_tab"
        case .video: return "import_video_tab"
        }
    }
    var isMedia: Bool { self == .image || self == .video }
}

private struct DrawThingsCatalogEntry: Identifiable {
    let specification: ModelZoo.Specification
    var id: String { specification.file }
    var name: String { specification.name }
    var isVideo: Bool {
        ImageGeneratorUtils.isVideoModel(specification.version)
    }
    func matches(_ query: String) -> Bool {
        let terms = query.lowercased().split(whereSeparator: { $0.isWhitespace })
        let text = [name, id, specification.huggingFaceLink ?? "", specification.version.rawValue]
            .joined(separator: " ").lowercased()
        return terms.allSatisfy { text.contains($0) }
    }
}

@MainActor
private enum DrawThingsCatalogClient {
    private static func decode(_ data: Data) throws -> [DrawThingsCatalogEntry] {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode([FailableDecodable<ModelZoo.Specification>].self, from: data)
            .compactMap(\.value)
            .filter { $0.remoteApiModelConfig == nil && validFiles(for: $0) }
            .map { DrawThingsCatalogEntry(specification: $0) }
    }

    private static func validFiles(for specification: ModelZoo.Specification) -> Bool {
        ModelZoo.filesToDownload(specification).allSatisfy { item in
            !item.file.isEmpty && item.file != "." && item.file != ".."
                && !item.file.contains("/") && !item.file.contains("\\")
        }
    }

    static func builtinModels() -> [DrawThingsCatalogEntry] {
        var entries = ModelZoo.availableSpecifications
            .filter { $0.remoteApiModelConfig == nil && validFiles(for: $0) }
            .map { DrawThingsCatalogEntry(specification: $0) }
        if let url = Bundle.main.url(forResource: "models", withExtension: "json"),
           let data = try? Data(contentsOf: url), let bundled = try? decode(data) {
            entries += bundled
        }
        return merge(entries)
    }

    static func load() async throws -> [DrawThingsCatalogEntry] {
        let url = URL(string: "https://models.drawthings.ai/models.json")!
        let (data, response) = try await URLSession.shared.data(from: url)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        let remote = try decode(data)
        guard !remote.isEmpty else { throw URLError(.cannotParseResponse) }
        return merge(builtinModels() + remote)
    }

    private static func merge(_ entries: [DrawThingsCatalogEntry]) -> [DrawThingsCatalogEntry] {
        var byFile: [String: DrawThingsCatalogEntry] = [:]
        for entry in entries { byFile[entry.id] = entry }
        return byFile.values.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    private static var fileSizes: [String: Int64] = [:]
    private static var fileSizeTasks: [String: Task<Int64?, Never>] = [:]

    private static func fileSize(_ file: String) async -> Int64? {
        if let size = fileSizes[file] { return size }
        if let task = fileSizeTasks[file] { return await task.value }
        let task = Task<Int64?, Never> {
            guard let url = URL(string: "https://static.libnnc.org/" + file) else { return nil }
            var request = URLRequest(url: url)
            request.httpMethod = "HEAD"
            request.setValue("bytes=0-0", forHTTPHeaderField: "Range")
            request.setValue("LLMHub", forHTTPHeaderField: "User-Agent")
            request.timeoutInterval = 15
            guard let (_, response) = try? await URLSession.shared.data(for: request),
                  let http = response as? HTTPURLResponse,
                  (200...299).contains(http.statusCode) else { return nil }
            // A ranged HEAD can return Content-Length: 1. Content-Range carries
            // the complete checkpoint size, without transferring model data.
            if let range = http.value(forHTTPHeaderField: "Content-Range"),
               let total = range.split(separator: "/").last,
               let size = Int64(total), size > 0 {
                return size
            }
            guard http.statusCode == 200,
                  let value = http.value(forHTTPHeaderField: "Content-Length"),
                  let size = Int64(value), size > 0 else { return nil }
            return size
        }
        fileSizeTasks[file] = task
        let size = await task.value
        fileSizeTasks[file] = nil
        if let size { fileSizes[file] = size }
        return size
    }

    static func downloadSize(for entry: DrawThingsCatalogEntry) async -> Int64? {
        let files = Set(ModelZoo.filesToDownload(entry.specification).map(\.file))
        return await withTaskGroup(of: Int64?.self) { group in
            for file in files {
                group.addTask { await fileSize(file) }
            }
            var total: Int64 = 0
            var complete = true
            for await size in group {
                if let size { total += size } else { complete = false }
            }
            return complete ? total : nil
        }
    }

    /// Save the SDK's own metadata alongside the imported app entry so offline
    /// downloads, dependency checks, and generation still work after relaunch.
    static func register(_ entry: DrawThingsCatalogEntry, catalog: [DrawThingsCatalogEntry]) throws {
        var specifications = [entry.specification]
        var seen = Set([entry.id])
        var index = 0
        while index < specifications.count {
            if let refiner = specifications[index].defaultRefiner,
               seen.insert(refiner).inserted,
               let dependency = catalog.first(where: { $0.id == refiner }) {
                specifications.append(dependency.specification)
            }
            index += 1
        }
        for specification in specifications {
            ModelZoo.appendCustomSpecification(specification)
        }
        let url = ModelZoo.persistentModelsDirectory().appendingPathComponent("custom.json")
        let saved = try decode(Data(contentsOf: url))
        guard specifications.allSatisfy({ specification in saved.contains { $0.id == specification.file } }) else {
            throw URLError(.cannotWriteToFile)
        }
    }
}

private struct DrawThingsSearchPanel: View {
    @EnvironmentObject private var settings: AppSettings
    @Binding var query: String
    @Binding var selectedModel: DrawThingsCatalogEntry?
    @Binding var modelName: String
    let models: [DrawThingsCatalogEntry]
    let kind: ModelImportKind
    let importedIDs: Set<String>
    let isLoading: Bool
    let downloadSize: Int64?
    let isCheckingSize: Bool
    let onRefresh: () async -> Void
    @State private var currentPage = 0
    @State private var resultSizes: [String: Int64] = [:]
    @State private var unavailableSizes: Set<String> = []
    private let pageSize = 10

    private var results: [DrawThingsCatalogEntry] {
        models.filter { $0.isVideo == (kind == .video) && $0.matches(query) }
    }
    private var totalPages: Int { max(1, (results.count + pageSize - 1) / pageSize) }
    private var page: [DrawThingsCatalogEntry] {
        Array(results.dropFirst(currentPage * pageSize).prefix(pageSize))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(settings.localized("search_drawthings"))
                .font(.caption.bold()).foregroundColor(.white.opacity(0.55))
            HStack {
                TextField(settings.localized("search_drawthings_placeholder"), text: $query)
                    .foregroundColor(.white)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .submitLabel(.search)
                Button { Task { await onRefresh() } } label: {
                    if isLoading { ProgressView().tint(.white) }
                    else { Image(systemName: "arrow.clockwise") }
                }
                .accessibilityLabel(settings.localized("refresh_drawthings_catalog"))
                .disabled(isLoading)
            }
            .padding(12).background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 10))

            if results.isEmpty && !isLoading {
                Text(settings.localized("drawthings_no_results"))
                    .font(.caption).foregroundColor(.white.opacity(0.65))
            } else {
                Text(String(format: settings.localized("drawthings_result_count"), results.count))
                    .font(.caption).foregroundColor(.white.opacity(0.55))
            }
            ForEach(page) { entry in
                Button {
                    selectedModel = entry
                    modelName = entry.name
                } label: {
                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(entry.name).font(.subheadline).multilineTextAlignment(.leading)
                            Text(entry.id).font(.caption2).foregroundColor(.white.opacity(0.5))
                                .lineLimit(1).truncationMode(.middle)
                        }
                        Spacer(minLength: 0)
                        if let size = resultSizes[entry.id] {
                            Text(ByteCountFormatter.string(fromByteCount: size, countStyle: .file))
                                .font(.caption).fixedSize(horizontal: true, vertical: false)
                        } else if unavailableSizes.contains(entry.id) {
                            Text(settings.localized("drawthings_size_unknown"))
                                .font(.caption2).multilineTextAlignment(.trailing)
                        } else {
                            ProgressView().tint(.white)
                                .accessibilityLabel(settings.localized("drawthings_checking_size"))
                        }
                        if importedIDs.contains(entry.id) {
                            Text(settings.localized("drawthings_already_added")).font(.caption)
                        } else if selectedModel?.id == entry.id {
                            Image(systemName: "checkmark.circle.fill")
                        }
                    }
                    .foregroundColor(selectedModel?.id == entry.id ? ApolloPalette.accentStrong : .white)
                    .padding(12).background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }
                .buttonStyle(.plain)
                .disabled(importedIDs.contains(entry.id))
                .task(id: entry.id) {
                    guard resultSizes[entry.id] == nil else { return }
                    let size = await DrawThingsCatalogClient.downloadSize(for: entry)
                    guard !Task.isCancelled else { return }
                    if let size {
                        resultSizes[entry.id] = size
                        unavailableSizes.remove(entry.id)
                    } else {
                        unavailableSizes.insert(entry.id)
                    }
                }
            }
            if totalPages > 1 {
                HStack {
                    Button { currentPage -= 1 } label: { Image(systemName: "chevron.left") }
                        .disabled(currentPage == 0)
                    Spacer()
                    Text("\(currentPage + 1) / \(totalPages)").font(.caption)
                    Spacer()
                    Button { currentPage += 1 } label: { Image(systemName: "chevron.right") }
                        .disabled(currentPage >= totalPages - 1)
                }
                .foregroundColor(.white)
            }
            if let selectedModel {
                VStack(alignment: .leading, spacing: 8) {
                    Text(selectedModel.name).font(.subheadline.bold())
                    if isCheckingSize {
                        HStack {
                            ProgressView().tint(.white)
                            Text(settings.localized("drawthings_checking_size"))
                        }
                    } else if let downloadSize {
                        Text(settings.localized("drawthings_download_size") + ": " + ByteCountFormatter.string(fromByteCount: downloadSize, countStyle: .file))
                    } else {
                        Text(settings.localized("drawthings_size_unknown"))
                    }
                    Text(settings.localized("drawthings_dependencies_hint"))
                        .foregroundColor(.white.opacity(0.65))
                    if let note = selectedModel.specification.note, !note.isEmpty {
                        Text(.init(note)).foregroundColor(.white.opacity(0.75))
                    }
                }
                .font(.caption)
                .padding(12).frame(maxWidth: .infinity, alignment: .leading)
                .background(.ultraThinMaterial).clipShape(RoundedRectangle(cornerRadius: 10))
            }
        }
        .onChange(of: query) { _, _ in currentPage = 0 }
        .onChange(of: models.count) { _, _ in currentPage = min(currentPage, totalPages - 1) }
    }
}

private extension View {
    /// Download screen actions in the app's palette: Liquid Glass on iOS 26 and later (prominent ones tinted with the
    /// colour, the others clear glass with coloured text), material before.
    @ViewBuilder
    func modelActionGlass(tint: Color, prominent: Bool = false) -> some View {
        let shape = RoundedRectangle(cornerRadius: 10, style: .continuous)
        if #available(iOS 26.0, *) {
            foregroundStyle(prominent ? Color.white : tint)
                .glassEffect(prominent ? .regular.tint(tint.opacity(0.6)).interactive() : .regular.interactive(), in: shape)
        } else {
            foregroundStyle(prominent ? Color.white : tint)
                .background(prominent ? AnyShapeStyle(tint.opacity(0.5)) : AnyShapeStyle(.ultraThinMaterial), in: shape)
        }
    }
}


/// Reads image, audio, MTP and thinking support of a remote .litertlm from its first 256 KB (header and chat template,
/// one range request), before the file is downloaded. The header names each section's model type (tf_lite_vision_encoder, tf_lite_audio_encoder_hw,
/// tf_lite_mtp_drafter, ...). The context size needs the whole file, so it is read after the download.
enum LiteRTLMHeader {
    struct Info: Sendable {
        let vision: Bool
        let audio: Bool
        let mtp: Bool
        let thinking: Bool
    }

    static func remoteInfo(url: URL) async -> Info? {
        var request = URLRequest(url: url, timeoutInterval: 15)
        request.setValue("bytes=0-262143", forHTTPHeaderField: "Range")
        guard let (data, _) = try? await URLSession.shared.data(for: request) else { return nil }
        return info(from: data.prefix(262_144))
    }

    /// "LITERTLM", then the header's end offset (little-endian UInt64) at byte 24.
    static func info(from data: Data) -> Info? {
        let bytes = [UInt8](data)
        guard bytes.count >= 32, String(bytes: bytes[0..<8], encoding: .ascii) == "LITERTLM" else { return nil }
        var end: UInt64 = 0
        for i in 0..<8 { end |= UInt64(bytes[24 + i]) << (8 * UInt64(i)) }
        guard end > 32, end <= UInt64(bytes.count) else { return nil }
        let header = String(decoding: bytes[32..<Int(end)].map { $0 < 128 ? $0 : 32 }, as: UTF8.self).lowercased()
        return Info(vision: header.contains("vision_encoder"), audio: header.contains("audio_encoder"),
                    mtp: header.contains("mtp_drafter"), thinking: hasThinkingSwitch(data))
    }

    /// The chat template switches thinking with enable_thinking (Gemma 4, LFM3): the switch LiteRT-LM's
    /// ThinkingConfig sets, so turning thinking off stops the model thinking.
    static func hasThinkingSwitch(_ start: Data) -> Bool {
        start.range(of: Data("enable_thinking".utf8)) != nil
    }
}
