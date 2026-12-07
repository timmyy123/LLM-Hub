import SwiftUI
import UIKit
@preconcurrency import MediaGenerationKit

// MARK: - Storage model

/// Text shown for a storage entry: a localization key, a literal (a model or file name), or a file count.
enum StorageText: Sendable, Hashable {
    case key(String)
    case verbatim(String)
    case fileCount(Int)
}

enum StorageGroupKind: String, CaseIterable, Identifiable, Sendable {
    case models, partial, imported, unused, generated, caches, appData

    var id: String { rawValue }

    var titleKey: String {
        switch self {
        case .models: return "storage_group_models"
        case .partial: return "storage_group_partial"
        case .imported: return "storage_group_imported"
        case .unused: return "storage_group_unused"
        case .generated: return "storage_group_generated"
        case .caches: return "storage_group_caches"
        case .appData: return "storage_group_app_data"
        }
    }

    var icon: String {
        switch self {
        case .models: return "cpu"
        case .partial: return "arrow.down.circle"
        case .imported: return "square.and.arrow.down.on.square"
        case .unused: return "questionmark.folder"
        case .generated: return "sparkles"
        case .caches: return "clock.arrow.circlepath"
        case .appData: return "lock"
        }
    }

    var footerKey: String? {
        switch self {
        case .partial: return "storage_footer_partial"
        case .unused: return "storage_footer_unused"
        case .caches: return "storage_footer_caches"
        case .appData: return "storage_footer_app_data"
        default: return nil
        }
    }

    /// Chat history, memory and settings are only shown, never deleted here.
    var canDelete: Bool { self != .appData }
}

enum StorageMediaKind: Sendable { case audio, video, image }

/// One generated track, video or image, listed under its item when the item is expanded.
struct StorageMediaFile: Identifiable, Sendable, Hashable {
    let url: URL
    let kind: StorageMediaKind
    let date: Date
    let bytes: Int64
    var id: String { url.path }
}

struct StorageItem: Identifiable, Sendable {
    enum MediaSearchKind: Sendable { case photos, audio, videoMoments }

    enum Deletion: Sendable {
        /// A catalog or imported model, deleted through ModelDownloadViewModel.deleteModel so the saved download
        /// record and the completed-imports list stay right. `leftovers` are older copies of an import that
        /// deleteModel does not know about.
        case model(id: String, leftovers: [URL])
        /// An image add-on (LoRA, encoder, ...), removed through ImageExtrasStore.
        case imageAddon(id: String)
        /// Plain files and folders: `paths` are removed.
        case files
        /// The LiteRT-LM compiled cache: removed only while no LiteRT-LM model is loaded.
        case liteRTCache
        /// `paths` plus the shared URL cache.
        case otherCaches
        /// A media search feature's index and added items, cleared through the feature's own "clear all".
        case mediaSearch(MediaSearchKind)
        /// Shown only.
        case none
    }

    let id: String
    let icon: String
    let title: StorageText
    let subtitle: [StorageText]
    let bytes: Int64
    /// What deleting removes (for files and caches) and what the size counts.
    let paths: [URL]
    let deletion: Deletion
    /// Generated music, videos and images: the files, newest first, which the row expands to show.
    var media: [StorageMediaFile] = []

    var isDeletable: Bool {
        if case .none = deletion { return false }
        return true
    }
}

struct StorageGroup: Sendable {
    let kind: StorageGroupKind
    let items: [StorageItem]
    /// Files shared by several items (Draw Things text encoders) are counted once.
    let bytes: Int64
}

/// What the scan needs from the main actor, copied before it starts so the scan can run off the main thread.
struct StorageSnapshot: Sendable {
    let models: [AIModel]
    let states: [String: DownloadState]
    /// Model id -> the files a Draw Things model keeps in the shared models folder.
    let drawThingsFiles: [String: [String]]
    let addons: [ImageExtra]
    /// File names of attachments that saved chats still show.
    let attachmentsInChats: Set<String>
    let downloadRunning: Bool
}

// MARK: - Scanner

/// Walks the app's folders once and sorts everything into groups. Runs off the main thread; reads only.
final class StorageScanner {
    private let fm = FileManager.default
    private let snapshot: StorageSnapshot
    private var sizeCache: [String: Int64] = [:]
    /// Every path placed in an item, to work out what is left over for "Other app data".
    private var classified: [String: Int64] = [:]

    private let documents: URL
    private let library: URL
    private let appSupport: URL
    private let caches: URL
    private let tmp: URL

    init(snapshot: StorageSnapshot) {
        self.snapshot = snapshot
        documents = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        library = fm.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        caches = fm.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        tmp = fm.temporaryDirectory
    }

    // MARK: Helpers

    private static let sizeKeys: Set<URLResourceKey> = [
        .isDirectoryKey, .totalFileAllocatedSizeKey, .fileAllocatedSizeKey, .fileSizeKey,
    ]

    private func fileBytes(_ values: URLResourceValues) -> Int64 {
        Int64(values.totalFileAllocatedSize ?? values.fileAllocatedSize ?? values.fileSize ?? 0)
    }

    /// Space a file or folder takes on disk.
    func size(_ url: URL) -> Int64 {
        if let cached = sizeCache[url.path] { return cached }
        var total: Int64 = 0
        if let values = try? url.resourceValues(forKeys: Self.sizeKeys) {
            if values.isDirectory == true {
                let enumerator = fm.enumerator(at: url, includingPropertiesForKeys: Array(Self.sizeKeys),
                                               options: [], errorHandler: { _, _ in true })
                while let file = enumerator?.nextObject() as? URL {
                    guard let fileValues = try? file.resourceValues(forKeys: Self.sizeKeys),
                          fileValues.isDirectory != true else { continue }
                    total += fileBytes(fileValues)
                }
            } else {
                total = fileBytes(values)
            }
        }
        sizeCache[url.path] = total
        return total
    }

    private func children(_ url: URL) -> [URL] {
        ((try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: Array(Self.sizeKeys))) ?? [])
            .filter { !$0.lastPathComponent.hasPrefix(".") }
    }

    private func isDirectory(_ url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true
    }

    private func total(_ paths: [URL]) -> Int64 {
        var seen = Set<String>()
        return paths.reduce(0) { seen.insert($1.path).inserted ? $0 + size($1) : $0 }
    }

    /// Builds an item and records its paths as accounted for. Nil when it takes no space.
    private func makeItem(id: String, icon: String, title: StorageText, subtitle: [StorageText] = [],
                          paths: [URL], deletion: StorageItem.Deletion) -> StorageItem? {
        let bytes = total(paths)
        guard bytes > 0 else { return nil }
        for path in paths { classified[path.path] = size(path) }
        return StorageItem(id: id, icon: icon, title: title, subtitle: subtitle, bytes: bytes,
                           paths: paths, deletion: deletion)
    }

    private func makeGroup(_ kind: StorageGroupKind, _ items: [StorageItem]) -> StorageGroup {
        StorageGroup(kind: kind, items: items.sorted { $0.bytes > $1.bytes }, bytes: total(items.flatMap(\.paths)))
    }

    private func orphan(_ urls: [URL], name: String, location: String) -> StorageItem? {
        makeItem(id: "unused:\(location)/\(name)", icon: "questionmark.folder", title: .verbatim(name),
                 subtitle: [.verbatim(location)], paths: urls, deletion: .files)
    }

    private func modelItem(_ model: AIModel, paths: [URL], partial: Bool, leftovers: [URL]) -> StorageItem? {
        var subtitle: [StorageText] = [.key(model.category.titleKey)]
        if partial {
            switch snapshot.states[model.id] {
            case .downloading: subtitle.append(.key("downloading"))
            case .error: subtitle.append(.key("error"))
            default: subtitle.append(.key("paused"))
            }
        }
        return makeItem(id: "model:\(model.id)", icon: model.category.icon, title: .verbatim(model.name),
                        subtitle: subtitle, paths: paths, deletion: .model(id: model.id, leftovers: leftovers))
    }

    // MARK: Models

    /// Downloaded, unfinished, imported and unused model files.
    func scanModels() -> [StorageGroup] {
        var downloaded: [StorageItem] = []
        var partial: [StorageItem] = []
        var imported: [StorageItem] = []
        var unused: [StorageItem] = []
        let builtinIDs = Set(ModelData.models.map(\.id))
        var modelsByID: [String: AIModel] = [:]
        for model in snapshot.models where modelsByID[model.id] == nil { modelsByID[model.id] = model }
        let customModels = snapshot.models.filter { $0.source == "Custom" }

        // Model folders: Application Support/Models/<model id>/, where every catalog model except Draw Things ones
        // and every imported model is downloaded (Draw Things files sit loose at the top of the same folder and are
        // counted below). Documents/RunAnywhere/Models/<engine>/<id> is the folder of earlier versions, moved at
        // launch; anything still there is counted too.
        var folders: [String: [URL]] = [:]
        for entry in children(ModelStorage.root) where isDirectory(entry) {
            let id = entry.lastPathComponent
            if let model = modelsByID[id], model.modelFormat != .drawthings {
                folders[id, default: []].append(entry)
            } else if let item = orphan([entry], name: id, location: "Models") {
                unused.append(item)
            }
        }
        let runAnywhere = documents.appendingPathComponent("RunAnywhere/Models", isDirectory: true)
        for engineDir in children(runAnywhere) {
            let engine = engineDir.lastPathComponent
            guard isDirectory(engineDir) else {
                if let item = orphan([engineDir], name: engine, location: "RunAnywhere/Models") { unused.append(item) }
                continue
            }
            for entry in children(engineDir) {
                let id = entry.lastPathComponent
                if let model = modelsByID[id], model.modelFormat != .drawthings {
                    folders[id, default: []].append(entry)
                } else if let item = orphan([entry], name: id, location: "RunAnywhere/Models/\(engine)") {
                    unused.append(item)
                }
            }
        }

        // Older app versions: Documents/models/<model id>, removed by deleteModel for catalog models.
        let legacyModels = documents.appendingPathComponent("models", isDirectory: true)
        for entry in children(legacyModels) {
            let id = entry.lastPathComponent
            if let model = modelsByID[id], model.source != "Custom", model.modelFormat != .drawthings {
                folders[id, default: []].append(entry)
            } else if let item = orphan([entry], name: id, location: "models") {
                unused.append(item)
            }
        }

        // Older imports: Documents/ImportedModels. Imports were copied into their model folder since; a copy
        // still named by an import belongs to it, anything else is unused.
        var importLeftovers: [String: [URL]] = [:]
        let importedRoot = documents.appendingPathComponent("ImportedModels", isDirectory: true)
        for entry in children(importedRoot) {
            let owner = customModels.first { model in
                model.id == entry.lastPathComponent
                    || ([model.url] + model.additionalFiles).contains { $0 == entry.path || $0.hasPrefix(entry.path + "/") }
            }
            if let owner {
                importLeftovers[owner.id, default: []].append(entry)
            } else if let item = orphan([entry], name: entry.lastPathComponent, location: "ImportedModels") {
                unused.append(item)
            }
        }

        for model in snapshot.models where model.modelFormat != .drawthings {
            let isImport = model.source == "Custom"
            var paths = folders[model.id] ?? []
            var leftovers = importLeftovers[model.id] ?? []
            if isImport {
                // A picked file that an older version kept elsewhere in the app's folders.
                let home = NSHomeDirectory() + "/"
                for path in [model.url] + model.additionalFiles where path.hasPrefix(home)
                    && !(paths + leftovers).contains(where: { path == $0.path || path.hasPrefix($0.path + "/") })
                    && fm.fileExists(atPath: path) {
                    leftovers.append(URL(fileURLWithPath: path))
                }
            }
            paths += leftovers
            guard !paths.isEmpty else { continue }
            if snapshot.states[model.id] == .downloaded {
                if let item = modelItem(model, paths: paths, partial: false, leftovers: leftovers) {
                    if isImport { imported.append(item) } else { downloaded.append(item) }
                }
            } else if let item = modelItem(model, paths: paths, partial: true, leftovers: leftovers) {
                partial.append(item)
            }
        }

        // Draw Things image, video and upscale models keep their files loose at the top of Application Support/Models
        // (Documents/Models before), together with imported image add-ons. Sub-folders there are other models.
        var drawThingsFiles: [String: [URL]] = [:]
        for dir in Array(Set([ModelStorage.root, appSupport.appendingPathComponent("Models", isDirectory: true),
                              documents.appendingPathComponent("Models", isDirectory: true)].map(\.standardizedFileURL))) {
            for file in children(dir) where !isDirectory(file) {
                drawThingsFiles[file.lastPathComponent, default: []].append(file)
            }
        }
        func existing(_ names: [String]) -> [URL] {
            names.flatMap { [$0, $0 + "-tensordata"] }.flatMap { drawThingsFiles[$0] ?? [] }
        }
        let drawThingsModels = snapshot.models.filter { $0.modelFormat == .drawthings }
        let usedByDownloaded = Set(drawThingsModels.filter { snapshot.states[$0.id] == .downloaded }
            .flatMap { snapshot.drawThingsFiles[$0.id] ?? [$0.id] })
        var referenced = Set<String>()
        for model in drawThingsModels {
            let names = snapshot.drawThingsFiles[model.id] ?? [model.id]
            referenced.formUnion(names)
            if snapshot.states[model.id] == .downloaded {
                if let item = modelItem(model, paths: existing(names), partial: false, leftovers: []) {
                    if builtinIDs.contains(model.id) { downloaded.append(item) } else { imported.append(item) }
                }
            } else if let item = modelItem(model, paths: existing(names.filter { !usedByDownloaded.contains($0) }),
                                           partial: true, leftovers: []) {
                // Only files no downloaded model uses: shared encoders belong to the downloaded model.
                partial.append(item)
            }
        }
        for addon in snapshot.addons where !addon.file.isEmpty {
            referenced.insert(addon.file)
            if let item = makeItem(id: "addon:\(addon.id)", icon: "puzzlepiece.extension", title: .verbatim(addon.name),
                                   subtitle: [.key(addon.kind.label)], paths: existing([addon.file]),
                                   deletion: .imageAddon(id: addon.id)) {
                imported.append(item)
            }
        }
        // Anything else there, except Draw Things' own lists of imported models (custom*.json).
        var unknown: [String: [URL]] = [:]
        for (name, urls) in drawThingsFiles where !name.hasSuffix(".json") {
            let base = name.hasSuffix("-tensordata") ? String(name.dropLast("-tensordata".count)) : name
            guard !referenced.contains(base) else { continue }
            unknown[base, default: []] += urls
        }
        for (name, urls) in unknown {
            if let item = orphan(urls, name: name, location: "Models") { unused.append(item) }
        }

        return [makeGroup(.models, downloaded), makeGroup(.partial, partial),
                makeGroup(.imported, imported), makeGroup(.unused, unused)]
    }

    // MARK: Files made by features

    func scanGenerated() -> StorageGroup {
        var items: [StorageItem] = []
        func add(_ id: String, _ icon: String, _ titleKey: String, _ paths: [URL], _ deletion: StorageItem.Deletion = .files,
                 count: Bool = true) {
            if let item = makeItem(id: "generated:\(id)", icon: icon, title: .key(titleKey),
                                   subtitle: count ? [.fileCount(paths.count)] : [], paths: paths, deletion: deletion) {
                items.append(item)
            }
        }

        func addMedia(_ id: String, _ icon: String, _ titleKey: String, _ kind: StorageMediaKind, _ urls: [URL]) {
            let files = urls.map { url -> StorageMediaFile in
                let values = try? url.resourceValues(forKeys: [.creationDateKey, .contentModificationDateKey])
                return StorageMediaFile(url: url, kind: kind,
                                        date: values?.contentModificationDate ?? values?.creationDate ?? .distantPast,
                                        bytes: size(url))
            }.sorted { $0.date > $1.date }
            if var item = makeItem(id: "generated:\(id)", icon: icon, title: .key(titleKey),
                                   subtitle: [.fileCount(files.count)], paths: files.map(\.url), deletion: .files) {
                item.media = files
                items.append(item)
            }
        }

        // Music Generator saves its tracks in Documents.
        addMedia("music", "music.note", "storage_item_music", .audio,
                 children(documents).filter { $0.lastPathComponent.hasPrefix("generated_music_") && !isDirectory($0) })

        // Image Generator and Image Upscaler keep a PNG copy of each result.
        addMedia("images", "photo", "storage_item_images", .image,
                 children(GeneratedMediaStore.imagesFolder).filter { !isDirectory($0) })

        // Recordings and converted audio of Transcriber, Vibe Voice and Translator (Application Support/LLMHubAudio).
        var transcriber: [URL] = [], vibeVoice: [URL] = [], translator: [URL] = [], otherAudio: [URL] = []
        for file in children(appSupport.appendingPathComponent("LLMHubAudio", isDirectory: true)) {
            let name = file.lastPathComponent
            if ["whisper_upload_", "transcriber_audio_", "whisper_audio_"].contains(where: name.hasPrefix) {
                transcriber.append(file)
            } else if name.hasPrefix("vibevoice_audio_") {
                vibeVoice.append(file)
            } else if name.hasPrefix("translator_audio_") {
                translator.append(file)
            } else {
                otherAudio.append(file)
            }
        }
        // Each recording can be played, exported or deleted from its list, like generated music.
        addMedia("transcriber", "waveform", "storage_item_transcriber_audio", .audio, transcriber)
        addMedia("vibevoice", "waveform.circle", "storage_item_vibevoice_audio", .audio, vibeVoice)
        addMedia("translator", "character.bubble", "storage_item_translator_audio", .audio, translator)
        addMedia("audio", "waveform", "storage_item_other_audio", .audio, otherAudio)

        // Chat attachments no saved chat shows any more. Attachments of saved chats are part of the chat history.
        let attachments = attachmentFiles().filter { !snapshot.attachmentsInChats.contains($0.lastPathComponent) }
        add("attachments", "paperclip", "storage_item_unused_attachments", attachments)

        // Video Generator keeps its videos in Application Support/GeneratedVideos; older versions wrote them to the
        // temporary folder.
        addMedia("videos", "film", "storage_item_videos", .video,
                 children(GeneratedMediaStore.videosFolder).filter { !isDirectory($0) }
                    + children(tmp).filter { $0.pathExtension.lowercased() == "mp4" })

        // Photo search, Audio search and Video moments: vector index plus the copies of added items.
        let mediaSearch = appSupport.appendingPathComponent("media_search", isDirectory: true)
        func media(_ names: [String]) -> [URL] {
            names.map { mediaSearch.appendingPathComponent($0) }.filter { fm.fileExists(atPath: $0.path) }
        }
        add("photo_search", "photo.on.rectangle", "storage_item_photo_search",
            media(["photos", "photos.idx"]), .mediaSearch(.photos), count: false)
        add("audio_search", "waveform.badge.magnifyingglass", "storage_item_audio_search",
            media(["audio", "audio.idx", "audio_items.json"]), .mediaSearch(.audio), count: false)
        add("video_moments", "film.stack", "storage_item_video_moments",
            media(["moment_videos", "video_moments.idx", "moment_videos.json"]), .mediaSearch(.videoMoments), count: false)

        return makeGroup(.generated, items)
    }

    private func attachmentFiles() -> [URL] {
        children(appSupport.appendingPathComponent("LLMHubAttachments", isDirectory: true))
            + children(tmp.appendingPathComponent("llmhub_attachments", isDirectory: true))
    }

    // MARK: Caches

    func scanCaches() -> StorageGroup {
        var items: [StorageItem] = []
        let liteRT = caches.appendingPathComponent("LiteRTLM", isDirectory: true)
        if let item = makeItem(id: "cache:litert", icon: "bolt", title: .key("storage_item_litert_cache"),
                               paths: [liteRT].filter { fm.fileExists(atPath: $0.path) }, deletion: .liteRTCache) {
            items.append(item)
        }

        // Resume data of the background model downloader. A paused download continues from its partial file
        // without it.
        let resumeData = children(appSupport.appendingPathComponent("BackgroundModelDownloads", isDirectory: true))
        if let item = makeItem(id: "cache:resume", icon: "arrow.clockwise", title: .key("storage_item_resume_data"),
                               paths: resumeData, deletion: .files) {
            items.append(item)
        }

        // Temporary files. Videos and attachment copies are listed with their features; a running download's
        // temporary file is kept.
        let temp = children(tmp).filter { url in
            let name = url.lastPathComponent
            return url.pathExtension.lowercased() != "mp4" && name != "llmhub_attachments"
                && !(snapshot.downloadRunning && name.hasPrefix("CFNetworkDownload"))
        }
        if let item = makeItem(id: "cache:temp", icon: "clock", title: .key("storage_item_temp"),
                               paths: temp, deletion: .files) {
            items.append(item)
        }

        // Other caches (web and URL caches). Left alone: the system's background download folder, the URL cache's
        // own folder (cleared through URLCache), and Draw Things' unpacked Core ML preview models ("coreml"), whose
        // path the image generator keeps for the whole session.
        let kept: Set<String> = ["LiteRTLM", "com.apple.nsurlsessiond", "coreml", Bundle.main.bundleIdentifier ?? ""]
        let other = children(caches).filter { !kept.contains($0.lastPathComponent) }
        if let item = makeItem(id: "cache:other", icon: "tray", title: .key("storage_item_other_caches"),
                               paths: other, deletion: .otherCaches) {
            items.append(item)
        }
        return makeGroup(.caches, items)
    }

    // MARK: Chats and settings

    /// Chat history, memory and settings (shown only), what is left over, and the app's total.
    func scanAppData() -> (group: StorageGroup, total: Int64) {
        var items: [StorageItem] = []
        let chats = [documents.appendingPathComponent("chat_sessions.json")]
            .filter { fm.fileExists(atPath: $0.path) }
            + attachmentFiles().filter { snapshot.attachmentsInChats.contains($0.lastPathComponent) }
        if let item = makeItem(id: "data:chats", icon: "bubble.left.and.bubble.right", title: .key("storage_item_chat_history"),
                               paths: chats, deletion: .none) {
            items.append(item)
        }
        let memory = [documents.appendingPathComponent("llmhub_memory.json"),
                      documents.appendingPathComponent("memory_media", isDirectory: true)]
            .filter { fm.fileExists(atPath: $0.path) }
        if let item = makeItem(id: "data:memory", icon: "brain", title: .key("storage_item_memory"),
                               paths: memory, deletion: .none) {
            items.append(item)
        }
        let preferences = [library.appendingPathComponent("Preferences", isDirectory: true)]
            .filter { fm.fileExists(atPath: $0.path) }
        if let item = makeItem(id: "data:settings", icon: "gearshape", title: .key("storage_item_settings"),
                               paths: preferences, deletion: .none) {
            items.append(item)
        }

        // The models folder is in the App Group container, outside the app's own folders: count it too.
        let home = NSHomeDirectory()
        let groupModels = ModelStorage.root.path.hasPrefix(home) ? 0 : size(ModelStorage.root)
        let total = size(documents) + size(library) + size(tmp) + groupModels
        let other = total - classified.values.reduce(0, +)
        if other > 0 {
            items.append(StorageItem(id: "data:other", icon: "ellipsis.circle", title: .key("storage_item_other_data"),
                                     subtitle: [], bytes: other, paths: [], deletion: .none))
        }
        let sorted = items.sorted { $0.bytes > $1.bytes }
        return (StorageGroup(kind: .appData, items: sorted, bytes: sorted.reduce(0) { $0 + $1.bytes }), total)
    }

    static func freeSpace() -> Int64? {
        let values = try? URL(fileURLWithPath: NSHomeDirectory())
            .resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }
}

// MARK: - View model

@MainActor
final class StorageViewModel: ObservableObject {
    @Published private(set) var groups: [StorageGroupKind: StorageGroup] = [:]
    @Published private(set) var totalBytes: Int64?
    @Published private(set) var freeBytes: Int64?
    @Published private(set) var isDeleting = false
    private var scanTask: Task<Void, Never>?

    /// Groups that can be cleaned, largest first (still-loading ones in their usual place), then chats and settings.
    var orderedKinds: [StorageGroupKind] {
        let cleanable = StorageGroupKind.allCases.filter(\.canDelete)
        let sorted = cleanable.enumerated().sorted { lhs, rhs in
            let l = groups[lhs.element]?.bytes ?? -1
            let r = groups[rhs.element]?.bytes ?? -1
            if l >= 0 && r >= 0 && l != r { return l > r }
            return lhs.offset < rhs.offset
        }.map(\.element)
        return sorted + [.appData]
    }

    /// Scans again. The current numbers stay on screen until the new ones arrive.
    func refresh() {
        scanTask?.cancel()
        let snapshot = makeSnapshot()
        scanTask = Task.detached(priority: .userInitiated) { [weak self] in
            let scanner = StorageScanner(snapshot: snapshot)
            let modelGroups = scanner.scanModels()
            guard !Task.isCancelled else { return }
            await self?.apply(modelGroups)
            let generated = scanner.scanGenerated()
            guard !Task.isCancelled else { return }
            await self?.apply([generated])
            let cacheGroup = scanner.scanCaches()
            guard !Task.isCancelled else { return }
            await self?.apply([cacheGroup])
            let (appData, total) = scanner.scanAppData()
            let free = StorageScanner.freeSpace()
            guard !Task.isCancelled else { return }
            await self?.apply([appData], total: total, free: free)
        }
    }

    private func apply(_ newGroups: [StorageGroup], total: Int64? = nil, free: Int64? = nil) {
        for group in newGroups { groups[group.kind] = group }
        if let total { totalBytes = total }
        if let free { freeBytes = free }
    }

    private func makeSnapshot() -> StorageSnapshot {
        let downloads = ModelDownloadViewModel.shared
        var drawThingsFiles: [String: [String]] = [:]
        for model in downloads.models where model.modelFormat == .drawthings {
            // Bundled community models must be resolved before ModelZoo knows their files (as in ModelData).
            _ = try? MediaGenerationEnvironment.default.resolveModel(model.id, offline: true)
            drawThingsFiles[model.id] = ModelDownloadViewModel.drawThingsFiles(for: model)
        }
        let attachmentPaths = ChatStore.shared.chatSessions.flatMap(\.messages)
            .flatMap { [$0.attachmentImagePath, $0.attachmentAudioPath] }
            .compactMap { $0 }
        return StorageSnapshot(
            models: downloads.models,
            states: downloads.downloadStates,
            drawThingsFiles: drawThingsFiles,
            addons: ImageExtrasStore.shared.options.assets,
            attachmentsInChats: Set(attachmentPaths.compactMap(Self.attachmentFileName)),
            downloadRunning: downloads.downloadStates.values.contains {
                if case .downloading = $0 { return true }
                return false
            }
        )
    }

    /// The file name a chat message stores for its attachment (a path, a file URL, or an older "Optional(...)" text).
    private static func attachmentFileName(_ stored: String) -> String? {
        var raw = stored.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.hasPrefix("Optional(\"") && raw.hasSuffix("\")") {
            raw = String(raw.dropFirst("Optional(\"".count).dropLast(2))
        }
        guard !raw.isEmpty else { return nil }
        if let url = URL(string: raw), url.isFileURL { return url.lastPathComponent }
        return URL(fileURLWithPath: raw).lastPathComponent
    }

    // MARK: Deleting

    /// The name of what keeps the item from being deleted right now (a loaded model), or nil.
    func inUseName(_ item: StorageItem, settings: AppSettings) -> String? {
        switch item.deletion {
        case .model(let id, _):
            guard let model = ModelDownloadViewModel.shared.models.first(where: { $0.id == id }) else { return nil }
            return isLoaded(model) ? model.name : nil
        case .imageAddon:
            return StableDiffusionBackend.shared.isLoaded ? text(item.title, settings: settings) : nil
        case .liteRTCache:
            return LiteRTLMBackend.shared.isLoaded ? text(item.title, settings: settings) : nil
        default:
            return nil
        }
    }

    private func isLoaded(_ model: AIModel) -> Bool {
        let llm = LLMBackend.shared
        if llm.isLoaded && llm.currentlyLoadedModel == model.name { return true }
        if AppSettings.shared.selectedEmbeddingModelId == model.id { return true }
        switch model.category {
        case .asr: return WhisperBackend.shared.currentModelName == model.name
        case .musicGeneration: return MusicGeneratorBackend.shared.loadedModelName == model.name
        case .imageGeneration: return StableDiffusionBackend.shared.loadedModelId == model.id
        case .videoGeneration: return VideoGeneratorBackend.shared.loadedModelId == model.id
        case .imageInpainting: return ImageToolModelState.shared.loadedModelIds.contains(model.id)
        case .backgroundRemoval: return ImageToolModelState.shared.loadedModelIds.contains(model.id)
        default: return false
        }
    }

    /// Deletes the items that are not in use; returns how many were kept because they are.
    @discardableResult
    func delete(_ items: [StorageItem], settings: AppSettings) async -> Int {
        isDeleting = true
        var kept = 0
        var deleted = Set<String>()
        for item in items where item.isDeletable {
            if inUseName(item, settings: settings) != nil {
                kept += 1
                continue
            }
            deleted.insert(item.id)
            switch item.deletion {
            case .model(let id, let leftovers):
                ModelDownloadViewModel.shared.deleteModel(id)
                await Self.remove(leftovers)
            case .imageAddon(let id):
                ImageExtrasStore.shared.remove(id)
            case .files, .liteRTCache:
                await Self.remove(item.paths)
            case .otherCaches:
                URLCache.shared.removeAllCachedResponses()
                await Self.remove(item.paths)
            case .mediaSearch(let kind):
                switch kind {
                case .photos: PhotoSearchModel().clearAll()
                case .audio: AudioSearchModel().clearAll()
                case .videoMoments: VideoMomentModel().clearAll()
                }
            case .none:
                break
            }
        }
        // Take the deleted rows off the screen now; the scan that follows corrects every number.
        let deletedFiles = Set(items.filter { deleted.contains($0.id) && $0.id.hasPrefix("media:") }
            .flatMap(\.paths).map(\.path))
        groups = groups.mapValues { group in
            var freed: Int64 = 0
            let kept = group.items.compactMap { item -> StorageItem? in
                if deleted.contains(item.id) {
                    freed += item.bytes
                    return nil
                }
                let media = item.media.filter { !deletedFiles.contains($0.id) }
                guard media.count != item.media.count else { return item }
                let bytes = media.reduce(0) { $0 + $1.bytes }
                freed += item.bytes - bytes
                guard !media.isEmpty else { return nil }
                var updated = StorageItem(id: item.id, icon: item.icon, title: item.title, subtitle: [.fileCount(media.count)],
                                          bytes: bytes, paths: media.map(\.url), deletion: item.deletion)
                updated.media = media
                return updated
            }
            guard kept.count != group.items.count || freed > 0 else { return group }
            return StorageGroup(kind: group.kind, items: kept, bytes: max(0, group.bytes - freed))
        }
        isDeleting = false
        refresh()
        return kept
    }

    nonisolated private static func remove(_ urls: [URL]) async {
        guard !urls.isEmpty else { return }
        await Task.detached(priority: .userInitiated) {
            for url in urls { try? FileManager.default.removeItem(at: url) }
        }.value
    }

    func text(_ value: StorageText, settings: AppSettings) -> String {
        switch value {
        case .key(let key): return settings.localized(key)
        case .verbatim(let string): return string
        case .fileCount(let count): return String(format: settings.localized("storage_files_count"), count)
        }
    }
}

// MARK: - Screen

/// Settings > Storage: everything the app keeps on the device, by group, with sizes and delete buttons.
struct StorageScreen: View {
    @EnvironmentObject var settings: AppSettings
    @StateObject private var model = StorageViewModel()
    var onNavigateBack: () -> Void

    private enum PendingDeletion: Identifiable {
        case item(StorageItem)
        case group(StorageGroup)
        var id: String {
            switch self {
            case .item(let item): return item.id
            case .group(let group): return "group:" + group.kind.rawValue
            }
        }
    }

    @State private var pending: PendingDeletion?
    @State private var notice: String?
    /// Items whose files are shown (generated music, videos and images).
    @State private var expanded: Set<String> = []
    /// Groups the user opened. Every group starts collapsed (name and total size shown); tap a header to open it.
    @State private var openGroups: Set<StorageGroupKind> = []
    @State private var viewing: StorageMediaFile?

    private func bytes(_ value: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: value, countStyle: .file)
    }

    var body: some View {
        ZStack {
            ApolloLiquidBackground()

            List {
                Section {
                    summary
                        .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                        .listRowBackground(Color.clear)
                }

                ForEach(model.orderedKinds) { kind in
                    Section {
                        rows(for: kind)
                    } header: {
                        header(for: kind)
                    } footer: {
                        if let footerKey = kind.footerKey {
                            Text(settings.localized(footerKey))
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.55))
                        }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .scrollContentBackground(.hidden)
            .apolloTopScrollEdgeFade()
            .disabled(model.isDeleting)

            if model.isDeleting {
                ProgressView()
                    .controlSize(.large)
                    .tint(.white)
            }
        }
        .navigationTitle(settings.localized("storage_title"))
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
        .task { model.refresh() }
        .alert(confirmTitle, isPresented: Binding(
            get: { pending != nil },
            set: { if !$0 { pending = nil } }
        ), presenting: pending) { deletion in
            Button(settings.localized("delete"), role: .destructive) { perform(deletion) }
            Button(settings.localized("cancel"), role: .cancel) {}
        } message: { deletion in
            Text(confirmMessage(deletion))
        }
        .alert(settings.localized("storage_title"), isPresented: Binding(
            get: { notice != nil },
            set: { if !$0 { notice = nil } }
        )) {
            Button(settings.localized("ok"), role: .cancel) {}
        } message: {
            Text(notice ?? "")
        }
        .fullScreenCover(item: $viewing) { file in
            GeneratedMediaViewer(file: file, title: mediaTitle(file)) {
                viewing = nil
                perform(.item(mediaItem(file)))
            } onClose: {
                viewing = nil
            }
            .environmentObject(settings)
        }
    }

    // MARK: Generated files

    private func mediaTitle(_ file: StorageMediaFile) -> String {
        file.date.formatted(Date.FormatStyle(date: .abbreviated, time: .shortened)
            .locale(settings.selectedLanguage.locale))
    }

    /// A single generated file as a deletable item, for the usual confirm and delete path.
    private func mediaItem(_ file: StorageMediaFile) -> StorageItem {
        let icon: String
        switch file.kind {
        case .audio: icon = "music.note"
        case .video: icon = "film"
        case .image: icon = "photo"
        }
        return StorageItem(id: "media:" + file.id, icon: icon, title: .verbatim(mediaTitle(file)), subtitle: [],
                           bytes: file.bytes, paths: [file.url], deletion: .files)
    }

    private func toggleExpanded(_ item: StorageItem) {
        withAnimation(.snappy) {
            if expanded.contains(item.id) { expanded.remove(item.id) } else { expanded.insert(item.id) }
        }
    }

    // MARK: Parts

    private var summary: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(settings.localized("storage_total"))
                .font(.subheadline)
                .foregroundColor(.white.opacity(0.75))
            if let total = model.totalBytes {
                Text(verbatim: bytes(total))
                    .font(.largeTitle.bold().monospacedDigit())
                    .foregroundColor(.white)
            } else {
                HStack(spacing: 8) {
                    ProgressView().tint(.white)
                    Text(settings.localized("storage_calculating"))
                        .font(.subheadline)
                        .foregroundColor(.white.opacity(0.65))
                }
                .frame(minHeight: 40)
            }
            if let free = model.freeBytes {
                Text(String(format: settings.localized("storage_free"), bytes(free)))
                    .font(.caption)
                    .foregroundColor(.white.opacity(0.65))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .storageGlass()
        .accessibilityElement(children: .combine)
    }

    private func header(for kind: StorageGroupKind) -> some View {
        let group = model.groups[kind]
        let isOpen = openGroups.contains(kind)
        return HStack(spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "chevron.right")
                    .font(.caption2.bold())
                    .rotationEffect(.degrees(isOpen ? 90 : 0))
                    .foregroundColor(.white.opacity(0.55))
                Image(systemName: kind.icon)
                    .foregroundColor(ApolloPalette.accentStrong)
                Text(settings.localized(kind.titleKey))
                if let group {
                    Text(verbatim: bytes(group.bytes))
                        .foregroundColor(.white.opacity(0.55))
                }
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
            .onTapGesture {
                withAnimation(.easeInOut(duration: 0.2)) {
                    if isOpen { openGroups.remove(kind) } else { openGroups.insert(kind) }
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isButton)
            .accessibilityValue(settings.localized(isOpen ? "storage_hide_files" : "storage_show_files"))
            .accessibilityIdentifier("storage_group_\(kind.rawValue)")
            Spacer()
            if kind.canDelete, let group, group.items.contains(where: \.isDeletable) {
                Button(settings.localized("storage_delete_all")) {
                    pending = .group(group)
                }
                .font(.footnote.bold())
                .foregroundColor(ApolloPalette.destructive)
                .buttonStyle(.plain)
                .accessibilityIdentifier("storage_delete_all_\(kind.rawValue)")
            }
        }
        .font(.footnote.bold())
        .foregroundColor(.white.opacity(0.74))
        .textCase(nil)
    }

    @ViewBuilder
    private func rows(for kind: StorageGroupKind) -> some View {
        if !openGroups.contains(kind) {
            EmptyView()
        } else if let group = model.groups[kind] {
            if group.items.isEmpty {
                Text(settings.localized("storage_nothing"))
                    .font(.caption)
                    .foregroundColor(.white.opacity(0.55))
                    .listRowInsets(EdgeInsets(top: 6, leading: 18, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)
            } else {
                ForEach(group.items) { item in
                    let isExpanded = expanded.contains(item.id)
                    StorageItemRow(
                        icon: item.icon,
                        title: model.text(item.title, settings: settings),
                        subtitle: item.subtitle.map { model.text($0, settings: settings) }.joined(separator: " • "),
                        size: bytes(item.bytes),
                        deleteLabel: settings.localized("delete"),
                        onDelete: item.isDeletable && kind.canDelete ? { requestDelete(item) } : nil,
                        expansion: item.media.isEmpty ? nil : StorageItemRow.Expansion(
                            isExpanded: isExpanded,
                            label: settings.localized(isExpanded ? "storage_hide_files" : "storage_show_files"),
                            toggle: { toggleExpanded(item) }
                        )
                    )
                    .accessibilityIdentifier("storage_item_\(item.id)")
                    .listRowInsets(EdgeInsets(top: 6, leading: 14, bottom: 6, trailing: 14))
                    .listRowBackground(Color.clear)

                    if isExpanded {
                        ForEach(item.media) { file in
                            StorageMediaRow(
                                file: file,
                                title: mediaTitle(file),
                                size: bytes(file.bytes),
                                exportLabel: settings.localized("export"),
                                deleteLabel: settings.localized("delete"),
                                onOpen: { viewing = file },
                                onDelete: { pending = .item(mediaItem(file)) }
                            )
                            .accessibilityIdentifier("storage_media_\(file.url.lastPathComponent)")
                            .listRowInsets(EdgeInsets(top: 4, leading: 34, bottom: 4, trailing: 14))
                            .listRowBackground(Color.clear)
                        }
                    }
                }
            }
        } else {
            HStack(spacing: 8) {
                ProgressView().tint(.white)
                Text(settings.localized("storage_calculating"))
                    .font(.caption)
                    .foregroundColor(.white.opacity(0.6))
            }
            .listRowInsets(EdgeInsets(top: 6, leading: 18, bottom: 6, trailing: 14))
            .listRowBackground(Color.clear)
        }
    }

    // MARK: Deleting

    private func requestDelete(_ item: StorageItem) {
        if let name = model.inUseName(item, settings: settings) {
            notice = String(format: settings.localized("storage_in_use"), name)
        } else {
            pending = .item(item)
        }
    }

    private var confirmTitle: String {
        switch pending {
        case .item(let item):
            return String(format: settings.localized("storage_confirm_title"), model.text(item.title, settings: settings))
        case .group(let group):
            return String(format: settings.localized("storage_confirm_group_title"), settings.localized(group.kind.titleKey))
        case nil:
            return ""
        }
    }

    private func confirmMessage(_ deletion: PendingDeletion) -> String {
        switch deletion {
        case .group(let group):
            let items = group.items.filter(\.isDeletable)
            return String(format: settings.localized("storage_confirm_group_message"),
                          items.count, bytes(items.reduce(0) { $0 + $1.bytes }))
        case .item(let item):
            let key: String
            switch item.deletion {
            case .model(let id, _):
                let isImport = ModelDownloadViewModel.shared.models.first { $0.id == id }
                    .map { $0.source == "Custom" || !ModelData.models.contains(where: { $0.id == id }) } ?? false
                key = isImport ? "storage_confirm_import" : "storage_confirm_model"
            case .imageAddon: key = "storage_confirm_import"
            case .liteRTCache, .otherCaches: key = "storage_confirm_cache"
            case .mediaSearch: key = "storage_confirm_media_search"
            case .files, .none:
                key = model.groups[.caches]?.items.contains(where: { $0.id == item.id }) == true
                    ? "storage_confirm_cache" : "storage_confirm_files"
            }
            return String(format: settings.localized(key), bytes(item.bytes))
        }
    }

    private func perform(_ deletion: PendingDeletion) {
        let items: [StorageItem]
        switch deletion {
        case .item(let item): items = [item]
        case .group(let group): items = group.items
        }
        Task {
            let kept = await model.delete(items, settings: settings)
            if kept > 0 {
                if case .item(let item) = deletion, let name = model.inUseName(item, settings: settings) {
                    notice = String(format: settings.localized("storage_in_use"), name)
                } else {
                    notice = settings.localized("storage_some_in_use")
                }
            }
        }
    }
}

// MARK: - Row

private struct StorageItemRow: View {
    struct Expansion {
        let isExpanded: Bool
        let label: String
        let toggle: () -> Void
    }

    let icon: String
    let title: String
    let subtitle: String
    let size: String
    let deleteLabel: String
    let onDelete: (() -> Void)?
    /// Set for items that list their files: tapping the row shows or hides them.
    var expansion: Expansion? = nil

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
                        .font(.system(size: 15))
                        .foregroundColor(.white)
                }

            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: title)
                    .font(.subheadline)
                    .foregroundColor(.white)
                    .lineLimit(2)
                if !subtitle.isEmpty {
                    Text(verbatim: subtitle)
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.65))
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 8)

            Text(verbatim: size)
                .font(.caption.bold().monospacedDigit())
                .foregroundColor(.white.opacity(0.85))
                .fixedSize()

            if let expansion {
                Button(action: expansion.toggle) {
                    Image(systemName: "chevron.down")
                        .font(.system(size: 13, weight: .bold))
                        .rotationEffect(.degrees(expansion.isExpanded ? 0 : -90))
                        .foregroundColor(.white.opacity(0.8))
                        .frame(width: 24, height: 34)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(expansion.label)
                .accessibilityIdentifier("storage_expand")
            }

            if let onDelete {
                Button(action: onDelete) {
                    Image(systemName: "trash")
                        .font(.system(size: 14, weight: .semibold))
                        .frame(width: 34, height: 34)
                        .storageDeleteGlass()
                }
                .buttonStyle(.plain)
                .accessibilityLabel(deleteLabel)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 12)
        .storageGlass()
        .contentShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .onTapGesture { expansion?.toggle() }
    }
}

/// A generated track, video or image under its expanded item: tap to open it in the app, export it, or delete it.
private struct StorageMediaRow: View {
    let file: StorageMediaFile
    let title: String
    let size: String
    let exportLabel: String
    let deleteLabel: String
    let onOpen: () -> Void
    let onDelete: () -> Void
    @State private var info: GeneratedMediaInfo?

    private var icon: String {
        switch file.kind {
        case .audio: return "play.fill"
        case .video: return "film"
        case .image: return "photo"
        }
    }

    var body: some View {
        HStack(spacing: 12) {
            Button(action: onOpen) {
                HStack(spacing: 12) {
                    preview
                    VStack(alignment: .leading, spacing: 2) {
                        Text(verbatim: title)
                            .font(.subheadline)
                            .foregroundColor(.white)
                            .lineLimit(1)
                        Text(verbatim: [info?.detail, size].compactMap { $0 }.joined(separator: " • "))
                            .font(.caption.monospacedDigit())
                            .foregroundColor(.white.opacity(0.65))
                            .lineLimit(1)
                    }
                    Spacer(minLength: 8)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("storage_media_open")

            ShareLink(item: file.url) {
                Image(systemName: "square.and.arrow.up")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 34, height: 34)
                    .storageIconGlass()
            }
            .buttonStyle(.plain)
            .accessibilityLabel(exportLabel)
            .accessibilityIdentifier("storage_media_export")

            Button(action: onDelete) {
                Image(systemName: "trash")
                    .font(.system(size: 14, weight: .semibold))
                    .frame(width: 34, height: 34)
                    .storageDeleteGlass()
            }
            .buttonStyle(.plain)
            .accessibilityLabel(deleteLabel)
            .accessibilityIdentifier("storage_media_delete")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .storageGlass()
        .task(id: file.id) { info = await GeneratedMediaInfo.load(file.url, kind: file.kind) }
    }

    private var preview: some View {
        RoundedRectangle(cornerRadius: 8)
            .fill(Color.white.opacity(0.08))
            .frame(width: 40, height: 40)
            .overlay {
                if let thumbnail = info?.thumbnail {
                    Image(uiImage: thumbnail)
                        .resizable()
                        .scaledToFill()
                } else {
                    Image(systemName: icon)
                        .font(.system(size: 14))
                        .foregroundColor(.white.opacity(0.85))
                }
            }
            .overlay {
                if file.kind == .video, info?.thumbnail != nil {
                    Image(systemName: "play.circle.fill")
                        .font(.system(size: 16))
                        .foregroundStyle(.white)
                        .shadow(radius: 2)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
    }
}

private extension View {
    /// The Settings row look: Liquid Glass on iOS 26 and later, material before.
    @ViewBuilder
    func storageGlass() -> some View {
        let shape = RoundedRectangle(cornerRadius: 16, style: .continuous)
        if #available(iOS 26.0, *) {
            glassEffect(.regular, in: shape)
        } else {
            background(.ultraThinMaterial)
                .clipShape(shape)
                .overlay(shape.stroke(Color.white.opacity(0.16), lineWidth: 1))
        }
    }

    /// A round action button: clear interactive glass on iOS 26, material before.
    @ViewBuilder
    func storageIconGlass() -> some View {
        if #available(iOS 26.0, *) {
            glassEffect(.regular.interactive(), in: Circle())
        } else {
            background(.ultraThinMaterial, in: Circle())
        }
    }

    /// A round delete button in the app's destructive colour: clear interactive glass on iOS 26, material before.
    @ViewBuilder
    func storageDeleteGlass() -> some View {
        if #available(iOS 26.0, *) {
            foregroundStyle(ApolloPalette.destructive)
                .glassEffect(.regular.interactive(), in: Circle())
        } else {
            foregroundStyle(ApolloPalette.destructive)
                .background(.ultraThinMaterial, in: Circle())
        }
    }
}
