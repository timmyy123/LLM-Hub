import Foundation

public enum InferenceFramework: String, Sendable {
    case onnx = "ONNX"
    case llamaCpp = "LlamaCpp"
    case foundationModels = "FoundationModels"
}

/// Where downloaded models live: one folder, Models, in the App Group container `group.llmhub` so other
/// apps of the same team that join the group (OpenSleep) can read the same model files; Library/Application
/// Support/Models when the group is unavailable. Draw Things image and video models keep their files loose at its top
/// (the engine finds shared encoders by file name); every other model has its own sub-folder, Models/<model id>/.
/// Hidden from the Files app and excluded from iCloud backup. Only LLM Hub downloads and deletes here.
enum ModelStorage {
    static let appGroup = "group.llmhub"

    static let root: URL = {
        if let group = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: appGroup) {
            return group.appendingPathComponent("Models", isDirectory: true)
        }
        return appSupportModels
    }()

    private static var appSupportModels: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("Models", isDirectory: true)
    }

    /// Model folders of earlier app versions, inside the app's own container.
    private static var legacyFolders: [URL] {
        let fm = FileManager.default
        var folders: [URL] = []
        if let documents = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            folders += ["RunAnywhere", "Models", "models", "ImportedModels"].map {
                documents.appendingPathComponent($0, isDirectory: true)
            }
        }
        // Application Support/Models, unless it is the models folder itself (no App Group).
        if appSupportModels.standardizedFileURL != root.standardizedFileURL { folders.append(appSupportModels) }
        // Media earlier versions made and never showed again: generated images, videos and recordings.
        if let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            folders += ["GeneratedImages", "GeneratedVideos", "LLMHubAudio"].map {
                appSupport.appendingPathComponent($0, isDirectory: true)
            }
        }
        // Generated music tracks, saved loose in Documents.
        if let documents = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            folders += ((try? fm.contentsOfDirectory(at: documents, includingPropertiesForKeys: nil)) ?? [])
                .filter { $0.lastPathComponent.hasPrefix("generated_music_") }
        }
        return folders
    }

    /// 2: models only in the App Group folder (this version on). Earlier versions never saved it.
    private static let storageVersionKey = "model_storage_version"

    /// An install that ran an earlier version: those saved their download record or chats, or left a model folder.
    /// A fresh install has none of these yet, so nothing of it is ever deleted.
    private static var isUpdateFromEarlierVersion: Bool {
        let fm = FileManager.default
        if UserDefaults.standard.object(forKey: "ios_downloaded_model_ids_v1") != nil { return true }
        if let documents = fm.urls(for: .documentDirectory, in: .userDomainMask).first,
           fm.fileExists(atPath: documents.appendingPathComponent("chat_sessions.json").path) { return true }
        return legacyFolders.contains { fm.fileExists(atPath: $0.path) }
    }

    /// Runs once at launch, before anything reads a model, and only on an update from App Store build 90 (1.6.4) or
    /// lower (never on a fresh install, never on a test build that already used the App Group, never again after it
    /// ran). Models live only in the App Group folder from this version on: the
    /// model folders of earlier versions are deleted (no move; those models are downloaded again), with the media
    /// those versions made, and the caller then corrects the download records from the files that are really there.
    /// The App Group folder and the chat history are never touched. Returns true when it deleted anything.
    @discardableResult
    static func removeLegacyModelFolders() -> Bool {
        let fm = FileManager.default
        // Builds 91 to 93 (test builds, never in the App Store) created the App Group's Models folder at launch; the
        // App Store builds up to 90 (1.6.4) never did. Read before this launch creates it.
        let groupFolderExisted = root.standardizedFileURL != appSupportModels.standardizedFileURL
            && fm.fileExists(atPath: root.path)
        try? fm.createDirectory(at: root, withIntermediateDirectories: true)
        excludeFromBackup(root)
        let defaults = UserDefaults.standard
        guard defaults.integer(forKey: storageVersionKey) < 2 else { return false }
        // Only an update from App Store build 90 (1.6.4) or lower: an install with data from before and no App Group
        // Models folder yet. Never a fresh install, never a test build that already used the App Group.
        let isUpdateFromStoreBuild = isUpdateFromEarlierVersion && !groupFolderExisted
        defaults.set(2, forKey: storageVersionKey)
        guard isUpdateFromStoreBuild else { return false }
        var removed = false
        for folder in legacyFolders where fm.fileExists(atPath: folder.path) {
            do {
                try fm.removeItem(at: folder)
                removed = true
                NSLog("[ModelStorage] Removed %@", folder.lastPathComponent)
            } catch {
                NSLog("[ModelStorage] Could not remove %@: %@", folder.path, error.localizedDescription)
            }
        }
        return removed
    }

    private static func excludeFromBackup(_ dir: URL) {
        var url = dir
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? url.setResourceValues(values)
    }

    /// A path saved by an earlier version (or another app container) moved to the current Models folder:
    /// .../Documents/RunAnywhere/Models/<engine>/<id>/<file> -> Models/<id>/<file>,
    /// .../Library/Application Support/Models/<rest> or an App Group .../Models/<rest> -> Models/<rest> here.
    static func reroot(_ storedPath: String) -> String? {
        if let marker = storedPath.range(of: "/Documents/RunAnywhere/Models/") {
            let parts = storedPath[marker.upperBound...].split(separator: "/", maxSplits: 1, omittingEmptySubsequences: true)
            guard parts.count == 2 else { return nil } // <engine>/<id>/... -> keep <id>/...
            return root.appendingPathComponent(String(parts[1])).path
        }
        if let marker = storedPath.range(of: "/Library/Application Support/Models/") {
            return root.appendingPathComponent(String(storedPath[marker.upperBound...])).path
        }
        if let marker = storedPath.range(of: "/Shared/AppGroup/"),
           let models = storedPath[marker.upperBound...].range(of: "/Models/") {
            return root.appendingPathComponent(String(storedPath[models.upperBound...])).path
        }
        return nil
    }
}

final class SimplifiedFileManager: @unchecked Sendable {
    static let shared = SimplifiedFileManager()

    private init() {}

    /// Models/<model id>/, created if missing. (The engine no longer adds a folder level; kept as a parameter so
    /// callers stay unchanged.)
    func getModelFolderURL(modelId: String, framework: InferenceFramework) throws -> URL {
        guard !modelId.isEmpty, modelId != ".", modelId != "..",
              !modelId.contains("/"), !modelId.contains("\\"), !modelId.contains("\0") else {
            throw CocoaError(.fileReadInvalidFileName)
        }
        let url = ModelStorage.root.appendingPathComponent(modelId, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// The same folder as getModelFolderURL without creating it, for read-only checks: availability checks run over
    /// the whole catalog, and creating a folder per model on every check made each one a write.
    func existingModelFolderURL(modelId: String, framework: InferenceFramework) -> URL? {
        guard !modelId.isEmpty, modelId != ".", modelId != "..",
              !modelId.contains("/"), !modelId.contains("\\"), !modelId.contains("\0") else {
            return nil
        }
        let url = ModelStorage.root.appendingPathComponent(modelId, isDirectory: true)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            return nil
        }
        return url
    }
}
