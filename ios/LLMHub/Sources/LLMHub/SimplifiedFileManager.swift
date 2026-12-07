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

    /// Folders of earlier app versions.
    private static var legacyRunAnywhere: URL? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?
            .appendingPathComponent("RunAnywhere", isDirectory: true)
    }
    private static var legacyDocumentsModels: URL? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?
            .appendingPathComponent("Models", isDirectory: true)
    }

    /// Runs at launch, before anything reads a model. Moves Documents/RunAnywhere/Models/<engine>/<model id>/ to
    /// Models/<model id>/ and the old Documents/Models Draw Things files to the top of Models/. Same-disk renames, so
    /// it is instant whatever the size; a model already in the new folder keeps its files and gets only the missing
    /// ones. Runs again while an old folder still exists (cheap when there is nothing to move).
    static func migrateLegacyFolders() {
        let fm = FileManager.default
        let root = Self.root
        try? fm.createDirectory(at: root, withIntermediateDirectories: true)
        excludeFromBackup(root)

        if let old = legacyRunAnywhere, fm.fileExists(atPath: old.path) {
            let oldModels = old.appendingPathComponent("Models", isDirectory: true)
            for engine in (try? fm.contentsOfDirectory(at: oldModels, includingPropertiesForKeys: nil)) ?? [] {
                for modelDir in (try? fm.contentsOfDirectory(at: engine, includingPropertiesForKeys: nil)) ?? [] {
                    move(modelDir, to: root.appendingPathComponent(modelDir.lastPathComponent, isDirectory: true))
                }
                removeIfEmpty(engine)
            }
            removeIfEmpty(oldModels)
            removeIfEmpty(old)
        }
        // Older Draw Things folder, and Application Support/Models of the build before the App Group (when the group
        // folder is in use).
        var oldFolders = [legacyDocumentsModels].compactMap { $0 }
        if appSupportModels.standardizedFileURL != root.standardizedFileURL { oldFolders.append(appSupportModels) }
        for oldDir in oldFolders where fm.fileExists(atPath: oldDir.path) {
            for entry in (try? fm.contentsOfDirectory(at: oldDir, includingPropertiesForKeys: nil)) ?? [] {
                move(entry, to: root.appendingPathComponent(entry.lastPathComponent))
            }
            removeIfEmpty(oldDir)
        }
    }

    /// Moves a file or folder; when the destination folder exists, moves only what it does not have yet.
    private static func move(_ source: URL, to destination: URL) {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: destination.path, isDirectory: &isDir) else {
            try? fm.moveItem(at: source, to: destination)
            return
        }
        guard isDir.boolValue else {
            // Both folders have this file (downloaded again into the old folder): keep one, the larger, as a download
            // only grows toward its full size.
            var sourceIsDir: ObjCBool = false
            guard fm.fileExists(atPath: source.path, isDirectory: &sourceIsDir), !sourceIsDir.boolValue else { return }
            let sourceBytes = (try? fm.attributesOfItem(atPath: source.path)[.size] as? Int64) ?? 0
            let destinationBytes = (try? fm.attributesOfItem(atPath: destination.path)[.size] as? Int64) ?? 0
            if sourceBytes > destinationBytes {
                _ = try? fm.replaceItemAt(destination, withItemAt: source)
            } else {
                try? fm.removeItem(at: source)
            }
            return
        }
        for child in (try? fm.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)) ?? [] {
            move(child, to: destination.appendingPathComponent(child.lastPathComponent))
        }
        removeIfEmpty(source)
    }

    private static func removeIfEmpty(_ dir: URL) {
        let fm = FileManager.default
        if let contents = try? fm.contentsOfDirectory(atPath: dir.path),
           contents.allSatisfy({ $0 == ".DS_Store" }) {
            try? fm.removeItem(at: dir)
        }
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
