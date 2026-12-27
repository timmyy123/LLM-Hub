import Foundation
import ModelZoo
@preconcurrency import MediaGenerationKit

public enum ModelFormat: String, Codable, Sendable {
    case task
    case litertlm
    case gguf
    case tflite
    case onnx
    case coreml
    case drawthings
    case platform
}

public enum DownloadState: Equatable, Sendable {
    case notDownloaded
    case downloading(progress: Double, downloaded: String, speed: String)
    case paused
    case downloaded
    case error(message: String)
}

public enum ModelCategory: String, Codable, CaseIterable, Sendable {
    case text = "Text Models"
    case multimodal = "Multimodal Models"
    case embedding = "Embedding Models"
    case imageGeneration = "Image Generation"
    case videoGeneration = "Video Generation"
    case imageUpscale = "Image Upscale"
    case asr = "ASR Models"
    case musicGeneration = "Music Generation"
    case imageInpainting = "Image Inpainting"
    case backgroundRemoval = "Background Removal"

    public var icon: String {
        switch self {
        case .text: return "text.bubble.fill"
        case .multimodal: return "eye.fill"
        case .embedding: return "link.circle.fill"
        case .imageGeneration: return "photo.fill"
        case .videoGeneration: return "video.fill"
        case .imageUpscale: return "sparkles"
        case .asr: return "waveform.and.mic"
        case .musicGeneration: return "music.note"
        case .imageInpainting: return "eraser.fill"
        case .backgroundRemoval: return "person.and.background.dotted"
        }
    }

    public var titleKey: String {
        switch self {
        case .text: return "text_models"
        case .multimodal: return "vision_models"
        case .embedding: return "embedding_models"
        case .imageGeneration: return "image_generation_models"
        case .videoGeneration: return "video_generation_models"
        case .imageUpscale: return "image_upscale_models"
        case .asr: return "asr_models"
        case .musicGeneration: return "music_generation_models"
        case .imageInpainting: return "image_inpainting_models_title"
        case .backgroundRemoval: return "bg_removal_models_title"
        }
    }

    public var descriptionKey: String {
        switch self {
        case .text: return "text_models_description"
        case .multimodal: return "vision_models_description"
        case .embedding: return "embedding_models_description"
        case .imageGeneration: return "image_generation_models_description"
        case .videoGeneration: return "video_generation_models_description"
        case .imageUpscale: return "image_upscale_models_description"
        case .asr: return "asr_models_description"
        case .musicGeneration: return "music_generation_models_description"
        case .imageInpainting: return "image_inpainting_models_description"
        case .backgroundRemoval: return "bg_removal_models_description"
        }
    }
}

public struct ModelRequirements: Codable, Sendable {
    public let minRamGB: Int
    public let recommendedRamGB: Int
}

public enum ChatTemplateFamily: String, Codable, Sendable {
    case automatic
    case museGlimmer
}

public struct AIModel: Identifiable, Codable, Sendable {
    public let id: String
    public let name: String
    public let description: String
    public let url: String
    public let category: ModelCategory
    public let sizeBytes: Int64
    public let source: String
    public let supportsVision: Bool
    public let supportsAudio: Bool
    public let supportsThinking: Bool
    public let supportsGpu: Bool
    public let supportsMtp: Bool
    public let requirements: ModelRequirements
    public let contextWindowSize: Int
    public let modelFormat: ModelFormat
    public let additionalFiles: [String]
    public let promptTemplate: String?
    public let chatTemplateFamily: ChatTemplateFamily

    public init(
        id: String? = nil,
        name: String,
        description: String,
        url: String,
        category: ModelCategory,
        sizeBytes: Int64,
        source: String,
        supportsVision: Bool = false,
        supportsAudio: Bool = false,
        supportsThinking: Bool = false,
        supportsGpu: Bool = true,
        supportsMtp: Bool = true,
        requirements: ModelRequirements,
        contextWindowSize: Int = 2048,
        modelFormat: ModelFormat = .gguf,
        additionalFiles: [String] = [],
        promptTemplate: String? = nil,
        chatTemplateFamily: ChatTemplateFamily = .automatic
    ) {
        self.id = id ?? name.lowercased().replacingOccurrences(of: " ", with: "_")
        self.name = name
        self.description = description
        self.url = url
        self.category = category
        self.sizeBytes = sizeBytes
        self.source = source
        self.supportsVision = supportsVision
        self.supportsAudio = supportsAudio
        self.supportsThinking = supportsThinking
        self.supportsGpu = supportsGpu
        self.supportsMtp = supportsMtp
        self.requirements = requirements
        self.contextWindowSize = contextWindowSize
        self.modelFormat = modelFormat
        self.additionalFiles = additionalFiles
        self.promptTemplate = promptTemplate
        self.chatTemplateFamily = chatTemplateFamily
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        name = try container.decode(String.self, forKey: .name)
        description = try container.decode(String.self, forKey: .description)
        url = try container.decode(String.self, forKey: .url)
        category = try container.decode(ModelCategory.self, forKey: .category)
        sizeBytes = try container.decode(Int64.self, forKey: .sizeBytes)
        source = try container.decode(String.self, forKey: .source)
        supportsVision = try container.decodeIfPresent(Bool.self, forKey: .supportsVision) ?? false
        supportsAudio = try container.decodeIfPresent(Bool.self, forKey: .supportsAudio) ?? false
        supportsThinking = try container.decodeIfPresent(Bool.self, forKey: .supportsThinking) ?? false
        supportsGpu = try container.decodeIfPresent(Bool.self, forKey: .supportsGpu) ?? true
        supportsMtp = try container.decodeIfPresent(Bool.self, forKey: .supportsMtp) ?? true
        requirements = try container.decode(ModelRequirements.self, forKey: .requirements)
        contextWindowSize = try container.decodeIfPresent(Int.self, forKey: .contextWindowSize) ?? 2048
        modelFormat = try container.decodeIfPresent(ModelFormat.self, forKey: .modelFormat) ?? .gguf
        additionalFiles = try container.decodeIfPresent([String].self, forKey: .additionalFiles) ?? []
        promptTemplate = try container.decodeIfPresent(String.self, forKey: .promptTemplate)
        chatTemplateFamily = try container.decodeIfPresent(ChatTemplateFamily.self, forKey: .chatTemplateFamily) ?? .automatic
    }

    public var sizeLabel: String {
        guard sizeBytes > 0 else { return "Size unknown" }
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useGB, .useMB]
        formatter.countStyle = .file
        return formatter.string(fromByteCount: sizeBytes)
    }

    public var isGemma4LiteRTLM: Bool {
        modelFormat == .litertlm
            && supportsAudio
            && (name.lowercased().contains("gemma 4") || name.lowercased().contains("gemma-4") || name.lowercased().contains("gemma_4"))
    }

    /// LiquidAI's LFM3 speech models (LFM3 Audio 2B, LFM3 Omni 2B, GGUF): they hear audio and answer with interleaved
    /// text and speech through their projector (llmhub_voice.h). Not the projector entries themselves.
    public var isLfm3Speech: Bool {
        let n = name.lowercased()
        return modelFormat == .gguf && !isDependencyOnly && !n.contains("projector")
            && n.range(of: "lfm3[ _-](audio|omni)", options: .regularExpression) != nil
    }

    /// The longest recording an LFM3 speech model takes at once, everywhere it hears audio (Transcriber, VibeVoice,
    /// Live Camera, AI Chat): what its context holds, about 12.5 positions a second, leaving 1K for the rest of the
    /// prompt and the reply, at most 10 minutes. Same as Android (lfm3AudioLimitMs).
    public static func lfm3AudioLimitSeconds(contextSize: Int?) -> Double {
        min(Double(max(256, (contextSize ?? 4096) - 1024)) / 12.5, 600)
    }

    /// LFM3 Omni 2B: an LFM3 speech model that also sees images (Live Camera).
    public var isLfm3Omni: Bool { isLfm3Speech && name.lowercased().contains("omni") }

    public var isWhisperModel: Bool {
        category == .asr && modelFormat == .task
    }

    public var ramLabel: String {
        requirements.minRamGB > 0 ? "\(requirements.minRamGB)GB RAM" : "RAM requirement unknown"
    }

    public var allDownloadURLs: [URL] {
        ([url] + additionalFiles).compactMap { URL(string: $0) }
    }

    public var requiredFileNames: [String] {
        if modelFormat == .coreml {
            // CoreML models are downloaded as ZIPs and extracted; sentinel marks completion
            return ["_downloaded"]
        }
        return allDownloadURLs.compactMap { downloadURL in
            URLComponents(url: downloadURL, resolvingAgainstBaseURL: false)?.path.split(separator: "/").last
                .map { AIModel.localFileName(forRemoteName: String($0)) }
        }
    }

    /**
     * Some repos store GGUFs as `.gguf_file` so tools do not mix two layouts of one model (unsloth's
     * `Mainline_Support/` files); they are plain GGUFs and are saved as `.gguf`.
     */
    public static func localFileName(forRemoteName name: String) -> String {
        name.hasSuffix(".gguf_file") ? String(name.dropLast("_file".count)) : name
    }

    public var inferenceFramework: InferenceFramework {
        switch modelFormat {
        case .onnx: return .onnx
        case .platform: return .foundationModels
        case .coreml: return .llamaCpp // CoreML models manage their own directories
        default: return .llamaCpp
        }
    }

    public var isCoreMLImageGeneration: Bool {
        modelFormat == .coreml && category == .imageGeneration
    }

    public var isCoreMLVideoGeneration: Bool {
        modelFormat == .coreml && category == .videoGeneration
    }

    public var isDrawThingsImageGeneration: Bool {
        modelFormat == .drawthings && category == .imageGeneration
    }

    public var isDrawThingsVideoGeneration: Bool {
        modelFormat == .drawthings && category == .videoGeneration
    }

    /// LTX-2.3 accepts a prompt alone or an optional conditioning image.
    public var supportsPromptOnlyVideoGeneration: Bool {
        isDrawThingsVideoGeneration && ModelZoo.specificationForModel(id)?.version == .ltx2_3
    }

    public var isDrawThingsImageUpscale: Bool {
        modelFormat == .drawthings && category == .imageUpscale
    }

    /// Models that may be loaded by chat, Agent, and other LLM-backed features.
    /// Dedicated media, ASR, embedding, and music models must stay in their own
    /// feature pickers even when their files share a runtime or model format.
    public var isLanguageModel: Bool {
        category == .text || category == .multimodal
    }

    public var imageGenerationResolution: Int? {
        guard isDrawThingsImageGeneration else { return nil }
        if id.hasPrefix("sd_xl_turbo") { return 512 }
        return id.contains("sd_xl") || id.contains("flux") || id.hasPrefix("ssd_1b")
            || id.hasPrefix("playground_v2.5") || id.hasPrefix("sd3_medium_3.5") ? 768 : 512
    }

    public var isDependencyOnly: Bool {
        let lowerName = name.lowercased()
        let lowerURL = url.lowercased()
        return lowerName.contains("vision projector")
            || lowerName.contains("mmproj")
            || lowerURL.contains("mmproj")
    }
}

public struct ModelData {
    private static let localCompletionThresholdRatio = 0.98

    private static func rerootedPath(_ storedPath: String) -> String {
        guard let docsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return storedPath
        }
        if let marker = storedPath.range(of: "/Documents/ImportedModels/") {
            let relativeSuffix = String(storedPath[marker.upperBound...])
            return docsDir.appendingPathComponent("ImportedModels").appendingPathComponent(relativeSuffix).path
        }
        // Models moved from Documents/RunAnywhere/Models/<engine>/<id>/ to Application Support/Models/<id>/.
        if let moved = ModelStorage.reroot(storedPath) { return moved }
        return storedPath
    }

    private static func ggufFiles(in directory: URL) -> [URL] {
        guard let contents = try? FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        return contents
            .filter { $0.pathExtension.lowercased() == "gguf" }
            .sorted { $0.lastPathComponent.localizedCaseInsensitiveCompare($1.lastPathComponent) == .orderedAscending }
    }

    private static func localFileStatus(in directory: URL, for model: AIModel) -> (allExist: Bool, totalBytes: Int64) {
        if model.modelFormat == .drawthings {
            let fileURL = directory.appendingPathComponent(model.id)
            let exists = FileManager.default.fileExists(atPath: fileURL.path)
            return (exists, exists ? model.sizeBytes : 0)
        }


        guard !model.requiredFileNames.isEmpty else {
            return (false, 0)
        }

        if model.isWhisperModel {
            // Zip files are extracted and deleted after download; trust _downloaded marker
            let hasMarker = FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("_downloaded").path)
            guard hasMarker else { return (false, 0) }
            let persistedNames = model.requiredFileNames.filter { !$0.hasSuffix(".zip") }
            guard !persistedNames.isEmpty else { return (false, 0) }
            let allExist = persistedNames.allSatisfy { fileName in
                FileManager.default.fileExists(atPath: directory.appendingPathComponent(fileName).path)
            }
            guard allExist else { return (false, 0) }
            return (true, model.sizeBytes)
        }

        var totalBytes: Int64 = 0
        for fileName in model.requiredFileNames {
            let fileURL = directory.appendingPathComponent(fileName)
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                return (false, totalBytes)
            }
            let size = (try? FileManager.default.attributesOfItem(atPath: fileURL.path)[.size] as? Int64) ?? 0
            totalBytes += size
        }

        return (true, totalBytes)
    }

    public static func normalizeCustomModel(_ model: AIModel) -> AIModel {
        guard model.source == "Custom" else { return model }

        var fixedURL = rerootedPath(model.url)
        var fixedAdditional = model.additionalFiles.map(rerootedPath)
        let modelDirectory = URL(fileURLWithPath: fixedURL).deletingLastPathComponent()
        let ggufFilesInDirectory = ggufFiles(in: modelDirectory)

        if fixedURL.lowercased().contains("mmproj"),
           let mainModel = ggufFilesInDirectory.first(where: { !$0.lastPathComponent.lowercased().contains("mmproj") }) {
            if !fixedAdditional.contains(fixedURL) {
                fixedAdditional.append(fixedURL)
            }
            fixedURL = mainModel.path
        }

        if model.supportsVision,
           !fixedAdditional.contains(where: { $0.lowercased().contains("mmproj") && FileManager.default.fileExists(atPath: $0) }),
           let projector = ggufFilesInDirectory.first(where: { $0.lastPathComponent.lowercased().contains("mmproj") }) {
            fixedAdditional.append(projector.path)
        }

        var seen = Set<String>()
        fixedAdditional = fixedAdditional.filter { path in
            guard path != fixedURL else { return false }
            let inserted = seen.insert(path).inserted
            return inserted
        }

        guard fixedURL != model.url || fixedAdditional != model.additionalFiles else { return model }
        return AIModel(
            id: model.id, name: model.name, description: model.description,
            url: fixedURL, category: model.category, sizeBytes: model.sizeBytes,
            source: model.source, supportsVision: model.supportsVision,
            supportsAudio: model.supportsAudio, supportsThinking: model.supportsThinking,
            supportsGpu: model.supportsGpu, supportsMtp: model.supportsMtp, requirements: model.requirements,
            contextWindowSize: model.contextWindowSize, modelFormat: model.modelFormat,
            additionalFiles: fixedAdditional,
            promptTemplate: model.promptTemplate,
            chatTemplateFamily: model.chatTemplateFamily
        )
    }

    /// The files of a Draw Things model (weights, text encoders, VAE) that are not in the models folder.
    public static func missingDrawThingsFiles(_ model: AIModel) -> [String] {
        // Bundled community models must be resolved before querying ModelZoo's mapping.
        _ = try? MediaGenerationEnvironment.default.resolveModel(model.id, offline: true)
        let allFiles: [String]
        if let specification = ModelZoo.specificationForModel(model.id) {
            var seen = Set<String>()
            allFiles = ModelZoo.filesToDownload(specification).map(\.file).filter { seen.insert($0).inserted }
        } else {
            allFiles = [model.id]
        }
        // filePathForModelDownloaded checks the shared models folder and the older app folders.
        return allFiles.filter { !FileManager.default.fileExists(atPath: ModelZoo.filePathForModelDownloaded($0)) }
    }

    public static func isModelFullyAvailableLocally(_ model: AIModel) -> Bool {
        if model.modelFormat == .drawthings {
            return missingDrawThingsFiles(model).isEmpty
        }

        if model.source == "Custom" {
            let normalized = normalizeCustomModel(model)
            // For locally-imported models, check the stored path directly
            if !normalized.url.hasPrefix("http") {
                guard FileManager.default.fileExists(atPath: normalized.url),
                      !normalized.url.lowercased().contains("mmproj") else {
                    return false
                }
                if normalized.supportsVision {
                    return normalized.additionalFiles.contains {
                        let lower = $0.lowercased()
                        return lower.contains("mmproj") && FileManager.default.fileExists(atPath: $0)
                    }
                }
                return true
            }
            // For HF-downloaded custom models, check the legacy model storage directory.
            if let dir = SimplifiedFileManager.shared.existingModelFolderURL(
                modelId: model.id, framework: model.inferenceFramework
            ), FileManager.default.fileExists(atPath: dir.path) {
                let status = localFileStatus(in: dir, for: model)
                if status.allExist && status.totalBytes > 0 {
                    return true
                }
            }
            return false
        }

        if let runAnywhereDir = SimplifiedFileManager.shared.existingModelFolderURL(
            modelId: model.id,
            framework: model.inferenceFramework
        ), FileManager.default.fileExists(atPath: runAnywhereDir.path) {
            let status = localFileStatus(in: runAnywhereDir, for: model)
            let minimumExpectedBytes = Int64(Double(model.sizeBytes) * localCompletionThresholdRatio)
            if status.allExist && (minimumExpectedBytes <= 0 || status.totalBytes >= minimumExpectedBytes) {
                return true
            }
        }

        guard let documentsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return false
        }
        let legacyDir = documentsDir.appendingPathComponent("models").appendingPathComponent(model.id)
        guard FileManager.default.fileExists(atPath: legacyDir.path) else {
            return false
        }

        let status = localFileStatus(in: legacyDir, for: model)
        let minimumExpectedBytes = Int64(Double(model.sizeBytes) * localCompletionThresholdRatio)
        return status.allExist && (minimumExpectedBytes <= 0 || status.totalBytes >= minimumExpectedBytes)
    }

    // Returns catalog models merged with any user-imported custom models from UserDefaults.
    public static func allModels() -> [AIModel] {
        var all = models
        if let data = UserDefaults.standard.data(forKey: "imported_models_ios"),
           let imported = try? JSONDecoder().decode([AIModel].self, from: data) {
            for model in imported where !all.contains(where: { $0.id == model.id }) {
                all.append(normalizeCustomModel(model))
            }
        }
        return all
    }

    /// The memory this device is sold with, in GB: iOS reports a little less, so it is rounded up to the next size.
    private static let nominalRamGB: Int = {
        let reported = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        let sizes = [1, 2, 3, 4, 6, 8, 10, 12, 16, 18, 20, 24, 32, 48, 64]
        return sizes.first { Double($0) >= reported } ?? Int(reported.rounded(.up))
    }()

    /// Models listed only from a memory size up, with the same limits as on Android (owner, 2026-12-25).
    private static func minimumRamGB(_ model: AIModel) -> Int {
        if model.name.hasPrefix("Muse Glimmer 1.5") { return 16 }
        if model.name.hasPrefix("Mistral 5 Nano") { return 12 }
        return 0
    }

    /// The catalog this device is offered.
    public static let models: [AIModel] = catalog.filter { nominalRamGB >= minimumRamGB($0) }

// AUTO-GENERATED from android ModelData.kt: GGUF + ONNX models only
private static let catalog: [AIModel] = [
    // MARK: - Muse Glimmer 30B Models (Meta via Unsloth GGUF)
    AIModel(
        name: "Muse Glimmer 30B (UD-IQ2_XXS)",
        description: "Meta's 30B vision-language agent model. UD-IQ2_XXS quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 10.75 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ2_XXS.gguf?download=true",
        category: .multimodal,
        sizeBytes: 10746373152,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (UD-IQ2_XS)",
        description: "Meta's 30B vision-language agent model. UD-IQ2_XS quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 11.51 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ2_XS.gguf?download=true",
        category: .multimodal,
        sizeBytes: 11513104416,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (UD-IQ2_M)",
        description: "Meta's 30B vision-language agent model. UD-IQ2_M quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 12.26 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ2_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 12255421472,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (UD-Q2_K_XL)",
        description: "Meta's 30B vision-language agent model. UD-Q2_K_XL quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 12.44 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-Q2_K_XL.gguf?download=true",
        category: .multimodal,
        sizeBytes: 12444212256,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (UD-IQ3_XXS)",
        description: "Meta's 30B vision-language agent model. UD-IQ3_XXS quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 13.13 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ3_XXS.gguf?download=true",
        category: .multimodal,
        sizeBytes: 13130658848,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (UD-Q3_K_XL)",
        description: "Meta's 30B vision-language agent model. UD-Q3_K_XL quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 13.36 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-Q3_K_XL.gguf?download=true",
        category: .multimodal,
        sizeBytes: 13360983072,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (UD-IQ3_M)",
        description: "Meta's 30B vision-language agent model. UD-IQ3_M quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 14.12 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ3_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 14122705696,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (UD-Q4_K_XL)",
        description: "Meta's 30B vision-language agent model. UD-Q4_K_XL quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 15.88 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-Q4_K_XL.gguf?download=true",
        category: .multimodal,
        sizeBytes: 15878222368,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 24, recommendedRamGB: 32),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 30B (Vision Projector, BF16)",
        description: "Vision Projector (mmproj) required to enable image input for Muse Glimmer 30B GGUF models. BF16 variant. 3.85 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/mmproj-Muse-Glimmer-30B-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 3849173728,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Muse Glimmer 30B (Vision Projector, Q8_0)",
        description: "Vision Projector (mmproj) required to enable image input for Muse Glimmer 30B GGUF models. Q8_0 variant for a smaller download. 2.05 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/mmproj-Muse-Glimmer-30B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2051685088,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),

    // MARK: - Muse Glimmer 1.5 30B (Meta via Unsloth GGUF), on devices with 16 GB or more (minimumRamGB)
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-IQ2_XXS)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-IQ2_XXS quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 10.74 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf?download=true",
        category: .multimodal,
        sizeBytes: 10740580128,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-IQ2_XS)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-IQ2_XS quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 11.51 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf?download=true",
        category: .multimodal,
        sizeBytes: 11508309792,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-IQ2_M)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-IQ2_M quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 12.25 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 12251578656,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-Q2_K_XL)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-Q2_K_XL quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 12.44 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf?download=true",
        category: .multimodal,
        sizeBytes: 12439331104,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-IQ3_XXS)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-IQ3_XXS quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 13.12 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf?download=true",
        category: .multimodal,
        sizeBytes: 13124419872,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-IQ3_M)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-IQ3_M quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 13.35 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 13354025248,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-Q3_K_XL)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-Q3_K_XL quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 14.12 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf?download=true",
        category: .multimodal,
        sizeBytes: 14115152160,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-IQ4_XS)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-IQ4_XS quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 15.68 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf?download=true",
        category: .multimodal,
        sizeBytes: 15678766368,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 24, recommendedRamGB: 32),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (UD-Q4_K_XL)",
        description: "Meta's Muse Glimmer 1.5, a 30B vision-language agent model that thinks before answering. UD-Q4_K_XL quantization. 131k context. Requires a separate Muse Glimmer 1.5 Vision Projector for image input. 15.69 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf?download=true",
        category: .multimodal,
        sizeBytes: 15686273120,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 24, recommendedRamGB: 32),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [],
        chatTemplateFamily: .museGlimmer
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (Vision Projector, BF16)",
        description: "Vision Projector (mmproj) required to enable image input for Muse Glimmer 1.5 30B GGUF models. BF16 variant. 3.85 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 3852786720,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Muse Glimmer 1.5 30B (Vision Projector, Q8_0)",
        description: "Vision Projector (mmproj) required to enable image input for Muse Glimmer 1.5 30B GGUF models. Q8_0 variant for a smaller download. 2.06 GB download.",
        url: "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2055298080,
        source: "Meta via Unsloth",
        supportsVision: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Mistral 5 Nano Preview (Mistral AI with NVIDIA, the NemoChonk family; 95B MoE, 6.7B active), on devices with 12 GB or more (minimumRamGB)
    AIModel(
        name: "Mistral 5 Nano 95B-A7B (UD-IQ2_XXS, GGUF)",
        description: "Mistral AI's Mistral 5 Nano Preview (NemoChonk): a 95B mixture-of-experts vision-language model (6.7B active) that thinks before answering. Runs with flash streaming, which reads its experts from storage. Download the Vision Projector (mmproj) to enable image input. ~26.76 GB download.",
        url: "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
        category: .multimodal,
        sizeBytes: 26760020512,
        source: "Mistral AI via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Mistral 5 Nano 95B-A7B (Vision Projector, Q4_K_M)",
        description: "Vision Projector (mmproj) required to enable image input for Mistral 5 Nano 95B-A7B GGUF models. Q4_K_M variant, the smallest. ~1.07 GB download.",
        url: "https://huggingface.co/paulccg/NemoChonk-Nano-95B-A7B-Preview-mmproj-GGUF/resolve/17291e10799bf57e2d9d62d79a42c3a6bcd70042/mmproj-NemoChonk-Nano-95B-A7B-Preview-Mixed-Q4_K_M.gguf",
        category: .multimodal,
        sizeBytes: 1073666624,
        source: "Mistral AI via paulccg",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),

    AIModel(
        name: "Llama-3.2 1B (IQ3_M)",
        description: "Llama 3.2 1B with IQ3_M quantization. Smallest size, great for low-memory devices. 128k context. (657MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-IQ3_M.gguf?download=true",
        category: .text,
        sizeBytes: 657000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (IQ4_XS)",
        description: "Llama 3.2 1B with IQ4_XS quantization. Optimized 4-bit. 128k context. (743MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-IQ4_XS.gguf?download=true",
        category: .text,
        sizeBytes: 743000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q3_K_L)",
        description: "Llama 3.2 1B with Q3_K_L quantization. Large 3-bit variant. 128k context. (733MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q3_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 733000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q3_K_XL)",
        description: "Llama 3.2 1B with Q3_K_XL quantization. Extra-large 3-bit variant. 128k context. (796MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q3_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 796000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q4_0)",
        description: "Llama 3.2 1B with Q4_0 quantization. Standard 4-bit, good balance. 128k context. (773MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 773000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q4_0_4_4)",
        description: "Llama 3.2 1B with Q4_0_4_4 quantization. 4-bit ARM-optimized. 128k context. (771MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0_4_4.gguf?download=true",
        category: .text,
        sizeBytes: 771000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q4_0_4_8)",
        description: "Llama 3.2 1B with Q4_0_4_8 quantization. 4-bit ARM-optimized. 128k context. (771MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0_4_8.gguf?download=true",
        category: .text,
        sizeBytes: 771000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q4_0_8_8)",
        description: "Llama 3.2 1B with Q4_0_8_8 quantization. 4-bit ARM-optimized. 128k context. (771MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0_8_8.gguf?download=true",
        category: .text,
        sizeBytes: 771000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q4_K_L)",
        description: "Llama 3.2 1B with Q4_K_L quantization. Large K-quant 4-bit. 128k context. (871MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 871000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q4_K_M)",
        description: "Llama 3.2 1B with Q4_K_M quantization. Medium K-quant 4-bit, recommended. 128k context. (808MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 808000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q4_K_S)",
        description: "Llama 3.2 1B with Q4_K_S quantization. Small K-quant 4-bit. 128k context. (776MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 776000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q5_K_L)",
        description: "Llama 3.2 1B with Q5_K_L quantization. Large K-quant 5-bit. 128k context. (975MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q5_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 975000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q5_K_M)",
        description: "Llama 3.2 1B with Q5_K_M quantization. Medium K-quant 5-bit, high quality. 128k context. (912MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 912000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q5_K_S)",
        description: "Llama 3.2 1B with Q5_K_S quantization. Small K-quant 5-bit. 128k context. (893MB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q5_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 893000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q6_K)",
        description: "Llama 3.2 1B with Q6_K quantization. 6-bit, very high quality. 128k context. (1.02GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 1020000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q6_K_L)",
        description: "Llama 3.2 1B with Q6_K_L quantization. Large 6-bit, highest quality. 128k context. (1.09GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q6_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 1090000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (Q8_0)",
        description: "Llama 3.2 1B with Q8_0 quantization. 8-bit, near-original quality. 128k context. (1.32GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 1320000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 1B (f16)",
        description: "Llama 3.2 1B with f16 (full precision). Maximum quality, largest size. 128k context. (2.48GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-f16.gguf?download=true",
        category: .text,
        sizeBytes: 2480000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (IQ3_M)",
        description: "Llama 3.2 3B with IQ3_M quantization. Smallest size, great for low-memory devices. 128k context. (1.6GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-IQ3_M.gguf?download=true",
        category: .text,
        sizeBytes: 1600000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (IQ4_XS)",
        description: "Llama 3.2 3B with IQ4_XS quantization. Optimized 4-bit. 128k context. (1.83GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-IQ4_XS.gguf?download=true",
        category: .text,
        sizeBytes: 1830000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q3_K_L)",
        description: "Llama 3.2 3B with Q3_K_L quantization. Large 3-bit variant. 128k context. (1.82GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q3_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 1820000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q3_K_XL)",
        description: "Llama 3.2 3B with Q3_K_XL quantization. Extra-large 3-bit variant. 128k context. (1.91GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q3_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 1910000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q4_0)",
        description: "Llama 3.2 3B with Q4_0 quantization. Standard 4-bit, good balance. 128k context. (1.92GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 1920000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q4_0_4_4)",
        description: "Llama 3.2 3B with Q4_0_4_4 quantization. 4-bit ARM-optimized. 128k context. (1.92GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0_4_4.gguf?download=true",
        category: .text,
        sizeBytes: 1920000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q4_0_4_8)",
        description: "Llama 3.2 3B with Q4_0_4_8 quantization. 4-bit ARM-optimized. 128k context. (1.92GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0_4_8.gguf?download=true",
        category: .text,
        sizeBytes: 1920000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q4_0_8_8)",
        description: "Llama 3.2 3B with Q4_0_8_8 quantization. 4-bit ARM-optimized. 128k context. (1.92GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0_8_8.gguf?download=true",
        category: .text,
        sizeBytes: 1920000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q4_K_L)",
        description: "Llama 3.2 3B with Q4_K_L quantization. Large K-quant 4-bit. 128k context. (2.11GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 2110000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q4_K_M)",
        description: "Llama 3.2 3B with Q4_K_M quantization. Medium K-quant 4-bit, recommended. 128k context. (2.02GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 2020000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q4_K_S)",
        description: "Llama 3.2 3B with Q4_K_S quantization. Small K-quant 4-bit. 128k context. (1.93GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 1930000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q5_K_L)",
        description: "Llama 3.2 3B with Q5_K_L quantization. Large K-quant 5-bit. 128k context. (2.42GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q5_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 2420000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q5_K_M)",
        description: "Llama 3.2 3B with Q5_K_M quantization. Medium K-quant 5-bit, high quality. 128k context. (2.32GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 2320000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q5_K_S)",
        description: "Llama 3.2 3B with Q5_K_S quantization. Small K-quant 5-bit. 128k context. (2.27GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q5_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 2270000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q6_K)",
        description: "Llama 3.2 3B with Q6_K quantization. 6-bit, very high quality. 128k context. (2.64GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 2640000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q6_K_L)",
        description: "Llama 3.2 3B with Q6_K_L quantization. Large 6-bit, highest quality. 128k context. (2.74GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q6_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 2740000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (Q8_0)",
        description: "Llama 3.2 3B with Q8_0 quantization. 8-bit, near-original quality. 128k context. (3.42GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 3420000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Llama-3.2 3B (f16)",
        description: "Llama 3.2 3B with f16 (full precision). Maximum quality, largest size. 128k context. (6.43GB)",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-f16.gguf?download=true",
        category: .text,
        sizeBytes: 6430000000,
        source: "Meta via bartowski",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q2_K)",
        description: "IBM Granite 4.0 H-Tiny with Q2_K quantization. Smallest size. 128k context. (2.59GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q2_K.gguf?download=true",
        category: .text,
        sizeBytes: 2590000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q3_K_S)",
        description: "IBM Granite 4.0 H-Tiny with Q3_K_S quantization. Balanced size. 128k context. (3.06GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q3_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 3060000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q3_K_M)",
        description: "IBM Granite 4.0 H-Tiny with Q3_K_M quantization. Good quality. 128k context. (3.35GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q3_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 3350000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q3_K_L)",
        description: "IBM Granite 4.0 H-Tiny with Q3_K_L quantization. Better quality. 128k context. (3.6GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q3_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 3600000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q4_0)",
        description: "IBM Granite 4.0 H-Tiny with Q4_0 quantization. Good balance. 128k context. (3.96GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 3960000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q4_K_S)",
        description: "IBM Granite 4.0 H-Tiny with Q4_K_S quantization. High quality. 128k context. (4GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 4000000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q4_K_M)",
        description: "IBM Granite 4.0 H-Tiny with Q4_K_M quantization. Very high quality. 128k context. (4.23GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 4230000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q4_1)",
        description: "IBM Granite 4.0 H-Tiny with Q4_1 quantization. Enhanced quality. 128k context. (4.39GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_1.gguf?download=true",
        category: .text,
        sizeBytes: 4390000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q5_K_S)",
        description: "IBM Granite 4.0 H-Tiny with Q5_K_S quantization. Excellent quality. 128k context. (4.81GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 4810000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q5_0)",
        description: "IBM Granite 4.0 H-Tiny with Q5_0 quantization. Near-lossless. 128k context. (4.81GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_0.gguf?download=true",
        category: .text,
        sizeBytes: 4810000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q5_K_M)",
        description: "IBM Granite 4.0 H-Tiny with Q5_K_M quantization. Superior quality. 128k context. (4.95GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 4950000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q5_1)",
        description: "IBM Granite 4.0 H-Tiny with Q5_1 quantization. Premium quality. 128k context. (5.23GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_1.gguf?download=true",
        category: .text,
        sizeBytes: 5230000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q6_K)",
        description: "IBM Granite 4.0 H-Tiny with Q6_K quantization. Outstanding quality. 128k context. (5.71GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 5710000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Tiny (Q8_0)",
        description: "IBM Granite 4.0 H-Tiny with Q8_0 quantization. Ultimate quality. 128k context. (7.39GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 7390000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q2_K)",
        description: "IBM Granite 4.0 H-Small with Q2_K quantization. Smallest size. 128k context. (11.8GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q2_K.gguf?download=true",
        category: .text,
        sizeBytes: 11800000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 14),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q3_K_S)",
        description: "IBM Granite 4.0 H-Small with Q3_K_S quantization. Balanced size. 128k context. (14.1GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q3_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 14100000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 14, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q3_K_M)",
        description: "IBM Granite 4.0 H-Small with Q3_K_M quantization. Good quality. 128k context. (15.4GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q3_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 15400000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 15, recommendedRamGB: 18),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q3_K_L)",
        description: "IBM Granite 4.0 H-Small with Q3_K_L quantization. Better quality. 128k context. (16.5GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q3_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 16500000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 20),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q4_0)",
        description: "IBM Granite 4.0 H-Small with Q4_0 quantization. Good balance. 128k context. (18.3GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 18300000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 22),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q4_K_S)",
        description: "IBM Granite 4.0 H-Small with Q4_K_S quantization. High quality. 128k context. (18.4GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 18400000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 22),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q4_K_M)",
        description: "IBM Granite 4.0 H-Small with Q4_K_M quantization. Very high quality. 128k context. (19.5GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 19500000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 19, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q4_1)",
        description: "IBM Granite 4.0 H-Small with Q4_1 quantization. Enhanced quality. 128k context. (20.3GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_1.gguf?download=true",
        category: .text,
        sizeBytes: 20300000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q5_0)",
        description: "IBM Granite 4.0 H-Small with Q5_0 quantization. Near-lossless. 128k context. (22.2GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_0.gguf?download=true",
        category: .text,
        sizeBytes: 22200000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 22, recommendedRamGB: 26),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q5_K_S)",
        description: "IBM Granite 4.0 H-Small with Q5_K_S quantization. Excellent quality. 128k context. (22.2GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 22200000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 22, recommendedRamGB: 26),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q5_K_M)",
        description: "IBM Granite 4.0 H-Small with Q5_K_M quantization. Superior quality. 128k context. (22.9GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 22900000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 23, recommendedRamGB: 26),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q5_1)",
        description: "IBM Granite 4.0 H-Small with Q5_1 quantization. Premium quality. 128k context. (24.2GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_1.gguf?download=true",
        category: .text,
        sizeBytes: 24200000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 24, recommendedRamGB: 28),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q6_K)",
        description: "IBM Granite 4.0 H-Small with Q6_K quantization. Outstanding quality. 128k context. (26.5GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 26500000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 26, recommendedRamGB: 30),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (Q8_0)",
        description: "IBM Granite 4.0 H-Small with Q8_0 quantization. Ultimate quality. 128k context. (34.3GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 34300000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 34, recommendedRamGB: 40),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.0 H-Small (f16)",
        description: "IBM Granite 4.0 H-Small with f16 (full precision). Maximum quality, largest size. 128k context. (64.4GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-f16.gguf?download=true",
        category: .text,
        sizeBytes: 64400000000,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 64, recommendedRamGB: 80),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // Granite 4.2 3B Models (IBM). Q4_0 is the smallest listed variant.
    AIModel(
        name: "Granite 4.2 3B (Q4_0)",
        description: "IBM Granite 4.2 3B reasoning model with Q4_0 quantization. Standard 4-bit balance with built-in chain-of-thought thinking. 128k context. (2.13GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 2129118752,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q4_1)",
        description: "IBM Granite 4.2 3B reasoning model with Q4_1 quantization. Enhanced 4-bit quality with built-in chain-of-thought thinking. 128k context. (2.34GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_1.gguf?download=true",
        category: .text,
        sizeBytes: 2341783072,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q4_K_S)",
        description: "IBM Granite 4.2 3B reasoning model with Q4_K_S quantization. High quality compact with built-in chain-of-thought thinking. 128k context. (2.14GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 2142881312,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q4_K_M)",
        description: "IBM Granite 4.2 3B reasoning model with Q4_K_M quantization. Very high quality recommended with built-in chain-of-thought thinking. 128k context. (2.24GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 2244011552,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q5_0)",
        description: "IBM Granite 4.2 3B reasoning model with Q5_0 quantization. Near-lossless with built-in chain-of-thought thinking. 128k context. (2.55GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_0.gguf?download=true",
        category: .text,
        sizeBytes: 2554447392,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q5_1)",
        description: "IBM Granite 4.2 3B reasoning model with Q5_1 quantization. Premium quality with built-in chain-of-thought thinking. 128k context. (2.77GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_1.gguf?download=true",
        category: .text,
        sizeBytes: 2767111712,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q5_K_S)",
        description: "IBM Granite 4.2 3B reasoning model with Q5_K_S quantization. Excellent quality with built-in chain-of-thought thinking. 128k context. (2.55GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 2554447392,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q5_K_M)",
        description: "IBM Granite 4.2 3B reasoning model with Q5_K_M quantization. Superior quality with built-in chain-of-thought thinking. 128k context. (2.61GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 2613634592,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q6_K)",
        description: "IBM Granite 4.2 3B reasoning model with Q6_K quantization. Outstanding quality with built-in chain-of-thought thinking. 128k context. (3.01GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 3006359072,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (Q8_0)",
        description: "IBM Granite 4.2 3B reasoning model with Q8_0 quantization. Ultimate quality with built-in chain-of-thought thinking. 128k context. (3.89GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 3892651552,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 3B (bf16)",
        description: "IBM Granite 4.2 3B reasoning model with bf16 quantization. Full precision unquantized with built-in chain-of-thought thinking. 128k context. (7.32GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-bf16.gguf?download=true",
        category: .text,
        sizeBytes: 7323461152,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 9, recommendedRamGB: 12),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),

    // Granite 4.2 8B Models (IBM)
    AIModel(
        name: "Granite 4.2 8B (Q2_K)",
        description: "IBM Granite 4.2 8B reasoning model with Q2_K quantization. Smallest size with built-in chain-of-thought thinking. 128k context. (3.41GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q2_K.gguf?download=true",
        category: .text,
        sizeBytes: 3412312192,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q3_K_S)",
        description: "IBM Granite 4.2 8B reasoning model with Q3_K_S quantization. Balanced size with built-in chain-of-thought thinking. 128k context. (3.94GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q3_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 3942957184,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q3_K_M)",
        description: "IBM Granite 4.2 8B reasoning model with Q3_K_M quantization. Good quality with built-in chain-of-thought thinking. 128k context. (4.35GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q3_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 4347052160,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q3_K_L)",
        description: "IBM Granite 4.2 8B reasoning model with Q3_K_L quantization. Better quality with built-in chain-of-thought thinking. 128k context. (4.70GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q3_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 4699897984,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q4_0)",
        description: "IBM Granite 4.2 8B reasoning model with Q4_0 quantization. Standard 4-bit balance with built-in chain-of-thought thinking. 128k context. (5.06GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 5055955072,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q4_1)",
        description: "IBM Granite 4.2 8B reasoning model with Q4_1 quantization. Enhanced 4-bit quality with built-in chain-of-thought thinking. 128k context. (5.58GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_1.gguf?download=true",
        category: .text,
        sizeBytes: 5579718784,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q4_K_S)",
        description: "IBM Granite 4.2 8B reasoning model with Q4_K_S quantization. High quality compact with built-in chain-of-thought thinking. 128k context. (5.09GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 5090820224,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q4_K_M)",
        description: "IBM Granite 4.2 8B reasoning model with Q4_K_M quantization. Very high quality recommended with built-in chain-of-thought thinking. 128k context. (5.35GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 5347917952,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q5_0)",
        description: "IBM Granite 4.2 8B reasoning model with Q5_0 quantization. Near-lossless with built-in chain-of-thought thinking. 128k context. (6.10GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_0.gguf?download=true",
        category: .text,
        sizeBytes: 6103482496,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q5_1)",
        description: "IBM Granite 4.2 8B reasoning model with Q5_1 quantization. Premium quality with built-in chain-of-thought thinking. 128k context. (6.63GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_1.gguf?download=true",
        category: .text,
        sizeBytes: 6627246208,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q5_K_S)",
        description: "IBM Granite 4.2 8B reasoning model with Q5_K_S quantization. Excellent quality with built-in chain-of-thought thinking. 128k context. (6.10GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 6103482496,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q5_K_M)",
        description: "IBM Granite 4.2 8B reasoning model with Q5_K_M quantization. Superior quality with built-in chain-of-thought thinking. 128k context. (6.25GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 6253887616,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q6_K)",
        description: "IBM Granite 4.2 8B reasoning model with Q6_K quantization. Outstanding quality with built-in chain-of-thought thinking. 128k context. (7.22GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 7216480384,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 9, recommendedRamGB: 12),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (Q8_0)",
        description: "IBM Granite 4.2 8B reasoning model with Q8_0 quantization. Ultimate quality with built-in chain-of-thought thinking. 128k context. (9.35GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 9345613952,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 11, recommendedRamGB: 14),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 8B (bf16)",
        description: "IBM Granite 4.2 8B reasoning model with bf16 quantization. Full precision unquantized with built-in chain-of-thought thinking. 128k context. (17.59GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-bf16.gguf?download=true",
        category: .text,
        sizeBytes: 17587421312,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),

    // Granite 4.2 30B Models (IBM)
    AIModel(
        name: "Granite 4.2 30B (Q2_K)",
        description: "IBM Granite 4.2 30B reasoning model with Q2_K quantization. Smallest size with built-in chain-of-thought thinking. 128k context. (10.86GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q2_K.gguf?download=true",
        category: .text,
        sizeBytes: 10858656480,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q3_K_S)",
        description: "IBM Granite 4.2 30B reasoning model with Q3_K_S quantization. Balanced size with built-in chain-of-thought thinking. 128k context. (12.75GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q3_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 12745896672,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 15, recommendedRamGB: 18),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q3_K_M)",
        description: "IBM Granite 4.2 30B reasoning model with Q3_K_M quantization. Good quality with built-in chain-of-thought thinking. 128k context. (14.13GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q3_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 14133162720,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 15, recommendedRamGB: 18),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q3_K_L)",
        description: "IBM Granite 4.2 30B reasoning model with Q3_K_L quantization. Better quality with built-in chain-of-thought thinking. 128k context. (15.31GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q3_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 15306519264,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 15, recommendedRamGB: 18),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q4_0)",
        description: "IBM Granite 4.2 30B reasoning model with Q4_0 quantization. Standard 4-bit balance with built-in chain-of-thought thinking. 128k context. (16.58GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 16579556064,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q4_1)",
        description: "IBM Granite 4.2 30B reasoning model with Q4_1 quantization. Enhanced 4-bit quality with built-in chain-of-thought thinking. 128k context. (18.38GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_1.gguf?download=true",
        category: .text,
        sizeBytes: 18383631072,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q4_K_S)",
        description: "IBM Granite 4.2 30B reasoning model with Q4_K_S quantization. High quality compact with built-in chain-of-thought thinking. 128k context. (16.72GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 16715870944,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q4_K_M)",
        description: "IBM Granite 4.2 30B reasoning model with Q4_K_M quantization. Very high quality recommended with built-in chain-of-thought thinking. 128k context. (17.72GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 17721455328,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q5_0)",
        description: "IBM Granite 4.2 30B reasoning model with Q5_0 quantization. Near-lossless with built-in chain-of-thought thinking. 128k context. (20.19GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_0.gguf?download=true",
        category: .text,
        sizeBytes: 20187706080,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 22, recommendedRamGB: 28),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q5_1)",
        description: "IBM Granite 4.2 30B reasoning model with Q5_1 quantization. Premium quality with built-in chain-of-thought thinking. 128k context. (21.99GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_1.gguf?download=true",
        category: .text,
        sizeBytes: 21991781088,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 22, recommendedRamGB: 28),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q5_K_S)",
        description: "IBM Granite 4.2 30B reasoning model with Q5_K_S quantization. Excellent quality with built-in chain-of-thought thinking. 128k context. (20.19GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_K_S.gguf?download=true",
        category: .text,
        sizeBytes: 20187706080,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 22, recommendedRamGB: 28),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q5_K_M)",
        description: "IBM Granite 4.2 30B reasoning model with Q5_K_M quantization. Superior quality with built-in chain-of-thought thinking. 128k context. (20.78GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 20775957216,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 22, recommendedRamGB: 28),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q6_K)",
        description: "IBM Granite 4.2 30B reasoning model with Q6_K quantization. Outstanding quality with built-in chain-of-thought thinking. 128k context. (24.02GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 24021365472,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 26, recommendedRamGB: 32),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (Q8_0)",
        description: "IBM Granite 4.2 30B reasoning model with Q8_0 quantization. Ultimate quality with built-in chain-of-thought thinking. 128k context. (58.56GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 31111705312,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 34, recommendedRamGB: 40),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.2 30B (bf16)",
        description: "IBM Granite 4.2 30B reasoning model in full bfloat16 precision (2 shards). Maximum quality with built-in chain-of-thought thinking. 128k context. (58.56GB)",
        url: "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-bf16-00001-of-00002.gguf?download=true",
        category: .text,
        sizeBytes: 58558182336,
        source: "IBM Granite",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 62, recommendedRamGB: 72),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: [
            "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-bf16-00002-of-00002.gguf?download=true"
        ]
    ),

    AIModel(
        name: "LFM-2.5 1.2B Instruct (Q4_0)",
        description: "LiquidAI's 1.2B instruct model. Q4_0 quantization. 128k context.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 696000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 1.2B Instruct (Q4_K_M)",
        description: "LiquidAI's 1.2B instruct model. Q4_K_M quantization. 128k context.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 731000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 1.2B Instruct (Q8_0)",
        description: "LiquidAI's 1.2B instruct model. Q8_0 quantization. 128k context.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 1250000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 1.2B Thinking (Q4_0)",
        description: "LiquidAI's 1.2B thinking model. Q4_0 quantization. 128k context. Supports 'thinking' mode.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/main/LFM2.5-1.2B-Thinking-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 696000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 1.2B Thinking (Q4_K_M)",
        description: "LiquidAI's 1.2B thinking model. Q4_K_M quantization. 128k context. Supports 'thinking' mode.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/main/LFM2.5-1.2B-Thinking-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 731000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 1.2B Thinking (Q8_0)",
        description: "LiquidAI's 1.2B thinking model. Q8_0 quantization. 128k context. Supports 'thinking' mode.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/main/LFM2.5-1.2B-Thinking-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 1250000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    
    // MARK: - LFM-2.5 2.6B Models (LiquidAI GGUF)
    AIModel(
        name: "LFM-2.5 2.6B (Q4_0)",
        description: "LiquidAI's 2.6B parameter hybrid model. Q4_0 quantization. 128k context. (1.59GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 1593894720,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 2.6B (Q4_K_M)",
        description: "LiquidAI's 2.6B parameter hybrid model. Q4_K_M quantization, recommended. 128k context. (1.67GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 1674454848,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 2.6B (Q5_K_M)",
        description: "LiquidAI's 2.6B parameter hybrid model. Q5_K_M quantization. 128k context. (1.94GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 1939744576,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 5),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 2.6B (Q6_K)",
        description: "LiquidAI's 2.6B parameter hybrid model. Q6_K quantization. 128k context. (2.22GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 2221614912,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 2.6B (Q8_0)",
        description: "LiquidAI's 2.6B parameter hybrid model. Q8_0 quantization. 128k context. (2.87GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 2874779456,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 2.6B (BF16)",
        description: "LiquidAI's 2.6B parameter hybrid model. BF16 (bfloat16 precision) variant. 128k context. (5.40GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-BF16.gguf?download=true",
        category: .text,
        sizeBytes: 5403158336,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 9),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 2.6B (F16)",
        description: "LiquidAI's 2.6B parameter hybrid model. F16 (float16 precision) variant. 128k context. (5.40GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-F16.gguf?download=true",
        category: .text,
        sizeBytes: 5403158336,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 9),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    
    // MARK: - LFM3 1.7B Models (LiquidAI GGUF, lfm1.0 license, needs llama.cpp b11946+)
    AIModel(
        name: "LFM3 1.7B (Q4_0)",
        description: "LiquidAI's 1.7B LFM3 hybrid model. Q4_0 quantization (quantization-aware distilled). 256k context. Supports 'thinking' mode and tool calling. (1.05GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-QAD-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 1049615680,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 1.7B (Q4_K_M)",
        description: "LiquidAI's 1.7B LFM3 hybrid model. Q4_K_M quantization. 256k context. Supports 'thinking' mode and tool calling. (1.10GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 1099627808,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 1.7B (Q5_K_M)",
        description: "LiquidAI's 1.7B LFM3 hybrid model. Q5_K_M quantization. 256k context. Supports 'thinking' mode and tool calling. (1.26GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 1258663200,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 1.7B (Q6_K)",
        description: "LiquidAI's 1.7B LFM3 hybrid model. Q6_K quantization. 256k context. Supports 'thinking' mode and tool calling. (1.43GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 1427638304,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 1.7B (Q8_0)",
        description: "LiquidAI's 1.7B LFM3 hybrid model. Q8_0 quantization. 256k context. Supports 'thinking' mode and tool calling. (1.85GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 1846238496,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 5),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 1.7B (BF16)",
        description: "LiquidAI's 1.7B LFM3 hybrid model. BF16 (bfloat16 precision) variant. 256k context. Supports 'thinking' mode and tool calling. (3.47GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-BF16.gguf?download=true",
        category: .text,
        sizeBytes: 3466626336,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 6),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 1.7B (F16)",
        description: "LiquidAI's 1.7B LFM3 hybrid model. F16 (float16 precision) variant. 256k context. Supports 'thinking' mode and tool calling. (3.47GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-F16.gguf?download=true",
        category: .text,
        sizeBytes: 3466626336,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 6),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),

    // MARK: - LFM-2.5 8B Models (LiquidAI GGUF - MoE, 8.3B total / 1.5B active params)
    AIModel(
        name: "LFM2.5-8B-A1B (Q4_0)",
        description: "Liquid's 8.3B parameter MoE model (1.5B active). Q4_0 quantization. 131k context. (4.84GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 4844678368,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2.5-8B-A1B (Q4_K_M)",
        description: "Liquid's 8.3B parameter MoE model (1.5B active). Q4_K_M quantization, recommended. 131k context. (5.16GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 5155564768,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 9),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2.5-8B-A1B (Q5_K_M)",
        description: "Liquid's 8.3B parameter MoE model (1.5B active). Q5_K_M quantization. 131k context. (6.03GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 6030339296,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2.5-8B-A1B (Q6_K)",
        description: "Liquid's 8.3B parameter MoE model (1.5B active). Q6_K quantization. 131k context. (6.96GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 6959787232,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 9, recommendedRamGB: 11),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2.5-8B-A1B (Q8_0)",
        description: "Liquid's 8.3B parameter MoE model (1.5B active). Q8_0 quantization. 131k context. (9.01GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 9010195680,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 11, recommendedRamGB: 14),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2.5-8B-A1B (BF16)",
        description: "Liquid's 8.3B parameter MoE model (1.5B active). BF16 (bfloat16 precision) variant. 131k context. (16.95GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-BF16.gguf?download=true",
        category: .text,
        sizeBytes: 16947260640,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2.5-8B-A1B (F16)",
        description: "Liquid's 8.3B parameter MoE model (1.5B active). F16 (float16 precision) variant. 131k context. (16.95GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-F16.gguf?download=true",
        category: .text,
        sizeBytes: 16947260640,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - LFM2.5-24B-A2B Models (LiquidAI GGUF - MoE reasoning, 24B total / 2B active params), pinned to the official repo
    AIModel(
        name: "LFM2.5-24B-A2B (Q2_K_L)",
        description: "Liquid's 24B parameter MoE reasoning model (2B active). Q2_K_L quantization-aware distilled (QAD) build: most expert weights Q2_K, some layers Q4_K. Smallest variant. Always thinks before answering. 131k context. (9.54GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/resolve/d790f111166905bfb36a81e12a403701ac23a1ca/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf?download=true",
        category: .text,
        sizeBytes: 9535455392,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 11, recommendedRamGB: 14),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2.5-24B-A2B (Q4_0)",
        description: "Liquid's 24B parameter MoE reasoning model (2B active). Q4_0 quantization-aware distilled (QAD) build. Always thinks before answering. 131k context. (13.58GB)",
        url: "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/resolve/d790f111166905bfb36a81e12a403701ac23a1ca/LFM2.5-24B-A2B-QAD-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 13578190880,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 18),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2-24B-A2B (Q4_0)",
        description: "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q4_0 quantization. 32k context. Multilingual (9 languages).",
        url: "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 13500000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 18),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2-24B-A2B (Q4_K_M)",
        description: "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q4_K_M quantization. 32k context. Multilingual (9 languages).",
        url: "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 14400000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 18),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2-24B-A2B (Q5_K_M)",
        description: "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q5_K_M quantization for better quality. 32k context. Multilingual (9 languages).",
        url: "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 16900000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 18, recommendedRamGB: 24),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2-24B-A2B (Q6_K)",
        description: "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q6_K quantization for high quality. 32k context. Multilingual (9 languages).",
        url: "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 19600000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 20, recommendedRamGB: 24),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM2-24B-A2B (Q8_0)",
        description: "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q8_0 quantization - near full quality. 32k context. Multilingual (9 languages).",
        url: "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 25400000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 28, recommendedRamGB: 32),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 1.6B (BF16)",
        description: "LiquidAI's 1.6B vision-language model. BF16 precision. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2340000000,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 1.6B (F16)",
        description: "LiquidAI's 1.6B vision-language model. F16 precision. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2340000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 1.6B (Q4_0)",
        description: "LiquidAI's 1.6B vision-language model. Q4_0 quantization. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-Q4_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 696000000,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 1.6B (Q8_0)",
        description: "LiquidAI's 1.6B vision-language model. Q8_0 quantization. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1250000000,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 5),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 1.6B (Vision Projector, BF16)",
        description: "Vision Projector for LFM-2.5 VL models. BF16 variant required for image input. Download this to enable vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/mmproj-LFM2.5-VL-1.6b-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 856000000,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 1.6B (Vision Projector, Q8_0)",
        description: "Vision Projector for LFM-2.5 VL models. Q8_0 quantized variant for smaller size. Download this to enable vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 583000000,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Aion 1.0 Instruct 2.3B (Microsoft GGUF, MIT; `aion` architecture from llmhub-aion.patch)
    AIModel(
        name: "Aion 1.0 Instruct 2.3B (Q4_0)",
        description: "Microsoft's Aion 1.0 Instruct 2.3B, the small model built for on-device use in Windows. Q4_0 quantization, matching the block-32 int4 it was trained for. 32k context. MIT license. (1.40GB)",
        url: "https://huggingface.co/timmyboy26/aion-1.0-instruct-2.3b-q4_0-gguf/resolve/b783c0eec446e1c4f02b60d2ca7a6e60e0533d7f/Aion-1.0-Instruct-2.3B-Q4_0.gguf?download=true",
        category: .text,
        sizeBytes: 1401770144,
        source: "Microsoft",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // The same model as LiteRT-LM int8 (litert-torch export, stock LiteRT-LM, no runtime patch). Its embedded chat
    // template also accepts list-of-parts content. The KV cache is fixed at 4,096 tokens and there is no MTP drafter.
    AIModel(
        name: "Aion 1.0 Instruct 2.3B (LiteRT-LM)",
        description: "Microsoft's Aion 1.0 Instruct 2.3B, the small model built for on-device use in Windows, in LiteRT-LM format. INT8 quantization, runs on CPU and GPU. 4k context. MIT license. (2.33GB)",
        url: "https://huggingface.co/timmyboy26/aion-1.0-instruct-2.3b-litert-lm/resolve/98f0ae6116bcdbff88044551d8bca77d9765c97a/Aion-1.0-Instruct-2.3B_q8_ekv4096.litertlm?download=true",
        category: .text,
        sizeBytes: 2333097680,
        source: "Microsoft",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 12),
        contextWindowSize: 4096,
        modelFormat: .litertlm,
        additionalFiles: []
    ),
    // MARK: - LFM3 VL 2B Models (LiquidAI Vision-Language GGUF, lfm1.0 license, images only)
    AIModel(
        name: "LFM3 VL 2B (BF16)",
        description: "LiquidAI's 2B LFM3 vision-language model. BF16 precision. 128k context. Supports image + text input and 'thinking' mode. Requires mmproj for vision. (3.47GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 3466626336,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 VL 2B (F16)",
        description: "LiquidAI's 2B LFM3 vision-language model. F16 precision. 128k context. Supports image + text input and 'thinking' mode. Requires mmproj for vision. (3.47GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 3466626336,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 VL 2B (Q4_0)",
        description: "LiquidAI's 2B LFM3 vision-language model. Q4_0 quantization (quantization-aware distilled). 128k context. Supports image + text input and 'thinking' mode. Requires mmproj for vision. (1.05GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-QAD-Q4_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1049615648,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 VL 2B (Q8_0)",
        description: "LiquidAI's 2B LFM3 vision-language model. Q8_0 quantization. 128k context. Supports image + text input and 'thinking' mode. Requires mmproj for vision. (1.85GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1846238496,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 5),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 VL 2B (Vision Projector, BF16)",
        description: "Vision Projector for LFM3 VL 2B models. BF16 variant required for image input. Download this to enable vision.",
        url: "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/mmproj-LFM3-VL-2B-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 378996032,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 VL 2B (Vision Projector, Q8_0)",
        description: "Vision Projector for LFM3 VL 2B models. Q8_0 quantized variant for smaller size. Download this to enable vision.",
        url: "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/mmproj-LFM3-VL-2B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 203031872,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - LFM3 speech models (LiquidAI GGUF): audio in, interleaved text and 24 kHz speech out (llmhub_voice.h)
    AIModel(
        name: "LFM3 Audio 2B (Q4_0)",
        description: "LiquidAI's LFM3 Audio 2B speech model. Hears your voice and answers out loud in VibeVoice, no separate speech recognizer or voice needed. Voice chat in English, speech recognition and synthesis in 18 languages. Requires its audio projector. 32k context. LFM Open License v1.0. (1.05GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/39670cb5c42e9c4bfe046519ba7ffbe47f9552ad/LFM3-Audio-2B-Q4_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1049613856,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 Audio 2B (Audio Projector, Q8_0)",
        description: "Audio projector for LFM3 Audio 2B: the audio encoder and the speech decoder. Download this to talk with the model. LFM Open License v1.0. (304MB)",
        url: "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/39670cb5c42e9c4bfe046519ba7ffbe47f9552ad/mmproj-LFM3-Audio-2B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 303811840,
        source: "LiquidAI",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 Omni 2B (Q4_0)",
        description: "LiquidAI's LFM3 Omni 2B model. Sees images and video, hears audio, and answers in text or out loud. Powers Live Camera and VibeVoice. Requires its projector. 32k context. LFM Open License v1.0. (1.05GB)",
        url: "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72/LFM3-Omni-2B-Q4_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1049617920,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM3 Omni 2B (Vision Projector, Q8_0)",
        description: "Projector for LFM3 Omni 2B: the vision and audio encoders and the speech decoder. Download this for image, audio and speech. LFM Open License v1.0. (507MB)",
        url: "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72/mmproj-LFM3-Omni-2B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 506842528,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - LFM-2.5 VL 3B Models (LiquidAI Vision-Language GGUF)
    AIModel(
        name: "LFM-2.5 VL 3B (Q4_0)",
        description: "LiquidAI's 3B vision-language model. Q4_0 quantization. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q4_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1593894112,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (Q4_K_M)",
        description: "LiquidAI's 3B vision-language model. Q4_K_M quantization, recommended. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q4_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1674454240,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (Q5_K_M)",
        description: "LiquidAI's 3B vision-language model. Q5_K_M quantization. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q5_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 1939743968,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 5),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (Q6_K)",
        description: "LiquidAI's 3B vision-language model. Q6_K quantization. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q6_K.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2221614304,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (Q8_0)",
        description: "LiquidAI's 3B vision-language model. Q8_0 quantization. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2874778848,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (BF16)",
        description: "LiquidAI's 3B vision-language model. BF16 precision. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 5403157728,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 9),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (F16)",
        description: "LiquidAI's 3B vision-language model. F16 precision. Supports vision + text. Requires mmproj for vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 5403157728,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 9),
        contextWindowSize: 128000,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (Vision Projector, BF16)",
        description: "Vision Projector for LFM-2.5 VL 3B models. BF16 variant required for image input. Download this to enable vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/mmproj-LFM2.5-VL-3B-BF16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 855762560,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (Vision Projector, F16)",
        description: "Vision Projector for LFM-2.5 VL 3B models. F16 variant required for image input. Download this to enable vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/mmproj-LFM2.5-VL-3B-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 853993088,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "LFM-2.5 VL 3B (Vision Projector, Q8_0)",
        description: "Vision Projector for LFM-2.5 VL 3B models. Q8_0 quantized variant for smaller size. Download this to enable vision.",
        url: "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/mmproj-LFM2.5-VL-3B-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 583109120,
        source: "LiquidAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 3B Instruct (Q4_K_M)",
        description: "MistralAI's 3B instruct model. Q4_K_M quantization. 32k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2150000000,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 3B Instruct (Q5_K_M)",
        description: "MistralAI's 3B instruct model. Q5_K_M quantization. 32k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q5_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2470000000,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 7),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 3B Instruct (Q8_0)",
        description: "MistralAI's 3B instruct model. Q8_0 quantization. 32k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 3650000000,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 262144,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 3B Instruct (Vision Projector, BF16)",
        description: "Multimodal Vision Projector for Ministral-3 3B models. Specifically the BF16 variant required for image input capabilities. Download this if you want to enable Vision for Ministral models.",
        url: "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf?download=true",
        category: .multimodal,
        sizeBytes: 842000000,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Ministral-3 8B Instruct Models (MistralAI GGUF)
    AIModel(
        name: "Ministral-3 8B Instruct (Q4_K_M)",
        description: "MistralAI's 8B instruct model. Q4_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 5198911904,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 8B Instruct (Q5_K_M)",
        description: "MistralAI's 8B instruct model. Q5_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-Q5_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 6059268512,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 8B Instruct (Q8_0)",
        description: "MistralAI's 8B instruct model. Q8_0 quantization. 128k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 9029392800,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 12),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 8B Instruct (Vision Projector, BF16)",
        description: "Multimodal Vision Projector for Ministral-3 8B models. Specifically the BF16 variant required for image input capabilities.",
        url: "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf?download=true",
        category: .multimodal,
        sizeBytes: 858283168,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Ministral-3 14B Instruct Models (MistralAI GGUF)
    AIModel(
        name: "Ministral-3 14B Instruct (Q4_K_M)",
        description: "MistralAI's 14B instruct model. Q4_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 8239593024,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 12),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 14B Instruct (Q5_K_M)",
        description: "MistralAI's 14B instruct model. Q5_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q5_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 9621091904,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 14B Instruct (Q8_0)",
        description: "MistralAI's 14B instruct model. Q8_0 quantization. 128k context. Supports Vision (Requires mmproj).",
        url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 14359836224,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 20),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Ministral-3 14B Instruct (Vision Projector, BF16)",
        description: "Multimodal Vision Projector for Ministral-3 14B models. Specifically the BF16 variant required for image input capabilities.",
        url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-BF16-mmproj.gguf?download=true",
        category: .multimodal,
        sizeBytes: 879258784,
        source: "MistralAI",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "GPT-OSS 20B (Q4_K_M)",
        description: "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q4_K_M quantization. 128k context. Uses Harmony chat format. Supports reasoning modes (low/medium/high).",
        url: "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 11600000000,
        source: "OpenAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 14, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "GPT-OSS 20B (Q5_K_M)",
        description: "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q5_K_M quantization for better quality. 128k context. Uses Harmony chat format. Supports reasoning modes.",
        url: "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 11700000000,
        source: "OpenAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 14, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "GPT-OSS 20B (Q6_K)",
        description: "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q6_K quantization for high quality. 128k context. Uses Harmony chat format. Supports reasoning modes.",
        url: "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 12000000000,
        source: "OpenAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 14, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "GPT-OSS 20B (Q8_0)",
        description: "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q8_0 quantization - near full quality. 128k context. Uses Harmony chat format. Supports reasoning modes.",
        url: "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 12100000000,
        source: "OpenAI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 14, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma-3 4B (Q4_0, GGUF)",
        description: "Google Gemma-3 4B quantized GGUF (Q4_0). Supports text + vision — download the Vision Projector (mmproj) to enable image input.",
        url: "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2370065536,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma-3 4B (Vision Projector, BF16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma-3 4B. BF16 variant for accurate visual encodings.",
        url: "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/mmproj-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 851251328,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma-3 12B (Q4_0, GGUF)",
        description: "Google Gemma-3 12B quantized GGUF (Q4_0). Supports text + vision — download the Vision Projector (mmproj) to enable image input.",
        url: "https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/resolve/main/gemma-3-12b-it-Q4_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 6909282656,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma-3 12B (Vision Projector, BF16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma-3 12B. BF16 variant for accurate visual encodings.",
        url: "https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/resolve/main/mmproj-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 854200448,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Granite 4.1 3B Models (Unsloth)
    AIModel(
        name: "Granite 4.1 3B (Q2_K_XL)",
        description: "IBM Granite 4.1 3B with Q2_K_XL quantization. Ultra-compact 2-bit variant for low-memory devices. 512K context. (1.32GB)",
        url: "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q2_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 1414548800,
        source: "IBM via Unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 524288,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.1 3B (IQ3_XXS)",
        description: "IBM Granite 4.1 3B with IQ3_XXS quantization. Ultra-compact 3-bit variant. 512K context. (1.32GB)",
        url: "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-IQ3_XXS.gguf?download=true",
        category: .text,
        sizeBytes: 1416576320,
        source: "IBM via Unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 524288,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.1 3B (Q3_K_XL)",
        description: "IBM Granite 4.1 3B with Q3_K_XL quantization. Balanced 3-bit variant. 512K context. (1.67GB)",
        url: "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q3_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 1794667840,
        source: "IBM via Unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 524288,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.1 3B (Q4_K_XL)",
        description: "IBM Granite 4.1 3B with Q4_K_XL quantization. Standard 4-bit variant. 512K context. (2.00GB)",
        url: "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q4_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 2152381760,
        source: "IBM via Unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 524288,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.1 3B (Q5_K_XL)",
        description: "IBM Granite 4.1 3B with Q5_K_XL quantization. High-quality 5-bit variant. 512K context. (2.28GB)",
        url: "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q5_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 2453939520,
        source: "IBM via Unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 524288,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.1 3B (Q6_K_XL)",
        description: "IBM Granite 4.1 3B with Q6_K_XL quantization. High-quality 6-bit variant. 512K context. (2.84GB)",
        url: "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q6_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 3048299840,
        source: "IBM via Unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 524288,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Granite 4.1 3B (Q8_K_XL)",
        description: "IBM Granite 4.1 3B with Q8_K_XL quantization. Maximum quality 8-bit variant. 512K context. (3.99GB)",
        url: "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q8_K_XL.gguf?download=true",
        category: .text,
        sizeBytes: 4284472640,
        source: "IBM via Unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 524288,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Gemma 4 E2B (2B active params)
    AIModel(
        name: "Gemma 4 E2B (Q3_K_M)",
        description: "Google Gemma 4 E2B with Q3_K_M quantization (2.54 GB). 2B effective active params. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/f7c65a52de0efed3b8ab461e02e4448b3f760a01/gemma-4-E2B-it-Q3_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 2536779136,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E2B (Q4_K_M)",
        description: "Google Gemma 4 E2B with Q4_K_M quantization (3.11 GB). Recommended balance of quality and size. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/f7c65a52de0efed3b8ab461e02e4448b3f760a01/gemma-4-E2B-it-Q4_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 3106731392,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E2B (Q5_K_M)",
        description: "Google Gemma 4 E2B with Q5_K_M quantization (3.36 GB). Higher-quality 5-bit variant. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/f7c65a52de0efed3b8ab461e02e4448b3f760a01/gemma-4-E2B-it-Q5_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 3356030336,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 7),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E2B (Q8_0)",
        description: "Google Gemma 4 E2B with Q8_0 quantization (5.05 GB). Near full quality. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/f7c65a52de0efed3b8ab461e02e4448b3f760a01/gemma-4-E2B-it-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 5048345984,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 9),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E2B (Vision Projector, F16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 E2B. F16 variant for accurate visual encodings. (986 MB)",
        url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/f7c65a52de0efed3b8ab461e02e4448b3f760a01/mmproj-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 985654208,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Gemma 4 E4B (4B active params)
    AIModel(
        name: "Gemma 4 E4B (Q3_K_M)",
        description: "Google Gemma 4 E4B with Q3_K_M quantization (4.06 GB). 4B effective active params. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/960a8cd001a5ec7a679e2c5d93f9916238e76d10/gemma-4-E4B-it-Q3_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 4058130816,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E4B (Q4_K_M)",
        description: "Google Gemma 4 E4B with Q4_K_M quantization (4.98 GB). Recommended balance of quality and size. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/960a8cd001a5ec7a679e2c5d93f9916238e76d10/gemma-4-E4B-it-Q4_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 4977164672,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 7, recommendedRamGB: 10),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E4B (Q5_K_M)",
        description: "Google Gemma 4 E4B with Q5_K_M quantization (5.48 GB). Higher-quality 5-bit variant. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/960a8cd001a5ec7a679e2c5d93f9916238e76d10/gemma-4-E4B-it-Q5_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 5481791872,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 12),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E4B (Q8_0)",
        description: "Google Gemma 4 E4B with Q8_0 quantization (8.19 GB). Near full quality. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/960a8cd001a5ec7a679e2c5d93f9916238e76d10/gemma-4-E4B-it-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 8192946560,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 14),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E4B (Vision Projector, F16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 E4B. F16 variant for accurate visual encodings. (990 MB)",
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/960a8cd001a5ec7a679e2c5d93f9916238e76d10/mmproj-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 990372800,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Gemma 4 LiteRT-LM (Google native on-device, GPU/Metal)
    AIModel(
        name: "Gemma 4 E2B (LiteRT-LM)",
        description: "Google Gemma 4 E2B via LiteRT-LM — Google's native on-device runtime with GPU/Metal acceleration. Multimodal: supports text + vision + audio with MTP acceleration. 32k context. (2.41 GB)",
        url: "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/a4a831c060880f3733135ad22f10e0e9f758f45d/gemma-4-E2B-it.litertlm?download=true",
        category: .multimodal,
        sizeBytes: 2588147712,
        source: "Google via LiteRT Community",
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 32768,
        modelFormat: .litertlm,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 E4B (LiteRT-LM)",
        description: "Google Gemma 4 E4B via LiteRT-LM — Google's native on-device runtime with GPU/Metal acceleration. Multimodal: supports text + vision + audio with MTP acceleration. 32k context. (3.41 GB)",
        url: "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/28299f30ee4d43294517a4ac93abd6163412f07f/gemma-4-E4B-it.litertlm?download=true",
        category: .multimodal,
        sizeBytes: 3659530240,
        source: "Google via LiteRT Community",
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 32768,
        modelFormat: .litertlm,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 12B (LiteRT-LM)",
        description: "Google Gemma 4 12B via LiteRT-LM — Google's native on-device runtime with GPU/Metal acceleration. Multimodal: supports text + vision + audio with MTP acceleration. 32k context. (6.88 GB)",
        url: "https://huggingface.co/litert-community/gemma-4-12B-it-litert-lm/resolve/7a0b1ce0ea821bcd01c5f72af84155e02191152f/gemma-4-12B-it.litertlm?download=true",
        category: .multimodal,
        sizeBytes: 6883278368,
        source: "Google via LiteRT Community",
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsGpu: true,
        supportsMtp: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .litertlm,
        additionalFiles: []
    ),
    // MARK: - Gemma 4 12B (12B active params)
    AIModel(
        name: "Gemma 4 12B (Q3_K_M)",
        description: "Google Gemma 4 12B with Q3_K_M quantization (5.69 GB). 12B parameters. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/b2f1b1f5549253e499db75d34f94acb233d8b7ca/gemma-4-12b-it-Q3_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 5693871520,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 14),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 12B (Q4_K_M)",
        description: "Google Gemma 4 12B with Q4_K_M quantization (7.12 GB). Recommended balance of quality and size. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/b2f1b1f5549253e499db75d34f94acb233d8b7ca/gemma-4-12b-it-Q4_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 7121860000,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 12B (Q5_K_M)",
        description: "Google Gemma 4 12B with Q5_K_M quantization (8.41 GB). Higher-quality 5-bit variant. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/b2f1b1f5549253e499db75d34f94acb233d8b7ca/gemma-4-12b-it-Q5_K_M.gguf?download=true",
        category: .multimodal,
        sizeBytes: 8413574560,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 14, recommendedRamGB: 18),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 12B (Q8_0)",
        description: "Google Gemma 4 12B with Q8_0 quantization (12.67 GB). Near full quality. Supports text + vision — download the Vision Projector (mmproj) to enable image input. 128k context.",
        url: "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/b2f1b1f5549253e499db75d34f94acb233d8b7ca/gemma-4-12b-it-Q8_0.gguf?download=true",
        category: .multimodal,
        sizeBytes: 12669646240,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 20),
        contextWindowSize: 131072,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 12B (Vision Projector, F16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 12B. F16 variant for accurate visual encodings. (122 MB)",
        url: "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/b2f1b1f5549253e499db75d34f94acb233d8b7ca/mmproj-F16.gguf?download=true",
        category: .multimodal,
        sizeBytes: 122031680,
        source: "Google via Unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    // MARK: - Gemma 4 26B-A4B (26B mixture, 4B active params)
    AIModel(
        name: "Gemma 4 26B-A4B (UD-IQ2_XXS, GGUF)",
        description: "Google Gemma 4 26B-A4B UD-IQ2_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.24 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf",
        category: .multimodal,
        sizeBytes: 9922478624,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (UD-IQ2_M, GGUF)",
        description: "Google Gemma 4 26B-A4B UD-IQ2_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.33 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ2_M.gguf",
        category: .multimodal,
        sizeBytes: 10014753312,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (UD-Q2_K_XL, GGUF)",
        description: "Google Gemma 4 26B-A4B UD-Q2_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.82 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf",
        category: .multimodal,
        sizeBytes: 10546932256,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (UD-IQ3_S, GGUF)",
        description: "Google Gemma 4 26B-A4B UD-IQ3_S GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.51 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ3_S.gguf",
        category: .multimodal,
        sizeBytes: 11289669152,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (UD-IQ3_XXS, GGUF)",
        description: "Google Gemma 4 26B-A4B UD-IQ3_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.63 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf",
        category: .multimodal,
        sizeBytes: 11416546848,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (QAT Q4_0, GGUF)",
        description: "Google's official quantization-aware trained Gemma 4 26B-A4B Q4_0 GGUF, close to full-precision quality. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~14.44 GB download.",
        url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
        category: .multimodal,
        sizeBytes: 14439363584,
        source: "Google",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (Vision Projector, BF16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 26B-A4B GGUF models. BF16 variant. ~1.11 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/mmproj-BF16.gguf",
        category: .multimodal,
        sizeBytes: 1194828256,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (Vision Projector, F16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 26B-A4B GGUF models. F16 variant. ~1.11 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/mmproj-F16.gguf",
        category: .multimodal,
        sizeBytes: 1193058784,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 26B-A4B (Vision Projector, F32)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 26B-A4B GGUF models. F32 variant. ~2.13 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/mmproj-F32.gguf",
        category: .multimodal,
        sizeBytes: 2291200480,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    
    // MARK: - Inkling 2 Mini (Thinking Machines; 26.2B MoE, 3.4B active), unsloth's mainline-layout GGUFs (Mainline_Support)
    AIModel(
        name: "Inkling 2 Mini (UD-IQ1_S, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-IQ1_S GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~7.76 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf_file",
        category: .multimodal,
        sizeBytes: 7764293056,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-IQ1_M, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-IQ1_M GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~8.02 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ1_M.gguf_file",
        category: .multimodal,
        sizeBytes: 8024442304,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-IQ2_XXS, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-IQ2_XXS GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~8.49 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file",
        category: .multimodal,
        sizeBytes: 8486237632,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-Q2_K_XL, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-Q2_K_XL GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.14 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file",
        category: .multimodal,
        sizeBytes: 9138716608,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-IQ3_XXS, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-IQ3_XXS GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~11.66 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file",
        category: .multimodal,
        sizeBytes: 11663310784,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-Q3_K_XL, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-Q3_K_XL GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~13.63 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file",
        category: .multimodal,
        sizeBytes: 13631779296,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-IQ4_XS, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-IQ4_XS GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~15.73 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file",
        category: .multimodal,
        sizeBytes: 15733756512,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-Q4_K_M, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-Q4_K_M GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~16.61 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file",
        category: .multimodal,
        sizeBytes: 16610544608,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (UD-Q4_K_XL, GGUF)",
        description: "Thinking Machines' Inkling 2 Mini UD-Q4_K_XL GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~17.63 GB download.",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file",
        category: .multimodal,
        sizeBytes: 17629760736,
        source: "Thinking Machines via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Inkling 2 Mini (Vision Projector, Q8_0)",
        description: "Vision Projector (mmproj) required to enable image input for Inkling 2 Mini GGUF models. Q8_0 variant from ggml-org. ~0.35 GB download.",
        url: "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/e8a2cecf0e78914f07cc27b9be711a9b2c7561d9/mmproj-Inkling-2-Mini-Q8_0.gguf",
        category: .multimodal,
        sizeBytes: 345910944,
        source: "Thinking Machines via ggml-org",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    
    // MARK: - Gemma 4 31B (31B mixture, 4B active params)
    AIModel(
        name: "Gemma 4 31B (UD-IQ2_XXS, GGUF)",
        description: "Google Gemma 4 31B UD-IQ2_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~7.95 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-IQ2_XXS.gguf",
        category: .multimodal,
        sizeBytes: 8534293504,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 31B (UD-IQ2_M, GGUF)",
        description: "Google Gemma 4 31B UD-IQ2_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.01 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-IQ2_M.gguf",
        category: .multimodal,
        sizeBytes: 10752818176,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 31B (UD-Q2_K_XL, GGUF)",
        description: "Google Gemma 4 31B UD-Q2_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.97 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-Q2_K_XL.gguf",
        category: .multimodal,
        sizeBytes: 11774989312,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 31B (UD-IQ3_XXS, GGUF)",
        description: "Google Gemma 4 31B UD-IQ3_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~11.02 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-IQ3_XXS.gguf",
        category: .multimodal,
        sizeBytes: 11837780992,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 12, recommendedRamGB: 16),
        contextWindowSize: 32768,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 31B (Vision Projector, BF16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 31B GGUF models. BF16 variant. ~1.12 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/mmproj-BF16.gguf",
        category: .multimodal,
        sizeBytes: 1200726496,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 31B (Vision Projector, F16)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 31B GGUF models. F16 variant. ~1.12 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/mmproj-F16.gguf",
        category: .multimodal,
        sizeBytes: 1198957024,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Gemma 4 31B (Vision Projector, F32)",
        description: "Vision Projector (mmproj) required to enable image input for Gemma 4 31B GGUF models. F32 variant. ~2.14 GB download.",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/mmproj-F32.gguf",
        category: .multimodal,
        sizeBytes: 2302996960,
        source: "Google via unsloth",
        supportsVision: true,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 0,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    
    // MARK: - Phi-4 Mini Models (Microsoft via unsloth GGUF)
    AIModel(
        name: "Phi-4 Mini (Q3_K_M)",
        description: "Microsoft Phi-4 Mini (3.8B) instruct model with Q3_K_M quantization. Balanced 3-bit. 4k context. (2.12GB)",
        url: "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q3_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 2117532640,
        source: "Microsoft via unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Phi-4 Mini (Q4_K_M)",
        description: "Microsoft Phi-4 Mini (3.8B) instruct model with Q4_K_M quantization. Recommended. 4k context. (2.49GB)",
        url: "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q4_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 2491874272,
        source: "Microsoft via unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Phi-4 Mini (Q5_K_M)",
        description: "Microsoft Phi-4 Mini (3.8B) instruct model with Q5_K_M quantization. High quality. 4k context. (2.85GB)",
        url: "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q5_K_M.gguf?download=true",
        category: .text,
        sizeBytes: 2848127968,
        source: "Microsoft via unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Phi-4 Mini (Q6_K)",
        description: "Microsoft Phi-4 Mini (3.8B) instruct model with Q6_K quantization. Near-lossless. 4k context. (3.16GB)",
        url: "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q6_K.gguf?download=true",
        category: .text,
        sizeBytes: 3155622880,
        source: "Microsoft via unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 5),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Phi-4 Mini (Q8_0)",
        description: "Microsoft Phi-4 Mini (3.8B) instruct model with Q8_0 quantization. Excellent quality. 4k context. (4.08GB)",
        url: "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct.Q8_0.gguf?download=true",
        category: .text,
        sizeBytes: 4084611040,
        source: "Microsoft via unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 5, recommendedRamGB: 6),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    AIModel(
        name: "Phi-4 Mini (BF16)",
        description: "Microsoft Phi-4 Mini (3.8B) instruct model in BF16 (full precision) format. Largest size. 4k context. (7.68GB)",
        url: "https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct.BF16.gguf?download=true",
        category: .text,
        sizeBytes: 7680694240,
        source: "Microsoft via unsloth",
        supportsVision: false,
        supportsAudio: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 10),
        contextWindowSize: 4096,
        modelFormat: .gguf,
        additionalFiles: []
    ),
    
    // MARK: - Image Generation (Draw Things Stable Diffusion & Flux)
    AIModel(
        id: "sd_v1.5_f16.ckpt",
        name: "Stable Diffusion v1.5",
        description: "Standard 1.5B parameter text-to-image model. Extremely stable on all devices. Generates 512×512 images. (2.14 GB)",
        url: "https://huggingface.co/runwayml/stable-diffusion-v1-5",
        category: .imageGeneration,
        sizeBytes: 2_135_322_624,
        source: "Stability AI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "sd_v2.1_f16.ckpt",
        name: "Stable Diffusion v2.1",
        description: "Updated 1.5B parameter text-to-image model. Generates 512×512 images. (2.58 GB)",
        url: "https://huggingface.co/stabilityai/stable-diffusion-2-1",
        category: .imageGeneration,
        sizeBytes: 2_583_699_456,
        source: "Stability AI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "sd_xl_base_1.0_q6p_q8p.ckpt",
        name: "Stable Diffusion XL Base (8-bit)",
        description: "Large 6.6B parameter model quantized to 8-bit. Generates high quality 768×768 images. (3.91 GB)",
        url: "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0",
        category: .imageGeneration,
        sizeBytes: 3_905_040_384,
        source: "Stability AI / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "flux_1_schnell_q5p.ckpt",
        name: "FLUX.1 [schnell] (5-bit)",
        description: "High quality distilled 12B model quantized to 5-bit. Generates 768×768 images in just 4 steps. Requires 12GB RAM. (13.65 GB)",
        url: "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
        category: .imageGeneration,
        sizeBytes: 13_648_674_816,
        source: "Black Forest Labs / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 12),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),

    // Quantized community image models; download sizes are estimates including dependencies.
    AIModel(
        id: "sd_xl_turbo_q6p_q8p.ckpt",
        name: "SDXL Turbo (8-bit)",
        description: "Fast SDXL image generation in 1–4 steps at 512×512. Approximate download: 3.9 GB including shared encoders.",
        url: "https://huggingface.co/stabilityai/sdxl-turbo",
        category: .imageGeneration,
        sizeBytes: 3_900_000_000,
        source: "Stability AI / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "ssd_1b_q6p_q8p.ckpt",
        name: "SSD-1B (8-bit)",
        description: "Compact SDXL model from Segmind for efficient image generation. Approximate download: 3.0 GB including shared encoders.",
        url: "https://huggingface.co/segmind/SSD-1B",
        category: .imageGeneration,
        sizeBytes: 3_000_000_000,
        source: "Segmind / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "playground_v2.5_q6p_q8p.ckpt",
        name: "Playground v2.5 (8-bit)",
        description: "Aesthetic image generation from Playground AI. Approximate download: 3.9 GB including shared encoders.",
        url: "https://huggingface.co/playgroundai/playground-v2.5-1024px-aesthetic",
        category: .imageGeneration,
        sizeBytes: 3_900_000_000,
        source: "Playground AI / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 12),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "sd3_medium_3.5_q8p.ckpt",
        name: "Stable Diffusion 3.5 Medium (8-bit)",
        description: "Stability AI image model with CLIP and quantized T5 encoders. Approximate download: 8.5 GB. Target 16GB devices; peak memory depends on generation settings.",
        url: "https://huggingface.co/stabilityai/stable-diffusion-3.5-medium",
        category: .imageGeneration,
        sizeBytes: 8_500_000_000,
        source: "Stability AI / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 16),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "flux_1_dev_q5p.ckpt",
        name: "FLUX.1 [dev] (5-bit)",
        description: "Black Forest Labs image model with quantized T5 and CLIP encoders. Approximate download: 13.7 GB. Target 16GB devices; peak memory depends on generation settings.",
        url: "https://huggingface.co/black-forest-labs/FLUX.1-dev",
        category: .imageGeneration,
        sizeBytes: 13_648_674_816,
        source: "Black Forest Labs / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 16, recommendedRamGB: 16),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),

    // MARK: - EmbeddingGemma 300M LiteRT — Embedding Models for RAG

    AIModel(
        id: "embeddinggemma-300m-litert-256",
        name: "EmbeddingGemma 300M LiteRT (256 tokens)",
        description: "Google EmbeddingGemma mixed-precision LiteRT model for RAG and memory. (179 MB)",
        url: "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq256_mixed-precision.tflite?download=true",
        category: .embedding,
        sizeBytes: 179131736,
        source: "Google / LiteRT Community",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: false,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 256,
        modelFormat: .tflite,
        additionalFiles: [
            "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/sentencepiece.model?download=true"
        ]
    ),
    AIModel(
        id: "embeddinggemma-300m-litert-512",
        name: "EmbeddingGemma 300M LiteRT (512 tokens)",
        description: "Google EmbeddingGemma mixed-precision LiteRT model for RAG and memory. (179 MB)",
        url: "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq512_mixed-precision.tflite?download=true",
        category: .embedding,
        sizeBytes: 179132472,
        source: "Google / LiteRT Community",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: false,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 512,
        modelFormat: .tflite,
        additionalFiles: [
            "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/sentencepiece.model?download=true"
        ]
    ),
    AIModel(
        id: "embeddinggemma-300m-litert-1024",
        name: "EmbeddingGemma 300M LiteRT (1024 tokens)",
        description: "Google EmbeddingGemma mixed-precision LiteRT model for RAG and memory. (183 MB)",
        url: "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq1024_mixed-precision.tflite?download=true",
        category: .embedding,
        sizeBytes: 183329528,
        source: "Google / LiteRT Community",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: false,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 1024,
        modelFormat: .tflite,
        additionalFiles: [
            "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/sentencepiece.model?download=true"
        ]
    ),
    AIModel(
        id: "embeddinggemma-300m-litert-2048",
        name: "EmbeddingGemma 300M LiteRT (2048 tokens)",
        description: "Google EmbeddingGemma mixed-precision LiteRT model for RAG and memory. (196 MB)",
        url: "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq2048_mixed-precision.tflite?download=true",
        category: .embedding,
        sizeBytes: 195912440,
        source: "Google / LiteRT Community",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: false,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 2048,
        modelFormat: .tflite,
        additionalFiles: [
            "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/sentencepiece.model?download=true"
        ]
    ),

    // MARK: - EmbeddingGemma 2 740M LiteRT-LM — Multimodal Embedding Model

    AIModel(
        id: "embeddinggemma-2-740m-litertlm",
        name: "EmbeddingGemma 2 740M",
        description: "Google EmbeddingGemma 2 multimodal embedding model (LiteRT-LM). Maps text, images and audio into one space, so memory can store and search recorded or uploaded audio and images alongside text. (485 MB)",
        url: "https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/resolve/24d962e906c7d332c6428e71c9676855024569e2/embeddinggemma-2-740m.litertlm?download=true",
        category: .embedding,
        sizeBytes: 484_622_336,
        source: "Google / LiteRT Community",
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 8192,
        modelFormat: .litertlm,
        additionalFiles: []
    ),
    AIModel(
        id: "embeddinggemma-2-text-vision-440m-litertlm",
        name: "EmbeddingGemma 2 440M",
        description: "Smaller EmbeddingGemma 2 model for text and images (LiteRT-LM). Maps text and images into one 768-dimensional space. It has no audio encoder. (388 MB)",
        url: "https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm/resolve/e301f74d5551b0c2641bd5cb4652a76239d5c5f8/embeddinggemma-2-text-vision-440m.litertlm?download=true",
        category: .embedding,
        sizeBytes: 387_710_976,
        source: "Google / LiteRT Community",
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 8192,
        modelFormat: .litertlm,
        additionalFiles: []
    ),
    AIModel(
        id: "embeddinggemma-2-text-270m-litertlm",
        name: "EmbeddingGemma 2 270M",
        description: "Smallest EmbeddingGemma 2 model (LiteRT-LM). Text only, in a 768-dimensional space, for memory and text search. It does not embed images or audio. (165 MB)",
        url: "https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/resolve/9be6e8b90982095dc05c2bd162e4b954ee4dbac7/embeddinggemma-2-text-270m.litertlm?download=true",
        category: .embedding,
        sizeBytes: 164_626_432,
        source: "Google / LiteRT Community",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        supportsMtp: false,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 8192,
        modelFormat: .litertlm,
        additionalFiles: []
    ),
    AIModel(
        id: "svd_i2v_xt_1.0_q6p_q8p.ckpt",
        name: "Stable Video Diffusion (XT)",
        description: "High quality image-to-video model. Requires 12GB RAM for stable performance on iOS. (2.8 GB)",
        url: "https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/resolve/main/svd_xt.safetensors?download=true",
        category: .videoGeneration,
        sizeBytes: 2_765_619_200,
        source: "Stability AI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 12),
        contextWindowSize: 512,
        modelFormat: .drawthings
    ),
    AIModel(
        id: "svd_i2v_xt_1.1_q6p_q8p.ckpt",
        name: "Stable Video Diffusion (XT v1.1)",
        description: "Updated image-to-video checkpoint from Draw Things. Requires 12GB RAM for stable performance on iOS.",
        url: "https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt",
        category: .videoGeneration,
        sizeBytes: 2_956_713_984,
        source: "Stability AI / Draw Things",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 12),
        contextWindowSize: 512,
        modelFormat: .drawthings
    ),
    AIModel(
        id: "animatelcm_svd_xt_v1.1_q6p_q8p.ckpt",
        name: "AnimateLCM SVD XT v1.1 (8-bit)",
        description: "Consistency distilled image-to-video model. Generates 25-frame video in just 4-8 steps. Requires 12GB RAM for stable performance.",
        url: "https://huggingface.co/wangfuyun/AnimateLCM-SVD",
        category: .videoGeneration,
        sizeBytes: 2_809_884_672,
        source: "Stability AI / AnimateLCM",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 12),
        contextWindowSize: 512,
        modelFormat: .drawthings
    ),
    AIModel(
        id: "svd_i2v_1.0_q6p_q8p.ckpt",
        name: "Stable Video Diffusion I2V v1.0 (8-bit)",
        description: "The non-XT version of SVD 1.0. Generates shorter 14-frame videos with less processing time. Requires 12GB RAM.",
        url: "https://huggingface.co/stabilityai/stable-video-diffusion-img2vid",
        category: .videoGeneration,
        sizeBytes: 2_765_619_200,
        source: "Stability AI",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 10, recommendedRamGB: 12),
        contextWindowSize: 512,
        modelFormat: .drawthings
    ),

    AIModel(
        id: "realesrgan_x4plus_f16.ckpt",
        name: "Real-ESRGAN X4+",
        description: "AI super-resolution model for general images and photos. Enhances details and upscales resolution up to 4×. (33.7 MB)",
        url: "https://static.libnnc.org/realesrgan_x4plus_f16.ckpt",
        category: .imageUpscale,
        sizeBytes: 33_697_792,
        source: "Real-ESRGAN",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "realesrgan_x4plus_anime_6b_f16.ckpt",
        name: "Real-ESRGAN X4+ Anime",
        description: "Specialized 6-block Real-ESRGAN model optimized for anime, illustrations, and 2D artwork. Upscales up to 4×. (9.0 MB)",
        url: "https://static.libnnc.org/realesrgan_x4plus_anime_6b_f16.ckpt",
        category: .imageUpscale,
        sizeBytes: 9_027_584,
        source: "Real-ESRGAN",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "4x_ultrasharp_f16.ckpt",
        name: "4x UltraSharp",
        description: "UltraSharp realistic upscaler. Great for portrait photos, textures, and fine realistic details. Upscales up to 4×. (33.7 MB)",
        url: "https://static.libnnc.org/4x_ultrasharp_f16.ckpt",
        category: .imageUpscale,
        sizeBytes: 33_697_792,
        source: "UltraSharp",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "realesrgan_x2plus_f16.ckpt",
        name: "Real-ESRGAN X2+",
        description: "General super-resolution upscaler optimized for 2× scaling. Keeps natural details. (33.7 MB)",
        url: "https://static.libnnc.org/realesrgan_x2plus_f16.ckpt",
        category: .imageUpscale,
        sizeBytes: 33_710_080,
        source: "Real-ESRGAN",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "esrgan_4x_universal_upscaler_v2_sharp_f16.ckpt",
        name: "UniversalUpscaler V2 Sharp",
        description: "Sharpening general-purpose 4× upscaler. Ideal for a wide range of illustration and photographic content. (33.7 MB)",
        url: "https://static.libnnc.org/esrgan_4x_universal_upscaler_v2_sharp_f16.ckpt",
        category: .imageUpscale,
        sizeBytes: 33_697_792,
        source: "UniversalUpscaler",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    AIModel(
        id: "remacri_4x_f16.ckpt",
        name: "Remacri",
        description: "A popular 4× upscaler that excels at organic structures, wood, skin, and fine architectural details. (33.7 MB)",
        url: "https://static.libnnc.org/remacri_4x_f16.ckpt",
        category: .imageUpscale,
        sizeBytes: 33_697_792,
        source: "Remacri",
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .drawthings,
        additionalFiles: []
    ),
    // MARK: - ASR / Whisper models
    // URLs pinned to commit 5359861 which includes CoreML encoder bundles
    AIModel(
        id: "whisper_tiny",
        name: "Whisper Tiny",
        description: "OpenAI Whisper tiny multilingual model. Fastest, lowest accuracy. (~89 MB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.bin",
        category: .asr,
        sizeBytes: 77_691_713 + 15_037_446,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_tiny_en",
        name: "Whisper Tiny (English)",
        description: "OpenAI Whisper tiny English-only model. Fastest, optimized for English. (~89 MB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.en.bin",
        category: .asr,
        sizeBytes: 77_704_715 + 15_034_655,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.en-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_base",
        name: "Whisper Base",
        description: "OpenAI Whisper base multilingual model. Good balance of speed and accuracy. (~178 MB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.bin",
        category: .asr,
        sizeBytes: 147_951_465 + 37_922_638,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_base_en",
        name: "Whisper Base (English)",
        description: "OpenAI Whisper base English-only model. Fast with good English accuracy. (~178 MB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.en.bin",
        category: .asr,
        sizeBytes: 147_964_211 + 37_950_917,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 1, recommendedRamGB: 2),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.en-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_small",
        name: "Whisper Small",
        description: "OpenAI Whisper small multilingual model. Good accuracy across many languages. (~621 MB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small.bin",
        category: .asr,
        sizeBytes: 487_601_967 + 163_083_239,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_small_en",
        name: "Whisper Small (English)",
        description: "OpenAI Whisper small English-only model. Strong English accuracy. (~621 MB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small.en.bin",
        category: .asr,
        sizeBytes: 487_614_201 + 162_952_446,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 2, recommendedRamGB: 3),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small.en-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_medium",
        name: "Whisper Medium",
        description: "OpenAI Whisper medium multilingual model. High accuracy, moderate size. (~2.0 GB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-medium.bin",
        category: .asr,
        sizeBytes: 1_533_763_059 + 567_829_413,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-medium-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_medium_en",
        name: "Whisper Medium (English)",
        description: "OpenAI Whisper medium English-only model. Excellent English accuracy. (~2.0 GB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-medium.en.bin",
        category: .asr,
        sizeBytes: 1_533_774_781 + 566_993_085,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: [
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-medium.en-encoder.mlmodelc.zip"
        ]
    ),
    AIModel(
        id: "whisper_large_v1",
        name: "Whisper Large v1",
        description: "OpenAI Whisper large v1 multilingual model. Best accuracy, highest resource usage. (~2.9 GB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v1.bin",
        category: .asr,
        sizeBytes: 3_094_623_691,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: []
    ),
    AIModel(
        id: "whisper_large_v2",
        name: "Whisper Large v2",
        description: "OpenAI Whisper large v2 multilingual model. Improved over v1 with better accuracy. (~2.9 GB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v2.bin",
        category: .asr,
        sizeBytes: 3_094_623_691,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: []
    ),
    AIModel(
        id: "whisper_large_v3",
        name: "Whisper Large v3",
        description: "OpenAI Whisper large v3 multilingual model. Latest and most accurate large model. (~2.9 GB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3.bin",
        category: .asr,
        sizeBytes: 3_095_033_483,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 6, recommendedRamGB: 8),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: []
    ),
    AIModel(
        id: "whisper_large_v3_turbo",
        name: "Whisper Large v3 Turbo",
        description: "OpenAI Whisper large v3 turbo model. Near large-v3 accuracy at ~3x the speed. (~1.5 GB)",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin",
        category: .asr,
        sizeBytes: 1_624_555_275,
        source: "OpenAI via ggerganov",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .task,
        additionalFiles: []
    ),
    AIModel(
        id: "magenta_realtime_2_small",
        name: "Magenta RealTime 2 Small",
        description: "Google DeepMind Magenta RealTime 2 Small with mapped local MusicCoCa text prompting. Pinned to commit 010aa0d. (~1.04 GB)",
        url: "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/models/mrt2_small/mrt2_small.mlxfn",
        category: .musicGeneration,
        sizeBytes: 1_042_112_092,
        source: "Google DeepMind",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .platform,
        additionalFiles: [
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/models/mrt2_small/mrt2_small_state.safetensors",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/text_encoder.tflite",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/mapper.tflite",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/pretrained_vector_quantizer.tflite",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/spm.model"
        ]
    ),
    AIModel(
        id: "magenta_realtime_2_base",
        name: "Magenta RealTime 2 Base",
        description: "Google DeepMind Magenta RealTime 2 Base with mapped local MusicCoCa text prompting. Pinned to commit 010aa0d. (~3.37 GB)",
        url: "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/models/mrt2_base/mrt2_base.mlxfn",
        category: .musicGeneration,
        sizeBytes: 3_366_135_259,
        source: "Google DeepMind",
        supportsVision: false,
        supportsAudio: true,
        supportsThinking: false,
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 12),
        contextWindowSize: 0,
        modelFormat: .platform,
        additionalFiles: [
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/models/mrt2_base/mrt2_base_state.safetensors",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/text_encoder.tflite",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/mapper.tflite",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/pretrained_vector_quantizer.tflite",
            "https://huggingface.co/google/magenta-realtime-2/resolve/010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc/resources/musiccoca/spm.model"
        ]
    ),

    // MARK: - Object Eraser (LiteRT, same files as Android)
    AIModel(
        id: "migan_512_quick",
        name: "MI-GAN 512 (Quick)",
        description: "MI-GAN 512 (Places2) object eraser powered by LiteRT. Fast fill for small objects, GPU with automatic CPU fallback. Works on all devices. ~16 MB download.",
        url: "https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT/resolve/179a35d8e8a518f6253f9c42fc9b412c6438cf7c/migan_fp16.tflite",
        category: .imageInpainting,
        sizeBytes: 16_312_640,
        source: "litert-community/MI-GAN-512-Places2-LiteRT (Picsart AI Research, MIT)",
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 3, recommendedRamGB: 4),
        contextWindowSize: 0,
        modelFormat: .tflite
    ),
    AIModel(
        id: "big_lama_512_hd",
        name: "Big LaMa 512 (HD)",
        description: "Big LaMa 512 object eraser powered by LiteRT. Better fill for larger objects, GPU with automatic CPU fallback (slow on CPU). ~104 MB download.",
        url: "https://huggingface.co/Dineshsoudagar/big-lama-512-LiteRT/resolve/32e8ffaa7149aa2d679e0f5bb821b41ece9b5a04/lama_512_fp16.tflite",
        category: .imageInpainting,
        sizeBytes: 104_462_512,
        source: "Dineshsoudagar/big-lama-512-LiteRT (Samsung AI Center LaMa, Apache-2.0)",
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .tflite
    ),

    // MARK: - Background Remover (LiteRT, same file as Android)
    AIModel(
        id: "ormbg_1024",
        name: "ormbg 1024",
        description: "ormbg (ISNet) background remover powered by LiteRT. Cuts out the subject of a photo at 1024 x 1024, GPU with automatic CPU fallback (slow on CPU). ~176 MB download.",
        url: "https://huggingface.co/litert-community/ormbg-LiteRT/resolve/8dfdacc4ebceafd4d55195fdbd3baf8470610518/ormbg.tflite",
        category: .backgroundRemoval,
        sizeBytes: 176_240_148,
        source: "litert-community/ormbg-LiteRT (schirrmacher/ormbg, Apache-2.0)",
        supportsGpu: true,
        requirements: ModelRequirements(minRamGB: 4, recommendedRamGB: 6),
        contextWindowSize: 0,
        modelFormat: .tflite
    )
]
}
