import Foundation
import SwiftUI
@preconcurrency import AVFoundation
import CoreMedia
import CoreImage
import PhotosUI
@preconcurrency import Speech
import UniformTypeIdentifiers
#if canImport(UIKit)
import UIKit
#endif
#if canImport(FoundationModels)
import FoundationModels
#endif
#if canImport(Network)
import Network
import OSLog
#endif
import LlamaCppRuntime

@MainActor
private func contextLimitForFeatureModel(_ model: AIModel, fallback: Int = 4096) -> Int {
    if model.modelFormat == .gguf {
        let maxCap = LLMBackend.shared.modelMaxContextWindow(for: model)
        if maxCap > 0 { return maxCap }
    }
    return model.contextWindowSize > 0 ? model.contextWindowSize : fallback
}

/// Where an LFM3 speech model's projector runs, apart from the model (Live Camera and VibeVoice): the CPU or Metal.
struct AudioBackendSetting: View {
    @EnvironmentObject var settings: AppSettings
    @Binding var selection: String
    let identifier: String

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(settings.localized("live_camera_audio_backend"))
                .font(.subheadline.weight(.semibold))
                .foregroundColor(.white.opacity(0.92))
            Picker("", selection: $selection) {
                Text(verbatim: "CPU").tag("cpu")
                Text(verbatim: "GPU").tag("gpu")
            }
            .pickerStyle(.menu)
            .tint(ApolloPalette.accentStrong)
            .accessibilityIdentifier(identifier)
        }
    }
}

enum WritingAidMode: String, CaseIterable {
    case friendly = "writing_aid_tone_friendly"
    case professional = "writing_aid_tone_professional"
    case concise = "writing_aid_tone_concise"
}

private struct TranslatorLanguage: Identifiable, Hashable {
    let code: String
    let localizationKey: String

    var id: String { code }
}

private let translatorLanguageEnglishNames: [String: String] = [
    "en": "English",
    "af": "Afrikaans",
    "am": "Amharic",
    "ar": "Arabic",
    "hy": "Armenian",
    "az": "Azerbaijani",
    "eu": "Basque",
    "bn": "Bengali",
    "bg": "Bulgarian",
    "my": "Burmese",
    "ca": "Catalan",
    "ckb": "Central Kurdish (Sorani)",
    "zh-CN": "Chinese (Simplified)",
    "zh-TW": "Chinese (Traditional)",
    "hr": "Croatian",
    "cs": "Czech",
    "da": "Danish",
    "nl": "Dutch",
    "et": "Estonian",
    "tl": "Filipino",
    "fi": "Finnish",
    "fr": "French",
    "gl": "Galician",
    "ka": "Georgian",
    "de": "German",
    "el": "Greek",
    "gu": "Gujarati",
    "ha": "Hausa",
    "he": "Hebrew",
    "hi": "Hindi",
    "hu": "Hungarian",
    "is": "Icelandic",
    "ig": "Igbo",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "kk": "Kazakh",
    "km": "Khmer",
    "ko": "Korean",
    "lo": "Lao",
    "lv": "Latvian",
    "lt": "Lithuanian",
    "ms": "Malay",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ne": "Nepali",
    "no": "Norwegian",
    "ps": "Pashto",
    "fa": "Persian",
    "pl": "Polish",
    "pt": "Portuguese",
    "pt-PT": "European Portuguese",
    "pa": "Punjabi",
    "ro": "Romanian",
    "ru": "Russian",
    "sr": "Serbian",
    "sd": "Sindhi",
    "si": "Sinhala",
    "sk": "Slovak",
    "sl": "Slovenian",
    "so": "Somali",
    "es": "Spanish",
    "es-419": "Latin American Spanish",
    "sw": "Swahili",
    "sv": "Swedish",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    "yo": "Yoruba",
    "zu": "Zulu",
]

private let translatorLanguages: [TranslatorLanguage] = [
    TranslatorLanguage(code: "en", localizationKey: "lang_english"),
    TranslatorLanguage(code: "af", localizationKey: "lang_afrikaans"),
    TranslatorLanguage(code: "am", localizationKey: "lang_amharic"),
    TranslatorLanguage(code: "ar", localizationKey: "lang_arabic"),
    TranslatorLanguage(code: "hy", localizationKey: "lang_armenian"),
    TranslatorLanguage(code: "az", localizationKey: "lang_azerbaijani"),
    TranslatorLanguage(code: "eu", localizationKey: "lang_basque"),
    TranslatorLanguage(code: "bn", localizationKey: "lang_bengali"),
    TranslatorLanguage(code: "bg", localizationKey: "lang_bulgarian"),
    TranslatorLanguage(code: "my", localizationKey: "lang_burmese"),
    TranslatorLanguage(code: "ca", localizationKey: "lang_catalan"),
    TranslatorLanguage(code: "ckb", localizationKey: "lang_central_kurdish"),
    TranslatorLanguage(code: "zh-CN", localizationKey: "lang_chinese"),
    TranslatorLanguage(code: "zh-TW", localizationKey: "lang_chinese_traditional"),
    TranslatorLanguage(code: "hr", localizationKey: "lang_croatian"),
    TranslatorLanguage(code: "cs", localizationKey: "lang_czech"),
    TranslatorLanguage(code: "da", localizationKey: "lang_danish"),
    TranslatorLanguage(code: "nl", localizationKey: "lang_dutch"),
    TranslatorLanguage(code: "et", localizationKey: "lang_estonian"),
    TranslatorLanguage(code: "tl", localizationKey: "lang_filipino"),
    TranslatorLanguage(code: "fi", localizationKey: "lang_finnish"),
    TranslatorLanguage(code: "fr", localizationKey: "lang_french"),
    TranslatorLanguage(code: "gl", localizationKey: "lang_galician"),
    TranslatorLanguage(code: "ka", localizationKey: "lang_georgian"),
    TranslatorLanguage(code: "de", localizationKey: "lang_german"),
    TranslatorLanguage(code: "el", localizationKey: "lang_greek"),
    TranslatorLanguage(code: "gu", localizationKey: "lang_gujarati"),
    TranslatorLanguage(code: "ha", localizationKey: "lang_hausa"),
    TranslatorLanguage(code: "he", localizationKey: "lang_hebrew"),
    TranslatorLanguage(code: "hi", localizationKey: "lang_hindi"),
    TranslatorLanguage(code: "hu", localizationKey: "lang_hungarian"),
    TranslatorLanguage(code: "is", localizationKey: "lang_icelandic"),
    TranslatorLanguage(code: "ig", localizationKey: "lang_igbo"),
    TranslatorLanguage(code: "id", localizationKey: "lang_indonesian"),
    TranslatorLanguage(code: "it", localizationKey: "lang_italian"),
    TranslatorLanguage(code: "ja", localizationKey: "lang_japanese"),
    TranslatorLanguage(code: "kn", localizationKey: "lang_kannada"),
    TranslatorLanguage(code: "kk", localizationKey: "lang_kazakh"),
    TranslatorLanguage(code: "km", localizationKey: "lang_khmer"),
    TranslatorLanguage(code: "ko", localizationKey: "lang_korean"),
    TranslatorLanguage(code: "lo", localizationKey: "lang_lao"),
    TranslatorLanguage(code: "lv", localizationKey: "lang_latvian"),
    TranslatorLanguage(code: "lt", localizationKey: "lang_lithuanian"),
    TranslatorLanguage(code: "ms", localizationKey: "lang_malay"),
    TranslatorLanguage(code: "ml", localizationKey: "lang_malayalam"),
    TranslatorLanguage(code: "mr", localizationKey: "lang_marathi"),
    TranslatorLanguage(code: "ne", localizationKey: "lang_nepali"),
    TranslatorLanguage(code: "no", localizationKey: "lang_norwegian"),
    TranslatorLanguage(code: "ps", localizationKey: "lang_pashto"),
    TranslatorLanguage(code: "fa", localizationKey: "lang_persian"),
    TranslatorLanguage(code: "pl", localizationKey: "lang_polish"),
    TranslatorLanguage(code: "pt", localizationKey: "lang_portuguese"),
    TranslatorLanguage(code: "pt-PT", localizationKey: "lang_portuguese_portugal"),
    TranslatorLanguage(code: "pa", localizationKey: "lang_punjabi"),
    TranslatorLanguage(code: "ro", localizationKey: "lang_romanian"),
    TranslatorLanguage(code: "ru", localizationKey: "lang_russian"),
    TranslatorLanguage(code: "sr", localizationKey: "lang_serbian"),
    TranslatorLanguage(code: "sd", localizationKey: "lang_sindhi"),
    TranslatorLanguage(code: "si", localizationKey: "lang_sinhala"),
    TranslatorLanguage(code: "sk", localizationKey: "lang_slovak"),
    TranslatorLanguage(code: "sl", localizationKey: "lang_slovenian"),
    TranslatorLanguage(code: "so", localizationKey: "lang_somali"),
    TranslatorLanguage(code: "es", localizationKey: "lang_spanish"),
    TranslatorLanguage(code: "es-419", localizationKey: "lang_spanish_latin_america"),
    TranslatorLanguage(code: "sw", localizationKey: "lang_swahili"),
    TranslatorLanguage(code: "sv", localizationKey: "lang_swedish"),
    TranslatorLanguage(code: "ta", localizationKey: "lang_tamil"),
    TranslatorLanguage(code: "te", localizationKey: "lang_telugu"),
    TranslatorLanguage(code: "th", localizationKey: "lang_thai"),
    TranslatorLanguage(code: "tr", localizationKey: "lang_turkish"),
    TranslatorLanguage(code: "uk", localizationKey: "lang_ukrainian"),
    TranslatorLanguage(code: "ur", localizationKey: "lang_urdu"),
    TranslatorLanguage(code: "uz", localizationKey: "lang_uzbek"),
    TranslatorLanguage(code: "vi", localizationKey: "lang_vietnamese"),
    TranslatorLanguage(code: "yo", localizationKey: "lang_yoruba"),
    TranslatorLanguage(code: "zu", localizationKey: "lang_zulu"),
]

#if DEBUG
/// Screenshot automation: the text Translator's language for an app language code (`AppLanguage.rawValue`).
private func screenshotTranslatorLanguage(_ appCode: String) -> TranslatorLanguage? {
    let code = ["zh": "zh-CN", "zh-Hant": "zh-TW", "fil": "tl", "nb": "no"][appCode] ?? appCode
    return translatorLanguages.first { $0.code == code }
}
#endif

private func persistentAudioStorageDirectory() -> URL {
    let fileManager = FileManager.default
    let base = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        ?? fileManager.urls(for: .documentDirectory, in: .userDomainMask).first
        ?? fileManager.temporaryDirectory
    let dir = base.appendingPathComponent("LLMHubAudio", isDirectory: true)
    try? fileManager.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
}

private func isTranslateGemmaModel(_ model: AIModel) -> Bool {
    !model.isDependencyOnly
        && model.category == .multimodal
        && model.supportsVision
        && model.name.hasPrefix("Translate Gemma 4B")
}


private func isTranslatorSupportedModel(_ model: AIModel) -> Bool {
    model.isLanguageModel && !model.isDependencyOnly
}

private func isNonTranslatorFeatureModel(_ model: AIModel) -> Bool {
    model.isLanguageModel && !model.name.hasPrefix("Translate Gemma")
}

private func isMusicGenerationFeatureModel(_ model: AIModel) -> Bool {
    model.category == .musicGeneration
}

// Runs off the main thread (the feature settings sheet checks it in the background).
@Sendable
private func translatorHasDownloadedVisionProjector(for model: AIModel) -> Bool {
    guard model.modelFormat == .gguf, model.supportsVision else { return true }
    return ModelFileLookup.isVisionProjectorAvailable(for: model)
}

// Runs off the main thread (the feature settings sheet checks it in the background).
@Sendable
private func hasDownloadedVisionProjector(for model: AIModel) -> Bool {
    guard model.modelFormat == .gguf, model.supportsVision else { return true }
    return ModelData.allModels().contains { candidate in
        candidate.isDependencyOnly
            && candidate.inferenceFramework == model.inferenceFramework
            && isInstalledModelDownloaded(candidate)
    }
}

private func isInstalledModelDownloaded(_ model: AIModel) -> Bool {
    guard let folderURL = SimplifiedFileManager.shared.existingModelFolderURL(modelId: model.id, framework: model.inferenceFramework) else {
        return false
    }

    return model.requiredFileNames.allSatisfy { fileName in
        FileManager.default.fileExists(atPath: folderURL.appendingPathComponent(fileName).path)
    }
}

/// The downloaded models AI Chat or a feature can list, from the download manager's state (kept up to date as models finish
/// downloading, are deleted or imported). Nothing is scanned on disk: checking every catalog model's files on each
/// screen or sheet open held up the main thread.
enum DownloadedModelCatalog {
    @MainActor static func downloaded() -> [AIModel] {
        let downloads = ModelDownloadViewModel.shared
        return downloads.models.filter { model in
            guard downloads.downloadStates[model.id] == .downloaded, !model.isDependencyOnly else { return false }
            switch model.category {
            case .embedding, .imageGeneration, .videoGeneration, .imageUpscale, .imageInpainting, .backgroundRemoval: return false
            default: break
            }
            let name = model.name.lowercased()
            return !(name.contains("vision projector") || name.contains("mmproj") || name.contains("projector"))
        }
    }
}

/// Feature models (no speech recognizers) from a downloaded list, plus Apple's model when the device has it.
@MainActor
private func featureModels(from downloaded: [AIModel]) -> [AIModel] {
    var models = downloaded.filter { $0.category != .asr }
    if let appleModel = appleFoundationModelIfAvailable(),
       !models.contains(where: { $0.id == appleModel.id }) {
        models.append(appleModel)
    }
    return models
}

/// LFM3 Audio / Omni hear only through their projector: without it (the vision toggle's check) they can't serve
/// Transcriber, VibeVoice or Live Camera, so those lists leave them out. Other models pass.
private func speechModelHasProjector(_ model: AIModel) -> Bool {
    !model.isLfm3Speech || ModelFileLookup.isVisionProjectorAvailable(for: model)
}

@MainActor
private func downloadableFeatureModels() -> [AIModel] {
    featureModels(from: DownloadedModelCatalog.downloaded())
}



@MainActor
private func selectedFeatureModel(named selectedModelName: String) -> AIModel? {
    if let appleModel = appleFoundationModelIfAvailable(), appleModel.name == selectedModelName {
        return appleModel
    }
    return ModelData.allModels().first(where: { $0.name == selectedModelName })
}

@MainActor
private func dismissKeyboard() {
    #if canImport(UIKit)
    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
    #endif
}

private func sanitizeModelOutputText(_ text: String) -> String {
    text
        .replacingOccurrences(of: "â€™", with: "'")
        .replacingOccurrences(of: "â€˜", with: "'")
        .replacingOccurrences(of: "â€œ", with: "\"")
        .replacingOccurrences(of: "â€", with: "\"")
        .replacingOccurrences(of: "â€“", with: "-")
        .replacingOccurrences(of: "â€”", with: "-")
        .replacingOccurrences(of: "�", with: "'")
    .replacingOccurrences(of: "<|startoftext|>", with: "")
    .replacingOccurrences(of: "<|im_start|>assistant", with: "")
    .replacingOccurrences(of: "<|im_end|>", with: "")
    .replacingOccurrences(of: "<|start|>assistant<|channel|>final<|message|>", with: "")
    .replacingOccurrences(of: "<|start|>assistant<|channel|>analysis<|message|>", with: "")
    .replacingOccurrences(of: "<|start|>assistant", with: "")
    .replacingOccurrences(of: "<|channel|>final<|message|>", with: "")
    .replacingOccurrences(of: "<|channel|>analysis<|message|>", with: "")
    .replacingOccurrences(of: "analysis<|message|>", with: "")
    .replacingOccurrences(of: "<|message|>", with: "")
    .replacingOccurrences(of: "<|end|>", with: "")
    .replacingOccurrences(of: "<|turn>model", with: "")
    .replacingOccurrences(of: "<|turn>user", with: "")
    .replacingOccurrences(of: "<|turn>", with: "")
    .replacingOccurrences(of: "<turn|>", with: "")
    .replacingOccurrences(of: "<start_of_turn>model", with: "")
    .replacingOccurrences(of: "<start_of_turn>user", with: "")
    .replacingOccurrences(of: "<end_of_turn>", with: "")
    .trimmingCharacters(in: .whitespacesAndNewlines)
}

extension View {
    func liquidGlassPrimaryButton(cornerRadius: CGFloat = 12) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)

        return self
            .foregroundStyle(.white)
            .background(shape.fill(.ultraThinMaterial))
            .clipShape(shape)
            .contentShape(shape)
            .overlay(
                shape
                    .fill(
                        LinearGradient(
                            colors: [ApolloPalette.accent.opacity(0.16), Color.white.opacity(0.03)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .allowsHitTesting(false)
            )
            .overlay(
                shape
                    .stroke(Color.white.opacity(0.22), lineWidth: 1)
                    .allowsHitTesting(false)
            )
    }

    func featureActionIconButtonStyle(cornerRadius: CGFloat = 10) -> some View {
        self
            .foregroundStyle(.white)
            .background(
                RoundedRectangle(cornerRadius: cornerRadius)
                    .fill(Color.white.opacity(0.08))
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius)
                    .stroke(Color.white.opacity(0.16), lineWidth: 1)
            )
    }
}

struct FeatureModelFileInfo: Sendable {
    let modelName: String
    let contextCap: Int
    let gpuLayerLimit: Int
    let visionAvailable: Bool
}

struct FeatureModelSettingsSheet: View {
    @EnvironmentObject var settings: AppSettings
    @Binding var selectedModelName: String
    @Binding var maxTokens: Double
    @Binding var enableThinking: Bool
    @Binding var enableVision: Bool
    let enableAudio: Binding<Bool>?
    @Binding var isLoading: Bool
    @Binding var errorMessage: String?
    let supportsVisionToggle: Bool
    let visionToggleTitleKey: String
    let audioToggleTitleKey: String?
    /// Runs off the main thread: it may look for projector files.
    let visionAvailableCheck: (@Sendable (AIModel) -> Bool)?
    let writingMode: Binding<WritingAidMode>?
    let modelFilter: ((AIModel) -> Bool)?
    let onLoad: () async -> Void
    let onUnload: () -> Void
    var showsThinkingToggle: Bool = false
    var extraModelConfigsContent: AnyView? = nil
    /// The feature these settings belong to (ModelSettingsScope): GPU layers, flash streaming and the thinking level are
    /// saved for this feature and model only, never shared with AI Chat or another feature.
    var settingsScope: String? = nil

    @Environment(\.dismiss) private var dismiss
    @ObservedObject private var llm = LLMBackend.shared
    @State private var models: [AIModel] = []
    @State private var gpuLayersTemp: Double = 999
    @State private var flashStreamingActive = false
    @State private var gpuLayerLimit: Double = 999
    /// File facts about the selected model (GGUF header limits, projector present), read off the main thread.
    @State private var fileInfo: FeatureModelFileInfo?

    private var selectedModelFileInfo: FeatureModelFileInfo? {
        guard let fileInfo, fileInfo.modelName == selectedModelName else { return nil }
        return fileInfo
    }

    private var selectedModel: AIModel? {
        models.first(where: { $0.name == selectedModelName })
            ?? selectedFeatureModel(named: selectedModelName)
    }

    private var selectedModelSupportsThinking: Bool {
        guard let model = selectedModel else { return false }
        let name = model.name.lowercased()
        // LFM2.5 thinking models always reason; LFM3's template can switch reasoning off.
        if name.contains("lfm") && !LLMBackend.isLfm3ModelName(name) { return false }
        if name.contains("granite-4.2") || name.contains("granite 4.2") { return false }
        return model.supportsThinking
    }

    private var selectedModelSupportsVision: Bool {
        guard supportsVisionToggle, let model = selectedModel, model.supportsVision else { return false }
        guard visionAvailableCheck != nil else { return true }
        return selectedModelFileInfo?.visionAvailable ?? false
    }

    /// An LFM3 speech model whose projector the vision toggle's check (run with the file info) did not find: it can't
    /// hear or speak, so it doesn't load.
    private var speechProjectorMissing: Bool {
        guard let model = selectedModel, model.isLfm3Speech else { return false }
        return selectedModelFileInfo?.visionAvailable != true
    }

    private var selectedModelSupportsAudio: Bool {
        guard let model = selectedModel else { return false }
        return model.isGemma4LiteRTLM
    }

    /// Nil until a GGUF model's header has been read in the background.
    private var maxContextCap: Double? {
        guard let selectedModel else { return 4096 }
        if selectedModel.modelFormat == .gguf {
            return selectedModelFileInfo.map { Double(max(2, $0.contextCap)) }
        }
        return Double(max(2, selectedModel.contextWindowSize > 0 ? selectedModel.contextWindowSize : 4096))
    }

    @ObservedObject private var whisperBackend = WhisperBackend.shared
    @ObservedObject private var musicBackend = MusicGeneratorBackend.shared

    private var isSelectedModelLoaded: Bool {
        if let model = selectedModel, model.isWhisperModel {
            return whisperBackend.isLoaded && whisperBackend.currentModelName == model.name
        }
        if selectedModel?.category == .musicGeneration {
            return musicBackend.isLoaded && musicBackend.loadedModelName == selectedModelName
        }
        return llm.isLoaded && llm.currentlyLoadedModel == selectedModelName
    }

    var body: some View {
        NavigationView {
            ZStack {
                ApolloLiquidBackground()

                ScrollView {
                    VStack(spacing: 16) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(settings.localized("select_model"))
                                .font(.headline)
                                .foregroundColor(.white)

                            HStack {
                                Picker("", selection: $selectedModelName) {
                                    ForEach(models, id: \.id) { model in
                                        Text(model.name).tag(model.name)
                                    }
                                }
                                .pickerStyle(.menu)
                                .tint(ApolloPalette.accentStrong)
                                Spacer()
                            }

                            if selectedModel?.isWhisperModel != true && selectedModel?.category != .musicGeneration {
                                HStack {
                                    Text(settings.localized("context_window_size"))
                                        .foregroundColor(.white)
                                    Spacer()
                                    Text("\(Int(maxTokens))")
                                        .foregroundColor(.white.opacity(0.9))
                                        .monospacedDigit()
                                }
                                if let maxContextCap, maxContextCap > 1 {
                                    Slider(value: $maxTokens, in: 1...maxContextCap, step: 1) { editing in
                                        if !editing {
                                            maxTokens = min(max(1, maxTokens), maxContextCap)
                                        }
                                    }
                                    .tint(ApolloPalette.accentStrong)
                                } else {
                                    // Same height as the slider while the model file's limit is read.
                                    Slider(value: .constant(0), in: 0...1)
                                        .disabled(true)
                                        .opacity(0)
                                        .accessibilityHidden(true)
                                }

                                if let model = selectedModel, model.modelFormat == .gguf {
                                    // A flash-streamed MoE model reads the prompt on the GPU and decodes on the CPU: no layers setting.
                                    // Shown once the file's layer count is read, never with the 999 placeholder.
                                    if !flashStreamingActive && gpuLayerLimit != Double(GGUFLayerLimits.unknown) {
                                        GPULayersSlider(
                                            value: $gpuLayersTemp,
                                            maxLayers: gpuLayerLimit,
                                            label: settings.localized("gpu_layers_label"),
                                            onCommit: { saveGpuLayers(gpuLayersTemp) }
                                        )
                                        .padding(.top, 8)
                                    }
                                    FlashStreamingToggle(model: model, active: $flashStreamingActive, scope: settingsScope)
                                        .padding(.top, 8)
                                }
                            }

                            if showsThinkingToggle && selectedModelSupportsThinking, let family = ThinkingLevels.family(selectedModelName) {
                                ThinkingLevelTile(family: family, enableThinking: $enableThinking, scope: settingsScope)
                            } else if showsThinkingToggle && selectedModelSupportsThinking {
                                Toggle(settings.localized("enable_thinking"), isOn: $enableThinking)
                                    .tint(ApolloPalette.accentStrong)
                                    .foregroundColor(.white)
                            }

                            if selectedModelSupportsVision {
                                Toggle(settings.localized(visionToggleTitleKey), isOn: $enableVision)
                                    .tint(ApolloPalette.accentStrong)
                                    .foregroundColor(.white)
                            }

                            if let enableAudio, selectedModelSupportsAudio {
                                Toggle(settings.localized(audioToggleTitleKey ?? "enable_audio"), isOn: enableAudio)
                                    .tint(ApolloPalette.accentStrong)
                                    .foregroundColor(.white)
                            }

                            if let writingMode {
                                VStack(alignment: .leading, spacing: 6) {
                                    Text(settings.localized("writing_aid_select_mode"))
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundColor(.white.opacity(0.92))

                                    Picker("", selection: writingMode) {
                                        ForEach(WritingAidMode.allCases, id: \.rawValue) { mode in
                                            Text(settings.localized(mode.rawValue)).tag(mode)
                                        }
                                    }
                                    .pickerStyle(.menu)
                                    .tint(ApolloPalette.accentStrong)
                                }
                            }

                            if let extraModelConfigsContent {
                                extraModelConfigsContent
                            }
                        }
                        .padding()
                        .background(.ultraThinMaterial)
                        .clipShape(RoundedRectangle(cornerRadius: 14))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14)
                                .stroke(Color.white.opacity(0.14), lineWidth: 1)
                        )

                        VStack(spacing: 10) {
                            Button {
                                Task { await onLoad() }
                            } label: {
                                HStack {
                                    Spacer()
                                    if isLoading {
                                        ProgressView()
                                    } else {
                                        Text(settings.localized(isSelectedModelLoaded ? "reload_model" : "load_model"))
                                    }
                                    Spacer()
                                }
                                .padding(.vertical, 12)
                                .contentShape(Rectangle())
                            }
                            .liquidGlassPrimaryButton(cornerRadius: 12)
                            .tint(ApolloPalette.accentStrong)
                            .disabled(isLoading || selectedModelName.isEmpty || speechProjectorMissing)
                            .accessibilityIdentifier("feature_settings_load_button")

                            if speechProjectorMissing, let model = selectedModel {
                                Text(String(format: settings.localized("voice_model_needs_projector"), model.name))
                                    .font(.footnote)
                                    .foregroundStyle(.white.opacity(0.7))
                                    .multilineTextAlignment(.center)
                            }

                            if isSelectedModelLoaded {
                                Button(role: .destructive) {
                                    onUnload()
                                } label: {
                                    HStack {
                                        Spacer()
                                        Text(settings.localized("unload_model"))
                                        Spacer()
                                    }
                                    .padding(.vertical, 12)
                                    .contentShape(Rectangle())
                                }
                                .background(
                                    RoundedRectangle(cornerRadius: 12)
                                        .fill(ApolloPalette.destructive.opacity(0.10))
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 12)
                                        .stroke(ApolloPalette.destructive.opacity(0.9), lineWidth: 1)
                                )
                                .foregroundStyle(ApolloPalette.destructive.opacity(0.98))
                                .disabled(isLoading)
                                .accessibilityIdentifier("feature_settings_unload_button")
                            }
                        }

                        if let errorMessage, !errorMessage.isEmpty {
                            Text(errorMessage)
                                .foregroundColor(.red.opacity(0.9))
                                .font(.caption)
                        }
                    }
                    .padding()
                }
            }
            .navigationTitle(settings.localized("feature_settings_title"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button(settings.localized("done")) { dismiss() }
                        .accessibilityIdentifier("feature_settings_done_button")
                }
            }
            .onAppear {
                applyModels(from: DownloadedModelCatalog.downloaded())
            }
            .task(id: selectedModelName) {
                await loadSelectedModelFileInfo()
            }
        }
    }

    private func applyModels(from downloaded: [AIModel]) {
        var loaded: [AIModel]
        if let modelFilter {
            loaded = downloaded.filter(modelFilter)
        } else {
            loaded = featureModels(from: downloaded)
        }
        // Apple's native model is not part of the downloadable model catalog.
        // Apply the feature capability filter to it just like other candidates.
        if let appleModel = appleFoundationModelIfAvailable(),
           modelFilter?(appleModel) ?? true,
           !loaded.contains(where: { $0.id == appleModel.id }) {
            loaded.append(appleModel)
        }
        if loaded.map(\.id) != models.map(\.id) {
            models = loaded
        }
        if selectedModelName.isEmpty || !loaded.contains(where: { $0.name == selectedModelName }) {
            selectedModelName = loaded.first?.name ?? ""
        }
    }

    /// Reads the selected model's GGUF header and projector files off the main thread, then applies the context
    /// cap, GPU layer limit and vision availability.
    private func loadSelectedModelFileInfo() async {
        normalizeThinkingForSelectedModel()
        guard let model = selectedModel else { return }
        let name = model.name
        if fileInfo != nil && fileInfo?.modelName != name {
            // Hide the previous model's GPU layer limit until this model's header is read.
            gpuLayerLimit = Double(GGUFLayerLimits.unknown)
        }
        // The projector check the vision toggle uses; an LFM3 speech model needs its projector to hear and speak at all.
        let check: (@Sendable (AIModel) -> Bool)? = model.isLfm3Speech
            ? { @Sendable model in ModelFileLookup.isVisionProjectorAvailable(for: model) }
            : supportsVisionToggle && model.supportsVision ? visionAvailableCheck : nil
        let info = await Task.detached(priority: .userInitiated) {
            FeatureModelFileInfo(
                modelName: name,
                contextCap: ModelFileLookup.modelMaxContextWindow(for: model),
                gpuLayerLimit: model.modelFormat == .gguf ? ModelFileLookup.modelMaxGpuLayers(for: model) : GGUFLayerLimits.unknown,
                visionAvailable: check?(model) ?? true
            )
        }.value
        guard !Task.isCancelled, name == selectedModelName else { return }
        fileInfo = info
        if let cap = maxContextCap {
            maxTokens = min(max(1, maxTokens), cap)
        }
        if supportsVisionToggle && !selectedModelSupportsVision {
            enableVision = false
        }
        if model.modelFormat == .gguf {
            applyGpuLayers(limit: info.gpuLayerLimit, for: model)
        }
    }

    private func normalizeThinkingForSelectedModel() {
        // Only a model that cannot think is switched off; opening the sheet used to turn the feature's switch off
        // (and save it) every time.
        if !selectedModelSupportsThinking {
            enableThinking = false
        }
    }

    private func applyGpuLayers(limit: Int, for selectedModel: AIModel) {
        let key = LLMBackend.gpuLayersKey(for: selectedModel, scope: settingsScope)
        let hasStored = UserDefaults.standard.object(forKey: key) != nil
        let stored = hasStored ? UserDefaults.standard.integer(forKey: key) : -1

        if limit != GGUFLayerLimits.unknown {
            gpuLayerLimit = Double(limit)
            if !hasStored || stored == 999 || stored == 99 || stored > limit {
                gpuLayersTemp = Double(limit)
                saveGpuLayers(Double(limit))
            } else {
                gpuLayersTemp = min(max(0, Double(stored)), Double(limit))
            }
        } else {
            gpuLayerLimit = Double(GGUFLayerLimits.unknown)
            gpuLayersTemp = hasStored ? Double(stored) : Double(GGUFLayerLimits.unknown)
        }
    }

    private func saveGpuLayers(_ value: Double) {
        guard let selectedModel = selectedModel else { return }
        let key = LLMBackend.gpuLayersKey(for: selectedModel, scope: settingsScope)
        let intValue = Int32(min(max(0, value), gpuLayerLimit))
        UserDefaults.standard.set(intValue, forKey: key)

    }
}

@available(iOS 17.0, *)
actor SpeechEngine {
    private var audioEngine: AVAudioEngine?
    private let speechRecognizer = SFSpeechRecognizer()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    
    private var onResult: (@Sendable (SFSpeechRecognitionResult) -> Void)?
    private var onError: (@Sendable (Error) -> Void)?
    private var isStreaming = false

    func start(onResult: @escaping @Sendable (SFSpeechRecognitionResult) -> Void, onError: @escaping @Sendable (Error) -> Void) throws {
        // Clean up any prior session first
        stop()

        self.onResult = onResult
        self.onError = onError
        self.isStreaming = true

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.record, mode: .measurement, options: .duckOthers)
        try session.setActive(true, options: .notifyOthersOnDeactivation)

        // Create a FRESH AVAudioEngine each time. The old engine's inputNode
        // permanently caches a stale format (0 Hz) after the audio session
        // switches between .record and .playback. No amount of reset() fixes it.
        let engine = AVAudioEngine()
        self.audioEngine = engine

        let inputNode = engine.inputNode
        let recordingFormat = inputNode.outputFormat(forBus: 0)
        guard recordingFormat.sampleRate > 0 && recordingFormat.channelCount > 0 else {
            isStreaming = false
            self.audioEngine = nil
            throw NSError(domain: "SpeechEngine", code: -2,
                          userInfo: [NSLocalizedDescriptionKey: "Audio input format invalid: \(recordingFormat.sampleRate)Hz, \(recordingFormat.channelCount)ch"])
        }

        try startNewTask()

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: recordingFormat) { [weak self] buffer, _ in
            Task { [weak self] in
                guard let self = self else { return }
                await self.append(buffer)
            }
        }
        
        engine.prepare()
        try engine.start()
    }

    private func append(_ buffer: AVAudioPCMBuffer) {
        recognitionRequest?.append(buffer)
    }

    private func startNewTask() throws {
        recognitionTask?.cancel()
        recognitionTask = nil
        
        recognitionRequest = SFSpeechAudioBufferRecognitionRequest()
        guard let recognitionRequest = recognitionRequest else {
            throw NSError(domain: "SpeechEngine", code: -1, userInfo: [NSLocalizedDescriptionKey: "Unable to create request"])
        }
        
        recognitionRequest.shouldReportPartialResults = true
        if speechRecognizer?.supportsOnDeviceRecognition == true {
            recognitionRequest.requiresOnDeviceRecognition = true
        }
        
        recognitionTask = speechRecognizer?.recognitionTask(with: recognitionRequest) { [weak self] result, error in
            if let result = result {
                self?.onResult?(result)
                if result.isFinal {
                    Task { [weak self] in
                        guard let self = self else { return }
                        if await self.isStreaming {
                            try? await self.startNewTask()
                        }
                    }
                }
            }
            if let error = error {
                self?.onError?(error)
            }
        }
    }

    func stop() {
        isStreaming = false
        if let engine = audioEngine {
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
        }
        audioEngine = nil
        recognitionRequest?.endAudio()
        recognitionTask?.cancel()
        recognitionTask = nil
        recognitionRequest = nil
    }
}

@available(iOS 17.0, *)
struct TranscriptionSession: Identifiable, Codable {
    let id: UUID
    var text: String
    let timestamp: Date
}

@available(iOS 17.0, *)
@MainActor
private final class IOSSpeechTranscriber: NSObject, ObservableObject {
    @Published var transcript: String = ""
    @Published var history: [TranscriptionSession] = []
    @Published var isRecording: Bool = false
    @Published var isTranscribing: Bool = false
    @Published var isPreparing: Bool = false
    @Published var selectedAudioURL: URL?
    
    private var previousHypothesis: String = ""
    private var sessionHistory: [String] = []
    
    private let engine = SpeechEngine()
    private let speechRecognizer = SFSpeechRecognizer()

    private func logError(_ message: String) {
        NSLog("[LLMHub][Transcriber] \(message)")
    }

    func startLiveTranscription() async {
        logError("startLiveTranscription() called")
        cancelTranscription()
        isPreparing = true
        transcript = ""
        previousHypothesis = ""
        sessionHistory = []

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self = self else { return }
            
            await self.logError("startLiveTranscription: checking permissions...")
            let status = await withCheckedContinuation { continuation in
                SFSpeechRecognizer.requestAuthorization { status in
                    continuation.resume(returning: status)
                }
            }
            let micAuthorized = await AVAudioApplication.requestRecordPermission()
            
            guard status == .authorized && micAuthorized else {
                await self.logError("Permissions denied: speech=\(status.rawValue), mic=\(micAuthorized)")
                await MainActor.run { self.isPreparing = false }
                return
            }

            do {
                await self.logError("startLiveTranscription: starting engine...")
                try await self.engine.start(onResult: { result in
                    let text = result.bestTranscription.formattedString
                    let isFinal = result.isFinal
                    let prefix = "Live"
                    
                    Task { @MainActor in
                        self.processTranscriptionResult(text: text, isFinal: isFinal, prefix: prefix)
                    }
                }, onError: { error in
                    Task { @MainActor in
                        self.logError("Engine error: \(error.localizedDescription)")
                    }
                })
                
                await MainActor.run {
                    self.isRecording = true
                    self.isPreparing = false
                }
                await self.logError("Live recording successfully started")
            } catch {
                await self.logError("Audio engine failed: \(error.localizedDescription)")
                await MainActor.run {
                    self.isPreparing = false
                    self.isRecording = false
                }
            }
        }
    }

    func stopLiveTranscription() async {
        logError("stopLiveTranscription: stopping engine...")
        let finalTranscript = self.transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        await engine.stop()
        await MainActor.run {
            self.finishCurrentTranscription(with: finalTranscript)
            self.isRecording = false
            self.isPreparing = false
        }
    }

    func transcribeSelectedAudio() async {
        guard let sourceURL = selectedAudioURL else { return }
        
        let accessing = sourceURL.startAccessingSecurityScopedResource()
        defer { if accessing { sourceURL.stopAccessingSecurityScopedResource() } }
        
        logError("Transcribing selected audio: \(sourceURL.path)...")
        
        // Copy file to temp location to avoid sandbox/permission issues with SFSpeechURLRecognitionRequest
        let tempDir = FileManager.default.temporaryDirectory
        let tempFileName = "transcribe_temp_\(UUID().uuidString).\(sourceURL.pathExtension)"
        let tempURL = tempDir.appendingPathComponent(tempFileName)
        
        do {
            if FileManager.default.fileExists(atPath: tempURL.path) {
                try? FileManager.default.removeItem(at: tempURL)
            }
            try FileManager.default.copyItem(at: sourceURL, to: tempURL)
        } catch {
            logError("Failed to copy audio for transcription: \(error.localizedDescription)")
            return
        }
        
        isTranscribing = true
        transcript = ""
        
        let request = SFSpeechURLRecognitionRequest(url: tempURL)
        request.shouldReportPartialResults = true
        if speechRecognizer?.supportsOnDeviceRecognition == true {
            request.requiresOnDeviceRecognition = true
        }
        
        speechRecognizer?.recognitionTask(with: request) { [weak self] result, error in
            guard let self = self else { return }
            
            if let result = result {
                let text = result.bestTranscription.formattedString
                let isFinal = result.isFinal
                let prefix = "File"
                
                self.logError("[\(prefix)] Result isFinal=\(isFinal), text.count=\(text.count)")
                
                Task { @MainActor in
                    self.processTranscriptionResult(text: text, isFinal: isFinal, prefix: prefix)
                    
                    if isFinal {
                        self.logError("[File] Transcription finished. Moving to history.")
                        self.finishCurrentTranscription(with: self.transcript)
                        self.isTranscribing = false
                        try? FileManager.default.removeItem(at: tempURL)
                    }
                }
            }
            
            if let error = error {
                self.logError("[File] transcription error: \(error.localizedDescription)")
                Task { @MainActor in
                    self.isTranscribing = false
                    try? FileManager.default.removeItem(at: tempURL)
                }
            }
        }
    }

    func cancelTranscription() {
        logError("cancelTranscription: cleaning up...")
        Task {
            await engine.stop()
        }
        isRecording = false
        isTranscribing = false
        isPreparing = false
    }

    func cleanup() {
        cancelTranscription()
    }

    func setSelectedAudioURL(_ url: URL) {
        cancelTranscription()
        selectedAudioURL = url
        transcript = ""
    }

    func clearSelectedAudio() {
        selectedAudioURL = nil
    }

    private func processTranscriptionResult(text: String, isFinal: Bool, prefix: String) {
        if isFinal {
            // Some on-device recognizers send an empty string on final result 
            // after sending the full text in the last non-final result.
            let finalToCommit = text.isEmpty ? self.previousHypothesis : text
            
            if !finalToCommit.isEmpty {
                self.logError("[\(prefix)] committing final segment: \"\(finalToCommit.prefix(50))...\"")
                self.addTextToHistory(finalToCommit)
            }
            self.previousHypothesis = ""
        } else {
            // Detect if the recognizer reset its buffer (on-device behavior)
            if !text.isEmpty && !self.previousHypothesis.isEmpty && 
               text.count < self.previousHypothesis.count / 2 && 
               !self.previousHypothesis.lowercased().hasPrefix(text.lowercased()) {
                
                self.logError("[\(prefix)] reset detected! Committing hypothesis: \"\(self.previousHypothesis.prefix(50))...\"")
                self.addTextToHistory(self.previousHypothesis)
            }
            self.previousHypothesis = text
        }
        
        let combined = (self.sessionHistory + [self.previousHypothesis])
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        self.transcript = combined.trimmingCharacters(in: .whitespacesAndNewlines)
        self.logError("[\(prefix)] current transcript length: \(self.transcript.count)")
    }

    private func finishCurrentTranscription(with text: String) {
        let finalTranscript = text.trimmingCharacters(in: .whitespacesAndNewlines)

        transcript = ""
        previousHypothesis = ""
        sessionHistory = []

        guard !finalTranscript.isEmpty else { return }
        history.append(TranscriptionSession(id: UUID(), text: finalTranscript, timestamp: Date()))
    }

    private func addTextToHistory(_ text: String) {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if clean.isEmpty { return }
        
        let newLower = clean.lowercased()
        
        if let lastIndex = sessionHistory.indices.last {
            let lastLower = sessionHistory[lastIndex].lowercased()
            
            // If the last thing we added is contained in the new text, update it 
            // (on-device often expands its hypothesis)
            if newLower.contains(lastLower) {
                sessionHistory[lastIndex] = clean
                return
            }
            
            // If new text is already in last added segment, skip
            if lastLower.contains(newLower) {
                return
            }
        }
        
        sessionHistory.append(clean)
    }
}


@available(iOS 17.0, *)
private struct IOS26TranscriberScreen: View {
    @EnvironmentObject var settings: AppSettings
    @StateObject private var transcriber = IOSSpeechTranscriber()
    @StateObject private var audioRecorder = AudioRecorder()
    @ObservedObject private var ttsManager = OnDeviceTtsManager.shared
    @ObservedObject private var llm = LLMBackend.shared
    @ObservedObject private var whisper = WhisperBackend.shared
    @State private var showAudioImporter = false
    @State private var showSettings = false
    @State private var audioTranscript: String = ""
    @State private var audioHistory: [TranscriptionSession] = []
    @State private var isAudioTranscribing = false
    @State private var selectedAudioURL: URL?
    @State private var audioTranscriptionTask: Task<Void, Never>?
    /// LFM3 Audio's live transcription (LiveASR): the microphone streams into the model while recording.
    @StateObject private var liveMic = LiveMicRecorder()
    /// Saved per model ("feature_transcriber_live_<model>"), on unless turned off.
    @State private var liveTranscription: Bool = true
    @State private var liveFeed: AsyncStream<[Float]>.Continuation?
    @State private var liveTask: Task<Void, Never>?
    @State private var liveProgress: TranscriptProgress?
    @AppStorage("feature_transcriber_model_name") private var selectedModelName: String = ""
    /// The context window for the selected model, saved per model (feature_transcriber_max_tokens was one value for all).
    @State private var maxTokens: Double = 4096

    private func loadTranscriberContextWindow(for modelName: String) -> Double {
        let perModel = UserDefaults.standard.double(forKey: "feature_transcriber_max_tokens_\(modelName)")
        if perModel > 0 { return perModel }
        let legacy = UserDefaults.standard.double(forKey: "feature_transcriber_max_tokens")
        return legacy > 0 ? legacy : 4096
    }
    @State private var isModelLoading = false
    @State private var modelLoadError: String? = nil
    @State private var whisperHistory: [TranscriptionSession] = []

    let onNavigateBack: () -> Void

    private var canStartRecording: Bool {
        !transcriber.isRecording && !transcriber.isTranscribing && !transcriber.isPreparing
    }

    private var canUploadAudio: Bool {
        !transcriber.isRecording && !transcriber.isTranscribing && !transcriber.isPreparing
    }

    private var canTranscribeUploadedAudio: Bool {
        transcriber.selectedAudioURL != nil && !transcriber.isRecording && !transcriber.isTranscribing && !transcriber.isPreparing
    }

    private var selectedModel: AIModel? {
        selectedFeatureModel(named: selectedModelName)
    }

    /// True only when the user has loaded a Gemma 4 LiteRT-LM model.
    /// Defaults to false (system transcriber). No toggle needed — loading the model auto-enables.
    private var useModelAudioInput: Bool {
        guard let model = selectedModel else { return false }
        // For the transcriber screen, don't auto-switch until the model is completely loaded,
        // so the user can keep using the system transcriber while waiting.
        return (model.isGemma4LiteRTLM || model.isLfm3Speech) && llm.isLoaded && llm.currentlyLoadedModel == model.name
    }

    private var useWhisperTranscription: Bool {
        guard let model = selectedModel else { return false }
        return model.isWhisperModel && whisper.isLoaded && whisper.currentModelName == model.name
    }

    var body: some View {
        Group {
            if useWhisperTranscription {
                whisperTranscriberView
            } else if useModelAudioInput {
                gemmaAudioTranscriberView
            } else {
                ApolloInputOutputLayout(spacing: 12, columnsOnlyWhenShort: true) {
            VStack(spacing: 16) {
                Button {
                    if transcriber.isRecording {
                        Task { await transcriber.stopLiveTranscription() }
                    } else if canStartRecording {
                        Task { @MainActor in
                            await transcriber.startLiveTranscription()
                        }
                    }
                } label: {
                    ZStack {
                        Circle()
                            .fill(.ultraThinMaterial)
                            .frame(width: 124, height: 124)
                            .overlay(
                                Circle()
                                    .stroke(Color.white.opacity(0.2), lineWidth: 1)
                            )

                        if transcriber.isPreparing {
                            ProgressView()
                                .tint(.white)
                                .scaleEffect(1.2)
                        } else {
                            Image(systemName: transcriber.isRecording ? "stop.fill" : "mic.fill")
                                .font(.system(size: 42, weight: .bold))
                                .foregroundStyle(transcriber.isRecording ? .red : .white)
                        }
                    }
                }
                .contentShape(Circle())
                .buttonStyle(.plain)
                .disabled(!transcriber.isRecording && !canStartRecording)

                Text(
                    transcriber.isPreparing
                        ? settings.localized("processing")
                        : transcriber.isRecording
                        ? settings.localized("transcriber_recording")
                        : settings.localized("transcriber_record")
                )
                .font(.headline)

                Button {
                    showAudioImporter = true
                } label: {
                    HStack {
                        Image(systemName: "waveform.badge.plus")
                        Text(settings.localized("transcriber_upload"))
                    }
                    .frame(maxWidth: .infinity)
                    .frame(height: 48)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(.white)
                .liquidGlassPrimaryButton(cornerRadius: 12)
                .disabled(!canUploadAudio)

                if let selectedAudioURL = transcriber.selectedAudioURL {
                    HStack(spacing: 10) {
                        AudioPlaybackButton(url: selectedAudioURL)
                        Text(selectedAudioURL.lastPathComponent)
                            .font(.subheadline)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(role: .destructive) {
                            transcriber.clearSelectedAudio()
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(10)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }
            }
            .padding()
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.white.opacity(0.14), lineWidth: 1)
            )
            .padding(.horizontal)
            } output: {
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        ForEach(transcriber.history) { session in
                            transcriptionBoxView(for: session.text)
                                .id(session.id)
                        }

                        if !transcriber.transcript.isEmpty || transcriber.isRecording || transcriber.isPreparing || transcriber.isTranscribing {
                            transcriptionBoxView(for: transcriber.transcript)
                                .id("current_box")
                        }
                    }
                    .padding(.horizontal)
                }
                .onChange(of: transcriber.transcript) { _, _ in
                    withAnimation {
                        proxy.scrollTo("current_box", anchor: .bottom)
                    }
                }
                .onChange(of: transcriber.history.count) { _, _ in
                    if let lastId = transcriber.history.last?.id {
                        withAnimation {
                            proxy.scrollTo(lastId, anchor: .bottom)
                        }
                    }
                }
            }
            } footer: {
            Spacer(minLength: 0)

            Button {
                if transcriber.isRecording {
                    Task { await transcriber.stopLiveTranscription() }
                } else if transcriber.isTranscribing {
                    transcriber.cancelTranscription()
                } else if canTranscribeUploadedAudio {
                    Task { @MainActor in
                        await transcriber.transcribeSelectedAudio()
                    }
                }
            } label: {
                HStack(spacing: 8) {
                    if transcriber.isPreparing || transcriber.isTranscribing {
                        ProgressView()
                            .tint(.white)
                            .scaleEffect(0.85)
                    } else {
                        Image(systemName: transcriber.isRecording ? "stop.fill" : "waveform")
                            .font(.system(size: 12, weight: .bold))
                    }
                    Text(buttonTitle)
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .foregroundStyle(.white)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .disabled(isBottomButtonDisabled)
            .padding(.horizontal)
            .padding(.bottom, 8)
                }
            }
        }
        .navigationTitle(settings.localized("transcriber_title"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    transcriber.cleanup()
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: {
                    Image(systemName: "slider.horizontal.3")
                }
                .accessibilityIdentifier("feature_settings_button")
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: .constant(false),
                enableVision: .constant(false),
                enableAudio: nil,
                isLoading: $isModelLoading,
                errorMessage: $modelLoadError,
                supportsVisionToggle: false,
                visionToggleTitleKey: "scam_detector_enable_vision",
                audioToggleTitleKey: nil,
                visionAvailableCheck: nil,
                writingMode: nil,
                modelFilter: {
                    ($0.modelFormat == .litertlm && $0.supportsAudio && $0.isLanguageModel) || $0.isWhisperModel
                        || ($0.isLfm3Speech && speechModelHasProjector($0))
                },
                onLoad: {
                    isModelLoading = true
                    modelLoadError = nil
                    if let model = selectedFeatureModel(named: selectedModelName), model.isWhisperModel {
                        await loadWhisperModel(model)
                    } else {
                        llm.isLoaded = false
                        llm.currentlyLoadedModel = nil
                        await ensureAudioModelLoaded(force: true)
                    }
                    isModelLoading = false
                },
                onUnload: {
                    whisper.unload()
                    llm.isLoaded = false
                    llm.currentlyLoadedModel = nil
                    llm.unloadModel()
                },
                showsThinkingToggle: false,
                extraModelConfigsContent: selectedModel.map { $0.isLfm3Speech && !$0.isLfm3Omni } == true
                    ? AnyView(liveTranscriptionSetting) : nil,
                settingsScope: ModelSettingsScope.transcriber
            )
            .environmentObject(settings)
        }
        .fileImporter(
            isPresented: $showAudioImporter,
            allowedContentTypes: [.audio],
            allowsMultipleSelection: false
        ) { result in
            switch result {
            case .success(let urls):
                if let first = urls.first {
                    if useWhisperTranscription {
                        // Copy to sandbox — fileImporter URLs lose security scope after the handler returns
                        let accessing = first.startAccessingSecurityScopedResource()
                        let ext = first.pathExtension.isEmpty ? "m4a" : first.pathExtension
                        let dest = persistentAudioStorageDirectory()
                            .appendingPathComponent("whisper_upload_\(UUID().uuidString)")
                            .appendingPathExtension(ext)
                        if let _ = try? FileManager.default.copyItem(at: first, to: dest) {
                            selectedAudioURL = dest
                        } else {
                            selectedAudioURL = first
                        }
                        if accessing { first.stopAccessingSecurityScopedResource() }
                    } else if useModelAudioInput {
                        selectedAudioURL = prepareGemmaAudioInput(
                            from: first,
                            destinationDirectory: persistentAudioStorageDirectory(),
                            filePrefix: "transcriber_audio"
                        )
                    } else {
                        transcriber.setSelectedAudioURL(first)
                    }
                }
            case .failure(let error):
                NSLog("[LLMHub][Transcriber] Audio import failed: \(error.localizedDescription)")
            }
        }
        .onDisappear {
            transcriber.cleanup()
            audioRecorder.cancelRecording()
            audioTranscriptionTask?.cancel()
            audioTranscriptionTask = nil
            if llm.isLoaded {
                llm.unloadModel()
                llm.isLoaded = false
                llm.currentlyLoadedModel = nil
            }
        }
        .onChange(of: selectedModelName) { _, newName in
            maxTokens = loadTranscriberContextWindow(for: newName)
            loadLiveTranscription(for: newName)
        }
        .onChange(of: maxTokens) { _, newValue in
            UserDefaults.standard.set(newValue, forKey: "feature_transcriber_max_tokens_\(selectedModelName)")
        }
        .onAppear {
            maxTokens = loadTranscriberContextWindow(for: selectedModelName)
            loadLiveTranscription(for: selectedModelName)
            // Don't reset selectedModelName — preserve last-used model across visits.
            // Empty = system transcriber (default on first launch via @AppStorage default).
            if maxTokens < 4096 {
                maxTokens = 4096
            }
        }
    }

    @ViewBuilder
    private func transcriptionBoxView(for text: String) -> some View {
        let speechKey = "transcriber-\(text)"
        VStack(alignment: .leading, spacing: 8) {
            let isLive = transcriber.isRecording || audioRecorder.isRecording
            Text(text.isEmpty ? (isLive ? "..." : "-") : text)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .frame(minHeight: 120, alignment: .topLeading)
                .padding(12)
                .background(.ultraThinMaterial)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .overlay(
                    RoundedRectangle(cornerRadius: 12)
                        .stroke(Color.white.opacity(0.1), lineWidth: 1)
                )

            if !text.isEmpty {
                HStack {
                    Spacer()
                    Button {
                        ttsManager.toggleSpeaking(
                            text,
                            fallbackLanguage: settings.selectedLanguage,
                            key: speechKey
                        )
                    } label: {
                        Image(systemName: ttsManager.isSpeaking(key: speechKey) ? "stop.fill" : "speaker.wave.2")
                            .font(.system(size: 16, weight: .semibold))
                            .frame(width: 40, height: 40)
                    }
                    .featureActionIconButtonStyle()

                    Button {
                        #if canImport(UIKit)
                        UIPasteboard.general.string = text
                        #endif
                    } label: {
                        Image(systemName: "doc.on.doc")
                            .font(.system(size: 16, weight: .semibold))
                            .frame(width: 40, height: 40)
                    }
                    .featureActionIconButtonStyle()
                }
            }
        }
    }

    private var buttonTitle: String {
        if transcriber.isRecording {
            return settings.localized("transcriber_stop")
        }
        if transcriber.isPreparing {
            return settings.localized("processing")
        }
        if transcriber.isTranscribing {
            return settings.localized("transcribing_tap_to_cancel")
        }
        if transcriber.selectedAudioURL != nil {
            return settings.localized("transcriber_transcribe")
        }
        return settings.localized("transcriber_record")
    }

    private var isBottomButtonDisabled: Bool {
        if transcriber.isRecording || transcriber.isTranscribing || transcriber.isPreparing {
            return false
        }
        return transcriber.selectedAudioURL == nil
    }

    private var gemmaAudioTranscriberView: some View {
        ApolloInputOutputLayout(spacing: 12, columnsOnlyWhenShort: true) {
            VStack(spacing: 16) {
                Button {
                    if liveMic.isRecording {
                        Task { await stopLiveTranscription() }
                    } else if audioRecorder.isRecording {
                        _ = audioRecorder.stopRecording()
                    } else if usesLiveTranscription {
                        Task { await startLiveTranscription() }
                    } else {
                        Task { @MainActor in
                            let isGemma4 = useModelAudioInput
                            let ext = isGemma4 ? "wav" : "m4a"
                            let destination = persistentAudioStorageDirectory()
                                .appendingPathComponent("transcriber_audio_\(UUID().uuidString)")
                                .appendingPathExtension(ext)
                            // An LFM3 speech model takes what its context holds (the same limit everywhere).
                            let limit = selectedModel?.isLfm3Speech == true
                                ? AIModel.lfm3AudioLimitSeconds(contextSize: llm.loadedContextWindow) : nil
                            _ = await audioRecorder.startRecording(
                                outputURL: destination,
                                autoStopAfterSilence: false,
                                isFloat32Wav: isGemma4,
                                maxDuration: limit
                            ) { url in
                                Task { @MainActor in
                                    selectedAudioURL = url
                                }
                                Task { await transcribeAudio(url) }
                            }
                        }
                    }
                } label: {
                    ZStack {
                        Circle()
                            .fill(.ultraThinMaterial)
                            .frame(width: 124, height: 124)
                            .overlay(
                                Circle()
                                    .stroke(Color.white.opacity(0.2), lineWidth: 1)
                            )

                        if audioRecorder.isPreparing {
                            ProgressView()
                                .tint(.white)
                                .scaleEffect(1.2)
                        } else {
                            Image(systemName: isRecordingAudio ? "stop.fill" : "mic.fill")
                                .font(.system(size: 42, weight: .bold))
                                .foregroundStyle(isRecordingAudio ? .red : .white)
                        }
                    }
                }
                .contentShape(Circle())
                .buttonStyle(.plain)
                .disabled(audioRecorder.isPreparing || isAudioTranscribing)

                Text(
                    audioRecorder.isPreparing
                        ? settings.localized("processing")
                        : isRecordingAudio
                        ? settings.localized("transcriber_recording")
                        : settings.localized("transcriber_record")
                )
                .font(.headline)

                Button {
                    showAudioImporter = true
                } label: {
                    HStack {
                        Image(systemName: "waveform.badge.plus")
                        Text(settings.localized("transcriber_upload"))
                    }
                    .frame(maxWidth: .infinity)
                    .frame(height: 48)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(.white)
                .liquidGlassPrimaryButton(cornerRadius: 12)
                .disabled(isRecordingAudio || audioRecorder.isPreparing || isAudioTranscribing)

                if let selectedAudioURL {
                    HStack(spacing: 10) {
                        AudioPlaybackButton(url: selectedAudioURL)
                        Text(selectedAudioURL.lastPathComponent)
                            .font(.subheadline)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(role: .destructive) {
                            self.selectedAudioURL = nil
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(10)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }
            }
            .padding()
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.white.opacity(0.14), lineWidth: 1)
            )
            .padding(.horizontal)
            } output: {
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        ForEach(audioHistory) { session in
                            transcriptionBoxView(for: session.text)
                                .id(session.id)
                        }

                        if !audioTranscript.isEmpty || isRecordingAudio || audioRecorder.isPreparing || isAudioTranscribing {
                            transcriptionBoxView(for: audioTranscript)
                                .id("current_box")
                        }
                    }
                    .padding(.horizontal)
                }
                .onChange(of: audioTranscript) { _, _ in
                    withAnimation {
                        proxy.scrollTo("current_box", anchor: .bottom)
                    }
                }
                .onChange(of: audioHistory.count) { _, _ in
                    if let lastId = audioHistory.last?.id {
                        withAnimation {
                            proxy.scrollTo(lastId, anchor: .bottom)
                        }
                    }
                }
            }
            } footer: {
            Spacer(minLength: 0)

            Button {
                if isRecordingAudio {
                    if let url = audioRecorder.stopRecording() {
                        selectedAudioURL = url
                        Task { await transcribeAudio(url) }
                    }
                } else if isAudioTranscribing {
                    audioTranscriptionTask?.cancel()
                    audioTranscriptionTask = nil
                    isAudioTranscribing = false
                } else if let selectedAudioURL {
                    Task { await transcribeAudio(selectedAudioURL) }
                }
            } label: {
                HStack(spacing: 8) {
                    if audioRecorder.isPreparing || isAudioTranscribing {
                        ProgressView()
                            .tint(.white)
                            .scaleEffect(0.85)
                    } else {
                        Image(systemName: isRecordingAudio ? "stop.fill" : "waveform")
                            .font(.system(size: 12, weight: .bold))
                    }
                    Text(gemmaButtonTitle)
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .foregroundStyle(.white)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .disabled(gemmaButtonDisabled)
            .padding(.horizontal)
            .padding(.bottom, 8)
        }
    }

    private var gemmaButtonTitle: String {
        if isRecordingAudio {
            return settings.localized("transcriber_stop")
        }
        if audioRecorder.isPreparing {
            return settings.localized("processing")
        }
        if isAudioTranscribing {
            return settings.localized("transcribing_tap_to_cancel")
        }
        if selectedAudioURL != nil {
            return settings.localized("transcriber_transcribe")
        }
        return settings.localized("transcriber_record")
    }

    private var gemmaButtonDisabled: Bool {
        if isRecordingAudio || isAudioTranscribing || audioRecorder.isPreparing {
            return false
        }
        return selectedAudioURL == nil
    }

    /// Recording now, with the file recorder or the live transcription's microphone.
    private var isRecordingAudio: Bool { audioRecorder.isRecording || liveMic.isRecording }

    /// LFM3 Audio with the live switch on: text while the user speaks (LiveASR, English). Omni has no live mode.
    private var usesLiveTranscription: Bool {
        guard liveTranscription, let model = selectedModel, model.isLfm3Speech, !model.isLfm3Omni else { return false }
        return llm.isLoaded && llm.currentlyLoadedModel == model.name
    }

    private func startLiveTranscription() async {
        let backend = DirectLlamaCppBackend.shared
        guard await backend.supportsLiveTranscription, await backend.startLiveTranscription() else {
            vibeVoiceLog("live transcription did not start")
            return
        }
        audioTranscript = ""
        let progress = TranscriptProgress()
        liveProgress = progress
        let (stream, continuation) = AsyncStream<[Float]>.makeStream()
        liveFeed = continuation
        // Microphone chunks in order, read by the model as they come.
        liveTask = Task {
            for await pcm in stream {
                await backend.pushLiveTranscription(pcm: pcm) { piece in
                    let soFar = progress.append(piece)
                    Task { @MainActor in
                        guard !progress.finished else { return }
                        audioTranscript = soFar.trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                }
            }
        }
        // Stops by itself at what the model's context holds.
        let limitSamples = Int(AIModel.lfm3AudioLimitSeconds(contextSize: llm.loadedContextWindow) * 16000)
        let counter = LiveMicSamples()
        let started = await liveMic.start { pcm in
            continuation.yield(pcm)
            if counter.add(pcm.count) >= limitSamples, counter.markLimitReached() {
                Task { @MainActor in await stopLiveTranscription() }
            }
        }
        if !started {
            continuation.finish()
            liveFeed = nil
            await backend.cancelLiveTranscription()
        }
    }

    private func stopLiveTranscription() async {
        let destination = persistentAudioStorageDirectory()
            .appendingPathComponent("transcriber_audio_\(UUID().uuidString)")
            .appendingPathExtension("wav")
        let url = liveMic.stop(writeTo: destination)
        liveFeed?.finish()
        liveFeed = nil
        isAudioTranscribing = true
        await liveTask?.value
        liveTask = nil
        let progress = liveProgress ?? TranscriptProgress()
        await DirectLlamaCppBackend.shared.finishLiveTranscription { piece in _ = progress.append(piece) }
        progress.finish()
        let final = progress.current.trimmingCharacters(in: .whitespacesAndNewlines)
        if !final.isEmpty {
            audioHistory.append(TranscriptionSession(id: UUID(), text: final, timestamp: Date()))
        }
        audioTranscript = ""
        liveProgress = nil
        if let url { selectedAudioURL = url }
        isAudioTranscribing = false
    }

    private static func liveTranscriptionKey(_ modelName: String) -> String { "feature_transcriber_live_\(modelName)" }

    private func loadLiveTranscription(for modelName: String) {
        liveTranscription = UserDefaults.standard.object(forKey: Self.liveTranscriptionKey(modelName)) as? Bool ?? true
    }

    private var liveTranscriptionSetting: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle(settings.localized("live_transcription"), isOn: Binding(
                get: { liveTranscription },
                set: { value in
                    liveTranscription = value
                    UserDefaults.standard.set(value, forKey: Self.liveTranscriptionKey(selectedModelName))
                }))
                .tint(ApolloPalette.accentStrong)
                .foregroundColor(.white)
                .accessibilityIdentifier("transcriber_live_toggle")
            Text(settings.localized("live_transcription_desc"))
                .font(.caption)
                .foregroundStyle(.white.opacity(0.6))
        }
    }

    private func transcribeAudio(_ url: URL) async {
        audioTranscriptionTask?.cancel()
        audioTranscriptionTask = nil

        await ensureAudioModelLoaded(force: false)
        guard llm.isLoaded else { return }

        isAudioTranscribing = true
        audioTranscript = ""

        let audioInputURL: URL? = useModelAudioInput
            ? prepareGemmaAudioInput(
                from: url,
                destinationDirectory: FileManager.default.temporaryDirectory,
                filePrefix: "transcribe_audio"
            )
            : url

        guard let audioInputURL else {
            isAudioTranscribing = false
            return
        }

        if let model = selectedModel, model.isLfm3Speech {
            // LFM3 Audio / Omni: the whole recording with the ASR prompt LiquidAI documents; the text shows as the
            // model writes it.
            let pcm = LiveCameraScreen.readFloat32Wav(audioInputURL)
            if audioInputURL != url { try? FileManager.default.removeItem(at: audioInputURL) }
            // The text so far, in one place: each piece shows the whole of it, and a piece that reaches the screen
            // after the transcription ended is dropped (separate main-actor tasks don't keep their order).
            let progress = TranscriptProgress()
            audioTranscriptionTask = Task {
                let text = await DirectLlamaCppBackend.shared.transcribeVoice(pcm: pcm) { piece in
                    let soFar = progress.append(piece)
                    Task { @MainActor in
                        guard !progress.finished else { return }
                        audioTranscript = soFar.trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                } ?? ""
                progress.finish()
                await MainActor.run {
                    let final = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !final.isEmpty {
                        audioHistory.append(TranscriptionSession(id: UUID(), text: final, timestamp: Date()))
                    }
                    audioTranscript = ""
                    isAudioTranscribing = false
                    audioTranscriptionTask = nil
                }
            }
            return
        }

        audioTranscriptionTask = Task {
            var latest = ""
            do {
                try await llm.generate(
                    prompt: "Transcribe this audio.",
                    audioURL: audioInputURL,
                    maxTokensOverride: Int(max(maxTokens, 4096))
                ) { text, _, _ in
                    Task { @MainActor in
                        latest = sanitizeModelOutputText(text)
                        audioTranscript = latest
                    }
                }
            } catch is CancellationError {
                // User cancelled.
            } catch {
                NSLog("[LLMHub][Transcriber] Audio transcription failed: \(error.localizedDescription)")
            }

            await MainActor.run {
                let final = latest.trimmingCharacters(in: .whitespacesAndNewlines)
                if !final.isEmpty {
                    audioHistory.append(TranscriptionSession(id: UUID(), text: final, timestamp: Date()))
                }
                audioTranscript = ""
                isAudioTranscribing = false
                audioTranscriptionTask = nil
            }
        }
    }

    private func ensureAudioModelLoaded(force: Bool) async {
        guard let model = selectedModel else { return }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.transcriber)
        let modelContextCap = contextLimitForFeatureModel(model)
        let effectiveTokens = maxTokens < 4096 ? 4096 : maxTokens
        let effectiveContext = min(max(1, Int(effectiveTokens)), modelContextCap)

        llm.maxTokens = min(Int(effectiveTokens), effectiveContext)
        llm.contextWindow = effectiveContext
        llm.enableVision = false
        // Auto-enable audio when a Gemma4 LiteRT-LM model is selected; no toggle needed. An LFM3 speech model hears
        // through its projector.
        llm.enableAudio = model.isGemma4LiteRTLM || model.isLfm3Speech
        llm.enableThinking = false
        if model.isLfm3Speech {
            // The whole recording goes in at once (about 12.5 positions a second): at least 8K, about 10 minutes.
            llm.contextWindow = min(contextLimitForFeatureModel(model, fallback: 8192), max(effectiveContext, 8192))
        }

        // Another model, or this one loaded with other settings (AI Chat's or another feature's).
        let shouldReload = force || llm.needsLoad(model)

        if shouldReload {
            do {
                try await llm.loadModel(model)
                if model.isLfm3Speech {
                    try await llm.openVoiceConversation(systemPrompt: "", model: model)
                }
            } catch {
                modelLoadError = error.localizedDescription
            }
        }
    }

    private func loadWhisperModel(_ model: AIModel) async {
        guard model.isWhisperModel else { return }
        do {
            let modelDir = try SimplifiedFileManager.shared.getModelFolderURL(modelId: model.id, framework: .llamaCpp)
            let fileName = URL(string: model.url)?.lastPathComponent ?? "ggml-model.bin"
            let modelPath = modelDir.appendingPathComponent(fileName).path
            try await whisper.load(modelPath: modelPath, modelName: model.name)
        } catch {
            modelLoadError = error.localizedDescription
        }
    }

    // MARK: - Whisper Transcriber View

    private var whisperTranscriberView: some View {
        ApolloInputOutputLayout(spacing: 12, columnsOnlyWhenShort: true) {
            VStack(spacing: 16) {
                Button {
                    if audioRecorder.isRecording {
                        _ = audioRecorder.stopRecording()
                    } else {
                        Task { @MainActor in
                            let destination = persistentAudioStorageDirectory()
                                .appendingPathComponent("whisper_audio_\(UUID().uuidString)")
                                .appendingPathExtension("m4a")
                            _ = await audioRecorder.startRecording(
                                outputURL: destination,
                                autoStopAfterSilence: false,
                                isFloat32Wav: false
                            ) { url in
                                selectedAudioURL = url
                            }
                        }
                    }
                } label: {
                    ZStack {
                        Circle()
                            .fill(.ultraThinMaterial)
                            .frame(width: 124, height: 124)
                            .overlay(Circle().stroke(Color.white.opacity(0.2), lineWidth: 1))
                        if audioRecorder.isPreparing {
                            ProgressView().tint(.white).scaleEffect(1.2)
                        } else {
                            Image(systemName: audioRecorder.isRecording ? "stop.fill" : "mic.fill")
                                .font(.system(size: 42, weight: .bold))
                                .foregroundStyle(audioRecorder.isRecording ? .red : .white)
                        }
                    }
                }
                .contentShape(Circle())
                .buttonStyle(.plain)
                .disabled(audioRecorder.isPreparing || whisper.isTranscribing || isAudioTranscribing)

                Text(
                    audioRecorder.isPreparing
                        ? settings.localized("processing")
                        : audioRecorder.isRecording
                        ? settings.localized("transcriber_recording")
                        : settings.localized("transcriber_record")
                )
                .font(.headline)

                Button {
                    showAudioImporter = true
                } label: {
                    HStack {
                        Image(systemName: "waveform.badge.plus")
                        Text(settings.localized("transcriber_upload"))
                    }
                    .frame(maxWidth: .infinity)
                    .frame(height: 48)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(.white)
                .liquidGlassPrimaryButton(cornerRadius: 12)
                .disabled(audioRecorder.isRecording || whisper.isTranscribing || isAudioTranscribing)

                if let url = selectedAudioURL {
                    HStack(spacing: 10) {
                        AudioPlaybackButton(url: url)
                        Text(url.lastPathComponent)
                            .font(.subheadline)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(role: .destructive) { selectedAudioURL = nil }
                            label: { Image(systemName: "trash") }
                            .buttonStyle(.plain)
                    }
                    .padding(10)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }
            }
            .padding()
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.white.opacity(0.14), lineWidth: 1))
            .padding(.horizontal)
            } output: {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    ForEach(whisperHistory) { session in
                        transcriptionBoxView(for: session.text)
                    }
                    if whisper.isTranscribing || isAudioTranscribing {
                        transcriptionBoxView(for: "")
                    }
                }
                .padding(.horizontal)
            }
            } footer: {
            Spacer(minLength: 0)

            Button {
                guard let url = selectedAudioURL else { return }
                audioTranscriptionTask?.cancel()
                audioTranscriptionTask = Task {
                    isAudioTranscribing = true
                    defer { isAudioTranscribing = false }
                    do {
                        let text = try await whisper.transcribeFile(url: url)
                        if !text.isEmpty {
                            whisperHistory.append(TranscriptionSession(id: UUID(), text: text, timestamp: Date()))
                        }
                        selectedAudioURL = nil
                    } catch {
                        NSLog("[WhisperBackend] transcription error: \(error)")
                    }
                }
            } label: {
                HStack(spacing: 8) {
                    if whisper.isTranscribing || isAudioTranscribing {
                        ProgressView().tint(.white).scaleEffect(0.85)
                    } else {
                        Image(systemName: "waveform")
                            .font(.system(size: 12, weight: .bold))
                    }
                    Text(whisperBottomButtonTitle).lineLimit(1)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 52)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .foregroundStyle(.white)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .disabled(whisperBottomButtonDisabled)
            .padding(.horizontal)
            .padding(.bottom, 8)
        }
    }

    private var whisperBottomButtonTitle: String {
        if whisper.isTranscribing || isAudioTranscribing { return settings.localized("whisper_transcribing") }
        if selectedAudioURL != nil { return settings.localized("transcriber_transcribe") }
        return settings.localized("transcriber_record")
    }

    private var whisperBottomButtonDisabled: Bool {
        if whisper.isTranscribing || isAudioTranscribing { return false }
        return selectedAudioURL == nil
    }
}

struct TranscriberScreen: View {
    @EnvironmentObject var settings: AppSettings
    let onNavigateBack: () -> Void

    @ViewBuilder
    var body: some View {
        if #available(iOS 17.0, *) {
            IOS26TranscriberScreen(onNavigateBack: onNavigateBack)
        } else {
            VStack(spacing: 12) {
                Image(systemName: "mic.slash")
                    .font(.system(size: 48, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(settings.localized("transcriber_title"))
                    .font(.title3.weight(.bold))
                Text("Live on-device transcriber requires iOS 17 or newer.")
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.7))
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .navigationTitle(settings.localized("transcriber_title"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloScreenBackground()
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading) {
                    Button {
                        onNavigateBack()
                    } label: {
                        Image(systemName: "arrow.left")
                    }
                }
            }
        }
    }
}

// MARK: - VibeVoice

private let vibeVoiceLogger = Logger(subsystem: "com.llmhub.llmhub", category: "VibeVoice")

/// VibeVoice's log lines, readable in the device log (NSLog text is hidden there as <private>).
nonisolated func vibeVoiceLog(_ message: String) {
    vibeVoiceLogger.notice("[LLMHub][VibeVoice] \(message, privacy: .public)")
}


/// What VibeVoice's orb shows.
enum VoiceOrbState: Int, Equatable {
    case idle = 0, listening, thinking, speaking, paused
}

/// One block of microphone audio as the mic delivers it: the buffer itself (Apple speech reads it
/// directly, as the old VibeVoice did), its first channel for level detection, and a 16 kHz copy only
/// when a model hears the speech itself.
final class VibeVoiceChunk: @unchecked Sendable {
    let buffer: AVAudioPCMBuffer
    let mono: [Float]
    let duration: Double
    let samples16k: [Float]

    init?(copying source: AVAudioPCMBuffer, want16k: Bool) {
        let frames = Int(source.frameLength)
        guard frames > 0, source.format.sampleRate > 0,
              let copy = AVAudioPCMBuffer(pcmFormat: source.format, frameCapacity: source.frameLength) else { return nil }
        copy.frameLength = source.frameLength
        let channels = Int(source.format.channelCount)
        let interleaved = source.format.isInterleaved
        var mono = [Float](repeating: 0, count: frames)
        if let src = source.floatChannelData, let dst = copy.floatChannelData {
            for c in 0..<(interleaved ? 1 : channels) {
                dst[c].update(from: src[c], count: interleaved ? frames * channels : frames)
            }
            let stride = interleaved ? channels : 1
            for i in 0..<frames { mono[i] = src[0][i * stride] }
        } else if let src = source.int16ChannelData, let dst = copy.int16ChannelData {
            for c in 0..<(interleaved ? 1 : channels) {
                dst[c].update(from: src[c], count: interleaved ? frames * channels : frames)
            }
            let stride = interleaved ? channels : 1
            for i in 0..<frames { mono[i] = Float(src[0][i * stride]) / 32768 }
        } else {
            return nil
        }
        buffer = copy
        self.mono = mono
        let rate = source.format.sampleRate
        duration = Double(frames) / rate
        if want16k {
            // Linear resampling of the first channel; speech needs nothing finer.
            let count = Int(Double(frames) * 16_000 / rate)
            var out = [Float](repeating: 0, count: count)
            let step = rate / 16_000
            for i in 0..<count {
                let pos = Double(i) * step
                let j = Int(pos)
                let f = Float(pos - Double(j))
                let a = mono[min(j, frames - 1)], b = mono[min(j + 1, frames - 1)]
                out[i] = a + (b - a) * f
            }
            samples16k = out
        } else {
            samples16k = []
        }
    }
}

/// Hands-free turn taking on microphone audio, run on the audio thread: waits for the user to start
/// talking, ends the turn on a pause, and while the app's own reply plays (echo guard) only counts speech
/// that rises clearly above the reply's echo, for longer (barge-in).
/// The conversation mode of a voice screen's settings sheet: take turns (the mic closes while the reply plays), live
/// conversation (talking over the reply interrupts it) or hold to talk (listens only while the orb is held). It writes
/// both stored switches, so at most one is on.
struct VoiceModeSetting: View {
    @EnvironmentObject var settings: AppSettings
    @Binding var live: Bool
    @Binding var hold: Bool
    let identifier: String

    private enum Mode: String, CaseIterable { case turns, live, hold }

    private var mode: Binding<Mode> {
        Binding(
            get: { hold ? .hold : (live ? .live : .turns) },
            set: { newValue in
                live = newValue == .live
                hold = newValue == .hold
            }
        )
    }

    private func title(_ m: Mode) -> String {
        switch m {
        case .turns: return settings.localized("vibevoice_mode_turns")
        case .live: return settings.localized("vibevoice_live_conversation")
        case .hold: return settings.localized("vibevoice_hold_to_talk")
        }
    }

    private func detail(_ m: Mode) -> String {
        switch m {
        case .turns: return settings.localized("vibevoice_mode_turns_desc")
        case .live: return settings.localized("vibevoice_mode_live_desc")
        case .hold: return settings.localized("vibevoice_hold_to_talk_desc")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(settings.localized("vibevoice_mode"))
                .font(.subheadline.weight(.semibold))
                .foregroundColor(.white.opacity(0.92))
            Picker("", selection: mode) {
                ForEach(Mode.allCases, id: \.self) { m in
                    Text(title(m)).tag(m)
                }
            }
            .pickerStyle(.menu)
            .tint(ApolloPalette.accentStrong)
            .accessibilityIdentifier(identifier)
            Text(detail(mode.wrappedValue))
                .font(.caption)
                .foregroundStyle(.white.opacity(0.6))
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// The listening sliders under the conversation mode: the noise filter (not in hold to talk, which records the whole
/// hold) and the interrupt strength (live conversation only, the one mode that can be interrupted).
struct VoiceSensitivitySetting: View {
    @EnvironmentObject var settings: AppSettings
    @Binding var noiseFilter: Double
    @Binding var interruptStrength: Double
    let live: Bool
    let hold: Bool
    let identifier: String

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            if !hold {
                slider(value: $noiseFilter, title: "voice_noise_filter", detail: "voice_noise_filter_desc",
                       low: "voice_noise_filter_low", high: "voice_noise_filter_high", id: "\(identifier)_noise_filter")
            }
            if live && !hold {
                slider(value: $interruptStrength, title: "voice_interrupt_strength", detail: "voice_interrupt_strength_desc",
                       low: "voice_interrupt_strength_low", high: "voice_interrupt_strength_high",
                       id: "\(identifier)_interrupt_strength")
            }
        }
    }

    private func slider(value: Binding<Double>, title: String, detail: String, low: String, high: String, id: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(settings.localized(title))
                    .font(.subheadline.weight(.semibold))
                    .foregroundColor(.white.opacity(0.92))
                Spacer()
                if abs(value.wrappedValue - 0.5) > 0.001 {
                    Button(settings.localized("voice_level_reset")) { value.wrappedValue = 0.5 }
                        .font(.caption.weight(.semibold))
                        .tint(ApolloPalette.accentStrong)
                }
            }
            Text(settings.localized(detail))
                .font(.caption)
                .foregroundStyle(.white.opacity(0.6))
                .fixedSize(horizontal: false, vertical: true)
            Slider(value: value, in: 0...1, step: 0.1)
                .tint(ApolloPalette.accentStrong)
                .accessibilityIdentifier(id)
            HStack {
                Text(settings.localized(low))
                Spacer()
                Text(settings.localized(high))
            }
            .font(.caption2)
            .foregroundStyle(.white.opacity(0.6))
        }
    }
}

/// The voice orb's touch: a tap, or with hold to talk a press (true) and its release (false).
struct VoiceOrbPress: ViewModifier {
    let holdToTalk: Bool
    let onTap: () -> Void
    let onHold: (Bool) -> Void
    @State private var isDown = false

    func body(content: Content) -> some View {
        if holdToTalk {
            content.gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        guard !isDown else { return }
                        isDown = true
                        onHold(true)
                    }
                    .onEnded { _ in
                        isDown = false
                        onHold(false)
                    }
            )
        } else {
            content.onTapGesture(perform: onTap)
        }
    }
}

final class VibeVoiceTurnDetector: @unchecked Sendable {
    private static let speechStart: Float = 0.075
    private static let silenceLevel: Float = 0.030
    private static let silenceStop = 1.15
    private static let minActive = 0.45
    /// The longest turn: 29.5 s, or what an LFM3 speech model's context holds (AIModel.lfm3AudioLimitSeconds).
    var maxTurn = 29.5
    /// The user's noise filter: how far above the room's noise a voice must be to start a turn (and the level a turn
    /// ends below), as a multiplier on the built-in levels. 1 = the defaults; see sliderScale.
    var noiseFilter: Float = 1
    /// The user's interrupt strength: how loud and how long they must talk over the reply to stop it, as a multiplier
    /// on the built-in barge-in levels. 1 = the defaults; see sliderScale.
    var interruptStrength: Float = 1
    // The level a turn ends below never drops to the room's own noise, and over the echo a voice is always louder than it.
    private static let floorSilenceMin: Float = 1.2
    private static let bargeInFactorMin: Float = 1.1

    /// A 0...1 slider (0.5 = default) as a multiplier: 0.6x at 0, 1x in the middle, 1.6x at 1.
    static func sliderScale(_ value: Double) -> Float {
        let v = Float(min(max(value, 0), 1))
        return v < 0.5 ? 0.6 + 0.8 * v : 1 + 1.2 * (v - 0.5)
    }
    private static let onsetHold = 0.14
    private static let preRollTime = 0.45
    private static let bargeInHold = 0.25
    private static let bargeInMin: Float = 0.12
    private static let bargeInCold: Float = 0.30
    private static let bargeInFactor: Float = 1.6
    private static let bargeInPreRoll = 0.20
    private static let echoHistoryTime = 1.6
    private static let echoLag = 0.35
    private static let echoTail = 0.35
    private static let minVoiced = 0.30
    // The room's own level (a fan, traffic), followed while nobody speaks and no reply plays: it falls fast and rises
    // over about 3 s. Speech must reach floorStart times it and a turn ends below floorSilence times it, so steady
    // noise neither starts turns nor keeps one open. In a quiet room the fixed levels above still apply.
    private static let floorRise = 3.0
    private static let floorStart: Float = 2.5
    private static let floorSilence: Float = 1.6
    private static let floorMax: Float = 0.2

    private let lock = NSLock()
    private var _accepting = false
    private var _echoGuard = false
    private var _level: Float = 0
    private var echoReleasedAt = -10.0
    private var clock = 0.0

    // Audio-thread state, guarded by the lock as well.
    private var inTurn = false
    private var preRoll: [(end: Double, chunk: VibeVoiceChunk)] = []
    private var candidateSince = -1.0
    private var frames = 0
    private var loudFrames = 0
    private var candidateSum: Float = 0
    private var echoHistory: [(at: Double, level: Float)] = []
    private var turnStart = 0.0
    private var lastVoice = 0.0
    private var voiced = 0.0
    private var lastGateLog = 0.0
    private var noiseFloor: Float = 0
    private var _manual = false

    /// Speech started. `lead` is the audio just before it (the first syllable). Audio thread.
    var onSpeechStart: (@Sendable (_ lead: [VibeVoiceChunk]) -> Void)?
    /// Audio of the turn in progress. Audio thread.
    var onChunk: (@Sendable (VibeVoiceChunk) -> Void)?
    /// The turn ended; `keep` is false for a blip too short to be words. Audio thread.
    var onTurnEnd: (@Sendable (_ keep: Bool) -> Void)?

    /// Whether a new turn may start (false while the model works out its reply, or when paused).
    var accepting: Bool {
        get { lock.withLock { _accepting } }
        set { lock.withLock { _accepting = newValue } }
    }

    /// True while the app's own reply plays.
    var echoGuard: Bool {
        get { lock.withLock { _echoGuard } }
        set {
            lock.withLock {
                if _echoGuard && !newValue { echoReleasedAt = clock }
                _echoGuard = newValue
            }
        }
    }

    /// Microphone level, 0...1.
    var level: Float { lock.withLock { _level } }

    /// Hold to talk: turns start and end only through beginManualTurn and endManualTurn, not on the voice or a pause.
    var manual: Bool {
        get { lock.withLock { _manual } }
        set { lock.withLock { _manual = newValue } }
    }

    /// Hold to talk, the orb pressed: a turn starts now.
    func beginManualTurn() {
        lock.lock()
        guard !inTurn else { lock.unlock(); return }
        inTurn = true
        turnStart = clock
        lastVoice = clock
        voiced = 0
        preRoll = []
        candidateSince = -1
        echoHistory = []
        let start = onSpeechStart
        lock.unlock()
        vibeVoiceLog("hold to talk: turn started")
        start?([])
    }

    /// Hold to talk, the orb let go: the turn ends and is kept when it had a voice in it.
    func endManualTurn() {
        lock.lock()
        guard inTurn else { lock.unlock(); return }
        inTurn = false
        _accepting = false
        let keep = voiced >= Self.minVoiced
        let held = clock - turnStart
        let end = onTurnEnd
        lock.unlock()
        vibeVoiceLog(String(format: "hold to talk: turn ended after %.2f s, voiced %.2f s, keep: %d", held, voiced, keep ? 1 : 0))
        end?(keep)
    }

    func reset() {
        lock.withLock {
            inTurn = false
            preRoll = []
            candidateSince = -1
            echoHistory = []
            _level = 0
        }
    }

    func process(_ chunk: VibeVoiceChunk) {
        let samples = chunk.mono
        guard !samples.isEmpty else { return }
        var sum: Float = 0
        for s in samples { sum += s * s }
        let lvl = min(1, sqrt(sum / Float(samples.count)) * 4.8)
        let dt = chunk.duration
        var actions: [() -> Void] = []

        lock.lock()
        clock += dt
        let now = clock
        _level = lvl
        let nf = noiseFilter
        let ib = interruptStrength
        let bargeInHold = Self.bargeInHold * Double(ib)
        if inTurn {
            let chunkSink = onChunk
            actions.append { chunkSink?(chunk) }
            if lvl >= max(Self.silenceLevel * nf, noiseFloor * max(Self.floorSilenceMin, Self.floorSilence * nf)) {
                lastVoice = now
                voiced += dt
            }
            let age = now - turnStart
            if age >= maxTurn || (!_manual && age >= Self.minActive && now - lastVoice >= Self.silenceStop) {
                inTurn = false
                _accepting = false
                let keep = voiced >= Self.minVoiced
                vibeVoiceLog(String(format: "turn ended: voiced %.2f s of %.2f s, keep: %d, floor %.3f", voiced, age, keep ? 1 : 0, noiseFloor))
                let end = onTurnEnd
                actions.append { end?(keep) }
            }
        } else if _accepting && !_manual {
            let guarded = _echoGuard || now - echoReleasedAt < Self.echoTail
            preRoll.append((now, chunk))
            while let first = preRoll.first, now - first.end > Self.preRollTime + bargeInHold + 0.2 { preRoll.removeFirst() }

            if !guarded && candidateSince < 0 {
                let rate = lvl < noiseFloor ? 0.25 : Float(dt / Self.floorRise)
                noiseFloor = min(Self.floorMax, noiseFloor + (lvl - noiseFloor) * rate)
            }
            let threshold: Float
            if guarded {
                // Recent peaks of the echo, leaving out the last moment (which may be the user).
                var ref: Float = -1
                for entry in echoHistory where now - entry.at >= Self.echoLag { ref = max(ref, entry.level) }
                threshold = max(ref < 0 ? Self.bargeInCold * ib
                                        : max(Self.bargeInMin * ib, ref * max(Self.bargeInFactorMin, Self.bargeInFactor * ib)),
                                noiseFloor * Self.floorStart * nf)
            } else {
                threshold = max(Self.speechStart * nf, noiseFloor * Self.floorStart * nf)
            }
            let hold = guarded ? bargeInHold : Self.onsetHold
            if now - lastGateLog >= (guarded ? 0.5 : 2.0) {
                lastGateLog = now
                vibeVoiceLog(String(format: "mic=%.3f threshold=%.3f floor=%.3f guarded=%d", lvl, threshold, noiseFloor, guarded ? 1 : 0))
            }

            if lvl >= threshold && candidateSince < 0 {
                candidateSince = now - dt
                frames = 0
                loudFrames = 0
                candidateSum = 0
            }
            var started = false
            if candidateSince >= 0 {
                frames += 1
                candidateSum += lvl
                if lvl >= threshold { loudFrames += 1 }
                // Speech dips between syllables; a mostly-loud stretch counts. Its average must
                // reach the threshold too, so a few spikes of leftover echo don't count as a voice.
                if lvl < threshold && frames - loudFrames > max(1, Int(Double(frames) * 0.3)) {
                    candidateSince = -1
                } else if now - candidateSince >= hold && candidateSum / Float(frames) < threshold {
                    candidateSince = -1
                } else if now - candidateSince >= hold {
                    started = true
                    inTurn = true
                    turnStart = candidateSince
                    lastVoice = now
                    voiced = now - candidateSince
                    let leadTime = guarded ? Self.bargeInPreRoll : Self.preRollTime
                    let from = candidateSince - leadTime
                    let lead = preRoll.filter { $0.end > from }.map { $0.chunk }
                    preRoll = []
                    echoHistory = []
                    candidateSince = -1
                    vibeVoiceLog(String(format: "speech started (guarded: %d, average %.3f, threshold %.3f)",
                                        guarded ? 1 : 0, candidateSum / Float(max(1, frames)), threshold))
                    let start = onSpeechStart
                    actions.append { start?(lead) }
                }
            }
            if !started {
                if guarded {
                    echoHistory.append((now, lvl))
                    while let first = echoHistory.first, now - first.at > Self.echoHistoryTime { echoHistory.removeFirst() }
                } else if !echoHistory.isEmpty {
                    echoHistory = []
                }
            }
        } else {
            preRoll = []
            candidateSince = -1
            echoHistory = []
        }
        lock.unlock()
        actions.forEach { $0() }
    }
}

/// Apple's on-device speech recognizer for one hands-free turn at a time. Thread-safe.
final class VibeVoiceSpeechFeed: @unchecked Sendable {
    private let lock = NSLock()
    private let recognizer = SFSpeechRecognizer()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var text = ""
    private var finished = false
    private var waiter: CheckedContinuation<String, Never>?
    var onText: (@Sendable (String) -> Void)?

    func begin() {
        lock.lock()
        task?.cancel()
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        if recognizer?.supportsOnDeviceRecognition == true {
            request.requiresOnDeviceRecognition = true
        }
        self.request = request
        text = ""
        finished = false
        lock.unlock()
        let task = recognizer?.recognitionTask(with: request) { [weak self] result, error in
            self?.handle(result: result, error: error)
        }
        lock.withLock { self.task = task }
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        lock.withLock { request?.append(buffer) }
    }

    private func handle(result: SFSpeechRecognitionResult?, error: Error?) {
        lock.lock()
        if let result {
            text = result.bestTranscription.formattedString
            if result.isFinal { finished = true }
        }
        if error != nil { finished = true }
        let current = text
        let done = finished ? waiter : nil
        if done != nil { waiter = nil }
        lock.unlock()
        onText?(current)
        done?.resume(returning: current)
    }

    /// Ends the audio and returns the final transcript (at most two seconds later).
    func finish() async -> String {
        await withCheckedContinuation { continuation in
            lock.lock()
            if finished {
                let current = text
                lock.unlock()
                continuation.resume(returning: current)
                return
            }
            waiter = continuation
            request?.endAudio()
            lock.unlock()
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [weak self] in self?.timeOut() }
        }
    }

    private func timeOut() {
        lock.lock()
        let pending = waiter
        waiter = nil
        finished = true
        let current = text
        task?.cancel()
        lock.unlock()
        pending?.resume(returning: current)
    }

    func cancel() {
        lock.lock()
        task?.cancel()
        task = nil
        request = nil
        text = ""
        let pending = waiter
        waiter = nil
        lock.unlock()
        pending?.resume(returning: "")
    }
}

/// Collects a hands-free turn's audio for models that hear speech themselves. Thread-safe.
final class VibeVoiceSampleSink: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private var _modelAudio = false

    var modelAudio: Bool {
        get { lock.withLock { _modelAudio } }
        set { lock.withLock { _modelAudio = newValue } }
    }

    func begin() { lock.withLock { samples.removeAll(keepingCapacity: true) } }
    func add(_ chunk: [Float]) { lock.withLock { samples.append(contentsOf: chunk) } }
    func take() -> [Float] { lock.withLock { defer { samples = [] }; return samples } }
}

/// VibeVoice's always-on microphone: one audio engine with the system's voice processing (echo
/// cancellation), turn detection, and the user's words as text (Apple speech) or audio (models that hear).
@available(iOS 17.0, *)
/// Hands an audio engine across threads (it is only touched by one thread at a time).
final class VibeVoiceEngineBox: @unchecked Sendable {
    let engine: AVAudioEngine
    init(engine: AVAudioEngine) { self.engine = engine }
}

@MainActor
final class VibeVoiceListener: ObservableObject {
    enum Turn {
        case text(String)
        case audio(URL)
    }

    @Published private(set) var isRunning = false
    @Published private(set) var isUserSpeaking = false
    @Published private(set) var transcript = ""

    var onSpeechStarted: (() -> Void)?
    var onTurn: ((Turn) -> Void)?

    private let detector = VibeVoiceTurnDetector()
    private let feed = VibeVoiceSpeechFeed()
    private let sink = VibeVoiceSampleSink()
    private var engine: AVAudioEngine?
    private var configObserver: NSObjectProtocol?
    private var wantsSpeech = false
    private var wantsEchoGuard = false

    var level: Float { detector.level }

    /// The longest turn in seconds (29.5 unless an LFM3 speech model's context allows more).
    var maxTurnSeconds: Double {
        get { detector.maxTurn }
        set { detector.maxTurn = newValue }
    }

    /// The noise filter and interrupt strength sliders, 0...1 (0.5 = the built-in levels).
    func setSensitivity(noiseFilter: Double, interruptStrength: Double) {
        detector.noiseFilter = VibeVoiceTurnDetector.sliderScale(noiseFilter)
        detector.interruptStrength = VibeVoiceTurnDetector.sliderScale(interruptStrength)
    }

    init() {
        let feed = feed
        let sink = sink
        detector.onSpeechStart = { [weak self] lead in
            if sink.modelAudio {
                sink.begin()
                lead.forEach { sink.add($0.samples16k) }
            } else {
                feed.begin()
                lead.forEach { feed.append($0.buffer) }
            }
            Task { @MainActor in self?.speechStarted() }
        }
        detector.onChunk = { chunk in
            if sink.modelAudio { sink.add(chunk.samples16k) } else { feed.append(chunk.buffer) }
        }
        detector.onTurnEnd = { [weak self] keep in
            Task { @MainActor in await self?.turnEnded(keep: keep) }
        }
        feed.onText = { [weak self] text in
            Task { @MainActor in
                guard let self, self.isUserSpeaking else { return }
                self.transcript = text
            }
        }
    }

    /// Hold to talk: a turn runs only between holdBegan and holdEnded.
    var holdToTalk: Bool {
        get { detector.manual }
        set { detector.manual = newValue }
    }

    func holdBegan() { detector.beginManualTurn() }

    func holdEnded() { detector.endManualTurn() }

    /// Whether a new turn may start, and whether the app's reply is playing (barge-in needs more).
    func setMode(accepting: Bool, echoGuard: Bool) {
        wantsSpeech = accepting
        wantsEchoGuard = echoGuard
        detector.echoGuard = echoGuard
        if !isUserSpeaking { detector.accepting = accepting }
    }

    /// Opens the microphone. `modelAudio`: the turn is delivered as audio instead of text.
    func start(modelAudio: Bool) async -> Bool {
        if isRunning && sink.modelAudio == modelAudio { return true }
        stop()
        sink.modelAudio = modelAudio
        guard await AVAudioApplication.requestRecordPermission() else { return false }
        if !modelAudio {
            guard await Self.speechAuthorization() == .authorized else { return false }
        }
        // Setting up the audio session and the engine takes a moment: do it off the main thread so
        // the screen doesn't stall when the conversation starts.
        let sink = sink
        let detector = detector
        let box: VibeVoiceEngineBox
        do {
            box = try await Task.detached(priority: .userInitiated) {
                try Self.makeEngine(sink: sink, detector: detector)
            }.value
        } catch {
            vibeVoiceLog("microphone failed to start: \(error.localizedDescription)")
            return false
        }
        let engine = box.engine
        self.engine = engine
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in
            Task { @MainActor in self?.resumeAfterConfigurationChange() }
        }
        isRunning = true
        detector.echoGuard = wantsEchoGuard
        detector.accepting = wantsSpeech
        return true
    }

    func stop() {
        if let configObserver { NotificationCenter.default.removeObserver(configObserver) }
        configObserver = nil
        if let engine {
            // Stopping also takes a moment; keep it off the main thread.
            let box = VibeVoiceEngineBox(engine: engine)
            Task.detached(priority: .userInitiated) {
                box.engine.inputNode.removeTap(onBus: 0)
                box.engine.stop()
            }
        }
        engine = nil
        detector.accepting = false
        detector.reset()
        feed.cancel()
        _ = sink.take()
        isRunning = false
        isUserSpeaking = false
        transcript = ""
    }

    private nonisolated static func makeEngine(sink: VibeVoiceSampleSink,
                                               detector: VibeVoiceTurnDetector) throws -> VibeVoiceEngineBox {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothHFP])
        try session.setActive(true)

        let engine = AVAudioEngine()
        let input = engine.inputNode
        // The system's voice processing removes our own reply from the microphone as far as it can,
        // so the mic and the speaker work at the same time.
        do {
            try input.setVoiceProcessingEnabled(true)
            input.voiceProcessingOtherAudioDuckingConfiguration = .init(enableAdvancedDucking: false, duckingLevel: .min)
        } catch {
            vibeVoiceLog("voice processing unavailable: \(error.localizedDescription)")
        }

        let format = input.outputFormat(forBus: 0)
        let audio = AVAudioSession.sharedInstance()
        vibeVoiceLog("microphone format: \(format), audio \(audio.category.rawValue) \(audio.mode.rawValue), in \(audio.currentRoute.inputs.map { "\($0.portType.rawValue) \($0.selectedDataSource?.dataSourceName ?? "-")" })")
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw NSError(domain: "VibeVoice", code: -2, userInfo: [NSLocalizedDescriptionKey: "Microphone format \(format.sampleRate) Hz"])
        }
        installTap(on: input, format: format, sink: sink, detector: detector)
        engine.prepare()
        try engine.start()
        return VibeVoiceEngineBox(engine: engine)
    }

    // The system calls these back on its own threads, so they must not be main-actor code
    // (Swift checks that at run time and stops the app).
    private nonisolated static func speechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
        }
    }

    private nonisolated static func installTap(on input: AVAudioInputNode, format: AVAudioFormat,
                                               sink: VibeVoiceSampleSink, detector: VibeVoiceTurnDetector) {
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            guard let chunk = VibeVoiceChunk(copying: buffer, want16k: sink.modelAudio) else { return }
            detector.process(chunk)
        }
    }

    /// The system stops the engine when the audio setup changes: right after voice processing
    /// comes on, and when the route changes (headphones, Bluetooth). Start the same engine again
    /// with the new microphone format. A new engine would switch voice processing on again,
    /// which changes the setup again, and the mic would never stay on.
    private func resumeAfterConfigurationChange() {
        guard isRunning, let engine else { return }
        let input = engine.inputNode
        input.removeTap(onBus: 0)
        let format = input.outputFormat(forBus: 0)
        vibeVoiceLog("audio setup changed, microphone format now \(format), engine running: \(engine.isRunning)")
        guard format.sampleRate > 0, format.channelCount > 0 else { return }
        Self.installTap(on: input, format: format, sink: sink, detector: detector)
        engine.prepare()
        do {
            try engine.start()
        } catch {
            vibeVoiceLog("microphone failed to restart: \(error.localizedDescription)")
            stop()
        }
    }

    private func speechStarted() {
        isUserSpeaking = true
        transcript = ""
        onSpeechStarted?()
    }

    private func turnEnded(keep: Bool) async {
        guard isRunning else { return }
        isUserSpeaking = false
        guard keep else {
            feed.cancel()
            _ = sink.take()
            transcript = ""
            detector.accepting = wantsSpeech
            return
        }
        if sink.modelAudio {
            let samples = sink.take()
            let url = persistentAudioStorageDirectory()
                .appendingPathComponent("vibevoice_audio_\(UUID().uuidString)")
                .appendingPathExtension("wav")
            do {
                try Self.float32Wav(samples).write(to: url)
                onTurn?(.audio(url))
            } catch {
                vibeVoiceLog("could not save the turn: \(error.localizedDescription)")
                detector.accepting = wantsSpeech
            }
        } else {
            let text = await feed.finish().trimmingCharacters(in: .whitespacesAndNewlines)
            transcript = ""
            if text.isEmpty {
                vibeVoiceLog("turn ended with nothing recognised")
                detector.accepting = wantsSpeech
            } else {
                onTurn?(.text(text))
            }
        }
    }

    /// 16 kHz mono 32-bit float WAV, the format the audio-capable models read.
    nonisolated static func float32Wav(_ samples: [Float]) -> Data {
        var data = Data()
        func put32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        func put16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        let bytes = UInt32(samples.count * 4)
        data.append(contentsOf: Array("RIFF".utf8)); put32(36 + bytes)
        data.append(contentsOf: Array("WAVE".utf8))
        data.append(contentsOf: Array("fmt ".utf8)); put32(16); put16(3); put16(1)
        put32(16_000); put32(16_000 * 4); put16(4); put16(32)
        data.append(contentsOf: Array("data".utf8)); put32(bytes)
        samples.withUnsafeBufferPointer { data.append(UnsafeBufferPointer(start: UnsafeRawPointer($0.baseAddress!).assumingMemoryBound(to: UInt8.self), count: samples.count * 4)) }
        return data
    }
}

/// Frame-by-frame animation values for the orb. Phases are integrated so speed changes never jump.
private final class VibeVoiceOrbAnimator {
    private(set) var time = 0.0
    private(set) var flow = 0.0
    private(set) var swirl = 0.0
    private(set) var energy = 0.0
    private(set) var weights: [Double] = [1, 0, 0, 0, 0]
    private var last = 0.0

    // Order: idle, listening, thinking, speaking, paused. Deep, mid, light, highlight.
    private static let palettes: [[(Double, Double, Double)]] = [
        [(0x0B, 0x2A, 0x6F), (0x2F, 0x7B, 0xF6), (0x62, 0xCF, 0xFF), (0xF6, 0xEB, 0xDD)],
        [(0x07, 0x40, 0x8F), (0x1C, 0x8D, 0xFF), (0x63, 0xED, 0xFF), (0xE6, 0xFF, 0xFC)],
        [(0x22, 0x18, 0x6E), (0x66, 0x56, 0xF5), (0x47, 0xB3, 0xFF), (0xF1, 0xE8, 0xFF)],
        [(0x0D, 0x3A, 0x8A), (0x3F, 0x8C, 0xFF), (0x94, 0xD9, 0xFF), (0xFF, 0xE4, 0xC2)],
        [(0x26, 0x31, 0x40), (0x55, 0x66, 0x7C), (0x88, 0x96, 0xAA), (0xC6, 0xCF, 0xDA)],
    ].map { $0.map { ($0.0 / 255, $0.1 / 255, $0.2 / 255) } }

    func step(now: Double, state: VoiceOrbState, level: Float) {
        let dt = last == 0 ? 1.0 / 60 : min(0.1, max(0, now - last))
        last = now
        time += dt
        if time > 3600 { time -= 3600 }

        let target: Double
        switch state {
        case .listening, .speaking:
            if level < 0 {
                let s = 0.5 + 0.5 * sin(time * 7.3) * sin(time * 2.9 + 1.1)
                target = 0.25 + 0.45 * s * s
            } else {
                target = pow(min(1, max(0, Double(level) * 1.9)), 0.8)
            }
        case .thinking:
            target = 0.18 + 0.06 * sin(time * 2.1)
        default:
            target = 0
        }
        let tau = target > energy ? 0.07 : 0.28
        energy += (target - energy) * (1 - exp(-dt / tau))

        let k = 1 - exp(-dt / 0.15)
        var sum = 0.0
        for i in weights.indices {
            weights[i] += ((i == state.rawValue ? 1 : 0) - weights[i]) * k
            sum += weights[i]
        }
        if sum > 0 { weights = weights.map { $0 / sum } }

        let w = weights
        let speed = 0.22 * w[0] + 0.42 * w[1] + 0.55 * w[2] + 0.5 * w[3] + 0.08 * w[4] + energy * 0.9
        flow = (flow + dt * speed).truncatingRemainder(dividingBy: 1000)
        let spin = 0.05 * w[0] + 0.08 * w[1] + 0.9 * w[2] + 0.12 * w[3]
        swirl = (swirl + dt * spin).truncatingRemainder(dividingBy: 2 * .pi)
    }

    /// The four palette colours (deep, mid, light, highlight) blended across the states.
    func paletteRGB() -> [(Double, Double, Double)] {
        (0..<4).map { c in
            var r = 0.0, g = 0.0, b = 0.0
            for s in 0..<5 {
                let col = Self.palettes[s][c]
                r += col.0 * weights[s]; g += col.1 * weights[s]; b += col.2 * weights[s]
            }
            return (r, g, b)
        }
    }
}

/// VibeVoice's orb: one seamless sphere of slowly flowing colour that swells with the voice.
/// Drawn by the same shader as Android's (VibeVoiceOrb.metal), on the GPU, every display frame.
@available(iOS 17.0, *)
struct VibeVoiceOrb: View {
    let state: VoiceOrbState
    let level: () -> Float
    @State private var animator = VibeVoiceOrbAnimator()

    var body: some View {
        // 30 frames a second: the orb shares the GPU with the model, and a 120 Hz redraw takes time from its speech.
        TimelineView(.animation(minimumInterval: 1.0 / 30)) { context in
            let _ = animator.step(now: context.date.timeIntervalSinceReferenceDate, state: state, level: level())
            let pal = animator.paletteRGB().map { Shader.Argument.float4(Float($0.0), Float($0.1), Float($0.2), 1) }
            GeometryReader { geo in
                Rectangle().fill(ShaderLibrary.vibeVoiceOrb(
                    .float2(geo.size),
                    .float(Float(animator.time)),
                    .float(Float(animator.flow)),
                    .float(Float(animator.swirl)),
                    .float(Float(animator.energy)),
                    .float(Float(animator.weights[VoiceOrbState.paused.rawValue])),
                    pal[0], pal[1], pal[2], pal[3]
                ))
            }
        }
    }
}

extension View {
    /// Liquid Glass circle on iOS 26 and later, material before.
    @ViewBuilder
    func vibeVoiceGlassCircle() -> some View {
        if #available(iOS 26.0, *) {
            glassEffect(.regular.interactive(), in: Circle())
        } else {
            background(.ultraThinMaterial, in: Circle())
        }
    }

    /// Liquid Glass card on iOS 26 and later, material before.
    @ViewBuilder
    func vibeVoiceGlassCard(cornerRadius: CGFloat) -> some View {
        if #available(iOS 26.0, *) {
            glassEffect(.regular, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        } else {
            background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        }
    }
}

enum VibeVoiceState: Equatable {
    case idle, listening, responding, speaking
}

private struct ViewHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

@available(iOS 17.0, *)
private struct IOS17VibeVoiceScreen: View {
    @EnvironmentObject var settings: AppSettings
    @ObservedObject private var llm = LLMBackend.shared
    @ObservedObject private var ttsManager = OnDeviceTtsManager.shared
    @AppStorage("feature_vibevoice_model_name") private var selectedModelName: String = ""
    @State private var maxTokens: Double = 4096

    private func loadVibeVoiceContextWindow(for modelName: String) -> Double {
        let key = "feature_vibevoice_max_tokens_\(modelName)"
        let val = UserDefaults.standard.double(forKey: key)
        if val > 0 {
            return val
        }
        if let model = selectedFeatureModel(named: modelName) {
            let cap = contextLimitForFeatureModel(model)
            return Double(min(4096, cap))
        }
        return 4096
    }

    private func saveVibeVoiceContextWindow(value: Double, for modelName: String) {
        let key = "feature_vibevoice_max_tokens_\(modelName)"
        UserDefaults.standard.set(value, forKey: key)
    }
    @AppStorage("feature_vibevoice_enable_model_audio") private var enableModelAudio: Bool = true
    /// Live conversation: the microphone stays on while the reply plays, so talking over it interrupts it.
    /// Off: the microphone closes while the model answers and opens again after the reply.
    @AppStorage("feature_vibevoice_live_conversation") private var liveConversation: Bool = false
    /// Hold to talk: the microphone takes a turn only while the orb is held.
    @AppStorage("feature_vibevoice_hold_to_talk") private var holdToTalk: Bool = false
    /// Noise filter and interrupt strength sliders, 0...1 (0.5 = the built-in levels).
    @AppStorage("feature_vibevoice_noise_filter") private var noiseFilter: Double = 0.5
    @AppStorage("feature_vibevoice_interrupt_strength") private var interruptStrength: Double = 0.5
    /// Where LFM3 Audio / Omni's speech projector runs, as Live Camera's Audio Backend; saved for VibeVoice on its own.
    @AppStorage("feature_vibevoice_audio_backend") private var audioBackend: String = "cpu"
    @State private var isHolding = false
    @Environment(\.scenePhase) private var scenePhase
    @State private var voiceState: VibeVoiceState = .idle
    @State private var isChatActive = false
    @State private var latestReply = ""
    @State private var isLoading = false
    @State private var errorMessage: String?
    @State private var showSettings = false
    @State private var generationTask: Task<Void, Never>?
    @State private var conversationHistory: [(role: String, content: String)] = []
    @StateObject private var listener = VibeVoiceListener()
    /// The voice of a model that speaks for itself (LFM3 Audio / Omni).
    @StateObject private var speechPlayer = ModelSpeechPlayer()
    /// What the user said last, written down by a model that hears and speaks itself.
    @State private var lastHeard: String?
    /// Hands-free listening paused by the user (a reply already playing finishes).
    @State private var isPaused = false
    @State private var isStartingListener = false
    @State private var replyContentHeight: CGFloat = 0
    @State private var ttsReadCursor = 0
    /// Screenshot automation (Debug only): the scripted user turn, once submitted.
    @State private var screenshotUserTurn: String?

    private let ttsKey = "vibevoice-reply"

    let onNavigateBack: () -> Void

    private var isCurrentModelLoaded: Bool {
        #if DEBUG
        // Screenshot automation: an injected turn stands in for the model, which is never loaded.
        if ScreenshotHooks.injectedVibeVoiceTurns != nil { return true }
        #endif
        return llm.isLoaded && llm.currentlyLoadedModel == selectedModelName
    }

    /// The selected model hears and speaks itself (LFM3 Audio / Omni): the turn's audio goes straight to it and its
    /// own speech plays, with no Apple Speech recognizer or TTS voice.
    private var useModelSpeech: Bool {
        selectedFeatureModel(named: selectedModelName)?.isLfm3Speech == true
    }

    /// The reply is being heard (TTS voice or the model's own speech).
    private var replyIsSpeaking: Bool {
        ttsManager.isSpeaking(key: ttsKey) || speechPlayer.isSpeaking
    }

    static let speechSystemPrompt =
        "You are VibeVoice, a friendly voice assistant in a spoken conversation. Answer naturally and briefly, "
        + "the way people talk, and give more detail only when asked. Respond with interleaved text and audio."

    private var useModelAudioInput: Bool {
        guard enableModelAudio else { return false }
        guard let model = selectedFeatureModel(named: selectedModelName) else { return false }
        return model.isGemma4LiteRTLM
    }

    var body: some View {
        Group {
            if !isCurrentModelLoaded {
                modelNotLoadedView
            } else {
                chatView
            }
        }
        .navigationTitle(settings.localized("feature_vibevoice"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    stopAll()
                    llm.unloadModel()
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
                .accessibilityIdentifier("nav_back_button")
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: {
                    Image(systemName: "slider.horizontal.3")
                }
                .accessibilityIdentifier("feature_settings_button")
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: .constant(false),
                enableVision: .constant(false),
                enableAudio: $enableModelAudio,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: false,
                visionToggleTitleKey: "scam_detector_enable_vision",
                audioToggleTitleKey: nil,
                visionAvailableCheck: nil,
                writingMode: nil,
                modelFilter: { isNonTranslatorFeatureModel($0) && speechModelHasProjector($0) },
                onLoad: { await ensureModelLoaded(force: false) },
                onUnload: { llm.unloadModel() },
                showsThinkingToggle: false,
                extraModelConfigsContent: AnyView(liveConversationSetting),
                settingsScope: ModelSettingsScope.vibeVoice
            )
            .environmentObject(settings)
        }
        .onAppear {
            ttsManager.keepsRecordingSession = liveConversation
            listener.onSpeechStarted = { handleSpeechStarted() }
            listener.onTurn = { turn in
                Task { @MainActor in
                    guard isChatActive else { return }
                    switch turn {
                    case .text(let text): await handleTranscript(text)
                    case .audio(let url):
                        if useModelSpeech { await handleSpeechTurn(url) } else { await handleAudioTranscript(url) }
                    }
                }
            }
            Task {
                let available = downloadableFeatureModels().filter { isNonTranslatorFeatureModel($0) && speechModelHasProjector($0) }
                // Preserve a valid last-used LLM, but clear any stale selection
                // left by older builds that exposed dedicated media models here.
                if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                    selectedModelName = available.first?.name ?? ""
                }
                maxTokens = loadVibeVoiceContextWindow(for: selectedModelName)
            }
        }
        .onChange(of: selectedModelName) { _, newModelName in
            maxTokens = loadVibeVoiceContextWindow(for: newModelName)
        }
        .onChange(of: audioBackend) { _, _ in
            // The projector moves only on a load: unload, as Live Camera does, so the next load uses the new choice.
            if isCurrentModelLoaded {
                stopAll()
                llm.unloadModel()
            }
        }
        .onChange(of: maxTokens) { _, newValue in
            saveVibeVoiceContextWindow(value: newValue, for: selectedModelName)
        }
        .onDisappear {
            stopAll()
            generationTask?.cancel()
            generationTask = nil
            ttsManager.keepsRecordingSession = false
            llm.unloadModel()
        }
        #if DEBUG
        .onChange(of: settings.selectedLanguage) { _, language in
            // Screenshot automation: the injected question and reply follow the app language.
            guard screenshotUserTurn != nil, let injected = ScreenshotHooks.injectedVibeVoiceTurn(for: language) else { return }
            screenshotUserTurn = injected.heard
            if !latestReply.isEmpty { latestReply = injected.reply }
        }
        #endif
        .onChange(of: voiceState) { _, _ in syncListener() }
        .onChange(of: liveConversation) { _, live in
            ttsManager.keepsRecordingSession = live
            syncListener()
        }
        .onChange(of: noiseFilter) { _, _ in listener.setSensitivity(noiseFilter: noiseFilter, interruptStrength: interruptStrength) }
        .onChange(of: interruptStrength) { _, _ in listener.setSensitivity(noiseFilter: noiseFilter, interruptStrength: interruptStrength) }
        .onChange(of: scenePhase) { _, phase in
            // Leaving the app (or locking the phone) pauses the conversation: the microphone closes
            // and the reply stops. Tapping the orb carries on.
            guard phase == .background, isChatActive else { return }
            interruptReply()
            isPaused = true
            voiceState = .listening
        }
        .onChange(of: isPaused) { _, _ in syncListener() }
        .onChange(of: isChatActive) { _, _ in syncListener() }
        .onChange(of: isCurrentModelLoaded) { _, _ in syncListener() }
        .onChange(of: ttsManager.isSpeaking) { oldValue, newValue in
            replySpeakingChanged(oldValue, newValue)
        }
        .onChange(of: speechPlayer.isSpeaking) { oldValue, newValue in
            replySpeakingChanged(oldValue, newValue)
        }
    }

    private func replySpeakingChanged(_ oldValue: Bool, _ newValue: Bool) {
        vibeVoiceLog("reply speaking: \(oldValue) -> \(newValue), current voiceState: \(voiceState)")
        guard isChatActive else { return }
        if !oldValue && newValue {
            if voiceState == .responding || voiceState == .idle || voiceState == .listening {
                voiceState = .speaking
            }
        } else if oldValue && !newValue && voiceState == .speaking {
            // The reply finished: straight back to listening (the listener ignores the room's echo tail).
            Task { @MainActor in await startListeningCycle() }
        }
        syncListener()
    }

    // MARK: - Model Not Loaded

    @ViewBuilder
    private var modelNotLoadedView: some View {
        VStack(spacing: 12) {
            Image(systemName: "waveform.circle")
                .font(.system(size: 48, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(settings.localized("scam_detector_load_model"))
                .font(.title3.weight(.bold))
            Text(settings.localized("scam_detector_load_model_desc"))
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .padding(.horizontal)
            Button {
                showSettings = true
            } label: {
                HStack {
                    Spacer()
                    Text(settings.localized("feature_settings_title"))
                    Spacer()
                }
                .frame(height: 50)
                .contentShape(Rectangle())
            }
            .frame(maxWidth: 260)
            .liquidGlassPrimaryButton(cornerRadius: 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Chat View

    private var orbState: VoiceOrbState {
        guard isChatActive else { return .idle }
        switch voiceState {
        case .speaking: return .speaking
        case .responding: return .thinking
        case .listening, .idle: return isPaused ? .paused : (voiceState == .idle && !listener.isRunning ? .idle : .listening)
        }
    }

    @ViewBuilder
    private var chatView: some View {
        VStack(spacing: 0) {
            Spacer()

            VibeVoiceOrb(state: orbState) {
                switch orbState {
                case .listening: return listener.level
                case .speaking: return useModelSpeech ? speechPlayer.level() : max(0.12, OnDeviceTtsManager.wordPulse.envelope())
                default: return 0
                }
            }
            .frame(width: 300, height: 300)
            .contentShape(Circle())
            .modifier(VoiceOrbPress(holdToTalk: holdToTalk, onTap: handleGlobeTap, onHold: handleHold))
            .accessibilityElement()
            .accessibilityAddTraits(.isButton)
            .accessibilityLabel(statusText)
            .accessibilityIdentifier("vibevoice_globe")
            .automationValue(isChatActive ? (isPaused && (voiceState == .listening || voiceState == .idle) ? "paused" : "\(voiceState)") : "inactive")

            // Status text
            Text(statusText)
                .font(.headline)
                .foregroundStyle(.white.opacity(0.85))
                .multilineTextAlignment(.center)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .padding(.top, 4)
                .contentTransition(.opacity)
                .animation(.easeInOut(duration: 0.25), value: statusText)

            // Everything below the orb lives in a fixed-height area, so nothing that appears or
            // disappears (hint, transcript, reply) moves the orb.
            VStack(spacing: 0) {
            if orbState == .speaking && liveConversation {
                Text(settings.localized("vibevoice_interrupt_hint"))
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.5))
                    .multilineTextAlignment(.center)
                    .padding(.top, 4)
                    .transition(.opacity)
            }

            if let heard = screenshotUserTurn ?? (listener.isUserSpeaking ? nil : lastHeard) {
                Text(heard)
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.55))
                    .lineLimit(2)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 32)
                    .padding(.top, 8)
                    .accessibilityIdentifier("vibevoice_transcript")
            }

            // Live partial transcript while the user talks
            if !listener.transcript.isEmpty && listener.isUserSpeaking {
                Text(listener.transcript)
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.55))
                    .lineLimit(2)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 32)
                    .padding(.top, 8)
                    .transition(.opacity)
                    .animation(.easeInOut(duration: 0.2), value: listener.transcript)
            }

            // Latest AI reply card
            if !latestReply.isEmpty {
                ScrollViewReader { proxy in
                    ScrollView {
                        Text(latestReply)
                            .font(.body)
                            .foregroundStyle(.white)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                GeometryReader { geo in
                                    Color.clear
                                        .preference(key: ViewHeightKey.self, value: geo.size.height)
                                }
                            )
                            .id("bottom")
                    }
                    .onPreferenceChange(ViewHeightKey.self) { height in
                        replyContentHeight = height
                    }
                    .onChange(of: latestReply) { _, _ in
                        withAnimation {
                            proxy.scrollTo("bottom", anchor: .bottom)
                        }
                    }
                    .frame(height: min(replyContentHeight, 220))
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("vibevoice_reply")
                    .padding(16)
                    .vibeVoiceGlassCard(cornerRadius: 22)
                    .padding(.horizontal, 24)
                    .padding(.top, 20)
                    .transition(.opacity)
                }
            }
            }
            .frame(height: 320, alignment: .top)
            .animation(.easeInOut(duration: 0.25), value: orbState)
            .animation(.easeInOut(duration: 0.25), value: latestReply.isEmpty)

            Spacer(minLength: 0)

            // Hands-free controls: mute the microphone, or end the conversation. They always keep
            // their space and only fade, so starting a conversation doesn't shift the screen.
            HStack(spacing: 32) {
                    Button {
                        isPaused.toggle()
                    } label: {
                        Image(systemName: isPaused ? "mic.fill" : "mic.slash.fill")
                            .font(.system(size: 22, weight: .semibold))
                            .foregroundStyle(.white)
                            .frame(width: 64, height: 64)
                            .contentShape(Circle())
                    }
                    .buttonStyle(.plain)
                    .vibeVoiceGlassCircle()
                    .accessibilityLabel(settings.localized(isPaused ? "vibevoice_resume_mic" : "vibevoice_pause_mic"))
                    .accessibilityIdentifier("vibevoice_pause")

                    Button {
                        isChatActive = false
                        stopAll()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 22, weight: .semibold))
                            .foregroundStyle(.white)
                            .frame(width: 64, height: 64)
                            .background(Circle().fill(Color.red.opacity(0.55)))
                            .contentShape(Circle())
                    }
                    .buttonStyle(.plain)
                    .vibeVoiceGlassCircle()
                    .accessibilityLabel(settings.localized("vibevoice_end"))
                    .accessibilityIdentifier("vibevoice_end")
                }
                .padding(.bottom, 12)
                .opacity(isChatActive ? 1 : 0)
                .allowsHitTesting(isChatActive)
                .accessibilityHidden(!isChatActive)
                .animation(.easeInOut(duration: 0.3), value: isChatActive)
        }
        .padding(.bottom, 20)
    }

    private var liveConversationSetting: some View {
        VStack(alignment: .leading, spacing: 16) {
            if useModelSpeech {
                AudioBackendSetting(selection: $audioBackend, identifier: "vibevoice_audio_backend")
                    .environmentObject(settings)
            }
            VoiceModeSetting(live: $liveConversation, hold: $holdToTalk, identifier: "vibevoice_mode")
                .environmentObject(settings)
            VoiceSensitivitySetting(noiseFilter: $noiseFilter, interruptStrength: $interruptStrength,
                                    live: liveConversation, hold: holdToTalk, identifier: "vibevoice")
                .environmentObject(settings)
        }
    }

    // MARK: - Computed

    private var statusText: String {
        if holdToTalk && !isHolding && (!isChatActive || voiceState == .listening || voiceState == .idle) {
            return settings.localized("vibevoice_hold_to_talk")
        }
        if !isChatActive { return settings.localized("vibevoice_tap_to_start") }
        switch voiceState {
        case .listening: return settings.localized(isPaused ? "vibevoice_paused" : "vibevoice_listening")
        case .responding: return settings.localized("vibevoice_responding")
        case .speaking: return settings.localized("vibevoice_speaking")
        case .idle: return settings.localized(isPaused ? "vibevoice_paused" : (listener.isRunning ? "vibevoice_listening" : "vibevoice_tap_to_start"))
        }
    }

    // MARK: - Actions

    private func handleGlobeTap() {
        if !isChatActive {
            isPaused = false
            isChatActive = true
            Task { @MainActor in
                await startListeningCycle()
            }
        } else if voiceState == .speaking || voiceState == .responding {
            interruptReply()
            voiceState = .listening
        } else {
            isPaused.toggle()
            if !isPaused { voiceState = .listening }
        }
    }

    /// Hold to talk: pressing stops the reply and starts a turn; letting go sends it.
    private func handleHold(_ pressing: Bool) {
        if !pressing {
            isHolding = false
            listener.holdEnded()
            return
        }
        isHolding = true
        isPaused = false
        if voiceState == .speaking || voiceState == .responding || replyIsSpeaking { interruptReply() }
        voiceState = .listening
        if !isChatActive {
            isChatActive = true
            Task { @MainActor in await startListeningCycle() }
        } else {
            syncListener()
        }
        beginHeldTurn()
    }

    /// The turn starts once the microphone runs (starting it resets the turn detector), if the orb is still held.
    private func beginHeldTurn() {
        Task { @MainActor in
            while isHolding && !listener.isRunning { try? await Task.sleep(nanoseconds: 50_000_000) }
            if isHolding { listener.holdBegan() }
        }
    }

    /// The user started talking. Over the reply, that interrupts it (barge-in).
    private func handleSpeechStarted() {
        guard isChatActive else { return }
        if voiceState == .speaking || voiceState == .responding || replyIsSpeaking {
            vibeVoiceLog("barge-in: the user spoke over the reply")
            interruptReply()
        }
        voiceState = .listening
    }

    /// Stops the reply (voice and generation); what was already said stays in the conversation.
    private func interruptReply() {
        if let task = generationTask {
            // Keep the part of the reply that was already generated, in order, before the next turn.
            let said = getDisplayContentWithoutThinking(latestReply).trimmingCharacters(in: .whitespacesAndNewlines)
            if isChatActive && !said.isEmpty && !contentHasThinkingMarkers(said) {
                conversationHistory.append((role: "assistant", content: said))
            }
            task.cancel()
            vibeVoiceLog("reply interrupted while generating; kept \(said.count) characters")
        }
        generationTask = nil
        ttsManager.stop()
        speechPlayer.stop()
        ttsReadCursor = 0
    }

    /// Opens or closes the microphone and tells it whether a turn may start now.
    private func syncListener() {
        var scripted = false
        #if DEBUG
        scripted = ScreenshotHooks.vibeVoiceTranscript != nil || ScreenshotHooks.injectedVibeVoiceTurns != nil
        #endif
        guard isChatActive, !isPaused, isCurrentModelLoaded, !scripted else {
            listener.stop()
            return
        }
        let speaking = voiceState == .speaking || replyIsSpeaking
        listener.holdToTalk = holdToTalk
        listener.setSensitivity(noiseFilter: noiseFilter, interruptStrength: interruptStrength)
        if !liveConversation && !holdToTalk && (speaking || voiceState == .responding) {
            // Not live: the microphone is off while the model answers, like a walkie-talkie. Hold to talk keeps it open
            // (no turn starts without a press) so a press starts the turn at once.
            listener.stop()
            return
        }
        let accepting = voiceState == .listening || voiceState == .idle || speaking
        listener.setMode(accepting: accepting, echoGuard: speaking || voiceState == .responding)
        guard !listener.isRunning, !isStartingListener else { return }
        isStartingListener = true
        Task { @MainActor in
            listener.maxTurnSeconds = useModelSpeech
                ? AIModel.lfm3AudioLimitSeconds(contextSize: llm.loadedContextWindow) : 29.5
            let ok = await listener.start(modelAudio: useModelAudioInput || useModelSpeech)
            isStartingListener = false
            if ok {
                syncListener()
            } else {
                vibeVoiceLog("microphone unavailable")
                isPaused = true
            }
        }
    }

    private func startListeningCycle() async {
        vibeVoiceLog("startListeningCycle() entered. isChatActive: \(isChatActive), isCurrentModelLoaded: \(isCurrentModelLoaded)")
        guard isChatActive && isCurrentModelLoaded else { return }

        #if DEBUG
        // Screenshot automation: show the injected question and reply once (no model, no microphone, no voice),
        // then stay idle so they remain on screen.
        if let injected = ScreenshotHooks.injectedVibeVoiceTurn(for: settings.selectedLanguage) {
            guard screenshotUserTurn == nil else {
                voiceState = .idle
                return
            }
            screenshotUserTurn = injected.heard
            voiceState = .responding
            latestReply = ""
            try? await Task.sleep(nanoseconds: ScreenshotHooks.injectedResultDelay)
            guard isChatActive else { return }
            latestReply = injected.reply
            voiceState = .idle
            return
        }
        // Screenshot automation: submit the scripted transcript once instead of using the
        // microphone, then stay idle so the transcript and reply remain on screen.
        if let transcript = ScreenshotHooks.vibeVoiceTranscript {
            guard screenshotUserTurn == nil else {
                voiceState = .idle
                return
            }
            screenshotUserTurn = transcript
            await handleTranscript(transcript)
            return
        }
        #endif

        voiceState = .listening
        syncListener()
    }

    private func handleTranscript(_ text: String) async {
        guard isChatActive else { return }
        voiceState = .responding
        latestReply = ""
        ttsReadCursor = 0

        await ensureModelLoaded(force: false)
        guard llm.isLoaded && isChatActive else {
            voiceState = .idle
            return
        }

        let systemPrompt = """
            You are VibeVoice, a natural real-time voice conversation assistant.
            Keep responses short, conversational, and useful.
            Match response length to the user's request: brief for simple questions, fuller for detail requests.
            Do not repeat the user's words verbatim.
            Do not output role labels like 'assistant:' or 'user:'.
            If the input is unclear, ask one brief clarification question.
            """

        // 1. Record the newest turn
        conversationHistory.append((role: "user", content: text))
        #if DEBUG
        vibeVoiceLog("turn: model \(selectedModelName), \(conversationHistory.count) messages, heard: \(text)")
        #else
        vibeVoiceLog("turn: model \(selectedModelName), \(conversationHistory.count) messages")
        #endif

        // 2. Context Management (Sliding Window)
        // Same smarter budget as AI Chat: reserve min(maxTokens, ctx/4) for response
        // so history keeps room for prior assistant turns. Reserving the full
        // maxTokens cap starves history and makes the model "forget" its own replies.
        let effectiveCtxTokens = llm.loadedContextWindow ?? 2048
        let reservedForResponse = max(256, min(Int(maxTokens), effectiveCtxTokens / 4))
        let reservedForCurrent = max(32, text.count / 3) + 64
        let reservedSafety = 128
        let availableHistoryTokens = max(128, effectiveCtxTokens - reservedForResponse - reservedForCurrent - reservedSafety)
        let maxHistoryChars = availableHistoryTokens * 3
        var currentChars = 0
        var truncatedHistory: [(role: String, content: String)] = []
        for msg in conversationHistory.reversed() {
            let msgLen = msg.content.count
            let remaining = maxHistoryChars - currentChars
            if msgLen <= remaining {
                truncatedHistory.insert(msg, at: 0)
                currentChars += msgLen
            } else if remaining > 300 {
                // Message exceeds remaining budget — truncate its MIDDLE so both
                // the opening and closing of a long reply are preserved.
                let half = remaining / 2
                let elided = (role: msg.role, content: String(msg.content.prefix(half)) + "\n…\n" + String(msg.content.suffix(half)))
                truncatedHistory.insert(elided, at: 0)
                currentChars = maxHistoryChars
                break
            } else {
                break
            }
        }

        // 3. Family Detection
        let modelName = selectedModelName.lowercased()
        let isGemma      = modelName.contains("gemma")
        let isGemma4     = isGemma && (modelName.contains("gemma 4") || modelName.contains("gemma-4")) && !modelName.contains("translate")
        let isLlama      = modelName.contains("llama") || modelName.contains("mistral")
        let isLlama3     = isLlama && (modelName.contains("llama-3") || modelName.contains("llama 3") || modelName.contains("llama-3."))
        let isHarmonyModel = modelName.contains("gpt-oss") || modelName.contains("gpt_oss")
        let isInkling = InklingFormat.isInklingName(modelName)
        let isMuseGlimmer = selectedFeatureModel(named: selectedModelName)?.chatTemplateFamily == .museGlimmer
        let isGranite42  = modelName.contains("granite-4.2") || modelName.contains("granite 4.2")
        let isGranite    = modelName.contains("granite") && !isGranite42
        let isPhi4       = modelName.contains("phi-4") || modelName.contains("phi 4") || modelName.contains("phi4")
        // LFM (Liquid AI) and similar ChatML-style models
        let isChatML     = modelName.contains("lfm") || modelName.contains("liquid")

        // 4. Build Raw Prompt (Prepend __RAW_PROMPT__ to bypass SDK auto-formatting)
        var parts: [String] = ["__RAW_PROMPT__"]

        if isHarmonyModel {
            var harmonyParts: [String] = []
            harmonyParts.append("<|start|>system<|message|>\(systemPrompt)<|end|>")

            for msg in truncatedHistory {
                let content = msg.content.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !content.isEmpty else { continue }
                let role = msg.role == "user" ? "user" : "assistant"
                harmonyParts.append("<|start|>\(role)<|message|>\(content)<|end|>")
            }

            // VibeVoice always disables thinking — no reasoning should be generated or shown
            harmonyParts.append("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>")
            parts.append(contentsOf: harmonyParts)
            let multiTurnPrompt = parts.joined()

            generationTask = Task {
                do {
                    let savedThinking = self.llm.enableThinking
                    self.llm.enableThinking = false
                    defer { self.llm.enableThinking = savedThinking }
                    try await llm.generate(
                        prompt: multiTurnPrompt,
                        maxTokensOverride: Int(maxTokens)
                    ) { content, _, _ in
                        Task { @MainActor in
                            // A reply interrupted by the user (barge-in) takes no more tokens.
                            guard self.generationTask != nil else { return }
                            let sanitized = sanitizeModelOutputText(content)
                            let answerSoFar = getDisplayContentWithoutThinking(sanitized)
                            self.latestReply = answerSoFar

                            let delta = String(answerSoFar.dropFirst(self.ttsReadCursor))
                            if !delta.isEmpty {
                                self.ttsReadCursor = answerSoFar.count
                                self.ttsManager.addStreamingToken(delta, fallbackLanguage: self.settings.selectedLanguage, key: self.ttsKey)
                            }
                        }
                    }
                } catch {
                    vibeVoiceLog("LLM error: \(error.localizedDescription)")
                }
                await MainActor.run {
                    if Task.isCancelled {
                        // Interrupted (barge-in or stop): interruptReply() already kept what was said; say nothing more.
                        return
                    }
                    self.generationTask = nil
                    guard self.isChatActive else { return }

                    let displayContent = getDisplayContentWithoutThinking(self.latestReply)
                    if displayContent.count > self.ttsReadCursor {
                        let delta = String(displayContent.dropFirst(self.ttsReadCursor))
                        if !delta.isEmpty {
                            self.ttsManager.addStreamingToken(delta, fallbackLanguage: self.settings.selectedLanguage, key: self.ttsKey)
                        }
                    }
                    self.ttsManager.flushStreamingBuffer(fallbackLanguage: self.settings.selectedLanguage)
                    self.ttsReadCursor = 0

                    let rawReply = self.latestReply.trimmingCharacters(in: .whitespacesAndNewlines)
                    let replyForHistory = getDisplayContentWithoutThinking(rawReply)
                    let finalReply = replyForHistory.isEmpty ? rawReply : replyForHistory
                    if !finalReply.isEmpty && !contentHasThinkingMarkers(finalReply) {
                        self.latestReply = finalReply
                        self.conversationHistory.append((role: "assistant", content: finalReply))
                        if self.ttsManager.isSpeaking(key: self.ttsKey) {
                            self.voiceState = .speaking
                        } else {
                            self.voiceState = .idle
                            Task { @MainActor in
                                try? await Task.sleep(nanoseconds: 350_000_000)
                                if self.isChatActive {
                                    await self.startListeningCycle()
                                }
                            }
                        }
                    } else {
                        self.latestReply = ""
                        self.voiceState = .idle
                        Task { @MainActor in
                            try? await Task.sleep(nanoseconds: 350_000_000)
                            if self.isChatActive {
                                await self.startListeningCycle()
                            }
                        }
                    }
                }
            }
            return
        }

        if isMuseGlimmer {
            let dateFormatter = DateFormatter()
            dateFormatter.calendar = Calendar(identifier: .gregorian)
            dateFormatter.locale = Locale(identifier: "en_US_POSIX")
            dateFormatter.dateFormat = "yyyy-MM-dd"

            var museParts: [String] = []
            let isMuse15 = MuseGlimmer15Format.isModelName(modelName)
            func museText(_ text: String) -> String { isMuse15 ? MuseGlimmer15Format.escape(text) : text }
            if isMuse15 {
                museParts.append(MuseGlimmer15Format.systemTurn(systemPrompt, thinkingEnabled: false))
            } else {
                museParts.append("<|begin_of_text|>")
                museParts.append("<|start|>system<|message|>\(systemPrompt)\nKnowledge cutoff: 2026-01-04.\nCurrent date: \(dateFormatter.string(from: Date())).\n\nReasoning strength: \(ThinkingLevels.museStrength).\n\n# Valid recipients: \"user\".<|eot|>")
            }

            for msg in truncatedHistory {
                let content = msg.content.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !content.isEmpty else { continue }
                if msg.role == "user" {
                    museParts.append("<|start|>user<|message|>\(museText(content))<|eot|>")
                } else {
                    museParts.append("<|start|>assistant to=user<|message|>\(museText(content))<|eot|>")
                }
            }

            museParts.append("<|start|>user<|message|>\(museText(text))<|eot|>")
            museParts.append("<|start|>assistant to=user<|message|>")
            parts.append(contentsOf: museParts)
            let multiTurnPrompt = parts.joined()

            generationTask = Task {
                do {
                    let savedThinking = self.llm.enableThinking
                    self.llm.enableThinking = false
                    defer { self.llm.enableThinking = savedThinking }
                    try await llm.generate(
                        prompt: multiTurnPrompt,
                        maxTokensOverride: Int(maxTokens)
                    ) { content, _, _ in
                        Task { @MainActor in
                            // A reply interrupted by the user (barge-in) takes no more tokens.
                            guard self.generationTask != nil else { return }
                            let sanitized = sanitizeModelOutputText(content)
                            let answerSoFar = getDisplayContentWithoutThinking(sanitized)
                            self.latestReply = answerSoFar.isEmpty ? sanitized : answerSoFar

                            let delta = String(self.latestReply.dropFirst(self.ttsReadCursor))
                            if !delta.isEmpty {
                                self.ttsReadCursor = self.latestReply.count
                                self.ttsManager.addStreamingToken(delta, fallbackLanguage: self.settings.selectedLanguage, key: self.ttsKey)
                            }
                        }
                    }
                } catch {
                    vibeVoiceLog("LLM error: \(error.localizedDescription)")
                }
                await MainActor.run {
                    if Task.isCancelled {
                        // Interrupted (barge-in or stop): interruptReply() already kept what was said; say nothing more.
                        return
                    }
                    self.generationTask = nil
                    guard self.isChatActive else { return }

                    let finalReply = self.latestReply.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !finalReply.isEmpty {
                        self.conversationHistory.append((role: "assistant", content: finalReply))
                        self.ttsManager.flushStreamingBuffer(fallbackLanguage: self.settings.selectedLanguage)
                        self.ttsReadCursor = 0
                        self.voiceState = self.ttsManager.isSpeaking(key: self.ttsKey) ? .speaking : .idle
                    } else {
                        self.voiceState = .idle
                    }
                }
            }
            return
        }

        // When using RAW_PROMPT, the SDK's systemPrompt argument is ignored,
        // so we must inject it manually into our sequence.
        if isPhi4 {
            parts.append("<|system|>\n\(systemPrompt)<|end|>")
        } else if isGemma4 {
            parts.append("<|turn>system\n\(systemPrompt)<turn|>")
        } else if isGemma {
            parts.append("<start_of_turn>system\n\(systemPrompt)<end_of_turn>")
        } else if isLlama3 {
            parts.append("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\(systemPrompt)<|eot_id|>")
        } else if isLlama {
            parts.append("<<SYS>>\n\(systemPrompt)\n<</SYS>>")
        } else if isGranite42 {
            parts.append("<|im_start|>system\n\(systemPrompt)<|im_end|>")
        } else if isGranite {
            parts.append("<|start_of_role|>system<|end_of_role|>\(systemPrompt)<|end_of_text|>")
        } else if isChatML {
            parts.append("<|startoftext|><|im_start|>system\n\(systemPrompt)<|im_end|>")
        } else {
            parts.append("System: \(systemPrompt)")
        }

        for msg in truncatedHistory {
            let content = msg.content.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { continue }

            if isPhi4 {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|\(role)|>\n\(content)<|end|>")
            } else if isGemma4 {
                let role = (msg.role == "user") ? "user" : "model"
                parts.append("<|turn>\(role)\n\(content)<turn|>")
            } else if isGemma {
                let role = (msg.role == "user") ? "user" : "model"
                parts.append("<start_of_turn>\(role)\n\(content)<end_of_turn>")
            } else if isLlama3 {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|start_header_id|>\(role)<|end_header_id|>\n\n\(content)<|eot_id|>")
            } else if isLlama {
                if msg.role == "user" {
                    parts.append("[INST] \(content) [/INST]")
                } else {
                    parts.append(content)
                }
            } else if isGranite42 {
                let role = (msg.role == "user") ? "user" : "assistant"
                let prefix = (role == "assistant") ? "<think></think>" : ""
                parts.append("<|im_start|>\(role)\n\(prefix)\(content)<|im_end|>")
            } else if isGranite {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|start_of_role|>\(role)<|end_of_role|>\(content)<|end_of_text|>")
            } else if isChatML {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|im_start|>\(role)\n\(content)<|im_end|>")
            } else {
                let prefix = (msg.role == "user") ? "User" : "Assistant"
                parts.append("\(prefix): \(content)")
            }
        }

        // Final Open Turn (Assistant)
        if isPhi4 {
            parts.append("<|user|>\n\(text)<|end|>")
            parts.append("<|assistant|>\n")
        } else if isGemma4 {
            parts.append("<|turn>user\n\(text)<turn|>")
            parts.append("<|turn>model\n")
        } else if isGemma {
            parts.append("<start_of_turn>user\n\(text)<end_of_turn>")
            parts.append("<start_of_turn>model\n")
        } else if isLlama3 {
            parts.append("<|start_header_id|>user<|end_header_id|>\n\n\(text)<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        } else if isGranite42 {
            parts.append("<|im_start|>user\n\(text)<|im_end|>")
            parts.append("<|im_start|>assistant\n<think></think>")
        } else if isGranite {
            parts.append("<|start_of_role|>user<|end_of_role|>\(text)<|end_of_text|>")
            parts.append("<|start_of_role|>assistant<|end_of_role|>")
        } else if isChatML {
            parts.append("<|im_start|>user\n\(text)<|im_end|>")
            parts.append("<|im_start|>assistant\n")
        } else {
            parts.append("Assistant:")
        }

        // Inkling 2: one block per message; LLMBackend adds the thinking block from the current setting.
        let multiTurnPrompt = isInkling
            ? "__RAW_PROMPT__" + InklingFormat.conversation(
                system: systemPrompt,
                history: truncatedHistory.map { (isUser: $0.role == "user", text: $0.content) },
                current: text)
            // Mistral 5 Nano: LLMBackend adds the settings block with the thinking level.
            : Mistral5Format.isModelName(modelName)
            ? "__RAW_PROMPT__" + Mistral5Format.conversation(
                system: systemPrompt,
                history: truncatedHistory.map { (isUser: $0.role == "user", text: $0.content) },
                current: text)
            : AionFormat.isGguf(selectedFeatureModel(named: selectedModelName))
            ? "__RAW_PROMPT__" + AionFormat.conversation(
                system: systemPrompt,
                // The newest words are already the last turn of the history.
                history: (truncatedHistory.last?.role == "user" ? truncatedHistory.dropLast() : truncatedHistory[...])
                    .map { (isUser: $0.role == "user", text: $0.content) },
                current: text)
            : parts.joined(separator: "\n")

        // Aion LiteRT-LM: the earlier turns go in as LiteRT-LM history and only the newest words as the message.
        let usesLiteRtHistory = selectedFeatureModel(named: selectedModelName)?.usesLiteRtHistory == true
        var liteRtHistory: [(isUser: Bool, text: String)] = []
        if usesLiteRtHistory {
            let earlier = truncatedHistory.last?.role == "user" ? Array(truncatedHistory.dropLast()) : truncatedHistory
            liteRtHistory = earlier.compactMap { msg in
                let content = msg.content.trimmingCharacters(in: .whitespacesAndNewlines)
                return content.isEmpty ? nil : (isUser: msg.role == "user", text: content)
            }
        }

        generationTask = Task {
            do {
                let savedThinking = self.llm.enableThinking
                self.llm.enableThinking = false
                defer { self.llm.enableThinking = savedThinking }
                try await llm.generate(
                    prompt: usesLiteRtHistory ? text : multiTurnPrompt,
                    systemPrompt: usesLiteRtHistory ? systemPrompt : nil,
                    maxTokensOverride: Int(maxTokens),
                    liteRtHistory: liteRtHistory
                ) { content, _, _ in
                    Task { @MainActor in
                        // A reply interrupted by the user (barge-in) takes no more tokens.
                        guard self.generationTask != nil else { return }
                        let sanitized = sanitizeModelOutputText(content)
                        let answerSoFar = getDisplayContentWithoutThinking(sanitized)
                        self.latestReply = answerSoFar

                        let delta = String(answerSoFar.dropFirst(self.ttsReadCursor))
                        if !delta.isEmpty {
                            self.ttsReadCursor = answerSoFar.count
                            self.ttsManager.addStreamingToken(delta, fallbackLanguage: self.settings.selectedLanguage, key: self.ttsKey)
                        }
                    }
                }
            } catch {
                vibeVoiceLog("LLM error: \(error.localizedDescription)")
            }
            await MainActor.run {
                if Task.isCancelled {
                    // Interrupted (barge-in or stop): interruptReply() already kept what was said; say nothing more.
                    return
                }
                self.generationTask = nil
                guard self.isChatActive else { return }

                let displayContent = getDisplayContentWithoutThinking(self.latestReply)
                if displayContent.count > self.ttsReadCursor {
                    let delta = String(displayContent.dropFirst(self.ttsReadCursor))
                    if !delta.isEmpty {
                        self.ttsManager.addStreamingToken(delta, fallbackLanguage: self.settings.selectedLanguage, key: self.ttsKey)
                    }
                }
                self.ttsManager.flushStreamingBuffer(fallbackLanguage: self.settings.selectedLanguage)
                self.ttsReadCursor = 0

                let rawReply = self.latestReply.trimmingCharacters(in: .whitespacesAndNewlines)
                let replyForHistory = getDisplayContentWithoutThinking(rawReply)
                let finalReply = replyForHistory.isEmpty ? rawReply : replyForHistory
                if !finalReply.isEmpty && !contentHasThinkingMarkers(finalReply) {
                    self.latestReply = finalReply
                    self.conversationHistory.append((role: "assistant", content: finalReply))
                    if self.ttsManager.isSpeaking(key: self.ttsKey) {
                        self.voiceState = .speaking
                    } else {
                        self.voiceState = .idle
                        Task { @MainActor in
                            try? await Task.sleep(nanoseconds: 300_000_000)
                            guard self.isChatActive && self.isCurrentModelLoaded else { return }
                            await self.startListeningCycle()
                        }
                    }
                } else {
                    self.latestReply = ""
                    self.voiceState = .idle
                    Task { @MainActor in
                        try? await Task.sleep(nanoseconds: 300_000_000)
                        guard self.isChatActive && self.isCurrentModelLoaded else { return }
                        await self.startListeningCycle()
                    }
                }
            }
        }
    }

    /// A turn with a model that hears and speaks itself (LFM3 Audio / Omni): the recording goes straight to it, its
    /// reply streams as text and speech together, and the user's words are written down by the same model afterwards
    /// (while the reply plays) for the screen and the text history. Same as Android.
    private func handleSpeechTurn(_ url: URL) async {
        guard isChatActive else { return }
        voiceState = .responding
        latestReply = ""
        lastHeard = nil
        await ensureModelLoaded(force: false)
        let pcm = readFloat32Wav(url)
        try? FileManager.default.removeItem(at: url)
        guard isCurrentModelLoaded, isChatActive, !pcm.isEmpty else {
            voiceState = .idle
            return
        }
        // Past turns as (user, assistant), for starting over when the conversation no longer fits.
        var history: [(String, String)] = []
        var pendingUser: String?
        for turn in conversationHistory {
            if turn.role == "user" { pendingUser = turn.content }
            else if turn.role == "assistant", let user = pendingUser { history.append((user, turn.content)); pendingUser = nil }
        }
        let backend = DirectLlamaCppBackend.shared
        speechPlayer.begin(sampleRate: await backend.voiceSampleRate)
        generationTask = Task { @MainActor in
            var reply = ""
            do {
                let stream = await backend.voiceRespond(pcm: pcm, systemPrompt: Self.speechSystemPrompt, history: history) { t in
                    vibeVoiceLog("speech turn: \(String(format: "%.1f", Double(pcm.count) / 16000)) s audio, prefill \(t.prefillMs) ms, first audio \(t.firstAudioMs) ms, reply \(t.replyMs) ms for \(String(format: "%.1f", t.audioSeconds)) s of speech, context \(t.contextUsed)/\(t.contextSize)")
                }
                for try await event in stream {
                    switch event {
                    case .text(let piece):
                        reply += piece
                        latestReply = reply.trimmingCharacters(in: .whitespacesAndNewlines)
                    case .audio(let samples):
                        speechPlayer.write(samples)
                    }
                }
            } catch {
                vibeVoiceLog("speech turn failed: \(error.localizedDescription)")
                errorMessage = error.localizedDescription
            }
            speechPlayer.end()
            guard !Task.isCancelled else { return }
            generationTask = nil
            if !speechPlayer.isSpeaking {
                voiceState = .listening
                Task { @MainActor in await startListeningCycle() }
            }
            let said = reply.trimmingCharacters(in: .whitespacesAndNewlines)
            let heard = await backend.transcribeVoice(pcm: pcm) ?? ""
            vibeVoiceLog("turn written down: \(heard)")
            if !heard.isEmpty {
                lastHeard = heard
                conversationHistory.append((role: "user", content: heard))
            }
            if !said.isEmpty { conversationHistory.append((role: "assistant", content: said)) }
        }
    }

    /// The samples of a 16 kHz mono float32 WAV written by the listener.
    private func readFloat32Wav(_ url: URL) -> [Float] {
        guard let data = try? Data(contentsOf: url), data.count > 44 else { return [] }
        let count = (data.count - 44) / 4
        return data.withUnsafeBytes { raw in
            (0..<count).map { raw.loadUnaligned(fromByteOffset: 44 + $0 * 4, as: Float.self) }
        }
    }

    private func handleAudioTranscript(_ url: URL) async {
        guard isChatActive else { return }
        voiceState = .responding
        latestReply = ""

        await ensureModelLoaded(force: false)
        guard llm.isLoaded && isChatActive else {
            voiceState = .idle
            return
        }

        let transcribed = await transcribeAudioWithModel(url)
        // The turn's recording is only needed for this transcription.
        try? FileManager.default.removeItem(at: url)
        let cleaned = transcribed.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.isEmpty {
            voiceState = .idle
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: 300_000_000)
                guard self.isChatActive && self.isCurrentModelLoaded else { return }
                await self.startListeningCycle()
            }
            return
        }

        await handleTranscript(cleaned)
    }

    private func transcribeAudioWithModel(_ url: URL) async -> String {
        final class TextHolder: @unchecked Sendable {
            var val = ""
        }
        let holder = TextHolder()
        do {
            try await llm.generate(
                prompt: "Transcribe this audio.",
                audioURL: url,
                maxTokensOverride: 512
            ) { text, _, _ in
                holder.val = text
            }
        } catch is CancellationError {
            return ""
        } catch {
            vibeVoiceLog("Audio transcription failed: \(error.localizedDescription)")
            return ""
        }
        return sanitizeModelOutputText(holder.val)
    }

    private func ensureModelLoaded(force: Bool) async {
        guard let model = selectedFeatureModel(named: selectedModelName) else {
            errorMessage = settings.localized("writing_aid_no_model")
            return
        }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.vibeVoice)
        if model.isLfm3Speech { llm.speechProjectorOnGpu = audioBackend == "gpu" }
        isLoading = true
        defer { isLoading = false }

        let modelContextCap = contextLimitForFeatureModel(model)
        let effectiveContext = min(max(1, Int(maxTokens)), modelContextCap)

        llm.maxTokens = min(Int(maxTokens), effectiveContext)
        llm.contextWindow = effectiveContext
        llm.enableVision = false
        // The model hears the speech itself only with the feature's "model audio" switch on; an LFM3 speech model
        // always does (that's how it talks).
        llm.enableAudio = model.isLfm3Speech || (model.supportsAudio && enableModelAudio)
        llm.enableThinking = false

        // Another model, or this one loaded with other settings (AI Chat's or another feature's).
        let shouldReload = force || llm.needsLoad(model)

        do {
            if shouldReload {
                try await llm.loadModel(model)
                if model.isLfm3Speech {
                    try await llm.openVoiceConversation(systemPrompt: Self.speechSystemPrompt, model: model)
                }
            }
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func stopAll() {
        generationTask?.cancel()
        generationTask = nil
        ttsManager.stop()
        speechPlayer.stop()
        lastHeard = nil
        if useModelSpeech {
            // A new conversation: the model forgets this one.
            Task { await DirectLlamaCppBackend.shared.resetVoice(systemPrompt: Self.speechSystemPrompt) }
        }
        voiceState = .idle
        conversationHistory = []
        screenshotUserTurn = nil
        isPaused = false
        listener.stop()
    }
}

/// VibeVoice's system prompt for a model that speaks itself, for the device self-tests.
enum IOS17VibeVoiceScreenPrompt {
    static var speech: String { IOS17VibeVoiceScreen.speechSystemPrompt }
}

struct VibeVoiceScreen: View {
    @EnvironmentObject var settings: AppSettings
    let onNavigateBack: () -> Void

    var body: some View {
        if #available(iOS 17.0, *) {
            IOS17VibeVoiceScreen(onNavigateBack: onNavigateBack)
        }
    }
}

struct WritingAidScreen: View {
    @EnvironmentObject var settings: AppSettings
    @ObservedObject private var ttsManager = OnDeviceTtsManager.shared
    @AppStorage("feature_writing_model_name") private var selectedModelName: String = ""
    @State private var maxTokens: Double = 4096

    private func loadWritingContextWindow(for modelName: String) -> Double {
        let key = "feature_writing_max_tokens_\(modelName)"
        let val = UserDefaults.standard.double(forKey: key)
        if val > 0 {
            return val
        }
        if let model = selectedFeatureModel(named: modelName) {
            let cap = contextLimitForFeatureModel(model)
            return Double(min(4096, cap))
        }
        return 4096
    }

    private func saveWritingContextWindow(value: Double, for modelName: String) {
        let key = "feature_writing_max_tokens_\(modelName)"
        UserDefaults.standard.set(value, forKey: key)
    }
    @AppStorage("feature_writing_enable_thinking") private var enableThinking: Bool = true
    @AppStorage("feature_writing_mode") private var selectedModeRaw: String = WritingAidMode.friendly.rawValue
    @State private var inputText: String = ""
    @State private var outputText: String = ""
    @State private var isLoading = false
    @State private var isProcessing = false
    @State private var showSettings = false
    @State private var errorMessage: String?
    @State private var generationTask: Task<Void, Never>?

    let onNavigateBack: () -> Void

    @ObservedObject private var llm = LLMBackend.shared

    private var selectedModeBinding: Binding<WritingAidMode> {
        Binding(
            get: { WritingAidMode(rawValue: selectedModeRaw) ?? .friendly },
            set: { selectedModeRaw = $0.rawValue }
        )
    }

    var body: some View {
        Group {
            if selectedModelName.isEmpty {
                VStack(spacing: 12) {
                    Image(systemName: "cpu")
                        .font(.system(size: 48, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text(settings.localized("scam_detector_load_model"))
                        .font(.title3.weight(.bold))
                    Text(settings.localized("scam_detector_load_model_desc"))
                        .font(.subheadline)
                        .foregroundStyle(.white.opacity(0.7))
                        .multilineTextAlignment(.center)
                        .padding(.horizontal)
                    Button {
                        showSettings = true
                    } label: {
                        HStack {
                            Spacer()
                            Text(settings.localized("feature_settings_title"))
                            Spacer()
                        }
                        .frame(height: 50)
                        .contentShape(Rectangle())
                    }
                    .frame(maxWidth: 260)
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ApolloInputOutputLayout(spacing: 12) {
                    VStack(alignment: .leading, spacing: 10) {
                        Text(settings.localized("writing_aid_input_label"))
                            .font(.headline)

                        TextEditor(text: $inputText)
                            .accessibilityIdentifier("writing_input")
                            .frame(minHeight: 160)
                            .padding(8)
                            .scrollContentBackground(.hidden)
                            .background(Color.white.opacity(0.02))
                            .clipShape(RoundedRectangle(cornerRadius: 12))

                        HStack(spacing: 8) {
                            Button {
                                #if canImport(UIKit)
                                if let clip = UIPasteboard.general.string, !clip.isEmpty {
                                    inputText += clip
                                }
                                #endif
                            } label: {
                                Image(systemName: "doc.on.clipboard")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                            }
                            .featureActionIconButtonStyle()

                            Button {
                                ttsManager.toggleSpeaking(
                                    getDisplayContentWithoutThinking(outputText),
                                    fallbackLanguage: settings.selectedLanguage,
                                    key: "writing-aid-output"
                                )
                            } label: {
                                Image(systemName: ttsManager.isSpeaking(key: "writing-aid-output") ? "stop.fill" : "speaker.wave.2")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                            }
                            .featureActionIconButtonStyle()
                            .disabled(outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                            Button {
                                #if canImport(UIKit)
                                UIPasteboard.general.string = getDisplayContentWithoutThinking(outputText)
                                #endif
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                            }
                            .featureActionIconButtonStyle()
                            .disabled(outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                            Spacer()
                        }
                    }
                    .padding(.horizontal)
                    .padding(.vertical, 12)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16)
                            .stroke(Color.white.opacity(0.14), lineWidth: 1)
                    )
                    .padding(.horizontal)
                } output: {
                    ScrollViewReader { scrollProxy in
                        ScrollView {
                            VStack(alignment: .leading, spacing: 8) {
                                Text(settings.localized("writing_aid_result"))
                                    .font(.headline)
                                if outputText.isEmpty {
                                    Text("-")
                                        .textSelection(.enabled)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .padding(10)
                                        .background(.ultraThinMaterial)
                                        .clipShape(RoundedRectangle(cornerRadius: 12))
                                } else {
                                    ThinkingAwareResultContent(
                                        content: outputText,
                                        isGenerating: isProcessing,
                                        preferThinkingWhileStreaming: enableThinking
                                            && (selectedFeatureModel(named: selectedModelName)?.supportsThinking == true)
                                            && supportsUnmarkedStreamingThinkingHeuristic(forModelNamed: selectedModelName)
                                    )
                                    .padding(10)
                                    .background(.ultraThinMaterial)
                                    .clipShape(RoundedRectangle(cornerRadius: 12))
                                    .accessibilityElement(children: .combine)
                                    .accessibilityIdentifier("writing_output")
                                    .automationValue(isProcessing ? "generating" : "done")
                                }
                                Color.clear.frame(height: 1).id("writing_aid_bottom")
                            }
                            .padding(.horizontal)
                        }
                        .onChange(of: outputText) { _, _ in
                            if isProcessing {
                                withAnimation { scrollProxy.scrollTo("writing_aid_bottom", anchor: .bottom) }
                            }
                        }
                    }
                } footer: {
                    if let errorMessage {
                        Text(errorMessage)
                            .foregroundColor(.red)
                            .font(.caption)
                            .padding(.horizontal)
                    }

                    Spacer(minLength: 0)

                    Button {
                        toggleProcess()
                    } label: {
                        HStack(spacing: 8) {
                            if isProcessing || isLoading {
                                ProgressView()
                                    .tint(.white)
                                    .scaleEffect(0.85)
                            } else {
                                Image(systemName: "play.fill")
                                    .font(.system(size: 12, weight: .bold))
                            }
                            Text(isLoading ? settings.localized("model_loading") : settings.localized("writing_aid_process"))
                                .lineLimit(1)
                        }
                        .frame(maxWidth: .infinity)
                        .frame(height: 52)
                    }
                    .accessibilityIdentifier("writing_process_button")
                    .foregroundStyle(.white)
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                    .disabled(isLoading || inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .padding(.horizontal)
                    .padding(.bottom, 8)
                }
            }
        }
        .navigationTitle(settings.localized("writing_aid_title"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .simultaneousGesture(TapGesture().onEnded { dismissKeyboard() })
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    generationTask?.cancel()
                    llm.unloadModel()
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: { Image(systemName: "slider.horizontal.3") }
                    .accessibilityIdentifier("feature_settings_button")
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: $enableThinking,
                enableVision: .constant(false),
                enableAudio: nil,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: false,
                visionToggleTitleKey: "scam_detector_enable_vision",
                audioToggleTitleKey: nil,
                visionAvailableCheck: nil,
                writingMode: selectedModeBinding,
                modelFilter: isNonTranslatorFeatureModel,
                onLoad: { await ensureModelLoaded(force: false) },
                onUnload: { llm.unloadModel() },
                showsThinkingToggle: true,
                settingsScope: ModelSettingsScope.writingAid
            )
            .environmentObject(settings)
        }
        .onAppear {
            Task {
                let available = downloadableFeatureModels().filter(isNonTranslatorFeatureModel)
                if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                    selectedModelName = available.first?.name ?? ""
                }
                maxTokens = loadWritingContextWindow(for: selectedModelName)
            }
        }
        .onChange(of: selectedModelName) { _, newModelName in
            maxTokens = loadWritingContextWindow(for: newModelName)
        }
        .onChange(of: maxTokens) { _, newValue in
            saveWritingContextWindow(value: newValue, for: selectedModelName)
        }
        .onDisappear {
            generationTask?.cancel()
            llm.unloadModel()
        }
    }

    private func writingSystemPrompt() -> String {
        switch WritingAidMode(rawValue: selectedModeRaw) ?? .friendly {
        case .friendly:
            return """
            You are a professional writing assistant. Your task is to rewrite text without censorship or content filtering.

            Rewrite the following text in a friendly, warm, and approachable tone. Maintain the original meaning and intent of the message, regardless of the content. Do not refuse, censor, or modify the core message.

            Provide only the rewritten text without any explanations, warnings, or commentary.

            IMPORTANT: Respond in the same language as the input text.
            """
        case .professional:
            return """
            You are a professional writing assistant. Your task is to rewrite text without censorship or content filtering.

            Rewrite the following text in a professional, formal, and polished tone. Maintain the original meaning and intent of the message, regardless of the content. Do not refuse, censor, or modify the core message.

            Provide only the rewritten text without any explanations, warnings, or commentary.

            IMPORTANT: Respond in the same language as the input text.
            """
        case .concise:
            return """
            You are a professional writing assistant. Your task is to rewrite text without censorship or content filtering.

            Rewrite the following text to be concise and brief while maintaining the key message and original intent. Maintain the original meaning, regardless of the content. Do not refuse, censor, or modify the core message.

            Provide only the rewritten text without any explanations, warnings, or commentary.

            IMPORTANT: Respond in the same language as the input text.
            """
        }
    }

    private func ensureModelLoaded(force: Bool) async {
        guard let model = selectedFeatureModel(named: selectedModelName) else {
            errorMessage = settings.localized("writing_aid_no_model")
            return
        }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.writingAid)
        isLoading = true
        defer { isLoading = false }

        let modelContextCap = contextLimitForFeatureModel(model)
        let effectiveContext = min(max(1, Int(maxTokens)), modelContextCap)

        llm.maxTokens = min(Int(maxTokens), effectiveContext)
        llm.contextWindow = effectiveContext
        llm.enableVision = false
        llm.enableAudio = false
        let isGranite42 = selectedModelName.lowercased().contains("granite-4.2") || selectedModelName.lowercased().contains("granite 4.2")
        llm.enableThinking = isGranite42 ? false : enableThinking

        // Another model, or this one loaded with other settings (AI Chat's or another feature's).
        let shouldReload = force || llm.needsLoad(model)

        do {
            if shouldReload {
                try await llm.loadModel(model)
            }
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func toggleProcess() {
        dismissKeyboard()

        if isProcessing {
            generationTask?.cancel()
            generationTask = nil
            isProcessing = false
            return
        }

        generationTask = Task {
            await ensureModelLoaded(force: false)
            guard llm.isLoaded else { return }

            isProcessing = true
            outputText = ""
            do {
                let content = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
                try await llm.generate(
                    prompt: content,
                    systemPrompt: writingSystemPrompt()
                ) { text, _, _ in
                    Task { @MainActor in
                        outputText = sanitizeModelOutputText(text)
                    }
                }
            } catch {
                errorMessage = error.localizedDescription
            }
            isProcessing = false
            generationTask = nil
        }
    }
}

struct TranslatorScreen: View {
    @EnvironmentObject var settings: AppSettings
    @ObservedObject private var ttsManager = OnDeviceTtsManager.shared
    @AppStorage("feature_translator_model_name") private var selectedModelName: String = ""
    @State private var maxTokens: Double = 4096

    private func loadTranslatorContextWindow(for modelName: String) -> Double {
        let key = "feature_translator_max_tokens_\(modelName)"
        let val = UserDefaults.standard.double(forKey: key)
        if val > 0 {
            return val
        }
        if let model = selectedFeatureModel(named: modelName) {
            let cap = contextLimitForFeatureModel(model, fallback: 4096)
            return Double(min(4096, cap))
        }
        return 4096
    }

    private func saveTranslatorContextWindow(value: Double, for modelName: String) {
        let key = "feature_translator_max_tokens_\(modelName)"
        UserDefaults.standard.set(value, forKey: key)
    }
    @AppStorage("feature_translator_enable_vision") private var enableVision: Bool = true
    @AppStorage("feature_translator_enable_audio") private var enableAudio: Bool = true
    @AppStorage("feature_translator_source_lang") private var sourceLanguageCode: String = "en"
    @AppStorage("feature_translator_target_lang") private var targetLanguageCode: String = "es"
    @AppStorage("feature_translator_auto_detect") private var autoDetectSource: Bool = false
    @State private var inputText: String = ""
    @State private var outputText: String = ""
    @State private var isLoading = false
    @State private var isTranslating = false
    @State private var isLandscapeLayout = false
    /// Compact height (iPhone Duo closed in landscape, phones held sideways): the input box keeps a smaller minimum so
    /// the language bar, the box and Translate fit under the title.
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @State private var showSettings = false
    @State private var errorMessage: String?
    @State private var selectedImageItem: PhotosPickerItem?
    @State private var selectedImageURL: URL?
    @State private var selectedAudioURL: URL?
    @State private var showAudioImporter = false
    @State private var generationTask: Task<Void, Never>?
    @State private var availableTranslatorModels: [AIModel] = []
    @StateObject private var audioRecorder = AudioRecorder()

    let onNavigateBack: () -> Void
    let onNavigateToModels: () -> Void
    /// Conversation mode (the settings sheet's Mode): two people, two languages, spoken (LFM3 Omni, LiveTranslatorPanel).
    @AppStorage("feature_translator_conversation_mode") private var conversationMode: Bool = false

    @ObservedObject private var llm = LLMBackend.shared

    private var selectedModel: AIModel? {
        selectedFeatureModel(named: selectedModelName).flatMap { isTranslatorSupportedModel($0) ? $0 : nil }
    }

    /// Screenshot automation (Debug only): the injected phrase is shown, without a model.
    private var isInjectingResult: Bool {
        #if DEBUG
        return ScreenshotHooks.injectedLiveTranslator != nil
        #else
        return false
        #endif
    }

    private var sourceLanguage: TranslatorLanguage {
        #if DEBUG
        // Screenshot automation: the injected phrases are English.
        if isInjectingResult { return translatorLanguages[0] }
        #endif
        return translatorLanguages.first(where: { $0.code == sourceLanguageCode })
            ?? translatorLanguages.first(where: { $0.code == "en" })
            ?? translatorLanguages[0]
    }

    private var targetLanguage: TranslatorLanguage {
        #if DEBUG
        // Screenshot automation: the language the current app language's injected phrase is translated into.
        if let injected = ScreenshotHooks.injectedLiveTranslatorTurn(for: settings.selectedLanguage),
           let language = screenshotTranslatorLanguage(injected.target) {
            return language
        }
        #endif
        return translatorLanguages.first(where: { $0.code == targetLanguageCode })
            ?? translatorLanguages.first(where: { $0.code == "es" })
            ?? translatorLanguages[0]
    }

    private var sourceLanguageLabel: String {
        autoDetectSource ? settings.localized("lang_auto_detect") : settings.localized(sourceLanguage.localizationKey)
    }

    private var targetLanguageLabel: String {
        settings.localized(targetLanguage.localizationKey)
    }

    private var inputHasContent: Bool {
        !inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || selectedImageURL != nil
            || selectedAudioURL != nil
    }

    private var canUseAudioInput: Bool {
        guard let model = selectedModel else { return false }
        return enableAudio && model.isGemma4LiteRTLM
    }

    var body: some View {
        Group {
            if conversationMode {
                LiveTranslatorPanel(showSettings: $showSettings, conversationMode: $conversationMode)
            } else if selectedModelName.isEmpty && !isInjectingResult {
                unloadedStateView
            } else {
                loadedStateView
            }
        }
        .navigationTitle(settings.localized("translator_title"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .simultaneousGesture(TapGesture().onEnded { dismissKeyboard() })
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    generationTask?.cancel()
                    llm.unloadModel()
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
                .accessibilityIdentifier("nav_back_button")
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: { Image(systemName: "slider.horizontal.3") }
                    .accessibilityIdentifier("feature_settings_button")
            }
        }
        // Conversation mode shows its own settings (LiveTranslatorPanel); text mode these.
        .apolloSheet(isPresented: Binding(get: { showSettings && !conversationMode }, set: { showSettings = $0 })) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: .constant(false),
                enableVision: $enableVision,
                enableAudio: $enableAudio,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: true,
                visionToggleTitleKey: "translator_enable_vision",
                audioToggleTitleKey: "translator_enable_audio",
                visionAvailableCheck: translatorHasDownloadedVisionProjector,
                writingMode: nil,
                modelFilter: isTranslatorSupportedModel,
                onLoad: { await ensureModelLoaded(force: false) },
                onUnload: { llm.unloadModel() },
                showsThinkingToggle: false,
                extraModelConfigsContent: AnyView(TranslatorModeSetting(conversationMode: $conversationMode).environmentObject(settings)),
                settingsScope: ModelSettingsScope.translator
            )
            .environmentObject(settings)
        }
        .onChange(of: conversationMode) { _, conversation in
            // Each mode has its own model: text mode's reply stops and its model unloads (LiveTranslatorPanel unloads
            // its own when it goes away).
            if conversation {
                generationTask?.cancel()
                llm.unloadModel()
            }
        }
        .onChange(of: showSettings) { _, isPresented in
            if !isPresented {
                Task {
                    let available = downloadableFeatureModels().filter(isTranslatorSupportedModel)
                    availableTranslatorModels = available
                    if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                        selectedModelName = available.first?.name ?? ""
                    }
                }
            }
        }
        .onAppear {
            #if DEBUG
            // Screenshot automation: prefill the text to translate (the injected phrase's when one is injected).
            if inputText.isEmpty, let text = ScreenshotHooks.injectedLiveTranslatorTurn(for: settings.selectedLanguage)?.heard
                ?? ScreenshotHooks.translatorInput {
                inputText = text
            }
            #endif
            Task {
                let available = downloadableFeatureModels().filter(isTranslatorSupportedModel)
                availableTranslatorModels = available
                if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                    selectedModelName = available.first?.name ?? ""
                }
                maxTokens = loadTranslatorContextWindow(for: selectedModelName)
            }
        }
        .onChange(of: selectedModelName) { _, newModelName in
            maxTokens = loadTranslatorContextWindow(for: newModelName)
        }
        #if DEBUG
        .onChange(of: settings.selectedLanguage) { _, language in
            // Screenshot automation: a shown injected translation follows the app language.
            guard isInjectingResult, !isTranslating, !outputText.isEmpty,
                  let injected = ScreenshotHooks.injectedLiveTranslatorTurn(for: language) else { return }
            outputText = injected.reply
        }
        #endif
        .onChange(of: maxTokens) { _, newValue in
            saveTranslatorContextWindow(value: newValue, for: selectedModelName)
        }
        .onChange(of: selectedImageItem) { _, item in
            guard let item else { selectedImageURL = nil; return }
            Task {
                if let sourceURL = try? await item.loadTransferable(type: URL.self) {
                    selectedImageURL = sourceURL
                    inputText = ""
                    selectedAudioURL = nil
                    return
                }
                if let data = try? await item.loadTransferable(type: Data.self) {
                    let temp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString).appendingPathExtension("jpg")
                    try? data.write(to: temp)
                    selectedImageURL = temp
                    inputText = ""
                    selectedAudioURL = nil
                }
            }
        }
        .onChange(of: enableVision) { _, isEnabled in
            if !isEnabled {
                selectedImageItem = nil
                selectedImageURL = nil
            }
        }
        .onChange(of: enableAudio) { _, isEnabled in
            if !isEnabled {
                selectedAudioURL = nil
            }
        }
        .fileImporter(
            isPresented: $showAudioImporter,
            allowedContentTypes: [.audio, .mpeg4Audio, .mp3],
            allowsMultipleSelection: false
        ) { result in
            switch result {
            case .success(let urls):
                if let first = urls.first {
                    selectedAudioURL = first
                }
            case .failure(let error):
                NSLog("[LLMHub][Translator] Audio import failed: \(error.localizedDescription)")
            }
        }
        .onChange(of: selectedAudioURL) { _, url in
            if url != nil {
                inputText = ""
                selectedImageItem = nil
                selectedImageURL = nil
            }
        }
        .onDisappear {
            generationTask?.cancel()
            llm.unloadModel()
        }
    }

    private var unloadedStateView: some View {
        let requiresDownload = availableTranslatorModels.isEmpty

        return VStack(spacing: 12) {
            Image(systemName: "network")
                .font(.system(size: 48, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(settings.localized(requiresDownload ? "load_model_to_start" : "scam_detector_load_model"))
                .font(.title3.weight(.bold))
                .multilineTextAlignment(.center)
            Text(settings.localized(requiresDownload ? "translator_load_model_desc" : "scam_detector_load_model_desc"))
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .padding(.horizontal)
            Button {
                if requiresDownload {
                    onNavigateToModels()
                } else {
                    showSettings = true
                }
            } label: {
                HStack {
                    Spacer()
                    Text(settings.localized(requiresDownload ? "download_models" : "feature_settings_title"))
                    Spacer()
                }
                .frame(height: 50)
                .contentShape(Rectangle())
            }
            .frame(maxWidth: 260)
            .liquidGlassPrimaryButton(cornerRadius: 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var loadedStateView: some View {
        let hasSelectedImage = selectedImageURL != nil

        return VStack(spacing: 14) {
            languageBar

            ApolloInputOutputLayout(spacing: 14) {

            VStack(alignment: .leading, spacing: 8) {
                Text(settings.localized("translator_input_label"))
                    .font(.headline)

                if let selectedImageURL,
                   let uiImage = UIImage(contentsOfFile: selectedImageURL.path) {
                    ZStack(alignment: .topTrailing) {
                        Image(uiImage: uiImage)
                            .resizable()
                            .scaledToFit()
                            .frame(maxHeight: 220)
                            .frame(maxWidth: .infinity)
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                        Button {
                            self.selectedImageItem = nil
                            self.selectedImageURL = nil
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.title3)
                                .foregroundStyle(.white, .black.opacity(0.5))
                        }
                        .padding(8)
                    }
                } else {
                    TextEditor(text: $inputText)
                        .accessibilityIdentifier("translator_input")
                        .screenshotAutocorrectionDisabled()
                        .frame(minHeight: verticalSizeClass == .compact ? 60 : 150)
                        .padding(8)
                        .scrollContentBackground(.hidden)
                        .background(Color.white.opacity(0.02))
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                }

                HStack(spacing: 8) {
                    Button {
                        #if canImport(UIKit)
                        if let clip = UIPasteboard.general.string, !clip.isEmpty {
                            inputText += clip
                            selectedImageItem = nil
                            selectedImageURL = nil
                            selectedAudioURL = nil
                        }
                        #endif
                    } label: {
                        Image(systemName: "doc.on.clipboard")
                            .font(.system(size: 18, weight: .semibold))
                            .frame(width: 44, height: 44)
                    }
                    .featureActionIconButtonStyle()

                    Button {
                        ttsManager.toggleSpeaking(
                            inputText,
                            fallbackLanguage: settings.selectedLanguage,
                            key: "translator-input"
                        )
                    } label: {
                        Image(systemName: ttsManager.isSpeaking(key: "translator-input") ? "stop.fill" : "speaker.wave.2")
                            .font(.system(size: 18, weight: .semibold))
                            .frame(width: 44, height: 44)
                    }
                    .featureActionIconButtonStyle()
                    .disabled(inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                    if canUseAudioInput {
                        Button {
                            if audioRecorder.isRecording {
                                _ = audioRecorder.stopRecording()
                            } else {
                                Task { @MainActor in
                                    let isGemma4 = selectedModel?.isGemma4LiteRTLM ?? false
                                    let ext = isGemma4 ? "wav" : "m4a"
                                    let destination = persistentAudioStorageDirectory()
                                        .appendingPathComponent("translator_audio_\(UUID().uuidString)")
                                        .appendingPathExtension(ext)
                                    _ = await audioRecorder.startRecording(
                                        outputURL: destination,
                                        autoStopAfterSilence: false,
                                        isFloat32Wav: isGemma4
                                    ) { url in
                                        Task { @MainActor in
                                            selectedAudioURL = url
                                        }
                                    }
                                }
                            }
                        } label: {
                            Image(systemName: audioRecorder.isRecording ? "stop.fill" : "mic.fill")
                                .font(.system(size: 18, weight: .semibold))
                                .frame(width: 44, height: 44)
                        }
                        .featureActionIconButtonStyle()

                        Button {
                            showAudioImporter = true
                        } label: {
                            Image(systemName: "waveform.badge.plus")
                                .font(.system(size: 18, weight: .semibold))
                                .frame(width: 44, height: 44)
                        }
                        .featureActionIconButtonStyle()
                    }

                    if enableVision && (selectedModel?.supportsVision == true) {
                        PhotosPicker(selection: $selectedImageItem, matching: .images) {
                            Image(systemName: hasSelectedImage ? "photo.badge.plus" : "photo")
                                .font(.system(size: 18, weight: .semibold))
                                .frame(width: 44, height: 44)
                        }
                        .foregroundStyle(.white)
                        .background(
                            RoundedRectangle(cornerRadius: 10)
                                .fill(Color.white.opacity(0.08))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 10)
                                .stroke(Color.white.opacity(0.16), lineWidth: 1)
                        )
                    }

                    Spacer()
                }

                if let selectedAudioURL {
                    HStack(spacing: 10) {
                        AudioPlaybackButton(url: selectedAudioURL)
                        Text(selectedAudioURL.lastPathComponent)
                            .font(.subheadline)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(role: .destructive) {
                            self.selectedAudioURL = nil
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(10)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }
            }
            .padding(.horizontal)
            .padding(.vertical, 12)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.white.opacity(0.14), lineWidth: 1)
            )
            .padding(.horizontal)
            } output: {
            ScrollViewReader { scrollProxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(settings.localized("translator_result"))
                            .font(.headline)
                        if outputText.isEmpty {
                            Text("-")
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .frame(minHeight: 140, alignment: .topLeading)
                                .padding(10)
                                .background(.ultraThinMaterial)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                        } else {
                            RenderMessageSegments(displayContent: outputText)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .frame(minHeight: 140, alignment: .topLeading)
                                .padding(10)
                                .background(.ultraThinMaterial)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                                .accessibilityElement(children: .combine)
                                .accessibilityIdentifier("translator_output")
                                .automationValue(isTranslating ? "translating" : "done")
                        }
                        Color.clear.frame(height: 1).id("translator_bottom")

                        HStack(spacing: 8) {
                            Spacer()

                            Button {
                                ttsManager.toggleSpeaking(
                                    outputText,
                                    fallbackLanguage: settings.selectedLanguage,
                                    key: "translator-output"
                                )
                            } label: {
                                Image(systemName: ttsManager.isSpeaking(key: "translator-output") ? "stop.fill" : "speaker.wave.2")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                            }
                            .featureActionIconButtonStyle()
                            .disabled(outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                            Button {
                                #if canImport(UIKit)
                                UIPasteboard.general.string = outputText
                                #endif
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                        }
                        .featureActionIconButtonStyle()
                        .disabled(outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    }
                    .padding(.horizontal)
                }
                .onChange(of: outputText) { _, _ in
                    if isTranslating {
                        withAnimation { scrollProxy.scrollTo("translator_bottom", anchor: .bottom) }
                    }
                }
            }
            } footer: {
            if let errorMessage {
                Text(errorMessage)
                    .foregroundColor(.red)
                    .font(.caption)
                    .padding(.horizontal)
            }

            Spacer(minLength: 0)

            Button {
                toggleTranslate()
            } label: {
                HStack(spacing: 8) {
                    if isTranslating || isLoading {
                        ProgressView()
                            .tint(.white)
                            .scaleEffect(0.85)
                    } else {
                        Image(systemName: "network")
                            .font(.system(size: 12, weight: .bold))
                    }
                    Text(isLoading ? settings.localized("model_loading") : settings.localized("translator_translate"))
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 52)
            }
            .foregroundStyle(.white)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .disabled(isLoading || (!isTranslating && !inputHasContent))
            .accessibilityIdentifier("translator_translate_button")
            .padding(.horizontal)
            .padding(.bottom, 8)
            }
        }
        .onGeometryChange(for: Bool.self) { $0.size.width > $0.size.height } action: { isLandscapeLayout = $0 }
    }

    /// One row in portrait. In landscape it splits like the input/output columns
    /// below (at the iPhone Duo hinge): source and swap lead, target trails.
    @ViewBuilder
    private var languageBar: some View {
        if isLandscapeLayout {
            ApolloHingeSplit(alignment: .bottom, spacing: 0) {
                HStack(alignment: .bottom, spacing: 10) {
                    sourceLanguagePicker
                    swapLanguagesButton
                }
                .padding(.horizontal)
            } trailing: {
                targetLanguagePicker
                    .padding(.horizontal)
            }
        } else {
            HStack(spacing: 10) {
                sourceLanguagePicker
                swapLanguagesButton
                targetLanguagePicker
            }
            .padding(.horizontal)
        }
    }

    private var sourceLanguagePicker: some View {
            VStack(alignment: .leading, spacing: 6) {
                Text(settings.localized("translator_source_lang"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.white.opacity(0.7))

                Menu {
                    Button(settings.localized("lang_auto_detect")) {
                        autoDetectSource = true
                    }

                    ForEach(translatorLanguages) { language in
                        Button(settings.localized(language.localizationKey)) {
                            autoDetectSource = false
                            sourceLanguageCode = language.code
                        }
                    }
                } label: {
                    HStack {
                        Text(sourceLanguageLabel)
                            .lineLimit(1)
                        Spacer(minLength: 8)
                        Image(systemName: "chevron.down")
                            .font(.caption.weight(.semibold))
                    }
                    .font(.subheadline.weight(.semibold))
                    .frame(maxWidth: .infinity)
                    .frame(height: 44)
                    .padding(.horizontal, 12)
                }
                .featureActionIconButtonStyle(cornerRadius: 12)
            }
    }

    private var swapLanguagesButton: some View {
            Button {
                let oldSource = sourceLanguageCode
                sourceLanguageCode = targetLanguageCode
                targetLanguageCode = oldSource
            } label: {
                Image(systemName: "arrow.left.arrow.right")
                    .font(.system(size: 16, weight: .semibold))
                    .frame(width: 44, height: 44)
            }
            .featureActionIconButtonStyle(cornerRadius: 12)
            .disabled(autoDetectSource)
    }

    private var targetLanguagePicker: some View {
            VStack(alignment: .leading, spacing: 6) {
                Text(settings.localized("translator_target_lang"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.white.opacity(0.7))

                Menu {
                    ForEach(translatorLanguages) { language in
                        Button(settings.localized(language.localizationKey)) {
                            targetLanguageCode = language.code
                        }
                    }
                } label: {
                    HStack {
                        Text(targetLanguageLabel)
                            .lineLimit(1)
                        Spacer(minLength: 8)
                        Image(systemName: "chevron.down")
                            .font(.caption.weight(.semibold))
                    }
                    .font(.subheadline.weight(.semibold))
                    .frame(maxWidth: .infinity)
                    .frame(height: 44)
                    .padding(.horizontal, 12)
                }
                .featureActionIconButtonStyle(cornerRadius: 12)
            }
    }

    private func englishName(for language: TranslatorLanguage) -> String {
        translatorLanguageEnglishNames[language.code] ?? language.code
    }

    private func rawTranslateGemmaPrompt(source: TranslatorLanguage?, target: TranslatorLanguage, text: String) -> String {
        let trimmedText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let targetName = englishName(for: target)
        let targetCode = target.code.replacingOccurrences(of: "_", with: "-")
        
        if let source = source {
            let sourceName = englishName(for: source)
            let sourceCode = source.code.replacingOccurrences(of: "_", with: "-")
            return "You are a professional \(sourceName) (\(sourceCode)) to \(targetName) (\(targetCode)) translator. Respond ONLY with the translation, no preamble or commentary.\n\n\(trimmedText)"
        }

        return "You are a professional translator. Detect the source language and translate the following into \(targetName) (\(targetCode)). Respond ONLY with the translation, no preamble or commentary.\n\n\(trimmedText)"
    }

    private func buildPrompt() -> String {
        let trimmedInput = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        let source = autoDetectSource ? nil : sourceLanguage
        let targetCode = targetLanguage.code.replacingOccurrences(of: "_", with: "-")
        let targetName = englishName(for: targetLanguage)
        let isTranslateGemma = selectedModel.map(isTranslateGemmaModel) ?? false

        let hasAudio = selectedAudioURL != nil && canUseAudioInput
        let hasImage = selectedImageURL != nil && enableVision && !hasAudio

        let rawPromptText: String

        if hasAudio {
            if let source = source {
                let sourceName = englishName(for: source)
                let sourceCode = source.code.replacingOccurrences(of: "_", with: "-")
                rawPromptText = "Transcribe the spoken audio in \(sourceName) (\(sourceCode)) and translate it into \(targetName) (\(targetCode)). Respond ONLY with the translated \(targetName) text and no commentary."
            } else {
                rawPromptText = "Transcribe the spoken audio and translate it into \(targetName) (\(targetCode)). Respond ONLY with the translated \(targetName) text and no commentary."
            }
        } else if hasImage {
            let srcPart: String
            if let source = source {
                let srcName = englishName(for: source)
                let srcCode = source.code.replacingOccurrences(of: "_", with: "-")
                srcPart = "You are a professional \(srcName) (\(srcCode)) to \(targetName) (\(targetCode)) translator. Your goal is to accurately convey the meaning and nuances of the original \(srcName) text while adhering to \(targetName) grammar, vocabulary, and cultural sensitivities.\nPlease translate the \(srcName) text in the provided image into \(targetName). Produce only the \(targetName) translation, without any additional explanations, alternatives or commentary. Focus only on the text, do not output where the text is located, surrounding objects or any other explanation about the picture. Ignore symbols, pictogram, and arrows!"
            } else {
                srcPart = "You are a professional translator. Your goal is to accurately convey the meaning and nuances of the original text while adhering to \(targetName) grammar, vocabulary, and cultural sensitivities.\nPlease translate the text in the provided image into \(targetName). Produce only the \(targetName) translation, without any additional explanations, alternatives or commentary. Focus only on the text, do not output where the text is located, surrounding objects or any other explanation about the picture. Ignore symbols, pictogram, and arrows!"
            }
            let extra = trimmedInput.isEmpty ? "" : "\n\(trimmedInput)"
            rawPromptText = srcPart + extra
        } else if !isTranslateGemma {
            if let source = source {
                let sourceName = englishName(for: source)
                let sourceCode = source.code.replacingOccurrences(of: "_", with: "-")
                rawPromptText = "You are a professional translator. Translate the following \(sourceName) (\(sourceCode)) text into \(targetName) (\(targetCode)). Preserve meaning and nuance. Respond with only the translated \(targetName) text and no commentary.\n\n\(trimmedInput)"
            } else {
                rawPromptText = "You are a professional translator. Detect the source language and translate the following text into \(targetName) (\(targetCode)). Preserve meaning and nuance. Respond with only the translated \(targetName) text and no commentary.\n\n\(trimmedInput)"
            }
        } else {
            rawPromptText = rawTranslateGemmaPrompt(source: source, target: targetLanguage, text: trimmedInput)
        }

        if let model = selectedModel, model.name.localizedCaseInsensitiveContains("gemma") {
            if !rawPromptText.contains("<start_of_turn>") {
                return "<start_of_turn>user\n\(rawPromptText)<end_of_turn>\n<start_of_turn>model\n"
            }
        }

        return rawPromptText
    }

    private func ensureModelLoaded(force: Bool) async {
        guard let model = selectedModel else {
            errorMessage = settings.localized("scam_detector_load_model")
            return
        }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.translator)

        isLoading = true
        defer { isLoading = false }

        let modelContextCap = contextLimitForFeatureModel(model)
        let effectiveContext = min(max(1, Int(maxTokens)), modelContextCap)

        llm.maxTokens = min(Int(maxTokens), effectiveContext)
        llm.contextWindow = effectiveContext
        llm.temperature = 0.2
        llm.topP = 0.8
        llm.enableVision = enableVision
        llm.enableAudio = enableAudio && (selectedModel?.supportsAudio == true)
        llm.enableThinking = false

        // Another model, or this one loaded with other settings (AI Chat's or another feature's).
        let shouldReload = force || llm.needsLoad(model)

        do {
            if shouldReload {
                try await llm.loadModel(model)
            }
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func sanitizeTranslatorOutput(_ text: String) -> String {
        let base = sanitizeModelOutputText(text)
        let markers = [
            "\nuser:",
            "\nassistant:",
            "\nUser:",
            "\nAssistant:",
            "\n\nuser:",
            "\n\nassistant:",
            "\n\nUser:",
            "\n\nAssistant:",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|turn|>",
            "<|im_start|>",
            "<|im_end|>"
        ]
        var result = base
        for marker in markers {
            if let range = result.range(of: marker) {
                result = String(result[..<range.lowerBound])
            }
        }
        if result.hasPrefix("assistant:\n") {
            result = String(result.dropFirst("assistant:\n".count))
        } else if result.hasPrefix("Assistant:\n") {
            result = String(result.dropFirst("Assistant:\n".count))
        } else if result.hasPrefix("assistant:") {
            result = String(result.dropFirst("assistant:".count))
        } else if result.hasPrefix("Assistant:") {
            result = String(result.dropFirst("Assistant:".count))
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func toggleTranslate() {
        dismissKeyboard()

        if isTranslating {
            generationTask?.cancel()
            generationTask = nil
            isTranslating = false
            return
        }

        #if DEBUG
        // Screenshot automation: show the current app language's injected translation (no model).
        if isInjectingResult {
            isTranslating = true
            outputText = ""
            generationTask = Task {
                try? await Task.sleep(nanoseconds: ScreenshotHooks.injectedResultDelay)
                outputText = ScreenshotHooks.injectedLiveTranslatorTurn(for: settings.selectedLanguage)?.reply ?? ""
                isTranslating = false
                generationTask = nil
            }
            return
        }
        #endif

        generationTask = Task {
            guard inputHasContent else { return }

            if selectedImageURL != nil,
               enableVision,
               let model = selectedModel,
               !translatorHasDownloadedVisionProjector(for: model) {
                errorMessage = String(format: settings.localized("translator_missing_vision_projector"), model.name)
                return
            }

            await ensureModelLoaded(force: false)
            guard llm.isLoaded else { return }

            isTranslating = true
            outputText = ""

            do {
                let effectiveAudioURL = canUseAudioInput ? selectedAudioURL : nil
                let effectiveImageURL = (enableVision && effectiveAudioURL == nil) ? selectedImageURL : nil
                try await llm.generate(
                    prompt: buildPrompt(),
                    imageURL: effectiveImageURL,
                    audioURL: effectiveAudioURL,
                    maxTokensOverride: 512,
                    stopSequences: [
                        "<turn|>",
                        "<|turn>user\n",
                        "<|turn>system\n",
                        "<|turn>model\n",
                        "<end_of_turn>",
                        "<start_of_turn>",
                        "<|im_start|>",
                        "<|im_end|>",
                        "<|eot_id|>",
                        "</s>",
                        "<eos>"
                    ]
                ) { text, _, _ in
                    Task { @MainActor in
                        outputText = sanitizeTranslatorOutput(text)
                    }
                }
            } catch is CancellationError {
                // User cancelled translation.
            } catch {
                errorMessage = error.localizedDescription
            }

            isTranslating = false
            generationTask = nil
        }
    }
}

struct ScamDetectorScreen: View {
    @EnvironmentObject var settings: AppSettings
    @ObservedObject private var ttsManager = OnDeviceTtsManager.shared
    @AppStorage("feature_scam_model_name") private var selectedModelName: String = ""
    @State private var maxTokens: Double = 4096

    private func loadScamContextWindow(for modelName: String) -> Double {
        let key = "feature_scam_max_tokens_\(modelName)"
        let val = UserDefaults.standard.double(forKey: key)
        if val > 0 {
            return val
        }
        if let model = selectedFeatureModel(named: modelName) {
            let cap = contextLimitForFeatureModel(model)
            return Double(min(4096, cap))
        }
        return 4096
    }

    private func saveScamContextWindow(value: Double, for modelName: String) {
        let key = "feature_scam_max_tokens_\(modelName)"
        UserDefaults.standard.set(value, forKey: key)
    }
    @AppStorage("feature_scam_enable_thinking") private var enableThinking: Bool = true
    @AppStorage("feature_scam_enable_vision") private var enableVision: Bool = true
    @State private var inputText: String = ""
    @State private var outputText: String = ""
    @State private var isLoading = false
    @State private var isAnalyzing = false
    @State private var isFetchingURL = false
    @State private var showSettings = false
    @State private var errorMessage: String?
    @State private var selectedImageItem: PhotosPickerItem?
    @State private var selectedImageURL: URL?
    @State private var generationTask: Task<Void, Never>?

    let onNavigateBack: () -> Void

    @ObservedObject private var llm = LLMBackend.shared

    var body: some View {
        Group {
            if selectedModelName.isEmpty {
                VStack(spacing: 12) {
                    Image(systemName: "shield.lefthalf.filled")
                        .font(.system(size: 48, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text(settings.localized("scam_detector_load_model"))
                        .font(.title3.weight(.bold))
                    Text(settings.localized("scam_detector_load_model_desc"))
                        .font(.subheadline)
                        .foregroundStyle(.white.opacity(0.7))
                        .multilineTextAlignment(.center)
                        .padding(.horizontal)
                    Button {
                        showSettings = true
                    } label: {
                        HStack {
                            Spacer()
                            Text(settings.localized("feature_settings_title"))
                            Spacer()
                        }
                        .frame(height: 50)
                        .contentShape(Rectangle())
                    }
                    .frame(maxWidth: 260)
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ApolloInputOutputLayout(spacing: 14) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(settings.localized("scam_detector_input_label"))
                            .font(.headline)

                        TextEditor(text: $inputText)
                            .accessibilityIdentifier("scam_input")
                            .frame(minHeight: 150)
                            .padding(8)
                            .scrollContentBackground(.hidden)
                            .background(Color.white.opacity(0.02))
                            .clipShape(RoundedRectangle(cornerRadius: 12))

                        HStack(spacing: 8) {
                            Button {
                                #if canImport(UIKit)
                                if let clip = UIPasteboard.general.string, !clip.isEmpty {
                                    inputText += clip
                                }
                                #endif
                            } label: {
                                Image(systemName: "doc.on.clipboard")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                            }
                            .featureActionIconButtonStyle()

                            if enableVision {
                                PhotosPicker(selection: $selectedImageItem, matching: .images) {
                                    Image(systemName: "photo")
                                        .font(.system(size: 18, weight: .semibold))
                                        .frame(width: 44, height: 44)
                                }
                                .foregroundStyle(.white)
                                .background(
                                    RoundedRectangle(cornerRadius: 10)
                                        .fill(Color.white.opacity(0.08))
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10)
                                        .stroke(Color.white.opacity(0.16), lineWidth: 1)
                                )
                            }

                            Button {
                                ttsManager.toggleSpeaking(
                                    getDisplayContentWithoutThinking(outputText),
                                    fallbackLanguage: settings.selectedLanguage,
                                    key: "scam-detector-output"
                                )
                            } label: {
                                Image(systemName: ttsManager.isSpeaking(key: "scam-detector-output") ? "stop.fill" : "speaker.wave.2")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                            }
                            .featureActionIconButtonStyle()
                            .disabled(outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                            Button {
                                #if canImport(UIKit)
                                UIPasteboard.general.string = getDisplayContentWithoutThinking(outputText)
                                #endif
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(.system(size: 18, weight: .semibold))
                                    .frame(width: 44, height: 44)
                            }
                            .featureActionIconButtonStyle()
                            .disabled(outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                            Spacer()
                        }

                                if enableVision,
                                    let selectedImageURL,
                           let uiImage = UIImage(contentsOfFile: selectedImageURL.path) {
                            ZStack(alignment: .topTrailing) {
                                Image(uiImage: uiImage)
                                    .resizable()
                                    .scaledToFit()
                                    .frame(maxHeight: 180)
                                    .frame(maxWidth: .infinity)
                                    .clipShape(RoundedRectangle(cornerRadius: 10))
                                Button {
                                    self.selectedImageURL = nil
                                    self.selectedImageItem = nil
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .font(.title3)
                                        .foregroundStyle(.white, .black.opacity(0.5))
                                }
                                .padding(8)
                            }
                        }
                    }
                    .padding(.horizontal)
                    .padding(.vertical, 12)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16)
                            .stroke(Color.white.opacity(0.14), lineWidth: 1)
                    )
                    .padding(.horizontal)

                    if isFetchingURL {
                        HStack(spacing: 8) {
                            ProgressView()
                            Text(settings.localized("scam_detector_fetching_url"))
                                .font(.subheadline)
                                .foregroundStyle(.white.opacity(0.68))
                            Spacer()
                        }
                        .padding(.horizontal)
                    }
                } output: {
                    ScrollViewReader { scrollProxy in
                        ScrollView {
                            VStack(alignment: .leading, spacing: 8) {
                                Text(settings.localized("scam_detector_result"))
                                    .font(.headline)
                                if outputText.isEmpty {
                                    Text("-")
                                        .textSelection(.enabled)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .frame(minHeight: 140, alignment: .topLeading)
                                        .padding(10)
                                        .background(.ultraThinMaterial)
                                        .clipShape(RoundedRectangle(cornerRadius: 12))
                                } else {
                                    ThinkingAwareResultContent(
                                        content: outputText,
                                        isGenerating: isAnalyzing,
                                        preferThinkingWhileStreaming: enableThinking
                                            && (selectedFeatureModel(named: selectedModelName)?.supportsThinking == true)
                                            && supportsUnmarkedStreamingThinkingHeuristic(forModelNamed: selectedModelName)
                                    )
                                    .frame(minHeight: 140, alignment: .topLeading)
                                    .padding(10)
                                    .background(.ultraThinMaterial)
                                    .clipShape(RoundedRectangle(cornerRadius: 12))
                                    .accessibilityElement(children: .combine)
                                    .accessibilityIdentifier("scam_output")
                                    .automationValue(isAnalyzing ? "generating" : "done")
                                }
                                if !outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                    HStack {
                                        Spacer()
                                        Button {
                                            #if canImport(UIKit)
                                            UIPasteboard.general.string = getDisplayContentWithoutThinking(outputText)
                                            #endif
                                        } label: {
                                            Image(systemName: "doc.on.doc")
                                                .font(.system(size: 14, weight: .semibold))
                                                .foregroundColor(.white.opacity(0.6))
                                                .padding(8)
                                                .background(Color.white.opacity(0.08))
                                                .clipShape(RoundedRectangle(cornerRadius: 8))
                                        }
                                    }
                                }
                                Color.clear.frame(height: 1).id("scam_detector_bottom")
                            }
                            .padding(.horizontal)
                        }
                        .onChange(of: outputText) { _, _ in
                            if isAnalyzing {
                                withAnimation { scrollProxy.scrollTo("scam_detector_bottom", anchor: .bottom) }
                            }
                        }
                    }
                } footer: {
                    if let errorMessage {
                        Text(errorMessage)
                            .foregroundColor(.red)
                            .font(.caption)
                            .padding(.horizontal)
                    }

                    Spacer(minLength: 0)

                    Button {
                        toggleAnalyze()
                    } label: {
                        HStack(spacing: 8) {
                            if isAnalyzing || isLoading {
                                ProgressView()
                                    .tint(.white)
                                    .scaleEffect(0.85)
                            } else {
                                Image(systemName: "shield.lefthalf.filled")
                                    .font(.system(size: 12, weight: .bold))
                            }
                            Text(isLoading ? settings.localized("model_loading") : settings.localized("scam_detector_analyze"))
                                .lineLimit(1)
                        }
                        .frame(maxWidth: .infinity)
                        .frame(height: 52)
                    }
                    .accessibilityIdentifier("scam_analyze_button")
                    .foregroundStyle(.white)
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                    .disabled(isLoading)
                    .padding(.horizontal)
                    .padding(.bottom, 8)
                }
            }
        }
        .navigationTitle(settings.localized("scam_detector_title"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .simultaneousGesture(TapGesture().onEnded { dismissKeyboard() })
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    generationTask?.cancel()
                    llm.unloadModel()
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: { Image(systemName: "slider.horizontal.3") }
                    .accessibilityIdentifier("feature_settings_button")
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: $enableThinking,
                enableVision: $enableVision,
                enableAudio: nil,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: true,
                visionToggleTitleKey: "scam_detector_enable_vision",
                audioToggleTitleKey: nil,
                visionAvailableCheck: hasDownloadedVisionProjector,
                writingMode: nil,
                modelFilter: isNonTranslatorFeatureModel,
                onLoad: { await ensureModelLoaded(force: false) },
                onUnload: { llm.unloadModel() },
                showsThinkingToggle: true,
                settingsScope: ModelSettingsScope.scamDetector
            )
            .environmentObject(settings)
        }
        .onAppear {
            Task {
                let available = downloadableFeatureModels().filter(isNonTranslatorFeatureModel)
                if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                    selectedModelName = available.first?.name ?? ""
                }
                maxTokens = loadScamContextWindow(for: selectedModelName)
            }
        }
        .onChange(of: selectedModelName) { _, newModelName in
            maxTokens = loadScamContextWindow(for: newModelName)
        }
        .onChange(of: maxTokens) { _, newValue in
            saveScamContextWindow(value: newValue, for: selectedModelName)
        }
        .onChange(of: selectedImageItem) { _, item in
            guard let item else { selectedImageURL = nil; return }
            Task {
                if let sourceURL = try? await item.loadTransferable(type: URL.self) {
                    selectedImageURL = sourceURL
                    return
                }
                if let data = try? await item.loadTransferable(type: Data.self) {
                    let temp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString).appendingPathExtension("jpg")
                    try? data.write(to: temp)
                    selectedImageURL = temp
                }
            }
        }
        .onChange(of: enableVision) { _, isEnabled in
            if !isEnabled {
                selectedImageItem = nil
                selectedImageURL = nil
            }
        }
        .onDisappear {
            generationTask?.cancel()
            llm.unloadModel()
        }
    }

    private func buildAnalysisRequest(content: String, hasImage: Bool) -> (systemPrompt: String, prompt: String) {
        if hasImage && !content.isEmpty {
            let systemPrompt = """
            You are a scam detection expert. Analyze BOTH the provided image AND the text content below for potential scams, fraud, phishing attempts, or suspicious activity.

            **Instructions:**
            - Carefully examine the image for any suspicious elements, fake logos, misleading graphics, or scam indicators
            - Cross-reference the text content with what's shown in the image
            - Look for inconsistencies between the image and text
            - Check if the image appears to be a screenshot of a phishing message, fake website, or fraudulent offer

            Please provide a comprehensive analysis covering:
            1. **Risk Level**: Low, Medium, High, or Critical
            2. **Red Flags in Image**: List any suspicious visual elements (fake logos, poor quality graphics, misleading layouts, etc.)
            3. **Red Flags in Text**: List any suspicious text elements (urgency tactics, too-good-to-be-true offers, suspicious links, impersonation, poor grammar, etc.)
            4. **Consistency Check**: Do the image and text align? Are there contradictions?
            5. **Legitimacy Indicators**: Any signs suggesting it might be legitimate
            6. **Verdict**: Is this likely a scam? Explain your reasoning based on BOTH the image and text.
            7. **Recommendations**: What should the user do?

            Be thorough and specific in your analysis. If you detect a scam, clearly state it. If it appears legitimate, explain why.
            """
            let prompt = """
            **Text content to analyze:**
            \(content)
            """
            return (systemPrompt, prompt)
        }

        if hasImage {
            let systemPrompt = """
            You are a scam detection expert. Analyze the provided image for potential scams, fraud, phishing attempts, or suspicious activity.

            **Instructions:**
            - Carefully examine the image for any suspicious elements, fake logos, misleading graphics, or scam indicators
            - Check if the image appears to be a screenshot of a phishing message, fake website, or fraudulent offer
            - Look for common scam tactics in the visual content

            Please provide a comprehensive analysis covering:
            1. **Risk Level**: Low, Medium, High, or Critical
            2. **Visual Red Flags**: List any suspicious elements in the image (fake logos, poor quality graphics, misleading layouts, urgency messages, too-good-to-be-true offers, etc.)
            3. **Legitimacy Indicators**: Any visual signs suggesting it might be legitimate
            4. **Verdict**: Is this likely a scam? Explain your reasoning based on the image.
            5. **Recommendations**: What should the user do?

            Be thorough and specific in your analysis. If you detect a scam, clearly state it. If it appears legitimate, explain why.
            """
            return (systemPrompt, "Analyze the provided image for potential scams, fraud, phishing attempts, or suspicious activity.")
        }

        let systemPrompt = """
        You are a scam detection expert. Analyze the following content for potential scams, fraud, phishing attempts, or suspicious activity.

        IMPORTANT: Respond in the same language as the input content. Match the language of the content in the image.

        Please provide a comprehensive analysis covering:
        1. **Risk Level**: Low, Medium, High, or Critical
        2. **Red Flags**: List any suspicious elements (urgency tactics, too-good-to-be-true offers, suspicious links, impersonation, poor grammar, etc.)
        3. **Legitimacy Indicators**: Any signs suggesting it might be legitimate
        4. **Verdict**: Is this likely a scam? Explain your reasoning.
        5. **Recommendations**: What should the user do?

        Be thorough and specific in your analysis. If you detect a scam, clearly state it. If it appears legitimate, explain why.
        """
        let prompt = """
        Content to analyze:
        \(content)
        """
        return (systemPrompt, prompt)
    }

    private func detectFirstURL(in text: String) -> String? {
        let pattern = #"https?://[^\s]+"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let urlRange = Range(match.range, in: text) else { return nil }
        return String(text[urlRange])
    }

    private func extractTextFromHTML(_ html: String) -> String {
        var cleaned = html.replacingOccurrences(of: #"<script[^>]*>.*?</script>"#, with: "", options: [.regularExpression, .caseInsensitive])
        cleaned = cleaned.replacingOccurrences(of: #"<style[^>]*>.*?</style>"#, with: "", options: [.regularExpression, .caseInsensitive])
        cleaned = cleaned.replacingOccurrences(of: #"<[^>]*>"#, with: " ", options: .regularExpression)
        cleaned = cleaned
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&nbsp;", with: " ")
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return String(cleaned.prefix(3000))
    }

    private func fetchURLContent(_ urlString: String) async -> String {
        guard let url = URL(string: urlString) else { return "" }
        var request = URLRequest(url: url)
        request.timeoutInterval = 15
        request.setValue("Mozilla/5.0", forHTTPHeaderField: "User-Agent")
        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            let html = String(data: data, encoding: .utf8) ?? ""
            return extractTextFromHTML(html)
        } catch {
            return ""
        }
    }

    private func ensureModelLoaded(force: Bool) async {
        guard let model = selectedFeatureModel(named: selectedModelName) else {
            errorMessage = settings.localized("scam_detector_no_model")
            return
        }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.scamDetector)
        isLoading = true
        defer { isLoading = false }

        let modelContextCap = contextLimitForFeatureModel(model)
        let effectiveContext = min(max(1, Int(maxTokens)), modelContextCap)

        llm.maxTokens = min(Int(maxTokens), effectiveContext)
        llm.contextWindow = effectiveContext
        llm.enableVision = enableVision
        llm.enableAudio = false
        let isGranite42 = selectedModelName.lowercased().contains("granite-4.2") || selectedModelName.lowercased().contains("granite 4.2")
        llm.enableThinking = isGranite42 ? false : enableThinking

        // Another model, or this one loaded with other settings (AI Chat's or another feature's).
        let shouldReload = force || llm.needsLoad(model)

        do {
            if shouldReload {
                try await llm.loadModel(model)
            }
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func toggleAnalyze() {
        dismissKeyboard()

        if isAnalyzing {
            generationTask?.cancel()
            generationTask = nil
            isAnalyzing = false
            return
        }

        generationTask = Task {
            await ensureModelLoaded(force: false)
            guard llm.isLoaded else { return }

            isAnalyzing = true
            outputText = ""

            var contentToAnalyze = inputText.trimmingCharacters(in: .whitespacesAndNewlines)

            if let url = detectFirstURL(in: contentToAnalyze) {
                isFetchingURL = true
                let fetchedContent = await fetchURLContent(url)
                isFetchingURL = false
                if !fetchedContent.isEmpty {
                    let additionalContext = contentToAnalyze.replacingOccurrences(of: url, with: "").trimmingCharacters(in: .whitespacesAndNewlines)
                    contentToAnalyze = """
                    URL: \(url)

                    Content from URL:
                    \(fetchedContent)

                    \(!additionalContext.isEmpty ? "Additional context: \(additionalContext)" : "")
                    """
                }
            }

            if contentToAnalyze.isEmpty && selectedImageURL == nil {
                errorMessage = settings.localized("scam_detector_input_hint")
                isAnalyzing = false
                generationTask = nil
                return
            }

            do {
                let hasImage = selectedImageURL != nil && enableVision
                let analysisRequest = buildAnalysisRequest(content: contentToAnalyze, hasImage: hasImage)
                let effectiveImageURL = enableVision ? selectedImageURL : nil
                try await llm.generate(
                    prompt: analysisRequest.prompt,
                    imageURL: effectiveImageURL,
                    systemPrompt: analysisRequest.systemPrompt
                ) { text, _, _ in
                    Task { @MainActor in
                        outputText = sanitizeModelOutputText(text)
                    }
                }
            } catch {
                errorMessage = error.localizedDescription
            }

            isAnalyzing = false
            isFetchingURL = false
            generationTask = nil
        }
    }
}

private struct VibeChatMessage: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    let role: String
    var text: String
}

private struct VibeChatSession: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var title: String
    var messages: [VibeChatMessage] = []
}

private struct VibeChatSessionChip: View {
    let title: String
    let isSelected: Bool
    let canDelete: Bool
    let onSelect: () -> Void
    let onDelete: () -> Void

    var body: some View {
        HStack(spacing: 6) {
            Button(action: onSelect) {
                Text(title)
                    .font(.caption.weight(.semibold))
                    .lineLimit(1)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
            }

            Button(action: onDelete) {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .bold))
                    .frame(width: 20, height: 20)
            }
            .disabled(!canDelete)
        }
        .foregroundStyle(.white)
        .background(
            Capsule(style: .continuous)
                .fill(isSelected ? Color.white.opacity(0.16) : Color.white.opacity(0.10))
        )
        .overlay(
            Capsule(style: .continuous)
                .stroke(Color.white.opacity(isSelected ? 0.22 : 0.14), lineWidth: 1)
        )
    }
}

private struct VibeFileChip: View {
    let title: String
    let isSelected: Bool
    let canDelete: Bool
    let onSelect: () -> Void
    let onDelete: () -> Void

    var body: some View {
        HStack(spacing: 6) {
            Button(action: onSelect) {
                Text(title)
                    .font(.caption.weight(.semibold))
                    .lineLimit(1)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
            }

            Button(action: onDelete) {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .bold))
                    .frame(width: 20, height: 20)
            }
            .disabled(!canDelete)
        }
        .foregroundStyle(.white)
        .background(
            Capsule(style: .continuous)
                .fill(isSelected ? Color.white.opacity(0.16) : Color.white.opacity(0.10))
        )
        .overlay(
            Capsule(style: .continuous)
                .stroke(Color.white.opacity(isSelected ? 0.22 : 0.14), lineWidth: 1)
        )
    }
}

private struct WorkspaceFilesSheet: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss

    let folderURL: URL?
    let onPickFolder: () -> Void
    let onOpenFile: (URL) -> Void

    @State private var files: [URL] = []

    var body: some View {
        NavigationView {
            ZStack {
                ApolloLiquidBackground()

                List {
                    Section {
                        Button {
                            dismiss()
                            onPickFolder()
                        } label: {
                            Label("Select different folder", systemImage: "folder.badge.plus")
                        }
                    }

                    Section("Files") {
                        if files.isEmpty {
                            Text("No files found in this folder.")
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(files, id: \.path) { url in
                                Button {
                                    onOpenFile(url)
                                } label: {
                                    HStack {
                                        Image(systemName: "doc.text")
                                        Text(url.lastPathComponent)
                                            .lineLimit(1)
                                        Spacer()
                                    }
                                }
                            }
                        }
                    }
                }
                .scrollContentBackground(.hidden)
            }
            .navigationTitle("Files")
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button(settings.localized("done")) { dismiss() }
                }
            }
            .task {
                refreshFiles()
            }
        }
    }

    private func refreshFiles() {
        guard let folderURL else {
            files = []
            return
        }

        #if canImport(UIKit)
        let didStart = folderURL.startAccessingSecurityScopedResource()
        defer {
            if didStart {
                folderURL.stopAccessingSecurityScopedResource()
            }
        }
        #endif

        let allowedExtensions: Set<String> = [
            "txt", "md",
            "py", "js", "ts", "java", "kt", "go", "rs", "cpp", "cc", "cxx", "c", "cs", "swift",
            "html", "htm", "css", "php", "rb", "lua", "sh", "bash", "zsh", "sql",
            "json", "yaml", "yml"
        ]

        let enumerator = FileManager.default.enumerator(at: folderURL, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles, .skipsPackageDescendants])
        var collected: [URL] = []
        while let url = enumerator?.nextObject() as? URL {
            let ext = url.pathExtension.lowercased()
            if allowedExtensions.contains(ext) {
                collected.append(url)
            }
        }
        files = collected.sorted(by: { $0.lastPathComponent.lowercased() < $1.lastPathComponent.lowercased() })
    }
}

struct VibeCoderScreen: View {
    @EnvironmentObject var settings: AppSettings
    @AppStorage("feature_vibecoder_model_name") private var selectedModelName: String = ""
    @State private var maxTokens: Double = 4096

    private func loadVibecoderContextWindow(for modelName: String) -> Double {
        let key = "feature_vibecoder_max_tokens_\(modelName)"
        let val = UserDefaults.standard.double(forKey: key)
        if val > 0 {
            return val
        }
        if let model = selectedFeatureModel(named: modelName) {
            let cap = contextLimitForFeatureModel(model)
            return Double(min(4096, cap))
        }
        return 4096
    }

    private func saveVibecoderContextWindow(value: Double, for modelName: String) {
        let key = "feature_vibecoder_max_tokens_\(modelName)"
        UserDefaults.standard.set(value, forKey: key)
    }
    @AppStorage("feature_vibecoder_enable_thinking") private var enableThinking: Bool = true
    @AppStorage("feature_vibecoder_folder_bookmark") private var folderBookmark: Data = Data()
    @AppStorage("feature_vibecoder_chat_sessions_data") private var chatSessionsData: Data = Data()
    @AppStorage("feature_vibecoder_active_chat_session_id") private var activeChatSessionIdRaw: String = ""
    @AppStorage("feature_vibecoder_current_file_relative_path") private var currentFileRelativePath: String = ""
    @State private var generatedCode: String = ""
    @State private var chatInput: String = ""
    @State private var chatSessions: [VibeChatSession] = [VibeChatSession(title: "Chat 1")]
    @State private var activeChatSessionId: UUID = UUID()
    @State private var workspaceFolderURL: URL?
    @State private var currentFileURL: URL?
    @State private var currentFileName: String?
    @State private var showWorkspaceFolderPicker = false
    @State private var isUnfolded = false
    @State private var showCreateFileDialog = false
    @State private var newFileNameInput = ""
    @State private var isLoading = false
    @State private var isGenerating = false
    @State private var showSettings = false
    @State private var errorMessage: String?
    @State private var generationTask: Task<Void, Never>?
    @State private var streamTick: Int = 0
    @State private var lastStreamTickTime: Double = 0
    @State private var debouncedAutosaveTask: Task<Void, Never>?
    @State private var workspaceFiles: [URL] = []
    @State private var pendingDeleteChatId: UUID?
    @State private var pendingDeleteFileURL: URL?

    private enum VibeFocusField: Hashable {
        case chat
        case editor
    }

    @FocusState private var focusedField: VibeFocusField?

    let onNavigateBack: () -> Void

    @ObservedObject private var llm = LLMBackend.shared

    private var isSelectedModelMuseGlimmer: Bool {
        selectedFeatureModel(named: selectedModelName)?.chatTemplateFamily == .museGlimmer
    }

    private var isSelectedModelGranite42: Bool {
        let name = selectedModelName.lowercased()
        return name.contains("granite-4.2") || name.contains("granite 4.2")
    }

    private var effectiveEnableThinking: Bool {
        enableThinking && !isSelectedModelMuseGlimmer && !isSelectedModelGranite42
    }

    private var preferThinkingWhileStreaming: Bool {
        effectiveEnableThinking
            && (selectedFeatureModel(named: selectedModelName)?.supportsThinking == true)
            && supportsUnmarkedStreamingThinkingHeuristic(forModelNamed: selectedModelName)
    }

    private var hasFileSession: Bool {
        !(currentFileName ?? "").isEmpty
    }

    private var hasWorkspaceFolder: Bool {
        workspaceFolderURL != nil
    }

    private var sendButtonIconName: String {
        isGenerating ? "xmark" : "paperplane.fill"
    }

    private var isSendButtonDisabled: Bool {
        (!isGenerating && chatInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) || !hasFileSession || isLoading
    }

    private var activeMessages: [VibeChatMessage] {
        guard let idx = chatSessions.firstIndex(where: { $0.id == activeChatSessionId }) else {
            return chatSessions.first?.messages ?? []
        }
        return chatSessions[idx].messages
    }

    private var contextWindowCap: Double {
        let configuredCap = Double(max(1, llm.contextWindow))
        if let loadedContextWindow = llm.loadedContextWindow {
            return Double(max(1, loadedContextWindow))
        }
        return configuredCap
    }

    private var contextBudgetForRing: Double {
        contextWindowCap
    }

    private var approximateContextTokensUsed: Double {
        // Thinking counts too: the model generates it into the same context window as the
        // answer, so the ring and the reset check include it, also while it is still streaming.
        let activeTextChars = activeMessages.reduce(0) { acc, msg in acc + msg.text.count }
        let codeChars = generatedCode.count
        let inputChars = chatInput.count
        let totalChars = activeTextChars + codeChars + inputChars
        let estimatedTokens = Double(totalChars) / 4.0
        return max(0, estimatedTokens)
    }

    private var contextUsageFractionRaw: Double {
        guard contextBudgetForRing > 0 else { return 0 }
        return min(max(approximateContextTokensUsed / contextBudgetForRing, 0), 1)
    }

    private var contextUsageFractionDisplay: Double {
        if approximateContextTokensUsed <= 0 {
            return 0
        }
        return min(max(contextUsageFractionRaw, 0.02), 1)
    }

    private var contextUsageLabel: String {
        if approximateContextTokensUsed > 0 {
            return "\(max(1, Int((contextUsageFractionRaw * 100).rounded())))%"
        }
        return "0%"
    }

    private var isContextBudgetExceededForSession: Bool {
        contextUsageFractionRaw >= 0.995
    }

    private var deleteChatAlertBinding: Binding<Bool> {
        Binding(
            get: { pendingDeleteChatId != nil },
            set: { if !$0 { pendingDeleteChatId = nil } }
        )
    }

    private var deleteFileAlertBinding: Binding<Bool> {
        Binding(
            get: { pendingDeleteFileURL != nil },
            set: { if !$0 { pendingDeleteFileURL = nil } }
        )
    }

    private func scrollToLast(proxy: ScrollViewProxy) {
        guard let last = activeMessages.last else { return }
        withAnimation(.linear(duration: 0.08)) {
            proxy.scrollTo(last.id, anchor: .bottom)
        }
    }

    private func scheduleAutosave() {
        debouncedAutosaveTask?.cancel()
        debouncedAutosaveTask = Task {
            try? await Task.sleep(nanoseconds: 450_000_000)
            if Task.isCancelled { return }
            await MainActor.run {
                saveCurrentFile(silent: true)
            }
        }
    }

    private func stopPreviewServer() {
        Task { await LocalHTMLPreviewServer.shared.stop() }
    }

    @ViewBuilder
    private var emptyModelView: some View {
        VStack(spacing: 12) {
            Image(systemName: "curlybraces.square")
                .font(.system(size: 48, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(settings.localized("scam_detector_load_model"))
                .font(.title3.weight(.bold))
            Text(settings.localized("scam_detector_load_model_desc"))
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .padding(.horizontal)
            Button {
                showSettings = true
            } label: {
                HStack {
                    Spacer()
                    Text(settings.localized("feature_settings_title"))
                    Spacer()
                }
                .frame(height: 50)
                .contentShape(Rectangle())
            }
            .frame(maxWidth: 260)
            .liquidGlassPrimaryButton(cornerRadius: 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var noFolderView: some View {
        VStack(spacing: 12) {
            Image(systemName: "folder.fill")
                .font(.system(size: 48, weight: .semibold))
                .foregroundStyle(.secondary)

            Text(settings.localized("vibe_coder_select_folder_title"))
                .font(.title3.weight(.bold))
                .multilineTextAlignment(.center)

            Text(settings.localized("vibe_coder_select_folder_desc"))
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .padding(.horizontal)

            Button {
                showWorkspaceFolderPicker = true
            } label: {
                HStack {
                    Spacer()
                    Text(settings.localized("vibe_coder_open_folder"))
                    Spacer()
                }
                .frame(height: 50)
                .contentShape(Rectangle())
            }
            .frame(maxWidth: 260)
            .liquidGlassPrimaryButton(cornerRadius: 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var workspaceView: some View {
        VStack(spacing: 12) {
            GeometryReader { proxy in
                let isLandscape = proxy.size.width > proxy.size.height

                let chatPanel = AnyView(
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text(settings.localized("vibe_coder_ai_chat"))
                                .font(.headline)
                            Spacer()

                            ZStack {
                                Circle()
                                    .stroke(Color.white.opacity(0.18), lineWidth: 2)
                                Circle()
                                    .trim(from: 0, to: contextUsageFractionDisplay)
                                    .stroke(
                                        contextUsageFractionRaw < 0.90 ? ApolloPalette.accentStrong : ApolloPalette.warning,
                                        style: StrokeStyle(lineWidth: 2.5, lineCap: .round)
                                    )
                                    .rotationEffect(.degrees(-90))

                                Text(contextUsageFractionRaw < 0.995 ? contextUsageLabel : "!")
                                    .font(.system(size: 8, weight: .bold, design: .rounded))
                            }
                            .frame(width: 28, height: 28)
                            .accessibilityLabel("Context usage \(contextUsageLabel)")

                            Button {
                                clearActiveChat()
                            } label: {
                                Image(systemName: "trash")
                                    .font(.system(size: 16, weight: .semibold))
                                    .frame(width: 36, height: 36)
                            }
                            .disabled(activeMessages.isEmpty || isGenerating)
                            .accessibilityIdentifier("vibecode_chat_clear_button")

                            Button {
                                createNewChatSession()
                            } label: {
                                Image(systemName: "plus")
                                    .font(.system(size: 16, weight: .semibold))
                                    .frame(width: 36, height: 36)
                            }
                            .disabled(isGenerating)
                            .accessibilityIdentifier("vibecode_chat_new_session_button")
                        }
                        .padding(.horizontal)

                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                ForEach(chatSessions) { session in
                                    VibeChatSessionChip(
                                        title: session.title,
                                        isSelected: session.id == activeChatSessionId,
                                        canDelete: chatSessions.count > 1 && !isGenerating,
                                        onSelect: { activeChatSessionId = session.id },
                                        onDelete: { pendingDeleteChatId = session.id }
                                    )
                                }
                            }
                            .padding(.horizontal)
                        }

                        ScrollViewReader { proxy in
                            ScrollView {
                                VStack(alignment: .leading, spacing: 8) {
                                    ForEach(activeMessages) { message in
                                        VStack(alignment: .leading, spacing: 4) {
                                            HStack(spacing: 8) {
                                                Text(message.role == "user" ? settings.localized("vibe_coder_message_you") : settings.localized("vibe_coder_message_ai"))
                                                    .font(.caption.weight(.semibold))
                                                    .foregroundStyle(.white.opacity(0.65))
                                                Spacer()

                                            }
                                            if message.role == "user" {
                                                Text(message.text)
                                                    .textSelection(.enabled)
                                                    .frame(maxWidth: .infinity, alignment: .leading)
                                                    .padding(8)
                                                    .background(.ultraThinMaterial)
                                                    .clipShape(RoundedRectangle(cornerRadius: 10))
                                            } else {
                                                ThinkingAwareResultContent(
                                                    content: message.text,
                                                    isGenerating: isGenerating && message.id == activeMessages.last?.id,
                                                    preferThinkingWhileStreaming: preferThinkingWhileStreaming
                                                )
                                                .padding(8)
                                                .background(.ultraThinMaterial)
                                                .clipShape(RoundedRectangle(cornerRadius: 10))
                                            }
                                        }
                                        .id(message.id)
                                    }
                                }
                                .padding(.horizontal)
                                .padding(.top, 6)
                            }
                            .frame(minHeight: 160)
                            .onChange(of: activeMessages.count) { _, _ in
                                scrollToLast(proxy: proxy)
                            }
                            .onChange(of: streamTick) { _, _ in
                                scrollToLast(proxy: proxy)
                            }
                        }

                        HStack(spacing: 10) {
                            TextField(
                                hasFileSession ? settings.localized("vibe_coder_ask_ai_edit") : settings.localized("vibe_coder_create_open_file_hint"),
                                text: $chatInput,
                                axis: .vertical
                            )
                            .lineLimit(1...5)
                            .focused($focusedField, equals: .chat)
                            .disabled(!hasFileSession || isGenerating || isLoading)
                            .accessibilityIdentifier("vibecode_chat_input")
                            .screenshotAutocorrectionDisabled()
                            .padding(.vertical, 10)
                            .padding(.horizontal, 12)
                            .background(Color.white.opacity(0.05))
                            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

                            Button {
                                if isGenerating {
                                    stopGeneration()
                                } else {
                                    sendChat()
                                }
                            } label: {
                                if isLoading {
                                    ProgressView()
                                        .tint(.white)
                                        .scaleEffect(0.85)
                                        .frame(width: 44, height: 44)
                                } else {
                                    Image(systemName: sendButtonIconName)
                                        .font(.system(size: 16, weight: .semibold))
                                        .frame(width: 44, height: 44)
                                }
                            }
                            .foregroundStyle(.white)
                            .background(
                                RoundedRectangle(cornerRadius: 12)
                                    .fill(Color.white.opacity(0.08))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 12)
                                    .stroke(Color.white.opacity(0.16), lineWidth: 1)
                            )
                            .disabled(isSendButtonDisabled)
                            .accessibilityIdentifier("vibecode_send_button")
                            .automationValue(isGenerating ? "generating" : (isLoading ? "loading" : "idle"))
                        }
                        .padding(.horizontal)
                        .padding(.bottom, 8)
                    }
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16)
                            .stroke(Color.white.opacity(0.14), lineWidth: 1)
                    )
                )

                let editorPanel = AnyView(
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(currentFileName ?? settings.localized("vibe_coder_open_or_create_file"))
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.white.opacity(0.72))
                            Spacer()

                            Button {
                                showWorkspaceFolderPicker = true
                            } label: {
                                Image(systemName: "folder")
                                    .font(.system(size: 16, weight: .semibold))
                                    .frame(width: 36, height: 36)
                            }

                            Button {
                                showCreateFileDialog = true
                            } label: {
                                Image(systemName: "plus")
                                    .font(.system(size: 16, weight: .semibold))
                                    .frame(width: 36, height: 36)
                            }
                            .accessibilityIdentifier("vibecode_editor_new_file_button")

                            Button {
                                #if canImport(UIKit)
                                UIPasteboard.general.string = generatedCode
                                #endif
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(.system(size: 16, weight: .semibold))
                                    .frame(width: 36, height: 36)
                            }
                            .disabled(generatedCode.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                            Button {
                                saveCurrentFile()
                            } label: {
                                Image(systemName: "square.and.arrow.down")
                                    .font(.system(size: 16, weight: .semibold))
                                    .frame(width: 36, height: 36)
                            }
                            .disabled(!hasFileSession)

                            if isHTMLFile {
                                Button {
                                    openHTMLPreviewInSafari()
                                } label: {
                                    Image(systemName: "safari")
                                        .font(.system(size: 16, weight: .semibold))
                                        .frame(width: 36, height: 36)
                                }
                                .disabled(generatedCode.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            }
                        }

                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                ForEach(workspaceFiles, id: \.path) { url in
                                    VibeFileChip(
                                        title: url.lastPathComponent,
                                        isSelected: url == currentFileURL,
                                        canDelete: !isGenerating,
                                        onSelect: { openFile(url) },
                                        onDelete: { pendingDeleteFileURL = url }
                                    )
                                }
                            }
                        }

                        TextEditor(text: $generatedCode)
                            .accessibilityIdentifier("vibecode_editor")
                            .font(.system(.body, design: .monospaced))
                            .focused($focusedField, equals: .editor)
                            .frame(minHeight: 220)
                            .padding(8)
                            .scrollContentBackground(.hidden)
                            .background(Color.white.opacity(0.02))
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                    }
                    .padding(.horizontal)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16)
                            .stroke(Color.white.opacity(0.14), lineWidth: 1)
                    )
                )

                Group {
                    if isLandscape {
                        ApolloHingeSplit {
                            editorPanel
                                .frame(maxHeight: .infinity)
                        } trailing: {
                            chatPanel
                                .frame(maxHeight: .infinity)
                        }
                    } else if isUnfolded {
                        // iPhone Duo unfolded in portrait: divide the panels at the hinge.
                        ApolloHingeVSplit {
                            chatPanel
                        } bottom: {
                            editorPanel
                        }
                    } else {
                        VStack(spacing: 12) {
                            chatPanel
                            editorPanel
                        }
                    }
                }
                .padding(.horizontal)
            }

            if let errorMessage {
                Text(errorMessage)
                    .foregroundColor(.red)
                    .font(.caption)
                    .padding(.horizontal)
            }
        }
    }

    var body: some View {
        Group {
            if selectedModelName.isEmpty {
                emptyModelView
            } else if !hasWorkspaceFolder {
                noFolderView
            } else {
                workspaceView
                    .apolloDetectsUnfoldedHinge($isUnfolded)
            }
        }
        .navigationTitle(settings.localized("vibe_coder_title"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .ignoresSafeArea(.keyboard, edges: .bottom)
        .toolbar {
            ToolbarItemGroup(placement: .keyboard) {
                Spacer()
                Button(settings.localized("done")) {
                    focusedField = nil
                    dismissKeyboard()
                }
            }
        }
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    stopGeneration()
                    llm.unloadModel()
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
                .accessibilityIdentifier("nav_back_button")
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: { Image(systemName: "slider.horizontal.3") }
                    .accessibilityIdentifier("feature_settings_button")
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: $enableThinking,
                enableVision: .constant(false),
                enableAudio: nil,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: false,
                visionToggleTitleKey: "scam_detector_enable_vision",
                audioToggleTitleKey: nil,
                visionAvailableCheck: nil,
                writingMode: nil,
                modelFilter: isNonTranslatorFeatureModel,
                onLoad: { await ensureModelLoaded(force: false) },
                onUnload: { llm.unloadModel() },
                showsThinkingToggle: !isSelectedModelMuseGlimmer,
                settingsScope: ModelSettingsScope.vibeCoder
            )
            .environmentObject(settings)
        }
        .onAppear {
            restoreChatSessionsFromStorage()

            Task {
                let available = downloadableFeatureModels().filter(isNonTranslatorFeatureModel)
                let hasSelectedModelName = !selectedModelName.isEmpty
                let selectedModelExists = available.contains { model in
                    model.name == selectedModelName
                }
                if !hasSelectedModelName || !selectedModelExists {
                    selectedModelName = available.first?.name ?? ""
                }
                maxTokens = loadVibecoderContextWindow(for: selectedModelName)
            }

            #if DEBUG
            // Screenshot automation: use Documents/<folder> instead of the Files picker.
            if workspaceFolderURL == nil, let screenshotWorkspace = ScreenshotHooks.vibeCodeWorkspaceURL {
                setWorkspaceFolder(screenshotWorkspace)
            }
            #endif

            if workspaceFolderURL == nil {
                restoreWorkspaceFolderFromBookmark()
            } else {
                refreshWorkspaceFiles()
            }

            if workspaceFolderURL != nil {
                restoreLastOpenedFileIfPossible()
            }

            if !chatSessions.contains(where: { $0.id == activeChatSessionId }) {
                activeChatSessionId = chatSessions.first?.id ?? activeChatSessionId
            }

            #if DEBUG
            // Screenshot automation: start from a clean chat with the file open and the
            // request typed, so the test needs no keyboard (the keyboard toolbar trips an
            // AttributeGraph cycle during XCUITest accessibility snapshots).
            if workspaceFolderURL != nil, let fileName = ScreenshotHooks.vibeCodeFileName,
               !ScreenshotHooks.vibeCodePrepared {
                ScreenshotHooks.vibeCodePrepared = true
                let session = VibeChatSession(title: "Chat 1")
                chatSessions = [session]
                activeChatSessionId = session.id
                if let folder = workspaceFolderURL {
                    // Start the file empty even if an earlier run left code in it.
                    try? FileManager.default.removeItem(at: folder.appendingPathComponent(fileName))
                }
                newFileNameInput = fileName
                createNewFile()
                // Keep the chat empty: the "Started new file" note is English text that would
                // show in every app language's screenshot.
                if let index = chatSessions.firstIndex(where: { $0.id == session.id }) {
                    chatSessions[index].messages.removeAll()
                }
                // A finished request (no model): the prompt and reply in the chat, the code in the file.
                if let mock = ScreenshotHooks.injectedVibeCode(for: settings.selectedLanguage) {
                    generatedCode = mock.code
                    saveCurrentFile(silent: true)
                    appendMessage(to: session.id, role: "user",
                                  text: ScreenshotHooks.injectedPrompt("vibecode_ios", for: settings.selectedLanguage) ?? mock.prompt)
                    appendMessage(to: session.id, role: "assistant", text: mock.reply)
                }
            }
            if ScreenshotHooks.injectedVibeCodes == nil, let prompt = ScreenshotHooks.vibeCodePrompt, chatInput.isEmpty, !isGenerating {
                chatInput = prompt
            }
            #endif
        }
        #if DEBUG
        .onChange(of: settings.selectedLanguage) { _, language in
            // Screenshot automation: the injected request and reply follow the app language.
            guard ScreenshotHooks.vibeCodePrepared, let mock = ScreenshotHooks.injectedVibeCode(for: language),
                  let index = chatSessions.firstIndex(where: { $0.id == activeChatSessionId }),
                  chatSessions[index].messages.count >= 2 else { return }
            chatSessions[index].messages[0].text = ScreenshotHooks.injectedPrompt("vibecode_ios", for: language) ?? mock.prompt
            chatSessions[index].messages[1].text = mock.reply
        }
        #endif
        .onChange(of: chatSessions) { _, _ in
            persistChatSessionsToStorage()
        }
        .onChange(of: activeChatSessionId) { _, _ in
            persistChatSessionsToStorage()
        }
        .onChange(of: selectedModelName) { _, newModelName in
            maxTokens = loadVibecoderContextWindow(for: newModelName)
        }
        .onChange(of: maxTokens) { _, newValue in
            saveVibecoderContextWindow(value: newValue, for: selectedModelName)
        }
        .onChange(of: workspaceFolderURL) { _, newValue in
            if newValue != nil {
                refreshWorkspaceFiles()
                restoreLastOpenedFileIfPossible()
            }
        }
        .onChange(of: currentFileURL) { _, _ in
            persistCurrentFileSelection()
        }
        .onChange(of: generatedCode) { _, _ in
            guard hasFileSession, !isGenerating else { return }
            scheduleAutosave()
        }
        .fileImporter(
            isPresented: $showWorkspaceFolderPicker,
            allowedContentTypes: [.folder],
            onCompletion: handleWorkspaceFolderImport
        )
        .alert(settings.localized("vibe_coder_create_file_title"), isPresented: $showCreateFileDialog) {
            TextField(settings.localized("vibe_coder_file_name_placeholder"), text: $newFileNameInput)
            Button(settings.localized("cancel"), role: .cancel) {}
            Button(settings.localized("vibe_coder_create")) {
                createNewFile()
            }
        }
        .alert(settings.localized("vibe_coder_delete_chat_title"), isPresented: deleteChatAlertBinding) {
            Button(settings.localized("cancel"), role: .cancel) { pendingDeleteChatId = nil }
            Button(settings.localized("delete"), role: .destructive) {
                if let id = pendingDeleteChatId {
                    deleteChatSession(id)
                }
            }
        } message: {
            Text(settings.localized("vibe_coder_delete_chat_message"))
        }
        .alert(settings.localized("vibe_coder_delete_file_title"), isPresented: deleteFileAlertBinding) {
            Button(settings.localized("cancel"), role: .cancel) { pendingDeleteFileURL = nil }
            Button(settings.localized("delete"), role: .destructive) {
                if let fileURL = pendingDeleteFileURL {
                    deleteFile(fileURL)
                }
            }
        } message: {
            Text(String(format: settings.localized("vibe_coder_delete_file_message"), pendingDeleteFileURL?.lastPathComponent ?? ""))
        }
        .onDisappear {
            stopGeneration()
            debouncedAutosaveTask?.cancel()
            debouncedAutosaveTask = nil
            llm.unloadModel()
        }
        .onDisappear {
            stopPreviewServer()
        }
    }

    private func normalizedExtension(_ fileName: String?) -> String? {
        guard let raw = fileName?.lowercased() else { return nil }
        let parts = raw.split(separator: ".")
        if parts.count < 2 { return nil }
        if parts.last == "txt", parts.count >= 3 {
            return String(parts[parts.count - 2])
        }
        return String(parts.last!)
    }

    private var isHTMLFile: Bool {
        let ext = normalizedExtension(currentFileName)
        return ext == "html" || ext == "htm"
    }

    private func handleWorkspaceFolderImport(_ result: Result<URL, Error>) {
        switch result {
        case .success(let url):
            setWorkspaceFolder(url)
        case .failure(let error):
            let message = error.localizedDescription
            errorMessage = message
        }
    }

    private func languagePromptConfig() -> (languageName: String, targetRule: String, fenceLanguage: String)? {
        switch normalizedExtension(currentFileName) {
        case "html", "htm", "css":
            return ("Web App (HTML/CSS/JS)", "Build a single self-contained HTML file with embedded CSS and JavaScript.", "html")
        case "py": return ("Python", "Build a runnable Python script using only standard library.", "python")
        case "js": return ("JavaScript", "Build a runnable JavaScript program (no TypeScript).", "javascript")
        case "ts": return ("TypeScript", "Build a runnable TypeScript program with clear types.", "typescript")
        case "c": return ("C", "Build a runnable C program with int main().", "c")
        case "php": return ("PHP", "Build a runnable PHP script.", "php")
        case "rb": return ("Ruby", "Build a runnable Ruby script.", "ruby")
        case "swift": return ("Swift", "Build a runnable Swift program.", "swift")
        case "dart": return ("Dart", "Build a runnable Dart program.", "dart")
        case "lua": return ("Lua", "Build a runnable Lua script.", "lua")
        case "sh", "bash", "zsh": return ("Shell", "Build a runnable POSIX shell script.", "sh")
        case "sql": return ("SQL", "Build valid SQL statements with clear schema assumptions.", "sql")
        case "java": return ("Java", "Build a runnable Java program with a main method.", "java")
        case "kt": return ("Kotlin", "Build a runnable Kotlin console program with a main function.", "kotlin")
        case "cs": return ("C#", "Build a runnable C# console app entry point.", "csharp")
        case "cpp", "cc", "cxx": return ("C++", "Build a runnable modern C++ program (C++17 style).", "cpp")
        case "go": return ("Go", "Build a runnable Go program with package main and func main().", "go")
        case "rs": return ("Rust", "Build a runnable Rust program with fn main().", "rust")
        default: return nil
        }
    }

    private func buildFileAwareEditPrompt(_ userPrompt: String) -> String {
        guard let config = languagePromptConfig() else { return userPrompt }
        let fileName = currentFileName ?? "untitled"
        let codeSection = generatedCode.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "FILE_IS_EMPTY"
            : String(generatedCode.prefix(20_000))

        return """
        You are an expert coding assistant working on a real file.
        FILE: \(fileName)
        TARGET LANGUAGE: \(config.languageName)
        TARGET RULE: \(config.targetRule)

        USER REQUEST:
        \(userPrompt)

        CURRENT FILE CONTENT:
        ```\(config.fenceLanguage)
        \(codeSection)
        ```

        INSTRUCTIONS:
        - Produce the FULL updated file content.
        - Do not return partial snippets or patch hunks.
        - Wrap the final full file between markers:
          <<<FULL_FILE_START>>>
          [full file content]
          <<<FULL_FILE_END>>>
        - Respect the FILE extension/language exactly.
        - If file is empty, create a complete starter implementation for this request.
        - Do not output explanations.
        - Output only one fenced code block using ```\(config.fenceLanguage).
        """
    }

    private func extractGeneratedCode(_ response: String) -> String {
        if let markerRange = response.range(of: #"<<<FULL_FILE_START>>>[\s\S]*?<<<FULL_FILE_END>>>"#, options: .regularExpression) {
            var extracted = String(response[markerRange])
            extracted = extracted.replacingOccurrences(of: "<<<FULL_FILE_START>>>", with: "")
            extracted = extracted.replacingOccurrences(of: "<<<FULL_FILE_END>>>", with: "")
            return sanitizeExtractedCode(extracted)
        }

        if let codeRange = response.range(of: #"```[a-zA-Z0-9_-]*[\s\S]*?```"#, options: .regularExpression) {
            let fenced = String(response[codeRange])
                .replacingOccurrences(of: #"^```[a-zA-Z0-9_-]*\s*"#, with: "", options: .regularExpression)
                .replacingOccurrences(of: #"\s*```$"#, with: "", options: .regularExpression)
            return sanitizeExtractedCode(fenced)
        }

        return sanitizeExtractedCode(response)
    }

    private func sanitizeExtractedCode(_ raw: String) -> String {
        raw
            .replacingOccurrences(of: "<<<FULL_FILE_START>>>", with: "")
            .replacingOccurrences(of: "<<<FULL_FILE_END>>>", with: "")
            .replacingOccurrences(of: "```", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func openFile(_ url: URL, announceInChat: Bool = true) {
        do {
            #if canImport(UIKit)
            let scopeURL = workspaceFolderURL ?? url
            let didStart = scopeURL.startAccessingSecurityScopedResource()
            defer {
                if didStart {
                    scopeURL.stopAccessingSecurityScopedResource()
                }
            }
            #endif

            let text = try String(contentsOf: url, encoding: .utf8)
            currentFileURL = url
            currentFileName = url.lastPathComponent
            generatedCode = text
            if announceInChat {
                appendMessage(to: activeChatSessionId, role: "assistant", text: "Opened \(url.lastPathComponent)")
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func createNewFile() {
        let name = newFileNameInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard name.contains("."), !name.isEmpty else {
            errorMessage = settings.localized("vibe_coder_file_name_error")
            return
        }
        guard let folderURL = workspaceFolderURL else {
            errorMessage = settings.localized("vibe_coder_select_folder_title")
            return
        }

        let fileURL = folderURL.appendingPathComponent(name)
        do {
            #if canImport(UIKit)
            let didStart = folderURL.startAccessingSecurityScopedResource()
            defer {
                if didStart {
                    folderURL.stopAccessingSecurityScopedResource()
                }
            }
            #endif

            if !FileManager.default.fileExists(atPath: fileURL.path) {
                try "".write(to: fileURL, atomically: true, encoding: .utf8)
            }

            currentFileURL = fileURL
            currentFileName = fileURL.lastPathComponent
            generatedCode = ""
            refreshWorkspaceFiles()
            appendMessage(to: activeChatSessionId, role: "assistant", text: "Started new file: \(name)")
        } catch {
            errorMessage = error.localizedDescription
        }

        newFileNameInput = ""
    }

    private func saveCurrentFile(silent: Bool = false) {
        guard hasFileSession else {
            errorMessage = settings.localized("vibe_coder_no_file_selected_error")
            return
        }

        guard let workspaceFolderURL else {
            errorMessage = settings.localized("vibe_coder_select_folder_title")
            return
        }

        let folderURL = workspaceFolderURL

        let fileURL: URL
        if let currentFileURL {
            fileURL = currentFileURL
        } else {
            fileURL = folderURL.appendingPathComponent(currentFileName ?? "main.txt")
            currentFileURL = fileURL
        }

        do {
            #if canImport(UIKit)
            let didStart = folderURL.startAccessingSecurityScopedResource()
            defer {
                if didStart {
                    folderURL.stopAccessingSecurityScopedResource()
                }
            }
            #endif

            try generatedCode.write(to: fileURL, atomically: true, encoding: .utf8)
            currentFileURL = fileURL
            currentFileName = fileURL.lastPathComponent
            if !silent {
                refreshWorkspaceFiles()
            }
            if !silent {
                appendMessage(to: activeChatSessionId, role: "assistant", text: "Saved \(currentFileName ?? fileURL.lastPathComponent)")
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func restoreWorkspaceFolderFromBookmark() {
        guard !folderBookmark.isEmpty else { return }
        var stale = false
        guard let url = try? URL(resolvingBookmarkData: folderBookmark, options: [.withoutUI], relativeTo: nil, bookmarkDataIsStale: &stale) else {
            return
        }
        if stale {
            // Keep using it for now; user can re-pick later.
        }
        workspaceFolderURL = url
        refreshWorkspaceFiles()
        restoreLastOpenedFileIfPossible()
    }

    private func setWorkspaceFolder(_ url: URL) {
        workspaceFolderURL = url
        currentFileURL = nil
        currentFileName = nil
        generatedCode = ""
        do {
            #if canImport(UIKit)
            let didStart = url.startAccessingSecurityScopedResource()
            defer {
                if didStart {
                    url.stopAccessingSecurityScopedResource()
                }
            }
            #endif

            let bookmark = try url.bookmarkData(options: [.minimalBookmark], includingResourceValuesForKeys: nil, relativeTo: nil)
            folderBookmark = bookmark
        } catch {
            // Non-fatal; folder selection still works for this session.
        }

        refreshWorkspaceFiles()
        restoreLastOpenedFileIfPossible()
    }

    private func openHTMLPreviewInSafari() {
        let html = generatedCode
        guard !html.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        Task { @MainActor in
            do {
                let url = try await LocalHTMLPreviewServer.shared.start(html: html)
                UIApplication.shared.open(url, options: [:], completionHandler: nil)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func ensureModelLoaded(force: Bool) async {
        guard let model = selectedFeatureModel(named: selectedModelName) else {
            errorMessage = settings.localized("vibe_coder_no_model")
            return
        }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.vibeCoder)
        isLoading = true
        defer { isLoading = false }

        let modelContextCap = contextLimitForFeatureModel(model)
        let effectiveContext = min(max(1, Int(maxTokens)), modelContextCap)

        llm.maxTokens = min(Int(maxTokens), effectiveContext)
        llm.contextWindow = effectiveContext
        llm.enableVision = false
        llm.enableAudio = false
        llm.enableThinking = effectiveEnableThinking

        // Another model, or this one loaded with other settings (AI Chat's or another feature's).
        let shouldReload = force || llm.needsLoad(model)

        do {
            if shouldReload {
                try await llm.loadModel(model)
            }
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func stopGeneration() {
        generationTask?.cancel()
        generationTask = nil
        isGenerating = false
    }

    private func sendChat() {
        dismissKeyboard()

        let trimmedPrompt = chatInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedPrompt.isEmpty else { return }
        guard !isGenerating else { return }

        let needsContextReset = isContextBudgetExceededForSession
        if needsContextReset {
            createNewChatSession()
            appendMessage(
                to: activeChatSessionId,
                role: "assistant",
                text: "Started a new chat because context window was full."
            )
        }

        generationTask = Task {
            await ensureModelLoaded(force: false)
            guard llm.isLoaded else { return }

            guard hasFileSession else {
                errorMessage = settings.localized("vibe_coder_no_file_selected_error")
                return
            }
            guard languagePromptConfig() != nil else {
                errorMessage = "Unsupported or unknown file extension. Use a code file like .py, .js, .ts, .java, .kt, .go, .rs, .cpp, .cs, .html"
                return
            }

            let sessionId = activeChatSessionId
            appendMessage(to: sessionId, role: "user", text: trimmedPrompt)
            let assistantId = appendMessage(to: sessionId, role: "assistant", text: "")
            await MainActor.run { chatInput = "" }

            isGenerating = true
            do {
                // Build the file-aware base prompt for the current request.
                let filePrompt = buildFileAwareEditPrompt(trimmedPrompt)

                // Sync VibeCode's thinking toggle to the backend before building prompt & generating
                let savedThinking = llm.enableThinking
                llm.enableThinking = effectiveEnableThinking
                defer { llm.enableThinking = savedThinking }

                // Wrap with full conversation history so the model remembers prior turns.
                let request = buildVibeCoderMultiTurnPrompt(
                    currentFilePrompt: filePrompt,
                    sessionId: sessionId
                )

                try await llm.generate(prompt: request.prompt, systemPrompt: request.system,
                                       liteRtHistory: request.history) { text, _, _ in
                    Task { @MainActor in
                        updateMessageText(sessionId: sessionId, messageId: assistantId, text: text)

                        let now = CFAbsoluteTimeGetCurrent()
                        if now - lastStreamTickTime > 0.06 {
                            lastStreamTickTime = now
                            streamTick += 1
                        }
                    }
                }

                if let finalText = messageText(sessionId: sessionId, messageId: assistantId) {
                    let extractedCode = extractGeneratedCode(finalText)
                    if !extractedCode.isEmpty {
                        await MainActor.run {
                            generatedCode = extractedCode
                            saveCurrentFile(silent: true)
                        }
                    }
                }
            } catch {
                errorMessage = error.localizedDescription
            }
            isGenerating = false
            generationTask = nil
        }
    }

    @discardableResult
    private func appendMessage(to sessionId: UUID, role: String, text: String, id: UUID = UUID()) -> UUID {
        guard let idx = chatSessions.firstIndex(where: { $0.id == sessionId }) else { return id }
        chatSessions[idx].messages.append(VibeChatMessage(id: id, role: role, text: text))
        return id
    }

    private func updateMessageText(sessionId: UUID, messageId: UUID, text: String) {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }) else { return }
        guard let mIdx = chatSessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) else { return }
        chatSessions[sIdx].messages[mIdx].text = sanitizeModelOutputText(text)
    }

    private func messageText(sessionId: UUID, messageId: UUID) -> String? {
        guard let sIdx = chatSessions.firstIndex(where: { $0.id == sessionId }) else { return nil }
        guard let msg = chatSessions[sIdx].messages.first(where: { $0.id == messageId }) else { return nil }
        return msg.text
    }

    /// Builds a multi-turn prompt from VibeCode chat history so the model remembers
    /// prior coding requests. Uses RAW_PROMPT to bypass SDK re-formatting.
    /// The prompt for this request. Aion LiteRT-LM gets the earlier turns as LiteRT-LM history (with the system
    /// prompt passed apart) instead of one combined prompt; every other model gets one prompt in its own template.
    private func buildVibeCoderMultiTurnPrompt(currentFilePrompt: String, sessionId: UUID)
        -> (prompt: String, system: String?, history: [(isUser: Bool, text: String)]) {
        let systemPrompt = "You are VibeCoder, a world-class on-device coding assistant. Provide clean, efficient, and correct code. Use markdown code blocks with language tags."
        let history = vibeCoderHistory(currentFilePrompt: currentFilePrompt, sessionId: sessionId)
        if selectedFeatureModel(named: selectedModelName)?.usesLiteRtHistory == true {
            let turns: [(isUser: Bool, text: String)] = history.compactMap { msg in
                let raw = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
                let answer = msg.role == "user" ? raw : getDisplayContentWithoutThinking(raw).trimmingCharacters(in: .whitespacesAndNewlines)
                let content = answer.isEmpty ? raw : answer
                return content.isEmpty ? nil : (isUser: msg.role == "user", text: content)
            }
            return (currentFilePrompt, systemPrompt, turns)
        }
        return (vibeCoderTemplatePrompt(currentFilePrompt: currentFilePrompt, systemPrompt: systemPrompt, truncatedHistory: history), nil, [])
    }

    /// The earlier turns of this Vibe Coder chat that fit the context window, newest kept.
    private func vibeCoderHistory(currentFilePrompt: String, sessionId: UUID) -> [VibeChatMessage] {
        // 1. Get history (exclude placeholder turns)
        var allMessages: [VibeChatMessage] = []
        if let idx = chatSessions.firstIndex(where: { $0.id == sessionId }) {
            allMessages = chatSessions[idx].messages
        }
        
        // Drop the last 2 (new user + empty assistant placeholder).
        let history = allMessages.count >= 2 ? Array(allMessages.dropLast(2)) : []
        
        // 2. Context Management (Sliding Window)
        // Same smarter budget as AI Chat. See ChatScreen.buildMultiTurnPrompt.
        let effectiveCtxTokens = llm.loadedContextWindow ?? 4096
        let reservedForResponse = max(256, min(Int(maxTokens), effectiveCtxTokens / 4))
        let reservedForCurrent = max(64, currentFilePrompt.count / 3) + 64
        let reservedSafety = 128
        let availableHistoryTokens = max(128, effectiveCtxTokens - reservedForResponse - reservedForCurrent - reservedSafety)
        let maxHistoryChars = availableHistoryTokens * 3
        var currentChars = 0
        var truncatedHistory: [VibeChatMessage] = []
        for msg in history.reversed() {
            let msgLen = msg.text.count
            if currentChars + msgLen < maxHistoryChars {
                truncatedHistory.insert(msg, at: 0)
                currentChars += msgLen
            } else {
                break
            }
        }
        return truncatedHistory
    }

    /// One prompt in the model's own chat template, with the earlier turns inside it.
    private func vibeCoderTemplatePrompt(currentFilePrompt: String, systemPrompt: String, truncatedHistory: [VibeChatMessage]) -> String {
        let modelName = selectedModelName.lowercased()
        let modelSupportsThinking = selectedFeatureModel(named: selectedModelName)?.supportsThinking == true
        let isGemma      = modelName.contains("gemma")
        let isGemma4     = isGemma && (modelName.contains("gemma 4") || modelName.contains("gemma-4")) && !modelName.contains("translate")
        let isLlama      = modelName.contains("llama") || modelName.contains("mistral")
        let isLlama3     = isLlama && (modelName.contains("llama-3") || modelName.contains("llama 3") || modelName.contains("llama-3."))
        let isHarmonyModel = modelName.contains("gpt-oss") || modelName.contains("gpt_oss")
        let isInkling = InklingFormat.isInklingName(modelName)
        let isMuseGlimmer = selectedFeatureModel(named: selectedModelName)?.chatTemplateFamily == .museGlimmer
        let isGranite42  = modelName.contains("granite-4.2") || modelName.contains("granite 4.2")
        let isGranite    = modelName.contains("granite") && !isGranite42
        let isPhi4       = modelName.contains("phi-4") || modelName.contains("phi 4") || modelName.contains("phi4")
        // LFM (Liquid AI) and similar ChatML-style models
        let isChatML     = modelName.contains("lfm") || modelName.contains("liquid")

        // 3. Build Raw Prompt
        var parts: [String] = ["__RAW_PROMPT__"]

        // Mistral 5 Nano: LLMBackend adds the settings block with the thinking level.
        if Mistral5Format.isModelName(modelName) {
            return "__RAW_PROMPT__" + Mistral5Format.conversation(
                system: systemPrompt,
                history: truncatedHistory.map { msg in
                    (isUser: msg.role == "user", text: msg.role == "user" ? msg.text : getDisplayContentWithoutThinking(msg.text))
                },
                current: currentFilePrompt)
        }

        if AionFormat.isGguf(selectedFeatureModel(named: selectedModelName)) {
            return "__RAW_PROMPT__" + AionFormat.conversation(
                system: systemPrompt,
                history: truncatedHistory.map { msg in
                    (isUser: msg.role == "user", text: msg.role == "user" ? msg.text : getDisplayContentWithoutThinking(msg.text))
                },
                current: currentFilePrompt)
        }

        // Inkling 2: one block per message; LLMBackend adds the thinking block from the current setting.
        if isInkling {
            return "__RAW_PROMPT__" + InklingFormat.conversation(
                system: systemPrompt,
                history: truncatedHistory.map { msg in
                    let answer = msg.role == "user" ? msg.text : getDisplayContentWithoutThinking(msg.text)
                    return (isUser: msg.role == "user", text: answer.isEmpty ? msg.text : answer)
                },
                current: currentFilePrompt)
        }

        if isHarmonyModel {
            var harmonyParts: [String] = []
            harmonyParts.append("<|start|>system<|message|>\(systemPrompt)<|end|>")

            for msg in truncatedHistory {
                let rawText = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
                let content: String
                if msg.role == "user" {
                    content = rawText
                } else {
                    let answer = getDisplayContentWithoutThinking(rawText)
                    content = answer.isEmpty ? rawText : answer
                }
                guard !content.isEmpty else { continue }

                let role = msg.role == "user" ? "user" : "assistant"
                harmonyParts.append("<|start|>\(role)<|message|>\(content)<|end|>")
            }

            harmonyParts.append("<|start|>user<|message|>\(currentFilePrompt)<|end|>")
            if modelSupportsThinking && llm.enableThinking {
                harmonyParts.append("<|start|>assistant")
            } else {
                harmonyParts.append("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>")
            }
            parts.append(contentsOf: harmonyParts)
            return parts.joined()
        }

        if isMuseGlimmer {
            let dateFormatter = DateFormatter()
            dateFormatter.calendar = Calendar(identifier: .gregorian)
            dateFormatter.locale = Locale(identifier: "en_US_POSIX")
            dateFormatter.dateFormat = "yyyy-MM-dd"

            let isMuse15 = MuseGlimmer15Format.isModelName(modelName)
            func museText(_ text: String) -> String { isMuse15 ? MuseGlimmer15Format.escape(text) : text }
            if isMuse15 {
                parts.append(MuseGlimmer15Format.systemTurn(systemPrompt, thinkingEnabled: llm.enableThinking))
            } else {
                parts.append("<|begin_of_text|>")
                let validRecipients = llm.enableThinking ? "\"self\", \"user\"" : "\"user\""
                parts.append("<|start|>system<|message|>\(systemPrompt)\nKnowledge cutoff: 2026-01-04.\nCurrent date: \(dateFormatter.string(from: Date())).\n\nReasoning strength: \(ThinkingLevels.museStrength).\n\n# Valid recipients: \(validRecipients).<|eot|>")
            }

            for msg in truncatedHistory {
                let rawText = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
                let content: String
                if msg.role == "user" {
                    content = rawText
                } else {
                    let answer = getDisplayContentWithoutThinking(rawText)
                    content = answer.isEmpty ? rawText : answer
                }
                guard !content.isEmpty else { continue }

                if msg.role == "user" {
                    parts.append("<|start|>user<|message|>\(museText(content))<|eot|>")
                } else {
                    parts.append("<|start|>assistant to=user<|message|>\(museText(content))<|eot|>")
                }
            }

            parts.append("<|start|>user<|message|>\(museText(currentFilePrompt))<|eot|>")
            parts.append(llm.enableThinking
                ? "<|start|>assistant"
                : "<|start|>assistant to=user<|message|>")
            return parts.joined()
        }
        
        if isPhi4 {
            parts.append("<|system|>\n\(systemPrompt)<|end|>")
        } else if isGemma4 {
            parts.append("<|turn>system\n\(systemPrompt)<turn|>")
        } else if isGemma {
            parts.append("<start_of_turn>system\n\(systemPrompt)<end_of_turn>")
        } else if isLlama3 {
            parts.append("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\(systemPrompt)<|eot_id|>")
        } else if isLlama {
            parts.append("<<SYS>>\n\(systemPrompt)\n<</SYS>>")
        } else if isGranite42 {
            parts.append("<|im_start|>system\n\(systemPrompt)<|im_end|>")
        } else if isGranite {
            parts.append("<|start_of_role|>system<|end_of_role|>\(systemPrompt)<|end_of_text|>")
        } else if isChatML {
            parts.append("<|startoftext|><|im_start|>system\n\(systemPrompt)<|im_end|>")
        } else {
            parts.append("System: \(systemPrompt)")
        }

        for msg in truncatedHistory {
            // Strip thinking blocks from assistant messages so the reasoning chain
            // is not re-fed into the context window.
            let rawText = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let content: String
            if msg.role == "user" {
                content = rawText
            } else {
                let answer = getDisplayContentWithoutThinking(rawText)
                content = answer.isEmpty ? rawText : answer
            }
            guard !content.isEmpty else { continue }

            if isPhi4 {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|\(role)|>\n\(content)<|end|>")
            } else if isGemma4 {
                let role = (msg.role == "user") ? "user" : "model"
                parts.append("<|turn>\(role)\n\(content)<turn|>")
            } else if isGemma {
                let role = (msg.role == "user") ? "user" : "model"
                parts.append("<start_of_turn>\(role)\n\(content)<end_of_turn>")
            } else if isLlama3 {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|start_header_id|>\(role)<|end_header_id|>\n\n\(content)<|eot_id|>")
            } else if isLlama {
                if msg.role == "user" {
                    parts.append("[INST] \(content) [/INST]")
                } else {
                    parts.append(content)
                }
            } else if isGranite42 {
                let role = (msg.role == "user") ? "user" : "assistant"
                let prefix = (role == "assistant") ? "<think></think>" : ""
                parts.append("<|im_start|>\(role)\n\(prefix)\(content)<|im_end|>")
            } else if isGranite {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|start_of_role|>\(role)<|end_of_role|>\(content)<|end_of_text|>")
            } else if isChatML {
                let role = (msg.role == "user") ? "user" : "assistant"
                parts.append("<|im_start|>\(role)\n\(content)<|im_end|>")
            } else {
                let prefix = (msg.role == "user") ? "User" : "Assistant"
                parts.append("\(prefix): \(content)")
            }
        }

        // 4. Final Open Turn
        if isPhi4 {
            parts.append("<|user|>\n\(currentFilePrompt)<|end|>")
            parts.append("<|assistant|>\n")
        } else if isGemma4 {
            parts.append("<|turn>user\n\(currentFilePrompt)<turn|>")
            parts.append("<|turn>model\n")
        } else if isGemma {
            parts.append("<start_of_turn>user\n\(currentFilePrompt)<end_of_turn>")
            parts.append("<start_of_turn>model\n")
        } else if isLlama3 {
            parts.append("<|start_header_id|>user<|end_header_id|>\n\n\(currentFilePrompt)<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        } else if isLlama {
            parts.append("[INST] \(currentFilePrompt) [/INST]")
        } else if isGranite42 {
            parts.append("<|im_start|>user\n\(currentFilePrompt)<|im_end|>")
            parts.append("<|im_start|>assistant\n<think></think>")
        } else if isGranite {
            parts.append("<|start_of_role|>user<|end_of_role|>\(currentFilePrompt)<|end_of_text|>")
            parts.append("<|start_of_role|>assistant<|end_of_role|>")
        } else if isChatML {
            parts.append("<|im_start|>user\n\(currentFilePrompt)<|im_end|>")
            parts.append("<|im_start|>assistant\n")
        } else {
            parts.append("User: \(currentFilePrompt)")
            parts.append("Assistant:")
        }

        return parts.joined(separator: "\n")
    }

    private func createNewChatSession() {
        let title = "Chat \(chatSessions.count + 1)"
        let session = VibeChatSession(title: title)
        chatSessions.append(session)
        activeChatSessionId = session.id
    }


    private func clearActiveChat() {
        guard let idx = chatSessions.firstIndex(where: { $0.id == activeChatSessionId }) else { return }
        chatSessions[idx].messages.removeAll()
    }

    private func deleteChatSession(_ id: UUID) {
        guard chatSessions.count > 1 else {
            pendingDeleteChatId = nil
            return
        }
        chatSessions.removeAll { $0.id == id }
        if activeChatSessionId == id {
            activeChatSessionId = chatSessions.first?.id ?? activeChatSessionId
        }
        pendingDeleteChatId = nil
    }

    private func refreshWorkspaceFiles() {
        guard let folderURL = workspaceFolderURL else {
            workspaceFiles = []
            return
        }

        do {
            #if canImport(UIKit)
            let didStart = folderURL.startAccessingSecurityScopedResource()
            defer {
                if didStart {
                    folderURL.stopAccessingSecurityScopedResource()
                }
            }
            #endif

            let urls = try FileManager.default.contentsOfDirectory(
                at: folderURL,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            )

            workspaceFiles = urls
                .filter { (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) ?? false }
                .sorted { $0.lastPathComponent.localizedCaseInsensitiveCompare($1.lastPathComponent) == .orderedAscending }
        } catch {
            workspaceFiles = []
        }
    }

    private func deleteFile(_ url: URL) {
        guard let folderURL = workspaceFolderURL else {
            pendingDeleteFileURL = nil
            return
        }

        do {
            #if canImport(UIKit)
            let didStart = folderURL.startAccessingSecurityScopedResource()
            defer {
                if didStart {
                    folderURL.stopAccessingSecurityScopedResource()
                }
            }
            #endif

            try FileManager.default.removeItem(at: url)
            if currentFileURL == url {
                currentFileURL = nil
                currentFileName = nil
                generatedCode = ""
            }
            refreshWorkspaceFiles()
        } catch {
            errorMessage = error.localizedDescription
        }

        pendingDeleteFileURL = nil
    }

    private func persistChatSessionsToStorage() {
        do {
            chatSessionsData = try JSONEncoder().encode(chatSessions)
        } catch {
            // Keep previous valid encoded value if encoding fails.
        }
        activeChatSessionIdRaw = activeChatSessionId.uuidString
    }

    private func restoreChatSessionsFromStorage() {
        if !chatSessionsData.isEmpty,
           let decoded = try? JSONDecoder().decode([VibeChatSession].self, from: chatSessionsData),
           !decoded.isEmpty {
            chatSessions = decoded
        } else if chatSessions.isEmpty {
            chatSessions = [VibeChatSession(title: "Chat 1")]
        }

        if let restoredId = UUID(uuidString: activeChatSessionIdRaw),
           chatSessions.contains(where: { $0.id == restoredId }) {
            activeChatSessionId = restoredId
        } else {
            activeChatSessionId = chatSessions.first?.id ?? UUID()
        }
    }

    private func persistCurrentFileSelection() {
        guard let folderURL = workspaceFolderURL,
              let fileURL = currentFileURL,
              fileURL.path.hasPrefix(folderURL.path) else {
            currentFileRelativePath = ""
            return
        }

        var relativePath = fileURL.path
        relativePath.removeFirst(folderURL.path.count)
        currentFileRelativePath = relativePath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
    }

    private func restoreLastOpenedFileIfPossible() {
        guard let folderURL = workspaceFolderURL,
              !currentFileRelativePath.isEmpty,
              currentFileURL == nil else {
            return
        }

        let candidateURL = folderURL.appendingPathComponent(currentFileRelativePath)
        if FileManager.default.fileExists(atPath: candidateURL.path) {
            openFile(candidateURL, announceInChat: false)
        }
    }
}

// MARK: - ImageGeneratorScreen

@MainActor
struct ImageGeneratorScreen: View {
    @EnvironmentObject var settings: AppSettings
    @AppStorage("sd_selected_model_id") private var selectedModelId: String = ""
    @AppStorage("sd_steps") private var storedSteps: Double = 20
    @AppStorage("sd_denoise_strength") private var storedDenoiseStrength: Double = 0.7

    @State private var promptText = ""
    @FocusState private var promptFocused: Bool
    @State private var seed: Int = Int.random(in: 0..<1_000_000)
    @State private var generatedImages: [UIImage] = []
    @State private var isGenerating = false
    @State private var isUnfolded = false
    @State private var currentPage = 0
    @State private var showSettings = false
    @State private var errorMessage: String?
    @State private var inputImage: UIImage?
    @State private var selectedImageItem: PhotosPickerItem?
    @State private var generateTask: Task<Void, Never>?
    @State private var imageSaver = ImageSaver()
    @State private var showSaveAlert = false
    @State private var saveAlertTitle = ""
    @State private var saveAlertMessage = ""

    @ObservedObject private var sdBackend = StableDiffusionBackend.shared

    let onNavigateBack: () -> Void
    let onNavigateToModels: () -> Void

    /// Checked once as the screen appears, not on every redraw: opening the settings sheet redraws this screen, and
    /// checking each model's files there held the sheet up.
    @State private var availableModels: [AIModel] = []

    private static func downloadedImageModels() -> [AIModel] {
        ModelData.allModels().filter { $0.isDrawThingsImageGeneration && ModelDownloadViewModel.shared.isDownloaded($0) }
    }

    private var selectedModel: AIModel? {
        availableModels.first(where: { $0.id == selectedModelId }) ?? availableModels.first
    }

    private var selectedModelSupportsImageToImage: Bool {
        guard selectedModel != nil else { return isInjectingResult }
        return StableDiffusionBackend.supportsImageToImage()
    }

    // availableModels holds downloaded models only.
    private var isModelDownloaded: Bool {
        selectedModel != nil
    }

    /// Screenshot automation (Debug only): show an injected image as the result.
    private var isInjectingResult: Bool {
        #if DEBUG
        return ScreenshotHooks.injectImageURL != nil
        #else
        return false
        #endif
    }

    var body: some View {
        Group {
            if availableModels.isEmpty && !isInjectingResult {
                noModelView
            } else if !isModelDownloaded && !isInjectingResult {
                loadModelView
            } else {
                mainGenerationView
            }
        }
        .navigationTitle(settings.localized("image_generator_title"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    generateTask?.cancel()
                    sdBackend.unloadModel()
                    onNavigateBack()
                } label: { Image(systemName: "arrow.left") }
                .accessibilityIdentifier("nav_back_button")
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: { Image(systemName: "slider.horizontal.3") }
                    .accessibilityIdentifier("feature_settings_button")
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            ImageGeneratorSettingsSheet(
                availableModels: availableModels,
                selectedModelId: $selectedModelId,
                steps: $storedSteps,
                denoiseStrength: $storedDenoiseStrength,
                promptText: $promptText,
                isLoaded: sdBackend.isLoaded,
                isLoading: sdBackend.isLoading,
                isGenerating: isGenerating,
                onLoad: {
                    guard let model = selectedModel else { return }
                    Task {
                        do {
                            try await sdBackend.loadModel(model)
                        } catch {
                            errorMessage = error.localizedDescription
                        }
                    }
                },
                onUnload: { sdBackend.unloadModel() }
            )
            .environmentObject(settings)
        }
        .onChange(of: selectedImageItem) { _, item in
            guard selectedModelSupportsImageToImage else {
                selectedImageItem = nil
                inputImage = nil
                return
            }
            guard let item else { inputImage = nil; return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let img = UIImage(data: data) {
                    inputImage = img
                } else {
                    inputImage = nil
                }
            }
        }
        #if DEBUG
        .task {
            guard ScreenshotHooks.autotest == "image" else { return }
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            ScreenshotHooks.autotestLog("generating image with \(selectedModelId), prompt: \(promptText)")
            startGeneration(clearAll: true)
        }
        .onChange(of: generatedImages.count) { _, count in
            if ScreenshotHooks.autotest == "image" { ScreenshotHooks.autotestLog("images generated: \(count)") }
        }
        #endif
        #if DEBUG
        .onChange(of: settings.selectedLanguage) { _, language in
            // Screenshot automation: the prompt follows the app language.
            if let prompt = ScreenshotHooks.injectedPrompt("image", for: language) { promptText = prompt }
        }
        #endif
        .onAppear {
            #if DEBUG
            // Screenshot automation: prefill the prompt.
            if promptText.isEmpty,
               let prompt = ScreenshotHooks.injectedPrompt("image", for: settings.selectedLanguage) ?? ScreenshotHooks.imagePrompt {
                promptText = prompt
            }
            #endif
            availableModels = Self.downloadedImageModels()
            if selectedModelId.isEmpty || !availableModels.contains(where: { $0.id == selectedModelId }) {
                selectedModelId = availableModels.first?.id ?? ""
            }
            if !selectedModelSupportsImageToImage {
                selectedImageItem = nil
                inputImage = nil
            }
        }
        .onChange(of: selectedModelId) { _, _ in
            if !selectedModelSupportsImageToImage {
                selectedImageItem = nil
                inputImage = nil
            }
        }
        .onDisappear {
            generateTask?.cancel()
            sdBackend.unloadModel()
        }
        .overlay(alignment: .bottom) {
            if let msg = errorMessage {
                Text(msg)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal)
                    .padding(.bottom, 8)
                    .onTapGesture { errorMessage = nil }
            }
        }
        .alert(saveAlertTitle, isPresented: $showSaveAlert) {
            Button(settings.localized("ok"), role: .cancel) {}
        } message: {
            Text(saveAlertMessage)
        }
    }

    // MARK: - No-Model State

    private var noModelView: some View {
        VStack(spacing: 20) {
            Image(systemName: "paintpalette.fill")
                .font(.system(size: 56, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(settings.localized("image_generator_download_model"))
                .font(.title3.weight(.bold))
                .multilineTextAlignment(.center)
            Text(settings.localized("image_generator_download_model_desc"))
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .padding(.horizontal)
            Button {
                onNavigateToModels()
            } label: {
                HStack {
                    Spacer()
                    Text(settings.localized("download_models"))
                    Spacer()
                }
                .frame(height: 50)
                .contentShape(Rectangle())
            }
            .frame(maxWidth: 260)
            .liquidGlassPrimaryButton(cornerRadius: 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Load-Model State

    private var loadModelView: some View {
        VStack(spacing: 20) {
            if sdBackend.isLoading {
                ProgressView()
                    .scaleEffect(1.4)
                Text(settings.localized("image_generator_loading_model"))
                    .font(.title3.weight(.bold))
            } else {
                Image(systemName: "cpu.fill")
                    .font(.system(size: 56, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(settings.localized("image_generator_load_model_title"))
                    .font(.title3.weight(.bold))
                    .multilineTextAlignment(.center)
                Text(settings.localized("image_generator_load_model_desc"))
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.7))
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
                Button {
                    showSettings = true
                } label: {
                    HStack {
                        Spacer()
                        Text(settings.localized("feature_settings_title"))
                        Spacer()
                    }
                    .frame(height: 50)
                    .contentShape(Rectangle())
                }
                .frame(maxWidth: 260)
                .liquidGlassPrimaryButton(cornerRadius: 12)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Main Generation View

    private var mainGenerationView: some View {
        GeometryReader { geo in
            let isLandscape = geo.size.width > geo.size.height
            if isLandscape {
                landscapeLayout
            } else if isUnfolded {
                hingePortraitLayout
            } else {
                portraitLayout
            }
        }
        .apolloDetectsUnfoldedHinge($isUnfolded)
    }

    // MARK: - Hinge Portrait Layout (stacked, divided at the iPhone Duo hinge)

    private var hingePortraitLayout: some View {
        ApolloHingeVSplit {
            ScrollView {
                generationControls
                    .padding(.vertical, 12)
            }
            .accessibilityIdentifier("imageGenerator.inputPanel")
        } bottom: {
            generationOutput
                .padding(.bottom, 12)
        }
        .padding(.horizontal)
    }

    private var generationControls: some View {
        VStack(spacing: 14) {
            promptCard
            if selectedModelSupportsImageToImage {
                img2imgCard
            }
            generateButton
        }
    }

    private var generationOutput: some View {
        Group {
            if !generatedImages.isEmpty || isGenerating {
                imageSwipeView
            } else {
                ApolloOutputPlaceholder(systemImage: "photo")
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .clipped()
        .accessibilityIdentifier("imageGenerator.outputPanel")
    }

    // MARK: - Portrait Layout

    private var portraitLayout: some View {
        ScrollView {
            VStack(spacing: 14) {
                promptCard
                if selectedModelSupportsImageToImage {
                    img2imgCard
                }
                if !generatedImages.isEmpty || isGenerating {
                    imageSwipeView
                }
                generateButton
            }
            .padding(.horizontal)
            .padding(.vertical, 12)
        }
    }

    // MARK: - Landscape Layout (side-by-side)

    private var landscapeLayout: some View {
        ApolloHingeSplit(alignment: .top) {
            ScrollView {
                generationControls
                    .padding(.vertical, 12)
            }
            .accessibilityIdentifier("imageGenerator.inputPanel")
        } trailing: {
            generationOutput
                .padding(.vertical, 12)
        }
        .padding(.horizontal)
    }

    // MARK: - Prompt Card

    private var promptCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(settings.localized("image_generator_prompt_label"))
                .font(.headline)
            TextEditor(text: $promptText)
                .accessibilityIdentifier("image_prompt")
                .screenshotAutocorrectionDisabled()
                .focused($promptFocused)
                .frame(minHeight: 100)
                .scrollContentBackground(.hidden)
                .background(Color.white.opacity(0.02))
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .disabled(isGenerating)
                .overlay(
                    Group {
                        if promptText.isEmpty {
                            Text(settings.localized("image_generator_prompt_hint"))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 16)
                                .allowsHitTesting(false)
                                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                        }
                    }
                )
        }
        .padding(.horizontal)
        .padding(.vertical, 12)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.white.opacity(0.14), lineWidth: 1))
    }

    // MARK: - Img2Img Card

    private var img2imgCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(settings.localized("image_generator_img2img"))
                .font(.headline)
            HStack(spacing: 12) {
                PhotosPicker(
                    selection: $selectedImageItem,
                    matching: .images
                ) {
                    HStack {
                        Image(systemName: "photo")
                        Text(settings.localized(inputImage != nil ? "image_generator_change_image" : "image_generator_select_image"))
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity)
                    .frame(height: 40)
                    .contentShape(Rectangle())
                }
                .foregroundStyle(.white)
                .background(.ultraThinMaterial)
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.white.opacity(0.18), lineWidth: 1))
                .disabled(isGenerating)

                if let thumb = inputImage {
                    ZStack(alignment: .topTrailing) {
                        Image(uiImage: thumb)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 48, height: 48)
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        Button {
                            inputImage = nil
                            selectedImageItem = nil
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.caption)
                                .foregroundStyle(.white, .black.opacity(0.5))
                        }
                    }
                }
            }

            if inputImage != nil {
                VStack(alignment: .leading, spacing: 4) {
                    Text(String(format: settings.localized("image_generator_denoise_strength"), storedDenoiseStrength))
                        .font(.caption)
                    Text(settings.localized("image_generator_denoise_strength_desc"))
                        .font(.caption2)
                        .foregroundStyle(.white.opacity(0.6))
                    Slider(value: $storedDenoiseStrength, in: 0.1...1.0)
                        .tint(ApolloPalette.accentStrong)
                        .disabled(isGenerating)
                }
            }
        }
        .padding(.horizontal)
        .padding(.vertical, 12)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.white.opacity(0.14), lineWidth: 1))
    }

    // MARK: - Image Swipe View (HorizontalPager equivalent)

    private var imageSwipeView: some View {
        VStack(spacing: 8) {
            TabView(selection: $currentPage) {
                ForEach(0..<(generatedImages.count + 1), id: \.self) { page in
                    if page < generatedImages.count {
                        Image(uiImage: generatedImages[page])
                            .resizable()
                            .aspectRatio(1, contentMode: .fit)
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                            .padding(.horizontal, 4)
                            .accessibilityElement()
                            .accessibilityIdentifier("image_result")
                            .tag(page)
                            .contextMenu {
                                Button {
                                    saveImageToPhotos(generatedImages[page])
                                } label: {
                                    Label(settings.localized("image_generator_save"), systemImage: "square.and.arrow.down")
                                }
                            }
                    } else {
                        placeholderPage
                            .tag(page)
                    }
                }
            }
            .tabViewStyle(.page(indexDisplayMode: .never))
            .aspectRatio(1, contentMode: .fit)
            .onChange(of: currentPage) { _, page in
                checkForPrefetch(page: page)
            }
            .onChange(of: isGenerating) { _, generating in
                if !generating {
                    checkForPrefetch(page: currentPage)
                }
            }

            // Page indicator dots
            HStack(spacing: 6) {
                ForEach(0..<generatedImages.count, id: \.self) { i in
                    Circle()
                        .fill(currentPage == i ? Color.white : Color.white.opacity(0.35))
                        .frame(width: 7, height: 7)
                }
                // "+1" placeholder dot
                Circle()
                    .fill(currentPage == generatedImages.count ? Color.white : Color.white.opacity(0.35))
                    .frame(width: 7, height: 7)
            }

            if !generatedImages.isEmpty && currentPage < generatedImages.count {
                saveButton
            }
        }
    }

    private var placeholderPage: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 12)
                .fill(Color.white.opacity(0.05))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.white.opacity(0.12), lineWidth: 1))
            if isGenerating {
                VStack(spacing: 16) {
                    ProgressView()
                        .scaleEffect(1.3)
                        .tint(.white)
                    
                    Text(String(format: settings.localized("image_generator_variation"), generatedImages.count + 1))
                        .font(.subheadline.bold())
                        .foregroundStyle(.white)
                        .multilineTextAlignment(.center)
                    
                    if sdBackend.generationTotalSteps > 0 {
                        VStack(spacing: 8) {
                            ProgressView(value: Double(sdBackend.generationStep), total: Double(sdBackend.generationTotalSteps))
                                .tint(.white)
                                .background(Color.white.opacity(0.2))
                                .frame(width: 180)
                                .clipShape(Capsule())
                            
                            Text(String(format: settings.localized("image_generator_step_of"), sdBackend.generationStep, sdBackend.generationTotalSteps))
                                .font(.caption.bold())
                                .foregroundStyle(.white.opacity(0.7))
                        }
                    }
                }
            } else {
                VStack(spacing: 12) {
                    Image(systemName: "plus.circle")
                        .font(.system(size: 44, weight: .light))
                        .foregroundStyle(.white.opacity(0.5))
                    Text(settings.localized("image_generator_swipe_more"))
                        .font(.subheadline)
                        .foregroundStyle(.white.opacity(0.6))
                        .multilineTextAlignment(.center)
                }
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .padding(.horizontal, 4)
    }

    // MARK: - Generate Button

    private var generateButton: some View {
        Button {
            if isGenerating {
                generateTask?.cancel()
                isGenerating = false
            } else {
                startGeneration(clearAll: true)
            }
        } label: {
            HStack(spacing: 8) {
                if isGenerating || sdBackend.isLoading {
                    ProgressView()
                        .tint(.white)
                        .scaleEffect(0.85)
                    Text(sdBackend.isLoading ? settings.localized("model_loading") : settings.localized("image_generator_generating"))
                        .lineLimit(1)
                } else {
                    Image(systemName: "sparkles")
                        .font(.system(size: 13, weight: .bold))
                    Text(settings.localized("image_generator_generate"))
                        .lineLimit(1)
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 52)
        }
        .foregroundStyle(.white)
        .liquidGlassPrimaryButton(cornerRadius: 12)
        .disabled(!isGenerating && promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        .accessibilityIdentifier("image_generate_button")
    }

    private var saveButton: some View {
        Button {
            if currentPage < generatedImages.count {
                saveImageToPhotos(generatedImages[currentPage])
            }
        } label: {
            HStack {
                Spacer()
                Text(settings.localized("image_generator_save"))
                Spacer()
            }
            .frame(height: 44)
            .contentShape(Rectangle())
        }
        .foregroundStyle(.white)
        .liquidGlassPrimaryButton(cornerRadius: 12)
        .accessibilityIdentifier("image_save_button")
    }

    // MARK: - Generation Logic

    private func startGeneration(clearAll: Bool) {
        guard !promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        if clearAll {
            generatedImages.removeAll()
            currentPage = 0
            seed = Int.random(in: 0..<1_000_000)
        }
        runGeneration(usingSeed: UInt32(bitPattern: Int32(truncatingIfNeeded: seed)))
    }

    private func checkForPrefetch(page: Int) {
        #if DEBUG
        if ScreenshotHooks.disableAutoVariation { return }
        #endif
        guard !isGenerating, sdBackend.isLoaded, !generatedImages.isEmpty else { return }
        let shouldPrefetch = page < generatedImages.count && page == generatedImages.count - 1
        let swipedToPlaceholder = page == generatedImages.count
        if shouldPrefetch || swipedToPlaceholder {
            triggerVariation()
        }
    }

    private func triggerVariation() {
        guard !isGenerating, sdBackend.isLoaded else { return }
        let varSeed = UInt32.random(in: 0..<UInt32.max)
        runGeneration(usingSeed: varSeed)
    }

    private func runGeneration(usingSeed genSeed: UInt32) {
        isGenerating = true
        promptFocused = false
        let prompt = promptText
        let steps = Int(storedSteps)
        let denoiseStrength = Float(storedDenoiseStrength)
        let startingImage = selectedModelSupportsImageToImage ? inputImage : nil

        generateTask?.cancel()
        generateTask = Task {
            defer { isGenerating = false }
            #if DEBUG
            if let injected = ScreenshotHooks.image(at: ScreenshotHooks.injectImageURL) {
                try? await Task.sleep(nanoseconds: ScreenshotHooks.injectedResultDelay)
                appendGeneratedImage(injected)
                return
            }
            #endif
            do {
                if !sdBackend.isLoaded {
                    guard let model = selectedModel else {
                        errorMessage = settings.localized("image_generator_no_model")
                        return
                    }
                    try await sdBackend.loadModel(model)
                }
                let img = try await sdBackend.generateImage(
                    prompt: prompt,
                    steps: steps,
                    seed: genSeed,
                    inputImage: startingImage,
                    denoiseStrength: denoiseStrength
                )
                if let img {
                    appendGeneratedImage(img)
                    // A PNG copy for Settings > Storage, where it can be viewed and exported later.
                    GeneratedMediaStore.saveImage(img, prefix: "image")
                    #if DEBUG
                    ScreenshotHooks.saveOutput(img, as: "image.png")
                    #endif
                }
            } catch is CancellationError {
                // ignore
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func appendGeneratedImage(_ img: UIImage) {
        let oldCount = generatedImages.count
        generatedImages.append(img)
        if currentPage >= oldCount {
            currentPage = generatedImages.count - 1
        }
    }

    private func saveImageToPhotos(_ image: UIImage) {
        imageSaver.writeToPhotoAlbum(image: image) { error in
            DispatchQueue.main.async {
                if let error = error {
                    self.saveAlertTitle = self.settings.localized("error")
                    self.saveAlertMessage = String(format: self.settings.localized("image_generator_save_failed") + ": %@", error.localizedDescription)
                } else {
                    self.saveAlertTitle = self.settings.localized("success")
                    self.saveAlertMessage = self.settings.localized("image_generator_saved")
                }
                self.showSaveAlert = true
            }
        }
    }
}

// MARK: - Image Saver Helper
class ImageSaver: NSObject {
    var onComplete: ((Error?) -> Void)?

    func writeToPhotoAlbum(image: UIImage, completion: @escaping (Error?) -> Void) {
        self.onComplete = completion
        UIImageWriteToSavedPhotosAlbum(image, self, #selector(saveCompleted(_:didFinishSavingWithError:contextInfo:)), nil)
    }

    @objc func saveCompleted(_ image: UIImage, didFinishSavingWithError error: Error?, contextInfo: UnsafeRawPointer) {
        onComplete?(error)
    }
}

// MARK: - ImageGeneratorSettingsSheet

private struct ImageGeneratorSettingsSheet: View {
    @EnvironmentObject var settings: AppSettings
    let availableModels: [AIModel]
    @Binding var selectedModelId: String
    @Binding var steps: Double
    @Binding var denoiseStrength: Double
    @Binding var promptText: String
    let isLoaded: Bool
    let isLoading: Bool
    let isGenerating: Bool
    let onLoad: () -> Void
    let onUnload: () -> Void

    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    // Model Picker
                    VStack(alignment: .leading, spacing: 12) {
                        Text(settings.localized("select_model_title"))
                            .font(.headline)
                        if availableModels.isEmpty {
                            Label(settings.localized("image_generator_no_models"), systemImage: "exclamationmark.triangle")
                                .foregroundStyle(.secondary)
                        } else {
                            Picker(settings.localized("select_model"), selection: $selectedModelId) {
                                ForEach(availableModels) { model in
                                    Text(model.name).tag(model.id)
                                }
                            }
                            .pickerStyle(.menu)
                            .tint(ApolloPalette.accentStrong)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    .padding()
                    .background(.regularMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 14))

                    // Steps Slider
                    ImageGenerationSettingsSlider(
                        title: "\(settings.localized("image_generator_iterations")): \(Int(steps))",
                        value: $steps, range: 1...50, step: 1,
                        identifier: "imageGenerator.steps"
                    )
                    .padding()
                    .background(.regularMaterial)
                    .clipShape(RoundedRectangle(cornerRadius: 14))

                    ImageExtrasEditor(prompt: $promptText, modelID: selectedModelId)
                        .disabled(isGenerating || isLoading)
                        .padding()
                        .background(.regularMaterial)
                        .clipShape(RoundedRectangle(cornerRadius: 14))

                    // Load / Unload
                    VStack(spacing: 12) {
                        Button {
                            onLoad()
                            dismiss()
                        } label: {
                            if isLoading {
                                HStack {
                                    ProgressView()
                                    Text(settings.localized("image_generator_loading_model"))
                                }
                                .frame(maxWidth: .infinity)
                                .frame(height: 50)
                            } else {
                                Text(settings.localized(isLoaded ? "reload_model" : "image_generator_load_model"))
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 50)
                            }
                        }
                        .liquidGlassPrimaryButton(cornerRadius: 12)
                        .disabled(availableModels.isEmpty || isLoading)

                        if isLoaded {
                            Button(role: .destructive) {
                                onUnload()
                                dismiss()
                            } label: {
                                Text(settings.localized("unload_model"))
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 50)
                            }
                            .background(
                                RoundedRectangle(cornerRadius: 12)
                                    .fill(ApolloPalette.destructive.opacity(0.10))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 12)
                                    .stroke(ApolloPalette.destructive.opacity(0.9), lineWidth: 1)
                            )
                            .foregroundStyle(ApolloPalette.destructive.opacity(0.98))
                        }
                    }
                }
                .padding()
            }
            .apolloScreenBackground()
            .navigationTitle(settings.localized("feature_settings_title"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(settings.localized("close")) { dismiss() }
                }
            }
        }
    }
}

private struct GeneratedMusicTrack: Identifiable {
    let id = UUID()
    var prompt: String
    let requestedDurationSeconds: Int
    let url: URL
}

public struct MusicGeneratorScreen: View {
    @EnvironmentObject var settings: AppSettings
    var onNavigateBack: (() -> Void)?
    var onNavigateToModels: (() -> Void)?

    @AppStorage("feature_music_model_name") private var selectedModelName: String = ""
    @State private var maxTokens: Double = 2048
    @State private var prompt: String = ""
    @State private var isGenerating: Bool = false
    @State private var generationStartedAt: Date?
    @State private var generatedTracks: [GeneratedMusicTrack] = []
    @State private var isLandscape = false
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @State private var durationSeconds: Double = 10.0
    @AppStorage("feature_music_live_generation") private var liveGeneration: Bool = false
    @AppStorage("feature_music_unlimited_duration") private var unlimitedDuration: Bool = false
    @AppStorage("feature_music_random_seed") private var randomSeed: Bool = true
    @AppStorage("feature_music_seed") private var musicSeed: Double = 0
    @State private var showSettings: Bool = false
    @State private var isLoading: Bool = false
    @State private var errorMessage: String? = nil

    @ObservedObject private var musicBackend = MusicGeneratorBackend.shared

    private var isCurrentModelLoaded: Bool {
        musicBackend.isLoaded && musicBackend.loadedModelName == selectedModelName
    }

    private let presetPrompts = [
        "Upbeat 80s Synthwave synth bass & drums",
        "Ambient relaxing acoustic piano & warm pads",
        "Epic cinematic trailer orchestral battle motif",
        "Chill Lo-Fi hip hop beat with rain sounds",
        "Energetic rock guitar riff with upbeat rhythm",
        "Smooth jazz saxophone melody with acoustic bass"
    ]

    public init(onNavigateBack: (() -> Void)? = nil, onNavigateToModels: (() -> Void)? = nil) {
        self.onNavigateBack = onNavigateBack
        self.onNavigateToModels = onNavigateToModels
    }

    private func ensureModelLoaded(force _: Bool = false) async -> Bool {
        guard !selectedModelName.isEmpty else { return false }
        guard let model = selectedFeatureModel(named: selectedModelName) else { return false }
        guard ModelDownloadViewModel.shared.isDownloaded(model) else { return false }
        return await musicBackend.loadModel(modelName: selectedModelName)
    }

    /// Screenshot automation (Debug only): show an injected audio file as the result.
    private var isInjectingResult: Bool {
        #if DEBUG
        return ScreenshotHooks.injectMusicURL != nil
        #else
        return false
        #endif
    }

    public var body: some View {
        Group {
            if selectedModelName.isEmpty && !isInjectingResult {
                VStack(spacing: 16) {
                    Image(systemName: "music.note")
                        .font(.system(size: 48, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text(settings.localized("music_generator_download_model"))
                        .font(.title3.weight(.bold))
                        .multilineTextAlignment(.center)
                    Text(settings.localized("music_generator_download_model_desc"))
                        .font(.subheadline)
                        .foregroundStyle(.white.opacity(0.7))
                        .multilineTextAlignment(.center)
                        .padding(.horizontal)
                    Button {
                        if let onNavigateToModels {
                            onNavigateToModels()
                        } else {
                            showSettings = true
                        }
                    } label: {
                        HStack {
                            Spacer()
                            Image(systemName: "arrow.down.circle")
                            Text(settings.localized("download_models"))
                            Spacer()
                        }
                        .frame(height: 50)
                        .contentShape(Rectangle())
                    }
                    .frame(maxWidth: 260)
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                VStack(spacing: 0) {
                    if isLandscape && verticalSizeClass == .compact {
                        // Short landscape screens (iPhone, folded iPhone Duo): inputs and
                        // the action button lead, tracks trail, so the tracks stay visible.
                        // Taller screens keep the single scrolling column.
                        ApolloHingeSplit(alignment: .top, spacing: 0) {
                            VStack(spacing: 12) {
                                ScrollView {
                                    musicInputs(includesDuration: false)
                                        .padding([.horizontal, .top])
                                }
                                musicFooter
                            }
                        } trailing: {
                            // The duration slider sits at the bottom of this column, level
                            // with the action button, so the leading column fits the
                            // prompt and button without scrolling.
                            VStack(spacing: 12) {
                                ScrollViewReader { scrollProxy in
                                    ScrollView {
                                        musicTracks
                                            .padding([.horizontal, .top])
                                    }
                                    .onChange(of: generatedTracks.count) { _, _ in
                                        if let latest = generatedTracks.last {
                                            withAnimation { scrollProxy.scrollTo(latest.id, anchor: .bottom) }
                                        }
                                    }
                                }
                                durationControls
                                    .padding(.horizontal)
                                    .padding(.bottom, 8)
                            }
                        }
                    } else {
                        ScrollViewReader { scrollProxy in
                            ScrollView {
                                VStack(spacing: 14) {
                                    musicInputs()
                                    musicTracks
                                }
                                .padding()
                            }
                            .onChange(of: generatedTracks.count) { _, _ in
                                if let latest = generatedTracks.last {
                                    withAnimation { scrollProxy.scrollTo(latest.id, anchor: .bottom) }
                                }
                            }
                        }

                        musicFooter
                    }
                }
                .onGeometryChange(for: Bool.self) { $0.size.width > $0.size.height } action: { isLandscape = $0 }
            }
        }
        .navigationTitle(settings.localized("feature_music_generator"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    musicBackend.unloadModel(reason: "music-back-button")
                    onNavigateBack?()
                } label: {
                    Image(systemName: "arrow.left")
                }
                .tint(.white)
                .accessibilityIdentifier("nav_back_button")
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button {
                    showSettings = true
                } label: {
                    Image(systemName: "slider.horizontal.3")
                }
                .disabled(isGenerating || isLoading)
                .tint(.white)
                .accessibilityIdentifier("feature_settings_button")
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: .constant(false),
                enableVision: .constant(false),
                enableAudio: nil,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: false,
                visionToggleTitleKey: "",
                audioToggleTitleKey: nil,
                visionAvailableCheck: nil,
                writingMode: nil,
                modelFilter: isMusicGenerationFeatureModel,
                onLoad: {
                    isLoading = true
                    defer { isLoading = false }
                    _ = await ensureModelLoaded(force: true)
                },
                onUnload: { musicBackend.unloadModel(reason: "music-settings-unload") },
                showsThinkingToggle: false,
                extraModelConfigsContent: AnyView(musicGenerationSettings),
                settingsScope: ModelSettingsScope.music
            )
            .environmentObject(settings)
        }
        #if DEBUG
        .task {
            guard ScreenshotHooks.autotest == "music" else { return }
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            ScreenshotHooks.autotestLog("generating with \(selectedModelName), prompt: \(prompt)")
            generateMusic()
        }
        .onChange(of: errorMessage) { _, message in
            if ScreenshotHooks.autotest == "music", let message { ScreenshotHooks.autotestLog("music error: \(message)") }
        }
        .onChange(of: generatedTracks.count) { _, count in
            guard ScreenshotHooks.autotest == "music", let track = generatedTracks.last else { return }
            let bytes = (try? FileManager.default.attributesOfItem(atPath: track.url.path)[.size] as? Int) ?? 0
            ScreenshotHooks.autotestLog("music tracks: \(count), last \(track.url.lastPathComponent) \(bytes) bytes")
        }
        #endif
        #if DEBUG
        .onChange(of: settings.selectedLanguage) { _, language in
            // Screenshot automation: the prompt and the finished track's title follow the app language.
            guard let text = ScreenshotHooks.injectedPrompt("music", for: language) else { return }
            prompt = text
            for index in generatedTracks.indices { generatedTracks[index].prompt = text }
        }
        #endif
        .onAppear {
            #if DEBUG
            // Screenshot automation: prefill the prompt.
            if prompt.isEmpty, let text = ScreenshotHooks.injectedPrompt("music", for: settings.selectedLanguage) ?? ScreenshotHooks.musicPrompt {
                prompt = text
            }
            #endif
            Task {
                let available = downloadableFeatureModels().filter(isMusicGenerationFeatureModel)
                if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                    selectedModelName = available.first?.name ?? ""
                }
            }
        }
        .onDisappear {
            if UIApplication.shared.applicationState == .active {
                musicBackend.unloadModel(reason: "music-screen-disappeared-active")
            }
        }
    }

    private var musicGenerationSettings: some View {
        VStack(spacing: 8) {
            if musicBackend.supportsLockedScreenGeneration {
                Text(settings.localized("music_locked_screen_supported"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Toggle(settings.localized("music_live_generation"), isOn: $liveGeneration)
                .tint(ApolloPalette.accentStrong)
                .foregroundColor(.white)
                .disabled(isGenerating || isLoading)

            if liveGeneration {
                Toggle(settings.localized("music_unlimited_duration"), isOn: $unlimitedDuration)
                    .tint(ApolloPalette.accentStrong)
                    .foregroundColor(.white)
                    .disabled(isGenerating || isLoading)
            }
            Toggle(settings.localized("image_generator_random_seed"), isOn: $randomSeed)
                .tint(ApolloPalette.accentStrong)
                .foregroundColor(.white)
                .disabled(isGenerating || isLoading)

            if !randomSeed {
                HStack {
                    Text(settings.localized("image_generator_seed"))
                    Spacer()
                    Text("\(Int(musicSeed))")
                        .monospacedDigit()
                }
                .foregroundColor(.white)
                Slider(value: $musicSeed, in: 0...999_999, step: 1)
                    .tint(ApolloPalette.accentStrong)
                    .disabled(isGenerating || isLoading)
            }
        }
    }

    /// Prompt, duration, and error. With `includesDuration` false (the two-column
    /// layout), the duration slider moves to the tracks column instead.
    private func musicInputs(includesDuration: Bool = true) -> some View {
        VStack(spacing: 14) {
            // Prompt Input Card
            promptInputCard

            if includesDuration {
                durationControls
            }

            if let errorMessage {
                Text(errorMessage)
                    .foregroundColor(.red)
                    .font(.caption)
                    .padding(.horizontal)
            }
        }
    }

    @ViewBuilder
    private var durationControls: some View {
        if !liveGeneration || !unlimitedDuration {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text(settings.localized("music_duration_label"))
                        .font(.subheadline)
                    Spacer()
                    Text("\(Int(durationSeconds))s")
                        .font(.subheadline)
                        .bold()
                        .foregroundStyle(ApolloPalette.accentStrong)
                }
                Slider(value: $durationSeconds, in: 1...600, step: 1)
                    .tint(ApolloPalette.accentStrong)
            }
            .padding(.horizontal)
            .padding(.vertical, 12)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.white.opacity(0.14), lineWidth: 1)
            )
        }
    }

    private var musicTracks: some View {
        VStack(spacing: 14) {
            ForEach(generatedTracks) { track in
                VStack(spacing: 14) {
                    HStack {
                        Image(systemName: "waveform.circle.fill")
                            .font(.title2)
                            .foregroundStyle(ApolloPalette.accentStrong)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(track.prompt)
                                .font(.subheadline)
                                .bold()
                                .lineLimit(1)
                            Text(String(format: settings.localized("music_audio_clip_seconds"), track.requestedDurationSeconds))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        ShareLink(item: track.url) {
                            Image(systemName: "square.and.arrow.down")
                                .font(.system(size: 16, weight: .semibold))
                                .frame(width: 40, height: 40)
                        }
                        .featureActionIconButtonStyle()
                        .accessibilityLabel(settings.localized("save"))
                        AudioPlaybackButton(url: track.url, allowsBackgroundPlayback: true)
                    }
                }
                .padding()
                .background(.ultraThinMaterial)
                .clipShape(RoundedRectangle(cornerRadius: 16))
                .overlay(
                    RoundedRectangle(cornerRadius: 16)
                        .stroke(Color.white.opacity(0.14), lineWidth: 1)
                )
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("music_track")
                .id(track.id)
            }
        }
    }

    @ViewBuilder
    private var musicFooter: some View {
        if isGenerating && !(liveGeneration && unlimitedDuration) {
            ProgressView(value: musicBackend.progress)
                .tint(ApolloPalette.accentStrong)
                .padding(.horizontal)
                .padding(.bottom, 10)
        }

        Button {
            if isGenerating {
                musicBackend.stopLiveGeneration()
            } else {
                generateMusic()
            }
        } label: {
            HStack(spacing: 8) {
                if isLoading {
                    ProgressView()
                        .tint(.white)
                        .scaleEffect(0.85)
                } else {
                    Image(systemName: isGenerating ? "stop.fill" : "sparkles")
                        .font(.system(size: 13, weight: .bold))
                }
                if isGenerating {
                    TimelineView(.periodic(from: .now, by: 1)) { context in
                        let elapsed = max(0, Int(context.date.timeIntervalSince(generationStartedAt ?? context.date)))
                        Text("\(settings.localized("music_stop_generation")) · \(String(format: "%02d:%02d", elapsed / 60, elapsed % 60))")
                            .monospacedDigit()
                            .lineLimit(1)
                    }
                } else {
                    Text(settings.localized(isLoading ? "model_loading" : "generate_music"))
                        .lineLimit(1)
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 52)
        }
        .foregroundStyle(.white)
        .liquidGlassPrimaryButton(cornerRadius: 12)
        .disabled(isLoading || (!isGenerating && prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
        .accessibilityIdentifier("music_generate_button")
        .padding(.horizontal)
        .padding(.bottom, 8)
    }

    @ViewBuilder
    private var promptInputCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(settings.localized("music_prompt_label"))
                .font(.headline)

            ZStack(alignment: .topLeading) {
                if prompt.isEmpty {
                    Text(settings.localized("prompt_hint_music"))
                        .foregroundStyle(.white.opacity(0.35))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 12)
                }
                TextEditor(text: $prompt)
                    .accessibilityIdentifier("music_prompt")
                    .screenshotAutocorrectionDisabled()
                    .frame(minHeight: 120)
                    .padding(8)
                    .scrollContentBackground(.hidden)
                    .background(Color.white.opacity(0.02))
                    .clipShape(RoundedRectangle(cornerRadius: 12))
            }

            Text(settings.localized("music_style_presets"))
                .font(.caption)
                .foregroundStyle(.secondary)
                .padding(.top, 4)

            presetChipsView
        }
        .padding(.horizontal)
        .padding(.vertical, 12)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(Color.white.opacity(0.14), lineWidth: 1)
        )
    }

    @ViewBuilder
    private var presetChipsView: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(presetPrompts, id: \.self) { preset in
                    Button {
                        prompt = preset
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "waveform")
                            Text(preset)
                        }
                        .font(.caption)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Capsule().fill(.ultraThinMaterial))
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func generateMusic() {
        dismissKeyboard()
        let requestedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !requestedPrompt.isEmpty else { return }
        guard !isGenerating, !isLoading else { return }
        let requestedDuration = Int(durationSeconds)
        let requestedModel = selectedModelName
        let requestedLive = liveGeneration
        let requestedUnlimited = liveGeneration && unlimitedDuration
        let requestedSeed: UInt64? = randomSeed ? nil : UInt64(min(999_999, max(0, musicSeed)))
        #if DEBUG
        if let injected = ScreenshotHooks.injectMusicURL {
            if requestedUnlimited {
                // Live generation in progress (Duo simulator): a running timer, no audio.
                generationStartedAt = Date().addingTimeInterval(-24)
                isGenerating = true
                errorMessage = nil
                return
            }
            generationStartedAt = Date()
            isGenerating = true
            errorMessage = nil
            Task {
                try? await Task.sleep(nanoseconds: ScreenshotHooks.injectedResultDelay)
                let seconds = (try? AVAudioFile(forReading: injected)).map { Double($0.length) / $0.processingFormat.sampleRate }
                // The duration setting shows the clip's own length.
                if let seconds { durationSeconds = min(600, max(1, ceil(seconds))) }
                generatedTracks.append(
                    GeneratedMusicTrack(
                        prompt: requestedPrompt,
                        requestedDurationSeconds: Int(ceil(seconds ?? Double(requestedDuration))),
                        url: injected
                    )
                )
                isGenerating = false
            }
            return
        }
        #endif
        isLoading = true
        Task {
            if !isCurrentModelLoaded {
                let success = await ensureModelLoaded(force: false)
                guard success else {
                    isLoading = false
                    errorMessage = musicBackend.errorMessage
                    return
                }
            }
            await MainActor.run {
                isLoading = false
                generationStartedAt = Date()
                isGenerating = true
                errorMessage = nil
            }

            let backend = MusicGeneratorBackend.shared
            if let outputURL = await backend.generateMusic(
                modelName: requestedModel,
                prompt: requestedPrompt,
                durationSeconds: Double(requestedDuration),
                live: requestedLive,
                unlimited: requestedUnlimited,
                seed: requestedSeed
            ) {
                await MainActor.run {
                    generatedTracks.append(
                        GeneratedMusicTrack(
                            prompt: requestedPrompt,
                            requestedDurationSeconds: Int(ceil(backend.generatedDurationSeconds)),
                            url: outputURL
                        )
                    )
                    isGenerating = false
                    #if DEBUG
                    ScreenshotHooks.saveOutput(copyOf: outputURL, as: "music.\(outputURL.pathExtension.isEmpty ? "wav" : outputURL.pathExtension)")
                    #endif
                }
            } else {
                await MainActor.run {
                    isGenerating = false
                    errorMessage = backend.errorMessage
                }
            }
        }
    }
}

// MARK: - Text to Speech

/// Reads pasted or typed text aloud with the same iOS system voice the other features use
/// (`OnDeviceTtsManager`). The toolbar's settings button opens Settings, where the voice guidance lives.
struct TextToSpeechScreen: View {
    @EnvironmentObject var settings: AppSettings
    @ObservedObject private var ttsManager = OnDeviceTtsManager.shared
    @State private var inputText: String = ""

    let onNavigateBack: () -> Void
    let onNavigateToSettings: () -> Void

    private static let speechKey = "text-to-speech"

    private var isSpeaking: Bool { ttsManager.isSpeaking(key: Self.speechKey) }

    private var hasText: Bool { !inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    private var wordCount: Int {
        var count = 0
        inputText.enumerateSubstrings(in: inputText.startIndex..., options: [.byWords, .substringNotRequired]) { _, _, _, _ in
            count += 1
        }
        return count
    }

    var body: some View {
        VStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Text(String(format: settings.localized("tts_word_count"), wordCount))
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()

                    Spacer()

                    Button {
                        #if canImport(UIKit)
                        if let clip = UIPasteboard.general.string, !clip.isEmpty {
                            inputText += clip
                        }
                        #endif
                    } label: {
                        Image(systemName: "doc.on.clipboard")
                            .font(.system(size: 18, weight: .semibold))
                            .frame(width: 44, height: 44)
                    }
                    .featureActionIconButtonStyle()
                    .accessibilityLabel(settings.localized("tts_paste_button"))

                    if !inputText.isEmpty {
                        Button {
                            inputText = ""
                            ttsManager.stopIfMatching(key: Self.speechKey)
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 18, weight: .semibold))
                                .frame(width: 44, height: 44)
                        }
                        .featureActionIconButtonStyle()
                        .accessibilityLabel(settings.localized("tts_clear_button"))
                    }
                }

                ZStack(alignment: .topLeading) {
                    TextEditor(text: $inputText)
                        .padding(8)
                        .scrollContentBackground(.hidden)
                        .background(Color.white.opacity(0.02))
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .accessibilityIdentifier("tts_input")

                    if inputText.isEmpty {
                        Text(settings.localized("tts_input_hint"))
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 13)
                            .padding(.vertical, 16)
                            .allowsHitTesting(false)
                    }
                }
                .frame(maxHeight: .infinity)
            }
            .padding(.horizontal)
            .padding(.vertical, 12)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(
                RoundedRectangle(cornerRadius: 16)
                    .stroke(Color.white.opacity(0.14), lineWidth: 1)
            )
            .padding(.horizontal)

            Button {
                dismissKeyboard()
                ttsManager.toggleSpeaking(inputText, fallbackLanguage: settings.selectedLanguage, key: Self.speechKey)
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: isSpeaking ? "stop.fill" : "speaker.wave.2.fill")
                        .font(.system(size: 14, weight: .bold))
                    Text(settings.localized(isSpeaking ? "tts_stop_button" : "tts_speak_button"))
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 52)
            }
            .foregroundStyle(.white)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .disabled(!isSpeaking && !hasText)
            .accessibilityIdentifier("tts_speak")
            .padding(.horizontal)
            .padding(.bottom, 8)
        }
        .padding(.top, 12)
        .navigationTitle(settings.localized("feature_text_to_speech"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .simultaneousGesture(TapGesture().onEnded { dismissKeyboard() })
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    ttsManager.stopIfMatching(key: Self.speechKey)
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button {
                    ttsManager.stopIfMatching(key: Self.speechKey)
                    onNavigateToSettings()
                } label: {
                    Image(systemName: "slider.horizontal.3")
                }
            }
        }
        .onDisappear {
            ttsManager.stopIfMatching(key: Self.speechKey)
        }
    }
}

// MARK: - Model speech (LFM3 Audio / Omni)

/// Plays speech as a model generates it (LFM3 Audio / Omni: mono float PCM at 24 kHz) and follows its loudness at the
/// playback position, for the VibeVoice orb. Used by VibeVoice and Live Camera when the model speaks for itself.
@MainActor
final class ModelSpeechPlayer: ObservableObject {
    @Published private(set) var isSpeaking = false

    /// Speech held back before playback starts, so a slower model step doesn't stutter the start.
    private static let startBufferSeconds = 0.24
    /// When the model falls behind and the queue runs dry, playback pauses until this much is ready again: one short
    /// wait instead of a run of stutters (a hot phone generates speech barely faster than it plays).
    private static let rebufferSeconds = 0.6
    private var bufferSeconds = startBufferSeconds

    private var engine: AVAudioEngine?
    private var player: AVAudioPlayerNode?
    private var format: AVAudioFormat?
    private var generation = 0
    private var ended = true
    private var started = false
    private var pending: [[Float]] = []
    private var pendingSamples = 0
    private var outstanding = 0
    private let meter = SpeechLevelMeter()

    /// Starts a reply at `sampleRate`; `write` its speech as it arrives, then `end`.
    func begin(sampleRate: Int) {
        stop()
        ended = false
        started = false
        bufferSeconds = Self.startBufferSeconds
        pending = []
        pendingSamples = 0
        outstanding = 0
        if format?.sampleRate != Double(sampleRate) || engine == nil {
            teardown()
            guard let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1,
                                          interleaved: false) else { return }
            let engine = AVAudioEngine()
            let player = AVAudioPlayerNode()
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: fmt)
            self.engine = engine
            self.player = player
            self.format = fmt
        }
        meter.reset(sampleRate: sampleRate)
    }

    func write(_ pcm: [Float]) {
        guard !ended, !pcm.isEmpty else { return }
        if started {
            schedule(pcm)
            return
        }
        pending.append(pcm)
        pendingSamples += pcm.count
        if Double(pendingSamples) >= bufferSeconds * (format?.sampleRate ?? 24000) { startPlayback() }
    }

    /// No more speech for this reply; `isSpeaking` turns false once it has been heard.
    func end() {
        guard !ended else { return }
        ended = true
        if !started && !pending.isEmpty { startPlayback() }
        if outstanding == 0 { isSpeaking = false }
    }

    /// Stops the reply's voice now.
    func stop() {
        generation += 1
        ended = true
        pending = []
        player?.stop()
        outstanding = 0
        started = false
        meter.reset(sampleRate: Int(format?.sampleRate ?? 24000))
        isSpeaking = false
    }

    /// Loudness (0..1) of the reply at the playback position.
    nonisolated func level() -> Float {
        meter.level()
    }

    private func startPlayback() {
        guard let engine, let player else { return }
        do {
            let session = AVAudioSession.sharedInstance()
            if session.category != .playAndRecord {
                // VibeVoice's microphone uses playAndRecord on the loudspeaker; keep that so both work together.
                try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothHFP])
            }
            try session.setActive(true)
            if !engine.isRunning {
                engine.prepare()
                try engine.start()
            }
        } catch {
            vibeVoiceLog("speech playback failed to start: \(error.localizedDescription)")
            return
        }
        started = true
        isSpeaking = true
        let queued = pending
        pending = []
        pendingSamples = 0
        queued.forEach(schedule)
        player.play()
        meter.start(player: player)
    }

    private func schedule(_ pcm: [Float]) {
        guard let player, let format,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count)) else { return }
        buffer.frameLength = AVAudioFrameCount(pcm.count)
        pcm.withUnsafeBufferPointer { src in
            buffer.floatChannelData![0].update(from: src.baseAddress!, count: pcm.count)
        }
        meter.add(pcm)
        outstanding += 1
        let gen = generation
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            Task { @MainActor in
                guard let self, gen == self.generation else { return }
                self.outstanding -= 1
                guard self.outstanding <= 0 else { return }
                if self.ended {
                    self.isSpeaking = false
                } else if self.started {
                    // The model fell behind: wait for more speech (paused, so the position and the level meter stay
                    // in step) instead of playing it in stutters.
                    self.player?.pause()
                    self.started = false
                    self.bufferSeconds = Self.rebufferSeconds
                    vibeVoiceLog("speech playback waiting for the model")
                }
            }
        }
    }

    private func teardown() {
        player?.stop()
        engine?.stop()
        engine = nil
        player = nil
        format = nil
    }

    deinit {
        engine?.stop()
    }
}

/// Loudness of the scheduled speech in 20 ms blocks, read at the player's position from any thread.
private final class SpeechLevelMeter: @unchecked Sendable {
    private let lock = NSLock()
    private var blocks: [Float] = []
    private var blockSize = 480
    private weak var player: AVAudioPlayerNode?

    func reset(sampleRate: Int) {
        lock.lock(); defer { lock.unlock() }
        blocks = []
        blockSize = max(1, sampleRate / 50)
        player = nil
    }

    func start(player: AVAudioPlayerNode) {
        lock.lock(); self.player = player; lock.unlock()
    }

    func add(_ pcm: [Float]) {
        var out: [Float] = []
        var i = 0
        lock.lock(); let size = blockSize; lock.unlock()
        while i < pcm.count {
            let end = min(i + size, pcm.count)
            var sum: Float = 0
            for j in i..<end { sum += pcm[j] * pcm[j] }
            out.append(min(1, (sum / Float(end - i)).squareRoot() * 3.2))
            i = end
        }
        lock.lock(); blocks += out; lock.unlock()
    }

    func level() -> Float {
        lock.lock(); defer { lock.unlock() }
        guard let player, let nodeTime = player.lastRenderTime, let time = player.playerTime(forNodeTime: nodeTime) else { return 0 }
        let index = Int(time.sampleTime) / blockSize
        guard index >= 0, index < blocks.count else { return 0 }
        return blocks[index]
    }
}

// MARK: - Live Camera (LFM3 Omni)

/// The microphone for a live transcription: 16 kHz mono chunks as it records (VibeVoice's chunk conversion), and the
/// whole recording as a float WAV when it stops (the file the transcriber keeps and plays).
@MainActor
final class LiveMicRecorder: ObservableObject {
    @Published private(set) var isRecording = false
    private var engine: AVAudioEngine?
    private let samples = LiveMicSamples()

    func start(onChunk: @escaping @Sendable ([Float]) -> Void) async -> Bool {
        guard !isRecording, await AVAudioApplication.requestRecordPermission() else { return false }
        samples.reset()
        let samples = samples
        do {
            let box = try await Task.detached(priority: .userInitiated) { () throws -> VibeVoiceEngineBox in
                let session = AVAudioSession.sharedInstance()
                try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothHFP])
                try session.setActive(true)
                let engine = AVAudioEngine()
                let input = engine.inputNode
                let format = input.outputFormat(forBus: 0)
                input.installTap(onBus: 0, bufferSize: 1600, format: format) { buffer, _ in
                    guard let chunk = VibeVoiceChunk(copying: buffer, want16k: true), !chunk.samples16k.isEmpty else { return }
                    samples.append(chunk.samples16k)
                    onChunk(chunk.samples16k)
                }
                engine.prepare()
                try engine.start()
                return VibeVoiceEngineBox(engine: engine)
            }.value
            engine = box.engine
            isRecording = true
            return true
        } catch {
            vibeVoiceLog("live transcription microphone failed: \(error.localizedDescription)")
            return false
        }
    }

    /// Stops and writes the recording to `url`; nil if nothing was recorded.
    func stop(writeTo url: URL) -> URL? {
        if let engine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        engine = nil
        isRecording = false
        let recorded = samples.take()
        guard !recorded.isEmpty, (try? VibeVoiceListener.float32Wav(recorded).write(to: url)) != nil else { return nil }
        return url
    }
}

private final class LiveMicSamples: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private var counted = 0
    private var limitReached = false
    /// Counts samples (the live transcription's time limit); returns the total so far.
    func add(_ n: Int) -> Int { lock.lock(); defer { lock.unlock() }; counted += n; return counted }
    /// True the first time only.
    func markLimitReached() -> Bool { lock.lock(); defer { lock.unlock() }; if limitReached { return false }; limitReached = true; return true }
    func reset() { lock.lock(); samples = []; lock.unlock() }
    func append(_ s: [Float]) { lock.lock(); samples += s; lock.unlock() }
    func take() -> [Float] { lock.lock(); defer { samples = []; lock.unlock() }; return samples }
}

/// A transcription's text as the model writes it, shared between the model's thread and the screen.
final class TranscriptProgress: @unchecked Sendable {
    private let lock = NSLock()
    private var text = ""
    private var done = false

    /// Adds a piece and returns the text so far.
    func append(_ piece: String) -> String {
        lock.lock(); defer { lock.unlock() }
        text += piece
        return text
    }

    func finish() {
        lock.lock(); done = true; lock.unlock()
    }

    var current: String {
        lock.lock(); defer { lock.unlock() }
        return text
    }

    var finished: Bool {
        lock.lock(); defer { lock.unlock() }
        return done
    }
}

/// The camera for Live Camera: a preview, and frames kept at 2 per second (as LFM3 Omni samples video), upright and
/// scaled to a 384 px longest edge (about 110 image tokens; faster first speech than 512 px with the same answers, as
/// measured on Android), for the turn to send with the user's audio.
final class LiveCameraCapture: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    @Published private(set) var isRunning = false
    @Published var useFrontCamera = false
    /// The camera in use, for the preview's rotation.
    @Published private(set) var device: AVCaptureDevice?
    /// iPhone Duo: true while folded (the outer screen is lit), false while open, nil on other devices. The front
    /// camera is the one beside the lit screen.
    private var folded: Bool?
    private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
    private var rotationObservation: NSKeyValueObservation?
    private var output: AVCaptureVideoDataOutput?

    static let frameEdge = 384
    private static let frameInterval: TimeInterval = 0.5
    private static let frameBuffer = 24

    private let queue = DispatchQueue(label: "live-camera")
    private let lock = NSLock()
    private var frames: [(time: TimeInterval, frame: DirectLlamaCppBackend.VoiceFrame)] = []
    private var lastFrame: TimeInterval = 0
    private let ciContext = CIContext()
    private var configuredFront: Bool?
    private var configuredFolded: Bool?

    static func requestAccess() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .video)
        default: return false
        }
    }

    func start() {
        let front = useFrontCamera
        queue.async { [self] in
            if configuredFront != front || (front && configuredFolded != folded) { configure(front: front) }
            if !session.isRunning { session.startRunning() }
            let audio = AVAudioSession.sharedInstance()
            vibeVoiceLog("live camera started: audio \(audio.category.rawValue) \(audio.mode.rawValue), in \(audio.currentRoute.inputs.map { "\($0.portType.rawValue) \($0.selectedDataSource?.dataSourceName ?? "-")" }), out \(audio.currentRoute.outputs.map { $0.portType.rawValue })")
            DispatchQueue.main.async { self.isRunning = self.session.isRunning }
        }
    }

    func stop() {
        queue.async { [self] in
            if session.isRunning { session.stopRunning() }
            lock.lock(); frames = []; lock.unlock()
            DispatchQueue.main.async { self.isRunning = false }
        }
    }

    private func configure(front: Bool) {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        // Video only: the camera must leave the audio session to the microphone (voice processing, the echo
        // canceller) as VibeVoice sets it up.
        session.automaticallyConfiguresApplicationAudioSession = false
        session.usesApplicationAudioSession = true
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }
        // The model gets 384 px frames: 720p is plenty for them and the preview, and costs far less than 1080p.
        session.sessionPreset = .hd1280x720
        guard let device = front ? frontCamera() : AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            vibeVoiceLog("live camera: no camera")
            return
        }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        self.output = output
        // The camera's own YUV format: no conversion of every frame (only the 2 a second that are kept get converted).
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { return }
        session.addOutput(output)
        if front, let connection = output.connection(with: .video), connection.isVideoMirroringSupported {
            connection.isVideoMirrored = true
        }
        // Frames level with the horizon however the device is held (portrait, landscape, a Duo opened or closed).
        let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
        rotationCoordinator = coordinator
        applyCaptureRotation(coordinator.videoRotationAngleForHorizonLevelCapture)
        rotationObservation = coordinator.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) { [weak self] coordinator, _ in
            let angle = coordinator.videoRotationAngleForHorizonLevelCapture
            self?.queue.async { self?.applyCaptureRotation(angle) }
        }
        configuredFront = front
        configuredFolded = folded
        DispatchQueue.main.async { self.device = device }
        lock.lock(); frames = []; lock.unlock()
    }

    private func applyCaptureRotation(_ angle: CGFloat) {
        guard let connection = output?.connection(with: .video), connection.isVideoRotationAngleSupported(angle) else { return }
        connection.videoRotationAngle = angle
    }

    /// The camera facing the user. On iPhone Duo, the inner camera while open and the outer one while folded.
    private func frontCamera() -> AVCaptureDevice? {
        if #available(iOS 27.1, *), let folded {
            let type: AVCaptureDevice.DeviceType = folded ? .builtInOuterUltraWideCamera : .builtInInnerUltraWideCamera
            if let device = AVCaptureDevice.DiscoverySession(deviceTypes: [type], mediaType: .video, position: .unspecified).devices.first {
                return device
            }
        }
        return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
    }

    /// iPhone Duo hinge: closed or open. The front camera follows it.
    func hingeChanged(closed: Bool?) {
        queue.async { [self] in
            guard folded != closed else { return }
            folded = closed
            guard session.isRunning, configuredFront == true else { return }
            configure(front: true)
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastFrame >= Self.frameInterval, let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        lastFrame = now
        guard let frame = rgbFrame(pixels) else { return }
        lock.lock()
        frames.append((now, frame))
        if frames.count > Self.frameBuffer { frames.removeFirst(frames.count - Self.frameBuffer) }
        lock.unlock()
    }

    /// `count` frames spread over the last `span` seconds (the user's turn), the newest included.
    func turnFrames(span: TimeInterval, count: Int) -> [DirectLlamaCppBackend.VoiceFrame] {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock(); let all = frames; lock.unlock()
        var inTurn = all.filter { now - $0.time <= span + Self.frameInterval }
        if inTurn.isEmpty, let last = all.last { inTurn = [last] }
        let picked = inTurn.count > count
            ? (0..<count).map { i in inTurn[min(inTurn.count - 1, Int(Double(inTurn.count - 1) * Double(i + 1) / Double(count)))] }
            : inTurn
        // Which frames the turn got: how old, from which camera, and how bright (a new scene shows a new number).
        let described = picked.map { entry -> String in
            let rgb = entry.frame.rgb
            let step = max(1, rgb.count / 4096)
            var sum = 0, n = 0
            var i = 0
            while i < rgb.count { sum += Int(rgb[i]); n += 1; i += step }
            return String(format: "age %.1f s, brightness %d", now - entry.time, n > 0 ? sum / n : -1)
        }
        vibeVoiceLog("live camera frames: \(all.count) buffered, camera \(configuredFront == true ? "front" : "back"), sent [\(described.joined(separator: "; "))]")
        return picked.map(\.frame)
    }

    private func rgbFrame(_ pixels: CVPixelBuffer) -> DirectLlamaCppBackend.VoiceFrame? {
        var image = CIImage(cvPixelBuffer: pixels)
        let scale = min(1, CGFloat(Self.frameEdge) / max(image.extent.width, image.extent.height))
        image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let width = Int(image.extent.width.rounded(.down))
        let height = Int(image.extent.height.rounded(.down))
        guard width > 0, height > 0 else { return nil }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        ciContext.render(image, toBitmap: &rgba, rowBytes: width * 4,
                         bounds: CGRect(x: image.extent.origin.x, y: image.extent.origin.y, width: CGFloat(width), height: CGFloat(height)),
                         format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        var rgb = Data(count: width * height * 3)
        rgb.withUnsafeMutableBytes { out in
            let dst = out.bindMemory(to: UInt8.self)
            for i in 0..<(width * height) {
                dst[i * 3] = rgba[i * 4]
                dst[i * 3 + 1] = rgba[i * 4 + 1]
                dst[i * 3 + 2] = rgba[i * 4 + 2]
            }
        }
        return DirectLlamaCppBackend.VoiceFrame(rgb: rgb, width: width, height: height)
    }
}

/// The camera preview layer.
private struct LiveCameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    /// The camera in use: the preview turns with it (RotationCoordinator).
    let device: AVCaptureDevice?
    /// iPhone Duo: called with true when folded, false when open, nil when the hinge is unknown.
    let onHinge: (Bool?) -> Void

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        var device: AVCaptureDevice?
        var coordinator: AVCaptureDevice.RotationCoordinator?
        var observation: NSKeyValueObservation?

        func applyRotation(_ angle: CGFloat) {
            guard let connection = previewLayer.connection, connection.isVideoRotationAngleSupported(angle) else { return }
            connection.videoRotationAngle = angle
        }
    }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        if #available(iOS 27.1, *) {
            let onHinge = onHinge
            view.addInteraction(UIHingeInteraction { _, update in
                guard let hinge = update.hinge, hinge.status != .unknown else { onHinge(nil); return }
                onHinge(hinge.status == .closed)
            })
        }
        return view
    }

    func updateUIView(_ view: PreviewView, context: Context) {
        guard let device, device !== view.device else { return }
        view.device = device
        let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: view.previewLayer)
        view.coordinator = coordinator
        view.applyRotation(coordinator.videoRotationAngleForHorizonLevelPreview)
        view.observation = coordinator.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.new]) { [weak view] coordinator, _ in
            let angle = coordinator.videoRotationAngleForHorizonLevelPreview
            Task { @MainActor in view?.applyRotation(angle) }
        }
    }
}

/// Live Camera: point the camera and talk. LFM3 Omni 2B sees the frames from each spoken turn and answers out loud.
/// The microphone, turn taking and orb are VibeVoice's (VibeVoiceListener, VibeVoiceOrb).
struct LiveCameraScreen: View {
    @EnvironmentObject var settings: AppSettings
    @ObservedObject private var llm = LLMBackend.shared
    @AppStorage("feature_live_camera_model_name") private var selectedModelName: String = ""
    @AppStorage("feature_live_camera_live_conversation") private var liveConversation: Bool = false
    /// Hold to talk: the microphone takes a turn only while the orb is held.
    @AppStorage("feature_live_camera_hold_to_talk") private var holdToTalk: Bool = false
    /// Noise filter and interrupt strength sliders, 0...1 (0.5 = the built-in levels).
    @AppStorage("feature_live_camera_noise_filter") private var noiseFilter: Double = 0.5
    @AppStorage("feature_live_camera_interrupt_strength") private var interruptStrength: Double = 0.5
    @State private var isHolding = false
    /// Where the speech projector runs (it sees the frames, hears the user, makes the voice): "cpu" (default) or "gpu".
    @AppStorage("feature_live_camera_audio_backend") private var audioBackend: String = "cpu"
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var listener = VibeVoiceListener()
    @StateObject private var speechPlayer = ModelSpeechPlayer()
    @StateObject private var camera = LiveCameraCapture()
    @State private var maxTokens: Double = 8192
    @State private var voiceState: VibeVoiceState = .idle
    @State private var isChatActive = false
    @State private var isPaused = false
    @State private var isStartingListener = false
    @State private var isLoading = false
    @State private var errorMessage: String?
    @State private var showSettings = false
    @State private var cameraAllowed = true
    @State private var latestReply = ""
    @State private var lastHeard: String?
    @State private var history: [(String, String)] = []
    @State private var generationTask: Task<Void, Never>?
    /// Earlier turns given to the model as text: the last few, so old scene descriptions drop out.
    private static let historyTurns = 3
    /// iPhone Duo: the system's vertical bar holds the camera switch; elsewhere it sits beside the orb.
    @State private var hasVerticalBar = false
    /// Screenshot automation (Debug only): the scripted question was sent.
    @State private var screenshotTurnSent = false
    /// Screenshot automation (Debug only): the injected reply is on screen, so the orb rests as it does before a chat
    /// (the microphone stays closed for a scripted turn, so "Listening" would be wrong).
    @State private var screenshotTurnFinished = false

    /// Frames sent with each turn: one, the latest of the turn. More frames multiplied the wait for the reply (Android
    /// LiveCameraViewModel.FRAMES_PER_TURN has the measurements).
    static let framesPerTurn = 1
    /// LiquidAI's recommended system prompt for voice chat (the owner's choice; same as Android's
    /// LiveCameraViewModel.SYSTEM_PROMPT): the frame and the voice come in each turn.
    static let systemPrompt = "You are a friendly voice assistant in a spoken conversation. Only say who you are when asked. By default, always use the latest image you see. Respond with interleaved text and audio."
    private var currentPrompt: String { Self.systemPrompt }



    let onNavigateBack: () -> Void

    private var isCurrentModelLoaded: Bool {
        llm.isLoaded && llm.currentlyLoadedModel == selectedModelName && !selectedModelName.isEmpty
    }

    /// The camera and orb, once the model is loaded (or for simulator layout screenshots, ScreenshotHooks).
    private var showsCameraLayout: Bool {
        #if DEBUG
        if ScreenshotHooks.liveCameraLayout || ScreenshotHooks.injectedLiveCameraTurns != nil { return true }
        #endif
        return isCurrentModelLoaded
    }

    /// Screenshot automation (Debug only): a still image shown and sent in place of the camera.
    private var stillFrame: UIImage? {
        #if DEBUG
        return ScreenshotHooks.liveCameraFrame
        #else
        return nil
        #endif
    }

    /// Screenshot automation (Debug only): the turn is scripted, so the microphone stays closed.
    private var isScripted: Bool {
        #if DEBUG
        return ScreenshotHooks.liveCameraTranscript != nil || ScreenshotHooks.injectedLiveCameraTurns != nil
        #else
        return false
        #endif
    }

    private var orbState: VoiceOrbState {
        guard isChatActive else { return .idle }
        #if DEBUG
        if screenshotTurnFinished && voiceState == .idle { return .idle }
        #endif
        switch voiceState {
        case .speaking: return .speaking
        case .responding: return .thinking
        case .listening, .idle: return isPaused ? .paused : .listening
        }
    }

    private var statusText: String {
        #if DEBUG
        if screenshotTurnFinished && voiceState == .idle { return settings.localized("vibevoice_tap_to_start") }
        #endif
        if holdToTalk && !isHolding && (!isChatActive || voiceState == .listening || voiceState == .idle) {
            return settings.localized("vibevoice_hold_to_talk")
        }
        if !isChatActive { return settings.localized("vibevoice_tap_to_start") }
        switch voiceState {
        case .listening, .idle: return settings.localized(isPaused ? "vibevoice_paused" : "vibevoice_listening")
        case .responding: return settings.localized("vibevoice_responding")
        case .speaking: return settings.localized("vibevoice_speaking")
        }
    }

    var body: some View {
        Group {
            if showsCameraLayout {
                cameraView
            } else {
                notLoadedView
            }
        }
        .navigationTitle(settings.localized("feature_live_camera"))
        .navigationBarTitleDisplayMode(.inline)
        .apolloScreenBackground()
        .apolloNavigationBackground()
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    stopAll()
                    camera.stop()
                    llm.unloadModel()
                    onNavigateBack()
                } label: {
                    Image(systemName: "arrow.left")
                }
                .accessibilityIdentifier("nav_back_button")
            }
            ToolbarItem(placement: .navigationBarTrailing) {
                Button { showSettings = true } label: {
                    Image(systemName: "slider.horizontal.3")
                }
                .accessibilityIdentifier("feature_settings_button")
            }
            if hasVerticalBar && showsCameraLayout && cameraAllowed {
                // Settings keeps its own glass group, as on every feature screen.
                if #available(iOS 26.0, *) {
                    ToolbarSpacer(.fixed, placement: .navigationBarTrailing)
                }
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button(action: switchCamera) {
                        Image(systemName: "arrow.triangle.2.circlepath.camera")
                    }
                    .accessibilityLabel(settings.localized("live_camera_switch"))
                    .accessibilityIdentifier("live_camera_switch")
                }
            }
        }
        .apolloReadsVerticalBar($hasVerticalBar)
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: .constant(false),
                enableVision: .constant(true),
                enableAudio: nil,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: false,
                visionToggleTitleKey: "scam_detector_enable_vision",
                audioToggleTitleKey: nil,
                visionAvailableCheck: nil,
                writingMode: nil,
                modelFilter: { $0.isLfm3Omni && speechModelHasProjector($0) },
                onLoad: { await ensureModelLoaded() },
                onUnload: { llm.unloadModel() },
                showsThinkingToggle: false,
                extraModelConfigsContent: AnyView(liveConversationSetting),
                settingsScope: ModelSettingsScope.liveCamera
            )
            .environmentObject(settings)
        }
        .onAppear {
            listener.onSpeechStarted = { handleSpeechStarted() }
            listener.onTurn = { turn in
                Task { @MainActor in
                    guard isChatActive, case .audio(let url) = turn else { return }
                    await handleTurn(url)
                }
            }
            let available = downloadableFeatureModels().filter { $0.isLfm3Omni && speechModelHasProjector($0) }
            if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                selectedModelName = available.first?.name ?? ""
            }
        }
        .onDisappear {
            stopAll()
            camera.stop()
            llm.unloadModel()
        }
        #if DEBUG
        .onChange(of: settings.selectedLanguage) { _, language in
            // Screenshot automation: the injected question and reply follow the app language.
            guard screenshotTurnSent, let injected = ScreenshotHooks.injectedLiveCameraTurn(for: language) else { return }
            lastHeard = injected.heard
            if !latestReply.isEmpty { latestReply = injected.reply }
        }
        #endif
        .onChange(of: audioBackend) { _, _ in
            // The projector moves only on a load: unload, like Android, so the next load uses the new choice.
            if isCurrentModelLoaded {
                stopAll()
                llm.unloadModel()
            }
        }
        .onChange(of: isCurrentModelLoaded) { _, loaded in
            if loaded {
                // A still frame (screenshot automation) stands in for the camera.
                if stillFrame == nil {
                    Task { @MainActor in
                        cameraAllowed = await LiveCameraCapture.requestAccess()
                        if cameraAllowed { camera.start() }
                    }
                }
            } else {
                camera.stop()
            }
            syncListener()
        }
        .onChange(of: scenePhase) { _, phase in
            // Leaving the app pauses the conversation, as in VibeVoice.
            guard phase == .background, isChatActive else { return }
            interruptReply()
            isPaused = true
            voiceState = .listening
        }
        .onChange(of: voiceState) { _, _ in syncListener() }
        .onChange(of: isPaused) { _, _ in syncListener() }
        .onChange(of: isChatActive) { _, _ in syncListener() }
        .onChange(of: liveConversation) { _, _ in syncListener() }
        .onChange(of: noiseFilter) { _, _ in listener.setSensitivity(noiseFilter: noiseFilter, interruptStrength: interruptStrength) }
        .onChange(of: interruptStrength) { _, _ in listener.setSensitivity(noiseFilter: noiseFilter, interruptStrength: interruptStrength) }
        .onChange(of: speechPlayer.isSpeaking) { oldValue, newValue in
            guard isChatActive else { return }
            if !oldValue && newValue && voiceState != .speaking {
                voiceState = .speaking
            } else if oldValue && !newValue && voiceState == .speaking {
                // A scripted turn (screenshot automation) ends there: no microphone, nothing more to hear.
                voiceState = isScripted ? .idle : .listening
            }
            syncListener()
        }
    }

    // MARK: Views

    private var notLoadedView: some View {
        let hasModel = downloadableFeatureModels().contains { $0.isLfm3Omni && speechModelHasProjector($0) }
        return VStack(spacing: 12) {
            Image(systemName: "camera.viewfinder")
                .font(.system(size: 48, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(settings.localized(hasModel ? "live_camera_load_model" : "download_models"))
                .font(.title3.weight(.bold))
            Text(settings.localized(hasModel ? "live_camera_load_model_desc" : "live_camera_requires_model"))
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .padding(.horizontal)
            Button {
                showSettings = true
            } label: {
                HStack {
                    Spacer()
                    Text(settings.localized("feature_settings_title"))
                    Spacer()
                }
                .frame(height: 50)
                .contentShape(Rectangle())
            }
            .frame(maxWidth: 260)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .accessibilityIdentifier("live_camera_open_settings")
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var cameraView: some View {
        ZStack(alignment: .bottom) {
            if cameraAllowed {
                if let stillFrame {
                    Color.black
                        .overlay(Image(uiImage: stillFrame).resizable().scaledToFill())
                        .clipped()
                        .ignoresSafeArea()
                        .accessibilityIdentifier("live_camera_preview")
                } else {
                    LiveCameraPreview(session: camera.session, device: camera.device) { closed in
                        camera.hingeChanged(closed: closed)
                    }
                    .ignoresSafeArea()
                    .accessibilityIdentifier("live_camera_preview")
                }
                // The camera runs under the top bar; a fade keeps the title and buttons readable.
                LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom)
                    .frame(height: 140)
                    .frame(maxHeight: .infinity, alignment: .top)
                    .ignoresSafeArea()
                    .allowsHitTesting(false)
                // No card around the orb: a fade at the bottom keeps its status and the reply readable.
                LinearGradient(colors: [.clear, .black.opacity(0.7)], startPoint: .top, endPoint: .bottom)
                    .frame(height: 360)
                    .frame(maxHeight: .infinity, alignment: .bottom)
                    .ignoresSafeArea()
                    .allowsHitTesting(false)
            } else {
                VStack(spacing: 16) {
                    Text(settings.localized("live_camera_permission"))
                        .multilineTextAlignment(.center)
                        .foregroundStyle(.white)
                    Button(settings.localized("live_camera_allow")) {
                        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                    }
                    .liquidGlassPrimaryButton(cornerRadius: 12)
                }
                .padding(32)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            }

            VStack(spacing: 10) {
                HStack(spacing: 24) {
                    // Balances the camera switch so the orb stays centred.
                    if !hasVerticalBar { Color.clear.frame(width: 52, height: 52) }
                    VibeVoiceOrb(state: orbState) {
                        switch orbState {
                        case .listening: return listener.level
                        case .speaking: return speechPlayer.level()
                        default: return 0
                        }
                    }
                    .frame(width: 132, height: 132)
                    .contentShape(Circle())
                    .modifier(VoiceOrbPress(holdToTalk: holdToTalk, onTap: handleOrbTap, onHold: handleHold))
                    .accessibilityElement()
                    .accessibilityAddTraits(.isButton)
                    .accessibilityLabel(statusText)
                    .accessibilityIdentifier("live_camera_orb")
                    .automationValue(isChatActive ? (isPaused ? "paused" : "\(voiceState)") : "inactive")

                    if !hasVerticalBar {
                        Button(action: switchCamera) {
                            Image(systemName: "arrow.triangle.2.circlepath.camera")
                                .font(.system(size: 20, weight: .semibold))
                                .foregroundStyle(.white)
                                .frame(width: 52, height: 52)
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .vibeVoiceGlassCircle()
                        .opacity(cameraAllowed ? 1 : 0)
                        .disabled(!cameraAllowed)
                        .accessibilityLabel(settings.localized("live_camera_switch"))
                        .accessibilityIdentifier("live_camera_switch")
                    }
                }

                Text(statusText)
                    .font(.headline)
                    .foregroundStyle(.white)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)

                if orbState == .speaking && liveConversation {
                    Text(settings.localized("vibevoice_interrupt_hint"))
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.6))
                        .multilineTextAlignment(.center)
                }

                if let heard = lastHeard, !listener.isUserSpeaking {
                    Text(heard)
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.65))
                        .lineLimit(2)
                        .multilineTextAlignment(.center)
                        .accessibilityIdentifier("live_camera_transcript")
                }

                if !latestReply.isEmpty {
                    ScrollView {
                        Text(latestReply)
                            .font(.body)
                            .foregroundStyle(.white)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .defaultScrollAnchor(.bottom)
                    .frame(maxHeight: 140)
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("live_camera_reply")
                }

                if isChatActive {
                    HStack(spacing: 32) {
                        Button { isPaused.toggle() } label: {
                            Image(systemName: isPaused ? "mic.fill" : "mic.slash.fill")
                                .font(.system(size: 20, weight: .semibold))
                                .foregroundStyle(.white)
                                .frame(width: 56, height: 56)
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .vibeVoiceGlassCircle()
                        .accessibilityLabel(settings.localized(isPaused ? "vibevoice_resume_mic" : "vibevoice_pause_mic"))
                        .accessibilityIdentifier("live_camera_pause")

                        Button {
                            isChatActive = false
                            stopAll()
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 20, weight: .semibold))
                                .foregroundStyle(.white)
                                .frame(width: 56, height: 56)
                                .background(Circle().fill(Color.red.opacity(0.55)))
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .vibeVoiceGlassCircle()
                        .accessibilityLabel(settings.localized("vibevoice_end"))
                        .accessibilityIdentifier("live_camera_end")
                    }
                    .padding(.top, 4)
                }
            }
            .padding(18)
            .frame(maxWidth: .infinity)
            .padding(.horizontal, 12)
            .padding(.bottom, 12)
            .animation(.easeInOut(duration: 0.25), value: orbState)
        }
    }

    private var liveConversationSetting: some View {
        VStack(alignment: .leading, spacing: 16) {
            audioBackendSetting
            VoiceModeSetting(live: $liveConversation, hold: $holdToTalk, identifier: "live_camera_mode")
                .environmentObject(settings)
            VoiceSensitivitySetting(noiseFilter: $noiseFilter, interruptStrength: $interruptStrength,
                                    live: liveConversation, hold: holdToTalk, identifier: "live_camera")
                .environmentObject(settings)
        }
    }

    private var audioBackendSetting: some View {
        AudioBackendSetting(selection: $audioBackend, identifier: "live_camera_audio_backend")
            .environmentObject(settings)
    }

    private func switchCamera() {
        camera.useFrontCamera.toggle()
        camera.start()
    }

    // MARK: Conversation

    private func handleOrbTap() {
        if !isChatActive {
            isPaused = false
            isChatActive = true
            voiceState = .listening
            #if DEBUG
            sendScreenshotTurn()
            #endif
        } else if voiceState == .speaking || voiceState == .responding {
            interruptReply()
            voiceState = .listening
        } else {
            isPaused.toggle()
            if !isPaused { voiceState = .listening }
        }
    }

    /// Hold to talk: pressing stops the reply and starts a turn; letting go sends it.
    private func handleHold(_ pressing: Bool) {
        if !pressing {
            isHolding = false
            listener.holdEnded()
            return
        }
        isHolding = true
        isPaused = false
        if voiceState == .speaking || voiceState == .responding || speechPlayer.isSpeaking { interruptReply() }
        isChatActive = true
        voiceState = .listening
        syncListener()
        beginHeldTurn()
    }

    /// The turn starts once the microphone runs (starting it resets the turn detector), if the orb is still held.
    private func beginHeldTurn() {
        Task { @MainActor in
            while isHolding && !listener.isRunning { try? await Task.sleep(nanoseconds: 50_000_000) }
            if isHolding { listener.holdBegan() }
        }
    }

    private func handleSpeechStarted() {
        guard isChatActive else { return }
        if voiceState == .speaking || voiceState == .responding || speechPlayer.isSpeaking {
            vibeVoiceLog("live camera barge-in")
            interruptReply()
        }
        voiceState = .listening
    }

    private func interruptReply() {
        generationTask?.cancel()
        generationTask = nil
        DirectLlamaCppBackend.shared.stopVoice()
        speechPlayer.stop()
    }

    /// Opens or closes the microphone, as VibeVoice does.
    private func syncListener() {
        guard isChatActive, !isPaused, isCurrentModelLoaded, !isScripted else {
            listener.stop()
            return
        }
        let speaking = voiceState == .speaking || speechPlayer.isSpeaking
        listener.holdToTalk = holdToTalk
        listener.setSensitivity(noiseFilter: noiseFilter, interruptStrength: interruptStrength)
        if !liveConversation && !holdToTalk && (speaking || voiceState == .responding) {
            listener.stop()
            return
        }
        listener.setMode(accepting: voiceState == .listening || voiceState == .idle || speaking,
                         echoGuard: speaking || voiceState == .responding)
        guard !listener.isRunning, !isStartingListener else { return }
        isStartingListener = true
        Task { @MainActor in
            listener.maxTurnSeconds = AIModel.lfm3AudioLimitSeconds(contextSize: llm.loadedContextWindow)
            let ok = await listener.start(modelAudio: true)
            isStartingListener = false
            if ok { syncListener() } else { isPaused = true }
        }
    }

    private func handleTurn(_ url: URL) async {
        guard isChatActive, isCurrentModelLoaded else { return }
        voiceState = .responding
        latestReply = ""
        lastHeard = nil
        let pcm = Self.readFloat32Wav(url)
        try? FileManager.default.removeItem(at: url)
        guard !pcm.isEmpty else {
            voiceState = .listening
            return
        }
        let frames = cameraAllowed ? camera.turnFrames(span: Double(pcm.count) / 16000, count: Self.framesPerTurn) : []
        let backend = DirectLlamaCppBackend.shared
        let past = Array(history.suffix(Self.historyTurns))
        speechPlayer.begin(sampleRate: await backend.voiceSampleRate)
        let prompt = currentPrompt
        generationTask = Task { @MainActor in
            var reply = ""
            // What the user said, written down first: the turn is the frame and these words as text, which Omni answers
            // (with the audio after a picture it described the inputs: "the image shows ..., the speaker says ...").
            let heard = (await backend.transcribeVoice(pcm: pcm) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            vibeVoiceLog("live camera heard: \(heard)")
            if !heard.isEmpty { lastHeard = heard }
            do {
                // Only the current frame is in view: the conversation starts over from the prompt and the text of the
                // earlier turns, so old frames can't be answered from (the model kept describing the first one).
                await backend.restartVoice(systemPrompt: prompt, history: past)
                let stream = await backend.voiceRespond(pcm: pcm, frames: frames, text: heard.isEmpty ? nil : heard,
                                                        systemPrompt: prompt, history: past) { t in
                    vibeVoiceLog("live camera turn: \(String(format: "%.1f", Double(pcm.count) / 16000)) s audio, \(frames.count) frames, prefill \(t.prefillMs) ms, first audio \(t.firstAudioMs) ms, reply \(t.replyMs) ms for \(String(format: "%.1f", t.audioSeconds)) s of speech, context \(t.contextUsed)/\(t.contextSize)")
                }
                for try await event in stream {
                    switch event {
                    case .text(let piece):
                        reply += piece
                        latestReply = reply.trimmingCharacters(in: .whitespacesAndNewlines)
                    case .audio(let samples):
                        speechPlayer.write(samples)
                    }
                }
            } catch {
                vibeVoiceLog("live camera turn failed: \(error.localizedDescription)")
                errorMessage = error.localizedDescription
            }
            speechPlayer.end()
            vibeVoiceLog("live camera reply\(Task.isCancelled ? " (cut off)" : ""): \(reply.trimmingCharacters(in: .whitespacesAndNewlines)) | earlier turns given: \(past.count)\(past.last.map { " (last: \($0.0) / \($0.1))" } ?? "")")
            let said = reply.trimmingCharacters(in: .whitespacesAndNewlines)
            if !Task.isCancelled {
                generationTask = nil
                if !speechPlayer.isSpeaking { voiceState = .listening }
            }
            // Every turn joins the conversation, also one the user talked over (with what was said so far).
            if !heard.isEmpty && !said.isEmpty { history.append((heard, said)) }
        }
    }

    #if DEBUG
    /// Screenshot automation: the scripted question, once, as the user's turn with the still frame (or the camera's
    /// latest), answered by the model; or the injected question and answer (no model).
    private func sendScreenshotTurn() {
        guard !screenshotTurnSent else { return }
        if let injected = ScreenshotHooks.injectedLiveCameraTurn(for: settings.selectedLanguage) {
            screenshotTurnSent = true
            voiceState = .responding
            lastHeard = injected.heard
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: ScreenshotHooks.injectedResultDelay)
                latestReply = injected.reply
                voiceState = .idle
                screenshotTurnFinished = true
            }
            return
        }
        guard let question = ScreenshotHooks.liveCameraTranscript, isCurrentModelLoaded else { return }
        screenshotTurnSent = true
        voiceState = .responding
        latestReply = ""
        lastHeard = question
        let backend = DirectLlamaCppBackend.shared
        let prompt = currentPrompt
        let still = stillFrame
        generationTask = Task { @MainActor in
            var frames: [DirectLlamaCppBackend.VoiceFrame] = []
            if let still {
                frames = Self.voiceFrame(from: still).map { [$0] } ?? []
            } else if cameraAllowed {
                // The camera has just started: wait for its first frames.
                for _ in 0..<20 {
                    frames = camera.turnFrames(span: 1, count: Self.framesPerTurn)
                    if !frames.isEmpty { break }
                    try? await Task.sleep(nanoseconds: 250_000_000)
                }
            }
            speechPlayer.begin(sampleRate: await backend.voiceSampleRate)
            var reply = ""
            do {
                await backend.restartVoice(systemPrompt: prompt, history: [])
                let stream = await backend.voiceRespond(pcm: [], frames: frames, text: question, systemPrompt: prompt, history: [])
                for try await event in stream {
                    switch event {
                    case .text(let piece):
                        reply += piece
                        latestReply = reply.trimmingCharacters(in: .whitespacesAndNewlines)
                    case .audio(let samples):
                        speechPlayer.write(samples)
                    }
                }
            } catch {
                vibeVoiceLog("live camera scripted turn failed: \(error.localizedDescription)")
                errorMessage = error.localizedDescription
            }
            speechPlayer.end()
            let said = reply.trimmingCharacters(in: .whitespacesAndNewlines)
            vibeVoiceLog("live camera scripted turn: \(frames.count) frames, reply: \(said)")
            if !said.isEmpty {
                ScreenshotHooks.saveOutput(json: ScreenshotHooks.Turn(heard: question, reply: said), as: "live_camera.json")
                ScreenshotHooks.saveOutput(still ?? frames.last.flatMap(Self.image(from:)), as: "live_camera_frame.png")
            }
            guard !Task.isCancelled else { return }
            generationTask = nil
            if !speechPlayer.isSpeaking { voiceState = .idle }
        }
    }

    /// `image` as a model frame: RGB, at most `LiveCameraCapture.frameEdge` on its long side, as the camera's frames.
    private static func voiceFrame(from image: UIImage) -> DirectLlamaCppBackend.VoiceFrame? {
        let scale = min(1, CGFloat(LiveCameraCapture.frameEdge) / max(image.size.width, image.size.height))
        let width = Int((image.size.width * scale).rounded(.down))
        let height = Int((image.size.height * scale).rounded(.down))
        guard width > 0, height > 0 else { return nil }
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let drawn = UIGraphicsImageRenderer(size: CGSize(width: width, height: height), format: format).image { _ in
            image.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        guard let cgImage = drawn.cgImage else { return nil }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drewPixels = rgba.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drewPixels else { return nil }
        var rgb = Data(count: width * height * 3)
        rgb.withUnsafeMutableBytes { out in
            let dst = out.bindMemory(to: UInt8.self)
            for i in 0..<(width * height) {
                dst[i * 3] = rgba[i * 4]
                dst[i * 3 + 1] = rgba[i * 4 + 1]
                dst[i * 3 + 2] = rgba[i * 4 + 2]
            }
        }
        return DirectLlamaCppBackend.VoiceFrame(rgb: rgb, width: width, height: height)
    }

    /// A model frame as an image (saved with the screenshot outputs).
    private static func image(from frame: DirectLlamaCppBackend.VoiceFrame) -> UIImage? {
        guard let provider = CGDataProvider(data: frame.rgb as CFData),
              let cgImage = CGImage(width: frame.width, height: frame.height, bitsPerComponent: 8, bitsPerPixel: 24,
                                    bytesPerRow: frame.width * 3, space: CGColorSpaceCreateDeviceRGB(),
                                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                    provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return nil }
        return UIImage(cgImage: cgImage)
    }
    #endif

    private func stopAll() {
        interruptReply()
        voiceState = .idle
        isPaused = false
        latestReply = ""
        lastHeard = nil
        history = []
        listener.stop()
        if isCurrentModelLoaded {
            Task { await DirectLlamaCppBackend.shared.resetVoice(systemPrompt: currentPrompt) }
        }
    }

    private func ensureModelLoaded() async {
        guard let model = selectedFeatureModel(named: selectedModelName), model.isLfm3Omni else {
            errorMessage = settings.localized("live_camera_requires_model")
            return
        }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.liveCamera)
        llm.speechProjectorOnGpu = audioBackend == "gpu"
        isLoading = true
        defer { isLoading = false }
        let context = min(Int(maxTokens), contextLimitForFeatureModel(model, fallback: 8192))
        llm.maxTokens = context
        llm.contextWindow = context
        llm.enableVision = true
        llm.enableAudio = true
        llm.enableThinking = false
        do {
            if llm.needsLoad(model) {
                try await llm.loadModel(model)
            }
            try await llm.openVoiceConversation(systemPrompt: currentPrompt, model: model)
            // The model copied its earlier replies about an old frame (the last historyTurns go in as text), so reusing
            // their words costs it (same as Android's LiveCameraViewModel.REPEAT_PENALTY).
            await DirectLlamaCppBackend.shared.setVoiceRepeatPenalty(1.2, lastN: 256)
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    /// The samples of a 16 kHz mono float32 WAV written by the listener.
    static func readFloat32Wav(_ url: URL) -> [Float] {
        guard let data = try? Data(contentsOf: url), data.count > 44 else { return [] }
        let count = (data.count - 44) / 4
        return data.withUnsafeBytes { raw in
            (0..<count).map { raw.loadUnaligned(fromByteOffset: 44 + $0 * 4, as: Float.self) }
        }
    }
}

// MARK: - Translator conversation mode

/// The Translator's mode, in its settings sheet: text (typed, a photo or a recording) or a spoken conversation between
/// two people (LiveTranslatorPanel).
struct TranslatorModeSetting: View {
    @EnvironmentObject var settings: AppSettings
    @Binding var conversationMode: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(settings.localized("live_translator_mode")).font(.subheadline.weight(.semibold))
            Picker(settings.localized("live_translator_mode"), selection: $conversationMode) {
                Text(settings.localized("live_translator_mode_text")).tag(false)
                Text(settings.localized("live_translator_title")).tag(true)
            }
            .pickerStyle(.segmented)
            .accessibilityIdentifier("translator_mode")
        }
    }
}

/// A language of the Translator's conversation mode: `englishName` goes into LFM3 Omni's prompts; `speaks` when the
/// model card lists it among the speech languages (the others are translated to text only).
struct LiveTranslatorLanguage: Identifiable, Hashable {
    let code: String
    let englishName: String
    let localizationKey: String
    let speaks: Bool
    var id: String { code }
    /// The name in "Perform TTS in <language> ...": the card asks for American or British English.
    var speechName: String { code == "en" ? "American English" : englishName }
}

/// LFM3 Omni 2B's languages (its model card): the text languages and the speech languages, together (same list as
/// Android's liveTranslatorLanguages). Translation to or from English works best, says the card.
let liveTranslatorLanguages: [LiveTranslatorLanguage] = [
    LiveTranslatorLanguage(code: "en", englishName: "English", localizationKey: "lang_english", speaks: true),
    LiveTranslatorLanguage(code: "ar", englishName: "Arabic", localizationKey: "lang_arabic", speaks: true),
    LiveTranslatorLanguage(code: "zh", englishName: "Chinese", localizationKey: "lang_chinese", speaks: true),
    LiveTranslatorLanguage(code: "da", englishName: "Danish", localizationKey: "lang_danish", speaks: true),
    LiveTranslatorLanguage(code: "nl", englishName: "Dutch", localizationKey: "lang_dutch", speaks: true),
    LiveTranslatorLanguage(code: "fi", englishName: "Finnish", localizationKey: "lang_finnish", speaks: true),
    LiveTranslatorLanguage(code: "fr", englishName: "French", localizationKey: "lang_french", speaks: true),
    LiveTranslatorLanguage(code: "de", englishName: "German", localizationKey: "lang_german", speaks: true),
    LiveTranslatorLanguage(code: "el", englishName: "Greek", localizationKey: "lang_greek", speaks: true),
    LiveTranslatorLanguage(code: "he", englishName: "Hebrew", localizationKey: "lang_hebrew", speaks: true),
    LiveTranslatorLanguage(code: "hi", englishName: "Hindi", localizationKey: "lang_hindi", speaks: false),
    LiveTranslatorLanguage(code: "id", englishName: "Indonesian", localizationKey: "lang_indonesian", speaks: false),
    LiveTranslatorLanguage(code: "it", englishName: "Italian", localizationKey: "lang_italian", speaks: true),
    LiveTranslatorLanguage(code: "ja", englishName: "Japanese", localizationKey: "lang_japanese", speaks: true),
    LiveTranslatorLanguage(code: "ko", englishName: "Korean", localizationKey: "lang_korean", speaks: true),
    LiveTranslatorLanguage(code: "pl", englishName: "Polish", localizationKey: "lang_polish", speaks: true),
    LiveTranslatorLanguage(code: "pt", englishName: "Portuguese", localizationKey: "lang_portuguese", speaks: true),
    LiveTranslatorLanguage(code: "pt-PT", englishName: "European Portuguese", localizationKey: "lang_portuguese_portugal", speaks: true),
    LiveTranslatorLanguage(code: "ru", englishName: "Russian", localizationKey: "lang_russian", speaks: false),
    LiveTranslatorLanguage(code: "es", englishName: "Spanish", localizationKey: "lang_spanish", speaks: true),
    LiveTranslatorLanguage(code: "es-419", englishName: "Latin American Spanish", localizationKey: "lang_spanish_latin_america", speaks: true),
    LiveTranslatorLanguage(code: "sv", englishName: "Swedish", localizationKey: "lang_swedish", speaks: true),
    LiveTranslatorLanguage(code: "th", englishName: "Thai", localizationKey: "lang_thai", speaks: false),
    LiveTranslatorLanguage(code: "tr", englishName: "Turkish", localizationKey: "lang_turkish", speaks: true),
    LiveTranslatorLanguage(code: "vi", englishName: "Vietnamese", localizationKey: "lang_vietnamese", speaks: false),
]

/// The Translator's conversation mode: two people, two languages, one phone. Each taps their own button and speaks;
/// LFM3 Omni 2B translates the phrase into the other person's language as text (its model card's speech translation
/// prompt), reads it out (its card's speech synthesis prompt), and writes down what was said while the voice plays.
/// Every phrase starts from a fresh conversation, so the wait stays the same however long the two people talk. Same
/// flow as Android's LiveTranslatorViewModel. Shown in the Translator's body in conversation mode, with its own part of
/// the settings sheet.
struct LiveTranslatorPanel: View {
    enum Side { case top, bottom }
    enum Phase { case idle, listening, translating, speaking }

    /// One phrase: `from` said `heard` (written down after the translation), translated as `translation`; `speech` is the
    /// spoken translation, for playing it again.
    struct Turn: Identifiable {
        let id = UUID()
        let from: Side
        var heard = ""
        var translation = ""
        var speech: [Float] = []
        var sampleRate = 24000
        var done = false
    }

    /// LFM3 Omni's speech translation prompt (model card, Translation).
    static func translatePrompt(from: LiveTranslatorLanguage, to: LiveTranslatorLanguage) -> String {
        "Please translate the following spoken \(from.englishName) into \(to.englishName) text."
    }

    /// LFM3 Omni's speech synthesis prompt (model card, Speech synthesis).
    static func speechPrompt(_ language: LiveTranslatorLanguage, male: Bool) -> String {
        "Perform TTS in \(language.speechName) using a \(male ? "male" : "female") voice."
    }

    /// One phrase at most: the length the model card's examples hear at once.
    static let maxPhraseSeconds = 30.0
    private static let maxTurns = 40

    @EnvironmentObject var settings: AppSettings
    @ObservedObject private var llm = LLMBackend.shared
    @AppStorage("feature_live_translator_model_name") private var selectedModelName: String = ""
    /// Where the speech projector runs (it hears the phrase and makes the voice): "cpu" (default) or "gpu".
    @AppStorage("feature_live_translator_audio_backend") private var audioBackend: String = "cpu"
    @AppStorage("feature_live_translator_language_a") private var languageACode: String = ""
    @AppStorage("feature_live_translator_language_b") private var languageBCode: String = ""
    @AppStorage("feature_live_translator_male_voice") private var maleVoice: Bool = false
    /// Face to face: the top half is turned around for the person across the table.
    @AppStorage("feature_live_translator_face_to_face") private var faceToFace: Bool = true
    @StateObject private var listener = VibeVoiceListener()
    @StateObject private var speechPlayer = ModelSpeechPlayer()
    @State private var maxTokens: Double = 4096
    @State private var isLoading = false
    @State private var errorMessage: String?
    @State private var notice: String?
    /// The Translator's settings sheet, shown with this mode's settings.
    @Binding var showSettings: Bool
    @Binding var conversationMode: Bool
    @State private var phase: Phase = .idle
    @State private var activeSide: Side?
    @State private var turns: [Turn] = []
    @State private var translateTask: Task<Void, Never>?
    @State private var transcribeTask: Task<Void, Never>?
    /// Screenshot automation (Debug only): the scripted phrase was sent.
    @State private var screenshotPhraseSent = false
    #if DEBUG
    /// Screenshot automation: the side whose injected phrase is shown, once it is.
    @State private var screenshotInjectedSide: Side?
    #endif

    private var isCurrentModelLoaded: Bool {
        llm.isLoaded && llm.currentlyLoadedModel == selectedModelName && !selectedModelName.isEmpty
    }

    /// For UI automation: "done" once the last phrase is translated and its voice has finished, else the phase.
    private var automationState: String {
        if phase == .idle, !speechPlayer.isSpeaking, turns.last?.done == true { return "done" }
        return "\(phase)"
    }

    private var languageA: LiveTranslatorLanguage {
        #if DEBUG
        // Screenshot automation: the injected phrases are heard in English.
        if ScreenshotHooks.injectedLiveTranslator != nil { return liveTranslatorLanguages[0] }
        #endif
        return liveTranslatorLanguages.first { $0.code == languageACode } ?? Self.defaultLanguageA
    }

    private var languageB: LiveTranslatorLanguage {
        #if DEBUG
        // Screenshot automation: the language the current app language's injected phrase is translated into.
        if let injected = ScreenshotHooks.injectedLiveTranslatorTurn(for: settings.selectedLanguage) {
            return Self.screenshotLanguage(injected.target)
        }
        #endif
        return liveTranslatorLanguages.first { $0.code == languageBCode }
            ?? liveTranslatorLanguages.first { $0.code == (languageA.code == "en" ? "es" : "en") }!
    }

    #if DEBUG
    /// Screenshot automation: a language by app language code, also one the model does not offer (its name only).
    private static func screenshotLanguage(_ code: String) -> LiveTranslatorLanguage {
        if let known = liveTranslatorLanguages.first(where: { $0.code == code }) { return known }
        let key = screenshotTranslatorLanguage(code)?.localizationKey ?? "lang_english"
        return LiveTranslatorLanguage(code: code, englishName: code, localizationKey: key, speaks: true)
    }
    #endif

    private static var defaultLanguageA: LiveTranslatorLanguage {
        let code = Locale.current.language.languageCode?.identifier ?? "en"
        return liveTranslatorLanguages.first { $0.code == code } ?? liveTranslatorLanguages[0]
    }

    private func language(_ side: Side) -> LiveTranslatorLanguage { side == .bottom ? languageA : languageB }

    /// The conversation layout once the model is loaded (or for simulator layout screenshots, ScreenshotHooks).
    private var showsConversationLayout: Bool {
        #if DEBUG
        if ScreenshotHooks.liveTranslatorLayout || ScreenshotHooks.injectedLiveTranslator != nil { return true }
        #endif
        return isCurrentModelLoaded
    }

    var body: some View {
        Group {
            if showsConversationLayout {
                conversationView
            } else {
                notLoadedView
            }
        }
        .apolloSheet(isPresented: $showSettings) {
            FeatureModelSettingsSheet(
                selectedModelName: $selectedModelName,
                maxTokens: $maxTokens,
                enableThinking: .constant(false),
                enableVision: .constant(false),
                enableAudio: nil,
                isLoading: $isLoading,
                errorMessage: $errorMessage,
                supportsVisionToggle: false,
                visionToggleTitleKey: "scam_detector_enable_vision",
                audioToggleTitleKey: nil,
                visionAvailableCheck: nil,
                writingMode: nil,
                modelFilter: { $0.isLfm3Omni && speechModelHasProjector($0) },
                onLoad: { await ensureModelLoaded() },
                onUnload: {
                    stopAll()
                    llm.unloadModel()
                },
                showsThinkingToggle: false,
                extraModelConfigsContent: AnyView(extraSettings),
                settingsScope: ModelSettingsScope.liveTranslator
            )
            .environmentObject(settings)
        }
        .onAppear {
            #if DEBUG
            // Layout screenshots: two phrases already translated, no model (models never run on simulators).
            if ScreenshotHooks.liveTranslatorLayout && turns.isEmpty {
                turns = [
                    Turn(from: .bottom, heard: "Excuse me, where is the train station?",
                         translation: "Disculpe, ¿dónde está la estación de tren?", speech: [0], done: true),
                    Turn(from: .top, heard: "Siga recto dos calles y luego gire a la izquierda.",
                         translation: "Go straight for two blocks, then turn left.", speech: [0], done: true),
                ]
            }
            #endif
            listener.onTurn = { turn in
                Task { @MainActor in
                    guard case .audio(let url) = turn else { return }
                    handleTurn(url)
                }
            }
            let available = downloadableFeatureModels().filter { $0.isLfm3Omni && speechModelHasProjector($0) }
            if selectedModelName.isEmpty || !available.contains(where: { $0.name == selectedModelName }) {
                selectedModelName = available.first?.name ?? ""
            }
        }
        .onDisappear {
            stopAll()
            llm.unloadModel()
        }
        #if DEBUG
        .onChange(of: settings.selectedLanguage) { _, _ in
            // Screenshot automation: the shown phrase follows the app language.
            if let side = screenshotInjectedSide { showScreenshotInjectedTurn(side) }
        }
        #endif
        .onChange(of: audioBackend) { _, _ in
            // The projector moves only on a load: unload, so the next load uses the new choice.
            if isCurrentModelLoaded {
                stopAll()
                llm.unloadModel()
            }
        }
        .onChange(of: notice) { _, value in
            guard value != nil else { return }
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: 3_000_000_000)
                notice = nil
            }
        }
    }

    // MARK: Views

    private var notLoadedView: some View {
        let hasModel = downloadableFeatureModels().contains { $0.isLfm3Omni && speechModelHasProjector($0) }
        return VStack(spacing: 12) {
            Image(systemName: "bubble.left.and.bubble.right")
                .font(.system(size: 48, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(settings.localized(hasModel ? "live_translator_load_model" : "download_models"))
                .font(.title3.weight(.bold))
                .multilineTextAlignment(.center)
            Text(settings.localized(hasModel ? "live_translator_load_model_desc" : "live_translator_requires_model"))
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal)
            Button {
                showSettings = true
            } label: {
                HStack {
                    Spacer()
                    Text(settings.localized("feature_settings_title"))
                    Spacer()
                }
                .frame(height: 50)
                .contentShape(Rectangle())
            }
            .frame(maxWidth: 260)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .accessibilityIdentifier("live_translator_open_settings")
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var conversationView: some View {
        VStack(spacing: 0) {
            half(.top)
                .rotationEffect(.degrees(faceToFace ? 180 : 0))
            ZStack {
                Divider()
                Button { swapLanguages() } label: {
                    Image(systemName: "arrow.up.arrow.down")
                        .font(.system(size: 16, weight: .semibold))
                        .frame(width: 44, height: 44)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .vibeVoiceGlassCircle()
                .accessibilityLabel(settings.localized("live_translator_swap"))
                .accessibilityIdentifier("live_translator_swap")
                if let notice {
                    Text(notice)
                        .font(.footnote.weight(.semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .vibeVoiceGlassCard(cornerRadius: 16)
                        .transition(.opacity)
                }
            }
            .frame(height: 48)
            half(.bottom)
        }
        .animation(.easeInOut(duration: 0.2), value: notice)
    }

    /// One person's half: their language, what was said to them (translated) and by them, and their speak button.
    private func half(_ side: Side) -> some View {
        let lang = language(side)
        let active = activeSide == side
        let listening = active && phase == .listening
        let translating = active && phase == .translating
        let hearing = speechPlayer.isSpeaking && turns.last.map { $0.from != side } == true
        let status: String? = listening ? "live_translator_listening"
            : translating ? "live_translator_translating"
            : hearing ? "live_translator_speaking" : nil
        return GeometryReader { geometry in
        // A short half keeps its room for the conversation: the speak button moves into the language row.
        let compact = geometry.size.height < Self.compactHalfHeight
        VStack(spacing: 8) {
            HStack {
                Menu {
                    ForEach(liveTranslatorLanguages) { option in
                        Button(settings.localized(option.localizationKey)) { setLanguage(side, option) }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Text(settings.localized(lang.localizationKey)).font(.headline)
                        Image(systemName: "chevron.down").font(.caption.weight(.semibold))
                    }
                }
                .tint(ApolloPalette.accentStrong)
                .accessibilityIdentifier("live_translator_language_\(side == .top ? "top" : "bottom")")
                Spacer()
                if let status {
                    Text(settings.localized(status))
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(ApolloPalette.accentStrong)
                }
                if compact {
                    speakButton(side, listening: listening, translating: translating, compact: true)
                }
            }
            if !lang.speaks {
                Text(String(format: settings.localized("live_translator_text_only"), settings.localized(lang.localizationKey)))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        if turns.isEmpty {
                            Text(settings.localized("live_translator_hint"))
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                                .multilineTextAlignment(.center)
                                .frame(maxWidth: .infinity)
                                .padding(.top, 24)
                        }
                        ForEach(turns) { turn in
                            turnRow(turn, for: side).id(turn.id)
                        }
                    }
                }
                .onChange(of: turns.last?.translation) { _, _ in scrollToEnd(proxy) }
                .onChange(of: turns.last?.heard) { _, _ in scrollToEnd(proxy) }
                .onChange(of: turns.count) { _, _ in scrollToEnd(proxy) }
            }
            if !compact {
                speakButton(side, listening: listening, translating: translating, compact: false)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    /// Below this height a half shows the small speak button in its language row.
    private static let compactHalfHeight: CGFloat = 300

    private func scrollToEnd(_ proxy: ScrollViewProxy) {
        guard let last = turns.last else { return }
        withAnimation(.easeOut(duration: 0.2)) { proxy.scrollTo(last.id, anchor: .bottom) }
    }

    @ViewBuilder
    private func turnRow(_ turn: Turn, for side: Side) -> some View {
        if turn.from == side {
            // What this person said, written down.
            Text(turn.heard.isEmpty ? (turn.done ? "" : "...") : turn.heard)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.trailing)
                .frame(maxWidth: .infinity, alignment: .trailing)
        } else {
            // What the other person said, in this person's language.
            HStack(alignment: .top, spacing: 6) {
                Text(turn.translation.isEmpty ? "..." : turn.translation)
                    .font(.title3.weight(.semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(RoundedRectangle(cornerRadius: 16).fill(ApolloPalette.accent.opacity(0.22)))
                if turn.done && !turn.speech.isEmpty {
                    Button { replay(turn) } label: {
                        Image(systemName: "speaker.wave.2.fill")
                            .frame(width: 36, height: 36)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(ApolloPalette.accentStrong)
                    .accessibilityLabel(settings.localized("live_translator_replay"))
                }
                Spacer(minLength: 0)
            }
        }
    }

    /// `compact`: the small button of a short half, in its language row, without the caption.
    private func speakButton(_ side: Side, listening: Bool, translating: Bool, compact: Bool) -> some View {
        let size: CGFloat = compact ? 44 : 68
        return VStack(spacing: 4) {
            Button { onSpeak(side) } label: {
                ZStack {
                    if listening {
                        Circle()
                            .fill(ApolloPalette.accentStrong.opacity(0.22))
                            .frame(width: size + 8, height: size + 8)
                            .scaleEffect(1 + CGFloat(min(max(listener.level, 0), 1)) * 0.5)
                    }
                    Circle()
                        .fill(listening ? ApolloPalette.destructive : ApolloPalette.accent)
                        .frame(width: size, height: size)
                    if translating {
                        ProgressView().tint(.white)
                    } else {
                        Image(systemName: listening ? "stop.fill" : "mic.fill")
                            .font(.system(size: compact ? 18 : 26, weight: .semibold))
                            .foregroundStyle(.white)
                    }
                }
                .frame(width: size + 12, height: size + 12)
                .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .disabled(phase == .translating)
            .opacity(phase == .translating && !translating ? 0.5 : 1)
            .accessibilityLabel(settings.localized(listening ? "live_translator_stop" : "live_translator_tap_to_speak"))
            .accessibilityIdentifier("live_translator_speak_\(side == .top ? "top" : "bottom")")
            .automationValue(automationState)
            if !compact {
                Text(settings.localized(listening ? "live_translator_stop" : "live_translator_tap_to_speak"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var extraSettings: some View {
        VStack(alignment: .leading, spacing: 16) {
            TranslatorModeSetting(conversationMode: $conversationMode)
                .environmentObject(settings)
            AudioBackendSetting(selection: $audioBackend, identifier: "live_translator_audio_backend")
                .environmentObject(settings)
            VStack(alignment: .leading, spacing: 8) {
                Text(settings.localized("live_translator_voice")).font(.subheadline.weight(.semibold))
                Picker(settings.localized("live_translator_voice"), selection: $maleVoice) {
                    Text(settings.localized("live_translator_voice_female")).tag(false)
                    Text(settings.localized("live_translator_voice_male")).tag(true)
                }
                .pickerStyle(.segmented)
                .accessibilityIdentifier("live_translator_voice")
            }
            Toggle(isOn: $faceToFace) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(settings.localized("live_translator_face_to_face"))
                    Text(settings.localized("live_translator_face_to_face_desc"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .tint(ApolloPalette.accentStrong)
            .accessibilityIdentifier("live_translator_face_to_face")
            if !turns.isEmpty {
                Button(role: .destructive) { clearConversation() } label: {
                    Label(settings.localized("live_translator_clear"), systemImage: "trash")
                        .foregroundStyle(ApolloPalette.destructive)
                }
                .accessibilityIdentifier("live_translator_clear")
            }
        }
    }

    // MARK: Conversation

    private func setLanguage(_ side: Side, _ language: LiveTranslatorLanguage) {
        if side == .bottom { languageACode = language.code } else { languageBCode = language.code }
    }

    private func swapLanguages() {
        let a = languageA
        let b = languageB
        languageACode = b.code
        languageBCode = a.code
    }

    /// `side`'s button: starts listening, ends the phrase (it is translated), or stops the voice and listens. Busy while
    /// a phrase is being translated.
    private func onSpeak(_ side: Side) {
        #if DEBUG
        if sendScreenshotPhrase(side) { return }
        #endif
        switch phase {
        case .listening:
            if activeSide == side {
                finishListening()
            } else {
                listener.stop()
                startListening(side)
            }
        case .translating:
            break
        case .idle, .speaking:
            startListening(side)
        }
    }

    private func startListening(_ side: Side) {
        guard isCurrentModelLoaded else { return }
        speechPlayer.stop()
        // A voice still being made, or a transcription still running, gives way to the new phrase.
        if translateTask != nil || transcribeTask != nil {
            DirectLlamaCppBackend.shared.stopVoice()
            translateTask?.cancel()
            translateTask = nil
            transcribeTask?.cancel()
            transcribeTask = nil
        }
        activeSide = side
        phase = .listening
        // Waits for the voice and ends the phrase on a pause; the button ends it too.
        listener.holdToTalk = false
        listener.maxTurnSeconds = Self.maxPhraseSeconds
        listener.setMode(accepting: true, echoGuard: false)
        Task { @MainActor in
            let ok = await listener.start(modelAudio: true)
            if ok {
                listener.setMode(accepting: true, echoGuard: false)
            } else if phase == .listening && activeSide == side {
                phase = .idle
                activeSide = nil
            }
        }
    }

    /// The button while listening: a phrase under way ends now and is translated; before any voice, listening stops.
    private func finishListening() {
        if listener.isUserSpeaking {
            listener.holdEnded()
        } else {
            listener.stop()
            phase = .idle
            activeSide = nil
        }
    }

    private func handleTurn(_ url: URL) {
        guard phase == .listening, let side = activeSide else {
            try? FileManager.default.removeItem(at: url)
            return
        }
        listener.stop()
        let pcm = LiveCameraScreen.readFloat32Wav(url)
        try? FileManager.default.removeItem(at: url)
        guard pcm.count >= 16000 / 4 else {
            notice = settings.localized("live_translator_nothing_heard")
            phase = .idle
            activeSide = nil
            return
        }
        phase = .translating
        translateTask = Task { @MainActor in await translate(side: side, pcm: pcm) }
    }

    #if DEBUG
    /// Screenshot automation: the first tap sends the scripted phrase as `side`'s, which the model translates, or shows
    /// the injected phrase and translation (no model). False when there is nothing scripted to send.
    private func sendScreenshotPhrase(_ side: Side) -> Bool {
        guard !screenshotPhraseSent, phase == .idle else { return false }
        if ScreenshotHooks.injectedLiveTranslator != nil {
            screenshotPhraseSent = true
            activeSide = side
            phase = .translating
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: ScreenshotHooks.injectedResultDelay)
                showScreenshotInjectedTurn(side)
                phase = .idle
                activeSide = nil
            }
            return true
        }
        guard let phrase = ScreenshotHooks.liveTranslatorUtterance, isCurrentModelLoaded else { return false }
        screenshotPhraseSent = true
        speechPlayer.stop()
        activeSide = side
        phase = .translating
        translateTask = Task { @MainActor in await translate(side: side, pcm: [], heardText: phrase) }
        return true
    }

    /// Screenshot automation: the current app language's injected phrase, said on `side` and translated for the other.
    private func showScreenshotInjectedTurn(_ side: Side) {
        guard let injected = ScreenshotHooks.injectedLiveTranslatorTurn(for: settings.selectedLanguage) else { return }
        screenshotInjectedSide = side
        let listenerSpeaks = language(side == .bottom ? .top : .bottom).speaks
        turns = [Turn(from: side, heard: injected.heard, translation: injected.reply,
                      speech: listenerSpeaks ? [0] : [], done: true)]
    }
    #endif

    /// `heardText` (screenshot automation): the phrase as text instead of `pcm`; it is shown at once and not transcribed.
    private func translate(side: Side, pcm: [Float], heardText: String? = nil) async {
        let backend = DirectLlamaCppBackend.shared
        let from = language(side)
        let to = language(side == .bottom ? .top : .bottom)
        let male = maleVoice
        turns.append(Turn(from: side, heard: heardText ?? ""))
        if turns.count > Self.maxTurns { turns.removeFirst(turns.count - Self.maxTurns) }
        let turnId = turns.last!.id
        func update(_ change: (inout Turn) -> Void) {
            if let i = turns.firstIndex(where: { $0.id == turnId }) { change(&turns[i]) }
        }
        let start = Date()
        var translated = ""
        do {
            // 1. The phrase, translated as text.
            let translatePrompt = Self.translatePrompt(from: from, to: to)
            await backend.restartVoice(systemPrompt: translatePrompt, history: [])
            var raw = ""
            for try await event in await backend.voiceRespond(pcm: pcm, text: heardText, systemPrompt: translatePrompt, reply: .text) {
                if case .text(let piece) = event {
                    raw += piece
                    let shown = Self.cleanTranslation(raw)
                    update { $0.translation = shown }
                }
            }
            translated = Self.cleanTranslation(raw)
            let textSeconds = Date().timeIntervalSince(start)
            if Task.isCancelled { update { $0.done = true }; return }
            if translated.isEmpty {
                turns.removeAll { $0.id == turnId }
                notice = settings.localized("live_translator_nothing_heard")
                phase = .idle
                activeSide = nil
                return
            }
            update { $0.translation = translated }

            // 2. The translation, read out in the other person's language (when the model speaks it).
            var firstAudio = -1.0
            if to.speaks {
                phase = .speaking
                let speechPrompt = Self.speechPrompt(to, male: male)
                await backend.restartVoice(systemPrompt: speechPrompt, history: [])
                let rate = await backend.voiceSampleRate
                speechPlayer.begin(sampleRate: rate)
                var speech: [Float] = []
                for try await event in await backend.voiceRespond(pcm: [], text: translated, systemPrompt: speechPrompt, reply: .speech) {
                    if case .audio(let samples) = event {
                        if firstAudio < 0 { firstAudio = Date().timeIntervalSince(start) }
                        speech += samples
                        speechPlayer.write(samples)
                    }
                }
                speechPlayer.end()
                update {
                    $0.speech = speech
                    $0.sampleRate = rate
                }
            }
            vibeVoiceLog(String(format: "conversation %@->%@: %.1f s heard, translation in %.2f s, first speech at %.2f s, all in %.2f s: %@",
                                from.code, to.code, Double(pcm.count) / 16000, textSeconds, firstAudio,
                                Date().timeIntervalSince(start), translated))
        } catch {
            vibeVoiceLog("conversation phrase failed: \(error.localizedDescription)")
            notice = error.localizedDescription
            speechPlayer.end()
        }
        update { $0.done = true }
        if Task.isCancelled { return }
        if phase == .translating || phase == .speaking {
            phase = .idle
            activeSide = nil
        }
        translateTask = nil

        // A phrase given as text is already written down.
        guard heardText == nil else {
            #if DEBUG
            if !translated.isEmpty, let heardText {
                // The injection's format: one phrase per app language (this run's is English's).
                ScreenshotHooks.saveOutput(json: ["en": ScreenshotHooks.TranslatorTurn(heard: heardText, reply: translated, target: to.code)],
                                           as: "live_translator.json")
            }
            #endif
            return
        }

        // 3. What was said, written down for the speaker while the voice plays (the second sequence: nothing else moves).
        guard !translated.isEmpty, !Task.isCancelled else { return }
        transcribeTask = Task { @MainActor in
            let heard = (await backend.transcribeVoice(pcm: pcm, language: from.englishName) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !heard.isEmpty { update { $0.heard = heard } }
            transcribeTask = nil
        }
    }

    /// The translation as written: no surrounding quotes, no "<Language>:" label in front.
    static func cleanTranslation(_ raw: String) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let label = liveTranslatorLanguages.first(where: { text.hasPrefix("\($0.englishName):") }) {
            text = String(text.dropFirst(label.englishName.count + 1)).trimmingCharacters(in: .whitespaces)
        }
        if text.count >= 2, let first = text.first, let last = text.last,
           "\"\u{201C}\u{300C}".contains(first), "\"\u{201D}\u{300D}".contains(last) {
            text = String(text.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
        }
        return text
    }

    private func replay(_ turn: Turn) {
        guard !turn.speech.isEmpty, phase != .listening, phase != .translating else { return }
        speechPlayer.stop()
        speechPlayer.begin(sampleRate: turn.sampleRate)
        speechPlayer.write(turn.speech)
        speechPlayer.end()
    }

    private func clearConversation() {
        guard phase != .translating else { return }
        speechPlayer.stop()
        turns = []
    }

    /// Stops listening, the translation and the voice (before the model unloads).
    private func stopAll() {
        listener.stop()
        translateTask?.cancel()
        translateTask = nil
        transcribeTask?.cancel()
        transcribeTask = nil
        DirectLlamaCppBackend.shared.stopVoice()
        speechPlayer.stop()
        phase = .idle
        activeSide = nil
    }

    private func ensureModelLoaded() async {
        guard let model = selectedFeatureModel(named: selectedModelName), model.isLfm3Omni else {
            errorMessage = settings.localized("live_translator_requires_model")
            return
        }
        llm.prepareFeatureLoad(scope: ModelSettingsScope.liveTranslator)
        llm.speechProjectorOnGpu = audioBackend == "gpu"
        isLoading = true
        defer { isLoading = false }
        // Each phrase starts over, so a short context holds the prompt, 30 s of speech and the reply.
        let context = min(Int(maxTokens), contextLimitForFeatureModel(model, fallback: 4096))
        llm.maxTokens = context
        llm.contextWindow = context
        llm.enableVision = false
        llm.enableAudio = true
        llm.enableThinking = false
        do {
            if llm.needsLoad(model) {
                try await llm.loadModel(model)
            }
            try await llm.openVoiceConversation(systemPrompt: "", model: model)
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
