import Foundation
import SwiftUI
import AVFoundation
import NaturalLanguage
import os
import QuartzCore

private final class LocalizationBundleProbe {}

// MARK: - Supported Languages matching Android locale XMLs
enum AppLanguage: String, CaseIterable, Identifiable, Sendable {
    case systemDefault = "system"
    case english = "en"
    case arabic = "ar"
    case bulgarian = "bg"
    case czech = "cs"
    case danish = "da"
    case german = "de"
    case greek = "el"
    case spanish = "es"
    case persian = "fa"
    case finnish = "fi"
    case filipino = "fil"
    case french = "fr"
    case hebrew = "he"
    case hindi = "hi"
    case hungarian = "hu"
    case indonesian = "id"
    case italian = "it"
    case japanese = "ja"
    case georgian = "ka"
    case kazakh = "kk"
    case korean = "ko"
    case malay = "ms"
    case norwegian = "nb"
    case dutch = "nl"
    case polish = "pl"
    case portuguese = "pt"
    case portuguesePortugal = "pt-PT"
    case romanian = "ro"
    case russian = "ru"
    case slovak = "sk"
    case swedish = "sv"
    case thai = "th"
    case turkish = "tr"
    case ukrainian = "uk"
    case urdu = "ur"
    case vietnamese = "vi"
    case chineseTraditional = "zh-TW"
    case chineseSimplified = "zh-Hans"

    var id: String { rawValue }

    var displayNameKey: String {
        switch self {
        case .systemDefault: return "system_default_language"
        case .english: return "language_english"
        case .arabic: return "language_arabic"
        case .danish: return "language_danish"
        case .german: return "language_german"
        case .spanish: return "language_spanish"
        case .persian: return "language_persian"
        case .french: return "language_french"
        case .hebrew: return "language_hebrew"
        case .hindi: return "language_hindi"
        case .indonesian: return "language_indonesian"
        case .italian: return "language_italian"
        case .japanese: return "language_japanese"
        case .korean: return "language_korean"
        case .dutch: return "language_dutch"
        case .polish: return "language_polish"
        case .portuguese: return "language_portuguese"
        case .russian: return "language_russian"
        case .thai: return "language_thai"
        case .turkish: return "language_turkish"
        case .ukrainian: return "language_ukrainian"
        case .vietnamese: return "language_vietnamese"
        case .chineseSimplified: return "language_chinese_simplified"
        case .chineseTraditional: return "language_chinese"
        case .czech: return "language_czech"
        case .hungarian: return "language_hungarian"
        case .romanian: return "language_romanian"
        case .malay: return "language_malay"
        case .filipino: return "language_filipino"
        case .swedish: return "language_swedish"
        case .kazakh: return "language_kazakh"
        case .greek: return "language_greek"
        case .norwegian: return "language_norwegian"
        case .bulgarian: return "language_bulgarian"
        case .georgian: return "language_georgian"
        case .finnish: return "language_finnish"
        case .urdu: return "language_urdu"
        case .slovak: return "language_slovak"
        case .portuguesePortugal: return "language_portuguese_portugal"
        }
    }

    var isRTL: Bool {
        switch self {
        case .arabic, .persian, .hebrew, .urdu: return true
        default: return false
        }
    }

    var locale: Locale {
        if self == .systemDefault {
            return Locale.current
        }
        return Locale(identifier: self.rawValue)
    }
}

enum AppTheme: String, CaseIterable, Identifiable, Sendable {
    case light = "light"
    case dark = "dark"
    case system = "system"

    var id: String { rawValue }

}

// MARK: - Settings Store
@MainActor
final class AppSettings: ObservableObject {
    static let shared = AppSettings()

    @Published var selectedLanguage: AppLanguage {
        didSet { UserDefaults.standard.set(selectedLanguage.rawValue, forKey: "app_language") }
    }
    @Published var theme: AppTheme {
        didSet { UserDefaults.standard.set(theme.rawValue, forKey: "app_theme") }
    }
    @Published var streamingEnabled: Bool {
        didSet { UserDefaults.standard.set(streamingEnabled, forKey: "streaming_enabled") }
    }
    @Published var showResultStatus: Bool {
        didSet { UserDefaults.standard.set(showResultStatus, forKey: "show_result_status") }
    }
    @Published var autoReadoutEnabled: Bool {
        didSet { UserDefaults.standard.set(autoReadoutEnabled, forKey: "auto_readout_enabled") }
    }
    @Published var selectedEmbeddingModelId: String? {
        didSet { UserDefaults.standard.set(selectedEmbeddingModelId, forKey: "selected_embedding_model_id") }
    }
    @Published var memoryEnabled: Bool {
        didSet { UserDefaults.standard.set(memoryEnabled, forKey: "memory_enabled") }
    }
    /// Route of the Home feature the app opens at launch, or HomeScreen.lastUsedRoute; empty opens Home.
    @Published var launchFeature: String {
        didSet { UserDefaults.standard.set(launchFeature, forKey: "launch_feature") }
    }
    /// Route of the Home feature opened last, empty before the first one. Not published: no screen shows it, and it
    /// changes with every feature opened.
    var lastFeature: String {
        get { UserDefaults.standard.string(forKey: "last_feature") ?? "" }
        set { UserDefaults.standard.set(newValue, forKey: "last_feature") }
    }
    @Published var customHfToken: String {
        didSet { UserDefaults.standard.set(customHfToken, forKey: "custom_hf_token") }
    }

    /// The Hugging Face token the user entered in Settings, or nil. The app ships no token of its own.
    var effectiveHfToken: String? {
        let trimmed = customHfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    var hasCustomHfToken: Bool {
        !customHfToken.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private init() {
        let langRaw = UserDefaults.standard.string(forKey: "app_language") ?? "system"
        selectedLanguage = AppLanguage(rawValue: langRaw) ?? .systemDefault
        let themeRaw = UserDefaults.standard.string(forKey: "app_theme") ?? "system"
        theme = AppTheme(rawValue: themeRaw) ?? .system
        streamingEnabled = UserDefaults.standard.bool(forKey: "streaming_enabled")
        showResultStatus = UserDefaults.standard.object(forKey: "show_result_status") as? Bool ?? true
        autoReadoutEnabled = UserDefaults.standard.bool(forKey: "auto_readout_enabled")
        selectedEmbeddingModelId = UserDefaults.standard.string(forKey: "selected_embedding_model_id")
        memoryEnabled = UserDefaults.standard.bool(forKey: "memory_enabled")
        launchFeature = UserDefaults.standard.string(forKey: "launch_feature") ?? ""
        customHfToken = UserDefaults.standard.string(forKey: "custom_hf_token") ?? ""
    }

    private var activeLocalizationCode: String {
        if selectedLanguage == .systemDefault {
            let preferred = Locale.preferredLanguages.first ?? "en"
            let language = preferred.components(separatedBy: "-").first ?? "en"
            // Traditional Chinese by script or region (zh-Hant-TW, zh-HK, ...); other Chinese is Simplified.
            if language == "zh" {
                let parts = Set(preferred.components(separatedBy: "-"))
                return parts.isDisjoint(with: ["Hant", "TW", "HK", "MO"]) ? "zh-Hans" : "zh-TW"
            }
            if language == "pt" {
                let parts = Set(preferred.components(separatedBy: "-"))
                return parts.isDisjoint(with: ["PT", "AO", "MZ", "CV", "GW", "ST", "TL"]) ? "pt" : "pt-PT"
            }
            switch language {
            case "no", "nn": return "nb"
            case "tl": return "fil"
            default: return language
            }
        }
        return selectedLanguage.rawValue
    }

    func localized(_ key: String) -> String {
        let code = activeLocalizationCode
        
        // 1. Gather all bundles to check
        var bundlesToCheck: [Bundle] = [Bundle.main, Bundle(for: LocalizationBundleProbe.self)]
        bundlesToCheck.append(contentsOf: Bundle.allBundles)
        
        // 2. Try target language in all bundles
        for bundle in bundlesToCheck {
            if let path = bundle.path(forResource: code, ofType: "lproj"),
               let langBundle = Bundle(path: path) {
                let val = langBundle.localizedString(forKey: key, value: nil, table: "Localizable")
                if val != key { 
                    return val 
                }
            }
        }
        
        // 3. Fallback to English in all bundles
        for bundle in bundlesToCheck {
            if let path = bundle.path(forResource: "en", ofType: "lproj"),
               let enBundle = Bundle(path: path) {
                let val = enBundle.localizedString(forKey: key, value: nil, table: "Localizable")
                if val != key { 
                    return val 
                }
            }
        }
        
        // 4. Ultimate fallback
        return NSLocalizedString(key, comment: "")
    }
}

/// The start time and length of the word the system voice is saying, readable from any thread.
final class TtsWordPulse: @unchecked Sendable {
    private let lock = NSLock()
    private var at: CFTimeInterval = 0
    private var length = 0

    func mark(length: Int) {
        lock.lock(); defer { lock.unlock() }
        at = CACurrentMediaTime()
        self.length = length
    }

    /// Loudness-like envelope (0..1) of the current word: a lift at each word that fades out.
    func envelope() -> Float {
        lock.lock(); let at = self.at; let length = self.length; lock.unlock()
        let age = CACurrentMediaTime() - at
        guard age >= 0, age < 1.5 else { return 0 }
        let size = 0.55 + 0.45 * min(1, Double(length) / 8)
        return Float(exp(-age / 0.22) * size)
    }
}

@MainActor
final class OnDeviceTtsManager: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    static let shared = OnDeviceTtsManager()

    @Published private(set) var isSpeaking = false
    @Published private(set) var currentKey: String?

    private let synthesizer = AVSpeechSynthesizer()
    /// VibeVoice keeps the microphone open while the reply plays (hands-free barge-in) and owns the
    /// audio session then; switching it to playback-only would cut the microphone off.
    var keepsRecordingSession = false
    /// When the latest word started playing, for visuals that follow the voice (VibeVoice's orb).
    nonisolated static let wordPulse = TtsWordPulse()
    /// Streaming token buffer — mirrors Android TtsService.textBuffer.
    private var streamingBuffer = ""
    private static let sentenceDelimiters: Set<Character> = [".", "!", "?", "。", "！", "？"]
    private var activeUtterancesCount = 0

    private override init() {
        super.init()
        synthesizer.delegate = self
    }

    // MARK: - Non-streaming speak (manual tap)

    func speak(_ text: String, fallbackLanguage: AppLanguage, key: String? = nil) {
        NSLog("[LLMHub][TTS] speak() called. text: \"\(text.prefix(40))...\" key: \(key ?? "nil")")
        let cleaned = sanitize(text)
        guard !cleaned.isEmpty else { return }

        stop()

        currentKey = key
        isSpeaking = true
        activeUtterancesCount = 1

        let fallback = fallbackLanguage
        Task { @MainActor [weak self, cleaned, fallback] in
            guard let self = self else { return }
            if !self.keepsRecordingSession {
                try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: .duckOthers)
                try? AVAudioSession.sharedInstance().setActive(true)
            }
            let utterance = AVSpeechUtterance(string: cleaned)
            utterance.voice = self.bestVoice(for: cleaned, fallbackLanguage: fallback)
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate
            utterance.prefersAssistiveTechnologySettings = true
            self.synthesizer.speak(utterance)
        }
    }

    // MARK: - Streaming TTS (mirrors Android addStreamingText / flushStreamingBuffer)

    /// Feed one token of new text into the buffer.
    /// Speaks any complete sentence(s) immediately via QUEUE_ADD so nothing is ever skipped.
    func addStreamingToken(_ token: String, fallbackLanguage: AppLanguage, key: String?) {
        guard !token.isEmpty else { return }

        // Activate audio session on first token
        if !isSpeaking && streamingBuffer.isEmpty {
            if !keepsRecordingSession {
                try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: .duckOthers)
                try? AVAudioSession.sharedInstance().setActive(true)
            }
            currentKey = key
            isSpeaking = true
            activeUtterancesCount = 0
        }

        streamingBuffer += token

        // Speak each complete sentence as it forms
        while let delimIdx = streamingBuffer.firstIndex(where: { Self.sentenceDelimiters.contains($0) }) {
            // Include the delimiter itself
            let endIdx = streamingBuffer.index(after: delimIdx)
            let sentence = String(streamingBuffer[streamingBuffer.startIndex..<endIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
            streamingBuffer = String(streamingBuffer[endIdx...])

            guard !sentence.isEmpty else { continue }
            let cleaned = sanitize(sentence)
            guard !cleaned.isEmpty else { continue }
            let utterance = AVSpeechUtterance(string: cleaned)
            utterance.voice = bestVoice(for: cleaned, fallbackLanguage: fallbackLanguage)
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate
            utterance.prefersAssistiveTechnologySettings = true
            
            activeUtterancesCount += 1
            synthesizer.speak(utterance)  // QUEUE_ADD behaviour — AVSpeechSynthesizer queues by default
        }
    }

    /// Speak any leftover text in the buffer after generation finishes.
    func flushStreamingBuffer(fallbackLanguage: AppLanguage) {
        let remaining = streamingBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        streamingBuffer = ""
        guard !remaining.isEmpty else { return }
        let cleaned = sanitize(remaining)
        guard !cleaned.isEmpty else { return }
        let utterance = AVSpeechUtterance(string: cleaned)
        utterance.voice = bestVoice(for: cleaned, fallbackLanguage: fallbackLanguage)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.prefersAssistiveTechnologySettings = true
        
        activeUtterancesCount += 1
        synthesizer.speak(utterance)
    }

    // MARK: - Controls

    func toggleSpeaking(_ text: String, fallbackLanguage: AppLanguage, key: String) {
        if isSpeaking(key: key) {
            stop()
        } else {
            speak(text, fallbackLanguage: fallbackLanguage, key: key)
        }
    }

    func isSpeaking(key: String) -> Bool {
        isSpeaking && currentKey == key
    }

    func stopIfMatching(key: String) {
        guard isSpeaking(key: key) else { return }
        stop()
    }

    func stop() {
        streamingBuffer = ""
        if synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }
        isSpeaking = false
        currentKey = nil
        activeUtterancesCount = 0
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        NSLog("[LLMHub][TTS] didFinish called. synthesizer.isSpeaking: \(synthesizer.isSpeaking)")
        // Do NOT call setActive(false) here — calling it tears down the audio server
        // connection (IPCAUClient: can't connect to server). SpeechEngine.start() will
        // switch the category and call setActive(true) itself when the mic restarts.
        Task { @MainActor in
            self.activeUtterancesCount -= 1
            NSLog("[LLMHub][TTS] didFinish on MainActor. activeUtterancesCount: \(self.activeUtterancesCount)")
            if self.activeUtterancesCount <= 0 {
                NSLog("[LLMHub][TTS] Clearing speaking state to false")
                self.isSpeaking = false
                self.currentKey = nil
                self.activeUtterancesCount = 0
            }
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, willSpeakRangeOfSpeechString characterRange: NSRange, utterance: AVSpeechUtterance) {
        Self.wordPulse.mark(length: characterRange.length)
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        NSLog("[LLMHub][TTS] didCancel called")
        Task { @MainActor in
            self.activeUtterancesCount -= 1
            NSLog("[LLMHub][TTS] didCancel on MainActor. activeUtterancesCount: \(self.activeUtterancesCount)")
            if self.activeUtterancesCount <= 0 {
                self.isSpeaking = false
                self.currentKey = nil
                self.activeUtterancesCount = 0
            }
        }
    }

    private func bestVoice(for text: String, fallbackLanguage: AppLanguage) -> AVSpeechSynthesisVoice? {
        let preferredCodes = detectedLocaleIdentifiers(for: text) + localeIdentifiers(for: fallbackLanguage)
        for code in preferredCodes {
            if let voice = AVSpeechSynthesisVoice(language: code) {
                return voice
            }
        }
        return AVSpeechSynthesisVoice(language: Locale.current.identifier)
            ?? AVSpeechSynthesisVoice(language: "en-US")
    }

    private func localeIdentifiers(for language: AppLanguage) -> [String] {
        switch language {
        case .systemDefault:
            let current = Locale.current.identifier
            let short = Locale.current.language.languageCode?.identifier ?? "en"
            return [current, short, "en-US"]
        case .english:
            return ["en-US", "en-GB", "en"]
        case .arabic:
            return ["ar-SA", "ar-AE", "ar"]
        case .danish:
            return ["da-DK", "da"]
        case .german:
            return ["de-DE", "de"]
        case .spanish:
            return ["es-ES", "es-MX", "es"]
        case .persian:
            return ["fa-IR", "fa"]
        case .french:
            return ["fr-FR", "fr-CA", "fr"]
        case .hebrew:
            return ["he-IL", "he"]
        case .hindi:
            return ["hi-IN", "hi"]
        case .indonesian:
            return ["id-ID", "id"]
        case .italian:
            return ["it-IT", "it"]
        case .japanese:
            return ["ja-JP", "ja"]
        case .korean:
            return ["ko-KR", "ko"]
        case .dutch:
            return ["nl-NL", "nl-BE", "nl"]
        case .polish:
            return ["pl-PL", "pl"]
        case .portuguese:
            return ["pt-BR", "pt"]
        case .russian:
            return ["ru-RU", "ru"]
        case .thai:
            return ["th-TH", "th"]
        case .turkish:
            return ["tr-TR", "tr"]
        case .ukrainian:
            return ["uk-UA", "uk"]
        case .vietnamese:
            return ["vi-VN", "vi"]
        case .chineseSimplified:
            return ["zh-CN", "zh-Hans", "zh"]
        case .chineseTraditional:
            return ["zh-TW", "zh-HK", "zh-Hant", "zh-Hant-TW"]
        case .czech:
            return ["cs-CZ", "cs"]
        case .hungarian:
            return ["hu-HU", "hu"]
        case .romanian:
            return ["ro-RO", "ro"]
        case .malay:
            return ["ms-MY", "ms"]
        case .filipino:
            return ["fil-PH", "fil"]
        case .swedish:
            return ["sv-SE", "sv"]
        case .kazakh:
            return ["kk-KZ", "kk"]
        case .greek:
            return ["el-GR", "el"]
        case .norwegian:
            return ["nb-NO", "no-NO", "nb", "no"]
        case .bulgarian:
            return ["bg-BG", "bg"]
        case .georgian:
            return ["ka-GE", "ka"]
        case .finnish:
            return ["fi-FI", "fi"]
        case .urdu:
            return ["ur-PK", "ur-IN", "ur"]
        case .slovak:
            return ["sk-SK", "sk"]
        case .portuguesePortugal:
            return ["pt-PT", "pt"]
        }
    }

    private func detectedLocaleIdentifiers(for text: String) -> [String] {
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(text)

        guard let dominantLanguage = recognizer.dominantLanguage else { return [] }

        switch dominantLanguage {
        case .english:
            return ["en-US", "en-GB", "en"]
        case .arabic:
            return ["ar-SA", "ar-AE", "ar"]
        case .german:
            return ["de-DE", "de"]
        case .spanish:
            return ["es-ES", "es-MX", "es"]
        case .persian:
            return ["fa-IR", "fa"]
        case .french:
            return ["fr-FR", "fr-CA", "fr"]
        case .hebrew:
            return ["he-IL", "he"]
        case .indonesian:
            return ["id-ID", "id"]
        case .italian:
            return ["it-IT", "it"]
        case .japanese:
            return ["ja-JP", "ja"]
        case .korean:
            return ["ko-KR", "ko"]
        case .polish:
            return ["pl-PL", "pl"]
        case .portuguese:
            return ["pt-BR", "pt-PT", "pt"]
        case .russian:
            return ["ru-RU", "ru"]
        case .turkish:
            return ["tr-TR", "tr"]
        case .ukrainian:
            return ["uk-UA", "uk"]
        case .traditionalChinese:
            return ["zh-TW", "zh-HK", "zh-Hant"]
        case .simplifiedChinese:
            return ["zh-CN", "zh"]
        default:
            let raw = dominantLanguage.rawValue
            return raw.isEmpty ? [] : [raw]
        }
    }

    private func sanitize(_ text: String) -> String {
        text
            .replacingOccurrences(of: "`", with: "")
            .replacingOccurrences(of: "*", with: "")
            .replacingOccurrences(of: "#", with: "")
            .replacingOccurrences(of: ">", with: "")
            .replacingOccurrences(of: "_", with: " ")
            .replacingOccurrences(of: "\\[(.*?)\\]\\((.*?)\\)", with: "$1", options: .regularExpression)
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
