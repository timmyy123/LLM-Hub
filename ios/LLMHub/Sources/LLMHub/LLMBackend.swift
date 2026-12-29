import Foundation
import LlamaCppRuntime
#if canImport(UIKit)
import UIKit
import ImageIO
#endif

/// Which feature's per-model load settings apply, as on Android (ConfigScope): GPU layers, flash streaming and the
/// thinking level are stored per feature, so loading a model in one feature never uses another feature's settings.
/// nil is AI Chat, which keeps the original keys.
enum ModelSettingsScope {
    static let translator = "translator"
    static let writingAid = "writing_aid"
    static let scamDetector = "scam_detector"
    static let vibeCoder = "vibe_coder"
    static let agent = "agent"
    static let transcriber = "transcriber"
    static let vibeVoice = "vibe_voice"
    static let liveCamera = "live_camera"
    /// The Translator's conversation mode (LFM3 Omni): its own settings, apart from the Translator's text mode.
    static let liveTranslator = "live_translator"
    static let music = "music"

    /// The feature whose settings the model now in use runs with (LLMBackend.settingsScope), for the prompt builders.
    nonisolated(unsafe) static var active: String?

    static func key(_ base: String, _ scope: String?) -> String { scope.map { "\($0)::\(base)" } ?? base }
}

@MainActor
class LLMBackend: ObservableObject {
    static let shared = LLMBackend()
    private static let thinkingSentinelOpen = "\u{200B}\u{200B}THINK\u{200B}\u{200B}"
    private static let thinkingSentinelClose = "\u{200B}\u{200B}ENDTHINK\u{200B}\u{200B}"
    private static let harmonyAnalysisHeader = "<|channel|>analysis<|message|>"
    private static let harmonyEndTag = "<|end|>"
    private static let harmonyFinalHeader = "<|start|>assistant<|channel|>final<|message|>"
    private static let harmonyAssistantHeader = "<|start|>assistant"
    static let appleFoundationAliasId = "apple.foundation.system"

    @Published var isLoaded: Bool = false
    @Published var currentlyLoadedModel: String? = nil
    @Published var isBackendLoading: Bool = false
    @Published var loadedContextWindow: Int? = nil

    // Generation parameters
    var maxTokens: Int = 4096
    var contextWindow: Int = 4096
    var topK: Int = 64
    var topP: Float = 0.95
    var temperature: Float = 1.0
    var selectedBackend: String = "GPU"
    var enableVision: Bool = true
    var enableAudio: Bool = true
    var enableThinking: Bool = true
    var enableAgentTools: Bool = true
    /// The feature whose per-model settings the next load and the loaded model use (ModelSettingsScope); nil is AI Chat.
    /// Where an LFM3 speech model's projector runs for the next loads (Live Camera's Audio Backend: true is Metal,
    /// false the CPU); nil keeps it with the model. Every feature load starts from nil (prepareFeatureLoad).
    var speechProjectorOnGpu: Bool? = nil

    var settingsScope: String? = nil {
        didSet { ModelSettingsScope.active = settingsScope }
    }
    /// The settings the loaded model was loaded with (loadSignature), so a feature reloads it when its own differ.
    private(set) var loadedSignature: String?


    private init() {}

    private struct HarmonyPromptMessage {
        let role: String
        let content: String
    }

    private static func isHarmonyModelName(_ modelName: String?) -> Bool {
        guard let normalized = modelName?.lowercased() else { return false }
        return normalized.contains("gpt-oss") || normalized.contains("gpt_oss")
    }

    private static func isMuseGlimmerModelName(_ modelName: String?) -> Bool {
        guard let normalized = modelName?.lowercased() else { return false }
        return normalized.contains("muse glimmer") || normalized.contains("muse-glimmer")
    }

    /// Gemma 4 26B-A4B and 31B GGUF builds: the Gemma 4 GGUFs whose catalog entries have the thinking switch.
    nonisolated static func isGemma4ThinkingGgufName(_ modelName: String?) -> Bool {
        guard let lower = modelName?.lowercased() else { return false }
        return (lower.contains("gemma 4") || lower.contains("gemma-4"))
            && (lower.contains("26b-a4b") || lower.contains("31b"))
            && lower.contains("gguf") && !lower.contains("vision projector")
    }

    private static let gemma4ChannelOpen = "<|channel>"
    private static let gemma4ChannelClose = "<channel|>"
    private static let gemma4ThoughtLabel = "thought\n"

    /// Wraps a plain prompt the way the Gemma 4 GGUF's chat template does (llama.cpp's built-in template list has
    /// no Gemma 4 format, so its template cannot be applied for us). llama.cpp adds <bos>.
    private static func buildGemma4Prompt(prompt: String, systemPrompt: String?, thinkingEnabled: Bool) -> String {
        let system = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var text = system.isEmpty ? "" : "<|turn>system\n\(system)<turn|>\n"
        text += "<|turn>user\n\(prompt.trimmingCharacters(in: .whitespacesAndNewlines))<turn|>\n<|turn>model\n"
        return applyGemma4ThinkingSwitch(text, thinkingEnabled: thinkingEnabled)
    }

    /// Switches thinking in a Gemma 4 prompt the way its template does: <|think|> at the top of the first system
    /// turn (adding an empty system turn if there is none) to think, or an empty thought channel after the final
    /// "<|turn>model" to answer directly.
    private static func applyGemma4ThinkingSwitch(_ prompt: String, thinkingEnabled: Bool) -> String {
        let systemHeader = "<|turn>system\n"
        var text = String(prompt.drop(while: { $0.isWhitespace }))
        let emptyThought = gemma4ChannelOpen + gemma4ThoughtLabel + gemma4ChannelClose
        if thinkingEnabled {
            guard !text.contains("<|think|>") else { return text }
            if text.hasPrefix(systemHeader) {
                text.insert(contentsOf: "<|think|>\n", at: text.index(text.startIndex, offsetBy: systemHeader.count))
            } else {
                text = systemHeader + "<|think|>\n<turn|>\n" + text
            }
        } else if text.hasSuffix("<|turn>model\n") {
            text += emptyThought
        } else if text.hasSuffix("<|turn>model") {
            text += "\n" + emptyThought
        }
        return text
    }

    /// Gemma 4's cumulative output with thinking on: "<|channel>thought\n...<channel|>answer" becomes the app's
    /// thinking sentinels around the reasoning. An empty thought channel shows no thinking block.
    private static func normalizeGemma4ThinkingOutput(_ raw: String) -> String {
        let text = raw.replacingOccurrences(of: "<turn|>", with: "")
        guard let openRange = text.range(of: gemma4ChannelOpen) else {
            let leading = String(text.drop(while: { $0.isWhitespace }))
            if !leading.isEmpty && gemma4ChannelOpen.hasPrefix(leading) { return "" }
            return text
        }
        var body = String(text[openRange.upperBound...])
        if body.count < gemma4ThoughtLabel.count && gemma4ThoughtLabel.hasPrefix(body) { return "" }
        if body.hasPrefix("thought") { body.removeFirst("thought".count) }
        if body.hasPrefix("\n") { body.removeFirst() }
        if let closeRange = body.range(of: gemma4ChannelClose) {
            let thought = body[..<closeRange.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            let answer = String(body[closeRange.upperBound...].drop(while: { $0.isWhitespace }))
            return thought.isEmpty ? answer : thinkingSentinelOpen + thought + thinkingSentinelClose + answer
        }
        // Still reasoning: hold back a partial "<channel|>" at the end.
        for length in stride(from: min(gemma4ChannelClose.count - 1, body.count), to: 0, by: -1)
            where body.hasSuffix(String(gemma4ChannelClose.prefix(length))) {
            body.removeLast(length)
            break
        }
        let thought = body.trimmingCharacters(in: .whitespacesAndNewlines)
        return thought.isEmpty ? "" : thinkingSentinelOpen + thought
    }

    /// One user turn for Muse Glimmer 1.5 (see MuseGlimmer15Format).
    private static func buildMuseGlimmer15Prompt(prompt: String, systemPrompt: String?, thinkingEnabled: Bool) -> String {
        MuseGlimmer15Format.systemTurn(systemPrompt, thinkingEnabled: thinkingEnabled)
            + "<|start|>user<|message|>\(MuseGlimmer15Format.escape(prompt.trimmingCharacters(in: .whitespacesAndNewlines)))<|eot|>"
            + (thinkingEnabled ? "<|start|>assistant" : "<|start|>assistant to=user<|message|>")
    }

    private static func buildMuseGlimmerPrompt(prompt: String, systemPrompt: String?, thinkingEnabled: Bool, includeRawPrefix: Bool = true) -> String {
        let cleanPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let systemContent = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let effectiveSystem = systemContent.isEmpty ? "You are a helpful AI assistant." : systemContent

        let dateFormatter = DateFormatter()
        dateFormatter.calendar = Calendar(identifier: .gregorian)
        dateFormatter.locale = Locale(identifier: "en_US_POSIX")
        dateFormatter.dateFormat = "yyyy-MM-dd"

        var parts = includeRawPrefix ? ["__RAW_PROMPT__"] : []
        let validRecipients = thinkingEnabled ? "\"self\", \"user\"" : "\"user\""
        parts.append(contentsOf: [
            "<|begin_of_text|>",
            "<|start|>system<|message|>\(effectiveSystem)\nKnowledge cutoff: 2026-01-04.\nCurrent date: \(dateFormatter.string(from: Date())).\n\nReasoning strength: \(ThinkingLevels.museStrength).\n\n# Valid recipients: \(validRecipients).<|eot|>",
            "<|start|>user<|message|>\(cleanPrompt)<|eot|>"
        ])
        parts.append(thinkingEnabled
            ? "<|start|>assistant"
            : "<|start|>assistant to=user<|message|>")
        return parts.joined()
    }

    private static func isGranite42ModelName(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.contains("granite-4.2") || lower.contains("granite 4.2")
    }

    private static func buildGranite42Prompt(prompt: String, systemPrompt: String?, thinkingEnabled: Bool, includeRawPrefix: Bool = true) -> String {
        let cleanPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let systemContent = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var parts = includeRawPrefix ? ["__RAW_PROMPT__"] : []
        if !systemContent.isEmpty {
            parts.append("<|im_start|>system\n\(systemContent)<|im_end|>\n")
        }
        parts.append("<|im_start|>user\n\(ThinkingLevels.graniteUser(cleanPrompt, thinkingEnabled: thinkingEnabled))<|im_end|>\n")
        if thinkingEnabled {
            parts.append("<|im_start|>assistant\n<think>\n")
        } else {
            parts.append("<|im_start|>assistant\n<think></think>")
        }
        return parts.joined()
    }

    // MARK: - LFM3 (LiquidAI)

    /// LFM3 and LFM3-VL. LFM2/LFM2.5 names ("LFM-2.5 ...", "LFM2.5-...") do not match.
    nonisolated static func isLfm3ModelName(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.contains("lfm3") || lower.contains("lfm-3")
    }

    /// Formats a prompt the way LFM3's embedded GGUF chat template does: `<|startoftext|>` directly followed by the
    /// ChatML turns, every assistant turn opening with `<think>` (earlier turns as `<think></think>answer`), and a
    /// generation prompt of `<|im_start|>assistant\n<think>` to reason (the template default) or
    /// `<|im_start|>assistant\n<think></think>` to answer directly.
    /// A plain prompt is wrapped as one user turn. A ChatML prompt from the shared "lfm" builders (which stay in the
    /// LFM2/2.5 format) is normalized to that template; a prompt that already ends inside an assistant turn's
    /// `<think>` is left to the caller.
    nonisolated static func buildLfm3Prompt(prompt: String, systemPrompt: String?, thinkingEnabled: Bool) -> String {
        let bos = "<|startoftext|>"
        let assistantHeader = "<|im_start|>assistant\n"
        let thinkTag = thinkingEnabled ? "<think>" : "<think></think>"

        guard prompt.contains("<|im_start|>") else {
            let system = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            var result = bos
            if !system.isEmpty {
                result += "<|im_start|>system\n\(system)<|im_end|>\n"
            }
            result += "<|im_start|>user\n\(prompt.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n"
            return result + assistantHeader + thinkTag
        }

        var body = Substring(prompt).drop(while: { $0.isWhitespace })
        if body.hasPrefix(bos) {
            body = body.dropFirst(bos.count).drop(while: { $0.isWhitespace })
        }

        var turns = String(body).components(separatedBy: assistantHeader)
        for index in turns.indices.dropFirst() {
            let isGenerationPrompt = index == turns.count - 1
                && turns[index].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            if isGenerationPrompt {
                turns[index] = thinkTag
            } else if !turns[index].hasPrefix("<think>") {
                turns[index] = "<think></think>" + turns[index]
            }
        }
        var result = bos + turns.joined(separator: assistantHeader)

        let trimmedEnd = result.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedEnd.hasSuffix("<|im_end|>") {
            result = trimmedEnd + "\n" + assistantHeader + thinkTag
        } else if trimmedEnd.hasSuffix("<|im_start|>assistant") {
            result = trimmedEnd + "\n" + thinkTag
        }
        return result
    }

    /// LFM3-VL's template puts the image at the start of the user turn's content. mtmd replaces the marker with
    /// `<|vision_start|>` image embeddings `<|vision_end|>`.
    nonisolated static func insertingLfm3ImageMarker(_ marker: String, into prompt: String) -> String {
        guard !prompt.contains(marker),
              let userTurn = prompt.range(of: "<|im_start|>user\n", options: .backwards) else { return prompt }
        var result = prompt
        result.insert(contentsOf: marker, at: userTurn.upperBound)
        return result
    }

    /// Muse Glimmer may emit an ATEM recipient header before its text and may
    /// produce a private `self` reasoning turn before the answer for `user`.
    /// Convert those protocol fields to the same thinking sentinels used by the UI.
    private static func normalizeMuseGlimmerOutput(_ raw: String, thinkingEnabled: Bool) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let selfHeaders = [
            "<|start|>assistant to=self<|message|>",
            "to=self<|message|>",
            "<|start|>assistant to=self",
            "assistant to=self",
            "to=self",
        ]
        let userHeaders = [
            "<|start|>assistant to=user<|message|>",
            "to=user<|message|>",
            "<|start|>assistant to=user",
            "assistant to=user",
            "to=user",
        ]

        let protocolHeaders = selfHeaders + userHeaders
        if !trimmed.isEmpty,
           protocolHeaders.contains(where: { $0.hasPrefix(trimmed) && $0 != trimmed }) {
            return ""
        }

        func cleanMuseAnswer(_ text: String) -> String {
            var answer = text.trimmingCharacters(in: .whitespacesAndNewlines)
            for header in userHeaders where answer.hasPrefix(header) {
                answer = String(answer.dropFirst(header.count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                break
            }
            for token in ["<|eot|>", "<|end_of_text|>"] where answer.hasSuffix(token) {
                answer = String(answer.dropLast(token.count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                break
            }
            return answer
        }

        func cleanMuseThinking(_ text: String) -> String {
            var thinking = text.trimmingCharacters(in: .whitespacesAndNewlines)
            for marker in ["Final output.", "Final output:", "Final answer.", "Final answer:", "Proceed.", "Proceed:"] where thinking.hasSuffix(marker) {
                thinking = String(thinking.dropLast(marker.count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                break
            }
            return thinking
        }

        if let selfHeader = selfHeaders.first(where: { trimmed.hasPrefix($0) }) {
            guard thinkingEnabled else { return raw }
            let reasoningAndAnswer = String(trimmed.dropFirst(selfHeader.count))
            if let reasoningEnd = reasoningAndAnswer.range(of: "<|eom|>") {
                let reasoning = cleanMuseThinking(String(reasoningAndAnswer[..<reasoningEnd.lowerBound]))
                let answer = cleanMuseAnswer(String(reasoningAndAnswer[reasoningEnd.upperBound...]))
                return thinkingSentinelOpen + reasoning + thinkingSentinelClose + answer
            }
            for header in userHeaders {
                if let answerRange = reasoningAndAnswer.range(of: header) {
                    let reasoning = cleanMuseThinking(String(reasoningAndAnswer[..<answerRange.lowerBound]))
                    let answer = cleanMuseAnswer(String(reasoningAndAnswer[answerRange.lowerBound...]))
                    return thinkingSentinelOpen + reasoning + thinkingSentinelClose + answer
                }
            }
            if let finalRange = reasoningAndAnswer.range(
                of: #"(?i)final (?:output|answer)[\.:]\s*"#,
                options: .regularExpression
            ) {
                let reasoning = cleanMuseThinking(String(reasoningAndAnswer[..<finalRange.lowerBound]))
                let answer = cleanMuseAnswer(String(reasoningAndAnswer[finalRange.upperBound...]))
                return thinkingSentinelOpen + reasoning + thinkingSentinelClose + answer
            }
            return thinkingSentinelOpen + reasoningAndAnswer
        }

        for header in userHeaders where trimmed.hasPrefix(header) {
            return cleanMuseAnswer(String(trimmed.dropFirst(header.count)))
        }
        for header in userHeaders {
            if let answerRange = trimmed.range(of: header) {
                guard thinkingEnabled else { return raw }
                let prefix = cleanMuseThinking(String(trimmed[..<answerRange.lowerBound]))
                let answer = cleanMuseAnswer(String(trimmed[answerRange.lowerBound...]))
                if prefix.isEmpty {
                    return answer
                }
                return thinkingSentinelOpen + prefix + thinkingSentinelClose + answer
            }
        }
        return raw
    }

    private static func buildHarmonyPrompt(prompt: String, systemPrompt: String?, thinkingEnabled: Bool) -> String {
        let cleanPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveSystemPrompt = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var messages: [HarmonyPromptMessage] = []

        if cleanPrompt.contains("user: ") || cleanPrompt.contains("assistant: ") {
            let pattern = "(?m)(?=^(?:user|assistant):\\s)"
            let regex = try? NSRegularExpression(pattern: pattern)
            let fullRange = NSRange(cleanPrompt.startIndex..<cleanPrompt.endIndex, in: cleanPrompt)
            let matches = regex?.matches(in: cleanPrompt, range: fullRange) ?? []

            if !matches.isEmpty {
                for index in matches.indices {
                    let start = matches[index].range.location
                    let end = index + 1 < matches.count ? matches[index + 1].range.location : fullRange.length
                    let range = NSRange(location: start, length: end - start)
                    guard let swiftRange = Range(range, in: cleanPrompt) else { continue }
                    let segment = cleanPrompt[swiftRange].trimmingCharacters(in: .whitespacesAndNewlines)
                    if segment.hasPrefix("user: ") {
                        messages.append(HarmonyPromptMessage(role: "user", content: String(segment.dropFirst(6)).trimmingCharacters(in: .whitespacesAndNewlines)))
                    } else if segment.hasPrefix("assistant: ") {
                        messages.append(HarmonyPromptMessage(role: "assistant", content: String(segment.dropFirst(11)).trimmingCharacters(in: .whitespacesAndNewlines)))
                    }
                }
            }
        }

        if messages.isEmpty {
            let featureSeparators = [
                "Text to rewrite:\n",
                "Content to analyze:\n",
                "Text to translate:\n",
                "Text to transcribe:\n",
                "Text to process:\n",
            ]

            if let separator = featureSeparators.first(where: { cleanPrompt.contains($0) }),
               let separatorRange = cleanPrompt.range(of: separator) {
                let instructions = String(cleanPrompt[..<separatorRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let userContentBody = String(cleanPrompt[separatorRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                let userContent = "\(separator.trimmingCharacters(in: .whitespacesAndNewlines))\n\(userContentBody)".trimmingCharacters(in: .whitespacesAndNewlines)
                if !instructions.isEmpty {
                    messages.append(HarmonyPromptMessage(role: "system", content: instructions))
                }
                if !userContent.isEmpty {
                    messages.append(HarmonyPromptMessage(role: "user", content: userContent))
                }
            } else if cleanPrompt.lowercased().hasPrefix("you are ") && cleanPrompt.contains("\n\n") {
                let chunks = cleanPrompt.components(separatedBy: "\n\n").filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
                if chunks.count >= 2 {
                    let systemContent = chunks.dropLast().joined(separator: "\n\n").trimmingCharacters(in: .whitespacesAndNewlines)
                    let userContent = chunks.last?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    if !systemContent.isEmpty {
                        messages.append(HarmonyPromptMessage(role: "system", content: systemContent))
                    }
                    if !userContent.isEmpty {
                        messages.append(HarmonyPromptMessage(role: "user", content: userContent))
                    }
                }
            }
        }

        if messages.isEmpty {
            if !effectiveSystemPrompt.isEmpty {
                messages.append(HarmonyPromptMessage(role: "system", content: effectiveSystemPrompt))
            }
            messages.append(HarmonyPromptMessage(role: "user", content: cleanPrompt))
        } else if !effectiveSystemPrompt.isEmpty && !messages.contains(where: { $0.role == "system" }) {
            messages.insert(HarmonyPromptMessage(role: "system", content: effectiveSystemPrompt), at: 0)
        }

        if !messages.contains(where: { $0.role == "system" }) {
            messages.insert(HarmonyPromptMessage(role: "system", content: "You are a helpful assistant."), at: 0)
        }

        // The model's own system header carries the reasoning level; the app's system prompt is the developer message.
        var parts = ["__RAW_PROMPT__", ThinkingLevels.harmonySystemHeader(thinkingEnabled: thinkingEnabled)]
        for message in messages {
            let content = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { continue }
            parts.append(message.role == "system"
                ? ThinkingLevels.harmonyDeveloper(content)
                : "<|start|>\(message.role)<|message|>\(content)<|end|>")
        }
        if thinkingEnabled {
            parts.append(Self.harmonyAssistantHeader)
        } else {
            parts.append(Self.harmonyAssistantHeader + Self.harmonyAnalysisHeader + Self.harmonyEndTag + Self.harmonyFinalHeader)
        }
        return parts.joined()
    }

    private static let harmonyAnalysisPrefixShort = "analysis<|message|>"

    private static func normalizeHarmonyOutput(_ raw: String) -> (text: String, hasHarmonyMarkers: Bool) {
        let analysisHeader = Self.harmonyAnalysisHeader
        let analysisHeaderShort = "analysis<|message|>"  // <|channel|> is non-rendering
        let endTag = Self.harmonyEndTag
        let finalHeader = Self.harmonyFinalHeader

        // Suppress partial Harmony prefixes that are still assembling token-by-token.
        // Without this, early chunks like "<|sta" or "<|start|>assi" would pass through
        // unrecognized and leak into the display / TTS.
        if !raw.isEmpty {
            let knownPrefixes = [
                Self.harmonyFinalHeader,              // <|start|>assistant<|channel|>final<|message|>
                Self.harmonyAssistantHeader + "<|channel|>analysis<|message|>",
                Self.harmonyAssistantHeader + "analysis<|message|>",
                Self.harmonyAssistantHeader + "final<|message|>",
                Self.harmonyAssistantHeader,          // <|start|>assistant
                analysisHeader,                       // <|channel|>analysis<|message|>
                analysisHeaderShort,                  // analysis<|message|>
            ]
            for pfx in knownPrefixes {
                if pfx.hasPrefix(raw) && raw.count < pfx.count {
                    return ("", true)
                }
            }
        }

        // Handle rendered short form: stream starts with analysis<|message|>THINKING
        if raw.hasPrefix(analysisHeaderShort) && !raw.hasPrefix(analysisHeader) {
            let analysisBody = raw.dropFirst(analysisHeaderShort.count)
            if let endRange = analysisBody.range(of: endTag) {
                let thinking = String(analysisBody[..<endRange.lowerBound])
                let afterEnd = String(analysisBody[endRange.upperBound...])
                if let finalRange = afterEnd.range(of: finalHeader) {
                    let answer = String(afterEnd[finalRange.upperBound...])
                    return (Self.thinkingSentinelOpen + thinking + Self.thinkingSentinelClose + answer, true)
                }
                return (Self.thinkingSentinelOpen + thinking + Self.thinkingSentinelClose, true)
            }
            return (Self.thinkingSentinelOpen + String(analysisBody), true)
        }

        if let analysisRange = raw.range(of: analysisHeader) {
            let analysisBody = raw[analysisRange.upperBound...]
            if let endRange = analysisBody.range(of: endTag) {
                let thinking = String(analysisBody[..<endRange.lowerBound])
                let afterEnd = String(analysisBody[endRange.upperBound...])
                if let finalRange = afterEnd.range(of: finalHeader) {
                    let answer = String(afterEnd[finalRange.upperBound...])
                    return (Self.thinkingSentinelOpen + thinking + Self.thinkingSentinelClose + answer, true)
                }
                return (Self.thinkingSentinelOpen + thinking + Self.thinkingSentinelClose, true)
            }
            return (Self.thinkingSentinelOpen + String(analysisBody), true)
        }

        if let finalRange = raw.range(of: finalHeader) {
            return (String(raw[finalRange.upperBound...]), true)
        }
        // <|channel|> may be non-rendering: "<|start|>assistantfinal<|message|>ANSWER"
        let shortFinalHeader = Self.harmonyAssistantHeader + "final<|message|>"
        if let shortFinalRange = raw.range(of: shortFinalHeader) {
            return (String(raw[shortFinalRange.upperBound...]), true)
        }

        if let assistantRange = raw.range(of: Self.harmonyAssistantHeader) {
            let remainder = String(raw[assistantRange.upperBound...])
            if remainder.isEmpty {
                return ("", true)
            }
            // <|channel|> may be non-rendering, so remainder starts with "analysis<|message|>..."
            let shortAnalysis = Self.harmonyAnalysisPrefixShort
            if remainder.hasPrefix(shortAnalysis) {
                let body = String(remainder.dropFirst(shortAnalysis.count))
                let endTag = Self.harmonyEndTag
                if let endRange = body.range(of: endTag) {
                    let thinking = String(body[..<endRange.lowerBound])
                    let afterEnd = String(body[endRange.upperBound...])
                    if let fRange = afterEnd.range(of: Self.harmonyFinalHeader) {
                        return (Self.thinkingSentinelOpen + thinking + Self.thinkingSentinelClose + String(afterEnd[fRange.upperBound...]), true)
                    }
                    // Also handle final header without <|channel|> (non-rendering)
                    let shortFinal = "<|start|>assistant" + "final<|message|>"
                    if let fRange = afterEnd.range(of: shortFinal) {
                        return (Self.thinkingSentinelOpen + thinking + Self.thinkingSentinelClose + String(afterEnd[fRange.upperBound...]), true)
                    }
                    return (Self.thinkingSentinelOpen + thinking + Self.thinkingSentinelClose, true)
                }
                return (Self.thinkingSentinelOpen + body, true)
            }
            // Check for "final<|message|>" (non-rendering <|channel|> before it)
            let shortFinal = "final<|message|>"
            if remainder.hasPrefix(shortFinal) {
                return (String(remainder.dropFirst(shortFinal.count)), true)
            }
            return (remainder, true)
        }

        return (raw, false)
    }

    private static func cleanGemma4Output(_ raw: String) -> String {
        let startTokens = ["<|channel|>thought", "<|channel>thought"]

        // 1. If the raw string is a prefix of any start token, hide it (prevent flashing).
        // Also suppress a bare leading "thought" — the <|channel|> special token can decode as
        // empty string in llama.cpp, making the stream start with just "thought" instead of
        // "<|channel|>thought". This check is safe because it only fires at position 0.
        if !raw.isEmpty {
            for pfx in startTokens {
                if pfx.hasPrefix(raw) && raw.count < pfx.count {
                    return ""
                }
            }
            // Bare "thought" at position 0 = <|channel|> decoded as empty
            if raw == "thought" {
                return ""
            }
        }

        // 2. Look for the start of the thought channel.
        var hasStartTag = false
        var startTagEndIndex: String.Index? = nil
        for tag in startTokens {
            if let range = raw.range(of: tag) {
                hasStartTag = true
                startTagEndIndex = range.upperBound
                break
            }
        }
        // Fallback: <|channel|> decoded as empty, so raw starts with bare "thought"
        if !hasStartTag && raw.hasPrefix("thought") {
            hasStartTag = true
            startTagEndIndex = raw.index(raw.startIndex, offsetBy: "thought".count)
        }
        
        var remainder: String
        
        if hasStartTag, let startIndex = startTagEndIndex {
            // 3. Look for any closing token after the start tag
            let closingTokens = [
                "<channel|>",
                "<|channel|>",
                "<|channel|>text",
                "<|channel>text",
                "<|turn|>model",
                "<|turn>model"
            ]
            
            let searchArea = raw[startIndex...]
            var firstCloseRange: Range<String.Index>? = nil
            
            for tag in closingTokens {
                if let range = searchArea.range(of: tag) {
                    if firstCloseRange == nil || range.lowerBound < firstCloseRange!.lowerBound {
                        firstCloseRange = range
                    }
                }
            }
            
            if let closeRange = firstCloseRange {
                // Thought channel is closed; get everything after the closing token
                remainder = String(raw[closeRange.upperBound...])
            } else {
                // Thought channel is open and still streaming; hide all output
                return ""
            }
        } else {
            remainder = raw
        }
        
        // 4. Strip any intermediate or stray channel/header tokens from the remainder
        let tokensToRemove = [
            "<|channel|>text",
            "<|channel>text",
            "<channel|>",
            "<|channel|>",
            "<|turn|>model",
            "<|turn>model",
            "<turn|>"
        ]
        for tok in tokensToRemove {
            remainder = remainder.replacingOccurrences(of: tok, with: "")
        }
        
        // 5. If the remainder ends with a prefix of any special token, strip it from the end (prevent flashing)
        let allSpecialTokens = [
            "<|channel|>thought",
            "<|channel>thought",
            "<channel|>",
            "<|channel|>",
            "<|channel|>text",
            "<|channel>text",
            "<|turn|>model",
            "<|turn>model",
            "<turn|>",
            "<end_of_turn>",
            "</s>",
            "<eos>"
        ]
        for token in allSpecialTokens {
            for len in (1...token.count).reversed() {
                let prefixOfToken = String(token.prefix(len))
                if remainder.hasSuffix(prefixOfToken) {
                    remainder = String(remainder.dropLast(len))
                    break
                }
            }
        }
        
        return remainder.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    nonisolated func isModelAvailableLocally(_ model: AIModel) -> Bool {
        ModelFileLookup.isModelAvailableLocally(model)
    }

    private func loadedAIModel() -> AIModel? {
        guard let modelName = currentlyLoadedModel else { return nil }
        if let model = ModelData.allModels().first(where: { $0.name == modelName }) {
            return model
        }
        if modelName == "Apple Foundation Model" {
            #if canImport(FoundationModels)
            if #available(iOS 26.0, *) {
                return AIModel(
                    id: "apple.foundation.system",
                    name: "Apple Foundation Model",
                    description: "On-device Apple Intelligence foundation model.",
                    url: "apple://foundation-model",
                    category: .text,
                    sizeBytes: 0,
                    source: "Apple",
                    supportsVision: false,
                    supportsAudio: false,
                    supportsThinking: false,
                    supportsGpu: true,
                    requirements: ModelRequirements(minRamGB: 8, recommendedRamGB: 8),
                    contextWindowSize: 4096,
                    modelFormat: .platform,
                    additionalFiles: []
                )
            }
            #endif
        }
        return nil
    }

    // File lookups live in ModelFileLookup so settings sheets can run them off the main thread.
    nonisolated func ggufFileURL(for model: AIModel) -> URL? {
        ModelFileLookup.ggufFileURL(for: model)
    }

    nonisolated func modelMaxGpuLayers(for model: AIModel) -> Int {
        ModelFileLookup.modelMaxGpuLayers(for: model)
    }

    nonisolated func resolveModelGGUFPath(for model: AIModel) throws -> String {
        try ModelFileLookup.resolveModelGGUFPath(for: model)
    }

    private func resolveVisionProjectorPath(for model: AIModel) -> String? {
        ModelFileLookup.resolveVisionProjectorPath(for: model)
    }

    nonisolated func isVisionProjectorAvailable(for model: AIModel) -> Bool {
        ModelFileLookup.isVisionProjectorAvailable(for: model)
    }

#if canImport(UIKit)
    private func downsampledUIImage(from imageURL: URL, maxDimension: CGFloat = 448) -> UIImage? {
        let sourceOptions = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, sourceOptions) else {
            return nil
        }

        let downsampleOptions = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: false,
            kCGImageSourceThumbnailMaxPixelSize: maxDimension,
        ] as CFDictionary

        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, downsampleOptions) else {
            return nil
        }

        return UIImage(cgImage: cgImage)
    }
#endif

    nonisolated func modelMaxContextWindow(for model: AIModel) -> Int {
        ModelFileLookup.modelMaxContextWindow(for: model)
    }

    func clampedContextWindow(_ requested: Int, for model: AIModel) -> Int {
        min(max(1, requested), modelMaxContextWindow(for: model))
    }

    func loadModel(_ model: AIModel) async throws {
        isBackendLoading = true
        defer { isBackendLoading = false }

        print("ℹ️ [LLMBackend] loadModel name=\(model.name) visionEnabled=\(enableVision) audioEnabled=\(enableAudio)")

        #if canImport(LiteRTLM)
        await LiteRTLMBackend.shared.unload()
        #endif
        if model.modelFormat != .gguf {
            await DirectLlamaCppBackend.shared.unload()
        }
        self.isLoaded = false
        self.currentlyLoadedModel = nil
        self.loadedContextWindow = nil
        self.loadedSignature = nil
        ModelSettingsScope.active = settingsScope

        if model.id == Self.appleFoundationAliasId {
            guard let nativeModel = appleFoundationModelIfAvailable() else {
                throw NSError(domain: "LLMBackend", code: -101, userInfo: [
                    NSLocalizedDescriptionKey: "Apple Intelligence is unavailable. Enable it in Settings and wait for its model to finish downloading."
                ])
            }
            isLoaded = true
            currentlyLoadedModel = model.name
            loadedContextWindow = nativeModel.contextWindowSize
            loadedSignature = loadSignature(for: model)
            return
        }

        // ── LiteRT-LM path ──────────────────────────────────────────────────
        #if canImport(LiteRTLM)
        if model.modelFormat == .litertlm {
            guard isModelAvailableLocally(model) else {
                throw NSError(domain: "LLMBackend", code: -100,
                    userInfo: [NSLocalizedDescriptionKey: "Model is not downloaded locally"])
            }
            let filePath = try resolveLiteRTModelPath(for: model)
            let effectiveContext = clampedContextWindow(contextWindow, for: model)
            try await LiteRTLMBackend.shared.loadModel(
                at: filePath,
                modelName: model.name,
                supportsVision: model.supportsVision && enableVision,
                supportsAudio: model.supportsAudio && enableAudio,
                supportsGpu: model.supportsGpu,
                supportsMtp: model.supportsMtp,
                maxTokens: effectiveContext
            )
            isLoaded = true
            currentlyLoadedModel = model.name
            loadedContextWindow = effectiveContext
            loadedSignature = loadSignature(for: model)
            return
        }
        #endif
        // ────────────────────────────────────────────────────────────────────

        if model.modelFormat == .gguf {
            guard isModelAvailableLocally(model) else {
                throw NSError(domain: "LLMBackend", code: -100, userInfo: [
                    NSLocalizedDescriptionKey: "Model is not downloaded locally"
                ])
            }
            let modelPath = try resolveModelGGUFPath(for: model)
            // An LFM3 speech model needs its projector to hear and speak (audio encoder, speech decoder).
            let projector = (model.supportsVision && enableVision) || (model.isLfm3Speech && enableAudio)
                ? resolveVisionProjectorPath(for: model) : nil
            let contextSize = clampedContextWindow(contextWindow, for: model)
            let isCPU = selectedBackend.caseInsensitiveCompare("CPU") == .orderedSame
            let flash = Self.flashStreamingEnabled(for: model, path: modelPath, scope: settingsScope)
            // Flash streaming: the prompt on the GPU, decode on the CPU, no layers on the GPU.
            let gpuLayers = isCPU || flash ? 0 : storedGpuLayers(for: model)
            try await DirectLlamaCppBackend.shared.load(
                path: modelPath, projector: projector,
                contextSize: contextSize, gpuLayers: gpuLayers,
                flashStreaming: flash, gpuPrefill: !isCPU,
                projectorOnGpu: model.isLfm3Speech ? speechProjectorOnGpu : nil
            )
            isLoaded = true
            currentlyLoadedModel = model.name
            loadedContextWindow = contextSize
            loadedSignature = loadSignature(for: model)
            return
        }

        throw NSError(domain: "LLMBackend", code: -122, userInfo: [
            NSLocalizedDescriptionKey: "Unsupported language model format"
        ])
    }

    // MARK: Spoken conversation (LFM3 speech models, see DirectLlamaCppBackend+Voice.swift)

    /// Opens a spoken conversation on the loaded LFM3 speech model; throws when its projector is missing.
    func openVoiceConversation(systemPrompt: String, model: AIModel) async throws {
        guard model.isLfm3Speech, currentlyLoadedModel == model.name else {
            throw NSError(domain: "LLMBackend", code: -130, userInfo: [NSLocalizedDescriptionKey: "No LFM3 speech model is loaded"])
        }
        guard await DirectLlamaCppBackend.shared.supportsSpeech else {
            throw NSError(domain: "LLMBackend", code: -131, userInfo: [
                NSLocalizedDescriptionKey: String(format: AppSettings.shared.localized("voice_model_needs_projector"), model.name)
            ])
        }
        try await DirectLlamaCppBackend.shared.openVoice(systemPrompt: systemPrompt, thinkHeader: model.isLfm3Omni)
    }

    /// MoE GGUFs stream their experts from storage (CPU) unless the user turned flash streaming off for the model.
    static func flashStreamingEnabled(for model: AIModel, path: String, scope: String? = ModelSettingsScope.active) -> Bool {
        guard GGUFLayerLimits.isMoe(URL(fileURLWithPath: path)) else { return false }
        return UserDefaults.standard.object(forKey: flashStreamingKey(for: model, scope: scope)) as? Bool ?? true
    }

    static func flashStreamingKey(for model: AIModel, scope: String?) -> String {
        ModelSettingsScope.key("flash_streaming_\(model.id)", scope)
    }

    static func gpuLayersKey(for model: AIModel, scope: String?) -> String {
        ModelSettingsScope.key("gpu_layers_\(model.id)", scope)
    }

    /// What a load of [model] with the current settings would use; equal to loadedSignature when no reload is needed.
    func loadSignature(for model: AIModel) -> String {
        var parts = [settingsScope ?? "chat", model.name, String(clampedContextWindow(contextWindow, for: model))]
        if model.modelFormat == .litertlm {
            parts += [String(model.supportsVision && enableVision), String(model.supportsAudio && enableAudio)]
        } else if model.modelFormat == .gguf, let path = try? resolveModelGGUFPath(for: model) {
            let isCPU = selectedBackend.caseInsensitiveCompare("CPU") == .orderedSame
            let flash = Self.flashStreamingEnabled(for: model, path: path, scope: settingsScope)
            parts += [isCPU ? "cpu" : "gpu", String(flash), String(isCPU || flash ? 0 : storedGpuLayers(for: model)),
                      String(model.supportsVision && enableVision), String(model.isLfm3Speech && enableAudio),
                      model.isLfm3Speech ? String(describing: speechProjectorOnGpu) : ""]
        }
        return parts.joined(separator: "|")
    }

    /// The settings a feature's load starts from, so nothing carries over from AI Chat or another feature: the
    /// feature's own scope, default sampling (64, 0.95, 1.0; a feature may set its own after this), the GPU backend
    /// and no agent tools.
    func prepareFeatureLoad(scope: String) {
        settingsScope = scope
        topK = 64
        topP = 0.95
        temperature = 1.0
        selectedBackend = "GPU"
        enableAgentTools = false
        speechProjectorOnGpu = nil
    }

    /// Whether [model] must be (re)loaded to run with the current settings: another model, or the loaded one with
    /// different settings (another feature's GPU layers, backend, flash streaming, context, vision or audio).
    func needsLoad(_ model: AIModel) -> Bool {
        !isLoaded || currentlyLoadedModel != model.name || loadedSignature != loadSignature(for: model)
    }

    /// The saved GPU layer count for a GPU load, all layers by default. Not used under flash streaming, which reads the
    /// prompt on the GPU and decodes on the CPU.
    func storedGpuLayers(for model: AIModel) -> Int {
        let maxLayers = modelMaxGpuLayers(for: model)
        let key = Self.gpuLayersKey(for: model, scope: settingsScope)
        guard UserDefaults.standard.object(forKey: key) != nil else { return maxLayers }
        let stored = UserDefaults.standard.integer(forKey: key)
        if stored == 999, maxLayers != GGUFLayerLimits.unknown { return maxLayers }
        return max(0, stored)
    }

    // MARK: - LiteRT-LM load path

    private func resolveLiteRTModelPath(for model: AIModel) throws -> String {
        let folderURL = try SimplifiedFileManager.shared.getModelFolderURL(
            modelId: model.id, framework: model.inferenceFramework
        )
        // The required file name is derived from the download URL (e.g. "gemma-4-E2B-it.litertlm")
        guard let fileName = model.requiredFileNames.first else {
            throw NSError(domain: "LLMBackend", code: -120,
                userInfo: [NSLocalizedDescriptionKey: "No required file name for LiteRT model \(model.name)"])
        }
        let filePath = folderURL.appendingPathComponent(fileName).path
        guard FileManager.default.fileExists(atPath: filePath) else {
            throw NSError(domain: "LLMBackend", code: -121,
                userInfo: [NSLocalizedDescriptionKey: "LiteRT model file not found: \(filePath)"])
        }
        return filePath
    }

    /// The context size an imported .litertlm declares (LiteRT-LM reads it from the file), like a GGUF header's.
    #if canImport(LiteRTLM)
    /// What a downloaded or imported .litertlm says about itself (image and audio input, MTP drafter, context size).
    func liteRTFileInfo(for model: AIModel) -> LiteRTLMBackend.FileInfo? {
        guard model.modelFormat == .litertlm, let path = try? resolveLiteRTModelPath(for: model) else { return nil }
        return LiteRTLMBackend.fileInfo(path: path)
    }
    #endif

    func liteRTContextLength(for model: AIModel) -> Int? {
        #if canImport(LiteRTLM)
        guard model.modelFormat == .litertlm, let path = try? resolveLiteRTModelPath(for: model) else { return nil }
        return LiteRTLMBackend.maxContextTokens(path: path)
        #else
        return nil
        #endif
    }

    func unloadModel() {
        Task {
            await DirectLlamaCppBackend.shared.unload()
            #if canImport(LiteRTLM)
            await LiteRTLMBackend.shared.unload()
            #endif
            await MainActor.run {
                self.isLoaded = false
                self.currentlyLoadedModel = nil
                self.loadedContextWindow = nil
            }
        }
    }

    func generate(
        prompt: String,
        imageURL: URL? = nil,
        audioURL: URL? = nil,
        systemPrompt: String? = nil,
        maxTokensOverride: Int? = nil,
        stopSequences: [String] = [],
        enableAgentToolsOverride: Bool? = nil,
        liteRtHistory: [(isUser: Bool, text: String)] = [],
        onUpdate: @escaping (String, Int, Double) -> Void
    ) async throws {
        if currentlyLoadedModel == "Apple Foundation Model" {
            guard isLoaded else { throw CancellationError() }
            try await generateAppleFoundationResponse(
                prompt: prompt,
                systemPrompt: systemPrompt,
                temperature: Double(temperature),
                maxTokens: max(1, maxTokensOverride ?? maxTokens),
                onUpdate: onUpdate
            )
            return
        }

        // ── LiteRT-LM path ──────────────────────────────────────────────────
        #if canImport(LiteRTLM)
        if let model = loadedAIModel(), model.modelFormat == .litertlm {
            // A video: Gemma 4 / 3n take its frames as images (1 a second, as many as the context holds) and its
            // soundtrack as audio.
            var videoFrames: [URL] = []
            var videoSound: URL?
            var stillImage = enableVision ? imageURL : nil
            if let imageURL, enableVision, ChatVideoSampler.isVideo(imageURL), model.takesVideo {
                stillImage = nil
                let seconds = max(1, min(ChatVideoSampler.maxSeconds, (max(2048, clampedContextWindow(contextWindow, for: model)) - 1536) / 260))
                let frames = await ChatVideoSampler.frames(url: imageURL, fps: 1, seconds: seconds, maxSide: 768)
                videoFrames = ChatVideoSampler.jpegFiles(frames)
                if enableAudio, model.supportsAudio, !frames.isEmpty,
                   let pcm = await ChatVideoSampler.soundtrack16k(url: imageURL, seconds: Double(frames.count)) {
                    videoSound = ChatVideoSampler.wavFile(pcm)
                }
            }
            defer { (videoFrames + [videoSound].compactMap { $0 }).forEach { try? FileManager.default.removeItem(at: $0) } }
            // The frames go in as separate images: say they are one video's frames in order, or Gemma describes them
            // as images (llama.cpp's video template marks them itself). Same note as Android's ChatViewModel.
            let videoPrompt = videoFrames.isEmpty ? prompt
                : "The images are frames of one video, one per second from the start, in order.\n\n\(prompt)"
            try await LiteRTLMBackend.shared.generateStream(
                prompt: videoPrompt,
                imageURL: stillImage,
                extraImageURLs: videoFrames,
                audioURL: videoSound ?? (enableAudio ? audioURL : nil),
                systemPrompt: systemPrompt,
                temperature: temperature,
                topK: topK,
                topP: topP,
                useThinking: model.supportsThinking && enableThinking,
                enableAgentTools: (enableAgentToolsOverride ?? enableAgentTools) && model.name.contains("Gemma 4") && !model.name.contains("Translate") && model.modelFormat == .litertlm,
                // An imported .litertlm whose file says it thinks: LiteRT-LM's own thinking switch.
                nativeThinkingSwitch: model.source == "Custom" && model.supportsThinking ? enableThinking : nil,
                history: liteRtHistory,
                onUpdate: onUpdate
            )
            return
        }
        #endif
        // ────────────────────────────────────────────────────────────────────

        _ = audioURL

        let effectiveMaxTokens: Int = {
            if let override = maxTokensOverride { return max(1, override) }
            if let model = loadedAIModel() {
                let effectiveContext = clampedContextWindow(contextWindow, for: model)
                return min(max(1, maxTokens), effectiveContext)
            }
            return max(1, maxTokens)
        }()

        let loadedModel = loadedAIModel()
        let loadedModelName = currentlyLoadedModel ?? loadedModel?.name ?? "<nil>"
        let modelSupportsThinking = loadedModel?.supportsThinking == true
        let isHarmonyModel = Self.isHarmonyModelName(loadedModelName)
        let isMuseGlimmerModel = Self.isMuseGlimmerModelName(loadedModelName)
        let isGranite42Model = Self.isGranite42ModelName(loadedModelName)
        let isGemma4ThinkingModel = loadedModel?.modelFormat == .gguf && modelSupportsThinking
            && Self.isGemma4ThinkingGgufName(loadedModelName)
        let isInklingModel = loadedModel?.modelFormat == .gguf && InklingFormat.isInklingName(loadedModelName)
        let isMuseGlimmer15Model = MuseGlimmer15Format.isModelName(loadedModelName)
        let isMistral5Model = loadedModel?.modelFormat == .gguf && Mistral5Format.isModelName(loadedModelName)
        let useMuseGlimmerThinking = modelSupportsThinking && enableThinking
        let rawPrompt: String
        if isHarmonyModel && !prompt.hasPrefix("__RAW_PROMPT__") {
            rawPrompt = Self.buildHarmonyPrompt(prompt: prompt, systemPrompt: systemPrompt, thinkingEnabled: enableThinking)
        } else if isMuseGlimmer15Model && !prompt.hasPrefix("__RAW_PROMPT__") {
            rawPrompt = Self.buildMuseGlimmer15Prompt(prompt: prompt, systemPrompt: systemPrompt, thinkingEnabled: useMuseGlimmerThinking)
        } else if isMuseGlimmerModel && !prompt.hasPrefix("__RAW_PROMPT__") {
            rawPrompt = Self.buildMuseGlimmerPrompt(prompt: prompt, systemPrompt: systemPrompt, thinkingEnabled: useMuseGlimmerThinking)
        } else if isGranite42Model && !prompt.hasPrefix("__RAW_PROMPT__") {
            rawPrompt = Self.buildGranite42Prompt(prompt: prompt, systemPrompt: systemPrompt, thinkingEnabled: enableThinking)
        } else {
            rawPrompt = prompt
        }
        let effectiveSystemPrompt: String?
        if prompt.hasPrefix("__RAW_PROMPT__") {
            effectiveSystemPrompt = nil
        } else if isHarmonyModel || isMuseGlimmerModel || isGranite42Model {
            effectiveSystemPrompt = nil
        } else {
            effectiveSystemPrompt = systemPrompt
        }

        let isLfmModel = loadedModelName.contains("LFM2.5-8B-A1B") || loadedModelName.contains("LFM2.5-24B-A2B") || loadedModelName.contains("LFM-2.5 2.6B") || loadedModelName.contains("LFM-2.5 1.2B Thinking")
        let isLfm3Model = Self.isLfm3ModelName(loadedModelName)
        let isPhi4MiniModel = loadedModelName.lowercased().contains("phi-4") || loadedModelName.lowercased().contains("phi 4") || loadedModelName.lowercased().contains("phi4")
        var usePrompt: String
        do {
            let strippedPrompt: String
            if rawPrompt.hasPrefix("__RAW_PROMPT__\n") {
                strippedPrompt = String(rawPrompt.dropFirst("__RAW_PROMPT__\n".count))
            } else if rawPrompt.hasPrefix("__RAW_PROMPT__") {
                strippedPrompt = String(rawPrompt.dropFirst("__RAW_PROMPT__".count))
            } else {
                strippedPrompt = rawPrompt
            }

            if isLfm3Model {
                usePrompt = Self.buildLfm3Prompt(
                    prompt: strippedPrompt,
                    systemPrompt: effectiveSystemPrompt,
                    thinkingEnabled: modelSupportsThinking && enableThinking
                )
            } else if isLfmModel {
                if !strippedPrompt.contains("<|im_start|>") && !strippedPrompt.contains("[INST]") {
                    let sys = (effectiveSystemPrompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    if !sys.isEmpty {
                        usePrompt = "<|im_start|>system\n\(sys)\n<|im_end|>\n<|im_start|>user\n\(strippedPrompt)\n<|im_end|>\n<|im_start|>assistant\n<think>"
                    } else {
                        usePrompt = "<|im_start|>user\n\(strippedPrompt)\n<|im_end|>\n<|im_start|>assistant\n<think>"
                    }
                } else if !strippedPrompt.contains("<think>") {
                    // Official LFM2.5 generation prompt is exactly "<|im_start|>assistant\n<think>".
                    usePrompt = strippedPrompt + (strippedPrompt.hasSuffix("\n") ? "<think>" : "\n<think>")
                } else {
                    usePrompt = strippedPrompt
                }
            } else if isPhi4MiniModel {
                if !strippedPrompt.contains("<|user|>") && !strippedPrompt.contains("<|system|>") && !strippedPrompt.contains("[INST]") {
                    let sys = (effectiveSystemPrompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    if !sys.isEmpty {
                        usePrompt = "<|system|>\n\(sys)<|end|>\n<|user|>\n\(strippedPrompt)<|end|>\n<|assistant|>\n"
                    } else {
                        usePrompt = "<|user|>\n\(strippedPrompt)<|end|>\n<|assistant|>\n"
                    }
                } else {
                    usePrompt = strippedPrompt
                }
            } else if isHarmonyModel && strippedPrompt.contains("<|start|>") && !strippedPrompt.contains("<|begin_of_text|>") {
                usePrompt = "<|begin_of_text|>" + strippedPrompt
            } else if isMuseGlimmer15Model {
                // Already in the model's format, from the branch above or from a screen's prompt builder.
                usePrompt = strippedPrompt.hasPrefix("<|start|>system") ? strippedPrompt : Self.buildMuseGlimmer15Prompt(
                    prompt: strippedPrompt, systemPrompt: effectiveSystemPrompt, thinkingEnabled: useMuseGlimmerThinking
                )
            } else if isMuseGlimmerModel {
                if strippedPrompt.contains("<|start|>") && strippedPrompt.contains("<|begin_of_text|>") {
                    usePrompt = strippedPrompt
                } else {
                    usePrompt = Self.buildMuseGlimmerPrompt(
                        prompt: strippedPrompt,
                        systemPrompt: effectiveSystemPrompt,
                        thinkingEnabled: useMuseGlimmerThinking,
                        includeRawPrefix: false
                    )
                }
            } else if isGranite42Model {
                if !strippedPrompt.contains("<|im_start|>") {
                    let sys = (effectiveSystemPrompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let thinkTag = enableThinking ? "<think>\n" : "<think></think>"
                    if !sys.isEmpty {
                        usePrompt = "<|im_start|>system\n\(sys)\n<|im_end|>\n<|im_start|>user\n\(strippedPrompt)\n<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                    } else {
                        usePrompt = "<|im_start|>user\n\(strippedPrompt)\n<|im_end|>\n<|im_start|>assistant\n\(thinkTag)"
                    }
                } else {
                    usePrompt = strippedPrompt
                }
            } else if isGemma4ThinkingModel && strippedPrompt.contains("<|turn>") {
                usePrompt = Self.applyGemma4ThinkingSwitch(strippedPrompt, thinkingEnabled: enableThinking)
            } else if isGemma4ThinkingModel && !prompt.hasPrefix("__RAW_PROMPT__") {
                usePrompt = Self.buildGemma4Prompt(
                    prompt: strippedPrompt, systemPrompt: effectiveSystemPrompt, thinkingEnabled: enableThinking
                )
            } else if isInklingModel {
                usePrompt = strippedPrompt.contains(InklingFormat.user)
                    ? InklingFormat.applyingEffort(strippedPrompt, thinkingEnabled: modelSupportsThinking && enableThinking)
                    : InklingFormat.buildPrompt(
                        prompt: strippedPrompt, systemPrompt: effectiveSystemPrompt,
                        thinkingEnabled: modelSupportsThinking && enableThinking
                    )
            } else if isMistral5Model {
                let thinking = modelSupportsThinking && enableThinking
                usePrompt = prompt.hasPrefix("__RAW_PROMPT__")
                    ? Mistral5Format.applyingSettings(strippedPrompt, thinkingEnabled: thinking)
                    : Mistral5Format.applyingSettings(
                        Mistral5Format.conversation(system: effectiveSystemPrompt, history: [], current: strippedPrompt),
                        thinkingEnabled: thinking
                    )
            } else {
                usePrompt = strippedPrompt
            }
        }

        // DirectLlamaCppBackend feeds text verbatim, so non-raw prompts that no
        // family-specific branch above formatted still need the GGUF's chat template.
        // Without it the model treats the prompt as a document and just continues it.
        let handledByFamilyTemplate = isLfmModel || isLfm3Model || isPhi4MiniModel || isHarmonyModel || isMuseGlimmerModel || isGranite42Model || isGemma4ThinkingModel || isInklingModel || isMistral5Model
        if let model = loadedModel, model.modelFormat == .gguf,
           !prompt.hasPrefix("__RAW_PROMPT__"), !handledByFamilyTemplate,
           let templated = await DirectLlamaCppBackend.shared.applyChatTemplate(
               systemPrompt: effectiveSystemPrompt, userPrompt: usePrompt
           ) {
            usePrompt = templated
        }

        if let model = loadedModel, model.modelFormat == .gguf {
            var imageData: Data?
            if let imageURL, enableVision, model.supportsVision {
                guard let projector = resolveVisionProjectorPath(for: model) else {
                    throw NSError(domain: "LLMBackend", code: -111, userInfo: [
                        NSLocalizedDescriptionKey: "The vision projector is not downloaded"
                    ])
                }
                let path = try resolveModelGGUFPath(for: model)
                let isCPU = selectedBackend.caseInsensitiveCompare("CPU") == .orderedSame
                let flash = Self.flashStreamingEnabled(for: model, path: path, scope: settingsScope)
                try await DirectLlamaCppBackend.shared.load(
                    path: path, projector: projector,
                    contextSize: clampedContextWindow(contextWindow, for: model),
                    gpuLayers: isCPU || flash ? 0 : storedGpuLayers(for: model),
                    flashStreaming: flash, gpuPrefill: !isCPU,
                    projectorOnGpu: model.isLfm3Speech ? speechProjectorOnGpu : nil
                )
                if ChatVideoSampler.isVideo(imageURL) {
                    // A video: up to 20 s at 2 frames a second (as many as the context holds, about 110 tokens a
                    // frame) in llama.cpp's video file; LFM3 Omni also hears the soundtrack.
                    let seconds = max(2, min(ChatVideoSampler.maxSeconds, (max(2048, clampedContextWindow(contextWindow, for: model)) - 1536) / 220))
                    let frames = await ChatVideoSampler.frames(url: imageURL, fps: 2, seconds: seconds, maxSide: 512)
                    // The soundtrack only with the chat's audio switch on, as for Gemma on LiteRT-LM.
                    let sound = enableAudio && model.isLfm3Omni && !frames.isEmpty
                        ? await ChatVideoSampler.soundtrack16k(url: imageURL, seconds: Double(frames.count) / 2) : nil
                    guard let video = ChatVideoSampler.rawVideo(frames: frames, fps: 2, audio: sound) else {
                        throw NSError(domain: "LLMBackend", code: -112, userInfo: [NSLocalizedDescriptionKey: "Could not read the video"])
                    }
                    imageData = video
                } else {
                #if canImport(UIKit)
                // Keep vision input at 448 pixels. Sending the full-resolution photo makes
                // llama.cpp split tall images into many costly 512px vision slices.
                if let thumbnail = downsampledUIImage(from: imageURL),
                   let encoded = thumbnail.jpegData(compressionQuality: 0.95) {
                    imageData = encoded
                } else {
                    imageData = try Data(contentsOf: imageURL)
                }
                #else
                imageData = try Data(contentsOf: imageURL)
                #endif
                }
            }
            // LFM3 Audio / Omni hear the recording through their projector: a 16 kHz WAV after the image, as the
            // card's "spoken question about an image".
            var audioData: Data?
            if let audioURL, enableAudio, model.isLfm3Speech {
                guard resolveVisionProjectorPath(for: model) != nil else {
                    throw NSError(domain: "LLMBackend", code: -131, userInfo: [
                        NSLocalizedDescriptionKey: String(format: AppSettings.shared.localized("voice_model_needs_projector"), model.name)
                    ])
                }
                if let wav = prepareGemmaAudioInput(from: audioURL, destinationDirectory: FileManager.default.temporaryDirectory,
                                                    filePrefix: "chat_audio") {
                    audioData = try Data(contentsOf: wav)
                    try? FileManager.default.removeItem(at: wav)
                }
            }
            let mediaCount = (imageData != nil ? 1 : 0) + (audioData != nil ? 1 : 0)
            if mediaCount > 0, isLfm3Model {
                usePrompt = Self.insertingLfm3ImageMarker(
                    String(repeating: DirectLlamaCppBackend.mediaMarker, count: mediaCount), into: usePrompt)
            }
            if imageData != nil, isInklingModel, !usePrompt.contains(DirectLlamaCppBackend.mediaMarker) {
                usePrompt = InklingFormat.insertingImageMarker(DirectLlamaCppBackend.mediaMarker, into: usePrompt)
            }
            if imageData != nil, isMistral5Model, !usePrompt.contains(DirectLlamaCppBackend.mediaMarker) {
                usePrompt = Mistral5Format.insertingImageMarker(DirectLlamaCppBackend.mediaMarker, into: usePrompt)
            }

            let effectiveStops = stopSequences.isEmpty && isPhi4MiniModel
                ? ["<|end|>", "<|user|>", "<|system|>"]
                : stopSequences.isEmpty && isMuseGlimmerModel ? ["<|eot|>"]
                : stopSequences.isEmpty && isGranite42Model
                    ? ["<|im_end|>", "<|im_start|>user", "<|im_start|>system"]
                    : stopSequences
            let stream = await DirectLlamaCppBackend.shared.stream(
                prompt: usePrompt, imageData: imageData, audioData: audioData,
                maxTokens: effectiveMaxTokens, temperature: temperature,
                topK: topK, topP: topP, stopSequences: effectiveStops,
                renderSpecialTokens: isInklingModel || isMistral5Model
            )
            // When the prompt pre-fills an open <think> (LFM, Granite 4.2), the model's output
            // never contains it. Re-add it so the UI can tell reasoning from the answer even if
            // generation stops before </think>.
            let promptOpensThink = usePrompt.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("<think>")
            let showsGemma4Thinking = isGemma4ThinkingModel && enableThinking
            for try await update in stream {
                try Task.checkCancellation()
                let rawText = promptOpensThink && !update.text.contains("<think>")
                    ? "<think>\n" + update.text : update.text
                let gemmaText = showsGemma4Thinking
                    ? Self.normalizeGemma4ThinkingOutput(rawText)
                    : (loadedModelName.range(of: "gemma 4", options: .caseInsensitive) != nil ||
                       loadedModelName.range(of: "gemma-4", options: .caseInsensitive) != nil)
                    ? Self.cleanGemma4Output(rawText) : rawText
                let museText = isMuseGlimmerModel
                    ? Self.normalizeMuseGlimmerOutput(gemmaText, thinkingEnabled: enableThinking)
                    : gemmaText
                let display = isInklingModel
                    ? InklingFormat.normalizeOutput(
                        update.text,
                        open: Self.thinkingSentinelOpen, close: Self.thinkingSentinelClose)
                    : isMistral5Model
                    ? Mistral5Format.normalizeOutput(
                        update.text,
                        open: Self.thinkingSentinelOpen, close: Self.thinkingSentinelClose)
                    : isHarmonyModel ? Self.normalizeHarmonyOutput(museText).0 : museText
                onUpdate(display, update.completionTokens, update.tokensPerSecond)
            }
            return
        }

        throw NSError(domain: "LLMBackend", code: -122, userInfo: [
            NSLocalizedDescriptionKey: "Unsupported language model format"
        ])
    }
}

/// Inkling 2 (Thinking Machines) chat format, written like the GGUF's chat template (llama.cpp's built-in template
/// list has no Inkling format). Every message is a block closed by <|end_message|>; thinking is set by a system block,
/// "Thinking effort level: <0..0.99>", before the first non-system message; there is no generation prompt (the model
/// opens its own <|message_model|> block). The model writes <|content_thinking|> and <|content_text|> blocks.
/// Models whose chat template takes a thinking level (mirrors Android's ThinkingLevels). The first level is the lowest
/// choice, None, replaces the thinking switch: thinking off for models that can stop thinking; for Inkling 2, which
/// has no off, its lowest level ("none", effort 0), which still thinks, and that thought is shown. Mistral 5 Nano has
/// no off either, so its choices start with Low instead of None.
///  - Inkling 2: "Thinking effort level: <0..0.99>" (InklingFormat.effortLevels, InklingFormat.savedEffort).
///  - Muse Glimmer: "Reasoning strength: low / medium / high / xhigh" (template default high).
///  - GPT-OSS: "Reasoning: low / medium / high" in the Harmony system header (template default medium).
///  - Granite 4.2: low effort appends "{reasoning effort: low}" to the last user message; otherwise normal (high).
///  - Muse Glimmer 1.5: the same words as Muse Glimmer, written as numbers (template default xhigh; MuseGlimmer15Format).
///  - Mistral 5 Nano: "reasoning_effort": low / high / max (template default high; Mistral5Format).
/// Effort values other than Inkling's are codes 1...4 (low, medium, high, xhigh).
enum ThinkingLevels {
    struct Level { let labelKey: String; let effort: Double }
    enum Family: String { case inkling, muse, muse15 = "muse_1_5", mistral5 = "mistral_5", gptOss = "gpt_oss", granite }

    static let low = 1.0, medium = 2.0, high = 3.0, xhigh = 4.0

    static func family(_ name: String?) -> Family? {
        guard let lower = name?.lowercased(), !lower.contains("vision projector") else { return nil }
        if InklingFormat.isInklingName(lower) { return .inkling }
        if Mistral5Format.isModelName(lower) { return .mistral5 }
        if MuseGlimmer15Format.isModelName(lower) { return .muse15 }
        if lower.contains("muse glimmer") || lower.contains("muse-glimmer") { return .muse }
        if lower.contains("gpt-oss") || lower.contains("gpt_oss") { return .gptOss }
        if lower.contains("granite 4.2") || lower.contains("granite-4.2") { return .granite }
        return nil
    }

    static func levels(_ family: Family) -> [Level] {
        let none = Level(labelKey: "thinking_level_none", effort: 0)
        switch family {
        case .inkling:
            let keys = ["thinking_level_none", "thinking_level_minimal", "thinking_level_low",
                        "thinking_level_medium", "thinking_level_high", "thinking_level_max"]
            return zip(keys, InklingFormat.effortLevels).map { Level(labelKey: $0, effort: $1) }
        case .mistral5:
            return [Level(labelKey: "thinking_level_low", effort: low), Level(labelKey: "thinking_level_high", effort: high),
                    Level(labelKey: "thinking_level_max", effort: xhigh)]
        case .muse, .muse15:
            return [none, Level(labelKey: "thinking_level_low", effort: low), Level(labelKey: "thinking_level_medium", effort: medium),
                    Level(labelKey: "thinking_level_high", effort: high), Level(labelKey: "thinking_level_max", effort: xhigh)]
        case .gptOss:
            return [none, Level(labelKey: "thinking_level_low", effort: low), Level(labelKey: "thinking_level_medium", effort: medium),
                    Level(labelKey: "thinking_level_high", effort: high)]
        case .granite:
            return [none, Level(labelKey: "thinking_level_low", effort: low), Level(labelKey: "thinking_level_high", effort: high)]
        }
    }

    static func defaultEffort(_ family: Family) -> Double {
        switch family {
        case .inkling: return 0.7
        case .muse, .granite, .mistral5: return high
        case .muse15: return xhigh
        case .gptOss: return medium
        }
    }

    /// The level chosen in the settings while thinking is on, or the model's default.
    static func savedEffort(_ family: Family, scope: String? = ModelSettingsScope.active) -> Double {
        if family == .inkling { return InklingFormat.savedEffort(scope: scope) }
        let saved = UserDefaults.standard.object(forKey: ModelSettingsScope.key("thinking_effort_\(family.rawValue)", scope)) as? Double
        guard let saved, levels(family).dropFirst().contains(where: { abs($0.effort - saved) < 0.001 }) else {
            return defaultEffort(family)
        }
        return saved
    }

    static func setSavedEffort(_ family: Family, _ effort: Double, scope: String? = ModelSettingsScope.active) {
        if family == .inkling { InklingFormat.setSavedEffort(effort, scope: scope); return }
        UserDefaults.standard.set(effort, forKey: ModelSettingsScope.key("thinking_effort_\(family.rawValue)", scope))
    }

    /// The words the Muse Glimmer and GPT-OSS templates use for an effort code.
    static func word(_ effort: Double) -> String {
        effort <= low ? "low" : effort <= medium ? "medium" : effort <= high ? "high" : "xhigh"
    }

    /// Muse Glimmer's "Reasoning strength" value.
    static var museStrength: String { word(savedEffort(.muse)) }

    /// Granite 4.2's last user message: "{reasoning effort: low}" appended at the low level, as its template does.
    static func graniteUser(_ text: String, thinkingEnabled: Bool) -> String {
        thinkingEnabled && savedEffort(.granite) <= low ? text + "\n\n{reasoning effort: low}" : text
    }

    /// GPT-OSS's Harmony system header with its reasoning level (low when thinking is off), as the model's template
    /// writes it; the app's own system prompt then goes in a developer message.
    static func harmonySystemHeader(thinkingEnabled: Bool) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd"
        let level = thinkingEnabled ? min(savedEffort(.gptOss), high) : low
        return "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n" +
            "Knowledge cutoff: 2024-06\nCurrent date: \(formatter.string(from: Date()))\n\n" +
            "Reasoning: \(word(level))\n\n" +
            "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
    }

    /// An app system prompt as the Harmony developer message.
    static func harmonyDeveloper(_ instructions: String) -> String {
        "<|start|>developer<|message|># Instructions\n\n\(instructions)<|end|>"
    }
}

/// Muse Glimmer 1.5's system turn, written like the GGUF's chat template: Meta's fixed opening, the date, the app's
/// system text, "Reasoning strength" as a number and the list of recipients (mirrors Android's MuseGlimmer15Format).
/// Turns and replies are as in Muse Glimmer 30B. The template also names a "commentary" recipient for updates between
/// tool calls; the app makes none, so it is left out. llama.cpp adds the start token.
enum MuseGlimmer15Format {
    nonisolated static func isModelName(_ name: String?) -> Bool {
        guard let lower = name?.lowercased(), !lower.contains("vision projector") else { return false }
        return lower.contains("muse glimmer 1.5") || lower.contains("muse-glimmer-1.5")
    }

    /// The template's numbers for low, medium, high and xhigh (its default).
    static func strength(_ effort: Double) -> Int {
        effort <= ThinkingLevels.low ? 8 : effort <= ThinkingLevels.medium ? 32 : effort <= ThinkingLevels.high ? 256 : 512
    }

    /// The template breaks "<|" in message text, so typed text can't be read as one of the model's own tokens.
    static func escape(_ text: String) -> String { text.replacingOccurrences(of: "<|", with: "< |") }

    static func systemTurn(_ system: String?, thinkingEnabled: Bool) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd"
        var parts = [
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28.",
            "Current date: \(formatter.string(from: Date())).",
        ]
        let systemText = system?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !systemText.isEmpty { parts.append(escape(systemText)) }
        parts.append("Reasoning strength: \(strength(thinkingEnabled ? ThinkingLevels.savedEffort(.muse15) : ThinkingLevels.low)).")
        parts.append("Use the appropriate recipient for each message:\n\n"
            + (thinkingEnabled ? "- \"self\": private reasoning and tool planning.\n" : "")
            + "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
            + "waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
            + "# Valid recipients: " + (thinkingEnabled ? "\"self\", " : "") + "\"user\".")
        return "<|start|>system<|message|>" + parts.joined(separator: "\n\n") + "<|eot|>"
    }
}

/// Mistral 5 Nano (NemoChonk) chat format, written like the GGUF's chat template (mirrors Android's Mistral5Format).
/// System text goes in [SYSTEM_PROMPT]; the thinking level goes in [MODEL_SETTINGS] before the first user turn. The model
/// writes its reasoning as [THINK]...[/THINK] before the answer. It has no thinking-off, only levels: with thinking off
/// the lowest one is asked for, and that thought is shown.
enum Mistral5Format {
    nonisolated static func isModelName(_ name: String?) -> Bool {
        guard let lower = name?.lowercased(), !lower.contains("vision projector") else { return false }
        return lower.contains("mistral 5 nano") || lower.contains("mistral-5-nano") || lower.contains("nemochonk")
    }

    /// The template's words: low, high (its default) and max.
    static func effortWord(thinkingEnabled: Bool) -> String {
        guard thinkingEnabled else { return "low" }
        let effort = ThinkingLevels.savedEffort(.mistral5)
        return effort <= ThinkingLevels.low ? "low" : effort <= ThinkingLevels.high ? "high" : "max"
    }

    /// A conversation without the settings block, which `applyingSettings` adds from the current level. An earlier
    /// reply comes without its thinking.
    static func conversation(system: String?, history: [(isUser: Bool, text: String)], current: String) -> String {
        let systemText = system?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var result = systemText.isEmpty ? "" : "[SYSTEM_PROMPT]\(systemText)[/SYSTEM_PROMPT]"
        for turn in history {
            let content = turn.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { continue }
            result += turn.isUser ? "[INST]\(content)[/INST]" : "\(content)</s>"
        }
        return result + "[INST]\(current.trimmingCharacters(in: .whitespacesAndNewlines))[/INST]"
    }

    /// Adds the settings block before the first user turn when a prompt has none there.
    static func applyingSettings(_ prompt: String, thinkingEnabled: Bool) -> String {
        guard let firstTurn = prompt.range(of: "[INST]"),
              !prompt[..<firstTurn.lowerBound].hasSuffix("[/MODEL_SETTINGS]") else { return prompt }
        var result = prompt
        result.insert(contentsOf: "[MODEL_SETTINGS]{\"reasoning_effort\": \"\(effortWord(thinkingEnabled: thinkingEnabled))\"}[/MODEL_SETTINGS]",
                      at: firstTurn.lowerBound)
        return result
    }

    /// An image comes first in the newest user turn, directly before the text.
    static func insertingImageMarker(_ marker: String, into prompt: String) -> String {
        guard let range = prompt.range(of: "[INST]", options: .backwards) else { return prompt }
        var result = prompt
        result.insert(contentsOf: marker, at: range.upperBound)
        return result
    }

    /// Cumulative output as the app's text: the thinking block between the sentinels, then the answer.
    static func normalizeOutput(_ raw: String, open: String, close: String) -> String {
        guard let start = raw.range(of: "[THINK]") else { return raw }
        let rest = raw[start.upperBound...]
        guard let end = rest.range(of: "[/THINK]") else {
            let thought = rest.trimmingCharacters(in: .whitespacesAndNewlines)
            return thought.isEmpty ? "" : open + thought
        }
        let thought = rest[..<end.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
        let answer = String(rest[end.upperBound...])
        return thought.isEmpty ? answer : open + thought + close + answer
    }
}

/// Aion 1.0 Instruct as a GGUF: the file's own chat template, the same text as the `aion` template in llmhub-aion.patch.
/// The screens that send earlier turns build it here; single prompts get it from llama.cpp (applyChatTemplate).
enum AionFormat {
    static func isGguf(_ model: AIModel?) -> Bool {
        guard let model, model.modelFormat == .gguf else { return false }
        return model.name.range(of: #"\baion"#, options: [.regularExpression, .caseInsensitive]) != nil
    }

    /// The system turn always has the model's identity and the date, then the app's own text. No newline after a marker.
    static func conversation(system: String?, history: [(isUser: Bool, text: String)], current: String, today: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd"
        var result = "<|system|>You are Aion Instruct, a large language model trained by Microsoft.\nKnowledge cutoff: 2025-12"
            + "\nCurrent date: \(formatter.string(from: today))"
        let systemText = system?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !systemText.isEmpty { result += "\n\n\(systemText)" }
        result += "<|end|>"
        for turn in history {
            let content = turn.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { continue }
            result += "<|\(turn.isUser ? "user" : "assistant")|>\(content)<|end|>"
        }
        return result + "<|user|>\(current.trimmingCharacters(in: .whitespacesAndNewlines))<|end|><|assistant|>"
    }
}

enum InklingFormat {
    static let model = "<|message_model|>"
    static let user = "<|message_user|>"
    static let system = "<|message_system|>"
    static let think = "<|content_thinking|>"
    static let text = "<|content_text|>"
    static let end = "<|end_message|>"
    static let endSampling = "<|content_model_end_sampling|>"

    nonisolated static func isInklingName(_ name: String?) -> Bool {
        guard let lower = name?.lowercased() else { return false }
        return lower.contains("inkling") && !lower.contains("vision projector")
    }

    /// The template's levels: none, minimal, low, medium, high (its default) and max (also "xhigh").
    static let effortLevels: [Double] = [0, 0.1, 0.2, 0.7, 0.9, 0.99]
    static let effortKey = "inkling_thinking_effort"

    /// The thinking level chosen in the settings while thinking is on (high until one is chosen).
    static func savedEffort(scope: String? = ModelSettingsScope.active) -> Double {
        (UserDefaults.standard.object(forKey: ModelSettingsScope.key(effortKey, scope)) as? Double)
            .map { min(max($0, 0), 0.99) } ?? 0.7 // medium by default
    }

    static func setSavedEffort(_ effort: Double, scope: String? = ModelSettingsScope.active) {
        UserDefaults.standard.set(effort, forKey: ModelSettingsScope.key(effortKey, scope))
    }

    /// The saved level with thinking on, 0 ("none") with it off, written as the template writes it.
    static func effortBlock(thinkingEnabled: Bool) -> String {
        let level = thinkingEnabled ? savedEffort() : 0
        return system + text + "Thinking effort level: " + (level == 0 ? "0" : "\(level)") + end
    }

    static func systemBlock(_ content: String) -> String { system + text + content + end }
    static func userBlock(_ content: String) -> String { user + text + content + end }
    /// An earlier reply's answer (its thinking is not fed back).
    static func modelBlock(_ answer: String) -> String { model + text + answer + end + endSampling }

    /// A prompt for one user turn with an optional system prompt.
    static func buildPrompt(prompt: String, systemPrompt: String?, thinkingEnabled: Bool) -> String {
        let systemText = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return (systemText.isEmpty ? "" : systemBlock(systemText))
            + effortBlock(thinkingEnabled: thinkingEnabled)
            + userBlock(prompt.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// A conversation without the thinking block, which `applyingEffort` adds from the current setting.
    static func conversation(system: String?, history: [(isUser: Bool, text: String)], current: String) -> String {
        let systemText = system?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var result = systemText.isEmpty ? "" : systemBlock(systemText)
        for turn in history {
            let content = turn.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { continue }
            result += turn.isUser ? userBlock(content) : modelBlock(content)
        }
        return result + userBlock(current.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// Adds the thinking block before the first non-system block when a prompt has none.
    static func applyingEffort(_ prompt: String, thinkingEnabled: Bool) -> String {
        guard !prompt.contains("Thinking effort level:") else { return prompt }
        let firstTurn = [user, model].compactMap { prompt.range(of: $0) }.min(by: { $0.lowerBound < $1.lowerBound })
        guard let firstTurn else { return prompt + effortBlock(thinkingEnabled: thinkingEnabled) }
        var result = prompt
        result.insert(contentsOf: effortBlock(thinkingEnabled: thinkingEnabled), at: firstTurn.lowerBound)
        return result
    }

    /// An image is its own user block (mtmd opens the image block), placed before the newest user text.
    static func insertingImageMarker(_ marker: String, into prompt: String) -> String {
        let block = user + marker + end
        guard let range = prompt.range(of: user + text, options: .backwards) else { return prompt + block }
        var result = prompt
        result.insert(contentsOf: block, at: range.lowerBound)
        return result
    }

    /// Cumulative output as the app's text: thinking blocks between the sentinels, and the text blocks as the answer.
    /// Thinking is shown at every effort level: at effort 0 ("thinking off") the model still writes a short thought,
    /// and it is shown rather than hidden.
    static func normalizeOutput(_ raw: String, open: String, close: String) -> String {
        var answer = ""
        var thought = ""
        var thinkingOpen = false
        var rest = Substring(raw.replacingOccurrences(of: endSampling, with: ""))
        while !rest.isEmpty {
            let body = rest.drop(while: { $0.isWhitespace })
            var blockBody = body
            if blockBody.hasPrefix(model) { blockBody = blockBody.dropFirst(model.count) }
            let isThought: Bool
            if blockBody.hasPrefix(think) {
                isThought = true
                blockBody = blockBody.dropFirst(think.count)
            } else if blockBody.hasPrefix(text) {
                isThought = false
                blockBody = blockBody.dropFirst(text.count)
            } else if blockBody.isEmpty || (blockBody.hasPrefix("<|") && !blockBody.contains("|>")) {
                break // A block token may still be arriving.
            } else {
                isThought = false // Text written without a block, or a tool call: passed on as it is.
            }
            let closeRange = [end, model].compactMap { blockBody.range(of: $0) }.min(by: { $0.lowerBound < $1.lowerBound })
            var content = closeRange.map { String(blockBody[..<$0.lowerBound]) } ?? String(blockBody)
            if closeRange == nil, let partial = content.range(of: "<|", options: .backwards),
               !content[partial.lowerBound...].contains("|>") {
                content = String(content[..<partial.lowerBound])
            }
            if isThought {
                thought += content
                thinkingOpen = closeRange == nil
            } else {
                answer += content
            }
            guard let closeRange else { break }
            rest = blockBody[closeRange.lowerBound...]
            if rest.hasPrefix(end) { rest = rest.dropFirst(end.count) }
        }
        let visibleThought = thought.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !visibleThought.isEmpty else { return answer }
        return open + visibleThought + (thinkingOpen ? "" : close + answer)
    }
}

/// Model file lookups that touch only the file system (no backend state), so they can run off the main thread.
enum ModelFileLookup {
    static func legacyModelDirectory(for model: AIModel) -> URL? {
        guard let documentsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        return documentsDir.appendingPathComponent("models").appendingPathComponent(model.id)
    }

    private static func hasAllRequiredFiles(in directory: URL, for model: AIModel) -> Bool {
        guard !model.requiredFileNames.isEmpty else { return false }
        return model.requiredFileNames.allSatisfy { fileName in
            FileManager.default.fileExists(atPath: directory.appendingPathComponent(fileName).path)
        }
    }

    private static func installedModelDirectory(for model: AIModel) -> URL? {
        SimplifiedFileManager.shared.existingModelFolderURL(modelId: model.id, framework: model.inferenceFramework)
    }

    static func isModelAvailableLocally(_ model: AIModel) -> Bool {
        if model.modelFormat == .gguf {
            return (try? resolveModelGGUFPath(for: model)) != nil
        }

        if model.source == "Custom", FileManager.default.fileExists(atPath: model.url) {
            return true
        }

        if let runAnywhereDir = installedModelDirectory(for: model),
           FileManager.default.fileExists(atPath: runAnywhereDir.path),
           hasAllRequiredFiles(in: runAnywhereDir, for: model) {
            return true
        }

        if let legacyDir = legacyModelDirectory(for: model),
           FileManager.default.fileExists(atPath: legacyDir.path),
           hasAllRequiredFiles(in: legacyDir, for: model) {
            return true
        }

        return false
    }

    private static func filename(from url: URL) -> String {
        AIModel.localFileName(forRemoteName:
            URLComponents(url: url, resolvingAgainstBaseURL: false)?.path.split(separator: "/").last.map(String.init) ?? url.lastPathComponent)
    }

    static func listGGUFFiles(in directory: URL) -> [URL] {
        guard let contents = try? FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        return contents
            .filter { $0.pathExtension.lowercased() == "gguf" }
            .sorted { $0.lastPathComponent.lowercased() < $1.lastPathComponent.lowercased() }
    }

    static func ggufFileURL(for model: AIModel) -> URL? {
        guard model.modelFormat == .gguf,
              let path = try? resolveModelGGUFPath(for: model) else { return nil }
        return URL(fileURLWithPath: path)
    }

    static func modelMaxGpuLayers(for model: AIModel) -> Int {
        guard model.modelFormat == .gguf,
              let url = ggufFileURL(for: model),
              let limit = GGUFLayerLimits.read(from: url) else {
            return GGUFLayerLimits.unknown
        }
        return limit
    }

    static func resolveModelGGUFPath(for model: AIModel) throws -> String {
        // 1. Direct path check if model.url is a local file path
        if !model.url.hasPrefix("http://") && !model.url.hasPrefix("https://") {
            let directUrl = URL(fileURLWithPath: model.url)
            if FileManager.default.fileExists(atPath: directUrl.path) {
                if !directUrl.lastPathComponent.lowercased().contains("mmproj") && !directUrl.lastPathComponent.lowercased().contains("projector") {
                    return directUrl.path
                }
                let directory = directUrl.deletingLastPathComponent()
                if let mainModel = listGGUFFiles(in: directory).first(where: {
                    let name = $0.lastPathComponent.lowercased()
                    return !name.contains("mmproj") && !name.contains("projector")
                }) {
                    return mainModel.path
                }
            }
        }

        // 2. Candidate folders for imported/custom or standard models
        var candidateDirs: [URL] = []
        if let dir = SimplifiedFileManager.shared.existingModelFolderURL(modelId: model.id, framework: .llamaCpp) {
            candidateDirs.append(dir)
        }
        if let dir = SimplifiedFileManager.shared.existingModelFolderURL(modelId: model.id, framework: model.inferenceFramework) {
            if !candidateDirs.contains(dir) { candidateDirs.append(dir) }
        }
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            candidateDirs.append(docs.appendingPathComponent("ImportedModels/\(model.id)", isDirectory: true))
            candidateDirs.append(docs.appendingPathComponent("ImportedModels", isDirectory: true))
            candidateDirs.append(docs.appendingPathComponent("models/\(model.id)", isDirectory: true))
        }
        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            candidateDirs.append(appSupport.appendingPathComponent("Models", isDirectory: true))
            candidateDirs.append(ModelStorage.root)
        }

        // Search candidate dirs for exact matching filename first
        let targetFilename: String? = {
            if !model.url.hasPrefix("http://") && !model.url.hasPrefix("https://") {
                return URL(fileURLWithPath: model.url).lastPathComponent.lowercased()
            } else if let u = URL(string: model.url) {
                return filename(from: u).lowercased()
            }
            return nil
        }()

        if let targetFilename = targetFilename, !targetFilename.contains("mmproj") {
            for dir in candidateDirs {
                let candidateFile = dir.appendingPathComponent(targetFilename)
                if FileManager.default.fileExists(atPath: candidateFile.path) {
                    return candidateFile.path
                }
            }
        }

        // Search candidate dirs for any valid non-projector GGUF file
        for dir in candidateDirs {
            let files = listGGUFFiles(in: dir)
            if let targetFilename = targetFilename,
               let exact = files.first(where: { $0.lastPathComponent.lowercased() == targetFilename }) {
                return exact.path
            }
            if let quantTag = quantizationTag(from: model.name),
               let quantMatched = files.first(where: {
                   let lower = $0.lastPathComponent.lowercased()
                   return !lower.contains("mmproj") && !lower.contains("projector") && lower.contains(quantTag)
               }) {
                return quantMatched.path
            }
            if let preferred = files.first(where: {
                let lower = $0.lastPathComponent.lowercased()
                return !lower.contains("mmproj") && !lower.contains("projector")
            }) {
                return preferred.path
            }
        }

        throw NSError(domain: "LLMBackend", code: -101, userInfo: [NSLocalizedDescriptionKey: "Main GGUF file not found for model \(model.name)"])
    }

    private static func quantizationTag(from modelName: String) -> String? {
        guard let leftParen = modelName.lastIndex(of: "("),
              let rightParen = modelName.lastIndex(of: ")"),
              leftParen < rightParen else {
            return nil
        }
        let tag = modelName[modelName.index(after: leftParen)..<rightParen]
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return tag.isEmpty ? nil : tag
    }

    private static func familyStem(from modelName: String) -> String {
        modelName
            .replacingOccurrences(of: "\\s*\\([^)]*\\)\\s*$", with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
    }

    static func resolveVisionProjectorPath(for model: AIModel) -> String? {
        // Custom imported models store the vision projector path in additionalFiles.
        if model.source == "Custom" {
            let mmprojPath = model.additionalFiles.first {
                let lower = $0.lowercased()
                return lower.contains("mmproj") || lower.hasSuffix(".gguf")
            }
            if let path = mmprojPath, FileManager.default.fileExists(atPath: path) {
                return path
            }
            return nil
        }

        let stem = familyStem(from: model.name)
        let quantTag = quantizationTag(from: model.name)

        let allDependencyModels = ModelData.allModels().filter { $0.isDependencyOnly && $0.inferenceFramework == model.inferenceFramework }
        let candidates = allDependencyModels.filter { isModelAvailableLocally($0) }

        print("🔍 [LLMBackend] resolveVisionProjectorPath model=\(model.name) stem='\(stem)' quantTag=\(quantTag ?? "nil") totalDeps=\(allDependencyModels.count) downloadedDeps=\(candidates.count) downloadedNames=\(candidates.map(\.name))")

        let scored = candidates.compactMap { candidate -> (score: Int, path: String)? in
            let candidateName = candidate.name.lowercased()
            var score = 0

            if candidateName.contains(stem) {
                score += 3
            }
            if let quantTag,
               candidateName.contains(quantTag) || candidate.url.lowercased().contains(quantTag) {
                score += 3
            }
            if candidateName.contains("vision projector") || candidateName.contains("mmproj") {
                score += 1
            }

            guard let folderURL = SimplifiedFileManager.shared.existingModelFolderURL(modelId: candidate.id, framework: candidate.inferenceFramework) else {
                return nil
            }

            let files = listGGUFFiles(in: folderURL)
            guard let mmprojFile = files.first(where: { $0.lastPathComponent.lowercased().contains("mmproj") }) ?? files.first else {
                return nil
            }

            return (score, mmprojFile.path)
        }
        .sorted { lhs, rhs in
            if lhs.score == rhs.score {
                return lhs.path < rhs.path
            }
            return lhs.score > rhs.score
        }

        print("🔍 [LLMBackend] resolveVisionProjectorPath scored=\(scored.map { "score=\($0.score) path=\($0.path)" })")
        // Require a minimum score of 3 (stem match) to avoid cross-family projector matches.
        // A score of 1 (only mmproj keyword) is not enough — the projector must belong to the same model family.
        return scored.first(where: { $0.score >= 3 })?.path
    }

    static func isVisionProjectorAvailable(for model: AIModel) -> Bool {
        if model.modelFormat == .litertlm {
            return true
        }
        let path = resolveVisionProjectorPath(for: model)
        print("🔍 [LLMBackend] isVisionProjectorAvailable model=\(model.name) result=\(path != nil) path=\(path ?? "nil")")
        return path != nil
    }

    static func modelMaxContextWindow(for model: AIModel) -> Int {
        if model.modelFormat == .gguf,
           let url = ggufFileURL(for: model),
           let fileContext = GGUFLayerLimits.readContextLength(from: url) {
            return fileContext
        }
        let advertised = model.contextWindowSize > 0 ? model.contextWindowSize : 4096
        return max(1, advertised)
    }
}

extension AIModel {
    /// Aion 1.0 Instruct in LiteRT-LM format answers only the newest question when the whole chat arrives inside one
    /// message, so AI Chat, VibeVoice and Vibe Coder give it the earlier turns as LiteRT-LM history instead (as on Android).
    var usesLiteRtHistory: Bool {
        modelFormat == .litertlm && name.localizedCaseInsensitiveContains("aion")
    }
}
