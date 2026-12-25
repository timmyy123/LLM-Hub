import Foundation
import llama
import LLMHubVoice

/// Stops a voice reply from any thread (lhv_stop is thread-safe; the pointer is guarded here).
final class VoiceStopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var session: OpaquePointer?

    func set(_ session: OpaquePointer?) {
        lock.lock(); self.session = session; lock.unlock()
    }

    func stop() {
        lock.lock(); defer { lock.unlock() }
        if let session { lhv_stop(session) }
    }
}

/// A spoken conversation with an LFM3 speech model (LFM3 Audio 2B, LFM3 Omni 2B), see llmhub_voice.h: the whole
/// conversation stays in the context, each turn sends the user's audio (and camera frames for Omni) and the reply
/// comes back as text and 24 kHz speech together. The same native code runs on Android.
extension DirectLlamaCppBackend {
    public enum VoiceEvent: Sendable {
        /// More of the reply's text.
        case text(String)
        /// More of the reply's voice: mono float PCM at `voiceSampleRate`.
        case audio([Float])
    }

    /// What a reply is made of (lhv_respond_start_mode), as the model cards' generation modes: interleaved text and
    /// speech (the voice chat), text only, or speech only (the card's "Perform TTS in <language> using a <gender> voice.").
    public enum VoiceReply: Int32, Sendable {
        case mixed = 0
        case text = 1
        case speech = 2
    }

    /// A camera frame, RGB24 (`width` * `height` * 3 bytes).
    public struct VoiceFrame: Sendable {
        public let rgb: Data
        public let width: Int
        public let height: Int
        public init(rgb: Data, width: Int, height: Int) {
            self.rgb = rgb
            self.width = width
            self.height = height
        }
    }

    /// How long a turn took.
    public struct VoiceTiming: Sendable {
        public let prefillMs: Int
        public let firstAudioMs: Int
        public let replyMs: Int
        public let audioSeconds: Double
        public let contextUsed: Int
        public let contextSize: Int
    }

    /// llmhub_voice.h results
    static let voiceOK: Int32 = 0
    static let voiceDone: Int32 = 1
    static let voiceContextFull: Int32 = -2
    static let voiceStopped: Int32 = -3
    /// About two minutes of speech: a reply that never ends is cut here.
    static let maxReplySteps: Int32 = 2400

    /// True when the loaded projector hears and speaks (LFM3 Audio / Omni).
    public var supportsSpeech: Bool { voiceProjector.map { lhv_supports_speech($0) != 0 } ?? false }

    public var voiceSampleRate: Int { voice.map { Int(lhv_output_sample_rate($0)) } ?? 24000 }

    /// Starts a spoken conversation on the loaded model. `thinkHeader`: the assistant turn opens with an empty think
    /// block (LFM3 Omni's chat template).
    public func openVoice(systemPrompt: String, thinkHeader: Bool) throws {
        closeVoice()
        guard let context = voiceContext, let projector = voiceProjector,
              let session = lhv_session_create(context, projector, thinkHeader ? 1 : 0) else {
            throw RuntimeError.load("The loaded model cannot hear and speak (its projector is missing)")
        }
        voice = session
        voiceStop.set(session)
        let result = systemPrompt.withCString { lhv_reset(session, $0) }
        if result != Self.voiceOK {
            closeVoice()
            throw RuntimeError.load("The voice conversation could not start (\(result))")
        }
    }

    public func closeVoice() {
        voiceStop.set(nil)
        if let voice { lhv_session_free(voice) }
        voice = nil
        if let context = voiceContext { llama_set_embeddings(context, false) }
    }

    /// A repeat penalty on the replies' text over the earlier replies given as text and the reply so far
    /// (lhv_set_repeat_penalty); 1 turns it off. Live Camera only: the model copied its earlier description of an old frame.
    public func setVoiceRepeatPenalty(_ penalty: Float, lastN: Int) {
        guard let voice else { return }
        _ = lhv_set_repeat_penalty(voice, penalty, Int32(lastN))
    }

    /// Forgets the conversation.
    public func resetVoice(systemPrompt: String) {
        guard let voice else { return }
        _ = systemPrompt.withCString { lhv_reset(voice, $0) }
    }

    /// Starts the conversation over with a new system prompt, keeping `history` (user, assistant) as text, newest turns
    /// that fit (Live Camera's camera flip).
    public func restartVoice(systemPrompt: String, history: [(String, String)]) {
        guard let voice else { return }
        _ = systemPrompt.withCString { lhv_reset(voice, $0) }
        addTextHistory(voice, history)
    }

    private func addTextHistory(_ session: OpaquePointer, _ history: [(String, String)]) {
        var budget = Int(lhv_n_ctx(session)) / 2
        var kept: [(String, String)] = []
        for turn in history.reversed() {
            budget -= (turn.0.utf8.count + turn.1.utf8.count) / 3 + 16
            if budget < 0 { break }
            kept.insert(turn, at: 0)
        }
        for (user, assistant) in kept {
            let added = user.withCString { u in assistant.withCString { a in lhv_add_text_turn(session, u, a) } }
            if added != Self.voiceOK { break }
        }
    }

    /// Stops the reply (or the turn being read) at once, from any thread.
    public nonisolated func stopVoice() {
        voiceStop.stop()
    }

    /// Sends a user turn (`pcm`: mono float at 16 kHz, `frames` before it) and streams the reply. When the conversation
    /// no longer fits, it starts over with `history` (user, assistant) as text, newest turns kept. Ending the stream
    /// stops the reply; what was said so far stays in the conversation.
    /// `text`: what the user said, written down; when set the turn is the frames and this text (Live Camera), not the audio.
    public func voiceRespond(
        pcm: [Float],
        frames: [VoiceFrame] = [],
        text: String? = nil,
        systemPrompt: String,
        history: [(String, String)] = [],
        reply: VoiceReply = .mixed,
        onTiming: (@Sendable (VoiceTiming) -> Void)? = nil
    ) -> AsyncThrowingStream<VoiceEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try self.runVoiceTurn(pcm: pcm, frames: frames, text: text, systemPrompt: systemPrompt, history: history,
                                          reply: reply, onTiming: onTiming, continuation: continuation)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { [weak self] _ in
                self?.stopVoice()
                task.cancel()
            }
        }
    }

    private func userTurn(_ session: OpaquePointer, pcm: [Float], frames: [VoiceFrame], text: String?) -> Int32 {
        // Copies of the frame bytes that stay put for the call.
        let buffers: [UnsafeMutableBufferPointer<UInt8>] = frames.map { frame in
            let buffer = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: frame.rgb.count)
            _ = buffer.initialize(from: frame.rgb)
            return buffer
        }
        defer { buffers.forEach { $0.deallocate() } }
        let native = zip(frames, buffers).map { frame, buffer in
            lhv_frame(rgb: UnsafePointer(buffer.baseAddress), width: Int32(frame.width), height: Int32(frame.height))
        }
        if let text {
            return native.withUnsafeBufferPointer { nf in
                text.withCString { lhv_user_turn_text(session, $0, nf.baseAddress, Int32(nf.count)) }
            }
        }
        return pcm.withUnsafeBufferPointer { samples in
            native.withUnsafeBufferPointer { nf in
                lhv_user_turn(session, samples.baseAddress, samples.count, nf.baseAddress, Int32(nf.count))
            }
        }
    }

    private func runVoiceTurn(
        pcm: [Float],
        frames: [VoiceFrame],
        text: String?,
        systemPrompt: String,
        history: [(String, String)],
        reply: VoiceReply,
        onTiming: (@Sendable (VoiceTiming) -> Void)?,
        continuation: AsyncThrowingStream<VoiceEvent, Error>.Continuation
    ) throws {
        guard let session = voice else { throw RuntimeError.inference("No voice conversation is open") }
        let start = DispatchTime.now().uptimeNanoseconds
        func elapsedMs() -> Int { Int((DispatchTime.now().uptimeNanoseconds - start) / 1_000_000) }

        var result = userTurn(session, pcm: pcm, frames: frames, text: text)
        if result == Self.voiceContextFull {
            // Start over with the text of the newest turns that fit.
            _ = systemPrompt.withCString { lhv_reset(session, $0) }
            addTextHistory(session, history)
            result = userTurn(session, pcm: pcm, frames: frames, text: text)
        }
        if result == Self.voiceStopped { return }
        guard result == Self.voiceOK else { throw RuntimeError.inference("The voice model could not take the turn (\(result))") }
        let prefillMs = elapsedMs()

        result = lhv_respond_start_mode(session, Self.maxReplySteps, reply.rawValue)
        if result == Self.voiceStopped { return }
        guard result == Self.voiceOK else { throw RuntimeError.inference("The voice model could not start its reply (\(result))") }

        var firstAudioMs = -1
        var samples = 0
        while true {
            if Task.isCancelled { lhv_stop(session) }
            var text: UnsafePointer<CChar>?
            var textLength = 0
            var audio: UnsafePointer<Float>?
            var audioCount = 0
            let step = lhv_respond_step(session, &text, &textLength, &audio, &audioCount)
            if step < 0 { throw RuntimeError.inference("The voice model failed while replying (\(step))") }
            if let text, textLength > 0 {
                let piece = String(decoding: UnsafeRawBufferPointer(start: text, count: textLength), as: UTF8.self)
                continuation.yield(.text(piece))
            }
            if let audio, audioCount > 0 {
                if firstAudioMs < 0 { firstAudioMs = elapsedMs() }
                samples += audioCount
                continuation.yield(.audio(Array(UnsafeBufferPointer(start: audio, count: audioCount))))
            }
            if step == Self.voiceDone { break }
        }
        onTiming?(VoiceTiming(prefillMs: prefillMs, firstAudioMs: firstAudioMs, replyMs: elapsedMs(),
                              audioSeconds: Double(samples) / Double(voiceSampleRate),
                              contextUsed: Int(lhv_n_past(session)), contextSize: Int(lhv_n_ctx(session))))
    }

    /// What was said in `pcm` (mono float, 16 kHz), written down by the model as LiquidAI documents it ("Perform ASR in
    /// <language>." with the whole clip); nil if it could not. `language`: an English language name, nil to detect it.
    /// `onText` gets the text as it is written (on the backend's executor).
    public func transcribeVoice(pcm: [Float], language: String? = nil, onText: (@Sendable (String) -> Void)? = nil) -> String? {
        guard let voice else { return nil }
        final class Sink { let onText: (@Sendable (String) -> Void)?; init(_ f: (@Sendable (String) -> Void)?) { onText = f } }
        let sink = Sink(onText)
        var buffer = [CChar](repeating: 0, count: 1 << 16)
        let callback: lhv_text_cb = { text, user in
            guard let text, let user else { return }
            Unmanaged<Sink>.fromOpaque(user).takeUnretainedValue().onText?(String(cString: text))
        }
        let count = withExtendedLifetime(sink) {
            pcm.withUnsafeBufferPointer { samples in
                (language ?? "").withCString { lang in
                    lhv_transcribe(voice, samples.baseAddress, samples.count, language == nil ? nil : lang,
                                   onText == nil ? nil : callback, Unmanaged.passUnretained(sink).toOpaque(),
                                   &buffer, buffer.count)
                }
            }
        }
        guard count >= 0 else { return nil }
        return String(decoding: buffer.prefix(Int(count)).map(UInt8.init(bitPattern:)), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
    // MARK: Live transcription (LFM3 Audio's LiveASR, English)

    /// True when the loaded model writes text while the user speaks (LFM3 Audio; not Omni).
    public var supportsLiveTranscription: Bool { voice.map { lhv_live_asr_supported($0) != 0 } ?? false }

    /// Starts LFM3 Audio's live transcription ("Perform live ASR."); feed it with `pushLiveTranscription`.
    public func startLiveTranscription() -> Bool {
        guard let voice else { return false }
        return lhv_live_asr_start(voice) == Self.voiceOK
    }

    /// Microphone audio (mono float, 16 kHz) as it arrives; `onText` gets each new piece of text.
    public func pushLiveTranscription(pcm: [Float], onText: @escaping @Sendable (String) -> Void) {
        guard let voice else { return }
        withTextSink(onText) { cb, user in
            _ = pcm.withUnsafeBufferPointer { lhv_live_asr_push(voice, $0.baseAddress, $0.count, cb, user) }
        }
    }

    /// The end of the recording: the rest of the text, then the stream closes.
    public func finishLiveTranscription(onText: @escaping @Sendable (String) -> Void) {
        guard let voice else { return }
        withTextSink(onText) { cb, user in _ = lhv_live_asr_finish(voice, cb, user) }
    }

    public func cancelLiveTranscription() {
        if let voice { lhv_live_asr_cancel(voice) }
    }

    private func withTextSink(_ onText: @escaping @Sendable (String) -> Void,
                              _ body: (lhv_text_cb, UnsafeMutableRawPointer) -> Void) {
        final class Sink { let f: @Sendable (String) -> Void; init(_ f: @escaping @Sendable (String) -> Void) { self.f = f } }
        let sink = Sink(onText)
        let callback: lhv_text_cb = { text, user in
            guard let text, let user else { return }
            Unmanaged<Sink>.fromOpaque(user).takeUnretainedValue().f(String(cString: text))
        }
        withExtendedLifetime(sink) { body(callback, Unmanaged.passUnretained(sink).toOpaque()) }
    }
}
