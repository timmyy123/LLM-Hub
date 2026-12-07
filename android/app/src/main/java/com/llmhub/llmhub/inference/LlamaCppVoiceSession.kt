package com.llmhub.llmhub.inference

import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * A spoken conversation with an LFM3 speech model (LFM3 Audio 2B, LFM3 Omni 2B) loaded in llama.cpp, see
 * llmhub_voice.h. The whole conversation stays in the model's context: each turn sends the user's audio (and camera
 * frames for Omni) and the reply comes back as text and 24 kHz speech together. Opened with
 * [UnifiedInferenceService.openVoiceSession]; every native call runs on the llama.cpp service's thread.
 */
class LlamaCppVoiceSession internal constructor(
    private val runtime: LlamaCppRuntime,
    private val dispatcher: CoroutineDispatcher,
    systemPrompt: String,
    private val epoch: Int,
) {
    companion object {
        private const val TAG = "LlamaCppVoice"
        // llmhub_voice.h results
        const val OK = 0
        const val DONE = 1
        const val ERROR = -1
        const val CONTEXT_FULL = -2
        const val STOPPED = -3
        const val UNSUPPORTED = -4
        /** About two minutes of speech: a reply that never ends is cut here. */
        private const val MAX_REPLY_STEPS = 2400
    }

    /**
     * What a reply is made of (lhv_respond_start_mode), as the model cards' generation modes: interleaved text and
     * speech (the voice chat), text only, or speech only (the card's "Perform TTS in <language> using a <gender> voice.").
     */
    enum class Reply(val native: Int) { MIXED(0), TEXT(1), SPEECH(2) }

    /** A camera frame, RGB24 ([width] * [height] * 3 bytes). */
    class Frame(val rgb: ByteArray, val width: Int, val height: Int)

    sealed interface Event {
        /** More of the reply's text. */
        class Text(val text: String) : Event
        /** More of the reply's voice: mono PCM float at [sampleRate]. */
        class Audio(val pcm: FloatArray) : Event
    }

    /** How long the last turn took, for the log and the device tests. */
    data class Timing(val prefillMs: Long, val firstAudioMs: Long, val replyMs: Long, val audioSeconds: Double)

    @Volatile var lastTiming: Timing? = null
        private set

    /** The conversation's system prompt (Live Camera changes it with its perspective settings, see [restart]). */
    @Volatile var systemPrompt: String = systemPrompt
        private set

    val sampleRate: Int get() = runtime.nativeVoiceSampleRate().takeIf { it > 0 } ?: 24000

    private fun valid(): Boolean = runtime.nativeModelEpoch() == epoch

    /**
     * Sends a user turn ([pcm]: mono float at 16 kHz, [frames] before it) and streams the reply. When the
     * conversation no longer fits, it starts over with [history] (user, assistant) as text, newest turns kept.
     * Cancelling the collection stops the reply; what was said so far stays in the conversation.
     */
    /** [text]: what the user said, written down; when set the turn is [frames] and this text, not the audio (Live Camera). */
    /** [reply]: what the reply is made of; interleaved text and speech unless asked. */
    fun respond(pcm: FloatArray, frames: List<Frame> = emptyList(), history: () -> List<Pair<String, String>> = { emptyList() },
                text: String? = null, reply: Reply = Reply.MIXED): Flow<Event> = flow {
        check(valid()) { "The voice model was unloaded" }
        val start = SystemClock.elapsedRealtime()
        var result = userTurn(pcm, frames, text)
        if (result == CONTEXT_FULL) {
            Log.i(TAG, "Conversation is full; starting over with the text of the last turns")
            rebuild(history())
            result = userTurn(pcm, frames, text)
        }
        if (result == STOPPED) return@flow
        check(result == OK) { "The voice model could not take the turn ($result)" }
        val prefillMs = SystemClock.elapsedRealtime() - start

        var responding = false
        var firstAudioMs = -1L
        var samples = 0L
        try {
            result = runtime.nativeVoiceRespondStart(MAX_REPLY_STEPS, reply.native)
            if (result == STOPPED) return@flow
            check(result == OK) { "The voice model could not start its reply ($result)" }
            responding = true
            while (true) {
                currentCoroutineContext().ensureActive()
                val step = runtime.nativeVoiceRespondStep()
                if (step < 0) {
                    responding = false
                    error("The voice model failed while replying ($step)")
                }
                runtime.nativeVoiceText()?.let { if (it.isNotEmpty()) emit(Event.Text(it)) }
                runtime.nativeVoicePcm()?.let {
                    if (firstAudioMs < 0) firstAudioMs = SystemClock.elapsedRealtime() - start
                    samples += it.size
                    emit(Event.Audio(it))
                }
                if (step == DONE) {
                    responding = false
                    break
                }
            }
        } finally {
            if (responding) withContext(NonCancellable) { finishStopped() }
            val timing = Timing(prefillMs, firstAudioMs, SystemClock.elapsedRealtime() - start, samples / sampleRate.toDouble())
            lastTiming = timing
            val use = runtime.nativeVoiceContextUse()
            Log.i(TAG, "Turn: ${pcm.size / 16000.0} s audio, ${frames.size} frames, prefill ${timing.prefillMs} ms, " +
                "first audio ${timing.firstAudioMs} ms, reply ${timing.replyMs} ms for ${"%.1f".format(timing.audioSeconds)} s of speech, " +
                "context ${use?.getOrNull(0)}/${use?.getOrNull(1)}")
        }
    }.flowOn(dispatcher)

    private fun userTurn(pcm: FloatArray, frames: List<Frame>, text: String?): Int =
        if (frames.isEmpty()) runtime.nativeVoiceUserTurn(pcm, null, null, null, text)
        else runtime.nativeVoiceUserTurn(
            pcm,
            frames.map { it.rgb }.toTypedArray(),
            frames.map { it.width }.toIntArray(),
            frames.map { it.height }.toIntArray(),
            text,
        )

    /** A reply the collector stopped reading ends where it is (without a stop that could reach the next turn). */
    private fun finishStopped() {
        runtime.nativeVoiceEndReply()
    }

    private fun rebuild(history: List<Pair<String, String>>) {
        check(runtime.nativeVoiceReset(systemPrompt) == OK) { "The voice conversation could not restart" }
        // As many of the newest turns as fit, oldest first.
        val kept = ArrayDeque<Pair<String, String>>()
        var budget = (runtime.nativeVoiceContextUse()?.getOrNull(1) ?: 4096) / 2
        for (turn in history.asReversed()) {
            budget -= (turn.first.length + turn.second.length) / 3 + 16
            if (budget < 0) break
            kept.addFirst(turn)
        }
        for ((user, assistant) in kept) {
            if (runtime.nativeVoiceAddTextTurn(user, assistant) != OK) break
        }
    }

    /**
     * What was said in [pcm] (mono float, 16 kHz), written down by the model as LiquidAI documents it ("Perform ASR in
     * <language>." with the whole clip); null if it could not. [language]: an English language name, null to detect
     * it. [onText] gets the text as it is written, on the model's thread.
     */
    suspend fun transcribe(pcm: FloatArray, language: String? = null, onText: ((String) -> Unit)? = null): String? =
        withContext(dispatcher) {
            if (!valid()) return@withContext null
            runtime.nativeVoiceTranscribe(pcm, language, onText?.let { f -> LlamaCppTextSink { f(it) } })?.trim()
        }

    /**
     * Live transcription (LFM3 Audio's LiveASR, "Perform live ASR.", English): [LiveTranscription.feed] the microphone
     * as it records and [onText] gets each new piece of text as it is written (on the model's thread). The stream
     * starts on the model's thread before the first chunk; LFM3 Omni has no LiveASR and its stream ends at once.
     */
    fun startLiveTranscription(scope: kotlinx.coroutines.CoroutineScope, onText: (String) -> Unit): LiveTranscription =
        LlamaLiveTranscription(scope, onText)

    private inner class LlamaLiveTranscription(
        private val scope: kotlinx.coroutines.CoroutineScope,
        private val onText: (String) -> Unit,
    ) : LiveTranscription {
        private val text = StringBuilder()
        private val sink = LlamaCppTextSink { piece -> synchronized(text) { text.append(piece) }; onText(piece) }
        // Microphone chunks in order, read on the model's thread.
        private val chunks = kotlinx.coroutines.channels.Channel<FloatArray>(kotlinx.coroutines.channels.Channel.UNLIMITED)
        @Volatile private var started = false
        private val reader = scope.launch(dispatcher) {
            started = valid() && runtime.nativeLiveAsrStart() == OK
            if (!started) {
                Log.w(TAG, "Live transcription did not start")
                return@launch
            }
            for (pcm in chunks) {
                if (runtime.nativeLiveAsrPush(pcm, sink) != OK) break
            }
        }

        override fun feed(pcm16Bytes: ByteArray) {
            val bb = java.nio.ByteBuffer.wrap(pcm16Bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            chunks.trySend(FloatArray(pcm16Bytes.size / 2) { bb.getShort(it * 2) / 32768f })
        }

        override suspend fun finish(): String {
            chunks.close()
            reader.join()
            if (started) withContext(dispatcher) { runtime.nativeLiveAsrFinish(sink) }
            return synchronized(text) { text.toString() }.trim()
        }

        override fun cancel() {
            chunks.close()
            reader.cancel()
            scope.launch(NonCancellable + dispatcher) { runtime.nativeLiveAsrCancel() }
        }
    }

    /** Stops the reply (or the turn being read) at once, from any thread. */
    fun stop() {
        runtime.nativeStop()
    }

    /** Starts the conversation over with [prompt], keeping [history] (user, assistant) as text. */
    suspend fun restart(prompt: String, history: List<Pair<String, String>>) = withContext(dispatcher) {
        if (!valid()) return@withContext
        systemPrompt = prompt
        rebuild(history)
    }

    /**
     * Runs the projector's image encoder, audio encoder and one voice step once on dummy input (lhv_warmup); the
     * conversation is untouched. Only Live Camera's LFM3 Omni calls it: the owner's exception to the no warm-up rule.
     */
    suspend fun warmUp(frameWidth: Int, frameHeight: Int) = withContext(dispatcher) {
        if (valid()) runtime.nativeVoiceWarmup(frameWidth, frameHeight)
    }

    /**
     * A repeat penalty on the replies' text over the earlier replies given as text and the reply so far (lhv_set_repeat_penalty);
     * 1 turns it off. Live Camera only: the model copied its earlier description of an old frame.
     */
    suspend fun setRepeatPenalty(penalty: Float, lastN: Int) = withContext(dispatcher) {
        if (valid()) runtime.nativeVoiceSetRepeatPenalty(penalty, lastN)
    }

    /** Forgets the conversation. */
    suspend fun clear() = withContext(dispatcher) {
        if (valid()) runtime.nativeVoiceReset(systemPrompt)
    }

    suspend fun close() = withContext(NonCancellable + dispatcher) {
        if (valid()) runtime.nativeVoiceClose()
    }
}
