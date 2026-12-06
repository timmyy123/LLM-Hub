package com.llmhub.llmhub.ui.components

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/**
 * What a hands-free voice screen needs from the voice that speaks the reply: TtsService (system TTS or the app's TTS
 * models) or [VoicePcmPlayer] (speech made by the model itself).
 */
interface ReplyVoice {
    val isSpeaking: StateFlow<Boolean>
    /** Loudness (0..1) of the reply at the playback position; -1 when it can't be known. */
    fun outputLevel(): Float
    /** Stops the reply's voice now. */
    fun stop()
    /** Plays as call audio (USAGE_VOICE_COMMUNICATION) so the device's echo canceller removes it from the microphone. */
    var voiceCall: Boolean
}

/**
 * Plays speech as it is generated (mono float PCM, e.g. LFM3's 24 kHz output) on one AudioTrack, and follows its
 * loudness at the playback head for the orb and the barge-in echo gate.
 */
class VoicePcmPlayer(voiceCall: Boolean = false) : ReplyVoice {
    companion object {
        private const val TAG = "VoicePcmPlayer"
        /** Speech held back before playback starts, so a slower model step doesn't underrun the start. */
        private const val START_BUFFER_MS = 240
        /**
         * When the model falls behind and the track runs dry, playback pauses until this much is ready again: one short
         * wait instead of a run of stutters (speech is generated barely faster than it plays).
         */
        private const val REBUFFER_MS = 600
        /** The track counts as dry when less than this is left to play. */
        private const val DRY_MS = 40
    }

    private val _isSpeaking = MutableStateFlow(false)
    override val isSpeaking: StateFlow<Boolean> = _isSpeaking.asStateFlow()

    override var voiceCall: Boolean = voiceCall
        set(value) {
            if (field == value) return
            field = value
            // From the next reply: the track is rebuilt with the new usage.
            synchronized(lock) { releaseTrack() }
        }

    private val lock = Any()
    private var track: AudioTrack? = null
    private var trackRate = 0
    private val queue = LinkedBlockingQueue<FloatArray>()
    @Volatile private var generation = 0
    @Volatile private var ended = true
    private var writer: Thread? = null

    // 20 ms loudness blocks from sample envelopeStart, read at the playback head.
    private val envelope = ArrayDeque<Float>()
    private var envelopeStart = 0L
    private var envelopeBlock = 480
    private var written = 0L

    /** Starts a reply at [sampleRate]; [write] its speech as it arrives, then [end]. */
    fun begin(sampleRate: Int) {
        synchronized(lock) {
            stopLocked()
            if (track == null || trackRate != sampleRate) {
                releaseTrack()
                track = buildTrack(sampleRate)
                trackRate = sampleRate
            }
            envelopeBlock = (sampleRate / 50).coerceAtLeast(1)
            envelope.clear()
            envelopeStart = 0L
            written = 0L
            ended = false
            val gen = ++generation
            val t = track ?: return
            try { t.flush() } catch (_: Exception) {}
            writer = thread(name = "VoicePcmPlayer", isDaemon = true) { writeLoop(t, gen, sampleRate) }
        }
    }

    fun write(pcm: FloatArray) {
        if (pcm.isEmpty() || ended) return
        queue.put(pcm)
    }

    /** No more speech for this reply; [isSpeaking] turns false once it has been heard. */
    fun end() {
        ended = true
    }

    override fun stop() {
        synchronized(lock) { stopLocked() }
    }

    fun release() {
        synchronized(lock) {
            stopLocked()
            releaseTrack()
        }
    }

    private fun stopLocked() {
        generation++
        ended = true
        queue.clear()
        writer = null
        track?.let {
            try { it.pause() } catch (_: Exception) {}
            try { it.flush() } catch (_: Exception) {}
        }
        synchronized(envelope) { envelope.clear() }
        _isSpeaking.value = false
    }

    private fun releaseTrack() {
        track?.let {
            try { it.stop() } catch (_: Exception) {}
            try { it.release() } catch (_: Exception) {}
        }
        track = null
    }

    private fun buildTrack(sampleRate: Int): AudioTrack {
        val attributes = AudioAttributes.Builder()
            .setUsage(if (voiceCall) AudioAttributes.USAGE_VOICE_COMMUNICATION else AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
        val format = AudioFormat.Builder()
            .setSampleRate(sampleRate)
            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .build()
        val minBuf = AudioTrack.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        return AudioTrack.Builder()
            .setAudioAttributes(attributes)
            .setAudioFormat(format)
            .setBufferSizeInBytes(maxOf(minBuf, sampleRate * 4 / 2)) // 500 ms
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
    }

    private fun writeLoop(t: AudioTrack, gen: Int, sampleRate: Int) {
        val startSamples = sampleRate * START_BUFFER_MS / 1000
        val rebufferSamples = sampleRate * REBUFFER_MS / 1000
        val drySamples = sampleRate * DRY_MS / 1000
        var bufferSamples = startSamples
        val pending = ArrayList<FloatArray>()
        var pendingSamples = 0
        var playing = false
        fun live() = gen == generation
        try {
            while (live()) {
                val pcm = queue.poll(20, TimeUnit.MILLISECONDS)
                if (pcm == null) {
                    if (ended && queue.isEmpty()) break
                    if (playing && !ended) {
                        val head = t.playbackHeadPosition.toLong() and 0xffffffffL
                        if (written - head < drySamples) {
                            // The model fell behind: wait for more speech (paused, so the head and the level meter stay
                            // in step) instead of playing it in stutters.
                            t.pause()
                            playing = false
                            bufferSamples = rebufferSamples
                            Log.i(TAG, "Playback waiting for the model")
                        }
                    }
                    continue
                }
                if (!playing) {
                    pending.add(pcm)
                    pendingSamples += pcm.size
                    if (pendingSamples < bufferSamples && !ended) continue
                    _isSpeaking.value = true
                    t.play()
                    playing = true
                    for (p in pending) if (live()) push(t, p, ::live)
                    pending.clear()
                    pendingSamples = 0
                } else {
                    push(t, pcm, ::live)
                }
            }
            if (!playing && pending.isNotEmpty() && live()) {
                _isSpeaking.value = true
                t.play()
                playing = true
                for (p in pending) if (live()) push(t, p, ::live)
            }
            // Wait until the last sample has been heard.
            while (live() && playing) {
                val head = t.playbackHeadPosition.toLong() and 0xffffffffL
                if (head >= written) break
                Thread.sleep(20)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Playback ended early: ${e.message}")
        } finally {
            if (live()) _isSpeaking.value = false
        }
    }

    // Non-blocking writes, so a stop (pause + flush from another thread) never leaves this thread stuck in write().
    private fun push(t: AudioTrack, pcm: FloatArray, live: () -> Boolean) {
        synchronized(envelope) {
            var i = 0
            while (i < pcm.size) {
                val end = minOf(i + envelopeBlock, pcm.size)
                var sum = 0.0
                for (j in i until end) sum += pcm[j] * pcm[j]
                envelope.addLast((kotlin.math.sqrt(sum / (end - i)) * 3.2).toFloat().coerceIn(0f, 1f))
                i = end
            }
        }
        var offset = 0
        while (offset < pcm.size && live()) {
            val n = t.write(pcm, offset, pcm.size - offset, AudioTrack.WRITE_NON_BLOCKING)
            if (n < 0) break
            if (n == 0) Thread.sleep(10) else offset += n
        }
        written += offset
    }

    override fun outputLevel(): Float {
        val t = track ?: return 0f
        if (!_isSpeaking.value) return 0f
        val head = try { t.playbackHeadPosition.toLong() and 0xffffffffL } catch (_: Exception) { return 0f }
        synchronized(envelope) {
            val index = ((head - envelopeStart) / envelopeBlock).toInt()
            if (index < 0) return 0f
            val drop = minOf(index, envelope.size)
            repeat(drop) { envelope.removeFirst() }
            envelopeStart += drop.toLong() * envelopeBlock
            return envelope.firstOrNull() ?: 0f
        }
    }
}
