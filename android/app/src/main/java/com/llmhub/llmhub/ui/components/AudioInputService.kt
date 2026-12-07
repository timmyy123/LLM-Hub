package com.llmhub.llmhub.ui.components

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.io.ByteArrayOutputStream

class AudioInputService(private val context: Context) {
    private var audioRecord: AudioRecord? = null
    private var outputFile: File? = null        // temp wav for preview / debugging
    private val pcmStream = ByteArrayOutputStream()
    private var isRecording = false
    private var recordingThread: Thread? = null
    private var recordingStartTime: Long = 0
    @Volatile
    private var captureHadSpeech: Boolean = false
    var maxRecordingReached: Boolean = false
        private set
    var maxDurationMs: Long = 29500L
    
    // Coroutine scope for callbacks
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    
    // Expose elapsed time as a flow for UI updates
    private val _elapsedTimeMs = MutableStateFlow(0L)
    val elapsedTimeMs: StateFlow<Long> = _elapsedTimeMs.asStateFlow()

    /**
     * Receives each block of 16 kHz mono PCM16 as it is recorded, on the recording thread, for live
     * transcription. Must return quickly.
     */
    @Volatile var onPcmChunk: ((ByteArray) -> Unit)? = null

    // Expose normalized live mic level (0f..1f) for waveform/reactive UI.
    private val _audioLevel = MutableStateFlow(0f)
    val audioLevel: StateFlow<Float> = _audioLevel.asStateFlow()
    
    // Callback for when recording stops automatically
    var onRecordingAutoStopped: (() -> Unit)? = null

    // When false, silence detection will NOT auto-stop recording (timer expiry still stops it)
    var silenceAutoStopEnabled: Boolean = true

    /**
     * Hands-free listening (VibeVoice): the capture waits for the user to start talking. Audio before that
     * is dropped except a short lead-in, [onPcmChunk] only receives audio from then on, and the maximum
     * length counts from the first word, so the microphone can stay open indefinitely between turns.
     * Set before [startRecording].
     */
    @Volatile var waitForSpeech: Boolean = false

    /**
     * True while the app's own spoken reply plays. Speech then has to rise clearly above the reply's echo,
     * for longer, before it counts (barge-in), so the reply never retriggers the microphone.
     */
    @Volatile var echoGuard: Boolean = false
        set(value) {
            if (field && !value) echoReleasedAtMs = System.currentTimeMillis()
            field = value
        }
    @Volatile private var echoReleasedAtMs = 0L

    /** Hands-free: the user started talking (main thread). */
    var onSpeechStarted: (() -> Unit)? = null

    /**
     * Loudness (0..1) of the app's own reply as it plays, or negative when unknown: the echo reference for
     * barge-in. Called on the recording thread.
     */
    @Volatile var echoReference: (() -> Float)? = null
    // How much of the reply reaches the microphone (mic level / reply level), learned across turns.
    @Volatile private var echoCoupling = 1f

    /**
     * Hands-free capture through the voice-call microphone path with the platform echo canceller, so the
     * reply's own sound is removed before turn detection. Set before [startRecording].
     */
    var useEchoCanceler: Boolean = false

    /**
     * Hands-free only: how far above the room's noise a voice must be to start a turn (and the level a turn
     * ends below), as a multiplier on the built-in levels. 1 = the defaults; see [sliderScale].
     */
    @Volatile var noiseFilter: Float = 1f

    /**
     * Hands-free only: how loud and how long the user must talk over the reply to interrupt it, as a multiplier
     * on the built-in barge-in levels. 1 = the defaults; see [sliderScale].
     */
    @Volatile var interruptStrength: Float = 1f
    private var echoCanceler: android.media.audiofx.AcousticEchoCanceler? = null
    private var noiseSuppressor: android.media.audiofx.NoiseSuppressor? = null
    
    companion object {
        private const val TAG = "AudioInputService"
        private const val SAMPLE_RATE = 16000 // 16kHz for speech
        private const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO // Mono channel
        private const val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT // 16-bit PCM
        private val BUFFER_SIZE = AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT)
        private const val SPEECH_START_THRESHOLD = 0.075f
        private const val SILENCE_THRESHOLD = 0.030f
        private const val SILENCE_STOP_DURATION_MS = 1150L
        // Hands-free: the room's own level (a fan, traffic), followed while nobody speaks and no reply plays. It falls
        // fast and rises over about 3 s; speech must reach FLOOR_START x it and a turn ends below FLOOR_SILENCE x it,
        // so steady noise neither starts turns nor keeps one open. In a quiet room the fixed levels still apply.
        private const val FLOOR_RISE_MS = 3000f
        private const val FLOOR_START = 2.5f
        private const val FLOOR_SILENCE = 1.6f
        private const val FLOOR_MAX = 0.2f
        private const val MIN_ACTIVE_SPEECH_MS = 450L
        // Hands-free: how long the level must hold before it counts as the user talking, and how much
        // audio from before that is kept so the first syllable isn't cut.
        private const val ONSET_MS = 140L
        private const val PRE_ROLL_MS = 450L
        // Barge-in over the reply: louder than the echo's recent peaks, and for longer.
        private const val BARGE_IN_MS = 250L
        private const val BARGE_IN_MIN_LEVEL = 0.12f
        // Never ask for more than a clearly raised voice, however loud the echo was.
        private const val BARGE_IN_MAX_LEVEL = 0.60f
        private const val BARGE_IN_COLD_LEVEL = 0.30f
        private const val BARGE_IN_ECHO_FACTOR = 1.6f
        // With the reply's own level known: the mic must beat the echo that level makes, by this margin.
        private const val BARGE_IN_REF_FACTOR = 1.8f
        private const val BARGE_IN_REF_MARGIN = 0.03f
        private const val ECHO_REF_WINDOW_MS = 350L
        private const val BARGE_IN_PRE_ROLL_MS = 200L
        private const val ECHO_HISTORY_MS = 1600L
        private const val ECHO_LAG_MS = 350L
        // The room still rings with the reply for a moment after it stops.
        private const val ECHO_TAIL_MS = 350L
        // A hands-free turn needs this much voiced audio; shorter blips (a cough, a knock) are dropped.
        private const val MIN_VOICED_MS = 300L
        // The level a turn ends below never drops to the room's own noise, or a noisy room would never end a turn.
        private const val FLOOR_SILENCE_MIN = 1.2f
        // Over the echo, a voice must always be louder than the echo itself.
        private const val BARGE_IN_FACTOR_MIN = 1.1f
        private const val BARGE_IN_LEVEL_CAP = 0.9f

        /** A 0..1 slider (0.5 = default) as a multiplier: 0.6x at 0, 1x in the middle, 1.6x at 1. */
        fun sliderScale(value: Float): Float {
            val v = value.coerceIn(0f, 1f)
            return if (v < 0.5f) 0.6f + 0.8f * v else 1f + 1.2f * (v - 0.5f)
        }
    }
    
    /**
     * Check if audio recording permission is granted
     */
    fun hasAudioPermission(): Boolean {
        return ContextCompat.checkSelfPermission(
            context, 
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
    }
    
    /**
     * Start audio recording
     * @return true if recording started successfully, false otherwise
     */
    suspend fun startRecording(): Boolean = withContext(Dispatchers.IO) {
        try {
            if (!hasAudioPermission()) {
                Log.w(TAG, "Audio permission not granted")
                return@withContext false
            }
            
            if (isRecording) {
                Log.w(TAG, "Already recording")
                return@withContext false
            }
            
            // Create output file for WAV format
            outputFile = File.createTempFile("audio_", ".wav", context.cacheDir) // optional WAV copy

            // Reset PCM buffer
            synchronized(pcmStream) {
                pcmStream.reset()
            }
            
            // Initialize AudioRecord for mono PCM recording (MediaPipe expects raw 16-bit PCM)
            audioRecord = AudioRecord(
                if (useEchoCanceler) MediaRecorder.AudioSource.VOICE_COMMUNICATION else MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE,
                CHANNEL_CONFIG,
                AUDIO_FORMAT,
                BUFFER_SIZE
            )
            
            if (audioRecord?.state != AudioRecord.STATE_INITIALIZED) {
                Log.e(TAG, "AudioRecord initialization failed")
                cleanup()
                return@withContext false
            }

            if (useEchoCanceler && android.media.audiofx.AcousticEchoCanceler.isAvailable()) {
                echoCanceler = try {
                    android.media.audiofx.AcousticEchoCanceler.create(audioRecord!!.audioSessionId)?.also { it.enabled = true }
                } catch (e: Exception) {
                    Log.w(TAG, "Echo canceller unavailable", e)
                    null
                }
            }
            // The voice features also take the system's noise suppressor where the phone has one (some phones' voice
            // call input has none of its own).
            if (useEchoCanceler && android.media.audiofx.NoiseSuppressor.isAvailable()) {
                noiseSuppressor = try {
                    android.media.audiofx.NoiseSuppressor.create(audioRecord!!.audioSessionId)?.also { it.enabled = true }
                } catch (e: Exception) {
                    Log.w(TAG, "Noise suppressor unavailable", e)
                    null
                }
            }
            
            isRecording = true
            audioRecord?.startRecording()
            
            // Reset max recording flag and record start time
            maxRecordingReached = false
            captureHadSpeech = false
            recordingStartTime = System.currentTimeMillis()
            _audioLevel.value = 0f
            
            // Start recording thread
            recordingThread = Thread {
                writeAudioDataToFile()
            }
            recordingThread?.start()
            
            Log.d(TAG, "Started recording to: ${outputFile!!.absolutePath}")
            return@withContext true
            
        } catch (e: Exception) {
            Log.e(TAG, "Failed to start recording", e)
            cleanup()
            return@withContext false
        }
    }
    
    /**
     * Stop audio recording
     * @return ByteArray of recorded audio data, or null if failed
     */
    suspend fun stopRecording(forceKeep: Boolean = false): ByteArray? = withContext(Dispatchers.IO) {
        try {
            // Allow stopping even if isRecording is false (for auto-stop case)
            // Check if we have an active recording thread or audio data
            val pcmData = synchronized(pcmStream) {
                if (audioRecord == null && pcmStream.size() == 0) {
                    Log.w(TAG, "No recording in progress or already stopped")
                    return@withContext null
                }
                pcmStream.toByteArray()
            }
            
            isRecording = false
            
            // Stop AudioRecord
            audioRecord?.stop()
            
            // Wait for recording thread to finish
            recordingThread?.join(1000) // Wait up to 1 second
            
            // Release resources
            releaseEchoCanceler()
            audioRecord?.release()
            audioRecord = null
            recordingThread = null
            
            Log.d(TAG, "Stopped recording, PCM16 size: ${pcmData.size} bytes")

            if (!captureHadSpeech && !forceKeep) {
                Log.d(TAG, "Discarding capture because no speech was detected")
                synchronized(pcmStream) {
                    pcmStream.reset()
                }
                _audioLevel.value = 0f
                outputFile?.delete()
                outputFile = null
                return@withContext null
            }

            // Convert PCM16 to float32 WAV (MediaPipe requirement)
            val float32Wav = convertPcm16ToFloat32Wav(pcmData)

            // Clear PCM buffer for next recording
            synchronized(pcmStream) {
                pcmStream.reset()
            }
            _audioLevel.value = 0f

            // Cleanup temp WAV file
            outputFile?.delete()
            outputFile = null
            
            return@withContext float32Wav
            
        } catch (e: Exception) {
            Log.e(TAG, "Failed to stop recording", e)
            cleanup()
            return@withContext null
        }
    }
    
    /**
     * Check if currently recording
     */
    fun isRecording(): Boolean = isRecording
    
    private fun releaseEchoCanceler() {
        try { echoCanceler?.release() } catch (_: Exception) {}
        echoCanceler = null
        try { noiseSuppressor?.release() } catch (_: Exception) {}
        noiseSuppressor = null
    }

    private fun cleanup() {
        releaseEchoCanceler()
        try {
            isRecording = false
            maxRecordingReached = false
            recordingStartTime = 0
            captureHadSpeech = false
            _elapsedTimeMs.value = 0L
            _audioLevel.value = 0f
            audioRecord?.apply {
                if (state == AudioRecord.STATE_INITIALIZED) {
                    stop()
                }
                release()
            }
            recordingThread?.interrupt()
        } catch (e: Exception) {
            Log.w(TAG, "Error during cleanup", e)
        }
        
        audioRecord = null
        recordingThread = null
        outputFile?.delete()
        outputFile = null
        synchronized(pcmStream) {
            pcmStream.reset() // Ensure PCM buffer is empty on cleanup
        }
    }
    
    /**
     * Write audio data to WAV file
     */
    private fun writeAudioDataToFile() {
        val data = ByteArray(BUFFER_SIZE)
        var output: FileOutputStream? = null
        val outputTarget = outputFile
        if (outputTarget == null) {
            Log.e(TAG, "Recording output file is null before capture starts")
            return
        }
        var hasSpeechStarted = false
        var firstSpeechAtMs = 0L
        var lastSpeechAtMs = 0L
        // Hands-free state.
        val handsFree = waitForSpeech
        val preRoll = ArrayDeque<Pair<Long, ByteArray>>()
        var candidateSinceMs = 0L
        var candidateFrames = 0
        var candidateLoudFrames = 0
        var candidateSum = 0f
        var voicedMs = 0L
        var lastFrameAtMs = 0L
        val echoHistory = ArrayDeque<Pair<Long, Float>>()
        // Echo path: recent reply levels and how much of the reply reaches the microphone.
        val refHistory = ArrayDeque<Pair<Long, Float>>()
        var coupling = echoCoupling
        var lastGateLogMs = 0L
        var noiseFloor = 0f

        try {
            val out = FileOutputStream(outputTarget)
            output = out
            
            // Write WAV header (we'll update it later with actual data size)
            writeWavHeader(out, SAMPLE_RATE, 1, 16, 0) // 0 data size initially
            
            var totalDataSize = 0

            fun keep(chunk: ByteArray) {
                synchronized(pcmStream) {
                    pcmStream.write(chunk, 0, chunk.size)
                }
                onPcmChunk?.invoke(chunk)
                out.write(chunk, 0, chunk.size)
                totalDataSize += chunk.size
            }
            
            while (isRecording) {
                // Check if max duration reached and update elapsed time
                val startedAt = if (handsFree) (if (hasSpeechStarted) firstSpeechAtMs else System.currentTimeMillis()) else recordingStartTime
                val elapsedTime = System.currentTimeMillis() - startedAt
                _elapsedTimeMs.value = elapsedTime
                
                if (elapsedTime >= maxDurationMs) {
                    Log.d(TAG, "Max recording duration reached ($maxDurationMs ms)")
                    maxRecordingReached = true
                    isRecording = false
                    // Notify UI that recording stopped automatically (on main thread)
                    serviceScope.launch {
                        onRecordingAutoStopped?.invoke()
                    }
                    break
                }
                
                val bytesRead = audioRecord?.read(data, 0, BUFFER_SIZE) ?: 0
                if (bytesRead > 0) {
                    val level = calculateNormalizedAudioLevel(data, bytesRead)
                    _audioLevel.value = level
                    val chunk = data.copyOf(bytesRead)

                    val now = System.currentTimeMillis()
                    val frameMs = if (lastFrameAtMs == 0L) bytesRead * 1000L / (SAMPLE_RATE * 2) else (now - lastFrameAtMs).coerceIn(1L, 200L)
                    lastFrameAtMs = now

                    // The user's own noise filter and interrupt strength (hands-free only; other captures keep the defaults).
                    val nf = if (handsFree) noiseFilter else 1f
                    val ib = if (handsFree) interruptStrength else 1f
                    val bargeInMs = (BARGE_IN_MS * ib).toLong()

                    if (handsFree && !hasSpeechStarted) {
                        // Waiting for the user: hold a short lead-in, decide whether this is speech.
                        val guarded = echoGuard || now - echoReleasedAtMs < ECHO_TAIL_MS
                        preRoll.addLast(now to chunk)
                        while (preRoll.isNotEmpty() && now - preRoll.first().first > PRE_ROLL_MS + bargeInMs + 200L) preRoll.removeFirst()

                        val out = if (guarded) echoReference?.invoke() ?: -1f else -1f
                        var outPeak = 0f
                        if (out >= 0f) {
                            refHistory.addLast(now to out)
                            while (refHistory.isNotEmpty() && now - refHistory.first().first > ECHO_REF_WINDOW_MS) refHistory.removeFirst()
                            for ((_, o) in refHistory) if (o > outPeak) outPeak = o
                        } else {
                            refHistory.clear()
                        }
                        if (!guarded && candidateSinceMs == 0L) {
                            val rate = if (level < noiseFloor) 0.25f else (frameMs / FLOOR_RISE_MS).coerceAtMost(1f)
                            noiseFloor = (noiseFloor + (level - noiseFloor) * rate).coerceAtMost(FLOOR_MAX)
                        }
                        val gate = if (guarded && out >= 0f) {
                            // The reply's level is known: expect its echo at coupling x level, ask for more than that.
                            maxOf(BARGE_IN_MIN_LEVEL * ib, coupling * outPeak * maxOf(BARGE_IN_FACTOR_MIN, BARGE_IN_REF_FACTOR * ib) + BARGE_IN_REF_MARGIN * ib)
                        } else if (guarded) {
                            // Recent peaks of the echo, ignoring the last moment (which may be the user).
                            var ref = -1f
                            for ((at, l) in echoHistory) if (now - at >= ECHO_LAG_MS && l > ref) ref = l
                            // Right after the reply starts there is no echo reference yet: only a clearly loud voice counts.
                            if (ref < 0f) BARGE_IN_COLD_LEVEL * ib
                            else (ref * maxOf(BARGE_IN_FACTOR_MIN, BARGE_IN_ECHO_FACTOR * ib))
                                .coerceIn(BARGE_IN_MIN_LEVEL * ib, minOf(BARGE_IN_MAX_LEVEL * ib, BARGE_IN_LEVEL_CAP))
                        } else SPEECH_START_THRESHOLD * nf
                        val threshold = maxOf(gate, noiseFloor * FLOOR_START * nf)
                        if (now - lastGateLogMs >= if (guarded) 500L else 2000L) {
                            lastGateLogMs = now
                            Log.d(TAG, "Gate: mic=%.3f reply=%.3f coupling=%.2f threshold=%.3f floor=%.3f guarded=%s aec=%s ns=%s".format(
                                level, out, coupling, threshold, noiseFloor, guarded, echoCanceler?.enabled == true, noiseSuppressor?.enabled == true))
                        }
                        val holdMs = if (guarded) bargeInMs else ONSET_MS

                        if (level >= threshold) {
                            if (candidateSinceMs == 0L) {
                                candidateSinceMs = now
                                candidateFrames = 0
                                candidateLoudFrames = 0
                                candidateSum = 0f
                            }
                        }
                        if (candidateSinceMs != 0L) {
                            candidateFrames++
                            candidateSum += level
                            if (level >= threshold) candidateLoudFrames++
                            // Speech dips between syllables; a mostly-loud stretch counts. Its average must
                            // reach the threshold too, so a few spikes of leftover echo don't count as a voice.
                            if (level < threshold && candidateFrames - candidateLoudFrames > maxOf(1, (candidateFrames * 0.3f).toInt())) {
                                candidateSinceMs = 0L
                            } else if (now - candidateSinceMs >= holdMs && candidateSum / candidateFrames < threshold) {
                                candidateSinceMs = 0L
                            } else if (now - candidateSinceMs >= holdMs) {
                                Log.d(TAG, "Speech started (guarded=$guarded, average=%.3f, threshold=%.3f)".format(candidateSum / candidateFrames, threshold))
                                hasSpeechStarted = true
                                captureHadSpeech = true
                                firstSpeechAtMs = candidateSinceMs
                                lastSpeechAtMs = now
                                voicedMs = now - candidateSinceMs
                                val lead = if (guarded) BARGE_IN_PRE_ROLL_MS else PRE_ROLL_MS
                                for ((at, c) in preRoll) if (at >= candidateSinceMs - lead) keep(c)
                                preRoll.clear()
                                echoHistory.clear()
                                serviceScope.launch { onSpeechStarted?.invoke() }
                                continue
                            }
                        }
                        // Learn how much of the reply reaches the mic, from moments the user is quiet.
                        if (guarded && out >= 0f && outPeak > 0.06f && candidateSinceMs == 0L && level < threshold) {
                            val ratio = (level / outPeak).coerceIn(0.02f, 1.5f)
                            // Falls quickly, rises slowly: quiet speech under the bar must not raise the bar further.
                            val tau = if (ratio < coupling) 500f else 2500f
                            coupling += (ratio - coupling) * (1f - kotlin.math.exp(-frameMs / tau))
                            echoCoupling = coupling
                        }
                        if (guarded) {
                            echoHistory.addLast(now to level)
                            while (echoHistory.isNotEmpty() && now - echoHistory.first().first > ECHO_HISTORY_MS) echoHistory.removeFirst()
                        } else if (echoHistory.isNotEmpty()) {
                            echoHistory.clear()
                        }
                        continue
                    }

                    if (!hasSpeechStarted) {
                        if (level >= SPEECH_START_THRESHOLD) {
                            hasSpeechStarted = true
                            captureHadSpeech = true
                            firstSpeechAtMs = now
                            lastSpeechAtMs = now
                        }
                    } else {
                        if (level >= if (handsFree) maxOf(SILENCE_THRESHOLD * nf, noiseFloor * maxOf(FLOOR_SILENCE_MIN, FLOOR_SILENCE * nf)) else SILENCE_THRESHOLD) {
                            lastSpeechAtMs = now
                            voicedMs += frameMs
                        } else {
                            val speechAgeMs = now - firstSpeechAtMs
                            val silenceMs = now - lastSpeechAtMs
                            if (silenceAutoStopEnabled && speechAgeMs >= MIN_ACTIVE_SPEECH_MS && silenceMs >= SILENCE_STOP_DURATION_MS) {
                                Log.d(TAG, "Detected end of speech (silence ${silenceMs}ms, voiced ${voicedMs}ms, floor %.3f), auto-stopping recording".format(noiseFloor))
                                if (handsFree && voicedMs < MIN_VOICED_MS) captureHadSpeech = false
                                isRecording = false
                                serviceScope.launch {
                                    onRecordingAutoStopped?.invoke()
                                }
                                break
                            }
                        }
                    }

                    keep(chunk)
                }
            }
            
            out.close()
            
            // Update WAV header with actual data size
            updateWavHeader(outputTarget, totalDataSize)
            
        } catch (e: IOException) {
            Log.e(TAG, "Error writing audio data", e)
        } finally {
            _audioLevel.value = 0f
            output?.close()
        }
    }

    private fun calculateNormalizedAudioLevel(buffer: ByteArray, bytesRead: Int): Float {
        if (bytesRead < 2) return 0f

        var sumSquares = 0.0
        var sampleCount = 0
        var i = 0
        while (i + 1 < bytesRead) {
            val sample = ((buffer[i + 1].toInt() shl 8) or (buffer[i].toInt() and 0xFF)).toShort().toInt()
            val normalized = sample / 32768.0
            sumSquares += normalized * normalized
            sampleCount++
            i += 2
        }

        if (sampleCount == 0) return 0f
        val rms = kotlin.math.sqrt(sumSquares / sampleCount)

        // Lightly boost conversational speech to make UI response visible.
        return (rms * 4.8).toFloat().coerceIn(0f, 1f)
    }
    
    /**
     * Write WAV file header
     */
    private fun writeWavHeader(output: FileOutputStream, sampleRate: Int, channels: Int, bitsPerSample: Int, dataSize: Int) {
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        
        // RIFF chunk
        header.put("RIFF".toByteArray())
        header.putInt(36 + dataSize) // File size - 8
        header.put("WAVE".toByteArray())
        
        // Format chunk
        header.put("fmt ".toByteArray())
        header.putInt(16) // Subchunk1Size (PCM)
        header.putShort(1) // AudioFormat (PCM)
        header.putShort(channels.toShort())
        header.putInt(sampleRate)
        header.putInt(sampleRate * channels * bitsPerSample / 8) // ByteRate
        header.putShort((channels * bitsPerSample / 8).toShort()) // BlockAlign
        header.putShort(bitsPerSample.toShort())
        
        // Data chunk
        header.put("data".toByteArray())
        header.putInt(dataSize)
        
        output.write(header.array())
    }
    
    /**
     * Update WAV header with actual data size
     */
    private fun updateWavHeader(file: File, dataSize: Int) {
        try {
            val fileBytes = file.readBytes()
            val buffer = ByteBuffer.wrap(fileBytes).order(ByteOrder.LITTLE_ENDIAN)
            
            // Update file size at offset 4
            buffer.putInt(4, 36 + dataSize)
            
            // Update data size at offset 40
            buffer.putInt(40, dataSize)
            
            file.writeBytes(buffer.array())
        } catch (e: Exception) {
            Log.e(TAG, "Error updating WAV header", e)
        }
    }

    // Helper to create 32-bit float mono WAV header (little-endian) at 16 kHz
    private fun createFloat32WavHeader(audioDataSize: Int): ByteArray {
        val header = ByteArray(44)
        val buffer = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)

        // RIFF chunk descriptor
        buffer.put("RIFF".toByteArray())
        buffer.putInt(36 + audioDataSize) // ChunkSize = 4 + (8 + SubChunk1) + (8 + SubChunk2)
        buffer.put("WAVE".toByteArray())

        // fmt sub-chunk
        buffer.put("fmt ".toByteArray())
        buffer.putInt(16)               // SubChunk1Size for PCM
        buffer.putShort(3)              // AudioFormat 3 = IEEE float
        buffer.putShort(1)              // NumChannels (mono)
        buffer.putInt(SAMPLE_RATE)      // SampleRate
        val byteRate = SAMPLE_RATE * 1 * 32 / 8
        buffer.putInt(byteRate)         // ByteRate
        buffer.putShort((1 * 32 / 8).toShort()) // BlockAlign
        buffer.putShort(32)             // BitsPerSample

        // data sub-chunk
        buffer.put("data".toByteArray())
        buffer.putInt(audioDataSize)

        return header
    }

    // Convert signed PCM16 little-endian mono to float32 WAV mono 16 kHz
    private fun convertPcm16ToFloat32Wav(pcm16: ByteArray): ByteArray {
        val samples = pcm16.size / 2
        val floatBytes = ByteArray(samples * 4)
        val floatBuf = ByteBuffer.wrap(floatBytes).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until samples) {
            val s = (pcm16[i*2].toInt() and 0xFF) or (pcm16[i*2+1].toInt() shl 8)
            val signed = s.toShort()
            val normalized = signed.toFloat() / 32768.0f
            floatBuf.putFloat(normalized)
        }
        val header = createFloat32WavHeader(floatBytes.size)
        val out = ByteArray(header.size + floatBytes.size)
        System.arraycopy(header,0,out,0,header.size)
        System.arraycopy(floatBytes,0,out,header.size,floatBytes.size)
        return out
    }
}
