package com.llmhub.llmhub.viewmodels

import com.llmhub.llmhub.data.isLfm3Speech

import com.llmhub.llmhub.data.hasDownloadedVisionProjector

import android.app.Application
import android.graphics.Bitmap
import android.os.SystemClock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.R
import com.llmhub.llmhub.components.HandsFreeVoiceModel
import com.llmhub.llmhub.data.ConfigScope
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.isLfm3Omni
import com.llmhub.llmhub.inference.LlamaCppVoiceSession
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.inference.SpeechProjectorBackend
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.ui.components.VoicePcmPlayer
import com.llmhub.llmhub.utils.AudioConversionUtils
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch

/**
 * Live Camera: a hands-free spoken conversation with LFM3 Omni 2B about what the camera sees. Each turn sends the
 * camera frame(s) from while the user spoke, then their audio, and the model answers out loud (LlamaCppVoiceSession).
 */
class LiveCameraViewModel(application: Application) : AndroidViewModel(application), HandsFreeVoiceModel {
    companion object {
        private const val TAG = "LiveCameraViewModel"
        /** LiquidAI's recommended system prompt for voice chat (the owner's choice): the frame and the voice come in each turn. */
        const val SYSTEM_PROMPT = "You are a friendly voice assistant in a spoken conversation. Only say who you are when asked. By default, always use the latest image you see. Respond with interleaved text and audio."

        /**
         * Frames sent with each turn (see [onCameraFrame]). Measured on the Tab S9+ (CPU, 512 px frames): first speech
         * after 4.8 s with 1 frame, 10.6 s with 2 and 19 s with 4, so one frame (the latest of the turn).
         */
        const val FRAMES_PER_TURN = 1
        /** Earlier turns given to the model as text: the last few, so old scene descriptions drop out. */
        private const val HISTORY_TURNS = 3
        /**
         * Longest edge of a frame sent to the model: 384 px is about 110 image tokens for a 4:3 frame. First speech after
         * 3.9 s on the Tab S9+ (4.8 s at 512 px), with the same answers.
         */
        const val FRAME_EDGE = 384
        /** The repeat penalty on replies over the earlier replies' text (about 3 replies) and the reply so far. */
        const val REPEAT_PENALTY = 1.2f
        const val REPEAT_LAST_N = 256
        /** Frames kept from the camera, sampled at 2 per second as LFM3 Omni samples video. */
        private const val FRAME_INTERVAL_MS = 500L
        private const val FRAME_BUFFER = 24
    }

    data class Turn(val id: String, val userText: String, val assistantText: String)

    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val prefs = application.getSharedPreferences("live_camera_prefs", android.content.Context.MODE_PRIVATE)

    private val _models = MutableStateFlow<List<LLMModel>>(emptyList())
    val models: StateFlow<List<LLMModel>> = _models.asStateFlow()
    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()
    private val _selectedBackend = MutableStateFlow(LlmBackend.CPU)
    val selectedBackend: StateFlow<LlmBackend> = _selectedBackend.asStateFlow()
    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()
    /** Where the speech projector runs (vision encoder, speech recogniser, voice), apart from the model; CPU by default. */
    private val _audioBackend = MutableStateFlow(
        prefs.getString("audio_backend", null)?.let { runCatching { SpeechProjectorBackend.valueOf(it) }.getOrNull() }
            // GPU is offered on Exynos only (slower than the CPU elsewhere): a saved GPU choice loads on the CPU there.
            ?.takeIf { it != SpeechProjectorBackend.GPU || com.llmhub.llmhub.data.DeviceInfo.isExynos() }
            ?: SpeechProjectorBackend.CPU
    )
    val audioBackend: StateFlow<SpeechProjectorBackend> = _audioBackend.asStateFlow()

    private val _isLoadingModel = MutableStateFlow(false)
    val isLoadingModel: StateFlow<Boolean> = _isLoadingModel.asStateFlow()
    private val _isModelLoaded = MutableStateFlow(false)
    override val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()
    private val _isRecording = MutableStateFlow(false)
    override val isRecording: StateFlow<Boolean> = _isRecording.asStateFlow()
    private val _isResponding = MutableStateFlow(false)
    override val isResponding: StateFlow<Boolean> = _isResponding.asStateFlow()
    private val _liveConversation = MutableStateFlow(prefs.getBoolean("live_conversation", false))
    override val liveConversation: StateFlow<Boolean> = _liveConversation.asStateFlow()
    private val _loadError = MutableStateFlow<String?>(null)
    val loadError: StateFlow<String?> = _loadError.asStateFlow()

    private val _transcription = MutableStateFlow("")
    val transcription: StateFlow<String> = _transcription.asStateFlow()
    private val _turns = MutableStateFlow<List<Turn>>(emptyList())
    val turns: StateFlow<List<Turn>> = _turns.asStateFlow()

    val speechPlayer = VoicePcmPlayer()

    override val maxTurnMs: Long
        get() = com.llmhub.llmhub.data.lfm3AudioLimitMs(inferenceService.getLoadedContextSize())
    private var session: LlamaCppVoiceSession? = null
    private var audioData: ByteArray? = null
    private var respondJob: Job? = null
    private var transcribeJob: Job? = null

    private class TimedFrame(val atMs: Long, val frame: LlamaCppVoiceSession.Frame)
    private val frames = ArrayDeque<TimedFrame>()
    private var lastFrameMs = 0L

    init {
        viewModelScope.launch {
            val all = ModelAvailabilityProvider.loadAvailableModels(getApplication(), includeAsr = false)
            // Omni sees, hears and speaks only through its projector (the vision toggle's check).
            val omni = all.filter { it.isLfm3Omni() && it.hasDownloadedVisionProjector(getApplication()) }
            _models.value = omni
            val saved = prefs.getString("selected_model_name", null)
            val model = omni.firstOrNull { it.name == saved } ?: omni.firstOrNull()
            if (model != null) selectModel(model)
            showScreenshotMock()
        }
    }

    /**
     * Debug screenshot mock mode: the model shows as loaded and the conversation holds live_camera.json's turn for
     * [language] (an app language code: what the user said, the reply); the screen shows live_camera_frame.png for
     * the camera and calls it again when its language changes. Nothing is loaded or run.
     */
    fun showScreenshotMock(language: String = com.llmhub.llmhub.debug.ScreenshotHooks.screenLanguage()) {
        val mock = com.llmhub.llmhub.debug.ScreenshotHooks.mockEntry("live_camera.json", language) ?: return
        val heard = mock.optString("heard")
        _isModelLoaded.value = true
        _transcription.value = heard
        _turns.value = listOf(Turn(id = "screenshot_mock", userText = heard, assistantText = mock.optString("reply")))
    }

    fun selectModel(model: LLMModel) {
        if (_isModelLoaded.value) unloadModel()
        _selectedModel.value = model
        val saved = prefs.getString("backend_${model.name}", null)?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
        _selectedBackend.value = when {
            !DeviceInfo.offersGpu(model) -> LlmBackend.CPU
            saved != null -> saved
            else -> model.defaultLlmBackend()
        }
        _selectedNpuDeviceId.value = if (_selectedBackend.value == LlmBackend.GPU) prefs.getString("npu_device_${model.name}", null) else null
        prefs.edit().putString("selected_model_name", model.name).apply()
    }

    fun selectBackend(backend: LlmBackend, deviceId: String?) {
        if (_isModelLoaded.value) unloadModel()
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        _selectedModel.value?.let {
            prefs.edit().putString("backend_${it.name}", backend.name).putString("npu_device_${it.name}", deviceId).apply()
        }
    }

    fun selectAudioBackend(backend: SpeechProjectorBackend) {
        if (backend == _audioBackend.value) return
        if (_isModelLoaded.value) unloadModel()
        _audioBackend.value = backend
        prefs.edit().putString("audio_backend", backend.name).apply()
    }

    /** Hold to talk: the microphone listens only while the orb is held. */
    private val _holdToTalk = MutableStateFlow(prefs.getBoolean("hold_to_talk", false))
    override val holdToTalk: StateFlow<Boolean> = _holdToTalk.asStateFlow()

    /** The conversation mode: take turns (both false), live conversation or hold to talk; never both. */
    fun setConversationMode(live: Boolean, hold: Boolean) {
        _liveConversation.value = live && !hold
        _holdToTalk.value = hold
        prefs.edit().putBoolean("live_conversation", live && !hold).putBoolean("hold_to_talk", hold).apply()
    }

    /** Noise filter and interrupt strength sliders, 0..1 (0.5 = the built-in levels). This feature's own settings. */
    private val _noiseFilter = MutableStateFlow(prefs.getFloat("noise_filter", 0.5f))
    override val noiseFilter: StateFlow<Float> = _noiseFilter.asStateFlow()
    private val _interruptStrength = MutableStateFlow(prefs.getFloat("interrupt_strength", 0.5f))
    override val interruptStrength: StateFlow<Float> = _interruptStrength.asStateFlow()

    override fun setNoiseFilter(value: Float) {
        _noiseFilter.value = value.coerceIn(0f, 1f)
        prefs.edit().putFloat("noise_filter", _noiseFilter.value).apply()
    }

    override fun setInterruptStrength(value: Float) {
        _interruptStrength.value = value.coerceIn(0f, 1f)
        prefs.edit().putFloat("interrupt_strength", _interruptStrength.value).apply()
    }

    fun clearError() { _loadError.value = null }

    fun loadModel() {
        val model = _selectedModel.value ?: return
        if (_isLoadingModel.value || _isModelLoaded.value) return
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) {
            // Debug screenshot mock mode: the model counts as loaded, nothing is loaded.
            _isModelLoaded.value = true
            return
        }
        if (model.isLfm3Speech() && !model.hasDownloadedVisionProjector(getApplication())) {
            // No projector yet (the vision toggle's check): it can't hear or speak, so it doesn't load.
            _loadError.value = getApplication<Application>().getString(com.llmhub.llmhub.R.string.voice_model_needs_projector, model.name)
            return
        }
        viewModelScope.launch {
            _isLoadingModel.value = true
            _loadError.value = null
            try {
                (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)
                inferenceService.setGenerationParameters(null, null, null, null, enableThinking = null,
                    contextWindow = minOf(model.contextWindowSize, 8192))
                ModelPreferences.activeScope = ConfigScope.LIVE_CAMERA
                (inferenceService as? UnifiedInferenceService)?.setNextSpeechProjectorBackend(_audioBackend.value)
                val start = SystemClock.elapsedRealtime()
                inferenceService.loadModel(model, _selectedBackend.value, disableVision = false, disableAudio = false,
                    deviceId = _selectedNpuDeviceId.value)
                session = (inferenceService as? UnifiedInferenceService)?.openVoiceSession(SYSTEM_PROMPT)
                    ?: throw Exception(getApplication<Application>().getString(R.string.voice_model_needs_projector, model.name))
                android.util.Log.i(TAG, "Loaded ${model.name} in ${SystemClock.elapsedRealtime() - start} ms")
                // The owner's exception to the no warm-up rule: the first turn after loading took up to ~2 s longer
                // (Tab S9+), so the image encoder, audio encoder and one voice step run once here on a dummy upright
                // 3:4 frame and silence. The conversation is untouched and nothing is kept.
                session?.warmUp(FRAME_EDGE * 3 / 4, FRAME_EDGE)
                // The model copied its earlier replies about an old frame (the last HISTORY_TURNS go in as text), so
                // reusing their words costs it: see lhv_set_repeat_penalty.
                session?.setRepeatPenalty(REPEAT_PENALTY, REPEAT_LAST_N)
                _isModelLoaded.value = true
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Failed to load model"
                _isModelLoaded.value = false
            } finally {
                _isLoadingModel.value = false
            }
        }
    }

    fun unloadModel() {
        // NonCancellable: leaving Live Camera clears this view model, whose scope is then cancelled. Closing the voice
        // session waits for a reply still running, and the unload after it was cancelled, so the model stayed loaded
        // (1.4 GB on the Tab S9+ after leaving).
        viewModelScope.launch(NonCancellable) {
            respondJob?.cancel()
            transcribeJob?.cancel()
            speechPlayer.stop()
            session?.let { it.stop(); it.close() }
            session = null
            try {
                inferenceService.unloadModel()
                android.util.Log.i(TAG, "Unloaded the model")
            } catch (e: Exception) {
                android.util.Log.e(TAG, "Unload failed", e)
            }
            _isModelLoaded.value = false
        }
    }

    /**
     * A camera frame (already upright). Kept at 2 per second, scaled to [FRAME_EDGE]; the turn picks its frames
     * from these. Called on the camera's analysis thread.
     */
    fun wantsFrame(): Boolean = _isModelLoaded.value && SystemClock.elapsedRealtime() - lastFrameMs >= FRAME_INTERVAL_MS

    fun onCameraFrame(bitmap: Bitmap) {
        val now = SystemClock.elapsedRealtime()
        lastFrameMs = now
        val scale = FRAME_EDGE.toFloat() / maxOf(bitmap.width, bitmap.height)
        val scaled = if (scale < 1f) Bitmap.createScaledBitmap(bitmap, (bitmap.width * scale).toInt().coerceAtLeast(1),
            (bitmap.height * scale).toInt().coerceAtLeast(1), true) else bitmap
        val w = scaled.width
        val h = scaled.height
        val argb = IntArray(w * h)
        scaled.getPixels(argb, 0, w, 0, 0, w, h)
        if (scaled !== bitmap) scaled.recycle()
        val rgb = ByteArray(w * h * 3)
        for (i in argb.indices) {
            val c = argb[i]
            rgb[i * 3] = (c shr 16).toByte()
            rgb[i * 3 + 1] = (c shr 8).toByte()
            rgb[i * 3 + 2] = c.toByte()
        }
        synchronized(frames) {
            frames.addLast(TimedFrame(now, LlamaCppVoiceSession.Frame(rgb, w, h)))
            while (frames.size > FRAME_BUFFER) frames.removeFirst()
        }
    }

    /** The camera in use, for the log. */
    @Volatile var frontCamera = false

    /** [count] frames spread over the last [spanMs] (the user's turn), the newest included. */
    private fun turnFrames(spanMs: Long, count: Int): List<LlamaCppVoiceSession.Frame> {
        val now = SystemClock.elapsedRealtime()
        val buffered = synchronized(frames) { frames.size }
        val inTurn = synchronized(frames) { frames.filter { now - it.atMs <= spanMs + FRAME_INTERVAL_MS }.ifEmpty { frames.takeLast(1) } }
        val picked = if (inTurn.size <= count) inTurn else (0 until count).map { i ->
            inTurn[((inTurn.size - 1) * (i + 1).toDouble() / count).toInt().coerceIn(0, inTurn.size - 1)]
        }
        // Which frames the turn got: how old, from which camera, and how bright (a new scene shows a new number).
        val described = picked.joinToString("; ") { f ->
            val rgb = f.frame.rgb
            val step = maxOf(1, rgb.size / 4096)
            var sum = 0L
            var n = 0
            var i = 0
            while (i < rgb.size) { sum += (rgb[i].toInt() and 0xff); n++; i += step }
            "age ${"%.1f".format((now - f.atMs) / 1000.0)} s, brightness ${if (n > 0) sum / n else -1}"
        }
        android.util.Log.i(TAG, "Frames: $buffered buffered, camera ${if (frontCamera) "front" else "back"}, sent [$described]")
        return picked.map { it.frame }
    }

    override fun setRecording(recording: Boolean) { _isRecording.value = recording }
    override fun setAudioData(data: ByteArray?) { audioData = data }
    override fun clearCurrentAudioInput() { audioData = null }

    override fun cancelResponse() {
        session?.stop()
        respondJob?.cancel()
        respondJob = null
        speechPlayer.stop()
        _isResponding.value = false
    }

    override fun sendVoiceTurn() {
        val wav = audioData ?: return
        respond(wav, transcriptOverride = null)
    }

    /**
     * Debug screenshot hook only (ScreenshotHooks.liveCameraTranscript): [transcript] is what the user said, so the
     * recording and its transcription are skipped. The rest of the turn (frame, reply, voice) is the normal path.
     */
    fun sendVoiceTurn(transcript: String) = respond(wav = null, transcriptOverride = transcript)

    private fun respond(wav: ByteArray?, transcriptOverride: String?) {
        val s = session ?: return
        respondJob?.cancel()
        _isResponding.value = true
        respondJob = viewModelScope.launch {
            val turnId = UUID.randomUUID().toString()
            var reply = ""
            var pcm = FloatArray(0)
            var heard = ""
            try {
                if (transcriptOverride != null) {
                    heard = transcriptOverride.trim()
                } else {
                    pcm = AudioConversionUtils.float32WavToFloats(wav ?: return@launch)
                    if (pcm.isEmpty()) return@launch
                    // What the user said, written down first: the turn is the frame and these words as text, which Omni
                    // answers (with the audio after a picture it described the inputs: "the image shows ..., the speaker says").
                    heard = s.transcribe(pcm).orEmpty().trim()
                }
                android.util.Log.i(TAG, "Heard: '$heard' (${"%.1f".format(pcm.size / 16000.0)} s audio)")
                if (heard.isNotBlank()) _transcription.value = heard
                val spanMs = pcm.size * 1000L / 16000
                val turnFrames = turnFrames(spanMs, FRAMES_PER_TURN)
                // The last few turns only: older replies describe scenes the camera has left.
                val history = _turns.value.filter { it.userText.isNotBlank() && it.assistantText.isNotBlank() }
                    .map { it.userText to it.assistantText }.takeLast(HISTORY_TURNS)
                _turns.value = _turns.value + Turn(turnId, heard, "")
                speechPlayer.begin(s.sampleRate)
                // Only the current frame is in view: the conversation starts over from the prompt and the text of the
                // earlier turns, so old frames can't be answered from (the model kept describing the first one).
                s.restart(SYSTEM_PROMPT, history)
                try {
                    s.respond(pcm, turnFrames, history = { history }, text = heard.ifBlank { null }).collect { event ->
                        when (event) {
                            is LlamaCppVoiceSession.Event.Audio -> speechPlayer.write(event.pcm)
                            is LlamaCppVoiceSession.Event.Text -> {
                                reply += event.text
                                val text = reply.trim()
                                _turns.value = _turns.value.map { if (it.id == turnId) it.copy(assistantText = text) else it }
                            }
                        }
                    }
                } finally {
                    speechPlayer.end()
                }
            } catch (_: CancellationException) {
            } catch (e: Exception) {
                android.util.Log.e(TAG, "Turn failed", e)
                _loadError.value = e.message ?: "Live Camera failed"
            } finally {
                _isResponding.value = false
                // The turn is already in the conversation (its words and what was said so far, also when cut off).
                val given = _turns.value.filter { it.id != turnId && it.userText.isNotBlank() && it.assistantText.isNotBlank() }.takeLast(HISTORY_TURNS)
                android.util.Log.i(TAG, "Turn heard '$heard' | reply${if (respondJob?.isCancelled == true) " (cut off)" else ""} '${reply.trim()}' | " +
                    "earlier turns given ${given.size}${given.lastOrNull()?.let { " (last: ${it.userText} / ${it.assistantText})" } ?: ""}")
            }
        }
    }

    override fun onCleared() {
        speechPlayer.release()
        super.onCleared()
    }
}
