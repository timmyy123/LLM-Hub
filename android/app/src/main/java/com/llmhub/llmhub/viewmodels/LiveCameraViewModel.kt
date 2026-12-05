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
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.ui.components.VoicePcmPlayer
import com.llmhub.llmhub.utils.AudioConversionUtils
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/**
 * Live Camera: a hands-free spoken conversation with LFM3 Omni 2B about what the camera sees. Each turn sends the
 * camera frame(s) from while the user spoke, then their audio, and the model answers out loud (LlamaCppVoiceSession).
 */
class LiveCameraViewModel(application: Application) : AndroidViewModel(application), HandsFreeVoiceModel {
    companion object {
        private const val TAG = "LiveCameraViewModel"
        /**
         * The system prompt for the perspective settings. [showsUser]: the camera is pointed at the user (the person in
         * view is the one talking), else it shows what the user sees. [narrate]: the model narrates in the third person
         * instead of talking with the user. Either way it addresses the user as "you", never "the user".
         */
        fun systemPrompt(showsUser: Boolean, narrate: Boolean): String = buildString {
            append("You are talking with the user through their phone camera. Speak to them directly as \"you\"; never call them \"the user\". ")
            append(
                if (showsUser) "The camera is pointed at the user: the person you see is the person you are talking to. "
                else "The camera shows what the user is looking at; the user is behind the camera, not in the picture. "
            )
            append(
                if (narrate) "Narrate what the camera shows in the third person, like a commentator, and answer what the user asks. "
                else "Listen to what the user says and answer it; use what the camera shows when it helps. "
            )
            append("Keep answers short and conversational. Respond with interleaved text and audio.")
        }

        /** The default: talking with the user about what the back camera shows. */
        val SYSTEM_PROMPT = systemPrompt(showsUser = false, narrate = false)
        /**
         * Frames sent with each turn (see [onCameraFrame]). Measured on the Tab S9+ (CPU, 512 px frames): first speech
         * after 4.8 s with 1 frame, 10.6 s with 2 and 19 s with 4, so one frame (the latest of the turn).
         */
        const val FRAMES_PER_TURN = 1
        /**
         * Longest edge of a frame sent to the model: 384 px is about 110 image tokens for a 4:3 frame. First speech after
         * 3.9 s on the Tab S9+ (4.8 s at 512 px), with the same answers.
         */
        const val FRAME_EDGE = 384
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
    /** Who the camera shows: [Perspective.AUTO] follows the camera (front: the user, back: what the user sees). */
    enum class Perspective { AUTO, ME, MY_VIEW }
    private val _perspective = MutableStateFlow(
        prefs.getString("perspective", null)?.let { runCatching { Perspective.valueOf(it) }.getOrNull() } ?: Perspective.AUTO)
    val perspective: StateFlow<Perspective> = _perspective.asStateFlow()
    private val _narrate = MutableStateFlow(prefs.getBoolean("narrate", false))
    val narrate: StateFlow<Boolean> = _narrate.asStateFlow()
    private var frontCamera = false

    private fun currentPrompt(): String = systemPrompt(
        showsUser = when (_perspective.value) {
            Perspective.ME -> true
            Perspective.MY_VIEW -> false
            Perspective.AUTO -> frontCamera
        },
        narrate = _narrate.value,
    )

    fun setPerspective(value: Perspective) {
        _perspective.value = value
        prefs.edit().putString("perspective", value.name).apply()
        applyPrompt()
    }

    fun setNarrate(value: Boolean) {
        _narrate.value = value
        prefs.edit().putBoolean("narrate", value).apply()
        applyPrompt()
    }

    /** The camera in use (front or back); with [Perspective.AUTO] it decides who the camera shows. */
    fun setFrontCamera(front: Boolean) {
        if (frontCamera == front) return
        frontCamera = front
        if (_perspective.value == Perspective.AUTO) applyPrompt()
    }

    /** A new prompt takes effect at once: the conversation starts over with it, keeping what was said as text. */
    private fun applyPrompt() {
        val s = session ?: return
        val prompt = currentPrompt()
        if (s.systemPrompt == prompt) return
        cancelResponse()
        val history = _turns.value.filter { it.userText.isNotBlank() && it.assistantText.isNotBlank() }
            .map { it.userText to it.assistantText }
        viewModelScope.launch {
            try { s.restart(prompt, history) } catch (e: Exception) { android.util.Log.w(TAG, "Prompt change failed", e) }
        }
    }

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
        }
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

    fun setLiveConversation(enabled: Boolean) {
        _liveConversation.value = enabled
        prefs.edit().putBoolean("live_conversation", enabled).apply()
    }

    fun clearError() { _loadError.value = null }

    fun loadModel() {
        val model = _selectedModel.value ?: return
        if (_isLoadingModel.value || _isModelLoaded.value) return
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
                val start = SystemClock.elapsedRealtime()
                inferenceService.loadModel(model, _selectedBackend.value, disableVision = false, disableAudio = false,
                    deviceId = _selectedNpuDeviceId.value)
                session = (inferenceService as? UnifiedInferenceService)?.openVoiceSession(currentPrompt())
                    ?: throw Exception(getApplication<Application>().getString(R.string.voice_model_needs_projector, model.name))
                android.util.Log.i(TAG, "Loaded ${model.name} in ${SystemClock.elapsedRealtime() - start} ms")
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
        viewModelScope.launch {
            respondJob?.cancel()
            transcribeJob?.cancel()
            speechPlayer.stop()
            session?.let { it.stop(); it.close() }
            session = null
            try { inferenceService.unloadModel() } catch (_: Exception) {}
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

    /** [count] frames spread over the last [spanMs] (the user's turn), the newest included. */
    private fun turnFrames(spanMs: Long, count: Int): List<LlamaCppVoiceSession.Frame> {
        val now = SystemClock.elapsedRealtime()
        val inTurn = synchronized(frames) { frames.filter { now - it.atMs <= spanMs + FRAME_INTERVAL_MS }.ifEmpty { frames.takeLast(1) } }
        if (inTurn.size <= count) return inTurn.map { it.frame }
        return (0 until count).map { i ->
            inTurn[((inTurn.size - 1) * (i + 1).toDouble() / count).toInt().coerceIn(0, inTurn.size - 1)].frame
        }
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
        val s = session ?: return
        val wav = audioData ?: return
        respondJob?.cancel()
        _isResponding.value = true
        respondJob = viewModelScope.launch {
            val turnId = UUID.randomUUID().toString()
            var reply = ""
            try {
                val pcm = AudioConversionUtils.float32WavToFloats(wav)
                if (pcm.isEmpty()) return@launch
                val spanMs = pcm.size * 1000L / 16000
                val turnFrames = turnFrames(spanMs, FRAMES_PER_TURN)
                val history = _turns.value.filter { it.userText.isNotBlank() && it.assistantText.isNotBlank() }
                    .map { it.userText to it.assistantText }
                _transcription.value = ""
                _turns.value = _turns.value + Turn(turnId, "", "")
                speechPlayer.begin(s.sampleRate)
                try {
                    s.respond(pcm, turnFrames, history = { history }).collect { event ->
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
                _isResponding.value = false
                transcribeJob?.cancel()
                transcribeJob = viewModelScope.launch {
                    val heard = s.transcribe(pcm).orEmpty()
                    if (heard.isNotBlank()) {
                        _transcription.value = heard
                        _turns.value = _turns.value.map { if (it.id == turnId) it.copy(userText = heard) else it }
                    }
                }
            } catch (_: CancellationException) {
            } catch (e: Exception) {
                android.util.Log.e(TAG, "Turn failed", e)
                _loadError.value = e.message ?: "Live Camera failed"
            } finally {
                _isResponding.value = false
            }
        }
    }

    override fun onCleared() {
        speechPlayer.release()
        super.onCleared()
    }
}
