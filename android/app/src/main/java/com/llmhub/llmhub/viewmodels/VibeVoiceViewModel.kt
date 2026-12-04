package com.llmhub.llmhub.viewmodels

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.data.hasNativeVoiceSupport
import com.llmhub.llmhub.data.isLfm3
import com.llmhub.llmhub.data.featureThinking
import com.llmhub.llmhub.data.putFeatureThinking
import com.llmhub.llmhub.inference.WhisperBackend
import com.llmhub.llmhub.inference.InferenceService
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.utils.AudioConversionUtils
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class VibeVoiceViewModel(application: Application) : AndroidViewModel(application) {
    companion object {
        private const val VIBEVOICE_SYSTEM_PROMPT = """
            You are VibeVoice, a natural real-time conversation assistant.
            Keep responses conversational and useful.
            Match response length to the user's request.
            For simple requests, keep it brief.
            For "why/how/explain/compare/steps" requests, give a fuller multi-sentence answer.
            Respond to the meaning of what the user said in audio.
            Do not transcribe or repeat the user's words verbatim.
            Do not output role labels like 'assistant:' or 'user:'.
            If audio is unclear, ask one brief clarification question.
        """

        private const val VOICE_TURN_PROMPT = """
            The user just spoke in audio.
            Reply naturally and match the detail level the user asked for.
            Do not transcribe or quote the user's exact words.
        """

        private const val VOICE_FALLBACK_REPLY = "I heard you, but I missed part of that. Could you repeat it briefly?"
    }

    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val prefs = application.getSharedPreferences("vibevoice_prefs", android.content.Context.MODE_PRIVATE)

    data class VoiceTurn(
        val id: String,
        val userText: String,
        val assistantText: String
    )

    private val _availableLlmModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableLlmModels: StateFlow<List<LLMModel>> = _availableLlmModels.asStateFlow()

    // Compatibility field so VibeVoiceScreen doesn't break
    val availableModels: StateFlow<List<LLMModel>> = _availableLlmModels.asStateFlow()

    private val _availableAsrModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableAsrModels: StateFlow<List<LLMModel>> = _availableAsrModels.asStateFlow()

    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()

    private val _selectedVoiceModel = MutableStateFlow<LLMModel?>(null)
    val selectedVoiceModel: StateFlow<LLMModel?> = _selectedVoiceModel.asStateFlow()

    private val _hasRequiredModels = MutableStateFlow(false)
    val hasRequiredModels: StateFlow<Boolean> = _hasRequiredModels.asStateFlow()

    private val _selectedBackend = MutableStateFlow(LlmBackend.CPU)
    val selectedBackend: StateFlow<LlmBackend> = _selectedBackend.asStateFlow()

    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()

    private val _selectedAsrBackend = MutableStateFlow(
        if (DeviceInfo.isQualcommNpuSupported()) WhisperBackend.NPU else WhisperBackend.CPU
    )
    val selectedAsrBackend: StateFlow<WhisperBackend> = _selectedAsrBackend.asStateFlow()

    private val _enableThinking = MutableStateFlow(false)
    val enableThinking: StateFlow<Boolean> = _enableThinking.asStateFlow()

    private val _transcription = MutableStateFlow("")
    val transcription: StateFlow<String> = _transcription.asStateFlow()

    /** Transcribe while the user speaks (voice models where [com.llmhub.llmhub.data.AsrModels.supportsLive]). */
    private val _liveEnabled = MutableStateFlow(prefs.getBoolean("live_transcription", false))
    val liveEnabled: StateFlow<Boolean> = _liveEnabled.asStateFlow()

    /**
     * Live conversation: the microphone stays on while the reply plays, so talking over it interrupts it.
     * Off: the microphone is closed while the model answers and opens again after the reply.
     */
    private val _liveConversation = MutableStateFlow(prefs.getBoolean("vibevoice_live_conversation", false))
    val liveConversation: StateFlow<Boolean> = _liveConversation.asStateFlow()

    fun setLiveConversation(enabled: Boolean) {
        _liveConversation.value = enabled
        prefs.edit().putBoolean("vibevoice_live_conversation", enabled).apply()
    }
    private var live: com.llmhub.llmhub.inference.LiveTranscription? = null

    private val _isLoadingModel = MutableStateFlow(false)
    val isLoadingModel: StateFlow<Boolean> = _isLoadingModel.asStateFlow()

    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()

    private val _isRecording = MutableStateFlow(false)
    val isRecording: StateFlow<Boolean> = _isRecording.asStateFlow()

    private val _isResponding = MutableStateFlow(false)
    val isResponding: StateFlow<Boolean> = _isResponding.asStateFlow()

    private val _loadError = MutableStateFlow<String?>(null)
    val loadError: StateFlow<String?> = _loadError.asStateFlow()

    private val _audioUri = MutableStateFlow<Uri?>(null)
    val audioUri: StateFlow<Uri?> = _audioUri.asStateFlow()

    private val _audioData = MutableStateFlow<ByteArray?>(null)
    val audioData: StateFlow<ByteArray?> = _audioData.asStateFlow()

    private val _liveResponseText = MutableStateFlow("")
    val liveResponseText: StateFlow<String> = _liveResponseText.asStateFlow()

    private val _conversationTurns = MutableStateFlow<List<VoiceTurn>>(emptyList())
    val conversationTurns: StateFlow<List<VoiceTurn>> = _conversationTurns.asStateFlow()

    private var respondJob: Job? = null
    /**
     * Native audio turns: after the reply, the model writes down what the user said (while the reply is
     * spoken and the engine is free), so later turns know the user's words, not just a placeholder.
     */
    private var heardJob: Job? = null
    private var sessionChatId: String = "vibevoice-${UUID.randomUUID()}"
    private var isSessionPrimed: Boolean = false

    private val asrService = com.llmhub.llmhub.inference.SpeechRecognitionService(application)
    private val asrMutex = Mutex()

    init {
        loadAvailableModels()
        loadSavedSettings()
    }

    private fun loadAvailableModels() {
        viewModelScope.launch {
            val context = getApplication<Application>()
            
            // Standard LLM models (not ASR, not embedding, not vision projectors)
            val allModels = ModelAvailabilityProvider.loadAvailableModels(context, includeAsr = false)
            val llmModels = allModels.filter {
                (it.category == "text" || it.category == "multimodal") &&
                !it.name.contains("Projector", ignoreCase = true)
            }
            _availableLlmModels.value = llmModels

            // ASR models
            val allWithAsr = ModelAvailabilityProvider.loadAvailableModels(context, includeAsr = true)
            val asrModels = allWithAsr.filter { it.category == "asr" }
            _availableAsrModels.value = asrModels

            // Check if required models are present
            val hasGemmaVoice = llmModels.any { it.hasNativeVoiceSupport() }
            val hasLlmAndAsr = llmModels.isNotEmpty() && asrModels.isNotEmpty()
            _hasRequiredModels.value = hasGemmaVoice || hasLlmAndAsr

            val savedModelName = prefs.getString("selected_model_name", null)
            if (savedModelName != null) {
                val saved = llmModels.find { it.name == savedModelName }
                if (saved != null) _selectedModel.value = saved
            }
            if (llmModels.isNotEmpty() && _selectedModel.value == null) {
                _selectedModel.value = llmModels.first()
            }

            _selectedModel.value?.let { restoreModelSettings(it) }

            val savedVoiceName = prefs.getString("selected_voice_model_name", null)
            if (savedVoiceName != null) {
                if (savedVoiceName == "gemma") {
                    _selectedVoiceModel.value = null
                } else {
                    val savedVoice = asrModels.find { it.name == savedVoiceName }
                    _selectedVoiceModel.value = savedVoice
                }
            } else {
                val currentLlm = _selectedModel.value
                if (currentLlm != null && currentLlm.hasNativeVoiceSupport()) {
                    _selectedVoiceModel.value = null
                } else {
                    _selectedVoiceModel.value = asrModels.firstOrNull()
                }
            }
        }
    }


    /**
     * The backend and NPU device this feature last used with [model] (saved per model: one model's choice never applies
     * to another), else the model's default.
     */
    private fun restoreBackendFor(model: LLMModel) {
        val saved = prefs.getString("selected_backend_${model.name}", null)?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
        _selectedBackend.value = when {
            model.isLiteRtLmGemma4_12B() -> LlmBackend.GPU
            !DeviceInfo.offersGpu(model) -> LlmBackend.CPU
            saved != null -> saved
            else -> model.defaultLlmBackend()
        }
        _selectedNpuDeviceId.value = if (_selectedBackend.value == LlmBackend.GPU && !model.isLiteRtLmGemma4_12B())
            prefs.getString("selected_npu_device_id_${model.name}", null) else null
    }

    /** [model]'s own backend, NPU device and thinking switch in VibeVoice. */
    private fun restoreModelSettings(model: LLMModel) {
        restoreBackendFor(model)
        _enableThinking.value = prefs.featureThinking(model, "enable_thinking_${model.name}", false)
    }

    private fun loadSavedSettings() {
        val defaultAsrBackend = if (DeviceInfo.isQualcommNpuSupported()) WhisperBackend.NPU else WhisperBackend.CPU
        val savedAsrBackendName = prefs.getString("selected_asr_backend", defaultAsrBackend.name)
        _selectedAsrBackend.value = try {
            WhisperBackend.valueOf(savedAsrBackendName ?: defaultAsrBackend.name)
        } catch (_: IllegalArgumentException) {
            defaultAsrBackend
        }
    }

    private fun saveSettings() {
        prefs.edit().apply {
            putString("selected_model_name", _selectedModel.value?.name)
            putString("selected_voice_model_name", _selectedVoiceModel.value?.name ?: "gemma")
            _selectedModel.value?.let { model ->
                putString("selected_backend_${model.name}", _selectedBackend.value.name)
                putString("selected_npu_device_id_${model.name}", _selectedNpuDeviceId.value)
                putFeatureThinking(model, "enable_thinking_${model.name}", _enableThinking.value)
            }
            putString("selected_asr_backend", _selectedAsrBackend.value.name)
            apply()
        }
    }

    fun selectModel(model: LLMModel) {
        if (_isModelLoaded.value) unloadModel()
        _selectedModel.value = model
        restoreModelSettings(model)

        if (!model.hasNativeVoiceSupport() && _selectedVoiceModel.value == null) {
            _selectedVoiceModel.value = _availableAsrModels.value.firstOrNull()
        }
        saveSettings()
        clearConversation()
    }

    fun selectVoiceModel(voiceModel: LLMModel?) {
        if (_isModelLoaded.value) unloadModel()
        _selectedVoiceModel.value = voiceModel
        saveSettings()
        clearConversation()
    }

    fun selectBackend(backend: LlmBackend, deviceId: String? = null) {
        if (_isModelLoaded.value) unloadModel()
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        saveSettings()
        clearConversation()
    }

    fun setEnableThinking(enabled: Boolean) {
        _enableThinking.value = enabled
        saveSettings()
        // Read per request, so a loaded model picks it up on the next reply.
        _selectedModel.value?.let { if (_isModelLoaded.value) applyGenerationParameters(it) }
    }

    private fun applyGenerationParameters(model: LLMModel) {
        val isMuseGlimmer = model.name.contains("Muse Glimmer", ignoreCase = true) || model.name.contains("muse-glimmer", ignoreCase = true)
        val isGranite42 = model.name.contains("granite-4.2", ignoreCase = true) || model.name.contains("granite 4.2", ignoreCase = true)
        val useThinking = when {
            model.name.contains("Gemma-4", ignoreCase = true) || isMuseGlimmer || isGranite42 -> false
            model.isLfm3() -> _enableThinking.value
            else -> null
        }
        inferenceService.setGenerationParameters(null, null, null, null, enableThinking = useThinking, contextWindow = minOf(model.contextWindowSize, 4096))
    }

    fun selectAsrBackend(backend: WhisperBackend) {
        if (_isModelLoaded.value) unloadModel()
        _selectedAsrBackend.value = backend
        saveSettings()
        clearConversation()
    }

    fun setAudioUri(uri: Uri?) {
        _audioUri.value = uri
        _audioData.value = null
    }

    fun setAudioData(data: ByteArray?) {
        _audioData.value = data
        if (data != null) _audioUri.value = null
    }

    fun setRecording(recording: Boolean) {
        _isRecording.value = recording
    }

    fun setLiveEnabled(enabled: Boolean) {
        _liveEnabled.value = enabled
        prefs.edit().putBoolean("live_transcription", enabled).apply()
    }

    /**
     * Called when listening starts. True when the user's words are transcribed as they speak (feed the
     * microphone with [feedLive], end with [finishLiveTurn] or [cancelLive]); false when the recording is
     * transcribed after it stops.
     */
    fun startLive(): Boolean {
        cancelLive()
        if (!_liveEnabled.value || !_isModelLoaded.value || !com.llmhub.llmhub.data.AsrModels.supportsLive(_selectedVoiceModel.value)) return false
        live = asrService.startLive { text -> _transcription.value = text } ?: return false
        _transcription.value = ""
        return true
    }

    /** Microphone audio (16 kHz mono PCM16) for the live transcription, from the recording thread. */
    fun feedLive(pcm16Bytes: ByteArray) {
        live?.feed(pcm16Bytes)
    }

    /**
     * The user stopped speaking: their live transcript is sent as the turn, with no second pass over the
     * audio. False when no live transcription was running, so the caller sends the recording instead.
     */
    fun finishLiveTurn(): Boolean {
        val session = live ?: return false
        live = null
        // Responding from this moment, so hands-free listening doesn't re-arm while the transcript finishes.
        _isResponding.value = true
        viewModelScope.launch {
            sendVoiceTurn(transcriptOverride = session.finish().trim())
        }
        return true
    }

    /** Drops a live transcription (manual stop, a clip too short to send). */
    fun cancelLive() {
        live?.cancel()
        live = null
    }

    fun clearError() {
        _loadError.value = null
    }

    fun loadModel() {
        val model = _selectedModel.value ?: return
        if (_isLoadingModel.value || _isModelLoaded.value) return

        viewModelScope.launch {
            _isLoadingModel.value = true
            _loadError.value = null
            try {
                val voiceModel = _selectedVoiceModel.value
                val isUsingAsr = voiceModel != null
                val disableAudio = isUsingAsr
                (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)
                applyGenerationParameters(model)
                com.llmhub.llmhub.data.ModelPreferences.activeScope = com.llmhub.llmhub.data.ConfigScope.VIBE_VOICE
                inferenceService.loadModel(
                    model = model,
                    preferredBackend = _selectedBackend.value,
                    disableVision = true,
                    disableAudio = disableAudio,
                    deviceId = _selectedNpuDeviceId.value
                )
                
                if (isUsingAsr && voiceModel != null) {
                    val loaded = asrMutex.withLock { asrService.loadModel(voiceModel, _selectedAsrBackend.value) }
                    if (!loaded) {
                        throw Exception("Failed to load speech recognition model: ${voiceModel.name}")
                    }
                }
                
                _isModelLoaded.value = true
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Failed to load model"
                _isModelLoaded.value = false
                try {
                    asrMutex.withLock { asrService.release() }
                } catch (_: Exception) {}
            } finally {
                _isLoadingModel.value = false
            }
        }
    }

    fun unloadModel() {
        viewModelScope.launch {
            try {
                respondJob?.cancel()
                heardJob?.cancel()
                cancelLive()
                _transcription.value = ""
                asrMutex.withLock {
                    asrService.release()
                }
                inferenceService.unloadModel()
                _isModelLoaded.value = false
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Failed to unload model"
            }
        }
    }

    fun cancelResponse() {
        respondJob?.cancel()
        respondJob = null
        _isResponding.value = false
        _liveResponseText.value = ""
        _transcription.value = ""

        // Ensure the underlying MediaPipe generation is also cancelled so it cannot resume later.
        viewModelScope.launch {
            try {
                inferenceService.resetChatSession(sessionChatId)
                isSessionPrimed = false
            } catch (_: Exception) {
                // Best-effort cancel.
            }
        }
    }

    /**
     * [transcriptOverride] replaces the recorded audio + ASR step with a transcript that is already known:
     * the live transcription's result ([finishLiveTurn]) or the debug screenshot hook's fixed text (see
     * ScreenshotHooks.vibeVoiceTranscript). The rest of the turn (LLM reply, streaming, spoken reply) is the
     * normal ASR path.
     */
    fun sendVoiceTurn(audioUri: Uri? = null, transcriptOverride: String? = null) {
        val model = _selectedModel.value ?: run { _isResponding.value = false; return }
        respondJob?.cancel()
        _isResponding.value = true

        respondJob = viewModelScope.launch {
            _isResponding.value = true
            _liveResponseText.value = ""
            _transcription.value = ""

            try {
                // The previous audio turn's words must be in the history before this prompt is built.
                heardJob?.join()
                val uriToUse = audioUri ?: _audioUri.value
                val audioBytes = if (transcriptOverride != null) ByteArray(0) else (_audioData.value ?: (uriToUse?.let { readAudioBytes(it) })
                    ?: throw IllegalStateException("Unable to read audio input"))

                val turnId = UUID.randomUUID().toString()
                _conversationTurns.value = _conversationTurns.value + VoiceTurn(
                    id = turnId,
                    userText = "",
                    assistantText = ""
                )

                if (transcriptOverride != null || asrService.isLoaded) {
                    val transcription = transcriptOverride ?: run {
                        val pcm16Wav = AudioConversionUtils.float32WavToPcm16Wav(audioBytes)
                        val pcm16Raw = if (pcm16Wav.size > 44) pcm16Wav.copyOfRange(44, pcm16Wav.size) else pcm16Wav
                        android.util.Log.d("VibeVoiceViewModel", "ASR transcribe: input=${audioBytes.size}B → pcm16=${pcm16Raw.size}B")
                        try {
                            val result = withContext(Dispatchers.IO) {
                                asrMutex.withLock {
                                    asrService.transcribe(pcm16Raw)
                                }
                            }
                            result ?: throw Exception("ASR Transcription failed")
                        } catch (e: Exception) {
                            throw e
                        }
                    }

                    _transcription.value = transcription

                    if (transcription.isBlank()) {
                        // Hands-free: a noise the recognizer found no words in. Listen again without replying.
                        _conversationTurns.value = _conversationTurns.value.filterNot { it.id == turnId }
                        return@launch
                    }

                    // Update userText for the current turn
                    _conversationTurns.value = _conversationTurns.value.map {
                        if (it.id == turnId) it.copy(userText = transcription) else it
                    }

                    // Build multi-turn prompt from history
                    val sb = StringBuilder("system: $VIBEVOICE_SYSTEM_PROMPT")
                    for (turn in _conversationTurns.value) {
                        val uText = turn.userText
                        if (uText.isNotBlank()) {
                            sb.append("\n\nuser: $uText")
                        }
                        val aText = turn.assistantText
                        if (aText.isNotBlank() && turn.id != turnId) {
                            sb.append("\n\nassistant: $aText")
                        }
                    }
                    val turnPrompt = sb.toString()

                    android.util.Log.d("VibeVoiceViewModel", "ASR Transcription: $transcription -> LLM Prompt: $turnPrompt")

                    val responseFlow = inferenceService.generateResponseStreamWithSession(
                        prompt = turnPrompt,
                        model = model,
                        chatId = sessionChatId,
                        images = emptyList(),
                        audioData = null,
                        webSearchEnabled = false
                    )

                    responseFlow.collect { token ->
                        if (token.isNotEmpty()) {
                            _liveResponseText.value += token
                            _conversationTurns.value = _conversationTurns.value.map {
                                if (it.id == turnId) it.copy(assistantText = _liveResponseText.value) else it
                            }
                        }
                    }
                } else {
                    // Native Gemma voice input
                    _conversationTurns.value = _conversationTurns.value.map {
                        if (it.id == turnId) it.copy(userText = VOICE_TURN_PROMPT) else it
                    }

                    // Build multi-turn prompt from history
                    val sb = StringBuilder("system: $VIBEVOICE_SYSTEM_PROMPT")
                    for (turn in _conversationTurns.value) {
                        val uText = turn.userText
                        if (uText.isNotBlank()) {
                            sb.append("\n\nuser: $uText")
                        }
                        val aText = turn.assistantText
                        if (aText.isNotBlank() && turn.id != turnId) {
                            sb.append("\n\nassistant: $aText")
                        }
                    }
                    val turnPrompt = sb.toString()

                    val responseFlow = inferenceService.generateResponseStreamWithSession(
                        prompt = turnPrompt,
                        model = model,
                        chatId = sessionChatId,
                        images = emptyList(),
                        audioData = audioBytes,
                        webSearchEnabled = false
                    )

                    responseFlow.collect { token ->
                        if (token.isNotEmpty()) {
                            _liveResponseText.value += token
                            _conversationTurns.value = _conversationTurns.value.map {
                                if (it.id == turnId) it.copy(assistantText = _liveResponseText.value) else it
                            }
                        }
                    }
                }

                val cleaned = sanitizeVoiceResponse(_liveResponseText.value)
                val finalReply = if (cleaned.isBlank() || isPromptEcho(cleaned)) {
                    VOICE_FALLBACK_REPLY
                } else {
                    cleaned
                }

                _liveResponseText.value = finalReply
                _conversationTurns.value = _conversationTurns.value.map {
                    if (it.id == turnId) it.copy(assistantText = finalReply) else it
                }
                if (transcriptOverride == null && !asrService.isLoaded) {
                    heardJob = viewModelScope.launch { writeDownAudioTurn(turnId, audioBytes, model) }
                }
            } catch (_: CancellationException) {
                // Ignore cancellations.
            } catch (e: Exception) {
                // Keep one ongoing session for normal turns, but recover automatically if context is full.
                if (isContextLimitError(e)) {
                    try {
                        inferenceService.resetChatSession(sessionChatId)
                    } catch (_: Exception) {
                        // Best-effort reset.
                    }
                    sessionChatId = "vibevoice-${UUID.randomUUID()}"
                    isSessionPrimed = false
                    _loadError.value = "Session context reached limit. Started a fresh voice session."
                } else {
                    _loadError.value = e.message ?: "Voice chat failed"
                }
            } finally {
                _isResponding.value = false
            }
        }
    }

    /** Replaces an audio turn's placeholder with the user's words, transcribed by the loaded model. */
    private suspend fun writeDownAudioTurn(turnId: String, audioBytes: ByteArray, model: LLMModel) {
        try {
            val sb = StringBuilder()
            inferenceService.generateResponseStreamWithSession(
                prompt = "Transcribe this audio.",
                model = model,
                chatId = "$sessionChatId-heard",
                images = emptyList(),
                audioData = audioBytes,
                webSearchEnabled = false
            ).collect { sb.append(it) }
            val heard = sanitizeVoiceResponse(sb.toString()).trim()
            android.util.Log.d("VibeVoiceViewModel", "Audio turn written down: ${heard.length} characters")
            if (heard.isNotEmpty()) {
                _conversationTurns.value = _conversationTurns.value.map {
                    if (it.id == turnId) it.copy(userText = heard) else it
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            android.util.Log.w("VibeVoiceViewModel", "Could not write down the audio turn: ${e.message}")
        }
    }

    fun clearCurrentAudioInput() {
        _audioData.value = null
        _audioUri.value = null
    }

    fun clearConversation() {
        heardJob?.cancel()
        _conversationTurns.value = emptyList()
        _liveResponseText.value = ""
        sessionChatId = "vibevoice-${UUID.randomUUID()}"
        isSessionPrimed = false
    }

    private fun isContextLimitError(error: Throwable): Boolean {
        val msg = (error.message ?: "").lowercase()
        return msg.contains("out_of_range") ||
            msg.contains("context") ||
            msg.contains("token") ||
            msg.contains("exceed") ||
            msg.contains("capacity") ||
            msg.contains("limit")
    }

    private fun sanitizeVoiceResponse(raw: String): String {
        if (raw.isBlank()) return ""
        var cleaned = raw
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\\n", "\n")
            .trim()

        cleaned = cleaned.replaceFirst(Regex("^(assistant|system|user)\\s*:\\s*", RegexOption.IGNORE_CASE), "")
        cleaned = cleaned.replace(Regex("\n{3,}"), "\n\n").trim()

        return cleaned
    }

    private fun isPromptEcho(text: String): Boolean {
        val t = text.lowercase().trim()
        if (t.isBlank()) return true
        if (t == "assistant" || t == "user" || t == "system") return true
        if (t.startsWith("listen to the audio")) return true
        if (t.startsWith("the user just spoke in audio")) return true
        return false
    }

    private suspend fun readAudioBytes(uri: Uri): ByteArray? {
        val app = getApplication<Application>()
        return AudioConversionUtils.convertUriToFloat32Wav(app, uri)
    }

}
