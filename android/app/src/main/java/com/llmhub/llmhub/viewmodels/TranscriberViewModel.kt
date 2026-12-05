package com.llmhub.llmhub.viewmodels

import com.llmhub.llmhub.data.isLfm3Omni

import com.llmhub.llmhub.data.hasDownloadedVisionProjector

import com.llmhub.llmhub.data.isLfm3Speech

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.inference.InferenceService
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.utils.AudioConversionUtils
import com.llmhub.llmhub.inference.LlmBackend
import java.util.UUID
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.Job
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.inference.WhisperBackend
import java.nio.ByteBuffer
import java.nio.ByteOrder

class TranscriberViewModel(application: Application) : AndroidViewModel(application) {
    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val prefs = application.getSharedPreferences("transcriber_prefs", android.content.Context.MODE_PRIVATE)
    private val asrService = com.llmhub.llmhub.inference.SpeechRecognitionService(application)
    /** LFM3 Audio / Omni write the audio down in their own speech recognition mode (llmhub_voice.h). */
    private var speechSession: com.llmhub.llmhub.inference.LlamaCppVoiceSession? = null
    private val asrMutex = Mutex()
    
    // Model selection state
    private val _availableModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableModels: StateFlow<List<LLMModel>> = _availableModels.asStateFlow()
    
    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()
    
    private val _selectedBackend = MutableStateFlow(LlmBackend.CPU)
    val selectedBackend: StateFlow<LlmBackend> = _selectedBackend.asStateFlow()

    // Optional selected NPU device id when user chooses NPU for GGUF
    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()

    private val _selectedAsrBackend = MutableStateFlow(
        if (DeviceInfo.isQualcommNpuSupported()) WhisperBackend.NPU else WhisperBackend.CPU
    )
    val selectedAsrBackend: StateFlow<WhisperBackend> = _selectedAsrBackend.asStateFlow()
    
    // Loading states
    private val _isLoadingModel = MutableStateFlow(false)
    val isLoadingModel: StateFlow<Boolean> = _isLoadingModel.asStateFlow()
    
    private val _isTranscribing = MutableStateFlow(false)
    val isTranscribing: StateFlow<Boolean> = _isTranscribing.asStateFlow()
    private var transcribeJob: Job? = null
    
    private val _isRecording = MutableStateFlow(false)
    val isRecording: StateFlow<Boolean> = _isRecording.asStateFlow()
    
    private val _loadError = MutableStateFlow<String?>(null)
    val loadError: StateFlow<String?> = _loadError.asStateFlow()
    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()
    
    // Audio input/output
    private val _audioUri = MutableStateFlow<Uri?>(null)
    val audioUri: StateFlow<Uri?> = _audioUri.asStateFlow()
    private val _audioData = MutableStateFlow<ByteArray?>(null)
    val audioData: StateFlow<ByteArray?> = _audioData.asStateFlow()
    
    private val _transcriptionText = MutableStateFlow("")
    val transcriptionText: StateFlow<String> = _transcriptionText.asStateFlow()
    
    private val _transcriptionHistory = MutableStateFlow<List<TranscriptionSession>>(emptyList())
    val transcriptionHistory: StateFlow<List<TranscriptionSession>> = _transcriptionHistory.asStateFlow()

    /** Transcribe while recording (models where [com.llmhub.llmhub.data.AsrModels.supportsLive]). */
    private val _liveEnabled = MutableStateFlow(prefs.getBoolean("live_transcription", false))

    /**
     * The live switch is saved per model, like every other model setting. LFM3 Audio starts on; a speech recognizer
     * starts from the switch that used to be shared by all models ("live_transcription"), so nobody's choice changes.
     */
    private fun liveSettingKey(model: LLMModel?) = "live_transcription_${model?.name.orEmpty()}"
    private fun liveDefault(model: LLMModel?) =
        if (model?.isLfm3Speech() == true) true else prefs.getBoolean("live_transcription", false)
    private fun restoreLive(model: LLMModel?) {
        _liveEnabled.value = prefs.getBoolean(liveSettingKey(model), liveDefault(model))
    }
    val liveEnabled: StateFlow<Boolean> = _liveEnabled.asStateFlow()
    private var live: com.llmhub.llmhub.inference.LiveTranscription? = null
    
    init {
        loadAvailableModels()
        loadSavedSettings()
    }
    
    private fun loadAvailableModels() {
        viewModelScope.launch {
            val context = getApplication<Application>()
            val allModels = ModelAvailabilityProvider.loadAvailableModels(context, includeAsr = true)
            // LFM3 Audio / Omni hear only through their projector (the vision toggle's check).
            val audioModels = allModels.filter {
                it.supportsAudio && it.category != "tts" && (!it.isLfm3Speech() || it.hasDownloadedVisionProjector(context))
            }
            _availableModels.value = audioModels

            // restore selected model by name
            val savedModelName = prefs.getString("selected_model_name", null)
            if (savedModelName != null) {
                val saved = audioModels.find { it.name == savedModelName }
                if (saved != null) _selectedModel.value = saved
            }
            if (audioModels.isNotEmpty() && _selectedModel.value == null) {
                _selectedModel.value = audioModels.first()
            }
            _selectedModel.value?.let { restoreBackendFor(it) }
            restoreLive(_selectedModel.value)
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
            _selectedModel.value?.name?.let { name ->
                putString("selected_backend_$name", _selectedBackend.value.name)
                putString("selected_npu_device_id_$name", _selectedNpuDeviceId.value)
            }
            putString("selected_asr_backend", _selectedAsrBackend.value.name)
            apply()
        }
    }
    
    fun selectModel(model: LLMModel) {
        // Unload current model before switching
        if (_isModelLoaded.value) {
            unloadModel()
        }

        _selectedModel.value = model
        restoreBackendFor(model)
        restoreLive(model)
        saveSettings()
    }
    
    fun selectBackend(backend: LlmBackend, deviceId: String? = null) {
        if (_isModelLoaded.value) unloadModel()
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        saveSettings()
    }

    fun setLiveEnabled(enabled: Boolean) {
        _liveEnabled.value = enabled
        prefs.edit().putBoolean(liveSettingKey(_selectedModel.value), enabled).apply()
    }

    /**
     * Called when recording starts. True when the recording is transcribed as it is made (feed it with
     * [feedLive], end it with [finishLive]); false when it is transcribed after it stops.
     */
    fun startLive(): Boolean {
        live?.cancel()
        live = null
        if (!_liveEnabled.value || !_isModelLoaded.value || !supportsLive(_selectedModel.value)) return false
        transcribeJob?.cancel()
        _transcriptionText.value = ""
        val session = speechSession
        live = if (session != null) {
            // LFM3 Audio's LiveASR: each piece of text adds to what is shown.
            session.startLiveTranscription(viewModelScope) { piece -> _transcriptionText.value += piece }
        } else {
            asrService.startLive { text -> _transcriptionText.value = text } ?: return false
        }
        return true
    }

    /**
     * Models that transcribe while recording: the live speech recognizers, and LFM3 Audio (LiveASR, English). LFM3
     * Omni has no live mode: it writes the recording down after it stops.
     */
    /** The longest recording of the loaded LFM3 speech model (lfm3AudioLimitMs), from the context it was loaded with. */
    fun lfm3RecordLimitMs(): Long = com.llmhub.llmhub.data.lfm3AudioLimitMs(inferenceService.getLoadedContextSize())

    fun supportsLive(model: LLMModel?): Boolean =
        com.llmhub.llmhub.data.AsrModels.supportsLive(model) || (model != null && model.isLfm3Speech() && !model.isLfm3Omni())

    /** Microphone audio (16 kHz mono PCM16) for the live transcription, from the recording thread. */
    fun feedLive(pcm16Bytes: ByteArray) {
        live?.feed(pcm16Bytes)
    }

    /**
     * Recording stopped: the live transcript becomes the result, with no second pass over the audio. False
     * when no live transcription was running, so the caller transcribes the recording instead.
     */
    fun finishLive(): Boolean {
        val session = live ?: return false
        live = null
        transcribeJob = viewModelScope.launch {
            _isTranscribing.value = true
            try {
                val text = session.finish().trim()
                if (text.isNotEmpty()) {
                    _transcriptionHistory.value = _transcriptionHistory.value + TranscriptionSession(text = text)
                }
                _transcriptionText.value = ""
            } finally {
                _isTranscribing.value = false
            }
        }
        return true
    }

    /** Drops a live transcription without keeping its text. */
    fun cancelLive() {
        live?.cancel()
        live = null
    }

    fun selectAsrBackend(backend: WhisperBackend) {
        if (_isModelLoaded.value) unloadModel()
        _selectedAsrBackend.value = backend
        saveSettings()
    }
    
    fun setAudioUri(uri: Uri?) {
        _audioUri.value = uri
        _audioData.value = null
    }
    
    fun setRecording(recording: Boolean) {
        _isRecording.value = recording
    }
    fun setAudioData(data: ByteArray?) {
        _audioData.value = data
        if (data != null) _audioUri.value = null
    }
    
    fun clearError() {
        _loadError.value = null
    }
    
    fun loadModel() {
        val model = _selectedModel.value ?: return
        
        // Prevent concurrent loads
        if (_isLoadingModel.value || _isModelLoaded.value) {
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
                if (model.category == "asr") {
                    val loaded = asrMutex.withLock { asrService.loadModel(model, _selectedAsrBackend.value) }
                    if (loaded) {
                        _isModelLoaded.value = true
                    } else {
                        throw Exception("Failed to load speech recognition model: ${model.name}")
                    }
                } else {
                    // Load model with audio modality enabled
                    (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)
                    inferenceService.setGenerationParameters(null, null, null, null, enableThinking = if (model.name.contains("Gemma-4", ignoreCase = true)) false else null)
                    com.llmhub.llmhub.data.ModelPreferences.activeScope = com.llmhub.llmhub.data.ConfigScope.TRANSCRIBER
                    if (model.isLfm3Speech()) {
                        // Room for a long recording: the whole clip goes in at once (about 12.5 positions a second),
                        // 8K is about 10 minutes.
                        inferenceService.setGenerationParameters(null, null, null, null, enableThinking = null,
                            contextWindow = minOf(model.contextWindowSize, 8192))
                    }
                    inferenceService.loadModel(
                        model = model,
                        preferredBackend = _selectedBackend.value,
                        disableVision = true,  // Only audio, no vision
                        disableAudio = false,  // Enable audio
                        deviceId = _selectedNpuDeviceId.value
                    )
                    if (model.isLfm3Speech()) {
                        speechSession = (inferenceService as? UnifiedInferenceService)?.openVoiceSession("")
                            ?: throw Exception(getApplication<Application>().getString(com.llmhub.llmhub.R.string.voice_model_needs_projector, model.name))
                    }
                    _isModelLoaded.value = true
                }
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
            try {
                transcribeJob?.cancel()
                live?.cancel()
                live = null
                asrMutex.withLock {
                    asrService.release()
                }
                speechSession?.let { it.stop(); it.close() }
                speechSession = null
                inferenceService.unloadModel()
                _isModelLoaded.value = false
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Failed to unload model"
            }
        }
    }
    
    fun cancelTranscription() {
        speechSession?.stop()
        transcribeJob?.cancel()
        transcribeJob = null
        _isTranscribing.value = false
    }
    
    fun transcribe(audioUri: Uri? = null) {
        val model = _selectedModel.value ?: return
        transcribeJob?.cancel()
        
        transcribeJob = viewModelScope.launch {
            _isTranscribing.value = true
            _transcriptionText.value = ""
            
            try {
                val uriToUse = audioUri ?: _audioUri.value
                val audioBytes = _audioData.value ?: (uriToUse?.let { readAudioBytes(it) })
                    ?: throw IllegalStateException("Unable to read audio input")
                
                if (model.category == "asr") {
                    val pcm16Wav = AudioConversionUtils.float32WavToPcm16Wav(audioBytes)
                    android.util.Log.d("TranscriberViewModel", "ASR batch: input=${audioBytes.size}B float32WAV → pcm16WAV=${pcm16Wav.size}B")
                    // Strip WAV header (44 bytes) to get raw PCM16 bytes for the speech recognizer
                    val pcm16Raw = if (pcm16Wav.size > 44) pcm16Wav.copyOfRange(44, pcm16Wav.size) else pcm16Wav
                    android.util.Log.d("TranscriberViewModel", "ASR batch: model=${model.name}, pcmBytes=${pcm16Raw.size}B")

                    val transcript = withContext(Dispatchers.IO) {
                        asrMutex.withLock {
                            asrService.transcribe(pcm16Raw)
                        }
                    }
                    android.util.Log.d("TranscriberViewModel", "ASR batch result: transcript='$transcript'")
                    if (!transcript.isNullOrEmpty()) {
                        _transcriptionText.value = transcript
                    } else {
                        throw Exception("ASR Transcription returned empty result")
                    }
                } else if (speechSession != null) {
                    // LFM3 Audio / Omni: the whole recording, with the ASR prompt LiquidAI documents; the text shows
                    // as the model writes it.
                    val pcm = AudioConversionUtils.float32WavToFloats(audioBytes)
                    speechSession!!.transcribe(pcm) { piece -> _transcriptionText.value += piece }
                        ?: throw Exception("Transcription failed")
                    _transcriptionText.value = _transcriptionText.value.trim()
                } else {
                    val prompt = """You are a professional transcriber.
Transcribe the audio content exactly as spoken.
Include proper punctuation and formatting.
Do not add any commentary or explanations.""".trimIndent()
                    
                    val chatId = "transcriber-${UUID.randomUUID()}"

                    val responseFlow = inferenceService.generateResponseStreamWithSession(
                        prompt = prompt,
                        model = model,
                        chatId = chatId,
                        images = emptyList(),
                        audioData = audioBytes,
                        webSearchEnabled = false
                    )

                    responseFlow.collect { token ->
                        if (token.isNotEmpty()) {
                            _transcriptionText.value += token
                        }
                    }
                }
                val finalResult = _transcriptionText.value.trim()
                if (finalResult.isNotEmpty()) {
                    _transcriptionHistory.value = _transcriptionHistory.value + TranscriptionSession(text = finalResult)
                }
                _transcriptionText.value = ""
            } catch (_: CancellationException) {
                // ignore cancel
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Transcription failed"
            } finally {
                _isTranscribing.value = asrMutex.isLocked
            }
        }
    }

    private suspend fun readAudioBytes(uri: Uri): ByteArray? {
        val app = getApplication<Application>()
        return AudioConversionUtils.convertUriToFloat32Wav(app, uri)
    }

}

data class TranscriptionSession(
    val id: String = java.util.UUID.randomUUID().toString(),
    val text: String,
    val timestamp: Long = System.currentTimeMillis()
)
