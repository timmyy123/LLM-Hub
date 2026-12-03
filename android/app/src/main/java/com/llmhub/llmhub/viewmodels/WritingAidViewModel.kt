package com.llmhub.llmhub.viewmodels

import android.app.Application
import android.content.Context
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.isGemma4GgufThinking
import com.llmhub.llmhub.data.featureThinking
import com.llmhub.llmhub.data.putFeatureThinking
import com.llmhub.llmhub.data.effectiveContextWindow
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.data.ModelConfig
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.inference.LlmBackend
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class WritingAidViewModel(application: Application) : AndroidViewModel(application) {
    
    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val prefs = application.getSharedPreferences("writing_aid_prefs", Context.MODE_PRIVATE)
    private val modelPrefs = ModelPreferences(application, com.llmhub.llmhub.data.ConfigScope.WRITING_AID)

    private var lastAppliedModelName: String? = null
    private var lastAppliedConfig: ModelConfig? = null
    
    private var processingJob: Job? = null
    
    private val _availableModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableModels: StateFlow<List<LLMModel>> = _availableModels.asStateFlow()
    
    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()
    
    private val _selectedBackend = MutableStateFlow<LlmBackend?>(null)
    val selectedBackend: StateFlow<LlmBackend?> = _selectedBackend.asStateFlow()
    
    private val _selectedMode = MutableStateFlow(WritingMode.FRIENDLY)
    val selectedMode: StateFlow<WritingMode> = _selectedMode.asStateFlow()
    
    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()
    
    private val _isLoading = MutableStateFlow(false)
    val isLoading: StateFlow<Boolean> = _isLoading.asStateFlow()
    
    private val _isProcessing = MutableStateFlow(false)
    val isProcessing: StateFlow<Boolean> = _isProcessing.asStateFlow()
    
    private val _outputText = MutableStateFlow("")
    val outputText: StateFlow<String> = _outputText.asStateFlow()
    
    private val _errorMessage = MutableStateFlow<String?>(null)
    val errorMessage: StateFlow<String?> = _errorMessage.asStateFlow()
    
    private val _enableThinking = MutableStateFlow(true)
    val enableThinking: StateFlow<Boolean> = _enableThinking.asStateFlow()

    private val _selectedNGpuLayers = MutableStateFlow<Int?>(null)
    val selectedNGpuLayers: StateFlow<Int?> = _selectedNGpuLayers.asStateFlow()
    private val _selectedMaxTokens = MutableStateFlow(4096)
    val selectedMaxTokens: StateFlow<Int> = _selectedMaxTokens.asStateFlow()
    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()
    private var pendingSavedModelName: String? = null

    init {
        loadSavedSettings()
        loadAvailableModels()
        viewModelScope.launch {
            _selectedModel.collect { _enableThinking.value = prefs.featureThinking(it, "enable_thinking", true) }
        }
    }
    
    private fun loadSavedSettings() {
        // Restore writing mode
        val savedModeName = prefs.getString("selected_mode", WritingMode.FRIENDLY.name)
        _selectedMode.value = try {
            WritingMode.valueOf(savedModeName ?: WritingMode.FRIENDLY.name)
        } catch (_: IllegalArgumentException) {
            WritingMode.FRIENDLY
        }

        // Restore selected model by name
        pendingSavedModelName = prefs.getString("selected_model_name", null)
    }
    
    private fun saveSettings() {
        prefs.edit().apply {
            putString("selected_model_name", _selectedModel.value?.name)
            putString("selected_mode", _selectedMode.value.name)
            apply()
        }
    }
    
    private fun loadAvailableModels() {
        viewModelScope.launch {
            val context = getApplication<Application>()
            val available = ModelAvailabilityProvider.loadAvailableModels(context)
                .filter { it.category != "embedding" && it.category != "tts" && it.category != "asr" && !it.name.contains("Projector", ignoreCase = true) }
            _availableModels.value = available
            if (_selectedModel.value == null) {
                val modelToSelect = pendingSavedModelName?.let { savedName ->
                    available.find { it.name == savedName }
                } ?: available.firstOrNull()
                modelToSelect?.let {
                    _selectedModel.value = it
                    // The lazy load uses exactly what was last used with this model.
                    restoreModelSettings(it)
                }
                pendingSavedModelName = null
            }
        }
    }
    
    fun selectModel(model: LLMModel) {
        // Unload current model before switching
        if (_isModelLoaded.value) {
            unloadModel()
        }
        
        _selectedModel.value = model
        _isModelLoaded.value = false
        
        restoreModelSettings(model)

        saveSettings()
    }

    /**
     * Backend, NPU device, context window and GPU layers last used with [model] in Writing Aid; the defaults only for a
     * model never used here. Gemma-4 12B LiteRT-LM always runs on the GPU.
     */
    private fun restoreModelSettings(model: LLMModel) {
        val savedBackend = prefs.getString("backend_${model.name}", null)
            ?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
        _selectedBackend.value = when {
            model.isLiteRtLmGemma4_12B() -> LlmBackend.GPU
            savedBackend != null -> savedBackend
            else -> model.defaultLlmBackend()
        }
        _selectedNpuDeviceId.value = if (model.isLiteRtLmGemma4_12B() || savedBackend == null) null
            else prefs.getString("npu_device_${model.name}", null)
        _selectedMaxTokens.value = prefs.getInt("max_tokens_${model.name}", com.llmhub.llmhub.data.defaultConfigForModel(model).contextWindow)
        _selectedNGpuLayers.value = prefs.getInt("n_gpu_layers_${model.name}", -1).takeIf { it >= 0 }
    }
    
    fun selectBackend(backend: LlmBackend, deviceId: String? = null) {
        // Unload current model before switching backend
        if (_isModelLoaded.value) {
            unloadModel()
        }
        
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        _isModelLoaded.value = false
        _selectedModel.value?.let { model ->
            prefs.edit().putString("backend_${model.name}", backend.name)
                .apply { if (deviceId != null) putString("npu_device_${model.name}", deviceId) else remove("npu_device_${model.name}") }
                .apply()
        }
        saveSettings()
    }
    
    fun selectMode(mode: WritingMode) {
        _selectedMode.value = mode
        saveSettings()
    }
    
    fun setEnableThinking(enabled: Boolean) {
        _enableThinking.value = enabled
        prefs.edit().putFeatureThinking(_selectedModel.value, "enable_thinking", enabled).apply()
    }

    /** A new context window takes effect on the next load, so the loaded model is unloaded (as other settings do). */
    fun setMaxTokens(maxTokens: Int) {
        val cap = _selectedModel.value?.effectiveContextWindow(getApplication<Application>()) ?: 4096
        val value = maxTokens.coerceIn(1, cap)
        if (value == _selectedMaxTokens.value) return
        if (_isModelLoaded.value) unloadModel()
        _selectedMaxTokens.value = value
        _selectedModel.value?.let { prefs.edit().putInt("max_tokens_${it.name}", value).apply() }
    }

    fun setNGpuLayers(n: Int) {
        if (n == _selectedNGpuLayers.value) return
        if (_isModelLoaded.value) unloadModel()
        _selectedNGpuLayers.value = n
        _selectedModel.value?.let { prefs.edit().putInt("n_gpu_layers_${it.name}", n).apply() }
    }

    /** Thinking for [model]: off for the models whose rewrites should not think, otherwise the switch. */
    private fun effectiveThinking(model: LLMModel): Boolean =
        if ((model.name.contains("Gemma-4", ignoreCase = true) && !model.isGemma4GgufThinking()) || model.name.contains("Muse Glimmer", ignoreCase = true) || model.name.contains("muse-glimmer", ignoreCase = true) || model.name.contains("granite-4.2", ignoreCase = true) || model.name.contains("granite 4.2", ignoreCase = true)) false else _enableThinking.value

    suspend fun loadModelInternal() {
        val model = _selectedModel.value ?: return
        if (_isModelLoaded.value && lastAppliedModelName == model.name && lastAppliedConfig != null) {
            Log.d("WritingAidVM", "Skipping reload — model already loaded with same config")
            return
        }
        _isLoading.value = true
        _errorMessage.value = null
        try {
            // Exactly the context the settings sheet shows: this model's saved value clamped to its limit.
            val contextCap = withContext(Dispatchers.IO) { model.effectiveContextWindow(getApplication<Application>()) }
            val contextWindow = _selectedMaxTokens.value.coerceIn(1, contextCap)
            if (contextWindow != _selectedMaxTokens.value) {
                _selectedMaxTokens.value = contextWindow
                prefs.edit().putInt("max_tokens_${model.name}", contextWindow).apply()
            }
            inferenceService.unloadModel()
            val success = com.llmhub.llmhub.data.loadModelWithSavedConfig(
                model = model,
                modelPrefs = modelPrefs,
                inferenceService = inferenceService,
                disableVisionOverride = false,
                disableAudioOverride = false,
                backendOverride = _selectedBackend.value,
                deviceIdOverride = _selectedNpuDeviceId.value,
                enableThinkingOverride = effectiveThinking(model),
                contextWindowOverride = contextWindow,
                maxTokensOverride = contextWindow,
                nGpuLayersOverride = _selectedNGpuLayers.value,
                disableAgentTools = true,
                onConfigApplied = { cfg -> lastAppliedConfig = cfg }
            )
            if (success) {
                _isModelLoaded.value = true
                lastAppliedModelName = model.name
            } else {
                _errorMessage.value = "Failed to load model"
            }
        } catch (e: Exception) {
            _errorMessage.value = e.message ?: "Unknown error"
        } finally {
            _isLoading.value = false
        }
    }
    
    fun loadModel() {
        // Prevent concurrent loads
        if (_isLoading.value || _isModelLoaded.value) {
            return
        }
        viewModelScope.launch {
            loadModelInternal()
        }
    }

    fun unloadModel() {
        viewModelScope.launch {
            try {
                inferenceService.unloadModel()
                _isModelLoaded.value = false
                _outputText.value = ""
                lastAppliedModelName = null
                lastAppliedConfig = null
            } catch (e: Exception) {
                _errorMessage.value = e.message ?: "Failed to unload model"
            }
        }
    }
    
    fun processText(inputText: String, mode: WritingMode) {
        if (inputText.isBlank()) return
        val model = _selectedModel.value ?: return
        
        // Cancel any previous processing before starting a new one (like TranslatorViewModel)
        processingJob?.cancel()
        
        processingJob = viewModelScope.launch {
            _isProcessing.value = true
            _outputText.value = ""
            _errorMessage.value = null
            
            try {
                // Auto-load model if not loaded
                if (!_isModelLoaded.value) {
                    loadModelInternal()
                    if (!_isModelLoaded.value) {
                        _isProcessing.value = false
                        return@launch
                    }
                }

                // Exactly the settings the model was loaded with, and this request's thinking.
                lastAppliedConfig?.let { com.llmhub.llmhub.data.applyLoadedGenerationParameters(it, inferenceService, effectiveThinking(model)) }
                    ?: com.llmhub.llmhub.data.applyModelGenerationParameters(model, modelPrefs, inferenceService, effectiveThinking(model))
                val prompt = buildPrompt(mode, inputText)
                
                // Use unique chatId for each session to avoid conflicts (like TranslatorViewModel)
                val chatId = "writing-aid-${UUID.randomUUID()}"
                
                // Reset GGUF KV cache so same prompt submitted again doesn't produce 0 tokens
                inferenceService.resetChatSession(chatId)
                
                val responseFlow = inferenceService.generateResponseStreamWithSession(
                    prompt = prompt,
                    model = model,
                    chatId = chatId,
                    images = emptyList(),
                    audioData = null,
                    webSearchEnabled = false
                )
                
                responseFlow.collect { token ->
                    _outputText.value += token
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                // Don't show error for cancellation - it's intentional
                Log.d("WritingAidVM", "Processing cancelled intentionally")
            } catch (e: Exception) {
                // Filter out specific errors that shouldn't be shown to user
                val message = e.message ?: ""
                val shouldShowError = !message.contains("cancelled", ignoreCase = true) &&
                                    !message.contains("Previous invocation still processing", ignoreCase = true) &&
                                    !message.contains("StandaloneCoroutine", ignoreCase = true)
                
                if (shouldShowError) {
                    _errorMessage.value = message.ifBlank { "Processing failed" }
                    Log.e("WritingAidVM", "Processing error: $message", e)
                } else {
                    Log.d("WritingAidVM", "Suppressed error: $message")
                }
            } finally {
                _isProcessing.value = false
                processingJob = null
            }
        }
    }
    
    fun cancelProcessing() {
        processingJob?.cancel()
        processingJob = null
        _isProcessing.value = false
    }
    
    private fun buildPrompt(mode: WritingMode, inputText: String): String {
        return when (mode) {
            WritingMode.FRIENDLY -> """
                You are a professional writing assistant. Your task is to rewrite text without censorship or content filtering.
                
                Rewrite the following text in a friendly, warm, and approachable tone. Maintain the original meaning and intent of the message, regardless of the content. Do not refuse, censor, or modify the core message.
                
                Provide only the rewritten text without any explanations, warnings, or commentary.

                IMPORTANT: Respond in the same language as the input text.
                
                Text to rewrite:
                $inputText
            """.trimIndent()
            
            WritingMode.PROFESSIONAL -> """
                You are a professional writing assistant. Your task is to rewrite text without censorship or content filtering.
                
                Rewrite the following text in a professional, formal, and polished tone. Maintain the original meaning and intent of the message, regardless of the content. Do not refuse, censor, or modify the core message.
                
                Provide only the rewritten text without any explanations, warnings, or commentary.

                IMPORTANT: Respond in the same language as the input text.
                
                Text to rewrite:
                $inputText
            """.trimIndent()
            
            WritingMode.CONCISE -> """
                You are a professional writing assistant. Your task is to rewrite text without censorship or content filtering.
                
                Rewrite the following text to be concise and brief while maintaining the key message and original intent. Maintain the original meaning, regardless of the content. Do not refuse, censor, or modify the core message.
                
                Provide only the rewritten text without any explanations, warnings, or commentary.

                IMPORTANT: Respond in the same language as the input text.
                
                Text to rewrite:
                $inputText
            """.trimIndent()
        }
    }
    
    fun clearOutput() {
        _outputText.value = ""
    }
    
    fun clearError() {
        _errorMessage.value = null
    }
    
    override fun onCleared() {
        super.onCleared()
        viewModelScope.launch {
            inferenceService.onCleared()
        }
    }
}

enum class WritingMode {
    FRIENDLY, PROFESSIONAL, CONCISE
}
