package com.llmhub.llmhub.viewmodels

import android.content.Context
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.ConfigScope
import com.llmhub.llmhub.data.isLfm3
import com.llmhub.llmhub.data.CreatorEntity
import com.llmhub.llmhub.inference.InferenceService
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.repository.ChatRepository
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.isGemma4GgufThinking
import com.llmhub.llmhub.data.featureThinking
import com.llmhub.llmhub.data.putFeatureThinking
import com.llmhub.llmhub.data.effectiveContextWindow
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.inference.LlmBackend
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class CreatorViewModel(
    private val repository: ChatRepository,
    private val inferenceService: InferenceService,
    private val context: Context
) : ViewModel() {

    private var generationJob: Job? = null
    private var preserveLoadedModelForChat = false

    fun retainLoadedModelForChat() {
        preserveLoadedModelForChat = inferenceService.getCurrentlyLoadedModel() != null
    }

    fun isRetainingModelForChat(): Boolean = preserveLoadedModelForChat

    fun renameCreator(creatorId: String, newName: String) {
        viewModelScope.launch {
            val creator = repository.getCreatorById(creatorId)
            if (creator != null) {
                repository.insertCreator(creator.copy(name = newName))
            }
        }
    }

    private val prefs = context.getSharedPreferences("creator_prefs", Context.MODE_PRIVATE)
    private val unloadMutex = Mutex()

    private val _isGenerating = MutableStateFlow(false)
    val isGenerating: StateFlow<Boolean> = _isGenerating.asStateFlow()

    private val _generatedCreator = MutableStateFlow<CreatorEntity?>(null)
    val generatedCreator: StateFlow<CreatorEntity?> = _generatedCreator.asStateFlow()

    private val _error = MutableStateFlow<String?>(null)
    val error: StateFlow<String?> = _error.asStateFlow()

    // Model management states
    private val _availableModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableModels: StateFlow<List<LLMModel>> = _availableModels.asStateFlow()

    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()

    private val _selectedBackend = MutableStateFlow<LlmBackend?>(null)
    val selectedBackend: StateFlow<LlmBackend?> = _selectedBackend.asStateFlow()

    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()

    private val _selectedNGpuLayers = MutableStateFlow<Int?>(null)

    private val _enableThinking = MutableStateFlow(true)
    val enableThinking: StateFlow<Boolean> = _enableThinking.asStateFlow()

    private val _selectedMaxTokens = MutableStateFlow(4096)
    val selectedMaxTokens: StateFlow<Int> = _selectedMaxTokens.asStateFlow()

    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()

    private val _isLoading = MutableStateFlow(false)
    val isLoading: StateFlow<Boolean> = _isLoading.asStateFlow()

    init {
        loadAvailableModels()
        loadSavedSettings()
        checkIfModelIsAlreadyLoaded()
        viewModelScope.launch {
            _selectedModel.collect { _enableThinking.value = prefs.featureThinking(it, "enable_thinking", true) }
        }
    }

    private fun checkIfModelIsAlreadyLoaded() {
        val currentModel = inferenceService.getCurrentlyLoadedModel()
        if (currentModel != null) {
            _selectedModel.value = currentModel
            _isModelLoaded.value = true
        }
    }

    private fun loadSavedSettings() {
        val savedBackendName = prefs.getString("selected_backend", LlmBackend.CPU.name)
        _selectedBackend.value = try {
            LlmBackend.valueOf(savedBackendName ?: LlmBackend.CPU.name)
        } catch (_: IllegalArgumentException) {
            LlmBackend.CPU
        }
        _selectedNpuDeviceId.value = prefs.getString("selected_npu_device", null)
        _selectedNGpuLayers.value = prefs.getInt("n_gpu_layers", 999).let { if (it == 999) null else it }

        val savedModelName = prefs.getString("selected_model_name", null)
        if (savedModelName != null && _selectedModel.value == null) {
            viewModelScope.launch {
                kotlinx.coroutines.delay(100)
                val model = _availableModels.value.find { it.name == savedModelName }
                if (model != null) {
                    _selectedModel.value = model
                    val savedTokens = prefs.getInt("max_tokens_${model.name}", minOf(4096, model.effectiveContextWindow(context)))
                    _selectedMaxTokens.value = savedTokens.coerceIn(1, model.effectiveContextWindow(context))
                    if (!model.supportsGpu && _selectedBackend.value == LlmBackend.GPU) {
                        _selectedBackend.value = LlmBackend.CPU
                    }
                }
            }
        }
    }

    private fun saveSettings() {
        prefs.edit().apply {
            putString("selected_model_name", _selectedModel.value?.name)
            putString("selected_backend", _selectedBackend.value?.name)
            _selectedModel.value?.name?.let { name ->
                putInt("max_tokens_$name", _selectedMaxTokens.value)
            }
            putString("selected_npu_device", _selectedNpuDeviceId.value)
            putInt("n_gpu_layers", _selectedNGpuLayers.value ?: 999)
            apply()
        }
    }

    private fun applyGenerationParametersToService() {
        val model = _selectedModel.value
        val effectiveMaxTokens = if (model != null) {
            _selectedMaxTokens.value.coerceIn(1, model.effectiveContextWindow(context))
        } else {
            _selectedMaxTokens.value
        }

        val isMuseGlimmer = model?.name?.contains("Muse Glimmer", ignoreCase = true) == true || model?.name?.contains("muse-glimmer", ignoreCase = true) == true
        val isGranite42 = model?.name?.contains("granite-4.2", ignoreCase = true) == true || model?.name?.contains("granite 4.2", ignoreCase = true) == true
        val useThinking = if ((model?.name?.contains("Gemma-4", ignoreCase = true) == true && model.isGemma4GgufThinking() != true) || isMuseGlimmer || isGranite42) false else _enableThinking.value
        inferenceService.setGenerationParameters(
            maxTokens = effectiveMaxTokens,
            topK = null,
            topP = null,
            temperature = null,
            nGpuLayers = _selectedNGpuLayers.value,
            enableThinking = useThinking,
            contextWindow = effectiveMaxTokens
        )
    }

    private fun loadAvailableModels() {
        viewModelScope.launch {
            val available = ModelAvailabilityProvider.loadAvailableModels(context)
                .filter { it.category != "embedding" && it.category != "tts" && it.category != "asr" && !it.name.contains("Projector", ignoreCase = true) }
            _availableModels.value = available
            
            // If no model selected yet and not loaded, pick first
            if (_selectedModel.value == null && !_isModelLoaded.value) {
                available.firstOrNull()?.let {
                    _selectedModel.value = it
                    val savedTokens = prefs.getInt("max_tokens_${it.name}", minOf(4096, it.effectiveContextWindow(context)))
                    _selectedMaxTokens.value = savedTokens.coerceIn(1, it.effectiveContextWindow(context))
                    _selectedBackend.value = if (it.supportsGpu) {
                        (if (!prefs.contains("selected_backend") || it.isLiteRtLmGemma4_12B()) it.defaultLlmBackend() else _selectedBackend.value ?: it.defaultLlmBackend())
                    } else {
                        LlmBackend.CPU
                    }
                }
            }
        }
    }

    fun selectModel(model: LLMModel) {
        if (_isModelLoaded.value && _selectedModel.value != model) {
            unloadModel()
        }
        
        _selectedModel.value = model
        _isModelLoaded.value = false
        val savedTokens = prefs.getInt("max_tokens_${model.name}", minOf(4096, model.effectiveContextWindow(context)))
        _selectedMaxTokens.value = savedTokens.coerceIn(1, model.effectiveContextWindow(context))

        _selectedBackend.value = model.defaultLlmBackend()
        if (model.isLiteRtLmGemma4_12B() || model.modelFormat == "gguf") _selectedNpuDeviceId.value = null

        saveSettings()
    }

    fun setMaxTokens(maxTokens: Int) {
        val cap = _selectedModel.value?.effectiveContextWindow(context) ?: 4096
        _selectedMaxTokens.value = maxTokens.coerceIn(1, cap)
        saveSettings()
        applyGenerationParametersToService()
    }

    fun selectBackend(backend: LlmBackend, deviceId: String? = null) {
        if (_isModelLoaded.value && _selectedBackend.value != backend) {
            unloadModel()
        }
        
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        _isModelLoaded.value = false
        saveSettings()
    }

    fun setNGpuLayers(n: Int) {
        _selectedNGpuLayers.value = n
        saveSettings()
        applyGenerationParametersToService()
    }

    fun lfm3Thinking(model: LLMModel): Boolean = prefs.featureThinking(model, "enable_thinking", true)

    /** Creator's saved context window for [model] (the sheet shows it when switching to that model). */
    fun savedMaxTokens(model: LLMModel): Int = prefs.getInt("max_tokens_${model.name}", minOf(4096, model.contextWindowSize))

    fun setEnableThinking(enabled: Boolean) {
        _enableThinking.value = enabled
        prefs.edit().putFeatureThinking(_selectedModel.value, "enable_thinking", enabled).apply()
        applyGenerationParametersToService()
    }

    /**
     * Loads the selected model. [lazy] is a load started by Generate rather than by the sheet's Load button: it uses the
     * model's saved settings, which are what the model sheet shows (backend, NPU device, GPU layers), instead of this
     * feature's last backend, which belonged to whatever model was loaded before.
     */
    suspend fun loadModelInternal(lazy: Boolean = false) {
        val model = _selectedModel.value ?: return
        if (lazy) {
            val saved = ModelPreferences(context, ConfigScope.CREATOR).getModelConfig(model.name)
            val savedBackend = saved?.backend?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
            val backend = when {
                model.isLiteRtLmGemma4_12B() -> LlmBackend.GPU
                !DeviceInfo.offersGpu(model) -> LlmBackend.CPU
                savedBackend != null -> savedBackend
                else -> model.defaultLlmBackend()
            }
            _selectedBackend.value = backend
            _selectedNpuDeviceId.value = if (backend == LlmBackend.GPU && saved?.deviceId == "dev0") "dev0" else null
            _selectedNGpuLayers.value = saved?.nGpuLayers?.takeIf { it != 999 }
            // The sheet shows the saved thinking switch, except for LFM3, whose switch is this feature's own.
            if (saved != null && !model.isLfm3()) _enableThinking.value = saved.enableThinking
            saveSettings()
        }
        val backend = _selectedBackend.value ?: return
        _isLoading.value = true
        _error.value = null
        
        try {
            // Unload current if any
            inferenceService.unloadModel()
            applyGenerationParametersToService()
            (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)

            ModelPreferences.activeScope = ConfigScope.CREATOR
            val success = inferenceService.loadModel(
                model = model,
                preferredBackend = backend,
                disableVision = true,  // Creator is text-only; skip vision backend init
                disableAudio = true,   // Creator is text-only; skip audio backend init
                deviceId = _selectedNpuDeviceId.value
            )
            
            if (success) {
                _isModelLoaded.value = true
            } else {
                _error.value = "Failed to load model"
            }
        } catch (e: Exception) {
            _error.value = e.message ?: "Unknown error loading model"
        } finally {
            _isLoading.value = false
        }
    }

    fun loadModel() {
        if (_isLoading.value || _isModelLoaded.value) {
            return
        }
        viewModelScope.launch {
            loadModelInternal()
        }
    }
    
    fun unloadModel() {
        viewModelScope.launch {
            unloadMutex.withLock {
                try {
                    cancelGenerationInternal()
                    inferenceService.unloadModel()
                    _isModelLoaded.value = false
                } catch (e: Exception) {
                    _error.value = e.message ?: "Failed to unload model"
                }
            }
        }
    }

    fun stopAndUnloadOnExit() {
        viewModelScope.launch {
            unloadMutex.withLock {
                try {
                    cancelGenerationInternal()
                    inferenceService.unloadModel()
                } catch (e: Exception) {
                    Log.w("CreatorViewModel", "stopAndUnloadOnExit failed: ${e.message}")
                } finally {
                    _isGenerating.value = false
                    _isModelLoaded.value = false
                }
            }
        }
    }

    fun generateCreator(userPrompt: String) {
        generationJob?.cancel()
        generationJob = viewModelScope.launch {
            _isGenerating.value = true
            _error.value = null
            _generatedCreator.value = null

            try {
                // Ensure model is loaded
                if (!_isModelLoaded.value) {
                    loadModelInternal(lazy = true)
                    if (!_isModelLoaded.value) {
                        _isGenerating.value = false
                        return@launch
                    }
                }
                
                val model = inferenceService.getCurrentlyLoadedModel()
                if (model == null) {
                    _isModelLoaded.value = false
                    _error.value = "Model not loaded in service."
                    _isGenerating.value = false
                    return@launch
                }

                val metaPrompt = """
                    You are an expert AI persona creator. Your goal is to create a detailed system prompt for a new AI agent based on the user's description.
                    
                    User Description: "$userPrompt"
                    
                    Structure your response EXACTLY in this format (PCTF):
                    
                    NAME: [A creative name for the agent]
                    ICON: [A single emoji representing the agent]
                    DESCRIPTION: [A short 1-sentence description]
                    SYSTEM_PROMPT:
                    [System prompt the agent must follow. Include concise, firm instructions on Personality, Context, Task, and Format that would meet the User Description goals. Use markdown for clarity (bolding, lists, etc).]
                    
                    IMPORTANT: Respond in the same language as the User Description. Do not add any other text or conversational filler. Just the format above.
                """.trimIndent()

                applyGenerationParametersToService()
                // Reset GGUF KV cache so same prompt submitted again doesn't produce 0 tokens
                inferenceService.resetChatSession("creator-session")
                val response = inferenceService.generateResponse(metaPrompt, model)
                
                val parsedCreator = parseResponse(response, userPrompt)
                if (parsedCreator != null) {
                    _generatedCreator.value = parsedCreator
                } else {
                    _error.value = "Failed to parse generation result. Try again."
                }

            } catch (e: kotlinx.coroutines.CancellationException) {
                Log.d("CreatorViewModel", "Generation cancelled")
            } catch (e: Exception) {
                Log.e("CreatorViewModel", "Generation failed", e)
                _error.value = "Error: ${e.message}"
            } finally {
                _isGenerating.value = false
                generationJob = null
            }
        }
    }

    private suspend fun cancelGenerationInternal() {
        val activeJob = generationJob
        if (activeJob != null) {
            try {
                activeJob.cancelAndJoin()
            } catch (_: Exception) {}
        }
        generationJob = null
    }

    private fun parseResponse(response: String, originalPrompt: String): CreatorEntity? {
        try {
            val nameRegex = Regex("NAME:\\s*(.+)")
            val iconRegex = Regex("ICON:\\s*(.+)")
            val descriptionRegex = Regex("DESCRIPTION:\\s*(.+)")
            val promptRegex = Regex("SYSTEM_PROMPT:\\s*([\\s\\S]*)")

            val name = nameRegex.find(response)?.groupValues?.get(1)?.trim() ?: "My Creator"
            val icon = iconRegex.find(response)?.groupValues?.get(1)?.trim()?.take(2) ?: "🤖" // Fallback to robot if parse fails or text is too long
            val description = descriptionRegex.find(response)?.groupValues?.get(1)?.trim() ?: originalPrompt
            val systemPrompt = promptRegex.find(response)?.groupValues?.get(1)?.trim() ?: response

            return CreatorEntity(
                name = name,
                icon = icon,
                description = description,
                pctfPrompt = "CRITICAL INSTRUCTIONS:\n\n" + systemPrompt
            )
        } catch (e: Exception) {
            Log.e("CreatorViewModel", "Parsing failed", e)
            return null
        }
    }

    fun saveCreator(creator: CreatorEntity, onSaved: () -> Unit) {
        viewModelScope.launch {
            repository.insertCreator(creator)
            onSaved()
        }
    }
    
    fun deleteCreator(creator: CreatorEntity) {
        viewModelScope.launch {
            try {
                repository.deleteCreator(creator)
            } catch (e: Exception) {
                _error.value = "Failed to delete creator: ${e.message}"
            }
        }
    }
    
    fun clearError() {
        _error.value = null
    }

    override fun onCleared() {
        super.onCleared()
        if (preserveLoadedModelForChat) return
        viewModelScope.launch {
            try { inferenceService.unloadModel() } catch (_: Exception) {}
        }
    }
}
