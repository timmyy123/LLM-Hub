package com.llmhub.llmhub.viewmodels

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import com.llmhub.llmhub.utils.loadInferenceBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.featureThinking
import com.llmhub.llmhub.data.putFeatureThinking
import com.llmhub.llmhub.data.effectiveContextWindow
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.data.ModelConfig
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.hasDownloadedVisionProjector
import com.llmhub.llmhub.data.requiresExternalVisionProjector
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.inference.LlmBackend
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.util.UUID
import java.util.concurrent.TimeUnit

class ScamDetectorViewModel(application: Application) : AndroidViewModel(application) {
    
    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val prefs = application.getSharedPreferences("scam_detector_prefs", android.content.Context.MODE_PRIVATE)
    private val modelPrefs = ModelPreferences(application, com.llmhub.llmhub.data.ConfigScope.SCAM_DETECTOR)

    private var lastAppliedModelName: String? = null
    private var lastAppliedConfig: ModelConfig? = null
    
    companion object {
        private const val TAG = "ScamDetectorViewModel"
    }
    
    // OkHttpClient for URL fetching
    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(15, TimeUnit.SECONDS)
        .build()
    
    // UI States
    private val _availableModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableModels: StateFlow<List<LLMModel>> = _availableModels.asStateFlow()
    
    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()
    
    private val _selectedBackend = MutableStateFlow<LlmBackend?>(null)
    val selectedBackend: StateFlow<LlmBackend?> = _selectedBackend.asStateFlow()

    // Optional selected NPU device id when user chooses NPU for GGUF
    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()
    
    private val _isLoadingModel = MutableStateFlow(false)
    val isLoadingModel: StateFlow<Boolean> = _isLoadingModel.asStateFlow()
    
    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()
    
    private val _visionEnabled = MutableStateFlow(false)
    val visionEnabled: StateFlow<Boolean> = _visionEnabled.asStateFlow()
    
    private val _isAnalyzing = MutableStateFlow(false)
    val isAnalyzing: StateFlow<Boolean> = _isAnalyzing.asStateFlow()
    
    private val _isFetchingUrl = MutableStateFlow(false)
    val isFetchingUrl: StateFlow<Boolean> = _isFetchingUrl.asStateFlow()
    
    private val _inputText = MutableStateFlow("")
    val inputText: StateFlow<String> = _inputText.asStateFlow()
    
    private val _inputImageUri = MutableStateFlow<Uri?>(null)
    val inputImageUri: StateFlow<Uri?> = _inputImageUri.asStateFlow()
    
    private val _outputText = MutableStateFlow("")
    val outputText: StateFlow<String> = _outputText.asStateFlow()
    
    private val _loadError = MutableStateFlow<String?>(null)
    val loadError: StateFlow<String?> = _loadError.asStateFlow()
    
    private val _enableThinking = MutableStateFlow(true)
    val enableThinking: StateFlow<Boolean> = _enableThinking.asStateFlow()

    private val _selectedNGpuLayers = MutableStateFlow<Int?>(null)
    val selectedNGpuLayers: StateFlow<Int?> = _selectedNGpuLayers.asStateFlow()
    private val _selectedMaxTokens = MutableStateFlow(4096)
    val selectedMaxTokens: StateFlow<Int> = _selectedMaxTokens.asStateFlow()

    private var analyzingJob: Job? = null
    
    init {
        loadAvailableModels()
        loadSavedSettings()
        viewModelScope.launch {
            _selectedModel.collect { _enableThinking.value = prefs.featureThinking(it, "enable_thinking", true) }
        }
    }
    
    private fun loadSavedSettings() {
        // Restore backend (store enum name, fallback to GPU)
        val savedBackendName = prefs.getString("selected_backend", LlmBackend.CPU.name)
        _selectedBackend.value = try {
            LlmBackend.valueOf(savedBackendName ?: LlmBackend.CPU.name)
        } catch (_: IllegalArgumentException) {
            LlmBackend.CPU
        }
        
        // Restore optional selected NPU device
        _selectedNpuDeviceId.value = prefs.getString("selected_npu_device", null)
        
        // Restore vision setting
        _visionEnabled.value = prefs.getBoolean("vision_enabled", false)

        // Restore token and GPU layer settings
        _selectedNGpuLayers.value = prefs.getInt("n_gpu_layers", 999).let { if (it == 999) null else it }
    }
    
    private fun saveSettings() {
        prefs.edit().apply {
            putString("selected_model_name", _selectedModel.value?.name)
            putString("selected_backend", _selectedBackend.value?.name)
            putString("selected_npu_device", _selectedNpuDeviceId.value)
            putBoolean("vision_enabled", _visionEnabled.value)
            putInt("n_gpu_layers", _selectedNGpuLayers.value ?: 999)
            apply()
        }
    }
    
    private fun loadAvailableModels() {
        viewModelScope.launch {
            val context = getApplication<Application>()
            val available = ModelAvailabilityProvider.loadAvailableModels(context)
                .filter { it.category != "embedding" && it.category != "tts" && it.category != "asr" && !it.name.contains("Projector", ignoreCase = true) }
            _availableModels.value = available
            
            // Restore saved model or use first as default
            val savedModelName = prefs.getString("selected_model_name", null)
            if (savedModelName != null) {
                val savedModel = available.find { it.name == savedModelName }
                if (savedModel != null) {
                    _selectedModel.value = savedModel
                }
            }

            if (available.isNotEmpty() && _selectedModel.value == null) {
                _selectedModel.value = available.first()
            }

            // The lazy load uses exactly what was last used with this model.
            _selectedModel.value?.let { restoreModelSettings(it) }
        }
    }
    
    fun selectModel(model: LLMModel) {
        // Unload current model before switching
        if (_isModelLoaded.value) {
            unloadModel()
        }
        
        _selectedModel.value = model
        _isModelLoaded.value = false
        
        // Reset vision if model doesn't support it
        if (!modelSupportsVisionInput(model)) {
            _visionEnabled.value = false
        }
        
        restoreModelSettings(model)

        saveSettings()
    }

    /**
     * Backend, NPU device and context window last used with [model] in Scam Detector; the defaults only for a model never
     * used here. Gemma-4 12B LiteRT-LM always runs on the GPU.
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
    
    fun toggleVision(enabled: Boolean) {
        // Unload current model before changing vision setting
        if (_isModelLoaded.value) {
            unloadModel()
        }
        
        val model = _selectedModel.value
        _visionEnabled.value = enabled && model != null && modelSupportsVisionInput(model)
        _isModelLoaded.value = false
        // Clear image if vision is disabled
        if (!enabled) {
            _inputImageUri.value = null
        }
        saveSettings()
    }
    
    fun setInputText(text: String) {
        _inputText.value = text
    }
    
    fun setInputImageUri(uri: Uri?) {
        _inputImageUri.value = uri
    }
    
    fun clearError() {
        _loadError.value = null
    }
    
    fun setEnableThinking(enabled: Boolean) {
        _enableThinking.value = enabled
        prefs.edit().putFeatureThinking(_selectedModel.value, "enable_thinking", enabled).apply()
    }

    /** New context window and GPU layers take effect on the next load, so the loaded model is unloaded. */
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
        saveSettings()
    }

    suspend fun loadModelInternal() {
        val model = _selectedModel.value ?: return
        val disableVision = !_visionEnabled.value || !modelSupportsVisionInput(model)
        if (_isModelLoaded.value && lastAppliedModelName == model.name &&
            lastAppliedConfig?.disableVision == disableVision) {
            Log.d(TAG, "Skipping reload — model already loaded with same config")
            return
        }
        _isLoadingModel.value = true
        _loadError.value = null
        try {
            inferenceService.unloadModel()
            // Exactly the context the settings sheet shows: the saved value clamped to this model's limit (a value set
            // for a model with a larger limit must not carry over).
            val contextCap = withContext(Dispatchers.IO) { model.effectiveContextWindow(getApplication<Application>()) }
            val contextWindow = _selectedMaxTokens.value.coerceIn(1, contextCap)
            if (contextWindow != _selectedMaxTokens.value) {
                _selectedMaxTokens.value = contextWindow
                prefs.edit().putInt("max_tokens_${model.name}", contextWindow).apply()
            }
            val success = com.llmhub.llmhub.data.loadModelWithSavedConfig(
                model = model,
                modelPrefs = modelPrefs,
                inferenceService = inferenceService,
                disableVisionOverride = disableVision,
                disableAudioOverride = true,
                backendOverride = _selectedBackend.value,
                deviceIdOverride = _selectedNpuDeviceId.value,
                enableThinkingOverride = _enableThinking.value,
                contextWindowOverride = contextWindow,
                maxTokensOverride = contextWindow,
                nGpuLayersOverride = _selectedNGpuLayers.value,
                disableAgentTools = true,
                onConfigApplied = { cfg ->
                    lastAppliedModelName = model.name
                    lastAppliedConfig = cfg
                }
            )
            _isModelLoaded.value = success
            if (!success) _loadError.value = "Failed to load model"
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load model", e)
            _loadError.value = "Failed to load model: ${e.message}"
            _isModelLoaded.value = false
        } finally {
            _isLoadingModel.value = false
        }
    }

    fun loadModel() {
        // Prevent concurrent loads
        if (_isLoadingModel.value || _isModelLoaded.value) {
            Log.d(TAG, "Model already loading or loaded, ignoring duplicate request")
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
                lastAppliedModelName = null
                lastAppliedConfig = null
                Log.d(TAG, "Model unloaded")
            } catch (e: Exception) {
                Log.e(TAG, "Error unloading model", e)
            }
        }
    }

    private fun modelSupportsVisionInput(model: LLMModel): Boolean {
        if (!model.supportsVision) return false
        if (!model.requiresExternalVisionProjector()) return true
        return model.hasDownloadedVisionProjector(getApplication())
    }
    
    fun cancelAnalysis() {
        analyzingJob?.cancel()
        analyzingJob = null
        _isAnalyzing.value = false
        _isFetchingUrl.value = false
    }
    
    fun analyze() {
        val model = _selectedModel.value ?: return
        val inputText = _inputText.value
        val inputImageUri = _inputImageUri.value
        
        // Check if there's any input
        if (inputText.isBlank() && inputImageUri == null) {
            return
        }
        
        analyzingJob?.cancel()
        analyzingJob = viewModelScope.launch {
            try {
                _isAnalyzing.value = true
                _outputText.value = ""
                
                // Auto-load model if not loaded
                if (!_isModelLoaded.value) {
                    loadModelInternal()
                    if (!_isModelLoaded.value) {
                        _isAnalyzing.value = false
                        return@launch
                    }
                }
                
                var contentToAnalyze = inputText
                
                // Check if input contains a URL
                val urlPattern = Regex("""https?://[^\s]+""")
                val urlMatch = urlPattern.find(inputText)
                
                if (urlMatch != null) {
                    val url = urlMatch.value
                    Log.d(TAG, "Detected URL in input: $url")
                    
                    _isFetchingUrl.value = true
                    val fetchedContent = fetchUrlContent(url)
                    _isFetchingUrl.value = false
                    
                    if (fetchedContent.isNotEmpty()) {
                        contentToAnalyze = """
                            URL: $url
                            
                            Content from URL:
                            ${fetchedContent.take(3000)}
                            
                            ${if (inputText != url) "Additional context: ${inputText.replace(url, "").trim()}" else ""}
                        """.trimIndent()
                    }
                }
                
                // Collect images if provided and vision is enabled (convert URI to Bitmap)
                val images = if (inputImageUri != null && _visionEnabled.value) {
                    val app = getApplication<Application>()
                    val stableUri = copyImageToInternalStorage(app, inputImageUri)
                    loadImageFromUri(app, stableUri)?.let { listOf(it) } ?: emptyList()
                } else {
                    emptyList()
                }
                
                // Build the analysis prompt (indicate if image is present)
                val hasImage = images.isNotEmpty()
                val prompt = buildAnalysisPrompt(contentToAnalyze, hasImage)
                
                // Use unique chatId for each analysis session
                val chatId = "scam-detector-${UUID.randomUUID()}"
                
                // Reset GGUF KV cache so same prompt submitted again doesn't produce 0 tokens
                inferenceService.resetChatSession(chatId)
                
                // Force agent tools OFF — scam detector has no tool toggle
                (inferenceService as? com.llmhub.llmhub.inference.UnifiedInferenceService)?.setAgentToolsEnabled(false)
                // Apply thinking state from toggle (or false if toggle not shown)
                val isGranite42 = model.name.contains("granite-4.2", ignoreCase = true) || model.name.contains("granite 4.2", ignoreCase = true)
                val useThinking = if (model.name.contains("Muse Glimmer", ignoreCase = true) || model.name.contains("muse-glimmer", ignoreCase = true) || isGranite42) false else _enableThinking.value
                lastAppliedConfig?.let { com.llmhub.llmhub.data.applyLoadedGenerationParameters(it, inferenceService, useThinking) }
                    ?: com.llmhub.llmhub.data.applyModelGenerationParameters(model, modelPrefs, inferenceService, useThinking)
                
                // Generate analysis using inference service
                val responseFlow = inferenceService.generateResponseStreamWithSession(
                    prompt = prompt,
                    model = model,
                    chatId = chatId,
                    images = images,
                    audioData = null,
                    webSearchEnabled = false
                )
                
                responseFlow.collect { token ->
                    _outputText.value += token
                }
                
            } catch (e: CancellationException) {
                Log.d(TAG, "Analysis cancelled")
                // Don't show error for user cancellation
            } catch (e: Exception) {
                Log.e(TAG, "Analysis failed", e)
                val errorMsg = e.message ?: "Unknown error"
                
                // Filter out technical error messages
                if (!errorMsg.contains("cancelled", ignoreCase = true) &&
                    !errorMsg.contains("Previous invocation", ignoreCase = true) &&
                    !errorMsg.contains("StandaloneCoroutine", ignoreCase = true)) {
                    _loadError.value = "Analysis failed: $errorMsg"
                }
            } finally {
                _isAnalyzing.value = false
                _isFetchingUrl.value = false
                analyzingJob = null
            }
        }
    }
    
    private suspend fun fetchUrlContent(url: String): String {
        return withContext(Dispatchers.IO) {
            try {
                val request = Request.Builder()
                    .url(url)
                    .addHeader("User-Agent", "Mozilla/5.0 (Android 10; Mobile; rv:91.0) Gecko/91.0 Firefox/91.0")
                    .build()
                
                val response = httpClient.newCall(request).execute()
                val html = response.body?.string() ?: return@withContext ""
                
                if (!response.isSuccessful) {
                    return@withContext ""
                }
                
                // Extract text from HTML
                extractTextFromHtml(html)
                
            } catch (e: Exception) {
                Log.w(TAG, "Failed to fetch URL content: ${e.message}")
                ""
            }
        }
    }
    
    private fun extractTextFromHtml(html: String): String {
        try {
            // Remove script and style tags
            var cleaned = html.replace(Regex("<script[^>]*>.*?</script>", RegexOption.DOT_MATCHES_ALL), "")
            cleaned = cleaned.replace(Regex("<style[^>]*>.*?</style>", RegexOption.DOT_MATCHES_ALL), "")
            
            // Remove HTML tags
            cleaned = cleaned.replace(Regex("<[^>]*>"), " ")
            
            // Clean up entities and whitespace
            cleaned = cleaned
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&nbsp;", " ")
                .replace(Regex("\\s+"), " ")
                .trim()
            
            // Extract meaningful sentences
            val sentences = cleaned.split(Regex("[.!?]+")).filter { sentence ->
                val s = sentence.trim()
                s.length > 20 && 
                s.length < 500 &&
                !s.contains("click", ignoreCase = true) &&
                !s.contains("menu", ignoreCase = true) &&
                !s.contains("navigation", ignoreCase = true) &&
                s.split(" ").size > 4
            }
            
            return sentences.take(10).joinToString(". ").take(3000)
            
        } catch (e: Exception) {
            Log.w(TAG, "Failed to extract text from HTML: ${e.message}")
            return ""
        }
    }
    
    private fun buildAnalysisPrompt(content: String, hasImage: Boolean): String {
        return if (hasImage && content.isNotBlank()) {
            // Both text and image present
            """
You are a scam detection expert. Analyze BOTH the provided image AND the text content below for potential scams, fraud, phishing attempts, or suspicious activity.

**Text content to analyze:**
$content

**Instructions:**
- Carefully examine the image for any suspicious elements, fake logos, misleading graphics, or scam indicators
- Cross-reference the text content with what's shown in the image
- Look for inconsistencies between the image and text
- Check if the image appears to be a screenshot of a phishing message, fake website, or fraudulent offer



Please provide a comprehensive analysis covering:
1. **Risk Level**: Low, Medium, High, or Critical
2. **Red Flags in Image**: List any suspicious visual elements (fake logos, poor quality graphics, misleading layouts, etc.)
3. **Red Flags in Text**: List any suspicious text elements (urgency tactics, too-good-to-be-true offers, suspicious links, impersonation, poor grammar, etc.)
4. **Consistency Check**: Do the image and text align? Are there contradictions?
5. **Legitimacy Indicators**: Any signs suggesting it might be legitimate
6. **Verdict**: Is this likely a scam? Explain your reasoning based on BOTH the image and text.
7. **Recommendations**: What should the user do?

Be thorough and specific in your analysis. If you detect a scam, clearly state it. If it appears legitimate, explain why.
            """.trimIndent()
        } else if (hasImage) {
            // Only image present
            """
You are a scam detection expert. Analyze the provided image for potential scams, fraud, phishing attempts, or suspicious activity.

**Instructions:**
- Carefully examine the image for any suspicious elements, fake logos, misleading graphics, or scam indicators
- Check if the image appears to be a screenshot of a phishing message, fake website, or fraudulent offer
- Look for common scam tactics in the visual content

Please provide a comprehensive analysis covering:
1. **Risk Level**: Low, Medium, High, or Critical
2. **Visual Red Flags**: List any suspicious elements in the image (fake logos, poor quality graphics, misleading layouts, urgency messages, too-good-to-be-true offers, etc.)
3. **Legitimacy Indicators**: Any visual signs suggesting it might be legitimate
4. **Verdict**: Is this likely a scam? Explain your reasoning based on the image.
5. **Recommendations**: What should the user do?

Be thorough and specific in your analysis. If you detect a scam, clearly state it. If it appears legitimate, explain why.
            """.trimIndent()
        } else {
            // Only text present
            """
You are a scam detection expert. Analyze the following content for potential scams, fraud, phishing attempts, or suspicious activity.

IMPORTANT: Respond in the same language as the input content.  Match the language of the content in the image.

Content to analyze:
$content

Please provide a comprehensive analysis covering:
1. **Risk Level**: Low, Medium, High, or Critical
2. **Red Flags**: List any suspicious elements (urgency tactics, too-good-to-be-true offers, suspicious links, impersonation, poor grammar, etc.)
3. **Legitimacy Indicators**: Any signs suggesting it might be legitimate
4. **Verdict**: Is this likely a scam? Explain your reasoning.
5. **Recommendations**: What should the user do?

Be thorough and specific in your analysis. If you detect a scam, clearly state it. If it appears legitimate, explain why.
            """.trimIndent()
        }
    }
    
    private suspend fun copyImageToInternalStorage(context: android.content.Context, sourceUri: Uri): Uri {
        return withContext(Dispatchers.IO) {
            try {
                val contentResolver = context.contentResolver
                val inputStream = contentResolver.openInputStream(sourceUri)

                if (inputStream != null) {
                    val timestamp = System.currentTimeMillis()
                    val fileName = "scam_image_${timestamp}.jpg"

                    val imagesDir = java.io.File(context.filesDir, "images")
                    if (!imagesDir.exists()) {
                        imagesDir.mkdirs()
                    }

                    val outputFile = java.io.File(imagesDir, fileName)

                    inputStream.use { input ->
                        outputFile.outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }

                    Log.d(TAG, "Copied image to: ${outputFile.absolutePath}")
                    Uri.fromFile(outputFile)
                } else {
                    Log.w(TAG, "Failed to open input stream for URI: $sourceUri")
                    sourceUri
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to copy image to internal storage", e)
                sourceUri
            }
        }
    }

    private suspend fun loadImageFromUri(context: android.content.Context, uri: Uri): Bitmap? {
        return withContext(Dispatchers.IO) {
            try {
                Log.d(TAG, "Opening input stream for URI: $uri")
                val bitmap = loadInferenceBitmap(context, uri)
                if (bitmap != null) {
                    Log.d(TAG, "Bitmap decoded successfully: ${bitmap.width}x${bitmap.height}")
                } else {
                    Log.w(TAG, "Failed to decode image URI: $uri")
                }
                bitmap
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load image from URI: $uri", e)
                null
            }
        }
    }
}
