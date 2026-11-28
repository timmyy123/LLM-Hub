package com.llmhub.llmhub.inference

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.llmhub.llmhub.data.LLMModel
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import kotlinx.coroutines.flow.Flow

/**
 * Unified Inference Service that routes requests to the appropriate backend Service
 * (MediaPipe or ONNX) based on the model format.
 */
class UnifiedInferenceService(private val context: Context) : InferenceService {

    companion object {
        private const val TAG = "UnifiedInferenceService"
    }

    private val mediaPipeService by lazy { MediaPipeInferenceService(context) }
    private val liteRtLmService by lazy { LiteRtLmInferenceService(context) }
    private val onnxService by lazy { OnnxInferenceService(context) }
    private val llamaCppService by lazy { LlamaCppInferenceService(context) }
    
    private var currentService: InferenceService = mediaPipeService
    private var currentModel: LLMModel? = null
    private var isVisionDisabled: Boolean = false
    private var isAudioDisabled: Boolean = false

    override suspend fun loadModel(model: LLMModel, preferredBackend: LlmInference.Backend?, deviceId: String?): Boolean =
        loadModel(model, preferredBackend, disableVision = false, disableAudio = false, deviceId = deviceId)

    override suspend fun loadModel(
        model: LLMModel, 
        preferredBackend: LlmInference.Backend?, 
        disableVision: Boolean, 
        disableAudio: Boolean,
        deviceId: String?
    ): Boolean {
        val modelPrefs = com.llmhub.llmhub.data.ModelPreferences(context)
        val cfg = modelPrefs.getModelConfig(model.name)
        val finalBackend = if (model.modelFormat == "gguf" && preferredBackend != null) {
            preferredBackend
        } else if (cfg?.backend != null) {
            try { LlmInference.Backend.valueOf(cfg.backend) } catch (_: Exception) { preferredBackend }
        } else if (model.modelFormat == "gguf") {
            // No per-model choice or caller override: GGUF starts on CPU.
            LlmInference.Backend.CPU
        } else {
            preferredBackend
        }
        // For GGUF, a caller-provided backend/device pair is a single selection:
        // GPU with a null device means GPU, not a saved NPU device from an older config.
        val finalDeviceId = if (model.modelFormat == "gguf" && preferredBackend != null) {
            deviceId
        } else if (model.modelFormat == "gguf") {
            cfg?.deviceId
        } else {
            cfg?.deviceId ?: deviceId
        }
        val finalDisableVision = disableVision
        val finalDisableAudio = disableAudio

        // .litertlm files run on LiteRT-LM (Gemma-4, Phi-4, Aion, the Gemma-3 1B NPU builds and custom imports), except
        // Gemma-3n, which stays on MediaPipe's LLM Inference API with the legacy .task files.
        val isGemma3n = model.name.contains("Gemma-3n", ignoreCase = true)
        val targetService = when (model.modelFormat) {
            "onnx" -> onnxService
            "gguf" -> llamaCppService
            "litertlm" -> if (isGemma3n) mediaPipeService else liteRtLmService
            else -> mediaPipeService
        }

        // Same service and same model already loaded with same backend and same vision/audio modality settings: skip reload
        if (currentService == targetService) {
            val loaded = currentService.getCurrentlyLoadedModel()
            val currentBackend = currentService.getCurrentlyLoadedBackend()
            val usingLlamaCppFallback = currentService === llamaCppService
            val backendMatches = (finalBackend == null || finalBackend == currentBackend) &&
                (!usingLlamaCppFallback || finalDeviceId == llamaCppService.getCurrentlyLoadedDeviceId())
            // ONNX models: a modality the model doesn't have can't differ (the ONNX engine always reports audio off), so
            // it doesn't force a reload on the first message after the sheet's Load.
            val usingOnnx = currentService === onnxService
            val visionMatches = (usingOnnx && !model.supportsVision) || finalDisableVision == isVisionDisabled
            val audioMatches = usingLlamaCppFallback || (usingOnnx && !model.supportsAudio) ||
                finalDisableAudio == isAudioDisabled
            // A changed MTP switch needs a new LiteRT-LM engine.
            val mtpMatches = currentService !== liteRtLmService || !liteRtLmService.mtpSettingChanged(model)
            if (loaded?.name == model.name &&
                backendMatches &&
                visionMatches &&
                audioMatches &&
                mtpMatches
            ) {
                Log.d(
                    "UnifiedInferenceService",
                    "Reusing already-loaded '${model.name}' with " +
                        if (usingLlamaCppFallback) "llama.cpp" else "current backend",
                )
                currentModel = model
                updateAgentTools(model)
                return true
            }
        }

        // If switching services, or configuration changed, unload the old one
        if (currentModel != null) {
            currentService.unloadModel()
        }

        try {
            val loadedService = if (targetService.loadModel(
                    model,
                    finalBackend,
                    finalDisableVision,
                    finalDisableAudio,
                    finalDeviceId,
                )) targetService else null
            val success = loadedService != null
            if (!success) {
                currentModel = null
                throw AllBackendsFailedException("All compatible backends failed to load model '${model.name}'")
            }
            currentService = loadedService
            currentModel = model
            isVisionDisabled = loadedService.isVisionCurrentlyDisabled()
            isAudioDisabled = loadedService.isAudioCurrentlyDisabled()
            updateAgentTools(model)
            return true
        } catch (e: AllBackendsFailedException) {
            currentModel = null
            throw e
        } catch (e: Exception) {
            Log.e("UnifiedInferenceService", "Failed to load model '${model.name}'", e)
            currentModel = null
            throw AllBackendsFailedException("Failed to load model '${model.name}': ${e.message}")
        }
    }

    override suspend fun unloadModel() {
        currentService.unloadModel()
        currentModel = null
    }

    override suspend fun generateResponse(prompt: String, model: LLMModel): String {
        return currentService.generateResponse(prompt, model)
    }

    override suspend fun generateResponseStream(prompt: String, model: LLMModel): Flow<String> {
        return currentService.generateResponseStream(prompt, model)
    }

    override suspend fun generateResponseStreamWithSession(
        prompt: String,
        model: LLMModel,
        chatId: String,
        images: List<Bitmap>,
        audioData: ByteArray?,
        webSearchEnabled: Boolean,
        imagePaths: List<String>
    ): Flow<String> {
        return currentService.generateResponseStreamWithSession(prompt, model, chatId, images, audioData, webSearchEnabled, imagePaths)
    }

    override suspend fun resetChatSession(chatId: String) {
        currentService.resetChatSession(chatId)
    }

    override suspend fun onCleared() {
        mediaPipeService.onCleared()
        liteRtLmService.onCleared()
        onnxService.onCleared()
        llamaCppService.onCleared()
    }

    override fun getCurrentlyLoadedModel(): LLMModel? {
        return currentService.getCurrentlyLoadedModel()
    }

    override fun getCurrentlyLoadedBackend(): LlmInference.Backend? {
        return currentService.getCurrentlyLoadedBackend()
    }

    override fun getLastDecodeSpeedTokPerSec(): Double? = currentService.getLastDecodeSpeedTokPerSec()

    override fun getLastGeneratedTokenCount(): Int? = currentService.getLastGeneratedTokenCount()

    override fun getMemoryWarningForImages(images: List<Bitmap>): String? {
        return currentService.getMemoryWarningForImages(images)
    }

    override fun wasSessionRecentlyReset(chatId: String): Boolean {
        return currentService.wasSessionRecentlyReset(chatId)
    }

    override fun setGenerationParameters(maxTokens: Int?, topK: Int?, topP: Float?, temperature: Float?, nGpuLayers: Int?, enableThinking: Boolean?, contextWindow: Int?) {
        mediaPipeService.setGenerationParameters(maxTokens, topK, topP, temperature, nGpuLayers, enableThinking, contextWindow)
        liteRtLmService.setGenerationParameters(maxTokens, topK, topP, temperature, nGpuLayers, enableThinking, contextWindow)
        onnxService.setGenerationParameters(maxTokens, topK, topP, temperature, nGpuLayers, enableThinking, contextWindow)
        llamaCppService.setGenerationParameters(maxTokens, topK, topP, temperature, nGpuLayers, enableThinking, contextWindow)
    }

    override fun setOutputGrammar(grammar: String?) {
        llamaCppService.setOutputGrammar(grammar)
    }

    override fun isVisionCurrentlyDisabled(): Boolean {
        return currentService.isVisionCurrentlyDisabled()
    }

    override fun isAudioCurrentlyDisabled(): Boolean {
        return currentService.isAudioCurrentlyDisabled()
    }

    override fun isGpuBackendEnabled(): Boolean {
        return currentService.isGpuBackendEnabled()
    }

    override fun isNpuBackendEnabled(): Boolean {
        return currentService.isNpuBackendEnabled()
    }

    override fun getEffectiveMaxTokens(model: LLMModel): Int {
        return when (model.modelFormat) {
            "onnx" -> onnxService.getEffectiveMaxTokens(model)
            "gguf" -> llamaCppService.getEffectiveMaxTokens(model)
            "litertlm" -> liteRtLmService.getEffectiveMaxTokens(model)
            else -> mediaPipeService.getEffectiveMaxTokens(model)
        }
    }

    override fun getLoadedContextSize(): Int? = currentService.getLoadedContextSize()

    /**
     * Activate or deactivate the Gemma-4 agent skills toolset.
     * Tools are enabled only for Gemma-4 models because they are specifically trained
     * for function calling via the LiteRT-LM SDK. All other models get tools cleared.
     */
    private var agentToolsEnabled: Boolean = true

    fun setAgentToolsEnabled(enabled: Boolean) {
        agentToolsEnabled = enabled
        currentModel?.let { updateAgentTools(it) }
    }

    private fun updateAgentTools(model: LLMModel) {
        // Only Gemma-4 was trained for LiteRT-LM function calling; other .litertlm models (Gemma-3n, Phi-4, Aion,
        // Gemma-3 1B) chat without tools.
        if (agentToolsEnabled && model.modelFormat == "litertlm" && model.name.contains("Gemma-4", ignoreCase = true)) {
            liteRtLmService.setAgentTools(ChatAgentSkillsTools(context))
        } else {
            liteRtLmService.setAgentTools(null)
        }
    }
}
