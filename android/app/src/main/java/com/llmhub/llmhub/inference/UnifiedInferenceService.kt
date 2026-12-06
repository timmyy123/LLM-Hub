package com.llmhub.llmhub.inference

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.isLfm3Speech
import com.llmhub.llmhub.inference.LlmBackend
import kotlinx.coroutines.flow.Flow

/**
 * Unified Inference Service that routes requests to the engine for the model's format: LiteRT-LM (.litertlm),
 * llama.cpp (GGUF) or the system's Gemini Nano (ML Kit Prompt API).
 */
class UnifiedInferenceService(private val context: Context) : InferenceService {

    companion object {
        private const val TAG = "UnifiedInferenceService"
    }

    private val liteRtLmService by lazy { LiteRtLmInferenceService(context) }
    private val llamaCppService by lazy { LlamaCppInferenceService(context) }
    private val geminiNanoService by lazy { GeminiNanoInferenceService(context) }
    
    private var currentService: InferenceService = liteRtLmService
    private var currentModel: LLMModel? = null
    private var isVisionDisabled: Boolean = false
    private var isAudioDisabled: Boolean = false

    /** Where the next load's LFM3 speech projector runs (Live Camera's Audio Backend); later loads go back to the CPU. */
    fun setNextSpeechProjectorBackend(backend: SpeechProjectorBackend) {
        llamaCppService.nextSpeechProjectorBackend = backend
    }

    /** A spoken conversation on the loaded LFM3 speech model (GGUF); null for any other model. */
    suspend fun openVoiceSession(systemPrompt: String): LlamaCppVoiceSession? =
        if (currentService === llamaCppService && currentModel?.isLfm3Speech() == true) llamaCppService.openVoiceSession(systemPrompt)
        else null

    override suspend fun loadModel(model: LLMModel, preferredBackend: LlmBackend?, deviceId: String?): Boolean =
        loadModel(model, preferredBackend, disableVision = false, disableAudio = false, deviceId = deviceId)

    override suspend fun loadModel(
        model: LLMModel, 
        preferredBackend: LlmBackend?, 
        disableVision: Boolean, 
        disableAudio: Boolean,
        deviceId: String?
    ): Boolean {
        val modelPrefs = com.llmhub.llmhub.data.ModelPreferences.active(context)
        val cfg = modelPrefs.getModelConfig(model.name)
        // The backend the caller asked for wins, for every format: a feature's settings sheet (the Translator's CPU, say)
        // must not be replaced by a backend saved for the model elsewhere (AI Chat). Callers that want the saved choice
        // pass it (AI Chat and loadModelWithSavedConfig do); with nothing passed, the saved choice, then the defaults.
        val finalBackend = preferredBackend
            ?: cfg?.backend?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
            ?: if (model.modelFormat == "gguf") LlmBackend.CPU else null // GGUF starts on CPU
        // A caller-provided backend/device pair is a single selection: GPU with a null device means GPU, not a saved NPU
        // device from an older config.
        val finalDeviceId = if (preferredBackend != null) deviceId else cfg?.deviceId ?: deviceId
        val finalDisableVision = disableVision
        val finalDisableAudio = disableAudio

        // Every .litertlm file runs on LiteRT-LM (Gemma-4, Gemma-3n, Gemma-3 1B, Phi-4, Aion, custom imports).
        val targetService = when (model.modelFormat) {
            "gguf" -> llamaCppService
            com.llmhub.llmhub.data.GeminiNano.FORMAT -> geminiNanoService
            else -> liteRtLmService
        }

        // Same service and same model already loaded with same backend and same vision/audio modality settings: skip reload
        if (currentService == targetService) {
            val loaded = currentService.getCurrentlyLoadedModel()
            val currentBackend = currentService.getCurrentlyLoadedBackend()
            val usingLlamaCppFallback = currentService === llamaCppService
            val backendMatches = (finalBackend == null || finalBackend == currentBackend) &&
                (!usingLlamaCppFallback || finalDeviceId == llamaCppService.getCurrentlyLoadedDeviceId())
            val visionMatches = finalDisableVision == isVisionDisabled
            // llama.cpp ignores audio, except an LFM3 speech model, whose projector goes with audio on.
            val audioMatches = (usingLlamaCppFallback && !model.isLfm3Speech()) ||
                finalDisableAudio == isAudioDisabled
            // A changed MTP switch needs a new LiteRT-LM engine.
            val mtpMatches = currentService !== liteRtLmService || !liteRtLmService.mtpSettingChanged(model)
            // An LFM3 speech model's projector moves only on a load: another Audio Backend (Live Camera) reloads it.
            val projectorMatches = !usingLlamaCppFallback || !model.isLfm3Speech() ||
                llamaCppService.loadedSpeechProjectorBackend == llamaCppService.nextSpeechProjectorBackend
            if (loaded?.name == model.name &&
                backendMatches &&
                visionMatches &&
                audioMatches &&
                mtpMatches &&
                projectorMatches
            ) {
                Log.d(
                    "UnifiedInferenceService",
                    "Reusing already-loaded '${model.name}' with " +
                        if (usingLlamaCppFallback) "llama.cpp" else "current backend",
                )
                currentModel = model
                updateAgentTools(model)
                llamaCppService.nextSpeechProjectorBackend = SpeechProjectorBackend.CPU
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
        liteRtLmService.onCleared()
        llamaCppService.onCleared()
        geminiNanoService.onCleared()
    }

    override fun getCurrentlyLoadedModel(): LLMModel? {
        return currentService.getCurrentlyLoadedModel()
    }

    override fun getCurrentlyLoadedBackend(): LlmBackend? {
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
        liteRtLmService.setGenerationParameters(maxTokens, topK, topP, temperature, nGpuLayers, enableThinking, contextWindow)
        llamaCppService.setGenerationParameters(maxTokens, topK, topP, temperature, nGpuLayers, enableThinking, contextWindow)
        geminiNanoService.setGenerationParameters(maxTokens, topK, topP, temperature, nGpuLayers, enableThinking, contextWindow)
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
            "gguf" -> llamaCppService.getEffectiveMaxTokens(model)
            com.llmhub.llmhub.data.GeminiNano.FORMAT -> geminiNanoService.getEffectiveMaxTokens(model)
            else -> liteRtLmService.getEffectiveMaxTokens(model)
        }
    }

    override fun getLoadedContextSize(): Int? = currentService.getLoadedContextSize()

    /**
     * Activate or deactivate the Gemma-4 agent skills toolset.
     * Tools are enabled only for Gemma-4 models because they are specifically trained
     * for function calling via the LiteRT-LM SDK. All other models get tools cleared.
     */
    private var agentToolsEnabled: Boolean = true

    /** The Agent's tools for Gemini Nano's own function calling; null clears them. */
    fun setGeminiNanoTools(tools: List<com.google.mlkit.genai.schema.tools.FunctionDeclaration>?) {
        geminiNanoService.tools = tools
    }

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
