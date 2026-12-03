package com.llmhub.llmhub.inference

import android.graphics.Bitmap
import com.llmhub.llmhub.data.LLMModel
import kotlinx.coroutines.flow.Flow

/**
 * Interface for a service that can run model inference.
 */
interface InferenceService {
    /**
     * Load a model. For GGUF models an optional deviceId (e.g. "HTP0") may be supplied to request
     * Hexagon/NPU usage; implementations that don't support deviceId should ignore it.
     */
    suspend fun loadModel(model: LLMModel, preferredBackend: LlmBackend? = null, deviceId: String? = null): Boolean
    suspend fun loadModel(model: LLMModel, preferredBackend: LlmBackend? = null, disableVision: Boolean = false, disableAudio: Boolean = false, deviceId: String? = null): Boolean
    suspend fun unloadModel()
    suspend fun generateResponse(prompt: String, model: LLMModel): String
    suspend fun generateResponseStream(prompt: String, model: LLMModel): Flow<String>
    suspend fun generateResponseStreamWithSession(
        prompt: String, 
        model: LLMModel, 
        chatId: String, 
        images: List<Bitmap> = emptyList(), 
        audioData: ByteArray? = null,
        webSearchEnabled: Boolean = true,
        imagePaths: List<String> = emptyList()
    ): Flow<String>
    suspend fun resetChatSession(chatId: String)
    suspend fun onCleared()
    fun getCurrentlyLoadedModel(): LLMModel?
    /** Backend the current session was created with (GPU/CPU); null if unknown or not applicable. */
    fun getCurrentlyLoadedBackend(): LlmBackend?
    fun getMemoryWarningForImages(images: List<Bitmap>): String?
    fun wasSessionRecentlyReset(chatId: String): Boolean
    // Allow runtime update of generation parameters (from UI dialog)
    fun setGenerationParameters(maxTokens: Int?, topK: Int?, topP: Float?, temperature: Float?, nGpuLayers: Int? = null, enableThinking: Boolean? = null, contextWindow: Int? = null)
    /** GBNF grammar the next replies must follow, or null for free text. Only llama.cpp models apply it. */
    fun setOutputGrammar(grammar: String?) {}
    // Get current modality disabled states
    fun isVisionCurrentlyDisabled(): Boolean
    fun isAudioCurrentlyDisabled(): Boolean
    fun isGpuBackendEnabled(): Boolean
    fun isNpuBackendEnabled(): Boolean = false
    /** Decode speed in tok/s from the most recent generation; null if unavailable. */
    fun getLastDecodeSpeedTokPerSec(): Double? = null
    /** Tokens the engine generated in the most recent reply (its own count); null if unavailable. */
    fun getLastGeneratedTokenCount(): Int? = null
    /** Actual context window (in tokens) the model was loaded with; null if unknown. */
    fun getLoadedContextSize(): Int? = null
    // Return the applied/effective max tokens for a model (honors overrides)
    fun getEffectiveMaxTokens(model: LLMModel): Int
}
