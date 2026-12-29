package com.llmhub.llmhub.data

import android.content.SharedPreferences
import com.llmhub.llmhub.inference.LlmBackend

data class ModelRequirements(
    val minRamGB: Int,
    val recommendedRamGB: Int
)

data class LLMModel(
    val name: String,
    val description: String,
    val url: String,
    val category: String,
    val sizeBytes: Long,
    val source: String,
    val supportsVision: Boolean,
    val supportsAudio: Boolean = false, // New: whether model supports audio input
    val supportsThinking: Boolean = false,
    val supportsGpu: Boolean = false,
    val supportsMtp: Boolean = true,
    val requirements: ModelRequirements,
    val contextWindowSize: Int = 2048, // Default context window size in tokens
    val modelFormat: String = "task", // "litertlm" (LiteRT-LM), "gguf" (llama.cpp); "onnx" and "task" only for catalog speech models
    val additionalFiles: List<String> = emptyList(), // Additional files required (for ONNX models that have separate data files)
    /**
     * Imported GGUF models only: a chat format typed by the user, with {{SYSTEM}}, {{USER}} and {{ASSISTANT}}
     * placeholders for one exchange. Null uses the model file's own chat template.
     */
    val promptTemplate: String? = null,
    var isDownloaded: Boolean = false,
    var isDownloading: Boolean = false, // New: whether a download is currently in progress for this model
    var isExtracting: Boolean = false, // Whether ZIP extraction is in progress
    var isPaused: Boolean = false, // Whether download is paused
    var downloadProgress: Float = 0f,
    var downloadedBytes: Long = 0L,
    var totalBytes: Long? = null,
    var downloadSpeedBytesPerSec: Long? = null
)

fun LLMModel.hasNativeVoiceSupport(): Boolean {
    return this.supportsAudio && 
           (this.name.contains("Gemma-3n", ignoreCase = true) ||
            this.name.contains("Gemma-4 E2", ignoreCase = true) ||
            this.name.contains("Gemma-4 E4", ignoreCase = true))
}

/** Gemma-4 12B in LiteRT-LM format: it runs only on the GPU. */
fun LLMModel.isLiteRtLmGemma4_12B(): Boolean = modelFormat == "litertlm" &&
    (name.contains("Gemma-4 12B", ignoreCase = true) || name.contains("Gemma 4 12B", ignoreCase = true))

/**
 * The backend a feature starts with for this model until the user picks another in the model sheet: the CPU for
 * LiteRT-LM (.litertlm) LLMs and for GGUF, except Gemma-4 12B LiteRT-LM, which runs only on the GPU.
 * NPU builds and other formats keep the rule they had (the GPU when the model supports it).
 */
fun LLMModel.defaultLlmBackend(): LlmBackend = when {
    // NPU builds keep their own handling (they run on the NPU whatever is picked here): unchanged from before.
    ModelData.isLiteRtLmNpuChatModel(this) || modelFormat.contains("npu", ignoreCase = true) ->
        if (supportsGpu) LlmBackend.GPU else LlmBackend.CPU
    isLiteRtLmGemma4_12B() -> LlmBackend.GPU
    modelFormat == "litertlm" || modelFormat == "gguf" -> LlmBackend.CPU
    supportsGpu -> LlmBackend.GPU
    else -> LlmBackend.CPU
}

private val LFM3_SPEECH_NAME = Regex("""lfm3[ _-](audio|omni)""", RegexOption.IGNORE_CASE)

/**
 * LiquidAI's LFM3 speech models (LFM3 Audio 2B, LFM3 Omni 2B, GGUF): they hear audio and answer with interleaved
 * text and speech through their projector (llmhub_voice.h). Not the projector entries themselves.
 */
fun LLMModel.isLfm3Speech(): Boolean = modelFormat == "gguf" && LFM3_SPEECH_NAME.containsMatchIn(name) &&
    !name.contains("Projector", ignoreCase = true) && !name.contains("mmproj", ignoreCase = true)


/**
 * The longest recording an LFM3 speech model takes at once, everywhere it hears audio (AI Chat, Transcriber, VibeVoice,
 * Live Camera): what its context holds, about 12.5 positions a second, leaving 1K for the rest of the prompt and the
 * reply, at most 10 minutes. Other audio models keep their own limits (Gemma about 30 s).
 */
fun lfm3AudioLimitMs(contextSize: Int?): Long {
    val seconds = ((contextSize ?: 4096) - 1024).coerceAtLeast(256) / 12.5
    return minOf((seconds * 1000).toLong(), 600_000L)
}

/** LFM3 Omni 2B: an LFM3 speech model that also sees images (Live Camera). */
fun LLMModel.isLfm3Omni(): Boolean = isLfm3Speech() && name.contains("omni", ignoreCase = true)

/**
 * Takes a video in AI Chat (with its vision on). GGUF: llama.cpp's video helper lays the frames out in the model's video
 * template (LFM3 Omni also hears the soundtrack). Gemma 4 and Gemma 3n (LiteRT-LM): their model cards list video, given
 * as frames; released LiteRT-LM has no video type, so the frames go in as images.
 */
fun LLMModel.takesVideo(): Boolean = supportsVision && (modelFormat == "gguf" ||
    (modelFormat == "litertlm" && listOf("Gemma-4", "Gemma 4", "Gemma-3n", "Gemma 3n").any { name.contains(it, ignoreCase = true) }))

/** LiquidAI's LFM3 family: thinks in a <think> block by default and can be switched off per request. */
fun LLMModel.isLfm3(): Boolean = name.contains("lfm3", ignoreCase = true)

/**
 * Gemma 4 26B-A4B and 31B GGUF builds. Their chat template turns thinking on with <|think|> in the system turn
 * and off with an empty thought channel, so they get the same thinking switch as other thinking models.
 */
fun LLMModel.isGemma4GgufThinking(): Boolean =
    modelFormat == "gguf" &&
        (name.contains("Gemma-4 26B-A4B", ignoreCase = true) || name.contains("Gemma 4 26B-A4B", ignoreCase = true) ||
            name.contains("Gemma-4 31B", ignoreCase = true) || name.contains("Gemma 4 31B", ignoreCase = true)) &&
        !name.contains("Vision Projector", ignoreCase = true)

/** Thinking Machines' Inkling 2 GGUF builds: their own block format and a thinking-effort switch (InklingFormat). */
fun LLMModel.isInkling2(): Boolean =
    modelFormat == "gguf" && name.contains("Inkling", ignoreCase = true) && !name.contains("Vision Projector", ignoreCase = true)

/** Meta's Muse Glimmer 1.5 GGUF builds: a new system header, with the thinking level as a number (MuseGlimmer15Format). */
fun LLMModel.isMuseGlimmer15(): Boolean =
    (name.contains("Muse Glimmer 1.5", ignoreCase = true) || name.contains("muse-glimmer-1.5", ignoreCase = true)) &&
        !name.contains("Vision Projector", ignoreCase = true)

/** Microsoft's Aion 1.0 Instruct GGUF builds: Phi-3's markers with their own system turn and no newlines (AionFormat). */
fun LLMModel.isAionGguf(): Boolean =
    modelFormat == "gguf" && Regex("\\baion", RegexOption.IGNORE_CASE).containsMatchIn(name)

/** Mistral 5 Nano (NemoChonk) GGUF builds: a settings block with the thinking level and [THINK] blocks (Mistral5Format). */
fun LLMModel.isMistral5Nano(): Boolean =
    modelFormat == "gguf" && !name.contains("Vision Projector", ignoreCase = true) &&
        (name.contains("Mistral 5 Nano", ignoreCase = true) || name.contains("mistral-5-nano", ignoreCase = true) ||
            name.contains("NemoChonk", ignoreCase = true))

/**
 * A feature's thinking switch outside AI Chat. LFM3 starts with thinking off and remembers its own choice per
 * model; every other model keeps the feature's existing [key] and [default].
 */
fun SharedPreferences.featureThinking(model: LLMModel?, key: String, default: Boolean): Boolean =
    if (model?.isLfm3() == true) getBoolean("lfm3_thinking_${model.name}", false) else getBoolean(key, default)

fun SharedPreferences.Editor.putFeatureThinking(model: LLMModel?, key: String, enabled: Boolean): SharedPreferences.Editor =
    if (model?.isLfm3() == true) putBoolean("lfm3_thinking_${model.name}", enabled) else putBoolean(key, enabled)