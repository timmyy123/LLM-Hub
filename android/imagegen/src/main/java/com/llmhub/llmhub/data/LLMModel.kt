package com.llmhub.llmhub.data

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
