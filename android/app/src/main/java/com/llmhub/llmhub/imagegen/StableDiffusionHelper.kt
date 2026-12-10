package com.llmhub.llmhub.imagegen

import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** Lists the Image Generator's models: downloaded LiteRT NPU builds and imported checkpoints. */
class StableDiffusionHelper(private val context: Context) {

    /**
     * The Image Generator's models, without scanning folders: downloaded catalog models from the saved download
     * record and imported checkpoints. A catalog model lives in sd_models/<name with underscores>/, the folder its
     * download extracted into.
     */
    suspend fun listModels(): List<ModelInfo> = withContext(Dispatchers.IO) {
        val modelDir = File(context.filesDir, "sd_models")
        val names = ModelAvailabilityProvider.downloadedNames(context)
        val models = ImageExtrasStore(context).checkpoints().toMutableList()
        val seenPaths = models.mapTo(HashSet()) { it.path }
        ModelData.models
            .filter { it.category == "image_generation" && it.modelFormat == "litert_npu" && it.name in names }
            .forEach { model ->
                val root = File(modelDir, model.name.replace(" ", "_"))
                if (seenPaths.add(root.absolutePath)) {
                    models.add(ModelInfo(name = root.name, type = ModelType.LITERT_NPU, path = root.absolutePath, isReady = true))
                }
            }
        models
    }

    companion object {
        /** Whether to show the Image Generator at all: only when this phone's catalog offers an image model. */
        suspend fun isOffered(): Boolean = withContext(Dispatchers.IO) {
            ModelData.models.any { it.category == "image_generation" }
        }

        /** Files of a LiteRT NPU build, as laid out by ModelData's per-SoC downloads. */
        val LITERT_FILES = listOf("diffusion.tflite", "decoder.tflite", "clip.tflite", "vocab.json", "merges.txt")
        const val DEFAULT_NEGATIVE_PROMPT = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"
    }
}

/**
 * Model information
 */
data class ModelInfo(
    val name: String,
    val type: ModelType,
    val path: String,
    val isReady: Boolean
)

/**
 * Model backend type
 */
enum class ModelType {
    SDCPP,      // Imported checkpoint with runtime LoRA/encoder controls
    LITERT_NPU  // Per-SoC LiteRT build (Google Tensor TPU), fixed 512x512
}
