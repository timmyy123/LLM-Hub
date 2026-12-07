package com.llmhub.llmhub.data

import android.content.Context
import java.io.File

/** Which network an Object Eraser model file holds; each has its own input layout. */
enum class InpaintKind { MIGAN, LAMA }

/**
 * Image tools whose model is one .tflite file: Object Eraser and Background Remover. Each model lives in
 * files/<tool folder>/<safe name>/model.tflite. The download goes to files/models/<file name> first and is moved
 * there once it is complete.
 */
object SingleTfliteModels {
    const val FILE_NAME = "model.tflite"

    /** The tool folders in files/, one per category. */
    val DIRS: List<String> get() = listOf(InpaintModels.DIR, BgRemovalModels.DIR)

    private fun dirOf(category: String?): String? = when (category) {
        InpaintModels.CATEGORY -> InpaintModels.DIR
        BgRemovalModels.CATEGORY -> BgRemovalModels.DIR
        else -> null
    }

    fun handles(model: LLMModel): Boolean = dirOf(model.category) != null

    fun safeName(name: String): String = name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")

    fun modelDir(context: Context, model: LLMModel): File =
        File(File(context.filesDir, requireNotNull(dirOf(model.category)) { "Not a single-file tool model: ${model.name}" }), safeName(model.name))

    fun modelFile(context: Context, model: LLMModel): File = File(modelDir(context, model), FILE_NAME)

    /** The partial or finished download before it is moved into [modelDir]. */
    fun downloadFile(context: Context, model: LLMModel): File =
        File(File(context.filesDir, "models"), model.localFileName())

    fun isComplete(file: File, model: LLMModel): Boolean =
        file.isFile && (if (model.sizeBytes > 0) file.length() >= model.sizeBytes else file.length() > 0)
}

/** Object Eraser (image inpainting) models: catalog names and where their files live (see [SingleTfliteModels]). */
object InpaintModels {
    const val CATEGORY = "image_inpainting"
    const val DIR = "inpaint_models"
    const val FILE_NAME = SingleTfliteModels.FILE_NAME

    const val MIGAN_NAME = "MI-GAN 512 (Quick)"
    const val LAMA_NAME = "Big LaMa 512 (HD)"

    fun safeName(name: String): String = SingleTfliteModels.safeName(name)

    fun modelDir(context: Context, model: LLMModel): File = SingleTfliteModels.modelDir(context, model)

    fun modelFile(context: Context, model: LLMModel): File = SingleTfliteModels.modelFile(context, model)

    /** The partial or finished download before it is moved into [modelDir]. */
    fun downloadFile(context: Context, model: LLMModel): File = SingleTfliteModels.downloadFile(context, model)

    fun kindOf(model: LLMModel): InpaintKind =
        if (model.name == LAMA_NAME) InpaintKind.LAMA else InpaintKind.MIGAN

    fun isComplete(file: File, model: LLMModel): Boolean = SingleTfliteModels.isComplete(file, model)

    /** Downloaded models by kind, in catalog order, from the saved download record (no file checks). */
    suspend fun installed(context: Context): Map<InpaintKind, File> {
        val names = ModelAvailabilityProvider.downloadedNames(context)
        return ModelData.inpaintingModels.filter { it.name in names }.associate { kindOf(it) to modelFile(context, it) }
    }
}

/** Background Remover models: catalog names and where their files live (see [SingleTfliteModels]). */
object BgRemovalModels {
    const val CATEGORY = "background_removal"
    const val DIR = "bg_removal_models"

    const val ORMBG_NAME = "ormbg 1024"

    /** Downloaded models in catalog order, with their files, from the saved download record (no file checks). */
    suspend fun installed(context: Context): List<Pair<LLMModel, File>> {
        val names = ModelAvailabilityProvider.downloadedNames(context)
        return ModelData.bgRemovalModels.filter { it.name in names }.map { it to SingleTfliteModels.modelFile(context, it) }
    }
}
