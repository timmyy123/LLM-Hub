package com.llmhub.llmhub.data

import android.content.Context
import android.util.Log
import com.google.gson.Gson
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

object ModelAvailabilityProvider {
    private const val PREFS_NAME = "model_prefs"
    private const val IMPORTED_MODELS_KEY = "imported_models"
    private val gson = Gson()

    private val recordBuildLock = Mutex()

    suspend fun loadAvailableModels(context: Context, includeAsr: Boolean = false): List<LLMModel> = withContext(Dispatchers.IO) {
        val recorded = recordedModels(context)
            .filter { includeAsr || it.category != "asr" }
        // ML Kit recognizers have no file of ours: the system reports whether they are ready.
        val mlKitModels = if (includeAsr) {
            ModelData.models.filter { AsrModels.isMlKit(it) }.mapNotNull { model ->
                model.takeIf {
                    com.llmhub.llmhub.inference.MlKitAsrEngine.status(it) ==
                        com.google.mlkit.genai.common.FeatureStatus.AVAILABLE
                }?.copy(isDownloaded = true)
            }
        } else emptyList()
        // Gemini Nano belongs to the system too, but nothing asks AICore here: the download record says whether it is
        // ready (AI Models writes it after asking AICore once and after the system download).
        val recordedNames = downloadedNames(context)
        val geminiNano = ModelData.models.filter { GeminiNano.isGeminiNano(it) && it.name in recordedNames }
            .map { it.copy(isDownloaded = true) }

        val importedModels = loadImportedModels(context)
        (recorded + mlKitModels + geminiNano + importedModels)
            .distinctBy { it.name }
            .sortedBy { it.name.lowercase() }
    }

    /**
     * Downloaded catalog models from DownloadedModelsRecord: no file is checked. Every feature screen and AI Chat used
     * to check every catalog model's files as it opened (an asset lookup that throws when missing, sizes, a header
     * check); AI Chat did it on the main thread.
     */
    private suspend fun recordedModels(context: Context): List<LLMModel> {
        val names = downloadedNames(context)
        return ModelData.models
            .filter { isListedModel(it) && it.name in names }
            .map { it.copy(isDownloaded = true) }
    }

    /** Names of the downloaded catalog models (every category), from the saved record; builds it once if missing. */
    suspend fun downloadedNames(context: Context): Set<String> = withContext(Dispatchers.IO) {
        DownloadedModelsRecord.names(context) ?: buildRecord(context)
    }

    /**
     * Settings > Sync downloaded models: checks every catalog model's files again and replaces the saved record (for
     * files added or removed outside the app). Returns how many models are downloaded, imported ones included.
     */
    suspend fun syncWithFiles(context: Context): Int = withContext(Dispatchers.IO) {
        recordBuildLock.withLock {
            val (downloaded, partial) = checkAllFiles(context)
            // A download running right now may have written nothing yet: it stays a started one.
            val running = DownloadedModelsRecord.startedNames(context).orEmpty()
                .filter { com.llmhub.llmhub.service.ModelDownloadService.isDownloading(it) }
            // Gemini Nano has no file to find: keep what the record says about it.
            val systemRecorded = DownloadedModelsRecord.names(context).orEmpty()
                .filter { name -> ModelData.models.any { it.name == name && GeminiNano.isGeminiNano(it) } }
            DownloadedModelsRecord.replace(context, downloaded + systemRecorded, partial + running)
        }
        loadAvailableModels(context, includeAsr = true).size
    }

    /** Once, on the first launch with this version: finds the downloaded models from their files and saves them. */
    private suspend fun buildRecord(context: Context): Set<String> = recordBuildLock.withLock {
        DownloadedModelsRecord.names(context)?.let { return@withLock it }
        val (downloaded, partial) = checkAllFiles(context)
        DownloadedModelsRecord.initialize(context, downloaded, partial)
    }

    /**
     * Checks the files of every catalog model (the same check as AI Models, for every category, so the record also
     * serves Music Generator, Video Generator and the other model screens). Returns the downloaded models and the ones
     * with a partial download. ML Kit recognizers have no file of ours.
     */
    private fun checkAllFiles(context: Context): Pair<Set<String>, Set<String>> {
        val states = ModelData.models
            .filterNot { it.isSystemManaged() }
            .map { it.localDownloadState(context) }
        val downloaded = states.filter { it.isDownloaded }.map { it.name }.toSet()
        val partial = states.filter { !it.isDownloaded && it.downloadedBytes > 0 }.map { it.name }.toSet()
        return downloaded to partial
    }

    /** Catalog models that count as LLMs (or file-based speech recognizers) for the lists. */
    private fun isListedModel(model: LLMModel): Boolean =
        model.category != "embedding" &&
            model.category != "imageGeneration" &&
            model.category != "videoGeneration" &&
            model.category != "video_generation" &&
            model.category != "imageUpscale" &&
            model.category != "image_upscale" &&
            model.category != InpaintModels.CATEGORY &&
            model.category != "tts" &&
            model.category != "textToSpeech" &&
            model.category != "music_generation" &&
            !model.isSystemManaged() &&
            !model.name.contains("Kokoro", ignoreCase = true) &&
            // Exclude GGUF vision projectors and dependency files (mmproj files are not LLMs)
            !model.name.contains("mmproj", ignoreCase = true) &&
            !model.name.contains("Vision Projector", ignoreCase = true) &&
            !model.name.contains("projector", ignoreCase = true)

    /** Imported Stable Diffusion models (QNN or MNN zips extracted into sd_models/), read from preferences. */
    fun loadImportedImageModels(context: Context): List<LLMModel> = try {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val json = prefs.getString(IMPORTED_MODELS_KEY, null)
        val imported = json?.let { gson.fromJson(it, Array<LLMModel>::class.java)?.toList() }.orEmpty()
        imported.filter { it.isDownloaded && (it.category == "qnn_npu" || it.category == "mnn_cpu") }
    } catch (e: Exception) {
        Log.w("ModelAvailability", "Failed to load imported image models: ${e.message}")
        emptyList()
    }

    /** Downloaded imported (custom) LLMs, read from preferences. Does file I/O: call off the main thread. */
    fun loadImportedModels(context: Context): List<LLMModel> {
        return try {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val json = prefs.getString(IMPORTED_MODELS_KEY, null) ?: return emptyList()
            val imported = gson.fromJson(json, Array<LLMModel>::class.java)?.toList().orEmpty()
            // Filter out non-LLM models (qnn_npu, mnn_cpu, vision projectors)
            imported.filter {
                it.isDownloaded &&
                it.modelFormat != "task" && // MediaPipe .task LLMs can no longer be run
                it.category != "qnn_npu" &&
                it.category != "mnn_cpu" &&
                !it.name.contains("mmproj", ignoreCase = true) &&
                !it.name.contains("Vision Projector", ignoreCase = true) &&
                !it.name.contains("projector", ignoreCase = true)
            }
        } catch (e: Exception) {
            Log.w("ModelAvailability", "Failed to load imported models: ${e.message}")
            emptyList()
        }
    }
}
