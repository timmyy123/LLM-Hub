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
            DownloadedModelsRecord.replace(context, downloaded, partial + running)
        }
        downloadedNames(context).size + loadImportedImageModels(context).size
    }

    /** Once, on the first launch with this version: finds the downloaded models from their files and saves them. */
    private suspend fun buildRecord(context: Context): Set<String> = recordBuildLock.withLock {
        DownloadedModelsRecord.names(context)?.let { return@withLock it }
        val (downloaded, partial) = checkAllFiles(context)
        DownloadedModelsRecord.initialize(context, downloaded, partial)
    }

    /**
     * Checks the files of every catalog model (the same check as AI Models). Returns the downloaded models and the ones
     * with a partial download.
     */
    private fun checkAllFiles(context: Context): Pair<Set<String>, Set<String>> {
        val states = ModelData.models
            .map { it.localDownloadState(context) }
        val downloaded = states.filter { it.isDownloaded }.map { it.name }.toSet()
        val partial = states.filter { !it.isDownloaded && it.downloadedBytes > 0 }.map { it.name }.toSet()
        return downloaded to partial
    }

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
}
