package com.llmhub.llmhub.data

import android.content.Context
import android.util.Log
import com.google.gson.Gson
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File

object ModelAvailabilityProvider {
    private const val PREFS_NAME = "model_prefs"
    private const val IMPORTED_MODELS_KEY = "imported_models"
    private val gson = Gson()

    /**
     * Catalog models found in storage, kept for the app run. Every feature screen and AI Chat asked for this list as
     * it opened, and each time checked every catalog model's files (an asset lookup that throws when missing, file
     * sizes, a header check). The catalog check now runs once; it runs again only when the models folder changes
     * (a download finishes, a model is deleted or imported), seen from one listing of that folder.
     */
    private val storageCacheLock = Mutex()
    @Volatile private var storageCache: List<LLMModel>? = null
    @Volatile private var storageCacheFingerprint: String? = null

    /** Drops the cached list; the next call checks the catalog again. */
    fun invalidate() {
        storageCache = null
        storageCacheFingerprint = null
    }

    suspend fun loadAvailableModels(context: Context, includeAsr: Boolean = false): List<LLMModel> = withContext(Dispatchers.IO) {
        val storageModels = storageModels(context)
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

        val importedModels = loadImportedModels(context)
        (storageModels + mlKitModels + importedModels)
            .distinctBy { it.name }
            .sortedBy { it.name.lowercase() }
    }

    /** Downloaded catalog models (speech recognizers included, ML Kit ones excluded), from the cache when the models
     *  folder has not changed. Call off the main thread. */
    private suspend fun storageModels(context: Context): List<LLMModel> = storageCacheLock.withLock {
        val fingerprint = modelsFolderFingerprint(context)
        storageCache?.takeIf { storageCacheFingerprint == fingerprint }?.let { return@withLock it }
        val scanned = ModelData.models
            .filter { model ->
                // Exclude non-LLM model types — they must not count as available LLM models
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
                !AsrModels.isMlKit(model) &&
                !model.name.contains("Kokoro", ignoreCase = true) &&
                // Exclude GGUF vision projectors and dependency files (mmproj files are not LLMs)
                !model.name.contains("mmproj", ignoreCase = true) &&
                !model.name.contains("Vision Projector", ignoreCase = true) &&
                !model.name.contains("projector", ignoreCase = true)
            }
            .mapNotNull { model -> resolveModelFromStorage(context, model) }
        // The listing from before the check: a model that finished during it is picked up by the next call.
        storageCache = scanned
        storageCacheFingerprint = fingerprint
        scanned
    }

    /** Name, size and date of each entry in the models folder. A finished, deleted or imported model changes it (a
     *  folder's date changes when a file in it is added or removed). */
    private fun modelsFolderFingerprint(context: Context): String {
        val entries = File(context.filesDir, "models").listFiles() ?: return ""
        return entries
            .map { "${it.name}:${if (it.isDirectory) 0 else it.length()}:${it.lastModified()}" }
            .sorted()
            .joinToString("|")
    }

    private fun resolveModelFromStorage(context: Context, model: LLMModel): LLMModel? {
        var isAvailable = false
        var actualSize = model.sizeBytes

        val assetPath = if (model.url.startsWith("file://models/")) {
            model.url.removePrefix("file://")
        } else {
            "models/${model.localFileName()}"
        }

        try {
            context.assets.open(assetPath).use { inputStream ->
                actualSize = inputStream.available().toLong()
                isAvailable = true
                Log.d("ModelAvailability", "Found asset model: $assetPath")
            }
        } catch (_: Exception) {
            val modelsDir = File(context.filesDir, "models")

            if ((model.modelFormat == "onnx") && model.additionalFiles.isNotEmpty()) {
                val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val onnxModelDir = File(modelsDir, modelDirName)
                Log.d("ModelAvailability", "Checking ONNX model: ${model.name}")
                Log.d("ModelAvailability", "  ONNX dir: ${onnxModelDir.absolutePath}, exists: ${onnxModelDir.exists()}")
                if (onnxModelDir.exists() && onnxModelDir.isDirectory) {
                    val files = onnxModelDir.listFiles() ?: emptyArray()
                    val fileCount = files.filter { it.length() > 0 }.size
                    val expectedFileCount = 1 + model.additionalFiles.size
                    val totalSize = files.sumOf { it.length() }
                    if (fileCount >= expectedFileCount && (!PinnedBundles.isPinned(model.name) || PinnedBundles.isComplete(context, model.name))) {
                        isAvailable = true
                        actualSize = totalSize
                        Log.d("ModelAvailability", "  ✓ ONNX model available: ${model.name} ($fileCount files)")
                    } else {
                        Log.d("ModelAvailability", "  ✗ ONNX incomplete: $fileCount/$expectedFileCount files")
                    }
                } else {
                    Log.d("ModelAvailability", "  ✗ ONNX dir does not exist: ${model.name}")
                }
            } else {
                val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val modelDir = File(modelsDir, modelDirName)
                val primaryFile = if (model.category == "music_generation" && model.additionalFiles.isNotEmpty()) File(modelDir, model.localFileName()) else File(modelsDir, model.localFileName())
                val legacyFile = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")
                Log.d("ModelAvailability", "Checking for model: ${model.name} (format: ${model.modelFormat})")
                Log.d("ModelAvailability", "  Primary path: ${primaryFile.absolutePath}, exists: ${primaryFile.exists()}")
                Log.d("ModelAvailability", "  Legacy path: ${legacyFile.absolutePath}, exists: ${legacyFile.exists()}")

                if (!primaryFile.exists() && legacyFile.exists()) {
                    Log.d("ModelAvailability", "Renaming legacy file to primary name")
                    legacyFile.renameTo(primaryFile)
                }

                if (primaryFile.exists()) {
                    val sizeKnown = model.sizeBytes > 0
                    val sizeOk = if (sizeKnown) {
                        // Require file to be at least 99% of expected size to filter out partial downloads
                        primaryFile.length() >= (model.sizeBytes * 0.99).toLong()
                    } else {
                        primaryFile.length() >= 10L * 1024 * 1024
                    }
                    val valid = isModelFileValid(primaryFile, model.modelFormat)
                    Log.d("ModelAvailability", "  File size: ${primaryFile.length()}, expected: ${model.sizeBytes}, sizeOk: $sizeOk, valid: $valid")
                    if (sizeOk && valid) {
                        isAvailable = true
                        actualSize = primaryFile.length()
                        Log.d("ModelAvailability", "  ✓ Model available: ${model.name}")
                    } else {
                        Log.d("ModelAvailability", "  ✗ Model NOT available (size or validation failed): ${model.name}")
                    }
                } else {
                    Log.d("ModelAvailability", "  ✗ Model file does not exist: ${model.name}")
                }
            }
        }

        return if (isAvailable) {
            model.copy(isDownloaded = true, sizeBytes = actualSize)
        } else {
            null
        }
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
