package com.llmhub.llmhub.viewmodels

import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.flow.retryWhen

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelData
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import com.llmhub.llmhub.data.ModelDownloader
import io.ktor.client.HttpClient
import io.ktor.client.engine.android.Android
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.onCompletion
import android.app.Application
import androidx.lifecycle.AndroidViewModel
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.data.matchesOwnModelFile
import android.content.Context
import com.llmhub.llmhub.BuildConfig
import com.llmhub.llmhub.data.isModelFileValid
import com.llmhub.llmhub.data.hasCompleteDownloadedBundle
import com.llmhub.llmhub.data.isVideoGenerationModel
import com.llmhub.llmhub.data.bundleDirectory
import com.google.gson.Gson
import android.net.Uri
import com.google.gson.JsonParser
import java.net.HttpURLConnection
import java.net.URL

data class HuggingFaceModelFile(
    val repo: String,
    val path: String,
    val sizeBytes: Long
) {
    val isProjector: Boolean get() = path.contains("mmproj", true) || path.contains("projector", true)
    val downloadUrl: String get() = "https://huggingface.co/$repo/resolve/main/${path.replace(" ", "%20")}" // Direct HF resolve endpoint.
}

class ModelDownloadViewModel(application: Application) : AndroidViewModel(application) {
    private val _models = MutableStateFlow<List<LLMModel>>(emptyList())
    val models: StateFlow<List<LLMModel>> = _models.asStateFlow()
    
    private val _hfToken = MutableStateFlow<String?>(null)
    val hfToken: StateFlow<String?> = _hfToken.asStateFlow()

    private val _downloadErrors = MutableSharedFlow<Pair<String, String>>()
    val downloadErrors: SharedFlow<Pair<String, String>> = _downloadErrors.asSharedFlow()

    private val ktorClient = HttpClient(Android)
    private val context = application.applicationContext
    private var modelDownloader: ModelDownloader

    private var lastProgressMap: MutableMap<String, Pair<Long, Float>> = mutableMapOf()

    private val downloadJobs = mutableMapOf<String, kotlinx.coroutines.Job>()

    companion object {
        private const val PREFS_NAME = "model_prefs"
        private const val KEY_CUSTOM_HF_TOKEN = "custom_hf_token"

        /**
         * Returns the Hugging Face token the user entered in Settings, or an empty string.
         * The app ships no token of its own.
         */
        fun getCustomToken(context: Context): String {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val custom = prefs.getString(KEY_CUSTOM_HF_TOKEN, null)?.trim()
            return custom.orEmpty()
        }

        /**
         * Returns the user's token, or null when they have not set one.
         */
        fun getEffectiveToken(context: Context): String? = getCustomToken(context).ifEmpty { null }

        /**
         * Saves or clears the user-provided custom token.
         */
        fun setCustomToken(context: Context, token: String?) {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val clean = token?.trim()?.takeIf { it.isNotEmpty() }
            if (clean == null) {
                prefs.edit().remove(KEY_CUSTOM_HF_TOKEN).remove("hf_token").apply()
            } else {
                prefs.edit().putString(KEY_CUSTOM_HF_TOKEN, clean).apply()
            }
        }
    }

    init {
        // The user's own Hugging Face token, if they set one in Settings.
        val effectiveToken = getEffectiveToken(context)
        _hfToken.value = effectiveToken
        
        // Initialize ModelDownloader with token
        modelDownloader = ModelDownloader(ktorClient, context, effectiveToken)
        
        viewModelScope.launch {
            // Scanning model folders and opening .task files as ZIPs blocked the main thread
            // while the screen composed (ANR in ModelDownloadScreen, 4.6.4 and 4.6.5).
            withContext(Dispatchers.IO) {
                loadModels()
                loadImportedModels()
            }
            var previous = emptyMap<String, LLMModel>()
            com.llmhub.llmhub.service.ModelDownloadService.downloadStates.collect { snapshots ->
                snapshots.forEach { (name, snapshot) ->
                    if (!com.llmhub.llmhub.service.ModelDownloadService.isDownloading(name) &&
                        previous[name]?.isDownloading != true) return@forEach
                    updateModel(name) { it.copy(
                        isDownloaded = snapshot.isDownloaded, isDownloading = snapshot.isDownloading,
                        isPaused = snapshot.isPaused, isExtracting = snapshot.isExtracting,
                        downloadProgress = snapshot.downloadProgress, downloadedBytes = snapshot.downloadedBytes,
                        totalBytes = snapshot.totalBytes, downloadSpeedBytesPerSec = snapshot.downloadSpeedBytesPerSec
                    ) }
                }
                previous = snapshots
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        val pending = downloadJobs.values.toList()
        if (pending.none { !it.isCompleted }) {
            ktorClient.close()
        } else {
            kotlinx.coroutines.CoroutineScope(kotlinx.coroutines.Dispatchers.IO).launch {
                pending.forEach { it.join() }
                ktorClient.close()
            }
        }
    }

    fun setHuggingFaceToken(token: String?) {
        setCustomToken(context, token)
        val effectiveToken = getEffectiveToken(context)
        android.util.Log.d("ModelDownloadViewModel", "[setHuggingFaceToken] Custom token updated, effective: ${effectiveToken?.take(8)}...")
        _hfToken.value = effectiveToken
        
        // Recreate ModelDownloader with new token
        modelDownloader = ModelDownloader(ktorClient, context, effectiveToken)
    }

    /** Searches Hugging Face repositories and exposes only files the app can import directly. */
    suspend fun searchHuggingFaceFiles(query: String, format: String, page: Int = 0): List<HuggingFaceModelFile> = withContext(Dispatchers.IO) {
        fun request(url: String, useToken: Boolean = false): String {
            val connection = (URL(url).openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 20_000
                setRequestProperty("Accept", "application/json")
                if (useToken) {
                    _hfToken.value?.takeIf { it.isNotBlank() }?.let { setRequestProperty("Authorization", "Bearer $it") }
                }
            }
            val code = connection.responseCode
            if ((code == 401 || code == 403) && !useToken && !_hfToken.value.isNullOrBlank()) {
                connection.disconnect()
                return request(url, useToken = true)
            }
            return connection.inputStream.bufferedReader().use { it.readText() }.also { connection.disconnect() }
        }
        val encoded = java.net.URLEncoder.encode(query, "UTF-8")
        val libraryFilter = if (format == "litertlm") "litert-lm" else format
        val repos = JsonParser.parseString(request("https://huggingface.co/api/models?search=$encoded&filter=$libraryFilter&limit=20"))
            .asJsonArray.mapNotNull { it.asJsonObject.get("id")?.asString }
        repos.flatMap { repo ->
            runCatching {
                val encodedRepo = repo.split("/").joinToString("/") { java.net.URLEncoder.encode(it, "UTF-8") }
                JsonParser.parseString(request("https://huggingface.co/api/models/$encodedRepo/tree/main?recursive=true&expand=true"))
                    .asJsonArray.mapNotNull { entry ->
                        val item = entry.asJsonObject
                        val path = item.get("path")?.asString ?: return@mapNotNull null
                        if (item.get("type")?.asString != "file" || !path.endsWith(".$format", true)) return@mapNotNull null
                        HuggingFaceModelFile(repo, path, item.get("size")?.asLong ?: 0L)
                    }
            }.getOrDefault(emptyList())
        }.sortedBy { it.sizeBytes }
    }

    fun downloadHuggingFaceImport(
        name: String,
        format: String,
        main: HuggingFaceModelFile,
        projector: HuggingFaceModelFile? = null,
        supportsVision: Boolean = false,
        contextWindowSize: Int = 4096,
        supportsMtp: Boolean = true
    ) = viewModelScope.launch {
        // A .litertlm's header says whether it takes images and audio and has an MTP drafter: read it before the
        // download so the model shows its capabilities from the start (the context size follows after the download).
        val header = if (format.equals("litertlm", ignoreCase = true)) {
            withContext(Dispatchers.IO) { com.llmhub.llmhub.inference.LiteRtLmInferenceService.readRemoteHeaderInfo(main.downloadUrl) }
        } else null
        val vision = header?.vision ?: supportsVision
        val audio = header?.audio ?: false
        val additionalFiles = if (supportsVision && projector != null) listOf(projector.downloadUrl) else emptyList()
        val model = LLMModel(
            name = name, description = "Hugging Face $format model", url = main.downloadUrl,
            category = if (vision || audio) "multimodal" else "text", sizeBytes = main.sizeBytes + (if (supportsVision && projector != null) projector.sizeBytes else 0), source = "Custom",
            supportsVision = vision, supportsAudio = audio, supportsGpu = true,
            supportsMtp = header?.mtp ?: supportsMtp,
            supportsThinking = header?.thinking ?: false,
            requirements = com.llmhub.llmhub.data.ModelRequirements(4, 8), contextWindowSize = contextWindowSize,
            modelFormat = format.lowercase(), additionalFiles = additionalFiles,
            isDownloaded = false, isDownloading = false, downloadProgress = 0f
        )
        if (addExternalModel(model)) {
            downloadModel(model)
        }
    }

    private fun loadModels() {
        val modelsDir = File(context.filesDir, "models")
        if (!modelsDir.exists()) modelsDir.mkdirs()

        // Prepare list with real downloaded/partial state
        // ML Kit recognizers have no file to scan; refreshMlKitAsrStatus adds them below where supported.
        val baseModels: MutableList<LLMModel> = ModelData.models.filterNot { com.llmhub.llmhub.data.AsrModels.isMlKit(it) }.map { model ->
            // Handle Stable Diffusion NPU models (QNN format)
            if (model.modelFormat == "qnn_npu") {
                val sdModelsDir = File(context.filesDir, "sd_models")
                // Check in model-specific folder
                val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))
                val isDownloaded = checkSdModelExists(modelTargetDir, "qnn")
                if (isDownloaded) {
                    model.copy(
                        isDownloaded = true,
                        isDownloading = false,
                        downloadProgress = 1f,
                        downloadedBytes = model.sizeBytes,
                        totalBytes = model.sizeBytes
                    )
                } else {
                    // Detect partial ZIPs stored in files/sd_downloads to allow resume after kill
                    val sdTempFiles = File(context.filesDir, "sd_downloads")
                    var partialBytes = 0L
                    if (sdTempFiles.exists() && sdTempFiles.isDirectory) {
                        val base = model.name.replace(" ", "_")
                        val found = sdTempFiles.listFiles()?.firstOrNull { it.name.startsWith(base) && it.name.endsWith(".zip") }
                        if (found != null) partialBytes = found.length()
                    }

                    val progress = if (model.sizeBytes > 0 && partialBytes > 0) {
                        (partialBytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
                    } else 0f

                    model.copy(isDownloaded = false, isDownloading = false, downloadProgress = progress, downloadedBytes = partialBytes, totalBytes = model.sizeBytes)
                }
            }
            // Handle Stable Diffusion CPU models (MNN format)
            else if (model.modelFormat == "mnn_cpu") {
                val sdModelsDir = File(context.filesDir, "sd_models")
                // Check in model-specific folder
                val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))
                val isDownloaded = checkSdModelExists(modelTargetDir, "mnn")
                if (isDownloaded) {
                    model.copy(
                        isDownloaded = true,
                        isDownloading = false,
                        downloadProgress = 1f,
                        downloadedBytes = model.sizeBytes,
                        totalBytes = model.sizeBytes
                    )
                } else {
                    // Detect partial ZIPs stored in files/sd_downloads to allow resume after kill
                    val sdTempFiles = File(context.filesDir, "sd_downloads")
                    var partialBytes = 0L
                    if (sdTempFiles.exists() && sdTempFiles.isDirectory) {
                        val base = model.name.replace(" ", "_")
                        val found = sdTempFiles.listFiles()?.firstOrNull { it.name.startsWith(base) && it.name.endsWith(".zip") }
                        if (found != null) partialBytes = found.length()
                    }

                    val progress = if (model.sizeBytes > 0 && partialBytes > 0) {
                        (partialBytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
                    } else 0f

                    model.copy(isDownloaded = false, isDownloading = false, downloadProgress = progress, downloadedBytes = partialBytes, totalBytes = model.sizeBytes)
                }
            }
            // Per-SoC LiteRT Stable Diffusion builds: plain files in sd_models/<model name>/
            else if (model.modelFormat == "litert_npu") {
                val (bytes, complete) = liteRtSdState(model)
                model.copy(
                    isDownloaded = complete,
                    isDownloading = false,
                    downloadProgress = if (complete) 1f else if (model.sizeBytes > 0) (bytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f) else 0f,
                    downloadedBytes = if (complete) model.sizeBytes else bytes,
                    totalBytes = model.sizeBytes
                )
            }
            // Handle image_generator models specially (multi-file format)
            else if (model.modelFormat == "image_generator") {
                val imageGenDir = File(context.filesDir, "image_generator/bins")
                    if (imageGenDir.exists() && imageGenDir.isDirectory) {
                    val files = imageGenDir.listFiles() ?: emptyArray()
                    val fileCount = files.filter { it.length() > 0 }.size
                    val totalDownloaded = files.sumOf { it.length() }

                    if (fileCount > 0) {
                        android.util.Log.d("ModelDownloadViewModel", "[loadModels:image_gen] dir=${imageGenDir.absolutePath} fileCount=$fileCount totalDownloaded=$totalDownloaded model.sizeBytes=${model.sizeBytes}")
                        // The manifest fetch that used to sit here always failed on the main thread, so
                        // the size check was the only one in use; it stays that way off the main thread.
                        val completeEnough = model.sizeBytes > 0 && totalDownloaded >= (model.sizeBytes * 0.95).toLong()

                        if (completeEnough) {
                            model.copy(
                                isDownloaded = true,
                                isDownloading = false,
                                downloadProgress = 1f,
                                downloadedBytes = totalDownloaded,
                                totalBytes = totalDownloaded
                            )
                        } else {
                            // Partial download: if total size unknown, set a small positive
                            // progress so the UI treats this as a resumable partial instead
                            // of showing the full "Download" button.
                            val progress = if (model.sizeBytes > 0) {
                                (totalDownloaded.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
                            } else 0.0001f
                            model.copy(
                                isDownloaded = false,
                                isDownloading = false,
                                downloadProgress = progress,
                                downloadedBytes = totalDownloaded,
                                totalBytes = if (model.sizeBytes > 0) model.sizeBytes else null
                            )
                        }
                    } else {
                        model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
                    }
                } else {
                    model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
                }
            } else if ((model.modelFormat == "onnx") && model.additionalFiles.isNotEmpty()) {
                // ONNX models with additional files (tokenizer, data files, TFLite files, etc.)
                val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val onnxModelDir = File(modelsDir, modelDirName)
                
                if (onnxModelDir.exists() && onnxModelDir.isDirectory) {
                    val files = onnxModelDir.listFiles() ?: emptyArray()
                    val fileCount = files.filter { it.length() > 0 }.size
                    val totalDownloaded = files.sumOf { it.length() }
                    
                    // Expected file count = 1 main file + additionalFiles count
                    val expectedFileCount = 1 + model.additionalFiles.size
                    
                    if (fileCount > 0) {
                        android.util.Log.d("ModelDownloadViewModel", "[loadModels:onnx] dir=${onnxModelDir.absolutePath} fileCount=$fileCount totalDownloaded=$totalDownloaded expectedFileCount=$expectedFileCount")
                        
                        // Check if we have all expected files AND if the size is close to expected
                        val completeEnough = if ((com.llmhub.llmhub.data.SupertonicModel.isModel(model.name) || model.name == com.llmhub.llmhub.data.PocketTtsModel.NAME || com.llmhub.llmhub.data.PinnedBundles.isPinned(model.name))) model.hasCompleteDownloadedBundle(context)
                        else fileCount >= expectedFileCount && (model.sizeBytes <= 0 || totalDownloaded >= (model.sizeBytes * 0.98).toLong())
                        
                        if (completeEnough) {
                            model.copy(
                                isDownloaded = true,
                                isDownloading = false,
                                downloadProgress = 1f,
                                downloadedBytes = totalDownloaded,
                                totalBytes = totalDownloaded,
                                sizeBytes = totalDownloaded
                            )
                        } else {
                            // Partial download
                            val progress = if (model.sizeBytes > 0) {
                                (totalDownloaded.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
                            } else 0.0001f
                            model.copy(
                                isDownloaded = false,
                                isDownloading = false,
                                downloadProgress = progress,
                                downloadedBytes = totalDownloaded,
                                totalBytes = if (model.sizeBytes > 0) model.sizeBytes else null
                            )
                        }
                    } else {
                        model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
                    }
                } else {
                    model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
                }
            } else if (((model.modelFormat == "gguf" || model.modelFormat == "tflite") && model.additionalFiles.isNotEmpty()) ||
                model.isVideoGenerationModel()) {
                // GGUF or TFLite models with additional files, and video generation bundles (ltxv_gguf / ltxv_qnn)
                val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val modelDir = File(modelsDir, modelDirName)
                if (!modelDir.exists()) modelDir.mkdirs()
                val primaryFile = File(modelDir, model.localFileName())

                // Calculate total size of all files found on disk (within model dir)
                var totalFoundBytes = if (primaryFile.isFile) primaryFile.length() else 0L
                var allFilesFound = primaryFile.isFile && primaryFile.length() > 0L

                // Check additional files
                val baseUrl = model.url.substringBefore("?").substringBeforeLast("/") + "/"
                for (fileUrlOrPath in model.additionalFiles) {
                    val fileUrl = if (fileUrlOrPath.startsWith("http")) fileUrlOrPath else baseUrl + fileUrlOrPath
                    val fileName = fileUrl.substringAfterLast("/").substringBefore("?")
                    val file = File(modelDir, fileName)
                    if (file.isFile && file.length() > 0L) {
                        totalFoundBytes += file.length()
                        android.util.Log.d("ModelDownloadViewModel", "Found additional file in model dir: ${fileName} (${file.length()} bytes)")
                    } else {
                        android.util.Log.d("ModelDownloadViewModel", "Missing additional file in model dir: ${fileName}")
                        allFilesFound = false
                    }
                }

                val sizeKnown = model.sizeBytes > 0
                // 98% threshold to account for minor size differences or overhead
                val completeEnough = allFilesFound && (!sizeKnown || totalFoundBytes >= (model.sizeBytes * 0.98).toLong())

                if (completeEnough) {
                    model.copy(
                        isDownloaded = true,
                        isDownloading = false,
                        sizeBytes = totalFoundBytes, // Use actual size
                        downloadProgress = 1f,
                        downloadedBytes = totalFoundBytes,
                        totalBytes = totalFoundBytes
                    )
                } else {
                    val progress = if (sizeKnown) (totalFoundBytes.toFloat() / model.sizeBytes).coerceIn(0f, 1f) else -1f
                    model.copy(
                        isDownloaded = false,
                        isDownloading = false,
                        downloadProgress = progress,
                        downloadedBytes = totalFoundBytes,
                        totalBytes = if (sizeKnown) model.sizeBytes else null
                    )
                }
            } else if (model.category == com.llmhub.llmhub.data.InpaintModels.CATEGORY) {
                // Object Eraser models: finished files live in inpaint_models/<safe name>/model.tflite,
                // a partial download stays in models/<file name> until it is complete.
                val modelFile = com.llmhub.llmhub.data.InpaintModels.modelFile(context, model)
                val partial = com.llmhub.llmhub.data.InpaintModels.downloadFile(context, model)
                if (modelFile.isFile && modelFile.length() > 0) {
                    val fileSize = modelFile.length()
                    model.copy(
                        isDownloaded = true,
                        isDownloading = false,
                        downloadProgress = 1f,
                        downloadedBytes = fileSize,
                        totalBytes = fileSize,
                        sizeBytes = fileSize
                    )
                } else {
                    val partialBytes = if (partial.isFile) partial.length() else 0L
                    model.copy(
                        isDownloaded = false,
                        isDownloading = false,
                        downloadProgress = if (partialBytes > 0 && model.sizeBytes > 0) (partialBytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f) else 0f,
                        downloadedBytes = partialBytes,
                        totalBytes = if (partialBytes > 0 && model.sizeBytes > 0) model.sizeBytes else null
                    )
                }
            } else if (model.category == "image_upscale") {
                val upscalerModelsDir = File(context.filesDir, "upscaler_models")
                val safeName = model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
                val targetFileName = if (model.modelFormat == "tflite" || model.localFileName().endsWith(".tflite")) {
                    "upscaler.tflite"
                } else {
                    "upscaler.bin"
                }
                val modelFile = File(upscalerModelsDir, "$safeName/upscaler.tflite").takeIf { it.exists() }
                    ?: File(upscalerModelsDir, "$safeName/upscaler.bin").takeIf { it.exists() }
                    ?: File(upscalerModelsDir, "$safeName/${model.localFileName()}").takeIf { it.exists() }
                    ?: File(upscalerModelsDir, "$safeName/$targetFileName")
                val downloaded = modelFile.exists() && modelFile.length() > 0
                val fileSize = if (downloaded) modelFile.length() else 0L
                model.copy(
                    isDownloaded = downloaded,
                    isDownloading = false,
                    downloadProgress = if (downloaded) 1f else 0f,
                    downloadedBytes = fileSize,
                    totalBytes = if (downloaded) fileSize else null,
                    sizeBytes = if (downloaded) fileSize else model.sizeBytes
                )
            } else {
                // Regular single-file models
                val primaryFile = File(modelsDir, model.localFileName())
                val legacyFile = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")

                if (!primaryFile.exists() && legacyFile.exists()) {
                    legacyFile.renameTo(primaryFile)
                }

                // Prefer the canonical primary file, but also detect partial/temp files that
                // may have different extensions (e.g., .part, .tmp) by searching for files
                // that start with the base name. This helps detect partial downloads after
                // the app was killed and allow resume.
                var file: File = primaryFile
                if (!file.exists()) {
                    val found = modelsDir.listFiles()?.firstOrNull { model.matchesOwnModelFile(it.name) }
                    if (found != null) file = found
                }

                if (file.exists()) {
                    val sizeKnown = model.sizeBytes > 0
                    val completeEnough = sizeKnown && file.length() >= (model.sizeBytes * 0.98).toLong()
                    val valid = isModelFileValid(file, model.modelFormat)

                    if (completeEnough && valid) {
                        model.copy(
                            isDownloaded = true,
                            isDownloading = false,
                            sizeBytes = file.length(),
                            downloadProgress = 1f,
                            downloadedBytes = file.length(),
                            totalBytes = file.length()
                        )
                    } else {
                        val progress = if (sizeKnown) (file.length().toFloat() / model.sizeBytes).coerceIn(0f, 1f) else -1f
                        model.copy(
                            isDownloaded = false,
                            isDownloading = false,
                            downloadProgress = progress,
                            downloadedBytes = file.length(),
                            totalBytes = if (sizeKnown) model.sizeBytes else null
                        )
                    }
                } else {
                    model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
                }
            }
        }.toMutableList()

        _models.value = baseModels
        ModelData.models.filter { com.llmhub.llmhub.data.AsrModels.isMlKit(it) }.forEach(::refreshMlKitAsrStatus)

        // Re-validate partials that may actually be complete (e.g., size unknown in HEAD)
        baseModels.filter { !it.isDownloaded && it.downloadedBytes > 0 && (it.totalBytes == null || it.totalBytes == 0L) }
            .forEach { partial ->
                viewModelScope.launch(Dispatchers.IO) {
                    val modelsDir = File(context.filesDir, "models")
                    val file = File(modelsDir, partial.localFileName())
                    if (file.exists()) {
                        val valid = isModelFileValid(file, partial.modelFormat)
                        if (valid) {
                            updateModel(partial.name) {
                                it.copy(
                                    isDownloaded = true,
                                    isDownloading = false,
                                    downloadProgress = 1f,
                                    downloadedBytes = file.length(),
                                    totalBytes = file.length(),
                                    sizeBytes = file.length()
                                )
                            }
                        }
                    }
                }
            }

        // For models with unknown sizeBytes, fetch HEAD in background to populate size
        baseModels.filter { it.sizeBytes == 0L }.forEach { unknownModel ->
            viewModelScope.launch(Dispatchers.IO) {
                try {
                    fun fetchHead(useToken: Boolean): Long {
                        val url = java.net.URL(unknownModel.url)
                        val conn = url.openConnection() as java.net.HttpURLConnection
                        conn.requestMethod = "HEAD"
                        conn.setRequestProperty("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
                        
                        // Add HF token if available for HEAD requests
                        if (useToken) {
                            _hfToken.value?.let { token ->
                                if (token.isNotBlank()) {
                                    conn.setRequestProperty("Authorization", "Bearer $token")
                                }
                            }
                        }
                        
                        conn.connectTimeout = 10_000
                        conn.readTimeout = 10_000
                        val code = conn.responseCode
                        if ((code == 401 || code == 403) && !useToken && !_hfToken.value.isNullOrBlank()) {
                            conn.disconnect()
                            return fetchHead(useToken = true)
                        }
                        val size = conn.contentLengthLong
                        conn.disconnect()
                        return size
                    }
                    val size = fetchHead(useToken = false)
                    if (size > 0) {
                        updateModel(unknownModel.name) { existing ->
                            // If there is already a partial file, recompute progress
                            val modelsDirHead = File(context.filesDir, "models")
                            val file = File(modelsDirHead, existing.localFileName())
                            if (file.exists()) {
                                val progress = (file.length().toFloat() / size).coerceIn(0f, 1f)
                                existing.copy(sizeBytes = size, totalBytes = size, downloadProgress = progress, downloadedBytes = file.length())
                            } else {
                                existing.copy(sizeBytes = size)
                            }
                        }
                    }
                } catch (_: Exception) {
                    // ignore
                }
            }
        }
    }
    
    /**
     * Check if SD model exists in the given directory or subdirectories
     * @param baseDir The base directory to search (e.g., sd_models)
     * @param modelType "qnn" for QNN models (unet.bin) or "mnn" for MNN models (unet.mnn)
     */
    /** Bytes present for a LiteRT SD build and whether every expected file is complete. */
    private fun liteRtSdState(model: LLMModel): Pair<Long, Boolean> {
        val dir = File(File(context.filesDir, "sd_models"), model.name.replace(" ", "_"))
        val bytes = dir.listFiles()?.filter { it.isFile }?.sumOf { it.length() } ?: 0L
        val allFiles = com.llmhub.llmhub.imagegen.StableDiffusionHelper.LITERT_FILES.all { File(dir, it).length() > 0 }
        return bytes to (allFiles && bytes >= model.sizeBytes)
    }

    private fun checkSdModelExists(baseDir: File, modelType: String): Boolean {
        if (!baseDir.exists() || !baseDir.isDirectory) return false

        // Accept variants like "unet_qnn.bin" or "unet-qnn.bin" by searching
        // recursively for any file that starts with "unet" and ends with the
        // expected extension. This is more robust across ZIPs that contain a
        // top-level folder or slightly different filenames.
        val expectedExt = if (modelType == "qnn") ".bin" else ".mnn"

        fun search(dir: File, depth: Int): Boolean {
            if (depth > 4 || !dir.exists() || !dir.isDirectory) return false
            dir.listFiles()?.forEach { f ->
                try {
                    if (f.isFile) {
                        val name = f.name.lowercase()
                        if (name.startsWith("unet") && name.endsWith(expectedExt)) return true
                    } else if (f.isDirectory) {
                        if (search(f, depth + 1)) return true
                    }
                } catch (_: Exception) { /* ignore permission issues */ }
            }
            return false
        }

        return search(baseDir, 0)
    }

    /**
     * ML Kit recognizers are owned by the system: list them only where the device can run them, as
     * downloaded once the system reports the model present.
     */
    private fun refreshMlKitAsrStatus(model: LLMModel) {
        viewModelScope.launch {
            val status = com.llmhub.llmhub.inference.MlKitAsrEngine.status(model)
            if (status == com.google.mlkit.genai.common.FeatureStatus.UNAVAILABLE) return@launch
            val ready = status == com.google.mlkit.genai.common.FeatureStatus.AVAILABLE
            if (_models.value.none { it.name == model.name }) {
                _models.value = _models.value + model.copy(
                    isDownloaded = ready, isDownloading = false, downloadProgress = if (ready) 1f else 0f,
                    downloadedBytes = 0L, totalBytes = null
                )
            }
        }
    }

    private fun downloadMlKitAsr(model: LLMModel) {
        updateModel(model.name) { it.copy(isDownloading = true, isPaused = false, downloadProgress = -1f, downloadedBytes = 0L, totalBytes = null) }
        downloadJobs[model.name] = viewModelScope.launch {
            val engine = com.llmhub.llmhub.inference.MlKitAsrEngine(com.llmhub.llmhub.data.AsrModels.isMlKitAdvanced(model))
            var downloaded = false
            try {
                val download = engine.download() ?: error("ML Kit speech recognition is not available on this device")
                var total = 0L
                var failure: Exception? = null
                download.takeWhile { status ->
                    when (status) {
                        is com.google.mlkit.genai.common.DownloadStatus.DownloadStarted -> { total = status.bytesToDownload; true }
                        is com.google.mlkit.genai.common.DownloadStatus.DownloadProgress -> {
                            updateModel(model.name, rateLimit = true) {
                                it.copy(
                                    isDownloading = true,
                                    downloadProgress = if (total > 0) (status.totalBytesDownloaded.toFloat() / total).coerceIn(0f, 0.999f) else -1f,
                                    downloadedBytes = status.totalBytesDownloaded,
                                    totalBytes = total.takeIf { bytes -> bytes > 0 }
                                )
                            }
                            true
                        }
                        is com.google.mlkit.genai.common.DownloadStatus.DownloadFailed -> { failure = status.e; false }
                        else -> false // DownloadCompleted
                    }
                }.collect()
                // The system reports a failure while its own download is still queued ("will be
                // retried automatically") and finishes it later, so keep watching for a while.
                var checks = 0
                while (failure != null && checks++ < 36 &&
                    engine.status() != com.google.mlkit.genai.common.FeatureStatus.AVAILABLE) kotlinx.coroutines.delay(5_000)
                downloaded = engine.status() == com.google.mlkit.genai.common.FeatureStatus.AVAILABLE
                if (!downloaded) failure?.let { throw it }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                android.util.Log.e("ModelDownloadViewModel", "ML Kit ASR download failed for ${model.name}", e)
                _downloadErrors.emit(model.name to (e.message ?: e.toString()))
            } finally {
                engine.close()
                downloadJobs.remove(model.name)
                updateModel(model.name) {
                    it.copy(isDownloaded = downloaded, isDownloading = false, downloadProgress = if (downloaded) 1f else 0f,
                        downloadedBytes = 0L, totalBytes = null, downloadSpeedBytesPerSec = null)
                }
            }
        }
    }

    fun downloadModel(model: LLMModel) {
        if (com.llmhub.llmhub.data.AsrModels.isMlKit(model)) {
            downloadMlKitAsr(model)
            return
        }
        val modelsDir = File(context.filesDir, "models")
        val existingFile = File(modelsDir, model.localFileName())
        val startingBytes = if (model.isVideoGenerationModel()) {
            // Multi-file video bundles resume from the files already in their directory
            model.bundleDirectory(context).listFiles()?.filter { it.isFile }?.sumOf { it.length() } ?: 0L
        } else if (existingFile.exists()) existingFile.length() else 0L
        val total = if (model.sizeBytes > 0) model.sizeBytes else model.totalBytes ?: 0L

        android.util.Log.d("ModelDownloadViewModel", "[downloadModel] Starting download for ${model.name}, file exists: ${existingFile.exists()}, size: $startingBytes, expected: $total")

        // Immediately flip UI into downloading state with clear progress indicators
        updateModel(model.name) { 
            val progress = if (total > 0L) {
                (startingBytes.toFloat() / total).coerceIn(0f, 0.99f)
            } else {
                -1f
            }
            it.copy(
                isDownloading = true,
                isPaused = false, // Reset paused state when resuming
                downloadProgress = if (startingBytes == 0L && total > 0L) 0.0001f else progress,
                downloadedBytes = startingBytes,
                totalBytes = if (total > 0L) total else null,
                downloadSpeedBytesPerSec = 0L
            ) 
        }

        val activeToken = getEffectiveToken(context)
        _hfToken.value = activeToken
        modelDownloader = ModelDownloader(ktorClient, context, activeToken)
        android.util.Log.d("ModelDownloadViewModel", "[downloadModel] Using active HF token: ${activeToken?.take(8)}... for model: ${model.name}")

        _models.value.firstOrNull { it.name == model.name }?.let {
            com.llmhub.llmhub.service.ModelDownloadService.publishState(it)
        }
        val downloader = modelDownloader
        val job = try { com.llmhub.llmhub.service.ModelDownloadService.launchDownload(context, model.name) {
            var latestStatus: com.llmhub.llmhub.data.DownloadStatus? = null
            try {
            downloader.downloadModel(model)
                .retryWhen { error, attempt ->
                    if (error is java.io.IOException && attempt < 6) {
                        kotlinx.coroutines.delay(minOf(30_000L, 1000L shl attempt.toInt()))
                        true // Each attempt resumes the partial files from disk.
                    } else false
                }
                .catch { exception ->
                    // Handle exceptions with better error reporting
                    val errorMsg = exception.message ?: "Unknown error occurred"
                    android.util.Log.e("ModelDownloadViewModel", "Download failed for ${model.name}: $errorMsg", exception)
                    _downloadErrors.emit(Pair(model.name, errorMsg))
                    updateModel(model.name) { 
                        it.copy(
                            isDownloading = false,
                            isExtracting = false,
                            downloadProgress = 0f,
                            downloadedBytes = 0L,
                            totalBytes = null,
                            downloadSpeedBytesPerSec = null
                        ) 
                    }
                }
                .onCompletion { cause ->
                    // Handle Stable Diffusion models (qnn_npu or mnn_cpu format)
                    if (model.modelFormat == "qnn_npu" || model.modelFormat == "mnn_cpu") {
                        val sdModelsDir = File(context.filesDir, "sd_models")
                        // Check in model-specific folder
                        val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))
                        val modelType = if (model.modelFormat == "qnn_npu") "qnn" else "mnn"
                        val isComplete = checkSdModelExists(modelTargetDir, modelType)
                        
                        if (isComplete && cause == null) {
                            android.util.Log.i("ModelDownloadViewModel", "SD model download completed: ${model.name}")
                            updateModel(model.name) { 
                                it.copy(
                                    isDownloaded = true, 
                                    isDownloading = false,
                                    isExtracting = false,
                                    downloadProgress = 1f, 
                                    downloadedBytes = model.sizeBytes, 
                                    totalBytes = model.sizeBytes
                                ) 
                            }
                        } else {
                            android.util.Log.w("ModelDownloadViewModel", "SD model download incomplete: ${model.name}")
                            updateModel(model.name) {
                                it.copy(
                                    isDownloaded = false,
                                    isDownloading = false,
                                    isExtracting = false,
                                    downloadProgress = 0f
                                )
                            }
                        }
                        return@onCompletion
                    }
                    
                    if (model.modelFormat == "litert_npu") {
                        val complete = liteRtSdState(model).second && cause == null
                        updateModel(model.name) {
                            it.copy(
                                isDownloaded = complete,
                                isDownloading = false,
                                isExtracting = false,
                                downloadProgress = if (complete) 1f else it.downloadProgress,
                                downloadedBytes = if (complete) model.sizeBytes else it.downloadedBytes,
                                totalBytes = model.sizeBytes
                            )
                        }
                        return@onCompletion
                    }

                    // Handle image_generator models specially (multi-file format)
                    if (model.modelFormat == "image_generator") {
                        val imageGenDir = File(context.filesDir, "image_generator/bins")
                        
                        if (imageGenDir.exists() && imageGenDir.isDirectory) {
                            val files = imageGenDir.listFiles() ?: emptyArray()
                            val fileCount = files.filter { it.length() > 0 }.size
                            val totalDownloaded = files.sumOf { it.length() }
                            
                            // Check if download completed successfully by checking if downloadedBytes == totalBytes in latest status
                            // This means all files from manifest were processed
                            val completed = latestStatus?.let { 
                                it.downloadedBytes == it.totalBytes && it.totalBytes > 0 
                            } ?: false
                            
                            if (completed && cause == null) {
                                android.util.Log.i("ModelDownloadViewModel", "Image generator download completed: ${model.name}, files: $fileCount, size: $totalDownloaded")
                                updateModel(model.name) { 
                                    it.copy(
                                        isDownloaded = true, 
                                        isDownloading = false, 
                                        downloadProgress = 1f, 
                                        downloadedBytes = totalDownloaded, 
                                        totalBytes = totalDownloaded
                                    ) 
                                }
                            } else {
                                android.util.Log.w("ModelDownloadViewModel", "Image generator download incomplete: ${model.name}, files: $fileCount, downloaded: $totalDownloaded, latestStatus: ${latestStatus?.downloadedBytes}/${latestStatus?.totalBytes}")
                                updateModel(model.name) {
                                    val progress = if (model.sizeBytes > 0) (totalDownloaded.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f) else 0f
                                    it.copy(
                                        isDownloaded = false,
                                        isDownloading = false,
                                        downloadProgress = progress,
                                        downloadedBytes = totalDownloaded,
                                        totalBytes = model.sizeBytes
                                    )
                                }
                            }
                        } else {
                            updateModel(model.name) { it.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f) }
                        }
                        return@onCompletion
                    }

                    // Object Eraser models: move the finished download into inpaint_models/<safe name>/
                    if (model.category == com.llmhub.llmhub.data.InpaintModels.CATEGORY) {
                        val tempFile = com.llmhub.llmhub.data.InpaintModels.downloadFile(context, model)
                        val destFile = com.llmhub.llmhub.data.InpaintModels.modelFile(context, model)
                        if (cause == null && com.llmhub.llmhub.data.InpaintModels.isComplete(tempFile, model)) {
                            destFile.parentFile?.mkdirs()
                            if (!tempFile.renameTo(destFile)) {
                                tempFile.copyTo(destFile, overwrite = true)
                                tempFile.delete()
                            }
                        }
                        val downloaded = destFile.isFile && destFile.length() > 0
                        val partialBytes = if (!downloaded && tempFile.isFile) tempFile.length() else 0L
                        updateModel(model.name) {
                            it.copy(
                                isDownloaded = downloaded,
                                isDownloading = false,
                                downloadProgress = when {
                                    downloaded -> 1f
                                    partialBytes > 0 && model.sizeBytes > 0 -> (partialBytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
                                    else -> 0f
                                },
                                downloadedBytes = if (downloaded) destFile.length() else partialBytes,
                                totalBytes = if (downloaded) destFile.length() else if (partialBytes > 0) model.sizeBytes else null
                            )
                        }
                        return@onCompletion
                    }

                    // Upscaler models (image_upscale category)
                    if (model.category == "image_upscale") {
                        val upscalerModelsDir = File(context.filesDir, "upscaler_models")
                        upscalerModelsDir.mkdirs()
                        val safeName = model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
                        val modelDir = File(upscalerModelsDir, safeName)
                        modelDir.mkdirs()
                        val targetFileName = if (model.modelFormat == "tflite" || model.localFileName().endsWith(".tflite")) {
                            "upscaler.tflite"
                        } else {
                            "upscaler.bin"
                        }
                        val destFile = File(modelDir, targetFileName)
                        // The downloaded file is in the standard models/ temp location — move/copy it
                        val tempFile = File(context.filesDir, "models/${model.localFileName()}")
                        if (tempFile.exists()) {
                            tempFile.copyTo(destFile, overwrite = true)
                            tempFile.delete()
                        }
                        val downloaded = destFile.exists() && destFile.length() > 0
                        updateModel(model.name) {
                            it.copy(
                                isDownloaded = downloaded,
                                isDownloading = false,
                                downloadProgress = if (downloaded) 1f else 0f,
                                downloadedBytes = if (downloaded) model.sizeBytes else 0L
                            )
                        }
                        return@onCompletion
                    }

                    // ONNX models with additional files (decoder + embed + tokenizer etc.) - files live in a subdir
                    if ((model.modelFormat == "onnx") && model.additionalFiles.isNotEmpty()) {
                        val modelsDir = File(context.filesDir, "models")
                        val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                        val onnxModelDir = File(modelsDir, modelDirName)
                        if (onnxModelDir.exists() && onnxModelDir.isDirectory) {
                            val files = onnxModelDir.listFiles()?.filter { it.length() > 0 } ?: emptyList()
                            val fileCount = files.size
                            val totalDownloaded = files.sumOf { it.length() }
                            val expectedFileCount = 1 + model.additionalFiles.size
                            
                            val expectedTotal = if (latestStatus != null && latestStatus!!.totalBytes > 0) latestStatus!!.totalBytes else model.sizeBytes
                            val completeEnough = if ((com.llmhub.llmhub.data.SupertonicModel.isModel(model.name) || model.name == com.llmhub.llmhub.data.PocketTtsModel.NAME || com.llmhub.llmhub.data.PinnedBundles.isPinned(model.name))) model.hasCompleteDownloadedBundle(context)
                            else fileCount >= expectedFileCount && (expectedTotal <= 0 || totalDownloaded >= (expectedTotal * 0.98).toLong())
                            
                            if (completeEnough && cause == null) {
                                android.util.Log.i("ModelDownloadViewModel", "ONNX model download completed: ${model.name}, files: $fileCount/$expectedFileCount, size: $totalDownloaded")
                                updateModel(model.name) {
                                    it.copy(
                                        isDownloaded = true,
                                        isDownloading = false,
                                        isExtracting = false,
                                        downloadProgress = 1f,
                                        downloadedBytes = totalDownloaded,
                                        totalBytes = totalDownloaded,
                                        sizeBytes = totalDownloaded
                                    )
                                }
                            } else {
                                android.util.Log.d("ModelDownloadViewModel", "ONNX model incomplete: ${model.name}, files: $fileCount/$expectedFileCount")
                                updateModel(model.name) {
                                    val progress = if (model.sizeBytes > 0) (totalDownloaded.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f) else 0.0001f
                                    it.copy(
                                        isDownloaded = false,
                                        isDownloading = false,
                                        isExtracting = false,
                                        downloadProgress = progress,
                                        downloadedBytes = totalDownloaded,
                                        totalBytes = if (model.sizeBytes > 0) model.sizeBytes else null
                                    )
                                }
                            }
                        } else {
                            updateModel(model.name) { it.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f) }
                        }
                        return@onCompletion
                    }
                    
                    // GGUF or TFLite models with additional files, and video generation bundles (ltxv_gguf / ltxv_qnn)
                    if (((model.modelFormat == "gguf" || model.modelFormat == "tflite") && model.additionalFiles.isNotEmpty()) ||
                        model.isVideoGenerationModel()) {
                        val modelsDir = File(context.filesDir, "models")
                        val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                        val modelDir = File(modelsDir, modelDirName)
                        val primaryFile = File(modelDir, model.localFileName())

                        var totalDownloadedOnDisk = if (primaryFile.isFile) primaryFile.length() else 0L
                        val baseUrl = model.url.substringBefore("?").substringBeforeLast("/") + "/"

                        for (fileUrlOrPath in model.additionalFiles) {
                            val fileUrl = if (fileUrlOrPath.startsWith("http")) fileUrlOrPath else baseUrl + fileUrlOrPath
                            val fileName = fileUrl.substringAfterLast("/").substringBefore("?")
                            val file = File(modelDir, fileName)
                            if (file.isFile && file.length() > 0L) {
                                totalDownloadedOnDisk += file.length()
                                android.util.Log.d("ModelDownloadViewModel", "Found additional file in model dir on completion: ${fileName} (${file.length()} bytes)")
                            } else {
                                android.util.Log.d("ModelDownloadViewModel", "Missing additional file in model dir on completion: ${fileName}")
                            }
                        }

                        // Prefer authoritative total from latestStatus (downloader), otherwise use model.sizeBytes
                        val expectedTotal = if (latestStatus != null && latestStatus!!.totalBytes > 0) latestStatus!!.totalBytes else model.sizeBytes

                        // If expectedTotal is zero or unknown, fall back to comparing against actual bytes (exact equality)
                        val allFilesFound = model.hasCompleteDownloadedBundle(context)
                        val completeEnough = if (expectedTotal > 0) {
                            allFilesFound && totalDownloadedOnDisk >= (expectedTotal * 0.995).toLong()
                        } else {
                            // If downloader reported nothing, still require every declared component.
                            allFilesFound && (model.sizeBytes <= 0 || totalDownloadedOnDisk >= (model.sizeBytes * 0.95).toLong())
                        }

                        if (completeEnough && cause == null) {
                            android.util.Log.i("ModelDownloadViewModel", "Multi-file model download completed for ${model.name}: size=$totalDownloadedOnDisk, expected=$expectedTotal")
                            updateModel(model.name) {
                                it.copy(
                                    isDownloaded = true,
                                    isDownloading = false,
                                    downloadProgress = 1f,
                                    sizeBytes = totalDownloadedOnDisk,
                                    downloadedBytes = totalDownloadedOnDisk,
                                    totalBytes = totalDownloadedOnDisk
                                )
                            }
                        } else {
                            android.util.Log.w("ModelDownloadViewModel", "Multi-file model download incomplete for ${model.name}: filesComplete=$allFilesFound found=$totalDownloadedOnDisk expected=$expectedTotal")
                            // Partial
                            updateModel(model.name) {
                                val progress = if (expectedTotal > 0) (totalDownloadedOnDisk.toFloat() / expectedTotal).coerceIn(0f, 1f) else -1f
                                it.copy(
                                    isDownloaded = false,
                                    isDownloading = false,
                                    downloadProgress = progress,
                                    downloadedBytes = totalDownloadedOnDisk,
                                    totalBytes = if (expectedTotal > 0) expectedTotal else null
                                )
                            }
                        }
                        return@onCompletion
                    }

                    // Regular single-file models
                    val modelsDir = File(context.filesDir, "models")
                    val primaryFile = File(modelsDir, model.localFileName())
                    val legacyFile  = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")
                    if (!primaryFile.exists() && legacyFile.exists()) {
                        legacyFile.renameTo(primaryFile)
                    }

                    val modelFile = primaryFile

                    val expectedBytes = latestStatus?.totalBytes ?: model.sizeBytes

                    val minReasonableSize = 10 * 1024 * 1024 // 10 MiB
                    val completed = modelFile.exists() && (
                        (expectedBytes > 0 && modelFile.length() >= (expectedBytes * 0.98).toLong()) ||
                        (expectedBytes <= 0 && modelFile.length() >= minReasonableSize)
                    )

                    val valid = if (completed) isModelFileValid(modelFile, model.modelFormat) else false

                    if (completed && valid && cause == null) {
                        // A .litertlm imported from Hugging Face says itself whether it takes images and audio and
                        // has an MTP drafter; the import dialog no longer asks.
                        val fileInfo = if (model.source == "Custom" && model.modelFormat == "litertlm") {
                            com.llmhub.llmhub.inference.LiteRtLmInferenceService.readFileInfo(modelFile.absolutePath)
                        } else null
                        updateModel(model.name) {
                            com.llmhub.llmhub.inference.LiteRtLmInferenceService.withFileInfo(it, fileInfo)
                                .copy(isDownloaded = true, isDownloading = false, downloadProgress = 1f, sizeBytes = modelFile.length(), downloadedBytes = modelFile.length(), totalBytes = modelFile.length())
                        }
                        if (fileInfo != null) saveImportedModels()
                    } else {
                        // Keep partial file so user can resume, unless explicitly cancelled
                        updateModel(model.name) {
                            val sizeKnown = expectedBytes > 0
                            val progress = if (sizeKnown && modelFile.exists()) {
                                (modelFile.length().toFloat() / expectedBytes).coerceIn(0f, 1f)
                            } else if (modelFile.exists()) {
                                -1f
                            } else 0f
                            it.copy(
                                isDownloaded = false,
                                isDownloading = false,
                                downloadProgress = progress,
                                downloadedBytes = if (modelFile.exists()) modelFile.length() else 0L,
                                totalBytes = if (sizeKnown) expectedBytes else null
                            )
                        }
                    }
                }
                .collect { status ->
                    com.llmhub.llmhub.service.ModelDownloadService.reportProgress(model.name, status)
                    latestStatus = status
                    updateModel(model.name, rateLimit = true) {
                        val progress = if (status.totalBytes > 0) {
                            kotlin.math.min(0.999f, status.downloadedBytes.toFloat() / status.totalBytes)
                        } else {
                            // If total bytes unknown, show indeterminate progress
                            -1f
                        }
                        it.copy(
                            isDownloading = true,
                            isExtracting = status.isExtracting,
                            sizeBytes = if (status.totalBytes > it.sizeBytes) status.totalBytes else it.sizeBytes,
                            downloadProgress = progress,
                            downloadedBytes = status.downloadedBytes,
                            totalBytes = status.totalBytes,
                            downloadSpeedBytesPerSec = status.downloadSpeedBytesPerSec
                        )
                    }
                    _models.value.firstOrNull { it.name == model.name }?.let {
                        com.llmhub.llmhub.service.ModelDownloadService.publishState(it)
                    }
                }
            } finally {
                _models.value.firstOrNull { it.name == model.name }?.let {
                    com.llmhub.llmhub.service.ModelDownloadService.publishState(it)
                }
            }
        }

        } catch (error: Exception) {
            updateModel(model.name) { it.copy(isDownloading = false, isPaused = true) }
            _models.value.firstOrNull { it.name == model.name }?.let {
                com.llmhub.llmhub.service.ModelDownloadService.publishState(it)
            }
            viewModelScope.launch { _downloadErrors.emit(model.name to (error.message ?: error.toString())) }
            return
        }

        downloadJobs[model.name] = job
    }

    fun cancelDownload(model: LLMModel) {
        downloadJobs[model.name]?.cancel()
        downloadJobs.remove(model.name)
        // Also notify any foreground service handling downloads to cancel
        try {
            val cancelIntent = android.content.Intent(context, com.llmhub.llmhub.service.ModelDownloadService::class.java).apply {
                action = com.llmhub.llmhub.service.ModelDownloadService.ACTION_CANCEL_DOWNLOAD
                putExtra(com.llmhub.llmhub.service.ModelDownloadService.EXTRA_MODEL_NAME, model.name)
            }
            context.startService(cancelIntent)
        } catch (e: Exception) {
            android.util.Log.w("ModelDownloadViewModel", "Failed to notify ModelDownloadService to cancel: ${e.message}")
        }

        // Delete any partial files that may exist under models/ (supporting multiple filename variants)
        val modelsDir = File(context.filesDir, "models")
        if (modelsDir.exists() && modelsDir.isDirectory) {
            try {
                // Determine if this is a directory-based model (ONNX, GGUF, or Music Generation multi-file)
                if (((model.modelFormat == "onnx" || model.modelFormat == "gguf" || model.category == "music_generation") && model.additionalFiles.isNotEmpty()) ||
                    model.isVideoGenerationModel()) {
                    val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                    val modelDir = File(modelsDir, modelDirName)
                    if (modelDir.exists() && modelDir.isDirectory) {
                        modelDir.deleteRecursively()
                        android.util.Log.i("ModelDownloadViewModel", "Deleted multi-file model directory: ${modelDir.absolutePath}")
                    }
                } else {
                    // Standard single-file deletion logic
                    
                    // Primary expected filename
                    val primary = File(modelsDir, model.localFileName())
                    if (primary.exists()) primary.delete()

                    // Legacy .gguf name
                    val legacy = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")
                    if (legacy.exists()) legacy.delete()

                    modelsDir.listFiles()?.forEach { f ->
                        if (model.matchesOwnModelFile(f.name) && f.name != model.localFileName()) {
                            try { f.delete() } catch (_: Exception) { }
                        }
                    }
                }
            } catch (e: Exception) {
                android.util.Log.w("ModelDownloadViewModel", "Error cleaning partial files: ${e.message}")
            }
        }

        // Also remove any temp SD zip downloads for Stable Diffusion models (check both cache and files dirs)
        try {
            // Only this model's own ZIP (ModelDownloader names it "<name with _>.zip"). Matching
            // every ".zip" deleted other models' in-progress downloads, which then "finished" with
            // a missing file and failed to extract.
            val ownZip = "${model.name.replace(" ", "_")}.zip"
            for (dir in listOf(File(context.cacheDir, "sd_downloads"), File(context.filesDir, "sd_downloads"))) {
                val zip = File(dir, ownZip)
                if (zip.exists()) {
                    try { zip.delete() } catch (_: Exception) { }
                }
            }
        } catch (_: Exception) { }

        // Reset UI state (including isPaused so clear works from paused state)
        updateModel(model.name) {
            it.copy(
                isDownloading = false,
                isExtracting = false,
                isPaused = false,
                downloadProgress = 0f,
                downloadedBytes = 0L,
                totalBytes = null,
                downloadSpeedBytesPerSec = null
            )
        }
    }

    fun pauseDownload(model: LLMModel) {
        com.llmhub.llmhub.service.ModelDownloadService.pauseManaged(model.name)
        downloadJobs[model.name]?.cancel()
        downloadJobs.remove(model.name)

        // Update UI state to show paused (keep partial file)
        updateModel(model.name) {
            it.copy(
                isDownloading = false,
                isExtracting = false,
                isPaused = true,
                // Keep download progress and bytes for resume capability
                downloadSpeedBytesPerSec = null
            )
        }
    }

    fun resumeDownload(model: LLMModel) {
        // Resume is the same as starting a download - it will handle resuming from the correct position
        downloadModel(model)
    }

    fun deleteModel(model: LLMModel) {
        // The system owns ML Kit models and shares them between apps; there is nothing of ours to delete.
        if (com.llmhub.llmhub.data.AsrModels.isMlKit(model)) return
        // First cancel any ongoing download
        cancelDownload(model)
        
        // Handle imported models differently - just remove from list, don't delete file
        if (model.source == "Custom") {
            val currentModels = _models.value.toMutableList()
            currentModels.removeAll { it.name == model.name }
            _models.value = currentModels
            saveImportedModels()
            android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Removed imported model: ${model.name}")
            return
        }
        
        viewModelScope.launch(Dispatchers.IO) {
            // Handle Stable Diffusion models (stored in sd_models directory)
            if (model.modelFormat == "qnn_npu" || model.modelFormat == "mnn_cpu" || model.modelFormat == "litert_npu") {
                val sdModelsDir = File(context.filesDir, "sd_models")
                val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))

                if (modelTargetDir.exists() && modelTargetDir.isDirectory) {
                    // Delete all files and subdirectories recursively for this model only
                    modelTargetDir.deleteRecursively()
                    android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted SD model directory: ${modelTargetDir.absolutePath}")
                }
            } else if (model.category == com.llmhub.llmhub.data.InpaintModels.CATEGORY) {
                val dir = com.llmhub.llmhub.data.InpaintModels.modelDir(context, model)
                if (dir.exists()) {
                    dir.deleteRecursively()
                    android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted inpainting model directory: ${dir.absolutePath}")
                }
                com.llmhub.llmhub.data.InpaintModels.downloadFile(context, model).delete()
            } else if (model.category == "image_upscale") {
                val safeName = model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
                val dir = File(context.filesDir, "upscaler_models/$safeName")
                if (dir.exists()) {
                    dir.deleteRecursively()
                    android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted upscaler model directory: ${dir.absolutePath}")
                }
            } else {
                // Physically remove the file from the app's private storage so that
                // the model will no longer be detected as «downloaded» next time we
                // build the list (e.g. after an app restart).
                val modelsDir = File(context.filesDir, "models")

                // Delete subdirectory for multi-file formats (onnx, gguf, or music_generation with additionalFiles)
                if (((model.modelFormat == "onnx" ||
                            (model.modelFormat == "gguf" && model.additionalFiles.isNotEmpty()) ||
                            (model.category == "music_generation" && model.additionalFiles.isNotEmpty())) &&
                    model.additionalFiles.isNotEmpty()) || model.isVideoGenerationModel()) {
                    val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                    val modelSubDir = File(modelsDir, modelDirName)
                    if (modelSubDir.exists() && modelSubDir.isDirectory) {
                        modelSubDir.deleteRecursively()
                        android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted model directory: ${modelSubDir.absolutePath}")
                    }
                }

                val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val modelSubDir = File(modelsDir, modelDirName)
                val primaryFile = if (model.category == "music_generation" && model.additionalFiles.isNotEmpty()) File(modelSubDir, model.localFileName()) else File(modelsDir, model.localFileName())
                val legacyFile = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")
                
                var deletedPrimary = false
                var deletedLegacy = false
                
                if (primaryFile.exists()) {
                    deletedPrimary = primaryFile.delete()
                    android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted primary file: $deletedPrimary, path: ${primaryFile.absolutePath}")
                }
                if (legacyFile.exists()) {
                    deletedLegacy = legacyFile.delete()
                    android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted legacy file: $deletedLegacy, path: ${legacyFile.absolutePath}")
                }
                
                // Verify files are actually gone
                val primaryExists = primaryFile.exists()
                val legacyExists = legacyFile.exists()
                android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Post-deletion check - Primary exists: $primaryExists, Legacy exists: $legacyExists")
            }
        }

        updateModel(model.name) {
            it.copy(
                isDownloaded = false,
                isDownloading = false,
                isExtracting = false,
                isPaused = false, // Reset paused state when deleting
                // reset the other transient download fields so the UI shows the
                // correct state immediately after we press the button
                downloadProgress = 0f,
                downloadedBytes = 0L,
                totalBytes = null,
                downloadSpeedBytesPerSec = null
            )
        }
    }

    fun addExternalModel(externalModel: LLMModel): Boolean {
        val currentModels = _models.value.toMutableList()
        
        // Check if model with same name already exists
        if (currentModels.any { it.name == externalModel.name }) {
            android.util.Log.w("ModelDownloadViewModel", "Model with name '${externalModel.name}' already exists")
            return false
        }
        
        // Add the external model to the list
        currentModels.add(externalModel)
        _models.value = currentModels
        
        android.util.Log.d("ModelDownloadViewModel", "Added external model: ${externalModel.name}")
        
        // If it's an image model (ZIP file), extract it
        if ((externalModel.category == "qnn_npu" || externalModel.category == "mnn_cpu") && externalModel.isExtracting) {
            viewModelScope.launch(Dispatchers.IO) {
                try {
                    android.util.Log.d("ModelDownloadViewModel", "Extracting imported image model: ${externalModel.name}")

                    // Ensure UI shows this as an active operation
                    updateModel(externalModel.name) {
                        it.copy(isDownloading = true)
                    }
                    
                    // Get the ZIP file from URI
                    val uri = Uri.parse(externalModel.url)
                    val tempFile = File(context.cacheDir, "imported_${System.currentTimeMillis()}.zip")
                    
                    // Copy URI content to temp file
                    context.contentResolver.openInputStream(uri)?.use { input ->
                        tempFile.outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }
                    
                    // Extract to sd_models/<modelName> directory so the folder is named after user's chosen name
                    val sdModelsDir = File(context.filesDir, "sd_models")
                    if (!sdModelsDir.exists()) {
                        sdModelsDir.mkdirs()
                    }
                    
                    // Create a folder specifically for this model using the user-provided name
                    val modelTargetDir = File(sdModelsDir, externalModel.name.replace(" ", "_"))
                    if (modelTargetDir.exists()) {
                        // Clean up previous failed extraction
                        modelTargetDir.deleteRecursively()
                    }
                    modelTargetDir.mkdirs()
                    
                    // Extract the ZIP into the model-specific folder
                    val extractSuccess = com.llmhub.llmhub.utils.ZipExtractor.extractZip(
                        zipFile = tempFile,
                        targetDir = modelTargetDir,
                        onProgress = { progress ->
                            // Update progress
                            updateModel(externalModel.name) {
                                it.copy(downloadProgress = progress)
                            }
                        }
                    )
                    
                    // Clean up temp file
                    tempFile.delete()
                    
                    if (extractSuccess) {
                        // Mark as downloaded
                        updateModel(externalModel.name) {
                            it.copy(
                                isDownloaded = true,
                                isDownloading = false,
                                isExtracting = false,
                                downloadProgress = 1.0f
                            )
                        }
                        android.util.Log.d("ModelDownloadViewModel", "Successfully extracted imported image model")
                        // Save to SharedPreferences
                        saveImportedModels()
                    } else {
                        // Extraction failed - remove from list
                        val updatedModels = _models.value.toMutableList()
                        updatedModels.removeAll { it.name == externalModel.name }
                        _models.value = updatedModels
                        android.util.Log.e("ModelDownloadViewModel", "Failed to extract imported image model")
                    }
                } catch (e: Exception) {
                    android.util.Log.e("ModelDownloadViewModel", "Error extracting imported image model: ${e.message}")
                    // Remove from list on error
                    val updatedModels = _models.value.toMutableList()
                    updatedModels.removeAll { it.name == externalModel.name }
                    _models.value = updatedModels
                }
            }
        } else {
            saveImportedModels()
        }
        
        return true
    }

    /**
     * Import a Vision Projector file (mmproj/gguf projector) for an already-added custom model.
     * Runs on Dispatchers.IO and updates the imported model record (additionalFiles) when complete.
     */
    fun importVisionProjector(modelName: String, projectorUri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val resolver = context.contentResolver
                val projName = resolver.query(projectorUri, null, null, null, null)?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        val idx = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                        if (idx >= 0) cursor.getString(idx) else null
                    } else null
                } ?: projectorUri.lastPathSegment ?: "vision_projector.gguf"

                val modelsDir = File(context.filesDir, "models")
                if (!modelsDir.exists()) modelsDir.mkdirs()

                // Place projector inside a model-specific folder to keep things tidy
                val modelDirName = modelName.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
                val modelDir = File(modelsDir, modelDirName)
                if (!modelDir.exists()) modelDir.mkdirs()

                val outFile = File(modelDir, projName)
                resolver.openInputStream(projectorUri)?.use { input ->
                    outFile.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }

                // Update the imported model entry to record the projector filename
                updateModel(modelName) { existing ->
                    val updatedFiles = existing.additionalFiles + projName
                    existing.copy(additionalFiles = updatedFiles)
                }

                saveImportedModels()
                android.util.Log.d("ModelDownloadViewModel", "Imported vision projector for $modelName -> ${outFile.absolutePath}")
            } catch (e: Exception) {
                android.util.Log.e("ModelDownloadViewModel", "Failed to import vision projector for $modelName: ${e.message}")
            }
        }
    }
    
    /** Sets or clears (blank) the prompt template of an imported model and saves it. */
    fun updatePromptTemplate(modelName: String, promptTemplate: String?) {
        val newTemplate = promptTemplate?.takeIf { it.isNotBlank() }
        updateModel(modelName) { existing ->
            if (existing.source == "Custom") existing.copy(promptTemplate = newTemplate) else existing
        }
    }

    fun getImportedModels(): List<LLMModel> {
        return _models.value.filter { it.source == "Custom" && it.isDownloaded }
    }
    
    private fun loadImportedModels() {
        val prefs = context.getSharedPreferences("model_prefs", Context.MODE_PRIVATE)
        val importedModelsJson = prefs.getString("imported_models", null)
        
        if (importedModelsJson != null) {
            try {
                val importedModels = Gson().fromJson(importedModelsJson, Array<LLMModel>::class.java).toList()
                val currentModels = _models.value.toMutableList()
                
                // Add imported models that aren't already in the list
                importedModels.forEach { importedModel ->
                    if (!currentModels.any { it.name == importedModel.name }) {
                        currentModels.add(importedModel)
                    }
                }
                
                _models.value = currentModels
                android.util.Log.d("ModelDownloadViewModel", "Loaded ${importedModels.size} imported models from preferences")
            } catch (e: Exception) {
                android.util.Log.e("ModelDownloadViewModel", "Failed to load imported models: ${e.message}")
            }
        }
    }
    
    private fun saveImportedModels() {
        val importedModels = getImportedModels()
        val prefs = context.getSharedPreferences("model_prefs", Context.MODE_PRIVATE)
        
        try {
            val json = Gson().toJson(importedModels)
            prefs.edit().putString("imported_models", json).apply()
            android.util.Log.d("ModelDownloadViewModel", "Saved ${importedModels.size} imported models to preferences")
        } catch (e: Exception) {
            android.util.Log.e("ModelDownloadViewModel", "Failed to save imported models: ${e.message}")
        }
    }

    private fun updateModel(
        modelName: String,
        rateLimit: Boolean = false,
        updateAction: (LLMModel) -> LLMModel
    ) {
        val currentModels = _models.value.toMutableList()
        val modelIndex = currentModels.indexOfFirst { it.name == modelName }
        if (modelIndex != -1) {
            val updatedModel = updateAction(currentModels[modelIndex])

            // If rateLimit is enabled, only propagate when progress advanced ≥0.1% or ≥1 MB.
            if (rateLimit) {
                val prev = lastProgressMap[modelName]
                val deltaBytes = (updatedModel.downloadedBytes - (prev?.first ?: 0L))
                val deltaProgress = kotlin.math.abs(updatedModel.downloadProgress - (prev?.second ?: 0f))
                if (deltaBytes < 1_000_000 && deltaProgress < 0.001f) {
                    return
                }
                lastProgressMap[modelName] = Pair(updatedModel.downloadedBytes, updatedModel.downloadProgress)
            }

            val wasDownloaded = currentModels[modelIndex].isDownloaded
            currentModels[modelIndex] = updatedModel
            _models.value = currentModels

            if (updatedModel.source == "Custom" && updatedModel.isDownloaded) {
                saveImportedModels()
            } else if (updatedModel.source != "Custom" && updatedModel.isDownloaded != wasDownloaded) {
                // Every finished download and deletion passes here: the lists read this record, not the files.
                com.llmhub.llmhub.data.DownloadedModelsRecord.set(context, updatedModel.name, updatedModel.isDownloaded)
            }
        }
    }
}
