package com.llmhub.llmhub.viewmodels

import kotlinx.coroutines.flow.drop

import com.llmhub.llmhub.data.partialDownload

import kotlinx.coroutines.flow.collect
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
import com.llmhub.llmhub.data.isModelFileValid
import com.llmhub.llmhub.data.localDownloadState
import com.google.gson.Gson
import android.net.Uri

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
            // Settings > Sync downloaded models replaced the record: show what it found.
            launch {
                com.llmhub.llmhub.data.DownloadedModelsRecord.replaced.drop(1).collect {
                    withContext(Dispatchers.IO) { loadModels() }
                }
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

    private fun loadModels() {
        val modelsDir = File(context.filesDir, "models")
        if (!modelsDir.exists()) modelsDir.mkdirs()

        val catalog = ModelData.models
        val downloaded = com.llmhub.llmhub.data.DownloadedModelsRecord.names(context)
        val started = com.llmhub.llmhub.data.DownloadedModelsRecord.startedNames(context)
        val baseModels: MutableList<LLMModel> = if (downloaded != null && started != null) {
            // The saved record says what is downloaded: only models with a started download (in progress, paused or
            // cut off when the app was killed) are checked on disk, for their partial bytes.
            android.util.Log.d("ModelDownloadViewModel", "[loadModels] list from the download record (${downloaded.size} downloaded, ${started.size} started)")
            val list = catalog.map { model ->
                when (model.name) {
                    in downloaded -> model.copy(isDownloaded = true, isDownloading = false, downloadProgress = 1f, downloadedBytes = model.sizeBytes, totalBytes = model.sizeBytes)
                    in started -> model.localDownloadState(context)
                    else -> model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
                }
            }
            // A started download that is complete on disk, or has left nothing behind, is settled in the record.
            list.filter { it.name in started }.forEach { model ->
                if (model.isDownloaded) {
                    com.llmhub.llmhub.data.DownloadedModelsRecord.set(context, model.name, true)
                } else if (model.downloadedBytes <= 0 && !com.llmhub.llmhub.service.ModelDownloadService.isDownloading(model.name)) {
                    com.llmhub.llmhub.data.DownloadedModelsRecord.setStarted(context, model.name, false)
                }
            }
            list.toMutableList()
        } else {
            // First launch with this version: check every model's files once and save what was found.
            android.util.Log.d("ModelDownloadViewModel", "[loadModels] no download record yet: checking every model's files")
            val scanned = catalog.map { it.localDownloadState(context) }
            com.llmhub.llmhub.data.DownloadedModelsRecord.initialize(
                context,
                scanned.filter { it.isDownloaded }.map { it.name }.toSet(),
                scanned.filter { !it.isDownloaded && it.downloadedBytes > 0 }.map { it.name }.toSet()
            )
            scanned.toMutableList()
        }

        _models.value = baseModels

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
                            val final = File(modelsDirHead, existing.localFileName())
                            // A download in progress is in <file>.part (ModelDownloader).
                            val file = if (final.exists()) final else final.partialDownload()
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
    
    fun downloadModel(model: LLMModel) {
        // AI Models checks the files of started downloads only, so a paused or interrupted one still shows its bytes.
        if (model.source != "Custom") com.llmhub.llmhub.data.DownloadedModelsRecord.setStarted(context, model.name, true)
        val modelsDir = File(context.filesDir, "models")
        val existingFile = File(modelsDir, model.localFileName())
        val startingBytes = if (existingFile.exists()) existingFile.length()
        else existingFile.partialDownload().let { if (it.exists()) it.length() else 0L }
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
                        val isComplete = com.llmhub.llmhub.data.sdModelExists(modelTargetDir, modelType)
                        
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
                        val complete = com.llmhub.llmhub.data.liteRtSdState(context, model).second && cause == null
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
                        // The downloaded file is in the standard models/ temp location: move/copy it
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
                        updateModel(model.name) {
                            it.copy(isDownloaded = true, isDownloading = false, downloadProgress = 1f, sizeBytes = modelFile.length(), downloadedBytes = modelFile.length(), totalBytes = modelFile.length())
                        }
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
                // Primary expected filename
                val primary = File(modelsDir, model.localFileName())
                if (primary.exists()) primary.delete()

                modelsDir.listFiles()?.forEach { f ->
                    if (model.matchesOwnModelFile(f.name) && f.name != model.localFileName()) {
                        try { f.delete() } catch (_: Exception) { }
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

        // The partial files are gone: nothing to resume.
        com.llmhub.llmhub.data.DownloadedModelsRecord.setStarted(context, model.name, false)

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

    /** Deletes a model's files and updates the lists. Returns the job deleting the files of a catalog model
     *  (Settings > Storage waits for it), or null when there is nothing left to wait for. */
    fun deleteModel(model: LLMModel): kotlinx.coroutines.Job? {
        // First cancel any ongoing download
        cancelDownload(model)
        
        // Handle imported models differently - just remove from list, don't delete file
        if (model.source == "Custom") {
            val currentModels = _models.value.toMutableList()
            currentModels.removeAll { it.name == model.name }
            _models.value = currentModels
            saveImportedModels()
            android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Removed imported model: ${model.name}")
            return null
        }
        
        val job = viewModelScope.launch(Dispatchers.IO) {
            // Handle Stable Diffusion models (stored in sd_models directory)
            if (model.modelFormat == "qnn_npu" || model.modelFormat == "mnn_cpu" || model.modelFormat == "litert_npu") {
                val sdModelsDir = File(context.filesDir, "sd_models")
                val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))

                if (modelTargetDir.exists() && modelTargetDir.isDirectory) {
                    // Delete all files and subdirectories recursively for this model only
                    modelTargetDir.deleteRecursively()
                    android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted SD model directory: ${modelTargetDir.absolutePath}")
                }
            } else if (model.category == "image_upscale") {
                val safeName = model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
                val dir = File(context.filesDir, "upscaler_models/$safeName")
                if (dir.exists()) {
                    dir.deleteRecursively()
                    android.util.Log.d("ModelDownloadViewModel", "[deleteModel] Deleted upscaler model directory: ${dir.absolutePath}")
                }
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
        return job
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
