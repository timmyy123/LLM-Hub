package com.llmhub.llmhub.viewmodels

import android.app.Application
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.BgRemovalModels
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.imagegen.BoundedBitmapDecoder
import com.llmhub.llmhub.imagegen.LiteRtBgRemover
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.coroutines.coroutineContext

/** What the remover is doing: loading the model, or removing the background. */
enum class BgRemovalStatus { Idle, Loading, Removing }

/**
 * Background Remover state: the photo, its cut-out, the chosen model and the running removal. The model stays
 * loaded between photos; [release] (screen left) and [onCleared] stop a running removal and close it.
 */
class BgRemovalViewModel(application: Application) : AndroidViewModel(application) {

    private val appContext: Context = application.applicationContext
    private val prefs = appContext.getSharedPreferences("bg_removal_prefs", Context.MODE_PRIVATE)

    /** Downloaded models with their files, in catalog order. */
    var installed by mutableStateOf<List<Pair<LLMModel, File>>>(emptyList())
        private set
    var selectedName by mutableStateOf(prefs.getString(KEY_MODEL, null))
        private set
    /** False until the first check of which models are downloaded has finished. */
    var installedChecked by mutableStateOf(false)
        private set

    /** The picked photo. */
    var photo by mutableStateOf<Bitmap?>(null)
        private set
    /** The photo with its background removed, or null before the first removal. */
    var cutout by mutableStateOf<Bitmap?>(null)
        private set
    var isLoadingPhoto by mutableStateOf(false)
        private set

    private val _status = MutableStateFlow(BgRemovalStatus.Idle)
    val status: StateFlow<BgRemovalStatus> = _status
    private val _onCpu = MutableStateFlow(false)
    /** True while the loaded model runs on the CPU (the GPU could not run it), which is much slower. */
    val onCpu: StateFlow<Boolean> = _onCpu

    private val _messages = MutableSharedFlow<String>(extraBufferCapacity = 4)
    val messages: SharedFlow<String> = _messages

    /** Backend from the settings sheet: GPU (with CPU fallback) or CPU. */
    var useGpu by mutableStateOf(prefs.getBoolean(KEY_GPU, true))
        private set
    var isModelLoaded by mutableStateOf(false)
        private set
    var isLoadingModel by mutableStateOf(false)
        private set

    val installedModels: List<LLMModel> get() = installed.map { it.first }
    val selectedModel: LLMModel? get() = installedModels.firstOrNull { it.name == selectedName } ?: installedModels.firstOrNull()
    private val selectedFile: File? get() = installed.firstOrNull { it.first.name == selectedModel?.name }?.second

    private val engineLock = Mutex()
    private var engine: LiteRtBgRemover? = null
    private var engineFile: File? = null
    private var job: Job? = null

    val isBusy: Boolean get() = job?.isActive == true

    init {
        refreshInstalled()
    }

    /** Re-reads which models are downloaded (on resume, e.g. back from the download screen). */
    fun refreshInstalled() {
        viewModelScope.launch {
            installed = BgRemovalModels.installed(appContext)
            installedChecked = true
        }
    }

    fun selectModel(model: LLMModel) {
        if (isBusy || isLoadingModel || model.name == selectedModel?.name) return
        if (installed.none { it.first.name == model.name }) return
        selectedName = model.name
        prefs.edit().putString(KEY_MODEL, model.name).apply()
        unloadModel()
    }

    fun selectBackend(gpu: Boolean) {
        if (isBusy || isLoadingModel || gpu == useGpu) return
        useGpu = gpu
        prefs.edit().putBoolean(KEY_GPU, gpu).apply()
        unloadModel()
    }

    /** Loads the selected model on the chosen backend (the sheet's Load button). */
    fun loadModel() {
        if (isBusy || isLoadingModel) return
        val file = selectedFile ?: return
        val gpu = useGpu
        isLoadingModel = true
        viewModelScope.launch {
            try {
                withContext(Dispatchers.Default) {
                    engineLock.withLock {
                        engine?.close()
                        engine = null
                        engine = LiteRtBgRemover.create(file, gpu).also { _onCpu.value = !it.isGpu }
                        engineFile = file
                    }
                }
                isModelLoaded = true
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                Log.e(TAG, "Model load failed", t)
                isModelLoaded = false
                _messages.tryEmit(appContext.getString(R.string.bg_removal_failed, t.message ?: t.javaClass.simpleName))
            } finally {
                isLoadingModel = false
            }
        }
    }

    /** Closes the loaded model (the sheet's Unload button, or after a model or backend change). */
    fun unloadModel() {
        if (isBusy) return
        isModelLoaded = false
        cleanupScope.launch {
            engineLock.withLock {
                engine?.close()
                engine = null
                engineFile = null
            }
        }
    }

    fun loadPhoto(uri: Uri) {
        if (isBusy) return
        isLoadingPhoto = true
        viewModelScope.launch {
            val bitmap = withContext(Dispatchers.IO) {
                runCatching { decode(uri) }.onFailure { Log.e(TAG, "Could not open the photo", it) }.getOrNull()
            }
            isLoadingPhoto = false
            if (bitmap == null) {
                _messages.tryEmit(appContext.getString(R.string.image_inpainting_open_failed))
                return@launch
            }
            photo = bitmap
            cutout = null
        }
    }

    fun removeBackground() {
        if (isBusy) return
        val source = photo ?: return
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) {
            showScreenshotMock()
            return
        }
        val file = selectedFile ?: return
        job = viewModelScope.launch {
            try {
                _status.value = BgRemovalStatus.Loading
                val result = withContext(Dispatchers.Default) {
                    engineLock.withLock {
                        val remover = engine?.takeIf { engineFile == file } ?: run {
                            engine?.close()
                            engine = null
                            LiteRtBgRemover.create(file, useGpu).also { engine = it; engineFile = file }
                        }
                        isModelLoaded = true
                        _onCpu.value = !remover.isGpu
                        _status.value = BgRemovalStatus.Removing
                        coroutineContext.ensureActive()
                        remover.removeBackground(source).also { _onCpu.value = !remover.isGpu }
                    }
                }
                cutout = result
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                Log.e(TAG, "Background removal failed", t)
                _messages.tryEmit(appContext.getString(R.string.bg_removal_failed, t.message ?: t.javaClass.simpleName))
            } finally {
                _status.value = BgRemovalStatus.Idle
            }
        }
    }

    /**
     * Debug screenshot mock mode: Remove Background shows the mock folder's bg_output.png as the cut-out, with the model
     * shown as loaded. Nothing is loaded or run.
     */
    private fun showScreenshotMock() {
        job = viewModelScope.launch {
            _status.value = BgRemovalStatus.Removing
            val mock = withContext(Dispatchers.IO) { com.llmhub.llmhub.debug.ScreenshotHooks.mockBitmap("bg_output.png") }
            isModelLoaded = true
            if (mock != null) cutout = mock
            _status.value = BgRemovalStatus.Idle
        }
    }

    /** Stops a running removal and closes the model once its current pass returns. */
    fun release() {
        val running = job
        job = null
        running?.cancel()
        _status.value = BgRemovalStatus.Idle
        isModelLoaded = false
        cleanupScope.launch {
            running?.join()
            engineLock.withLock {
                engine?.close()
                engine = null
                engineFile = null
            }
        }
    }

    override fun onCleared() {
        release()
        super.onCleared()
    }

    fun saveToGallery() {
        val bitmap = cutout ?: return
        viewModelScope.launch {
            val saved = withContext(Dispatchers.IO) { save(bitmap) }
            _messages.tryEmit(appContext.getString(if (saved) R.string.image_inpainting_saved else R.string.image_inpainting_save_failed))
        }
    }

    /** Writes the cut-out to the cache as a PNG and returns a share chooser, or null if that failed. */
    suspend fun shareIntent(): Intent? {
        val bitmap = cutout ?: return null
        return withContext(Dispatchers.IO) {
            try {
                val dir = File(appContext.cacheDir, CACHE_DIR).apply { mkdirs() }
                dir.listFiles()?.forEach { it.delete() }
                val file = File(dir, "cutout_${System.currentTimeMillis()}.png")
                file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
                val uri = FileProvider.getUriForFile(appContext, "${appContext.packageName}.fileprovider", file)
                val send = Intent(Intent.ACTION_SEND).apply {
                    type = "image/png"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                Intent.createChooser(send, appContext.getString(R.string.image_inpainting_share))
            } catch (e: Exception) {
                Log.e(TAG, "Failed to share", e)
                null
            }
        }
    }

    private fun save(bitmap: Bitmap): Boolean {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "LLMHub_Cutout_${System.currentTimeMillis()}.png")
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/LLM Hub")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }
        val resolver = appContext.contentResolver
        val uri = try {
            resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to create MediaStore entry", e)
            null
        } ?: return false
        return try {
            resolver.openOutputStream(uri)?.use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
                ?: error("Could not open MediaStore output")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
            }
            true
        } catch (e: Throwable) {
            resolver.delete(uri, null, null)
            Log.e(TAG, "Failed to save", e)
            false
        }
    }

    /** Decodes a picked photo upright (EXIF orientation applied) as a software ARGB_8888 bitmap. */
    private fun decode(uri: Uri): Bitmap {
        // ImageDecoder (Android 9+) applies the EXIF orientation itself; BitmapFactory does not.
        var bitmap = BoundedBitmapDecoder.decodeUri(appContext, uri) ?: error("Could not decode $uri")
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) {
            val orientation = appContext.contentResolver.openInputStream(uri)?.use {
                android.media.ExifInterface(it).getAttributeInt(
                    android.media.ExifInterface.TAG_ORIENTATION, android.media.ExifInterface.ORIENTATION_NORMAL
                )
            } ?: android.media.ExifInterface.ORIENTATION_NORMAL
            val matrix = Matrix()
            when (orientation) {
                android.media.ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
                android.media.ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
                android.media.ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
                android.media.ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
                android.media.ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
                android.media.ExifInterface.ORIENTATION_TRANSPOSE -> { matrix.postRotate(90f); matrix.postScale(-1f, 1f) }
                android.media.ExifInterface.ORIENTATION_TRANSVERSE -> { matrix.postRotate(270f); matrix.postScale(-1f, 1f) }
            }
            if (!matrix.isIdentity) {
                bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            }
        }
        if (bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap = bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }
        return bitmap
    }

    companion object {
        private const val TAG = "BgRemovalVM"
        private const val KEY_MODEL = "model"
        private const val KEY_GPU = "use_gpu"
        const val CACHE_DIR = "bg_removal"
        private val cleanupScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    }
}
