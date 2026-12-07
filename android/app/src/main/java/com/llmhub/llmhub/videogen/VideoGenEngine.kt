package com.llmhub.llmhub.videogen

import android.content.Context
import android.graphics.Bitmap
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File

/**
 * Runtime used for LTX-Video inference.
 * NPU runs QNN context binaries on the Qualcomm Hexagon HTP ("ltxv_qnn" models), or LiteRT models AOT-compiled for
 * a MediaTek or Google Tensor NPU ("ltxv_litert" models).
 * GPU runs stable-diffusion.cpp through Vulkan and CPU runs the same GGUF files on the CPU ("ltxv_gguf" models).
 */
enum class VideoGenBackend { NPU, GPU, CPU }

data class VideoGenRequest(
    val prompt: String,
    val negativePrompt: String = "",
    val width: Int = 512,
    val height: Int = 320,
    val numFrames: Int = 25,
    val fps: Int = 24,
    val steps: Int = 8,
    val seed: Long = -1L,
    /** Start image: the clip's first frame. */
    val initImage: Bitmap? = null,
    /** How closely the first frame keeps [initImage], 0 to 1 (1 = exactly). */
    val initStrength: Float = 1f,
    /** End image: the clip's last frame. */
    val endImage: Bitmap? = null,
    val endStrength: Float = 1f,
    /** Images the clip passes through at given frames (LTX-Video). */
    val keyframes: List<VideoKeyframe> = emptyList()
)

/** An image the clip should show at video frame [frame] (0-based), kept with [strength] 0 to 1. */
data class VideoKeyframe(val image: Bitmap, val frame: Int, val strength: Float = 1f)

sealed interface VideoGenProgress {
    data class LoadingModel(val fraction: Float) : VideoGenProgress
    data object EncodingPrompt : VideoGenProgress
    data class Denoising(val step: Int, val totalSteps: Int) : VideoGenProgress
    data object DecodingFrames : VideoGenProgress
    data object WritingVideo : VideoGenProgress
}

data class VideoGenResult(
    val videoFile: File,
    val thumbnail: Bitmap?,
    val frameCount: Int,
    val fps: Int,
    val elapsedMs: Long
)

object VideoGenFormats {
    const val CATEGORY = "video_generation"
    const val GGUF = "ltxv_gguf"
    const val QNN = "ltxv_qnn"
    const val LITERT = "ltxv_litert"
    const val SANA = "sana_litert"
}

class VideoGenEngine(context: Context) {
    private val appContext = context.applicationContext
    private val _loadedModel = MutableStateFlow<LLMModel?>(null)
    val loadedModel: StateFlow<LLMModel?> = _loadedModel.asStateFlow()
    private val _loadedBackend = MutableStateFlow<VideoGenBackend?>(null)
    val loadedBackend: StateFlow<VideoGenBackend?> = _loadedBackend.asStateFlow()

    suspend fun load(
        model: LLMModel,
        backend: VideoGenBackend,
        onProgress: (VideoGenProgress) -> Unit = {}
    ): Result<Unit> {
        unload()
        // Debug screenshot mock mode: the model counts as loaded, nothing is loaded.
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) {
            _loadedModel.value = model
            _loadedBackend.value = backend
            return Result.success(Unit)
        }
        val runtime = when (model.modelFormat) {
            VideoGenFormats.QNN -> QnnLtxVideoRuntime(appContext)
            VideoGenFormats.LITERT -> LiteRtLtxVideoRuntime(appContext)
            VideoGenFormats.SANA -> SanaLiteRtVideoRuntime(appContext)
            else -> SdCppLtxVideoRuntime(appContext)
        }
        return runtime.load(modelDir(appContext, model), model, backend, onProgress).onSuccess {
            this.runtime = runtime
            _loadedModel.value = model
            _loadedBackend.value = backend
        }
    }

    suspend fun generate(
        request: VideoGenRequest,
        onProgress: (VideoGenProgress) -> Unit
    ): Result<VideoGenResult> {
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) return mockResult(request)
        val active = runtime ?: return Result.failure(IllegalStateException("No video model loaded"))
        val outDir = File(appContext.filesDir, "generated_videos").apply { mkdirs() }
        return active.generate(request, outDir, onProgress)
    }

    fun cancel() {
        runtime?.cancel()
    }

    /**
     * Debug screenshot mock mode: the mock folder's video.mp4 is the result, nothing runs. Its length and frame count
     * come from the file; the time shown is video.json's "elapsed_seconds" (60 s without it).
     */
    private fun mockResult(request: VideoGenRequest): Result<VideoGenResult> {
        val hooks = com.llmhub.llmhub.debug.ScreenshotHooks
        val video = hooks.mockFile("video.mp4")
            ?: return Result.failure(IllegalStateException("No video.mp4 in the screenshot mock folder"))
        val info = hooks.mockVideoInfo(video)
        val durationMs = hooks.mockMediaDurationMs("video.mp4")
        val frames = info?.third?.takeIf { it > 0 } ?: request.numFrames
        val fps = if (durationMs != null && durationMs > 0) Math.round(frames * 1000f / durationMs) else request.fps
        val elapsedMs = ((hooks.mockJson("video.json")?.optDouble("elapsed_seconds", 60.0) ?: 60.0) * 1000).toLong()
        return Result.success(VideoGenResult(video, hooks.mockVideoThumbnail(video), frames, fps, elapsedMs))
    }

    fun unload() {
        runtime?.release()
        runtime = null
        _loadedModel.value = null
        _loadedBackend.value = null
    }

    private var runtime: LtxVideoRuntime? = null

    companion object {
        /** NPU graphs are compiled for one shape: (width, height, frames); null means any size. */
        fun fixedShape(model: LLMModel): Triple<Int, Int, Int>? {
            // LiteRT NPU builds: the shape folder in the files' URL (.../512x320x25/... or the 5 s .../512x320x121/...).
            if (model.modelFormat == VideoGenFormats.LITERT) {
                val (w, h, f) = SANA_SHAPE.find(model.url)?.destructured ?: return Triple(512, 320, 25)
                return Triple(w.toInt(), h.toInt(), f.toInt())
            }
            // SANA-Video NPU builds: the shape folder in the files' URL, e.g. .../2b/832x480x17/... (1 s at 16 fps).
            if (model.modelFormat == VideoGenFormats.SANA) {
                val match = (listOf(model.url) + model.additionalFiles).firstNotNullOfOrNull { SANA_SHAPE.find(it) } ?: return Triple(832, 480, 17)
                val (w, h, f) = match.destructured
                return Triple(w.toInt(), h.toInt(), f.toInt())
            }
            if (model.modelFormat != VideoGenFormats.QNN) return null
            // Longer clips sit in a shape folder (.../v79/512x320x121/...) and decode with the 25-frame decoder over
            // windows; otherwise the shape is in the NPU VAE decoder file: ltxv_vae_<width>x<height>x<frames>.bin
            SANA_SHAPE.find(model.url)?.destructured?.let { (w, h, f) -> return Triple(w.toInt(), h.toInt(), f.toInt()) }
            val match = (model.additionalFiles + model.url).firstNotNullOfOrNull { NPU_VAE_FILE.find(it) }
                ?: return Triple(512, 320, 25)
            val (w, h, f) = match.destructured
            return Triple(w.toInt(), h.toInt(), f.toInt())
        }

        private val NPU_VAE_FILE = Regex("""ltxv_vae_(\d+)x(\d+)x(\d+)(?:_part\d)?\.bin""")
        private val SANA_SHAPE = Regex("""/(\d+)x(\d+)x(\d+)/""")

        fun supportedBackends(model: LLMModel): List<VideoGenBackend> = when (model.modelFormat) {
            VideoGenFormats.QNN, VideoGenFormats.LITERT, VideoGenFormats.SANA -> listOf(VideoGenBackend.NPU)
            // On Adreno the GPU backend is ggml's OpenCL (Adreno's Vulkan driver crashes compiling
            // ggml's video shaders), for Snapdragon chips without an NPU build. The Tensor G5's
            // PowerVR D-Series driver runs the transformer but computes noise (with or without ggml's
            // integer-dot, cooperative-matrix and FP16 paths), so it gets the CPU only.
            // ggml's Vulkan backend also needs a Vulkan 1.2 driver (Mali-G57 phones have 1.1).
            else -> when {
                isTensorG5() -> listOf(VideoGenBackend.CPU)
                isAdreno() && openClVideoChip -> listOf(VideoGenBackend.GPU, VideoGenBackend.CPU)
                isAdreno() -> listOf(VideoGenBackend.CPU)
                !DeviceInfo.hasVulkan12 -> listOf(VideoGenBackend.CPU)
                else -> listOf(VideoGenBackend.GPU, VideoGenBackend.CPU)
            }
        }

        /** The GPU backend is OpenCL (Adreno) rather than Vulkan. */
        fun gpuUsesOpenCl(): Boolean = isAdreno()

        /**
         * The Snapdragon chips that get the OpenCL GPU for video (Build.SOC_MODEL): 8 Gen 2, 8 Gen 3, 8s Gen 3,
         * 8s Gen 4, 8 Elite, 8 Gen 5, 8 Elite Gen 5, 8 Elite Gen 6 and 6 Gen 4. Every other Adreno gets the CPU only: older Adreno OpenCL drivers
         * abort the app while compiling ggml's kernels (Adreno 642L, Galaxy A73: CL_OUT_OF_HOST_MEMORY), and the
         * Adreno 710 driver crashed in its compiler at model load (POCO X6 5G, 4.8.0 vitals).
         */
        private val openClVideoChip: Boolean by lazy {
            android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S &&
                android.os.Build.SOC_MODEL.uppercase() in OPENCL_VIDEO_SOCS
        }

        private val OPENCL_VIDEO_SOCS = setOf(
            "SM8550", "SM8550P", // 8 Gen 2
            "SM8650", "SM8650P", // 8 Gen 3
            "SM8635", "SM8635P", // 8s Gen 3
            "SM8735", "SM8735P", // 8s Gen 4
            "SM8750", "SM8750P", // 8 Elite
            "SM8845", // 8 Gen 5
            "SM8850", "SM8850P", // 8 Elite Gen 5
            "SM8950", "SM8975", // 8 Elite Gen 6, 8 Elite Extreme Gen 6
            "SM6650", "SM6650P", // 6 Gen 4
        )

        private fun isTensorG5(): Boolean =
            android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S &&
                android.os.Build.SOC_MODEL.equals("Tensor G5", ignoreCase = true)

        private fun isAdreno(): Boolean {
            val soc = com.llmhub.llmhub.data.DeviceInfo.getDeviceSoc()
            val manufacturer = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) android.os.Build.SOC_MANUFACTURER else ""
            return manufacturer.equals("QTI", ignoreCase = true) || soc.startsWith("SM") || soc.startsWith("QCS") || soc.startsWith("QCM")
        }

        /** All files of a video model live in filesDir/models/<sanitized model name>/. */
        fun modelDir(context: Context, model: LLMModel): File {
            val dirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
            return File(File(context.filesDir, "models"), dirName)
        }
    }
}

internal interface LtxVideoRuntime {
    suspend fun load(
        modelDir: File,
        model: LLMModel,
        backend: VideoGenBackend,
        onProgress: (VideoGenProgress) -> Unit
    ): Result<Unit>

    suspend fun generate(
        request: VideoGenRequest,
        outputDir: File,
        onProgress: (VideoGenProgress) -> Unit
    ): Result<VideoGenResult>

    fun cancel()
    fun release()
}
