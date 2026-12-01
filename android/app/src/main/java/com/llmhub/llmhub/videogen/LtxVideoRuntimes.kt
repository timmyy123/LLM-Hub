package com.llmhub.llmhub.videogen

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.llmhub.llmhub.data.LLMModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

private const val TAG = "LtxVideoRuntime"

/**
 * Cores clocked within 75% of the fastest one. ggml splits every op evenly across its threads, so
 * scheduling work on the efficiency cores makes the big cores wait for them.
 */
private fun performanceCoreCount(): Int {
    val maxFreqs = (0 until Runtime.getRuntime().availableProcessors()).mapNotNull { cpu ->
        runCatching { File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq").readText().trim().toLong() }.getOrNull()
    }
    val fastest = maxFreqs.maxOrNull() ?: return Runtime.getRuntime().availableProcessors()
    return maxFreqs.count { it >= fastest * 3 / 4 }
}

/** Sigma schedule of LTX-Video 0.9.8 distilled ("allowed_inference_steps" in the checkpoint config). */
internal object LtxvSchedule {
    private val distilled = floatArrayOf(1.0f, 0.9937f, 0.9875f, 0.9812f, 0.975f, 0.9094f, 0.725f, 0.4219f)

    /** Returns steps+1 sigmas ending in 0; fewer steps pick evenly spaced entries of the distilled grid. */
    fun sigmas(steps: Int): FloatArray {
        val n = steps.coerceIn(1, distilled.size)
        val picked = if (n == distilled.size) {
            distilled.toList()
        } else {
            (0 until n).map { i -> distilled[(i * (distilled.size - 1).toFloat() / (n - 1).coerceAtLeast(1)).toInt()] }
        }
        return (picked + 0f).toFloatArray()
    }
}

/**
 * LTX-Video through stable-diffusion.cpp. With [npu] the transformer runs from QNN context binaries
 * (ltxv_chunk0..3.bin in the model directory) on the Hexagon HTP; T5 and the VAE stay on the CPU.
 */
internal open class SdCppLtxVideoRuntime(
    private val context: Context,
    private val npu: Boolean = false,
    private val litert: Boolean = false
) : LtxVideoRuntime {
    @Volatile
    private var handle = 0L

    /** LiteRT NPU transformer ([litert] models), handed to stable-diffusion.cpp's LTXVExternalRunner. */
    private var chunks: LiteRtLtxChunkExecutor? = null

    override suspend fun load(
        modelDir: File,
        model: LLMModel,
        backend: VideoGenBackend,
        onProgress: (VideoGenProgress) -> Unit
    ): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            // Debug builds: `touch files/debug_dump_latent` makes the engine save the final latent
            // (cache/ltxv_latent.raw) so it can be decoded with the reference VAE on a desktop.
            if (com.llmhub.llmhub.BuildConfig.DEBUG && File(context.filesDir, "debug_dump_latent").exists()) {
                android.system.Os.setenv("SD_DUMP_LATENT_PATH", File(context.cacheDir, "ltxv_latent.raw").absolutePath, true)
            }
            SdCppNative.ensureLoaded()
            // ggml-opencl caches compiled kernels under TMPDIR, which Android apps do not always have
            // (Galaxy A73: "/data/local/tmp", not writable), and then recompiles them on every load.
            android.system.Os.setenv("GGML_OPENCL_KERNEL_CACHE_DIR", File(context.cacheDir, "ggml-cl-cache").absolutePath, false)
            val files = modelDir.listFiles()?.filter { it.length() > 0 } ?: emptyList()
            val t5 = files.firstOrNull { it.name.endsWith(".gguf") && it.name.contains("t5", ignoreCase = true) }
                ?: error("T5 text encoder file is missing in ${modelDir.name}")
            // NPU models ship a small stub with the transformer's shape tensors instead of the full GGUF.
            val dit = files.firstOrNull { it.name.endsWith(".gguf") && it != t5 }
                ?: files.firstOrNull { it.name.contains("stub", ignoreCase = true) && it.name.endsWith(".safetensors") }
                ?: error("LTX-Video diffusion model file is missing in ${modelDir.name}")
            // NPU models also contain ltxv_vae_<shape>.bin (the compiled decoder); stable-diffusion.cpp needs
            // the safetensors VAE (latent statistics + image-to-video encoder).
            val vae = files.firstOrNull { it.name.contains("vae", ignoreCase = true) && it.name.endsWith(".safetensors") }
                ?: error("LTX-Video VAE file is missing in ${modelDir.name}")
            onProgress(VideoGenProgress.LoadingModel(0f))
            // T5 runs once per prompt; keep it on the CPU because some mobile Vulkan drivers (Adreno)
            // fail to build compute pipelines for its K-quant matmuls.
            // Debug builds: `touch files/debug_vae_vulkan` decodes on the GPU in NPU mode (Adreno test).
            val vaeOnGpu = com.llmhub.llmhub.BuildConfig.DEBUG && File(context.filesDir, "debug_vae_vulkan").exists()
            val device = when {
                litert -> "CPU"
                npu && vaeOnGpu -> "te=CPU,diffusion=CPU,vae=Vulkan0"
                npu -> "CPU"
                backend == VideoGenBackend.GPU -> {
                    val gpus = SdCppNative.nativeListDevices()
                    // Adreno: ggml's OpenCL backend (its Vulkan driver crashes on ggml's shaders); else Vulkan.
                    val gpu = if (VideoGenEngine.gpuUsesOpenCl()) {
                        gpus.lineSequence().map { it.substringBefore('\t') }.firstOrNull { it.contains("OpenCL", ignoreCase = true) }
                            ?: error("No OpenCL GPU found on this device")
                    } else {
                        "Vulkan0"
                    }
                    // PowerVR (Tensor G5/G6) runs the transformer but its Vulkan driver rejects the VAE decoder's
                    // largest conv weights, which ggml cannot move off the GPU once allocated: decode on the CPU.
                    val vaeDevice = if (gpus.contains("PowerVR", ignoreCase = true)) "CPU" else gpu
                    "te=CPU,diffusion=$gpu,vae=$vaeDevice"
                }
                else -> "CPU"
            }
            val modelArgs = if (litert) {
                val missing = (0 until LiteRtLtxChunkExecutor.CHUNKS).map { "ltxv_chunk$it.tflite" }.filterNot { File(modelDir, it).length() > 0 }
                check(missing.isEmpty()) { "NPU model files are missing: ${missing.joinToString()}" }
                // 5 s clips (121 frames): ~1-1.4 GB per chunk; even one resident next to the T5 pass got Samsung tablets and the
                // Pixel 11 killed, so every chunk is loaded only for its turn.
                val longClip = (VideoGenEngine.fixedShape(model)?.third ?: 25) > 25
                val executor = LiteRtLtxChunkExecutor(context, modelDir, if (longClip) 0 else LiteRtLtxChunkExecutor.residentChunks(context))
                try {
                    executor.loadResident()
                } catch (e: Throwable) {
                    executor.close()
                    throw IllegalStateException("This phone's NPU could not load the LTX-Video model: ${e.message}", e)
                }
                chunks = executor
                check(SdCppNative.nativeSetChunkExecutor(executor)) { "Could not register the NPU transformer" }
                // MediaTek builds also ship the decoder for the NPU; elsewhere it runs on the CPU in ggml.
                if (executor.hasVae) "ltxv_external=1,ltxv_external_vae=1" else "ltxv_external=1"
            } else if (npu) {
                val missing = (0 until QNN_CHUNKS).map { "ltxv_chunk$it.bin" }.filterNot { File(modelDir, it).length() > 0 }
                check(missing.isEmpty()) { "NPU model files are missing: ${missing.joinToString()}" }
                "ltxv_qnn_dir=${modelDir.absolutePath},ltxv_qnn_lib_dir=${stageQnnLibraries()}"
            } else {
                ""
            }
            Log.i(TAG, "devices: ${SdCppNative.nativeListDevices().trim()}; using $device ${if (npu) "+ Hexagon NPU" else ""}")
            val threads = performanceCoreCount().coerceIn(2, 8)
            val created = SdCppNative.nativeCreate(dit.absolutePath, t5.absolutePath, vae.absolutePath, device, threads, !npu && !litert && backend == VideoGenBackend.CPU, modelArgs)
            // The runner holds its own reference to the executor; clear the slot so no later context picks it up.
            if (litert) SdCppNative.nativeSetChunkExecutor(null)
            if (created == 0L) {
                chunks?.close()
                chunks = null
                error(SdCppNative.nativeLastError().ifBlank { "Failed to load LTX-Video" })
            }
            handle = created
            onProgress(VideoGenProgress.LoadingModel(1f))
        }
    }

    override suspend fun generate(
        request: VideoGenRequest,
        outputDir: File,
        onProgress: (VideoGenProgress) -> Unit
    ): Result<VideoGenResult> = withContext(Dispatchers.IO) {
        runCatching {
            val session = handle
            check(session != 0L) { "No video model loaded" }
            val started = System.currentTimeMillis()
            val init = request.initImage?.let { fitToSize(it, request.width, request.height) }
            // The end image is the keyframe at the last frame; keyframes are clamped into the clip.
            val keyframes = (request.keyframes + listOfNotNull(request.endImage?.let { VideoKeyframe(it, request.numFrames - 1, request.endStrength) }))
                .map { it.copy(frame = it.frame.coerceIn(0, request.numFrames - 1)) }
                .sortedBy { it.frame }
            val callback = object : SdCppNative.Callback {
                override fun onProgress(step: Int, steps: Int) {
                    onProgress(VideoGenProgress.Denoising(step.coerceAtMost(steps), steps))
                }

                override fun onStage(stage: Int) {
                    when (stage) {
                        SdCppNative.STAGE_ENCODING_PROMPT -> onProgress(VideoGenProgress.EncodingPrompt)
                        SdCppNative.STAGE_DECODING -> onProgress(VideoGenProgress.DecodingFrames)
                    }
                }
            }
            val sigmas = LtxvSchedule.sigmas(request.steps)
            val seed = if (request.seed >= 0) request.seed else Random.nextLong(0, Int.MAX_VALUE.toLong())
            val result = SdCppNative.nativeGenerate(
                session,
                request.prompt,
                request.negativePrompt,
                request.width,
                request.height,
                request.numFrames,
                request.fps,
                sigmas.size - 1,
                1.0f,
                seed,
                sigmas,
                init?.let { Mp4Writer.bitmapToRgb(it) },
                init?.width ?: 0,
                init?.height ?: 0,
                request.initStrength,
                keyframes.takeIf { it.isNotEmpty() }?.map { Mp4Writer.bitmapToRgb(fitToSize(it.image, request.width, request.height)) }?.toTypedArray(),
                keyframes.takeIf { it.isNotEmpty() }?.map { it.frame }?.toIntArray(),
                keyframes.takeIf { it.isNotEmpty() }?.map { it.strength }?.toFloatArray(),
                callback
            ) ?: error(SdCppNative.nativeLastError().ifBlank { "Video generation failed" })

            val header = ByteBuffer.wrap(result[0]).order(ByteOrder.LITTLE_ENDIAN)
            val width = header.int
            val height = header.int
            val fps = header.int.takeIf { it > 0 } ?: request.fps
            val frames = result.drop(1)
            onProgress(VideoGenProgress.WritingVideo)
            val file = File(outputDir, "ltxv_${System.currentTimeMillis()}.mp4")
            Mp4Writer.write(frames, width, height, fps, file)
            VideoGenResult(
                videoFile = file,
                thumbnail = Mp4Writer.toBitmap(frames.first(), width, height),
                frameCount = frames.size,
                fps = fps,
                elapsedMs = System.currentTimeMillis() - started
            )
        }
    }

    override fun cancel() {
        val session = handle
        if (session != 0L) {
            SdCppNative.nativeCancel(session)
        }
    }

    override fun release() {
        val session = handle
        handle = 0L
        if (session != 0L) {
            SdCppNative.nativeFree(session)
        }
        chunks?.close()
        chunks = null
    }

    /**
     * QNN needs libQnnHtp/libQnnSystem and the Hexagon skel libraries in one readable directory.
     * Reuses the QAIRT runtime staged for LiteRT ([com.llmhub.llmhub.data.QairtRuntime]).
     */
    private fun stageQnnLibraries(): String = com.llmhub.llmhub.data.QairtRuntime.stage(context).absolutePath

    // Center-crop the conditioning image to the output aspect ratio, then scale it to the output size.
    private fun fitToSize(source: Bitmap, width: Int, height: Int): Bitmap {
        val targetRatio = width.toFloat() / height
        val sourceRatio = source.width.toFloat() / source.height
        val (cropW, cropH) = if (sourceRatio > targetRatio) {
            (source.height * targetRatio).toInt() to source.height
        } else {
            source.width to (source.width / targetRatio).toInt()
        }
        val cropped = Bitmap.createBitmap(source, (source.width - cropW) / 2, (source.height - cropH) / 2, cropW, cropH)
        return Bitmap.createScaledBitmap(cropped, width, height, true).copy(Bitmap.Config.ARGB_8888, false)
    }
}

/** LTX-Video with the transformer on the Qualcomm Hexagon NPU ("ltxv_qnn" models). */
internal class QnnLtxVideoRuntime(context: Context) : SdCppLtxVideoRuntime(context, npu = true)

/** LTX-Video with the transformer on a MediaTek or Google Tensor NPU through LiteRT ("ltxv_litert" models). */
internal class LiteRtLtxVideoRuntime(context: Context) : SdCppLtxVideoRuntime(context, litert = true)

private const val QNN_CHUNKS = 4
