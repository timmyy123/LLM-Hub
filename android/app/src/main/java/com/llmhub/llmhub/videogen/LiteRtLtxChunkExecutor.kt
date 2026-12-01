package com.llmhub.llmhub.videogen

import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.annotation.Keep
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.llmhub.llmhub.imagegen.LiteRtSdPipeline
import java.io.File

/**
 * Runs the four LTX-Video transformer chunks (ltxv_chunk0..3.tflite, AOT-compiled for this SoC's NPU by
 * tools/ltxv_litert) for stable-diffusion.cpp's LTXVExternalRunner, which calls [run] over JNI once per chunk
 * and denoising step. Inputs and outputs follow the chunk graphs (see ltxv_external_api.h).
 *
 * Each chunk is ~1 GB of anonymous memory once loaded, and Samsung kills an app past ~6 GiB whatever is free,
 * so only the first [resident] chunks stay loaded; the others are loaded for each step and closed again.
 */
@Keep
internal class LiteRtLtxChunkExecutor(context: Context, private val modelDir: File, private val resident: Int) : AutoCloseable {
    private val environment = LiteRtSdPipeline.vendorLibraryDir(context)?.let { dir ->
        Environment.create(mapOf(Environment.Option.DispatchLibraryDir to dir.path, Environment.Option.CompilerPluginLibraryDir to dir.path))
    } ?: Environment.create(BuiltinNpuAcceleratorProvider(context))
    private val options = CompiledModel.Options(setOf(Accelerator.NPU))
    private val loaded = arrayOfNulls<CompiledModel>(CHUNKS)

    @Volatile
    private var closed = false

    private fun file(chunk: Int) = File(modelDir, "ltxv_chunk$chunk.tflite")

    private val vaeFile = File(modelDir, "ltxv_vae.tflite")

    // Tensor G6: Google's compiler cannot build the decoder (internal error above 128x128 tiles, and tiles that
    // small shift colours: the decoder normalizes over the whole frame), so an uncompiled 320x192 tile decoder runs
    // on the CPU over a 2x2 grid ([decodeTiles]); a whole-frame CPU decode passes the Pixel's per-app memory limit.
    private val cpuVaeFile = File(modelDir, "ltxv_vae_tile_cpu.tflite")

    // The image encoder (start image, end image, keyframes), compiled for the NPU; without it ggml encodes on the CPU.
    private val encoderFile = File(modelDir, "ltxv_vae_enc.tflite")

    /** The model folder has a decoder (MediaTek: compiled for the NPU; Tensor G6: for the CPU); chunk [VAE_CHUNK] runs it. */
    val hasVae: Boolean get() = vaeFile.length() > 0 || cpuVaeFile.length() > 0

    /** Loads the resident chunks, so a device whose NPU cannot run them fails at load time, not mid-generation. */
    fun loadResident() {
        // Nothing resident (5 s clips): chunk 0 still loads once here, so the failure shows at load time.
        if (resident <= 0) {
            load(0).close()
            return
        }
        for (i in 0 until resident.coerceAtMost(CHUNKS)) {
            if (loaded[i] == null) loaded[i] = load(i)
        }
    }

    private fun load(chunk: Int): CompiledModel {
        val started = SystemClock.elapsedRealtime()
        return CompiledModel.create(file(chunk).path, options, environment).also {
            Log.i(TAG, "Loaded ltxv_chunk$chunk on the NPU in ${SystemClock.elapsedRealtime() - started} ms")
        }
    }

    /** Called from native code (LTXVExternalRunner) on the generating thread. Null reports a failure. */
    @Keep
    fun run(chunk: Int, inputs: Array<FloatArray>): Array<FloatArray>? {
        if (closed) return null
        if (chunk == VAE_CHUNK) return decode(inputs)
        if (chunk == VAE_ENCODER_CHUNK) return encode(inputs)
        if (chunk !in 0 until CHUNKS) return null
        return runCatching {
            // A resident chunk freed for the decoder loads again on the next generation and stays.
            val model = loaded[chunk] ?: load(chunk).also { if (chunk < resident) loaded[chunk] = it }
            try {
                execute(model, "ltxv_chunk$chunk", inputs)
            } finally {
                if (loaded[chunk] !== model) model.close()
            }
        }.onFailure { Log.e(TAG, "ltxv_chunk$chunk failed", it) }.getOrNull()
    }

    /**
     * One image [3, H, W] in [-1, 1] to its latent mean [128, H/32, W/32] with the NPU encoder (the 694M-parameter
     * encoder takes minutes and over 4 GB on the CPU). Null without the encoder file, so ggml encodes instead.
     */
    private fun encode(inputs: Array<FloatArray>): Array<FloatArray>? {
        if (encoderFile.length() <= 0) return null
        return runCatching {
            for (i in loaded.indices) {
                loaded[i]?.close()
                loaded[i] = null
            }
            val started = SystemClock.elapsedRealtime()
            val encoder = CompiledModel.create(encoderFile.path, options, environment)
            try {
                execute(encoder, "encode", inputs).also {
                    Log.i(TAG, "Encoded an image on the NPU in ${SystemClock.elapsedRealtime() - started} ms")
                }
            } finally {
                encoder.close()
            }
        }.onFailure { Log.e(TAG, "ltxv_vae_enc failed", it) }.getOrNull()
    }

    /**
     * The VAE decoder (ltxv_vae.tflite, ~1.1 GB on the NPU, or the tile decoder through XNNPACK on the big cores): [T, C, H, W] latent and the decode timestep in, [F, 3, H, W] frames out. The transformer chunks
     * are freed first, since all of them plus the decoder go past Samsung's per-app limit.
     */
    private fun decode(inputs: Array<FloatArray>): Array<FloatArray>? = runCatching {
        for (i in loaded.indices) {
            loaded[i]?.close()
            loaded[i] = null
        }
        val started = SystemClock.elapsedRealtime()
        val npu = vaeFile.length() > 0
        val vae = if (npu) CompiledModel.create(vaeFile.path, options, environment)
            else CompiledModel.create(cpuVaeFile.path, cpuOptions(), environment)
        try {
            val decodeWindow: (FloatArray) -> FloatArray =
                if (npu) { z -> execute(vae, "decode", arrayOf(z, inputs[1]))[0] } else { z -> decodeTiles(vae, z, inputs[1]) }
            decodeWindows(inputs[0], decodeWindow).also {
                Log.i(TAG, "Decoded on the ${if (npu) "NPU" else "CPU"} in ${SystemClock.elapsedRealtime() - started} ms")
            }
        } finally {
            vae.close()
        }
    }.onFailure { Log.e(TAG, "ltxv_vae failed", it) }.getOrNull()

    /**
     * The 512x320 clip from a 2x2 grid of overlapping 320x192 tiles of the [T, C, H, W] latent [z], each decoded with
     * the tile decoder and blended in with weights that leave out the 16 px at a tile's inner edges and ramp up over
     * the next 48. Within 2.7% of a whole-frame decode (checked on the host against the full decoder).
     */
    private fun decodeTiles(vae: CompiledModel, z: FloatArray, temb: FloatArray): FloatArray {
        val t = z.size / (LATENT_C * LATENT_H * LATENT_W)
        check(t == TILE_T) { "tile decoder takes $TILE_T latent frames, got $t" }
        val frames = 8 * (t - 1) + 1
        val width = 32 * LATENT_W
        val height = 32 * LATENT_H
        val tileWidth = 32 * TILE_W
        val tileHeight = 32 * TILE_H
        val out = FloatArray(frames * 3 * height * width)
        val weightSum = FloatArray(height * width)
        val rows = listOf(0, LATENT_H - TILE_H)
        val cols = listOf(0, LATENT_W - TILE_W)
        val tileZ = FloatArray(t * LATENT_C * TILE_H * TILE_W)
        for (r in rows) for (c in cols) {
            for (tc in 0 until t * LATENT_C) for (y in 0 until TILE_H) for (x in 0 until TILE_W) {
                tileZ[(tc * TILE_H + y) * TILE_W + x] = z[(tc * LATENT_H + r + y) * LATENT_W + c + x]
            }
            val decoded = execute(vae, "decode", arrayOf(tileZ, temb))[0]
            val wy = edgeWeights(tileHeight, r > rows.first(), r < rows.last())
            val wx = edgeWeights(tileWidth, c > cols.first(), c < cols.last())
            for (y in 0 until tileHeight) for (x in 0 until tileWidth) {
                val w = wy[y] * wx[x]
                if (w <= 0f) continue
                val p = (32 * r + y) * width + 32 * c + x
                weightSum[p] += w
                for (fc in 0 until frames * 3) out[fc * height * width + p] += w * decoded[(fc * tileHeight + y) * tileWidth + x]
            }
        }
        for (fc in 0 until frames * 3) for (p in 0 until height * width) out[fc * height * width + p] /= maxOf(weightSum[p], 1e-6f)
        return out
    }

    /**
     * The decoders take [TILE_T] latent frames (25 video frames). A longer clip (5 s: 16 latent frames, 121 video
     * frames) is decoded in windows of [TILE_T] latent frames, [WINDOW_STRIDE] apart, blended over their overlap
     * and leaving out the [WINDOW_EDGE] frames at a window's inner edges, which see the least context (as
     * SanaLiteRtVideoRuntime.decodeWindows). A 25-frame clip is one window.
     */
    private fun decodeWindows(z: FloatArray, decodeWindow: (FloatArray) -> FloatArray): Array<FloatArray> {
        val latentFrame = LATENT_C * LATENT_H * LATENT_W
        val t = z.size / latentFrame
        check(t * latentFrame == z.size && t >= TILE_T && (t - TILE_T) % WINDOW_STRIDE == 0) { "cannot window $t latent frames" }
        if (t == TILE_T) return arrayOf(decodeWindow(z))
        val plane = 3 * 32 * LATENT_H * 32 * LATENT_W
        val windowFrames = 8 * (TILE_T - 1) + 1
        val overlap = windowFrames - 8 * WINDOW_STRIDE
        val frames = 8 * (t - 1) + 1
        val out = FloatArray(frames * plane)
        val weightSum = FloatArray(frames)
        val starts = (0..t - TILE_T step WINDOW_STRIDE).toList()
        for (s in starts) {
            val decoded = decodeWindow(z.copyOfRange(s * latentFrame, (s + TILE_T) * latentFrame))
            for (k in 0 until windowFrames) {
                var w = 1f
                if (s > starts.first()) w = minOf(w, windowRamp(k, overlap))
                if (s < starts.last()) w = minOf(w, windowRamp(windowFrames - 1 - k, overlap))
                if (w <= 0f) continue
                val f = 8 * s + k
                weightSum[f] += w
                for (i in 0 until plane) out[f * plane + i] += w * decoded[k * plane + i]
            }
        }
        for (f in 0 until frames) for (i in 0 until plane) out[f * plane + i] /= maxOf(weightSum[f], 1e-6f)
        return arrayOf(out)
    }

    private fun windowRamp(k: Int, overlap: Int): Float = when {
        k < WINDOW_EDGE -> 0f
        k >= overlap -> 1f
        else -> (k - WINDOW_EDGE + 1f) / (overlap - WINDOW_EDGE + 1f)
    }

    private fun edgeWeights(n: Int, low: Boolean, high: Boolean) = FloatArray(n) { 1f }.apply {
        for (k in 0 until TILE_RAMP) {
            val w = ((k - TILE_CUT + 1f) / (TILE_RAMP - TILE_CUT + 1f)).coerceIn(0f, 1f)
            if (low) this[k] = minOf(this[k], w)
            if (high) this[n - 1 - k] = minOf(this[n - 1 - k], w)
        }
    }

    // XNNPACK's packed weights go to a file it maps, so they are file pages rather than the app's anonymous memory:
    // packed in memory, they plus the T5 encoder stable-diffusion.cpp keeps went past the Pixel 11's 3 GiB limit.
    // (XNNPACK's forced-fp16 mode cannot use the weight cache: "invalid pack identifier".)
    private fun cpuOptions() = CompiledModel.Options(setOf(Accelerator.CPU)).apply {
        val cache = File(modelDir, "ltxv_vae_tile_cpu.xnnpack_cache")
        cpuOptions = CompiledModel.CpuOptions(minOf(4, Runtime.getRuntime().availableProcessors()), null, cache.path)
    }

    private fun execute(model: CompiledModel, signature: String, values: Array<FloatArray>): Array<FloatArray> {
        val inputs = values.indices.associate { i ->
            val name = "args_$i"
            name to model.createInputBuffer(name, signature).also { it.writeFloat(values[i]) }
        }
        val outputs = linkedMapOf<String, TensorBuffer>()
        for (i in 0 until MAX_OUTPUTS) {
            val name = "output_$i"
            outputs[name] = runCatching { model.createOutputBuffer(name, signature) }.getOrNull() ?: break
        }
        try {
            model.run(inputs, outputs, signature)
            return outputs.values.map { it.readFloat() }.toTypedArray()
        } finally {
            inputs.values.forEach(TensorBuffer::close)
            outputs.values.forEach(TensorBuffer::close)
        }
    }

    override fun close() {
        closed = true
        for (i in loaded.indices) {
            loaded[i]?.close()
            loaded[i] = null
        }
        environment.close()
    }

    companion object {
        private const val TAG = "LiteRtLtxChunks"
        const val CHUNKS = 4

        /** Chunk index stable-diffusion.cpp uses for the decoder (LTXV::kExternalVaeChunk). */
        const val VAE_CHUNK = 4

        /** Chunk index for the image encoder (LTXV::kExternalVaeEncoderChunk). */
        const val VAE_ENCODER_CHUNK = 5
        private const val MAX_OUTPUTS = 8


        // 512x320, 25 frames: the [T, C, H, W] latent, and the CPU tile decoder's latent tile (320x192, 25 frames).
        private const val LATENT_C = 128
        private const val LATENT_H = 10
        private const val LATENT_W = 16
        private const val TILE_T = 4
        private const val TILE_H = 6
        private const val TILE_W = 10
        private const val TILE_CUT = 16
        private const val TILE_RAMP = 64

        // Longer clips: decoder windows [WINDOW_STRIDE] latent frames apart; [WINDOW_EDGE] edge frames left out.
        private const val WINDOW_STRIDE = 2
        private const val WINDOW_EDGE = 2

        /**
         * Chunks kept loaded: Samsung's ~6 GiB per-app limit leaves room for one resident chunk plus the one loaded
         * for each step (the Tab S11 was killed with two resident), and so does a phone with under 11 GB of RAM next
         * to the T5 encoder and VAE; other phones keep all four.
         */
        fun residentChunks(context: Context): Int {
            if (android.os.Build.MANUFACTURER.equals("samsung", ignoreCase = true)) return 1
            val memory = android.app.ActivityManager.MemoryInfo()
            (context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(memory)
            return if (memory.totalMem < 11L * 1024 * 1024 * 1024) 1 else CHUNKS
        }
    }
}
