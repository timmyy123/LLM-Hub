package com.llmhub.llmhub.videogen

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.imagegen.LiteRtSdPipeline
import com.llmhub.llmhub.inference.LlamaCppNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * SANA-Video 2B text-to-video ("sana_litert" models): the transformer in four LiteRT chunks AOT-compiled for this
 * SoC's NPU (tools/sana_litert), the LTX-2 VAE decoder on the NPU (or on the CPU in overlapping tiles where no NPU
 * decoder exists), and the prompt encoded by SANA's own Gemma-2 2B text encoder through llama.cpp.
 *
 * The sampler is diffusers' DPM-Solver++ 2M with flow prediction, flow shift 8 and 20 steps, whose per-step update
 * coefficients ship in pipeline.json (x' = cx*x + c0*D_i + c1*D_(i-1), D = x - sigma*v, checked against diffusers),
 * with classifier-free guidance (scale 6) against the empty prompt. The graphs are compiled for 832x480, 17 frames.
 */
internal class SanaLiteRtVideoRuntime(private val context: Context) : LtxVideoRuntime {
    private var environment: Environment? = null
    private var dir: File? = null
    private val loaded = arrayOfNulls<CompiledModel>(CHUNKS)
    private var resident = 1

    @Volatile
    private var cancelled = false

    private lateinit var pipeline: JSONObject
    private lateinit var negCaption: FloatArray
    private lateinit var negMask: FloatArray
    private lateinit var vaeNorm: FloatArray
    private lateinit var cosTable: FloatArray
    private lateinit var sinTable: FloatArray

    override suspend fun load(
        modelDir: File,
        model: LLMModel,
        backend: VideoGenBackend,
        onProgress: (VideoGenProgress) -> Unit
    ): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            onProgress(VideoGenProgress.LoadingModel(0f))
            val missing = REQUIRED.filterNot { File(modelDir, it).length() > 0 }.toMutableList()
            if (listOf("vae.tflite", "vae_window.tflite", "vae_tile.tflite").none { File(modelDir, it).length() > 0 }) missing += "vae.tflite"
            if (textEncoder(modelDir) == null) missing += "text encoder (.gguf)"
            check(missing.isEmpty()) { "SANA-Video model files are missing: ${missing.joinToString()}" }
            pipeline = JSONObject(File(modelDir, "pipeline.json").readText())
            negCaption = readFloats(File(modelDir, "neg_caption.raw"))
            negMask = readFloats(File(modelDir, "neg_mask.raw"))
            vaeNorm = readFloats(File(modelDir, "vae_norm.raw"))
            cosTable = readFloats(File(modelDir, "cos.raw"))
            sinTable = readFloats(File(modelDir, "sin.raw"))
            check(LlamaCppNative.nativeInit(context.applicationInfo.nativeLibraryDir, null) == 0) { "llama.cpp did not start" }
            val env = LiteRtSdPipeline.vendorLibraryDir(context)?.let { libs ->
                Environment.create(mapOf(Environment.Option.DispatchLibraryDir to libs.path, Environment.Option.CompilerPluginLibraryDir to libs.path))
            } ?: Environment.create(BuiltinNpuAcceleratorProvider(context))
            environment = env
            dir = modelDir
            resident = residentChunks(longClip = pipeline.optJSONArray("latent")?.optInt(0, 0)?.let { it > SHORT_LATENT_FRAMES } == true)
            try {
                for (i in 0 until resident) {
                    loaded[i] = loadChunk(i)
                    onProgress(VideoGenProgress.LoadingModel((i + 1f) / resident))
                }
            } catch (e: Throwable) {
                release()
                throw IllegalStateException("This phone's NPU could not load the SANA-Video model: ${e.message}", e)
            }
        }
    }

    override suspend fun generate(
        request: VideoGenRequest,
        outputDir: File,
        onProgress: (VideoGenProgress) -> Unit
    ): Result<VideoGenResult> = withContext(Dispatchers.IO) {
        runCatching {
            val modelDir = checkNotNull(dir) { "No video model loaded" }
            check(request.initImage == null) { "SANA-Video makes videos from text only" }
            cancelled = false
            val started = System.currentTimeMillis()
            // The previous clip's decode freed the chunks.
            for (i in 0 until resident) if (loaded[i] == null) loaded[i] = loadChunk(i)

            onProgress(VideoGenProgress.EncodingPrompt)
            val (caption, mask) = encodePrompt(modelDir, request.prompt)

            val timesteps = pipeline.getJSONArray("timesteps").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
            val sigmas = pipeline.getJSONArray("sigmas").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
            val coefficients = pipeline.getJSONArray("coefficients").let { a ->
                List(a.length()) { i -> a.getJSONArray(i).let { c -> FloatArray(3) { c.getDouble(it).toFloat() } } }
            }
            val cfg = pipeline.getDouble("cfg").toFloat()
            val (lf, lh, lw, channels) = pipeline.getJSONArray("latent").let { a -> List(4) { a.getInt(it) } }
            val tokens = lf * lh * lw
            val seed = if (request.seed >= 0) request.seed else kotlin.random.Random.nextLong(0, Int.MAX_VALUE.toLong())
            val random = java.util.Random(seed)
            var latent = FloatArray(tokens * channels) { random.nextGaussian().toFloat() }

            var previous: FloatArray? = null
            val masks = listOf(mask, negMask)
            for (i in timesteps.indices) {
                checkCancelled()
                onProgress(VideoGenProgress.Denoising(i, timesteps.size))
                val tFreq = timestepFreq(timesteps[i])
                val first = chunk(0, listOf(
                    listOf(latent, tFreq, caption, mask, cosTable, sinTable),
                    listOf(latent, tFreq, negCaption, negMask, cosTable, sinTable),
                ))
                var h = first.map { it[0] }
                for (c in 1..2) {
                    checkCancelled()
                    h = chunk(c, h.indices.map { b -> listOf(h[b], first[b][1], first[b][3], masks[b], cosTable, sinTable) }).map { it[0] }
                }
                checkCancelled()
                val v = chunk(3, h.indices.map { b -> listOf(h[b], first[b][1], first[b][2], first[b][3], masks[b], cosTable, sinTable) }).map { it[0] }
                val (cx, c0, c1) = coefficients[i]
                val sigma = sigmas[i].toFloat()
                val d = FloatArray(latent.size) { k -> latent[k] - sigma * (v[1][k] + cfg * (v[0][k] - v[1][k])) }
                val prev = previous
                latent = FloatArray(latent.size) { k -> cx * latent[k] + c0 * d[k] + (if (prev != null && c1 != 0f) c1 * prev[k] else 0f) }
                previous = d
            }
            onProgress(VideoGenProgress.Denoising(timesteps.size, timesteps.size))

            checkCancelled()
            onProgress(VideoGenProgress.DecodingFrames)
            // The NPU chunks are not needed for the decode; free them so the decoder has the memory.
            closeChunks()
            val frames = decode(modelDir, latent, lf, lh, lw, channels)
            val width = 32 * lw
            val height = 32 * lh
            onProgress(VideoGenProgress.WritingVideo)
            val fps = pipeline.optInt("fps", 16)
            val file = File(outputDir, "sana_${System.currentTimeMillis()}.mp4")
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

    /**
     * Gemma-2 hidden states of the lower-cased prompt (what SanaVideoPipeline.encode_prompt feeds the transformer),
     * padded to 300 tokens, with the cross-attention mask as an additive bias (0 for tokens, -10000 for padding).
     */
    private fun encodePrompt(modelDir: File, prompt: String): Pair<FloatArray, FloatArray> {
        val encoder = checkNotNull(textEncoder(modelDir)) { "SANA-Video text encoder is missing" }
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
        val hidden = LlamaCppNative.nativeTokenEmbeddings(encoder.absolutePath, prompt.lowercase().trim(), TEXT_TOKENS, threads)
            ?: error("Could not encode the prompt")
        val count = (hidden.size / TEXT_DIM).coerceAtMost(TEXT_TOKENS)
        val caption = FloatArray(TEXT_TOKENS * TEXT_DIM)
        hidden.copyInto(caption, 0, 0, count * TEXT_DIM)
        val mask = FloatArray(TEXT_TOKENS) { if (it < count) 0f else -10000f }
        return caption to mask
    }

    /** Decodes the final latent into RGB24 frames. */
    private fun decode(modelDir: File, latent: FloatArray, lf: Int, lh: Int, lw: Int, channels: Int): List<ByteArray> {
        // [F*H*W, C] tokens -> [F, C, H, W] and undo the per-channel latent normalization.
        val z = FloatArray(latent.size)
        for (f in 0 until lf) for (y in 0 until lh) for (x in 0 until lw) for (c in 0 until channels) {
            z[((f * channels + c) * lh + y) * lw + x] = latent[((f * lh + y) * lw + x) * channels + c] * vaeNorm[channels + c] + vaeNorm[c]
        }
        val plane = 32 * lh * 32 * lw
        val env = checkNotNull(environment)
        // A 17-frame NPU decoder for a longer clip: decode it in overlapping windows (the Dimensity 9300 APU fails
        // the one-shot 81-frame decode after ~20 s, and LiteRT then aborts the app instead of throwing).
        val windowDecoder = File(modelDir, "vae_window.tflite").takeIf { it.length() > 0 }
        if (windowDecoder != null && lf > TILE_F) {
            val vae = CompiledModel.create(windowDecoder.path, CompiledModel.Options(setOf(Accelerator.NPU)), env)
            try {
                return decodeWindows(z, lf, lh, lw, channels) { window -> run(vae, VAE_SIGNATURE, listOf(window))[0] }
            } finally {
                vae.close()
            }
        }
        val npuDecoder = File(modelDir, "vae.tflite").takeIf { it.length() > 0 }
        if (npuDecoder != null) {
            val vae = CompiledModel.create(npuDecoder.path, CompiledModel.Options(setOf(Accelerator.NPU)), env)
            val video = try {
                run(vae, VAE_SIGNATURE, listOf(z))[0]
            } finally {
                vae.close()
            }
            return List(video.size / (3 * plane)) { f -> toRgb(video, f * 3 * plane, plane, 1f) }
        }
        // No NPU decoder for this chip: a 2x2 grid of overlapping CPU tiles, since the full CPU decode needs more
        // memory than a phone app gets (the Pixel 11 was killed mid-decode). Matches the full decode within ~0.8%.
        // XNNPACK on the big cores, as the app's other CPU models run (more threads land on the little cores).
        val cpu = CompiledModel.Options(setOf(Accelerator.CPU)).apply {
            cpuOptions = CompiledModel.CpuOptions(minOf(4, Runtime.getRuntime().availableProcessors()), null, null)
        }
        val vae = CompiledModel.create(File(modelDir, "vae_tile.tflite").path, cpu, env)
        try {
            if (lf > TILE_F) return decodeWindows(z, lf, lh, lw, channels) { window -> decodeTiled(vae, window, TILE_F, lh, lw, channels, TILE_H, TILE_W) }
            val video = decodeTiled(vae, z, lf, lh, lw, channels, TILE_H, TILE_W)
            return List(video.size / (3 * plane)) { f -> toRgb(video, f * 3 * plane, plane, 1f) }
        } finally {
            vae.close()
        }
    }

    /** One [3, plane] float frame at [offset] (scaled by [scale]) as interleaved RGB24. */
    private fun toRgb(values: FloatArray, offset: Int, plane: Int, scale: Float): ByteArray = ByteArray(plane * 3) { k ->
        val value = (values[offset + (k % 3) * plane + k / 3] * scale).coerceIn(-1f, 1f)
        ((value + 1f) * 127.5f).roundToInt().toByte()
    }

    /**
     * Longer clips: the 17-frame decoders ([decodeWindow]: the CPU tile decoder, or a 17-frame NPU decoder) take
     * [TILE_F] latent frames, and one decode of all of them goes past the per-app memory limit (Pixel 11: 3 GiB,
     * killed at 81 frames). So decode overlapping windows of [TILE_F] latent frames, one latent frame apart, and
     * blend each window's 17 frames ([3, H, W] each, frame after frame) into the clip, leaving out the frames at a
     * window's inner edges, which see the least context. Within 2.4% of a full decode (worst frame 3.3%). Frames no
     * later window touches are turned into RGB24 right away, so only the overlap stays in floats: near the 3 GiB
     * limit the Pixel throttles the app to a third of its speed.
     */
    private fun decodeWindows(z: FloatArray, lf: Int, lh: Int, lw: Int, channels: Int, decodeWindow: (FloatArray) -> FloatArray): List<ByteArray> {
        val plane = 32 * lh * 32 * lw
        val latentFrame = channels * lh * lw
        val windowFrames = 8 * (TILE_F - 1) + 1
        val overlap = windowFrames - 8
        val starts = 0..lf - TILE_F
        val frames = arrayOfNulls<ByteArray>(8 * (lf - 1) + 1)
        val open = HashMap<Int, FloatArray>()
        val weightSum = FloatArray(frames.size)
        for (s in starts) {
            checkCancelled()
            val decoded = decodeWindow(z.copyOfRange(s * latentFrame, (s + TILE_F) * latentFrame))
            for (k in 0 until windowFrames) {
                var w = 1f
                if (s > starts.first) w = minOf(w, ramp(k, overlap))
                if (s < starts.last) w = minOf(w, ramp(windowFrames - 1 - k, overlap))
                if (w <= 0f) continue
                val f = 8 * s + k
                weightSum[f] += w
                val acc = open.getOrPut(f) { FloatArray(3 * plane) }
                val src = k * 3 * plane
                for (i in 0 until 3 * plane) acc[i] += w * decoded[src + i]
            }
            // The next window starts at frame 8 * (s + 1); everything before it is final.
            val done = if (s == starts.last) frames.size else 8 * (s + 1)
            for (f in open.keys.filter { it < done }.sorted()) {
                frames[f] = toRgb(open.remove(f)!!, 0, plane, 1f / maxOf(weightSum[f], 1e-6f))
            }
        }
        return frames.map { checkNotNull(it) }
    }

    /** Blend weight of a frame [k] frames in from a window edge that overlaps the neighbour by [overlap] frames. */
    private fun ramp(k: Int, overlap: Int): Float = when {
        k < WINDOW_EDGE -> 0f
        k >= overlap -> 1f
        else -> (k - WINDOW_EDGE + 1f) / (overlap - WINDOW_EDGE + 1f)
    }

    private fun decodeTiled(vae: CompiledModel, z: FloatArray, lf: Int, lh: Int, lw: Int, channels: Int, th: Int, tw: Int): FloatArray {
        val rows = listOf(0, lh - th)
        val cols = listOf(0, lw - tw)
        val width = 32 * lw
        val height = 32 * lh
        val tileW = 32 * tw
        val tileH = 32 * th
        val overlapY = (th - rows[1]) * 32
        val overlapX = (tw - cols[1]) * 32
        var out: FloatArray? = null
        val weightSum = FloatArray(width * height)
        var frames = 0
        for (r in rows) for (c in cols) {
            checkCancelled()
            val tile = FloatArray(lf * channels * th * tw)
            for (f in 0 until lf) for (ch in 0 until channels) for (y in 0 until th) for (x in 0 until tw) {
                tile[((f * channels + ch) * th + y) * tw + x] = z[((f * channels + ch) * lh + r + y) * lw + c + x]
            }
            val decoded = run(vae, VAE_SIGNATURE, listOf(tile))[0]
            if (out == null) {
                frames = decoded.size / (3 * tileW * tileH)
                out = FloatArray(frames * 3 * width * height)
            }
            val wy = FloatArray(tileH) { y ->
                when {
                    r == rows[1] && y < overlapY -> y / (overlapY - 1f)
                    r == rows[0] && y >= tileH - overlapY -> (tileH - 1 - y) / (overlapY - 1f)
                    else -> 1f
                }
            }
            val wx = FloatArray(tileW) { x ->
                when {
                    c == cols[1] && x < overlapX -> x / (overlapX - 1f)
                    c == cols[0] && x >= tileW - overlapX -> (tileW - 1 - x) / (overlapX - 1f)
                    else -> 1f
                }
            }
            val result = out!!
            for (y in 0 until tileH) for (x in 0 until tileW) {
                val w = wy[y] * wx[x]
                val p = (r * 32 + y) * width + c * 32 + x
                weightSum[p] += w
                for (fc in 0 until frames * 3) result[fc * width * height + p] += w * decoded[(fc * tileH + y) * tileW + x]
            }
        }
        val result = out!!
        for (fc in 0 until frames * 3) for (p in 0 until width * height) {
            result[fc * width * height + p] /= maxOf(weightSum[p], 1e-6f)
        }
        return result
    }

    /** Runs chunk [i] once per input list (the guided and unguided branch share one load). */
    private fun chunk(i: Int, batches: List<List<FloatArray>>): List<List<FloatArray>> {
        val model = loaded[i] ?: loadChunk(i)
        try {
            return batches.map { run(model, "sana2b_chunk$i", it) }
        } finally {
            if (loaded[i] !== model) model.close()
        }
    }

    private fun loadChunk(i: Int): CompiledModel {
        val started = SystemClock.elapsedRealtime()
        return CompiledModel.create(File(checkNotNull(dir), "chunk$i.tflite").path, CompiledModel.Options(setOf(Accelerator.NPU)), checkNotNull(environment))
            .also { Log.i(TAG, "Loaded SANA chunk$i on the NPU in ${SystemClock.elapsedRealtime() - started} ms") }
    }

    private fun run(model: CompiledModel, signature: String, values: List<FloatArray>): List<FloatArray> {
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
            return outputs.values.map { it.readFloat() }
        } finally {
            inputs.values.forEach(TensorBuffer::close)
            outputs.values.forEach(TensorBuffer::close)
        }
    }

    private fun checkCancelled() {
        if (cancelled) throw java.util.concurrent.CancellationException("Video generation cancelled")
    }

    override fun cancel() {
        cancelled = true
    }

    private fun closeChunks() {
        for (i in loaded.indices) {
            loaded[i]?.close()
            loaded[i] = null
        }
    }

    override fun release() {
        cancelled = true
        closeChunks()
        environment?.close()
        environment = null
        dir = null
    }

    /**
     * Chunks kept loaded between steps. Samsung kills an app past ~6 GiB of anonymous memory whatever is free: two
     * resident ~1 GB chunks plus the one loaded per step stayed under it on the Tab S11; phones under 11 GB of RAM
     * keep one; others keep all four. A 5-second clip needs about five times the NPU working memory per chunk, and
     * Samsung tablets were killed with two resident, so there each chunk is loaded only while it runs.
     */
    private fun residentChunks(longClip: Boolean): Int {
        if (android.os.Build.MANUFACTURER.equals("samsung", ignoreCase = true)) return if (longClip) 0 else 2
        val memory = android.app.ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(memory)
        return if (memory.totalMem < 11L * 1024 * 1024 * 1024) 1 else CHUNKS
    }

    private fun textEncoder(modelDir: File): File? = modelDir.listFiles()?.firstOrNull { it.name.endsWith(".gguf") && it.length() > 0 }

    private fun timestepFreq(t: Double): FloatArray {
        val half = 128
        val row = FloatArray(2 * half)
        for (j in 0 until half) {
            val arg = t * exp(-ln(10000.0) * j / half)
            row[j] = cos(arg).toFloat()
            row[half + j] = sin(arg).toFloat()
        }
        return row
    }

    private fun readFloats(file: File): FloatArray {
        val buffer = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    companion object {
        private const val TAG = "SanaLiteRtVideo"
        private const val CHUNKS = 4

        // Latent frames of the 1-second (17-frame) clip; longer shapes are "long clips" for chunk residency.
        private const val SHORT_LATENT_FRAMES = 3
        private const val MAX_OUTPUTS = 8
        private const val TEXT_TOKENS = 300
        private const val TEXT_DIM = 2304
        private const val TILE_H = 9
        private const val TILE_W = 15

        // Latent frames the CPU tile decoder takes (vae_tile.tflite, 17 video frames), and window-edge frames left
        // out of the blend in decodeWindows.
        private const val TILE_F = 3
        private const val WINDOW_EDGE = 2
        private const val VAE_SIGNATURE = "decode"
        private val REQUIRED = listOf(
            "chunk0.tflite", "chunk1.tflite", "chunk2.tflite", "chunk3.tflite",
            "pipeline.json", "neg_caption.raw", "neg_mask.raw", "vae_norm.raw", "cos.raw", "sin.raw"
        )
    }
}
