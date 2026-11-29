package com.llmhub.llmhub.videogen

import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.imagegen.LiteRtSdPipeline
import com.llmhub.llmhub.imagegen.OnDeviceFixtures
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runners.MethodSorters
import java.io.File
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Makes a real SANA-Video 2B clip (832x480, 17 frames) on the phone's NPU from the LiteRT builds
 * (android/tools/sana_litert): 20 DPM-Solver++ 2M steps with classifier-free guidance through chunks 0-3, the LTX-2 VAE
 * decoder (NPU build, else the CPU), then an MP4 through the app's [Mp4Writer], logged as base64 `VIDEO_B64` lines.
 *
 * pipeline/pipeline.json carries what the PC computed: the timesteps, sigmas and per-step update coefficients
 * (x' = cx*x + c0*D_i + c1*D_(i-1), D = x - sigma*v, checked against diffusers), the guidance scale, the VAE latent
 * mean/std and the Gemma-2 embeddings of the prompt and the empty negative prompt (the text encoder is not on the NPU).
 *
 * Test methods run in name order and share the download folder (device farms stop a test case after 15 idle minutes).
 * `-e base URL` (or `-e base64`): the pinned resolve/<commit>/2b/832x480x17 folder. `-e resident N` (default 2):
 * chunks kept loaded; the rest are loaded once per step (Samsung kills an app past ~6 GiB).
 */
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class SanaNpuVideoDeviceTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
    private val arguments = InstrumentationRegistry.getArguments()
    private val dir = File(context.filesDir, "models/sana_litert_video").apply { mkdirs() }

    @Test fun a_downloadChunks01() = download("chunk0", "chunk1")

    @Test fun b_downloadChunks23() = download("chunk2", "chunk3")

    @Test fun c_downloadVae() {
        val base = base()
        val vae = JSONObject(URL("$base/manifest.json").readText()).getJSONObject("parts").getJSONObject("vae")
        fetch(base, vae.getJSONObject("builds").optJSONObject(soc()) ?: vae.optJSONObject("tile")?.getJSONObject("source") ?: vae.getJSONObject("source"))
    }

    @Test fun d_generateVideo() {
        val base = base()
        val parts = JSONObject(URL("$base/manifest.json").readText()).getJSONObject("parts")
        val pipeline = JSONObject(URL("$base/pipeline/pipeline.json").readText())
        val soc = soc()
        log(JSONObject().put("step", "device").put("model", Build.MODEL).put("soc", soc).put("android", Build.VERSION.RELEASE))

        val sample = parts.getJSONObject("chunk0").getJSONObject("samples").getJSONArray("s0")
        // `-e noise KEY` starts from a pipeline.json noise entry (e.g. the official pipeline's seed) instead of sample s0.
        val noise = arguments.getString("noise")
        var latent = readFloats(fetch(base, if (noise != null) pipeline.getJSONObject(noise) else sample.getJSONObject(0)))
        val caption = readFloats(fetch(base, sample.getJSONObject(2)))
        val mask = readFloats(fetch(base, sample.getJSONObject(3)))
        val cosTable = readFloats(fetch(base, sample.getJSONObject(4)))
        val sinTable = readFloats(fetch(base, sample.getJSONObject(5)))
        val negCaption = readFloats(fetch(base, pipeline.getJSONObject("neg_caption")))
        val negMask = readFloats(fetch(base, pipeline.getJSONObject("neg_mask")))
        val norm = readFloats(fetch(base, pipeline.getJSONObject("vae_norm")))
        val timesteps = pipeline.getJSONArray("timesteps").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
        val sigmas = pipeline.getJSONArray("sigmas").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
        val coefficients = pipeline.getJSONArray("coefficients").let { a ->
            List(a.length()) { i -> a.getJSONArray(i).let { c -> DoubleArray(3) { c.getDouble(it) } } }
        }
        val cfg = pipeline.getDouble("cfg").toFloat()
        val (lf, lh, lw, channels) = pipeline.getJSONArray("latent").let { a -> List(4) { a.getInt(it) } }
        val tokens = lf * lh * lw

        val environment = environment()
        val started = SystemClock.elapsedRealtime()
        val stepMs = mutableListOf<Long>()
        try {
            val resident = arguments.getString("resident")?.toInt() ?: 2
            val files = (0..3).map { build(base, parts.getJSONObject("chunk$it"), soc) }
            val signatures = (0..3).map { parts.getJSONObject("chunk$it").getString("signature") }
            // Snapdragon builds (manifest "split": 2) return the [1, tokens, 2240] hidden state as consecutive token halves:
            // the Hexagon NPU kills its DSP process on one 10.5 MB output tensor.
            val splits = (0..3).map { parts.getJSONObject("chunk$it").getJSONObject("builds").optJSONObject(soc)?.optInt("split", 1) ?: 1 }
            fun joined(outputs: List<FloatArray>, k: Int): List<FloatArray> {
                if (k <= 1) return outputs
                val head = FloatArray(outputs.take(k).sumOf { it.size })
                var at = 0
                for (part in outputs.take(k)) { part.copyInto(head, at); at += part.size }
                return listOf(head) + outputs.drop(k)
            }
            fun load(i: Int): CompiledModel {
                val t0 = SystemClock.elapsedRealtime()
                return CompiledModel.create(files[i].path, CompiledModel.Options(setOf(Accelerator.NPU)), environment).also {
                    log(JSONObject().put("step", "load").put("part", "chunk$i").put("ms", SystemClock.elapsedRealtime() - t0).put("mem", memory()))
                }
            }
            val loaded = arrayOfNulls<CompiledModel>(4)
            for (i in 0 until minOf(resident, 4)) loaded[i] = load(i)
            /** Runs chunk [i] once per input list (the guided and unguided branch share one load). */
            fun chunk(i: Int, batches: List<List<FloatArray>>): List<List<FloatArray>> {
                val model = loaded[i] ?: load(i)
                try {
                    return batches.map { joined(run(model, signatures[i], it), splits[i]) }
                } finally {
                    if (loaded[i] == null) {
                        model.close()
                        log(JSONObject().put("step", "close").put("part", "chunk$i").put("mem", memory()))
                    }
                }
            }
            var previous: FloatArray? = null
            try {
                for (i in timesteps.indices) {
                    val t0 = SystemClock.elapsedRealtime()
                    val tFreq = timestepFreq(timesteps[i])
                    val first = chunk(0, listOf(
                        listOf(latent, tFreq, caption, mask, cosTable, sinTable),
                        listOf(latent, tFreq, negCaption, negMask, cosTable, sinTable),
                    ))
                    val masks = listOf(mask, negMask)
                    var h = first.map { it[0] }
                    for (c in 1..2) h = chunk(c, h.indices.map { b -> listOf(h[b], first[b][1], first[b][3], masks[b], cosTable, sinTable) }).map { it[0] }
                    val v = chunk(3, h.indices.map { b -> listOf(h[b], first[b][1], first[b][2], first[b][3], masks[b], cosTable, sinTable) }).map { it[0] }
                    val (cx, c0, c1) = coefficients[i].map { it.toFloat() }
                    val sigma = sigmas[i].toFloat()
                    val d = FloatArray(latent.size) { k -> latent[k] - sigma * (v[1][k] + cfg * (v[0][k] - v[1][k])) }
                    val prev = previous
                    latent = FloatArray(latent.size) { k -> cx * latent[k] + c0 * d[k] + (if (prev != null && c1 != 0f) c1 * prev[k] else 0f) }
                    previous = d
                    stepMs += SystemClock.elapsedRealtime() - t0
                    log(JSONObject().put("step", "denoise").put("i", i).put("t", timesteps[i]).put("ms", stepMs.last())
                        .put("nonFinite", v.sumOf { b -> b.count { !it.isFinite() } })
                        .put("latentAbsMean", latent.sumOf { kotlin.math.abs(it).toDouble() } / latent.size))
                }
            } finally {
                loaded.forEach { it?.close() }
            }
            for (i in 0..3) files[i].delete()

            // `-e split 1`: the decode runs as its own test case (e_decodeVideo) so each stays under the device farm's
            // 15-minute limit per case (the S25 Ultra's 20 NPU steps plus a tiled CPU decode do not fit in one).
            if (arguments.getString("split") == "1") {
                writeFloats(File(dir, "latent_${soc}.raw"), latent)
                File(dir, "steps_${soc}.json").writeText(JSONArray(stepMs).toString())
                log(JSONObject().put("step", "denoiseDone").put("denoiseMs", stepMs.sum()))
                return
            }
            decodeVideo(environment, base, parts, pipeline, soc, latent, norm, stepMs, started)
        } finally {
            environment.close()
        }
    }

    @Test fun e_decodeVideo() {
        assumeTrue("decode ran inside d_generateVideo", arguments.getString("split") == "1")
        val base = base()
        val parts = JSONObject(URL("$base/manifest.json").readText()).getJSONObject("parts")
        val pipeline = JSONObject(URL("$base/pipeline/pipeline.json").readText())
        val soc = soc()
        val latent = readFloats(File(dir, "latent_${soc}.raw"))
        val stepMs = JSONArray(File(dir, "steps_${soc}.json").readText()).let { a -> MutableList(a.length()) { a.getLong(it) } }
        val norm = readFloats(fetch(base, pipeline.getJSONObject("vae_norm")))
        val environment = environment()
        try {
            decodeVideo(environment, base, parts, pipeline, soc, latent, norm, stepMs, SystemClock.elapsedRealtime())
        } finally {
            environment.close()
        }
    }

    private fun decodeVideo(
        environment: Environment, base: String, parts: JSONObject, pipeline: JSONObject, soc: String,
        latent: FloatArray, norm: FloatArray, stepMs: List<Long>, started: Long,
    ) {
        val (lf, lh, lw, channels) = pipeline.getJSONArray("latent").let { a -> List(4) { a.getInt(it) } }
        val tokens = lf * lh * lw
        // [F*H*W, C] tokens -> [F, C, H, W] and undo the per-channel latent normalization.
        val z = FloatArray(tokens * channels)
        for (f in 0 until lf) for (y in 0 until lh) for (x in 0 until lw) for (c in 0 until channels) {
            z[((f * channels + c) * lh + y) * lw + x] = latent[((f * lh + y) * lw + x) * channels + c] * norm[channels + c] + norm[c]
        }
        val vaeSpec = parts.getJSONObject("vae")
        val vaeBuild = vaeSpec.getJSONObject("builds").optJSONObject(soc)
        // No NPU decoder for this chip: decode on the CPU in 4 overlapping latent tiles (manifest vae.tile), since the
        // full 832x480x17 CPU decode needs more memory than a phone app gets (the Pixel 11 was killed mid-decode).
        val tileSpec = vaeSpec.optJSONObject("tile")
        val tiled = vaeBuild == null && tileSpec != null
        val vaeTarget = if (vaeBuild != null) Accelerator.NPU else Accelerator.CPU
        val vaeFile = fetch(base, vaeBuild ?: (if (tiled) tileSpec!!.getJSONObject("source") else vaeSpec.getJSONObject("source")))
        log(JSONObject().put("step", "vaeLoad").put("accelerator", vaeTarget.toString()).put("tiled", tiled))
        val vae = CompiledModel.create(vaeFile.path, CompiledModel.Options(setOf(vaeTarget)), environment)
        val t0 = SystemClock.elapsedRealtime()
        val video = try {
            if (tiled) {
                decodeTiled(vae, vaeSpec.getString("signature"), z, lf, lh, lw, channels, tileSpec!!.getInt("height"), tileSpec.getInt("width"))
            } else {
                run(vae, vaeSpec.getString("signature"), listOf(z))[0]
            }
        } finally {
            vae.close()
        }
        val vaeMs = SystemClock.elapsedRealtime() - t0
        log(JSONObject().put("step", "vaeDone").put("ms", vaeMs).put("values", video.size).put("mem", memory()))

        val width = 32 * lw
        val height = 32 * lh
        val plane = width * height
        val frameCount = video.size / (3 * plane)
        val frames = List(frameCount) { f ->
            ByteArray(plane * 3) { k ->
                val value = video[(f * 3 + k % 3) * plane + k / 3].coerceIn(-1f, 1f)
                ((value + 1f) * 127.5f).roundToInt().toByte()
            }
        }
        log(JSONObject().put("step", "framesReady").put("frames", frameCount).put("mem", memory()))
        val mp4 = File(dir, "sana2b_npu_${soc}.mp4")
        Mp4Writer.write(frames, width, height, pipeline.getInt("fps"), mp4)
        log(JSONObject().put("step", "summary").put("soc", soc).put("frames", frameCount).put("stepMs", JSONArray(stepMs))
            .put("denoiseMs", stepMs.sum()).put("vaeMs", vaeMs).put("vaeOn", vaeTarget.toString())
            .put("totalMs", SystemClock.elapsedRealtime() - started).put("videoNonFinite", video.count { !it.isFinite() })
            .put("mp4Bytes", mp4.length()))
        logFile(mp4)
    }

    private fun writeFloats(file: File, values: FloatArray) {
        val buffer = java.nio.ByteBuffer.allocate(values.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        buffer.asFloatBuffer().put(values)
        file.writeBytes(buffer.array())
    }

    private fun download(vararg partNames: String) {
        val base = base()
        val parts = JSONObject(URL("$base/manifest.json").readText()).getJSONObject("parts")
        for (name in partNames) build(base, parts.getJSONObject(name), soc())
    }

    private fun build(base: String, spec: JSONObject, soc: String): File {
        val entry = spec.getJSONObject("builds").optJSONObject(soc)
        assumeTrue("No $soc build", entry != null)
        return fetch(base, entry!!)
    }

    private fun base(): String {
        val base = arguments.getString("base") ?: arguments.getString("base64")?.let {
            String(Base64.decode(it, Base64.URL_SAFE or Base64.NO_PADDING))
        }
        assumeTrue("Needs -e base URL (or -e base64)", base != null)
        return base!!
    }

    /** Sana's TimestepEmbedder input: cos then sin of t * 10000^(-i/128), [1, 256]. */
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

    private fun run(model: CompiledModel, signature: String, values: List<FloatArray>): List<FloatArray> {
        val inputs = values.indices.associate { i ->
            val name = "args_$i"
            val buffer = model.createInputBuffer(name, signature)
            buffer.writeFloat(values[i])
            name to buffer
        }
        val outputs = generateSequence(0) { it + 1 }
            .map { "output_$it" }
            .map { name -> runCatching { name to model.createOutputBuffer(name, signature) }.getOrNull() }
            .takeWhile { it != null }.filterNotNull().toMap()
        try {
            model.run(inputs, outputs, signature)
            return outputs.values.map { it.readFloat() }
        } finally {
            inputs.values.forEach(TensorBuffer::close)
            outputs.values.forEach(TensorBuffer::close)
        }
    }

    private fun fetch(base: String, entry: JSONObject): File {
        val path = entry.getString("path")
        val file = File(dir, path.replace('/', '_'))
        val started = SystemClock.elapsedRealtime()
        OnDeviceFixtures.download(file, "$base/$path", entry.getString("sha256"))
        log(JSONObject().put("step", "download").put("file", path).put("bytes", file.length()).put("ms", SystemClock.elapsedRealtime() - started))
        return file
    }

    private fun readFloats(file: File): FloatArray {
        val buffer = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    private fun logFile(file: File) {
        val bytes = file.readBytes()
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        val lines = Base64.encodeToString(bytes, Base64.NO_WRAP).chunked(900)
        Log.i(TAG, "VIDEO_BEGIN ${file.name} ${bytes.size} $sha ${lines.size}")
        lines.forEachIndexed { i, line ->
            Log.i(TAG, "VIDEO_B64 ${i + 1}/${lines.size} $line")
            if (i % 20 == 19) Thread.sleep(30)
        }
        Log.i(TAG, "VIDEO_END ${file.name}")
    }

    /** The SoC vendor's dispatch library folder (MediaTek, Tensor), or on Snapdragon the app's staged QAIRT folder. */
    private fun environment(): Environment {
        val libs = if (DeviceInfo.isSnapdragon()) qualcommDir() else LiteRtSdPipeline.vendorLibraryDir(context)
        return libs?.let {
            Environment.create(mapOf(Environment.Option.DispatchLibraryDir to it.path, Environment.Option.CompilerPluginLibraryDir to it.path))
        } ?: Environment.create(BuiltinNpuAcceleratorProvider(context))
    }

    private fun qualcommDir(): File? {
        val dispatch = File(context.applicationInfo.nativeLibraryDir, "libLiteRtDispatch_Qualcomm.so")
        if (!dispatch.isFile || context.assets.list(com.llmhub.llmhub.data.QairtRuntime.ASSET_DIR).isNullOrEmpty()) return null
        val dir = com.llmhub.llmhub.data.QairtRuntime.stage(context)
        if (File(dir, dispatch.name).length() != dispatch.length()) dispatch.copyTo(File(dir, dispatch.name), overwrite = true)
        return dir
    }

    private fun soc(): String {
        arguments.getString("soc")?.let { return it }
        val soc = Build.SOC_MODEL.uppercase().trim()
        Regex("""TENSOR\s*G(\d+)""").find(soc)?.let { return "TENSOR_G${it.groupValues[1]}" }
        Regex("""MT\d{4}""").find(soc)?.let { return it.value }
        return soc
    }

    /** RssAnon / RssFile / VmRSS from /proc/self/status in MiB (Samsung's ~6 GiB kill counts anonymous memory). */
    private fun memory(): JSONObject {
        val out = JSONObject()
        File("/proc/self/status").readLines().forEach { line ->
            val key = line.substringBefore(':')
            if (key == "RssAnon" || key == "RssFile" || key == "RssShmem" || key == "VmRSS") {
                out.put(key, line.substringAfter(':').trim().substringBefore(' ').toLong() / 1024)
            }
        }
        return out
    }

    /**
     * Decodes [F, C, lh, lw] latents in a 2x2 grid of [F, C, th, tw] tiles (the last row/column flush with the edge)
     * and blends the overlaps linearly in pixel space. Matches the full decode to ~0.8% on the PC.
     */
    private fun decodeTiled(vae: CompiledModel, signature: String, z: FloatArray, lf: Int, lh: Int, lw: Int, channels: Int, th: Int, tw: Int): FloatArray {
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
            val tile = FloatArray(lf * channels * th * tw)
            for (f in 0 until lf) for (ch in 0 until channels) for (y in 0 until th) for (x in 0 until tw) {
                tile[((f * channels + ch) * th + y) * tw + x] = z[((f * channels + ch) * lh + r + y) * lw + c + x]
            }
            val decoded = run(vae, signature, listOf(tile))[0]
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
            for (y in 0 until tileH) for (x in 0 until tileW) {
                val w = wy[y] * wx[x]
                val p = (r * 32 + y) * width + c * 32 + x
                weightSum[p] += w
                for (fc in 0 until frames * 3) out!![fc * width * height + p] += w * decoded[(fc * tileH + y) * tileW + x]
            }
            log(JSONObject().put("step", "vaeTile").put("row", r).put("col", c).put("mem", memory()))
        }
        val result = out!!
        for (fc in 0 until frames * 3) for (p in 0 until width * height) {
            result[fc * width * height + p] /= maxOf(weightSum[p], 1e-6f)
        }
        return result
    }

    private fun log(report: JSONObject) = Log.i(TAG, "PROBE $report")

    private companion object {
        const val TAG = "SanaNpuVideo"
    }
}
