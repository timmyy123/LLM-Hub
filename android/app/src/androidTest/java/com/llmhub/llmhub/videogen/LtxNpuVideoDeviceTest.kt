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
 * Makes a real LTX-Video clip on the phone's NPU from the LiteRT builds (android/tools/ltxv_litert): the 8 distilled
 * denoising steps through chunks 0-3, then the VAE decoder, then an MP4 through the app's [Mp4Writer].
 *
 * The prompt is the probe's precomputed T5 embedding (the golden retriever prompt in pipeline.json; T5 is not on the
 * NPU) and the starting noise is the probe's chunk0 sample s0, so the clip can be compared with the PC reference run.
 * Device farms cannot copy files off the phone, so the MP4 is logged as base64 `VIDEO_B64 i/n ...` lines.
 *
 * The test methods run in name order and share the download folder: device farms stop a test case after 15 idle
 * minutes, and the five ~1 GB builds take longer than that to download together.
 *
 * `-e base URL` (or `-e base64`): the pinned resolve/<commit>/512x320x25 folder. `-e soc` overrides the chip tag.
 */
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class LtxNpuVideoDeviceTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
    private val arguments = InstrumentationRegistry.getArguments()
    private val dir = File(context.filesDir, "models/ltxv_litert_video").apply { mkdirs() }

    @Test fun a_downloadChunks01() = download("chunk0", "chunk1")

    @Test fun b_downloadChunks23() = download("chunk2", "chunk3")

    @Test fun c_generateVideo() {
        val base = base()
        val manifest = JSONObject(URL("$base/manifest.json").readText())
        val pipeline = JSONObject(URL("$base/pipeline/pipeline.json").readText())
        val parts = manifest.getJSONObject("parts")
        val soc = soc()
        log(JSONObject().put("step", "device").put("model", Build.MODEL).put("soc", soc).put("android", Build.VERSION.RELEASE))

        val sample = parts.getJSONObject("chunk0").getJSONObject("samples").getJSONArray("s0")
        var latent = readFloats(fetch(base, sample.getJSONObject(0)))
        val caption = readFloats(fetch(base, sample.getJSONObject(2)))
        val mask = readFloats(fetch(base, sample.getJSONObject(3)))
        val cosTable = readFloats(fetch(base, sample.getJSONObject(4)))
        val sinTable = readFloats(fetch(base, sample.getJSONObject(5)))
        val norm = readFloats(fetch(base, pipeline.getJSONObject("vae_norm")))
        val sigmas = pipeline.getJSONArray("sigmas").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
        val (lt, lh, lw, channels) = pipeline.getJSONArray("latent").let { a -> List(4) { a.getInt(it) } }
        val tokens = lt * lh * lw

        val environment = environment()
        val started = SystemClock.elapsedRealtime()
        val stepMs = mutableListOf<Long>()
        try {
            // Samsung kills an app past ~6 GiB whatever is free, and four ~1 GB NPU chunks pass it: the first
            // `-e resident` chunks (default 3) stay loaded, the rest are loaded for each step and closed again.
            val resident = arguments.getString("resident")?.toInt() ?: 3
            val files = (0..3).map { build(base, parts.getJSONObject("chunk$it"), soc) }
            val signatures = (0..3).map { parts.getJSONObject("chunk$it").getString("signature") }
            fun load(i: Int): CompiledModel {
                val t0 = SystemClock.elapsedRealtime()
                return CompiledModel.create(files[i].path, CompiledModel.Options(setOf(Accelerator.NPU)), environment).also {
                    log(JSONObject().put("step", "load").put("part", "chunk$i").put("ms", SystemClock.elapsedRealtime() - t0).put("mem", memory()))
                }
            }
            val loaded = arrayOfNulls<CompiledModel>(4)
            for (i in 0 until minOf(resident, 4)) loaded[i] = load(i)
            fun chunk(i: Int, values: List<FloatArray>): List<FloatArray> {
                val model = loaded[i] ?: load(i)
                try {
                    return run(model, signatures[i], values)
                } finally {
                    if (loaded[i] == null) {
                        model.close()
                        log(JSONObject().put("step", "close").put("part", "chunk$i").put("mem", memory()))
                    }
                }
            }
            try {
                for (i in 0 until sigmas.size - 1) {
                    val t0 = SystemClock.elapsedRealtime()
                    val tFreq = timestepFreq(sigmas[i], tokens)
                    val (h0, tmod, emb, ctx) = chunk(0, listOf(latent, tFreq, caption, mask, cosTable, sinTable))
                    var h = h0
                    for (c in 1..2) h = chunk(c, listOf(h, tmod, ctx, mask, cosTable, sinTable))[0]
                    val v = chunk(3, listOf(h, tmod, emb, ctx, mask, cosTable, sinTable))[0]
                    val dt = (sigmas[i + 1] - sigmas[i]).toFloat()
                    latent = FloatArray(latent.size) { latent[it] + dt * v[it] }
                    stepMs += SystemClock.elapsedRealtime() - t0
                    log(JSONObject().put("step", "denoise").put("i", i).put("ms", stepMs.last())
                        .put("nonFinite", v.count { !it.isFinite() }).put("latentAbsMean", latent.sumOf { kotlin.math.abs(it).toDouble() } / latent.size))
                }
            } finally {
                loaded.forEach { it?.close() }
            }
            for (i in 0..3) dir.listFiles { f -> f.name.endsWith("ltxv_chunk$i.tflite") }?.forEach(File::delete)

            // [T*H*W, C] tokens -> [T, C, H, W], undo the per-channel latent normalization, add the decode noise.
            val random = java.util.Random(0)
            val noise = pipeline.getDouble("vae_noise").toFloat()
            val z = FloatArray(tokens * channels)
            for (t in 0 until lt) for (y in 0 until lh) for (x in 0 until lw) for (c in 0 until channels) {
                val value = latent[((t * lh + y) * lw + x) * channels + c] * norm[channels + c] + norm[c]
                z[((t * channels + c) * lh + y) * lw + x] = value * (1 - noise) + random.nextGaussian().toFloat() * noise
            }
            // Google Tensor's compiler cannot fit the full-size decoder: there the uncompiled one runs on the CPU
            // (the Pixel 11's GPU delegate crashed the process on it), or on `-e vae gpu`.
            val vaeSpec = parts.getJSONObject("vae")
            val vaeBuild = vaeSpec.getJSONObject("builds").optJSONObject(soc)
            val vaeTarget = when {
                vaeBuild != null -> Accelerator.NPU
                arguments.getString("vae") == "gpu" -> Accelerator.GPU
                else -> Accelerator.CPU
            }
            val vaeFile = fetch(base, vaeBuild ?: vaeSpec.getJSONObject("source"))
            log(JSONObject().put("step", "vaeLoad").put("accelerator", vaeTarget.toString()))
            val vae = CompiledModel.create(vaeFile.path, CompiledModel.Options(setOf(vaeTarget)), environment)
            val t0 = SystemClock.elapsedRealtime()
            val video = try {
                run(vae, vaeSpec.getString("signature"), listOf(z, floatArrayOf(pipeline.getDouble("vae_timestep").toFloat())))[0]
            } finally {
                vae.close()
            }
            val vaeMs = SystemClock.elapsedRealtime() - t0

            // [F, 3, H, W] in [-1, 1] -> packed RGB frames -> MP4.
            val width = 32 * lw
            val height = 32 * lh
            val plane = width * height
            val frameCount = video.size / (3 * plane)
            val frames = List(frameCount) { f ->
                ByteArray(plane * 3) { k ->
                    val pixel = k / 3
                    val v = video[(f * 3 + k % 3) * plane + pixel].coerceIn(-1f, 1f)
                    ((v + 1f) * 127.5f).roundToInt().toByte()
                }
            }
            val mp4 = File(dir, "ltx_npu_${soc}.mp4")
            Mp4Writer.write(frames, width, height, pipeline.getInt("fps"), mp4)
            log(JSONObject().put("step", "summary").put("soc", soc).put("frames", frameCount).put("stepMs", JSONArray(stepMs))
                .put("denoiseMs", stepMs.sum()).put("vaeMs", vaeMs).put("vaeOn", vaeTarget.toString()).put("totalMs", SystemClock.elapsedRealtime() - started)
                .put("videoNonFinite", video.count { !it.isFinite() }).put("mp4Bytes", mp4.length()))
            logFile(mp4)
        } finally {
            environment.close()
        }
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

    /** diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0) of sigma*1000, one row per token. */
    private fun timestepFreq(sigma: Double, tokens: Int): FloatArray {
        val half = 128
        val row = FloatArray(2 * half)
        for (j in 0 until half) {
            val arg = sigma * 1000.0 * exp(-ln(10000.0) * j / half)
            row[j] = cos(arg).toFloat()
            row[half + j] = sin(arg).toFloat()
        }
        return FloatArray(tokens * row.size) { row[it % row.size] }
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

    /** The file as numbered base64 lines (logcat drops lines it gets too fast, so they are paced). */
    private fun logFile(file: File) {
        val bytes = file.readBytes()
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        val text = Base64.encodeToString(bytes, Base64.NO_WRAP)
        val lines = text.chunked(LINE)
        Log.i(TAG, "VIDEO_BEGIN ${file.name} ${bytes.size} $sha ${lines.size}")
        lines.forEachIndexed { i, line ->
            Log.i(TAG, "VIDEO_B64 ${i + 1}/${lines.size} $line")
            if (i % 20 == 19) Thread.sleep(30)
        }
        Log.i(TAG, "VIDEO_END ${file.name}")
    }

    private fun environment(): Environment {
        val libs = LiteRtSdPipeline.vendorLibraryDir(context)
        return libs?.let {
            Environment.create(mapOf(Environment.Option.DispatchLibraryDir to it.path, Environment.Option.CompilerPluginLibraryDir to it.path))
        } ?: Environment.create(BuiltinNpuAcceleratorProvider(context))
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

    private fun log(report: JSONObject) = Log.i(TAG, "PROBE $report")

    private companion object {
        const val TAG = "LtxNpuVideo"
        const val LINE = 900
    }
}
