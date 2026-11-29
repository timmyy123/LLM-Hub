package com.llmhub.llmhub.videogen

import android.content.Context
import android.os.Build
import android.os.SystemClock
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
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Physical-device probe of the video models' LiteRT NPU builds (android/tools/ltxv_litert, android/tools/sana_litert):
 * LTX-Video and SANA-Video transformer chunks and their VAE decoders, on Snapdragon, MediaTek and Google Tensor.
 *
 * For each part in manifest order it downloads this chip's AOT-compiled build and the part's inputs for two samples,
 * runs them on the NPU twice (cold, warm), then runs the uncompiled fp16 model on this phone's CPU with the same inputs
 * and reports how far the NPU output is from it. One `PROBE {...}` logcat line per step.
 *
 * An input is either a file (`path` + `sha256`, float32 little-endian) or `{"from": "<part>", "output": N}`: output N of
 * an earlier part's NPU run for the same sample, so chunks are chained the way a denoising step runs them.
 *
 * `-e base URL` (a pinned Hugging Face resolve/<commit>/<shape> folder holding manifest.json), or `-e base64` with the
 * same URL as unpadded URL-safe base64, is required.
 * `-e parts chunk1,vae` limits the parts, `-e reference 0` skips the CPU runs, `-e soc TENSOR_G6` overrides the chip,
 * `-e synthetic 1` feeds seeded random values to inputs from parts that did not run (a late chunk on its own).
 */
class VideoLiteRtNpuProbeDeviceTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
    private val arguments = InstrumentationRegistry.getArguments()
    private val dir = File(context.filesDir, "models/ltxv_litert_probe").apply { mkdirs() }

    @Test fun partsRunOnTheNpuAndMatchTheCpu() {
        // BrowserStack only accepts [a-zA-Z0-9._-@,/] in arguments, so it passes the URL as unpadded URL-safe base64.
        val base = arguments.getString("base") ?: arguments.getString("base64")?.let {
            String(android.util.Base64.decode(it, android.util.Base64.URL_SAFE or android.util.Base64.NO_PADDING))
        }
        assumeTrue("Needs -e base URL (or -e base64)", base != null)
        val soc = arguments.getString("soc") ?: socTag()
        log(JSONObject().put("step", "device").put("model", Build.MODEL).put("soc", Build.SOC_MODEL).put("tag", soc)
            .put("android", Build.VERSION.RELEASE).put("ramGB", ramGb()))
        val manifest = JSONObject(URL("$base/manifest.json").readText())
        val parts = manifest.getJSONObject("parts")
        val wanted = arguments.getString("parts")?.split(",") ?: parts.keys().asSequence().toList()
        val reference = arguments.getString("reference") != "0"
        val failures = mutableListOf<String>()
        val warmMs = linkedMapOf<String, Long>()
        outputs.clear()

        val environment = environment()
        log(JSONObject().put("step", "environment").put("accelerators", environment.getAvailableAccelerators().toString()))
        try {
            for (part in wanted) {
                val spec = parts.getJSONObject(part)
                // A part with no NPU build for this chip (Tensor's compiler cannot fit the full-size VAE decoder) runs
                // its uncompiled model on the GPU instead, unless -e gpu 0.
                val build = spec.getJSONObject("builds").optJSONObject(soc)
                val gpu = build == null && arguments.getString("gpu") != "0"
                if (build == null && !gpu) {
                    log(JSONObject().put("step", "skip").put("part", part).put("reason", "no build for $soc"))
                    failures += "$part: no build"
                    continue
                }
                if (gpu) log(JSONObject().put("step", "gpu").put("part", part).put("reason", "no NPU build for $soc"))
                runCatching { probePart(base!!, part, spec, build ?: spec.getJSONObject("source"), environment, reference, warmMs, gpu) }
                    .onFailure {
                        log(JSONObject().put("step", "error").put("part", part).put("error", it.toString().take(600)))
                        failures += "$part: $it"
                    }
                    .onSuccess { failures += it }
            }
        } finally {
            environment.close()
        }
        val chunkMs = warmMs.filterKeys { it.startsWith("chunk") }
        val chunkCount = parts.keys().asSequence().count { it.startsWith("chunk") }
        log(JSONObject().put("step", "summary").put("soc", soc).put("warmMs", JSONObject(warmMs as Map<*, *>))
            .put("denoiseStepMs", if (chunkMs.size == chunkCount) chunkMs.values.sum() else null)
            .put("failures", JSONArray(failures)))
        assertTrue("Failures: $failures", failures.isEmpty())
    }

    /**
     * Returns the part's problems (empty when it ran on the NPU, or the GPU with [gpu], gave finite outputs and
     * followed its inputs).
     */
    private fun probePart(
        base: String, part: String, spec: JSONObject, build: JSONObject, environment: Environment,
        reference: Boolean, warmMs: MutableMap<String, Long>, gpu: Boolean = false
    ): List<String> {
        val target = if (gpu) Accelerator.GPU else Accelerator.NPU
        val label = if (gpu) "gpu" else "npu"
        val problems = mutableListOf<String>()
        val signature = spec.getString("signature")
        val samples = spec.getJSONObject("samples")
        // -e synthetic 1: an input from a part that did not run in this session gets seeded Gaussian values instead
        // (filled in once the model says its size), so a late chunk can be checked on its own: the NPU and the CPU
        // reference see the same values. Device farms time out downloading every earlier chunk.
        val synthetic = arguments.getString("synthetic") == "1"
        val pending = samples.keys().asSequence().toList().associateWith { sample ->
            val entries = samples.getJSONArray(sample)
            (0 until entries.length()).map { i ->
                val entry = entries.getJSONObject(i)
                if (entry.has("from")) {
                    outputs[entry.getString("from")]?.get(sample)?.getOrNull(entry.getInt("output"))
                        ?: if (synthetic) null
                        else error("$part/$sample input $i needs ${entry.getString("from")} output ${entry.getInt("output")}, which did not run")
                } else readFloats(fetch(base, entry))
            }
        }

        val compiled = fetch(base, build)
        var started = SystemClock.elapsedRealtime()
        var accelerators = setOf(target)
        val npu = runCatching { CompiledModel.create(compiled.path, CompiledModel.Options(accelerators), environment) }
            .recoverCatching { first ->
                log(JSONObject().put("step", "load").put("part", part).put("accelerators", "$target").put("error", first.toString().take(400)))
                accelerators = setOf(target, Accelerator.CPU)
                started = SystemClock.elapsedRealtime()
                CompiledModel.create(compiled.path, CompiledModel.Options(accelerators), environment)
            }.getOrThrow()
        log(JSONObject().put("step", "load").put("part", part).put("accelerators", accelerators.toString())
            .put("ms", SystemClock.elapsedRealtime() - started).put("bytes", compiled.length()))
        if (Accelerator.CPU in accelerators) problems += "$part: needs CPU fallback"
        val inputs = pending.mapValues { (sample, values) ->
            values.mapIndexed { i, value ->
                value ?: run {
                    val elements = npu.getInputTensorType("args_$i", signature).layout!!.dimensions.fold(1, Int::times)
                    val random = java.util.Random(31L * part.hashCode() + 7L * sample.hashCode() + i)
                    log(JSONObject().put("step", "synthetic").put("part", part).put("sample", sample).put("input", i)
                        .put("elements", elements))
                    FloatArray(elements) { random.nextGaussian().toFloat() }
                }
            }
        }

        val npuOut = linkedMapOf<String, List<FloatArray>>()
        try {
            for ((sample, values) in inputs) {
                val runs = if (npuOut.isEmpty()) 2 else 1 // cold + warm on the first sample
                repeat(runs) { run ->
                    val (outputs, ms) = run(npu, signature, values)
                    npuOut[sample] = outputs
                    if (run == runs - 1) warmMs[part] = ms
                    log(JSONObject().put("step", label).put("part", part).put("sample", sample).put("run", run).put("ms", ms)
                        .put("outputs", JSONArray(outputs.map(::summary))))
                }
            }
        } finally {
            npu.close()
        }
        if (!gpu) compiled.delete() // on the GPU it is the uncompiled source, which the CPU reference reuses
        outputs[part] = npuOut
        if (npuOut.values.flatten().any { values -> values.any { !it.isFinite() } }) problems += "$part: non-finite output"
        val first = npuOut.values.first()
        if (npuOut.size > 1 && npuOut.values.drop(1).all { other -> other.indices.all { first[it].contentEquals(other[it]) } }) {
            problems += "$part: output ignores input"
        }

        if (reference) {
            val source = fetch(base, spec.getJSONObject("source"))
            started = SystemClock.elapsedRealtime()
            val cpu = CompiledModel.create(source.path, CompiledModel.Options(setOf(Accelerator.CPU)), environment)
            log(JSONObject().put("step", "cpuLoad").put("part", part).put("ms", SystemClock.elapsedRealtime() - started))
            try {
                for ((sample, values) in inputs) {
                    val (outputs, ms) = run(cpu, signature, values)
                    val errors = outputs.indices.map { compare(npuOut.getValue(sample)[it], outputs[it]) }
                    log(JSONObject().put("step", "compare").put("part", part).put("sample", sample).put("cpuMs", ms)
                        .put("errors", JSONArray(errors)))
                    if (errors.any { it.getDouble("relErr") > MAX_REL_ERR }) problems += "$part/$sample: NPU differs from CPU"
                }
            } finally {
                cpu.close()
            }
            source.delete()
        }
        log(JSONObject().put("step", "verdict").put("part", part).put("problems", JSONArray(problems)))
        return problems
    }

    /** Runs one signature with inputs args_0..N and returns every output plus the wall time of the run. */
    private fun run(model: CompiledModel, signature: String, values: List<FloatArray>): Pair<List<FloatArray>, Long> {
        val inputs = values.indices.associate { i ->
            val name = "args_$i"
            val type = model.getInputTensorType(name, signature)
            val elements = type.layout!!.dimensions.fold(1, Int::times)
            check(elements == values[i].size) { "$signature $name expects $elements values, fixture has ${values[i].size}" }
            val buffer = model.createInputBuffer(name, signature)
            try {
                buffer.writeFloat(values[i])
            } catch (e: Exception) {
                // Report the tensor's real type and LiteRT's whole message (builds can change I/O types).
                log(JSONObject().put("step", "writeError").put("signature", signature).put("input", name)
                    .put("type", type.toString()).put("error", generateSequence<Throwable>(e) { it.cause }.joinToString(" <- ") { "$it" }))
                buffer.close()
                throw e
            }
            name to buffer
        }
        val outputs = generateSequence(0) { it + 1 }
            .map { "output_$it" }
            .map { name -> runCatching { name to model.createOutputBuffer(name, signature) }.getOrNull() }
            .takeWhile { it != null }.filterNotNull().toMap()
        try {
            val started = SystemClock.elapsedRealtime()
            model.run(inputs, outputs, signature)
            val values = outputs.values.map { it.readFloat() } // the GPU runs asynchronously; reading waits for it
            return values to SystemClock.elapsedRealtime() - started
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

    private fun compare(npu: FloatArray, cpu: FloatArray): JSONObject {
        var diff = 0.0
        var norm = 0.0
        var dot = 0.0
        var npuNorm = 0.0
        var maxAbs = 0.0
        var nonFinite = 0
        for (i in cpu.indices) {
            if (!npu[i].isFinite()) { nonFinite++; continue }
            val d = (npu[i] - cpu[i]).toDouble()
            diff += d * d
            norm += cpu[i].toDouble() * cpu[i]
            npuNorm += npu[i].toDouble() * npu[i]
            dot += npu[i].toDouble() * cpu[i]
            maxAbs = maxOf(maxAbs, abs(d))
        }
        // NaN/Inf NPU values are counted, not compared (JSON cannot hold them); any of them fails the part.
        val relErr = if (nonFinite > 0) Double.MAX_VALUE else sqrt(diff / norm.coerceAtLeast(1e-30))
        return JSONObject().put("relErr", relErr).put("nonFinite", nonFinite)
            .put("cosine", dot / sqrt(norm * npuNorm).coerceAtLeast(1e-30)).put("maxAbs", maxAbs)
    }

    private fun summary(values: FloatArray): JSONObject {
        var bad = 0
        var absolute = 0.0
        var min = Float.MAX_VALUE
        var max = -Float.MAX_VALUE
        for (value in values) {
            if (!value.isFinite()) { bad++; continue }
            absolute += abs(value)
            if (value < min) min = value
            if (value > max) max = value
        }
        return JSONObject().put("n", values.size).put("nonFinite", bad).put("min", min.toDouble()).put("max", max.toDouble())
            .put("absMean", absolute / values.size)
    }

    /**
     * The SoC vendor's dispatch library and compiler plugin in their own folder, as the app's LiteRT pipelines load
     * them; on Snapdragon the app's staged QAIRT folder with the Qualcomm dispatch library (as ParakeetNpuEngine does).
     */
    private fun environment(): Environment {
        val libs = if (DeviceInfo.isSnapdragon()) qualcommDir() else LiteRtSdPipeline.vendorLibraryDir(context)
        log(JSONObject().put("step", "libraries").put("dir", libs?.path).put("files", JSONArray(libs?.list()?.sorted().orEmpty())))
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

    /** TENSOR_G6, MT6991, SM8550, ...: the folder names the conversion tools use. */
    private fun socTag(): String {
        val soc = Build.SOC_MODEL.uppercase().trim()
        Regex("""TENSOR\s*G(\d+)""").find(soc)?.let { return "TENSOR_G${it.groupValues[1]}" }
        Regex("""MT\d{4}""").find(soc)?.let { return it.value }
        return soc
    }

    private fun ramGb(): Double {
        val info = android.app.ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(info)
        return info.totalMem / 1e9
    }

    private fun log(report: JSONObject) = Log.i(TAG, "PROBE $report")

    /** NPU outputs per part and sample, for later parts' `from` inputs. */
    private val outputs = linkedMapOf<String, Map<String, List<FloatArray>>>()

    private companion object {
        const val TAG = "VideoLiteRtProbe"
        /** fp16 NPU vs fp32 CPU; the QNN builds measured ~3% per chunk. */
        const val MAX_REL_ERR = 0.10
    }
}
