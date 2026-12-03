package com.llmhub.llmhub.imagegen

import android.os.Build
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.Random
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Opt-in: runs each part of the app's downloaded SD 1.5 NPU build (text encoder, UNet, decoder) on the NPU and the
 * matching uncompiled model on the CPU with the same inputs, and logs both outputs' statistics and their largest
 * difference (tag SdParts), to find a part that computes wrong values without failing.
 *
 * Uses the app's downloaded SD 1.5 NPU build, or downloads this chip's build when the app has none (device farms). The
 * uncompiled reference models are downloaded into the test's cache folder; everything downloaded is deleted afterwards.
 */
class SdLiteRtPartsDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun npuPartsMatchCpu() = runParts(setOf("clip", "diffusion", "decoder"))

    /** The decoder alone (a crash in one part ends the instrumentation process). */
    @Test fun npuDecoderMatchesCpu() = runParts(setOf("decoder"))

    /** The text encoder alone. */
    @Test fun npuClipMatchesCpu() = runParts(setOf("clip"))

    private fun runParts(parts: Set<String>) {
        val sourceDir = File(context.cacheDir, "sd_parts_source").apply { mkdirs() }
        val buildDir = File(context.cacheDir, "sd_parts_build")
        // The app's downloaded build when there is one; otherwise (a device farm phone) this chip's build from the repo.
        val modelDir = File(context.filesDir, "sd_models").listFiles()
            ?.firstOrNull { it.name.startsWith("Stable_Diffusion_1.5_(NPU") && File(it, "diffusion.tflite").isFile }
            ?: buildDir.apply { mkdirs() }
        val report = JSONObject()
        try {
            if (modelDir == buildDir) {
                val folder = BUILDS.keys.firstOrNull { Build.SOC_MODEL.replace(" ", "_").equals(it, ignoreCase = true) }
                assertTrue("No SD 1.5 NPU build for ${Build.SOC_MODEL}", folder != null)
                for ((name, sha) in BUILDS.getValue(folder!!)) if (name in parts) OnDeviceFixtures.download(File(buildDir, "$name.tflite"), "$REPO/${folder.lowercase()}/$name.tflite", sha)
                for ((name, sha) in TOKENIZER) OnDeviceFixtures.download(File(buildDir, name), "$REPO/tokenizer/$name", sha)
            }
            Log.i(TAG, "DEVICE ${Build.MODEL} soc=${Build.SOC_MODEL} model=${modelDir.path}")
            for ((name, sha) in SOURCES) if (name in parts) OnDeviceFixtures.download(File(sourceDir, "$name.tflite"), "$REPO/source/$name.tflite", sha)

            if ("clip" in parts) runTextAndUnet(modelDir, sourceDir, report, "diffusion" in parts)
            if ("decoder" in parts) {
                val random = Random(11)
                val decodeLatents = FloatArray(LATENT) { random.nextGaussian().toFloat() * 4f }
                compare("decoder", modelDir, sourceDir, "decode", report) { model, sig ->
                    mapOf("args_0" to model.createInputBuffer("args_0", sig).also { it.writeFloat(decodeLatents) })
                }
            }
            Log.i(TAG, "REPORT $report")
        } finally {
            sourceDir.deleteRecursively()
            buildDir.deleteRecursively()
        }
    }

    private fun runTextAndUnet(modelDir: File, sourceDir: File, report: JSONObject, unet: Boolean) {
        run {
            val tokens = ClipBpeTokenizer(File(modelDir, "vocab.json"), File(modelDir, "merges.txt"))
                .encode("a red fox running through snow in a forest, sunlight, cinematic")
            val clip = compare("clip", modelDir, sourceDir, "encode", report) { model, sig ->
                model.createInputBuffer("args_0", sig).also { it.writeInt(tokens) }.let { mapOf("args_0" to it) }
            }

            val random = Random(7)
            val latents = FloatArray(2 * LATENT) { random.nextGaussian().toFloat() }
            val context2 = clip + clip
            val time = LiteRtSdPipeline.timeEmbedding(999.0)
            if (unet) compare("diffusion", modelDir, sourceDir, "diffusion", report) { model, sig ->
                mapOf(
                    "args_0" to model.createInputBuffer("args_0", sig).also { it.writeFloat(latents) },
                    "args_1" to model.createInputBuffer("args_1", sig).also { it.writeFloat(context2) },
                    "args_2" to model.createInputBuffer("args_2", sig).also { it.writeFloat(time) },
                )
            }
        }
    }

    /** Runs [part] on the NPU (app's compiled file) and on the CPU (uncompiled file); returns the CPU output. */
    private fun compare(
        part: String, modelDir: File, sourceDir: File, signature: String, report: JSONObject,
        inputs: (CompiledModel, String) -> Map<String, com.google.ai.edge.litert.TensorBuffer>
    ): FloatArray {
        fun run(file: File, npu: Boolean): FloatArray {
            val environment = if (npu) LiteRtSdPipeline.vendorLibraryDir(context)!!.let {
                Environment.create(mapOf(Environment.Option.DispatchLibraryDir to it.path, Environment.Option.CompilerPluginLibraryDir to it.path))
            } else Environment.create()
            val accelerators = if (npu) setOf(Accelerator.NPU, Accelerator.CPU) else setOf(Accelerator.CPU)
            try {
                // The model must be closed before its environment (LiteRT aborts otherwise).
                CompiledModel.create(file.path, CompiledModel.Options(accelerators), environment).use { model ->
                    val ins = inputs(model, signature)
                    val out = model.createOutputBuffer("output_0", signature)
                    try {
                        model.run(ins, mapOf("output_0" to out), signature)
                        return out.readFloat()
                    } finally {
                        ins.values.forEach { it.close() }
                        out.close()
                    }
                }
            } finally {
                environment.close()
            }
        }
        Log.i(TAG, "START $part on the NPU")
        val npu = run(File(modelDir, "$part.tflite"), npu = true)
        Log.i(TAG, "START $part on the CPU")
        val cpu = run(File(sourceDir, "$part.tflite"), npu = false)
        val both = npu.indices.filter { npu[it].isFinite() && cpu[it].isFinite() }
        val maxDiff = both.maxOfOrNull { abs(npu[it] - cpu[it]) } ?: -1f
        val entry = JSONObject().put("npu", stats(npu)).put("cpu", stats(cpu)).put("maxAbsDiff", maxDiff.toDouble())
            .put("finiteInBoth", both.size)
        report.put(part, entry)
        Log.i(TAG, "PART $part $entry")
        return cpu
    }

    private fun stats(values: FloatArray): JSONObject {
        val finite = values.filter { it.isFinite() }
        if (finite.isEmpty()) return JSONObject().put("n", values.size).put("nonFinite", values.size)
            .put("nan", values.count { it.isNaN() })
        val mean = finite.average()
        val std = sqrt(finite.sumOf { (it - mean) * (it - mean) } / finite.size.coerceAtLeast(1))
        return JSONObject().put("n", values.size).put("nonFinite", values.size - finite.size)
            .put("min", (finite.minOrNull() ?: 0f).toDouble()).put("max", (finite.maxOrNull() ?: 0f).toDouble())
            .put("mean", mean).put("std", std)
    }

    private companion object {
        const val TAG = "SdParts"
        const val LATENT = 4 * 64 * 64
        const val REPO = "https://huggingface.co/timmyboy26/stable-diffusion-v1-5-LiteRT-NPU/resolve/d0c6f9809413f01da4621362e20707160f98eba2"
        val BUILDS = mapOf(
            "TENSOR_G6" to listOf("clip" to "4dfb6c80efa1149244a8bb4aaf8df4886cafe30d7db57dc1eef4aae49107fe89",
                "diffusion" to "cdaac432868808328c3eba53e85358b132ff07fd023954bf28c67f8aeb615f3d",
                "decoder" to "cad3ceb4cc319319225808d50d10bb84fd4f9261f0c5e38afaace2963a9dbcf5"),
            "TENSOR_G5" to listOf("clip" to "bf086c6b1ca79c62d2679b569542f1106beb580a8ee5ef520328d7dd313b0c21",
                "diffusion" to "4a730296a9405a308ae6882bd83a257125b9070aa75e7a55d0ea7cf082eb5ec0",
                "decoder" to "d9dfdefb6c23c663c4fbbc440cfe4235b61096743dadf6e4478f6968bac86897"),
            "MT6991" to listOf("clip" to "661512e3de6c21351b63586eec78230948b4c17795f77705f3dff8d1dd19f02d",
                "diffusion" to "72312b79d4e81f4d580d6d68c1538ffd3170bea48fa2e2563f0e5f44b58bf590",
                "decoder" to "74ba2d891d0e9452e8ce81937f70450cfb22b1c2ac9a6101dfb2b1e65d10bca0"),
            "MT6993" to listOf("clip" to "8f90c554160eac40c48c464ac38faa0d73f00a5d3e763b2dc18e627df994f13e",
                "diffusion" to "bbc7538db5b18263949dffa174c1d3a0b7b6828cbe93b13ef6b68f2e5ccfd262",
                "decoder" to "b2b0e0083cf67f3fbd10a1cdf8291f2abf45d9b7759cf3a41280569d1072f039"),
        )
        val TOKENIZER = listOf("vocab.json" to "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
            "merges.txt" to "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a")
        val SOURCES = listOf(
            "clip" to "e14a305dde98b063ff49591dedc43e416a1620f450be6d697fc2884d44e2287e",
            "diffusion" to "93d1639e7e965318c0ff06003c20b4bc1ae800cf695bdbe9489be7787de9f4b1",
            "decoder" to "c71756885f8873bcaf5299fb37a63eb7755bfd908fb34b0a41da95de07b05549",
        )
    }
}
