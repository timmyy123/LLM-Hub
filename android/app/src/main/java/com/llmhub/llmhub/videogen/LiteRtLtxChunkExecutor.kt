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

    /** The model folder has the decoder compiled for this NPU (MediaTek builds); chunk [VAE_CHUNK] runs it. */
    val hasVae: Boolean get() = vaeFile.length() > 0

    /** Loads the resident chunks, so a device whose NPU cannot run them fails at load time, not mid-generation. */
    fun loadResident() {
        for (i in 0 until resident.coerceIn(1, CHUNKS)) {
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
     * The VAE decoder (ltxv_vae.tflite, ~1.1 GB on the NPU): [T, C, H, W] latent and the decode timestep in,
     * [F, 3, H, W] frames out. The transformer chunks are freed first, since all of them plus the decoder go past
     * Samsung's per-app limit.
     */
    private fun decode(inputs: Array<FloatArray>): Array<FloatArray>? = runCatching {
        for (i in loaded.indices) {
            loaded[i]?.close()
            loaded[i] = null
        }
        val started = SystemClock.elapsedRealtime()
        val vae = CompiledModel.create(vaeFile.path, options, environment)
        try {
            execute(vae, "decode", inputs).also {
                Log.i(TAG, "Decoded on the NPU in ${SystemClock.elapsedRealtime() - started} ms")
            }
        } finally {
            vae.close()
        }
    }.onFailure { Log.e(TAG, "ltxv_vae failed", it) }.getOrNull()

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
        private const val MAX_OUTPUTS = 8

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
