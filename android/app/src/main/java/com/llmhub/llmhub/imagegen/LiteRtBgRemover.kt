package com.llmhub.llmhub.imagegen

import android.graphics.Bitmap
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.io.File

/**
 * Background Remover: ormbg (ISNet) with LiteRT CompiledModel, GPU first with automatic CPU fallback (at load and,
 * like LiteRtInpainter, if a GPU run throws). No NPU.
 *
 * Input [1,3,1024,1024] RGB in 0..1 (the whole photo stretched to 1024x1024). Output [1,1,1024,1024] matte, which is
 * min-max normalized, scaled back to the photo's size and used as its alpha. The colours keep full resolution.
 * Not thread-safe: run [removeBackground] and [close] from one caller at a time.
 */
class LiteRtBgRemover private constructor(
    private val modelFile: File,
    private var model: CompiledModel,
    isGpu: Boolean,
) : AutoCloseable {

    /** False once the model runs on the CPU (GPU compile or run failed). */
    var isGpu: Boolean = isGpu
        private set

    private var inputs: List<TensorBuffer> = model.createInputBuffers()
    private var outputs: List<TensorBuffer> = model.createOutputBuffers()

    companion object {
        private const val TAG = "LiteRtBgRemover"
        const val N = 1024
        private const val PLANE = N * N

        /**
         * Loads the model on the GPU (falling back to the CPU if the GPU cannot compile it), or on the CPU when
         * [useGpu] is false. Slow: call off the main thread.
         */
        fun create(modelFile: File, useGpu: Boolean = true): LiteRtBgRemover {
            require(modelFile.isFile) { "Model file does not exist: ${modelFile.absolutePath}" }
            if (!useGpu) {
                Log.i(TAG, "${modelFile.parentFile?.name}: CPU (chosen)")
                return LiteRtBgRemover(modelFile, CompiledModel.create(modelFile.absolutePath, CompiledModel.Options(Accelerator.CPU)), false)
            }
            return try {
                val gpu = CompiledModel.create(modelFile.absolutePath, CompiledModel.Options(Accelerator.GPU))
                Log.i(TAG, "${modelFile.parentFile?.name}: GPU")
                LiteRtBgRemover(modelFile, gpu, true)
            } catch (t: Throwable) {
                Log.w(TAG, "GPU compile failed for ${modelFile.parentFile?.name}, using the CPU", t)
                val cpu = CompiledModel.create(modelFile.absolutePath, CompiledModel.Options(Accelerator.CPU))
                LiteRtBgRemover(modelFile, cpu, false)
            }
        }
    }

    /** Returns a copy of [source] with the background made transparent. */
    fun removeBackground(source: Bitmap): Bitmap {
        val w = source.width
        val h = source.height

        val small = Bitmap.createScaledBitmap(source, N, N, true)
        val px = IntArray(PLANE)
        small.getPixels(px, 0, N, 0, 0, N, N)
        if (small !== source) small.recycle()
        val input = FloatArray(3 * PLANE)
        for (i in 0 until PLANE) {
            val p = px[i]
            input[i] = ((p shr 16) and 0xFF) / 255f
            input[PLANE + i] = ((p shr 8) and 0xFF) / 255f
            input[2 * PLANE + i] = (p and 0xFF) / 255f
        }

        val matte = try {
            invoke(input)
        } catch (t: Throwable) {
            if (!isGpu) throw t
            Log.w(TAG, "GPU run failed, reloading on the CPU", t)
            reloadOnCpu()
            invoke(input)
        }

        var lo = Float.POSITIVE_INFINITY
        var hi = Float.NEGATIVE_INFINITY
        for (i in 0 until PLANE) {
            val v = matte[i]
            if (v < lo) lo = v
            if (v > hi) hi = v
        }
        val range = (hi - lo).takeIf { it > 1e-6f } ?: 1f
        // The matte as a grey 1024 bitmap, scaled to the photo with bilinear filtering.
        for (i in 0 until PLANE) {
            val a = (((matte[i] - lo) / range) * 255f + 0.5f).toInt().coerceIn(0, 255)
            px[i] = (0xFF shl 24) or (a shl 16) or (a shl 8) or a
        }
        val matteSmall = Bitmap.createBitmap(px, N, N, Bitmap.Config.ARGB_8888)
        val matteFull = Bitmap.createScaledBitmap(matteSmall, w, h, true)
        if (matteFull !== matteSmall) matteSmall.recycle()

        val result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        result.setHasAlpha(true)
        val row = IntArray(w)
        val alphaRow = IntArray(w)
        for (y in 0 until h) {
            source.getPixels(row, 0, w, 0, y, w, 1)
            matteFull.getPixels(alphaRow, 0, w, 0, y, w, 1)
            for (x in 0 until w) {
                row[x] = ((alphaRow[x] and 0xFF) shl 24) or (row[x] and 0x00FFFFFF)
            }
            result.setPixels(row, 0, w, 0, y, w, 1)
        }
        matteFull.recycle()
        return result
    }

    private fun invoke(input: FloatArray): FloatArray {
        inputs[0].writeFloat(input)
        model.run(inputs, outputs)
        return outputs[0].readFloat()
    }

    private fun reloadOnCpu() {
        releaseBuffers()
        runCatching { model.close() }
        isGpu = false
        model = CompiledModel.create(modelFile.absolutePath, CompiledModel.Options(Accelerator.CPU))
        inputs = model.createInputBuffers()
        outputs = model.createOutputBuffers()
    }

    private fun releaseBuffers() {
        inputs.forEach { runCatching { it.close() } }
        outputs.forEach { runCatching { it.close() } }
    }

    override fun close() {
        releaseBuffers()
        runCatching { model.close() }
    }
}
