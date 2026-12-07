package com.llmhub.llmhub.imagegen

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.BgRemovalModels
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.SingleTfliteModels
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Opt-in physical-device check of the Background Remover (ormbg 1024) through the app's own engine, LiteRtBgRemover,
 * with the model at the path the app downloads it to. The phone downloads the pinned model and ormbg's public example
 * photo itself. Each run logs the device and chip, whether the GPU really ran it (or it fell back to the CPU), load and
 * run times and how much of the photo became transparent, writes the cut-out to files/bg-test/, and logs a small JPEG
 * of the input and of the cut-out over a checkerboard as base64 (tag BgImage) for device farms. Tag: BgRemovalDevice.
 */
class BgRemovalDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun gpu() = run(useGpu = true)
    @Test fun cpu() = run(useGpu = false)

    private fun run(useGpu: Boolean) {
        val case = if (useGpu) "GPU" else "CPU"
        Log.i(TAG, "DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL} " +
            "hardware=${Build.HARDWARE} sdk=${Build.VERSION.SDK_INT} case=$case")
        val model = ModelData.bgRemovalModels.first { it.name == BgRemovalModels.ORMBG_NAME }
        val modelFile = SingleTfliteModels.modelFile(context, model)
        modelFile.parentFile?.mkdirs()
        OnDeviceFixtures.download(modelFile, model.url, MODEL_SHA256)

        val dir = File(context.filesDir, "bg-test").apply { mkdirs() }
        val photoFile = File(dir, "example1.png")
        OnDeviceFixtures.download(photoFile, PHOTO_URL, PHOTO_SHA256)
        val photo = decodeBounded(photoFile, 2048)
        Log.i(TAG, "PHOTO ${photo.width}x${photo.height}")
        logImage("input", photo, checkerboard = false)

        val loadStart = SystemClock.elapsedRealtime()
        val remover = try {
            LiteRtBgRemover.create(modelFile, useGpu)
        } catch (t: Throwable) {
            Log.e(TAG, "RESULT $case LOAD FAILED: ${t.javaClass.simpleName}: ${t.message}", t)
            throw t
        }
        val loadMs = SystemClock.elapsedRealtime() - loadStart
        val loadedOnGpu = remover.isGpu
        try {
            val t0 = SystemClock.elapsedRealtime()
            val first = remover.removeBackground(photo)
            val firstMs = SystemClock.elapsedRealtime() - t0
            val t1 = SystemClock.elapsedRealtime()
            val cutout = remover.removeBackground(photo)
            val secondMs = SystemClock.elapsedRealtime() - t1
            first.recycle()

            val alpha = IntArray(cutout.width * cutout.height).also { cutout.getPixels(it, 0, cutout.width, 0, 0, cutout.width, cutout.height) }
            var clear = 0; var solid = 0
            for (p in alpha) { val a = p ushr 24; if (a < 16) clear++ else if (a > 240) solid++ }
            val n = alpha.size.toDouble()
            Log.i(TAG, "RESULT $case ok backend=${if (remover.isGpu) "GPU" else "CPU"} loadedOnGpu=$loadedOnGpu " +
                "load=${loadMs}ms first=${firstMs}ms second=${secondMs}ms " +
                "transparent=${"%.1f".format(clear / n * 100)}% opaque=${"%.1f".format(solid / n * 100)}% " +
                "edge=${"%.1f".format((n - clear - solid) / n * 100)}%")
            File(dir, "cutout_${case.lowercase()}.png").outputStream().use { cutout.compress(Bitmap.CompressFormat.PNG, 100, it) }
            logImage("cutout_${case.lowercase()}", cutout, checkerboard = true)
            assertTrue("$case: nothing became transparent", clear > 0)
            assertTrue("$case: nothing stayed opaque", solid > 0)
        } finally {
            remover.close()
        }
    }

    private fun decodeBounded(file: File, maxSide: Int): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.path, bounds)
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > maxSide) sample *= 2
        val options = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888 }
        return BitmapFactory.decodeFile(file.path, options) ?: error("Could not decode ${file.name}")
    }

    /** A JPEG at most 320 px on its long side, as numbered base64 log lines, written twice. */
    private fun logImage(label: String, image: Bitmap, checkerboard: Boolean) {
        val scale = 320f / maxOf(image.width, image.height)
        val w = (image.width * scale).toInt().coerceAtLeast(1)
        val h = (image.height * scale).toInt().coerceAtLeast(1)
        val small = Bitmap.createScaledBitmap(image, w, h, true)
        val flat = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(flat)
        if (checkerboard) {
            val paint = Paint()
            val cell = 10
            for (y in 0 until h step cell) for (x in 0 until w step cell) {
                paint.color = if ((x / cell + y / cell) % 2 == 0) Color.rgb(237, 237, 237) else Color.rgb(201, 201, 201)
                canvas.drawRect(x.toFloat(), y.toFloat(), (x + cell).toFloat(), (y + cell).toFloat(), paint)
            }
        }
        canvas.drawBitmap(small, 0f, 0f, null)
        val bytes = java.io.ByteArrayOutputStream().also { flat.compress(Bitmap.CompressFormat.JPEG, 85, it) }.toByteArray()
        val lines = android.util.Base64.encodeToString(bytes, android.util.Base64.NO_WRAP).chunked(2000)
        repeat(2) { copy ->
            lines.forEachIndexed { i, line -> Log.i("BgImage", "IMG $label $copy ${i + 1}/${lines.size} $line") }
        }
    }

    private companion object {
        const val TAG = "BgRemovalDevice"
        const val MODEL_SHA256 = "f6e359cf35c55e7bf216eb3141f6d76828667a5e8e67a929f53e9f7f38fae030"
        const val PHOTO_URL =
            "https://huggingface.co/schirrmacher/ormbg/resolve/6253b318240ef7a8670017b88d242f9f87f5abeb/examples/example1.png"
        const val PHOTO_SHA256 = "42c8627c1ada7b69ef8561fcb5611cd8aa08af5eed211379a2619960524639c5"
    }
}
