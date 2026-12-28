package com.llmhub.llmhub.imagegen

import android.graphics.Bitmap
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.ModelDownloader
import io.ktor.client.HttpClient
import io.ktor.client.engine.android.Android
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Opt-in physical-device check of the Snapdragon build of Stable Diffusion 1.5: downloads this chip's build the way the
 * app does (a build that is already there is used as it is), then loads it and makes pictures through
 * [ImageGeneratorHelper], text-to-image and image-to-image. The pictures go to files/qnn_sd-test-results; look at them,
 * a test that passes only says that a picture came back. The model stays on the device.
 */
class QnnSdAppDeviceTest {
    @Test fun generatesPicturesOnTheNpu() = runBlocking<Unit> {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        Log.i(TAG, "DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} chip=${DeviceInfo.getChipsetSuffix()}")
        assumeTrue("Not a Snapdragon with a usable NPU", DeviceInfo.hasQnnImageNpu())
        val entry = ModelData.models.firstOrNull { it.modelFormat == "qnn_npu" }
        assertNotNull("No Stable Diffusion build is offered for ${Build.SOC_MODEL}", entry)

        var started = SystemClock.elapsedRealtime()
        HttpClient(Android).use { client -> ModelDownloader(client, context).downloadModel(entry!!).collect { } }
        Log.i(TAG, "RESULT ${entry!!.name} from ${entry.url} ready in ${SystemClock.elapsedRealtime() - started} ms")

        val dir = File(File(context.filesDir, "sd_models"), entry.name.replace(" ", "_"))
        val results = File(context.filesDir, "qnn_sd-test-results").apply { mkdirs() }
        val helper = ImageGeneratorHelper(context)
        try {
            started = SystemClock.elapsedRealtime()
            assertTrue("The build must load", helper.initialize(dir.path, ModelType.QNN_NPU))
            Log.i(TAG, "RESULT loaded in ${SystemClock.elapsedRealtime() - started} ms")
            var first: Bitmap? = null
            for ((i, prompt) in PROMPTS.withIndex()) {
                started = SystemClock.elapsedRealtime()
                val image = helper.generateImage(prompt, iterations = 20, seed = 42 + i)
                assertNotNull("No picture for: $prompt", image)
                assertEquals("512x512", "${image!!.width}x${image.height}")
                save(image, File(results, "text-$i.png"))
                Log.i(TAG, "RESULT text-$i in ${SystemClock.elapsedRealtime() - started} ms")
                if (first == null) first = image
            }
            started = SystemClock.elapsedRealtime()
            val changed = helper.generateImage("a watercolor painting of a red ceramic teapot", iterations = 20, seed = 7, inputImage = first, denoiseStrength = 0.6f)
            assertNotNull("No picture from image-to-image", changed)
            save(changed!!, File(results, "image-to-image.png"))
            Log.i(TAG, "RESULT image-to-image in ${SystemClock.elapsedRealtime() - started} ms")
        } finally {
            helper.close()
        }
    }

    private fun save(image: Bitmap, file: File) = file.outputStream().use { image.compress(Bitmap.CompressFormat.PNG, 100, it) }

    private companion object {
        const val TAG = "QnnSdAppDeviceTest"
        val PROMPTS = listOf(
            "a red ceramic teapot on a wooden table, studio photograph",
            "a red fox sitting in fresh snow at sunrise, detailed photograph",
            "a mountain lake with pine trees and a small wooden cabin, landscape photograph",
        )
    }
}
