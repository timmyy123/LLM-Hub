package com.llmhub.llmhub.imagegen

import android.graphics.Bitmap
import android.os.Build
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LiteRtUpscaler
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.ModelDownloader
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.service.SDBackendService
import io.ktor.client.HttpClient
import io.ktor.client.engine.android.Android
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.TimeUnit

/**
 * Opt-in device check for the QNN runtime the Stable Diffusion backend uses on this chip: downloads the given QNN
 * image models and one NPU upscaler through the app, generates and upscales through the app path, and logs every
 * picture as base64 JPEG chunks (tag QnnRuntimeImg) so a farm run with only device logs can still be looked at. The full
 * pictures go to files/qnn_sd-test-results. Models downloaded by this test are deleted again.
 *
 * Arguments: `models` comma-separated name substrings (default "Absolute Reality (NPU"), `format` model format
 * (default qnn_npu, mnn_cpu for the CPU models), `upscaler` false to skip it, all for every NPU upscaler or litert for
 * the GPU/CPU one.
 */
class QnnRuntimeCheckDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val args = InstrumentationRegistry.getArguments()

    @Test fun stableDiffusionAndUpscaler() = runBlocking {
        // Device farms (BrowserStack) route app traffic through a proxy that answers 127.0.0.1 itself (503), so the
        // app's calls to its own local backend never arrive. Send loopback traffic direct; everything else as before.
        val farmProxy = java.net.ProxySelector.getDefault()
        java.net.ProxySelector.setDefault(object : java.net.ProxySelector() {
            override fun select(uri: java.net.URI): List<java.net.Proxy> =
                if (uri.host == "127.0.0.1" || uri.host == "localhost") listOf(java.net.Proxy.NO_PROXY)
                else farmProxy?.select(uri) ?: listOf(java.net.Proxy.NO_PROXY)
            override fun connectFailed(uri: java.net.URI, sa: java.net.SocketAddress, ioe: java.io.IOException) {
                farmProxy?.connectFailed(uri, sa, ioe)
            }
        })
        Log.i(TAG, "proxy for 127.0.0.1 was ${farmProxy?.select(java.net.URI("http://127.0.0.1:8081/health"))}")
        Log.i(TAG,"DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} chip=${DeviceInfo.getChipsetSuffix()} " +
            "sd=${DeviceInfo.getSdQnnPackageSuffix()} upscaler=${DeviceInfo.getUpscalerSuffix()} " +
            "qnnImageNpu=${DeviceInfo.hasQnnImageNpu()}")
        val filters = (args.getString("models") ?: "Absolute Reality (NPU").split(',').map { it.trim() }.filter { it.isNotEmpty() }
        val downloader = ModelDownloader(HttpClient(Android), context, null)
        val failures = mutableListOf<String>()
        var lastImage: Bitmap? = null

        val format = args.getString("format") ?: "qnn_npu"
        val models = ModelData.models.filter { it.category == "image_generation" && it.modelFormat == format }
            .filter { m -> filters.any { m.name.contains(it, ignoreCase = true) } }
            .sortedBy { m -> filters.indexOfFirst { m.name.contains(it, ignoreCase = true) } }
        Log.i(TAG, "Models: ${models.joinToString { it.name }}")
        for (model in models) {
            val dir = File(File(context.filesDir, "sd_models"), model.name.replace(" ", "_"))
            try {
                var started = SystemClock.elapsedRealtime()
                downloader.downloadModel(model).collect { }
                Log.i(TAG, "${model.name}: downloaded in ${SystemClock.elapsedRealtime() - started} ms")
                val info = StableDiffusionHelper(context).listModels().firstOrNull { File(it.path) == dir }
                    ?: error("Downloaded model not found under ${dir.path}")
                val helper = ImageGeneratorHelper(context)
                try {
                    started = SystemClock.elapsedRealtime()
                    var attempts = 1
                    while (!helper.initialize(info.path, info.type, false)) {
                        check(attempts < 3) { "initialize() returned false $attempts times" }
                        attempts++
                        delay(3000)
                    }
                    val loadMs = SystemClock.elapsedRealtime() - started
                    val steps = helper.bundledDefaults?.steps ?: 20
                    started = SystemClock.elapsedRealtime()
                    val bitmap = helper.generateImage("a red fox sitting in fresh snow at sunrise, detailed photograph",
                        iterations = steps, seed = 42) ?: error("generateImage() returned null")
                    val genMs = SystemClock.elapsedRealtime() - started
                    logImage(model.name, bitmap)
                    lastImage = bitmap
                    Log.i(TAG, "PASS ${model.name} load=${loadMs}ms gen=${genMs}ms steps=$steps ${bitmap.width}x${bitmap.height}")
                } finally {
                    helper.close()
                    SDBackendService.stop(context)
                }
            } catch (t: Throwable) {
                failures += "${model.name}: $t"
                Log.e(TAG, "FAIL ${model.name}", t)
            } finally {
                dir.deleteRecursively()
            }
            delay(3000)
        }

        val upscalerArg = args.getString("upscaler")
        val upscalers = ModelData.upscalerModels.filter { it.modelFormat == "upscaler_bin" }
            .filter { upscalerArg == "all" || it.name.contains("UltraSharp") }
        if (upscalerArg == "litert") {
            val model = ModelData.upscalerModels.first { it.modelFormat != "upscaler_bin" }
            val file = File(context.filesDir, "models/${model.localFileName()}")
            try {
                downloader.downloadModel(model).collect { }
                val out = LiteRtUpscaler.create(file).use { it.upscale(sourceImage(lastImage)) }
                logImage("upscaler ${model.name}", out)
                Log.i(TAG, "PASS upscaler ${model.name} ${out.width}x${out.height}")
            } catch (t: Throwable) {
                failures += "${model.name}: $t"
                Log.e(TAG, "FAIL upscaler ${model.name}", t)
            } finally {
                file.delete()
            }
        } else if (upscalerArg != "false") for (model in upscalers) {
            try {
                downloader.downloadModel(model).collect { }
                val file = File(context.filesDir, "models/${model.localFileName()}")
                check(file.length() > 0) { "Upscaler not downloaded to ${file.path}" }
                SDBackendService.startUpscaler(context)
                var ready = false
                repeat(60) {
                    if (!ready) ready = runCatching { Socket().use { it.connect(InetSocketAddress("127.0.0.1", 8081), 500) } }.isSuccess
                    if (!ready) delay(500)
                }
                check(ready) { "Upscaler backend did not start" }
                val source = sourceImage(lastImage)
                val width = source.width
                val height = source.height
                val pixels = IntArray(width * height).also { source.getPixels(it, 0, width, 0, 0, width, height) }
                val rgb = ByteArray(pixels.size * 3)
                for (i in pixels.indices) {
                    rgb[i * 3] = (pixels[i] shr 16).toByte(); rgb[i * 3 + 1] = (pixels[i] shr 8).toByte(); rgb[i * 3 + 2] = pixels[i].toByte()
                }
                val client = OkHttpClient.Builder().readTimeout(300, TimeUnit.SECONDS).build()
                val started = SystemClock.elapsedRealtime()
                val response = client.newCall(Request.Builder().url("http://127.0.0.1:8081/upscale")
                    .post(rgb.toRequestBody("application/octet-stream".toMediaType()))
                    .addHeader("X-Image-Width", "$width").addHeader("X-Image-Height", "$height")
                    .addHeader("X-Upscaler-Path", file.absolutePath).build()).execute()
                check(response.isSuccessful) { "Upscale HTTP ${response.code}" }
                val bytes = response.body?.bytes() ?: error("empty upscale response")
                val out = android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: error("undecodable upscale result")
                logImage("upscaler ${model.name}", out)
                Log.i(TAG, "PASS upscaler ${model.name} ${out.width}x${out.height} in ${SystemClock.elapsedRealtime() - started} ms")
            } catch (t: Throwable) {
                failures += "${model.name}: $t"
                Log.e(TAG, "FAIL upscaler ${model.name}", t)
            } finally {
                SDBackendService.stop(context)
                File(context.filesDir, "models/${model.localFileName()}").delete()
            }
            delay(3000)
        }
        assertTrue("Failures:\n" + failures.joinToString("\n"), failures.isEmpty())
    }

    /** The picture to upscale: one made in this run, else one QnnSdAppDeviceTest saved. */
    private fun sourceImage(made: Bitmap?): Bitmap =
        made ?: android.graphics.BitmapFactory.decodeFile(File(results, "text-1.png").path) ?: error("No picture to upscale")

    private val results = File(context.filesDir, "qnn_sd-test-results").apply { mkdirs() }

    /** Saves [bitmap], and logs a downscaled JPEG of [bitmap] as base64 in numbered chunks that fit a logcat line. */
    private fun logImage(label: String, bitmap: Bitmap) {
        File(results, label.replace(Regex("[^A-Za-z0-9]+"), "_") + ".png").outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        val scale = 384f / maxOf(bitmap.width, bitmap.height)
        val small = if (scale < 1f) Bitmap.createScaledBitmap(bitmap, (bitmap.width * scale).toInt(), (bitmap.height * scale).toInt(), true) else bitmap
        val jpeg = ByteArrayOutputStream().also { small.compress(Bitmap.CompressFormat.JPEG, 75, it) }.toByteArray()
        val b64 = Base64.encodeToString(jpeg, Base64.NO_WRAP)
        val chunks = b64.chunked(3000)
        chunks.forEachIndexed { i, c -> Log.i(IMG_TAG, "$label|$i|${chunks.size}|$c") }
    }

    private companion object {
        const val TAG = "QnnRuntimeCheck"
        const val IMG_TAG = "QnnRuntimeImg"
    }
}
