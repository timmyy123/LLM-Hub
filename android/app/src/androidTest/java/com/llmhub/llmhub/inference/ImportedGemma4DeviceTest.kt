package com.llmhub.llmhub.inference

import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelRequirements
import com.llmhub.llmhub.data.localFileName
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * GitHub issue 112: Gemma-4 E2B `.litertlm` imported from the phone (Import External Model), loaded with the reporter's
 * settings (GPU, context 4096 / 32000 / 32768, vision and audio on or off), then asked one question. The model is built
 * the way the Import screen builds it (source "Custom", then [LiteRtLmInferenceService.withFileInfo] from the file
 * header) and loaded through [UnifiedInferenceService]. Results go to logcat, tag ImportedGemma4.
 */
class ImportedGemma4DeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun gpu4096() = load(LlmBackend.GPU, 4096, media = true)
    @Test fun gpu32000() = load(LlmBackend.GPU, 32000, media = true)
    @Test fun gpu32768() = load(LlmBackend.GPU, 32768, media = true)
    @Test fun gpu4096NoMedia() = load(LlmBackend.GPU, 4096, media = false)
    @Test fun gpu32768NoMedia() = load(LlmBackend.GPU, 32768, media = false)
    @Test fun cpu4096() = load(LlmBackend.CPU, 4096, media = true)

    private fun load(backend: LlmBackend, contextWindow: Int, media: Boolean) = runBlocking {
        val label = "${backend.name}_${contextWindow}_media_$media"
        val picked = LLMModel(
            name = "gemmaE2B",
            description = "Custom LLM model: gemmaE2B",
            url = "content://com.android.providers.downloads.documents/document/msf%3A17947",
            category = "multimodal",
            sizeBytes = 0L,
            source = "Custom",
            supportsVision = true,
            supportsAudio = true,
            supportsGpu = true,
            supportsMtp = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 8),
            contextWindowSize = 4096,
            modelFormat = "litertlm",
            additionalFiles = emptyList(),
            isDownloaded = true,
            isDownloading = false,
            downloadProgress = 1.0f,
        )
        val target = File(File(context.filesDir, "models").apply { mkdirs() }, picked.localFileName())
        download(target)
        val info = LiteRtLmInferenceService.readFileInfo(target.absolutePath)
        val model = LiteRtLmInferenceService.withFileInfo(picked, info).copy(sizeBytes = target.length())
        Log.i(TAG, "DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} sdk=${Build.VERSION.SDK_INT} " +
            "info=$info contextWindowSize=${model.contextWindowSize}")
        val service = UnifiedInferenceService(context)
        try {
            service.setAgentToolsEnabled(false)
            service.setGenerationParameters(null, 64, 0.95f, 1.0f, null, false, contextWindow)
            val started = SystemClock.elapsedRealtime()
            val loaded = service.loadModel(model, backend, !media, !media, null)
            Log.i(TAG, "RESULT " + JSONObject().put("test", label).put("loaded", loaded)
                .put("loadMs", SystemClock.elapsedRealtime() - started))
            assertTrue("$label did not load", loaded)
            val out = StringBuilder()
            val asked = SystemClock.elapsedRealtime()
            service.generateResponseStreamWithSession("user: What is the capital of France? Answer in one word.\nassistant:",
                model, "issue112-$label", emptyList(), null, false, emptyList()).collect { out.append(it) }
            Log.i(TAG, "RESULT " + JSONObject().put("test", label).put("replyMs", SystemClock.elapsedRealtime() - asked)
                .put("reply", out.toString().take(400)))
            assertTrue("$label answered: $out", out.contains("Paris", ignoreCase = true))
        } finally {
            service.unloadModel()
        }
    }

    /** The same file the reporter imported (litert-community gemma-4-E2B-it.litertlm), resumed after drops. */
    private fun download(target: File) {
        val url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm?download=true"
        val partial = File(target.path + ".part")
        if (target.isFile && !partial.exists()) return
        val started = SystemClock.elapsedRealtime()
        repeat(6) { attempt ->
            try {
                val connection = URL(url).openConnection() as HttpURLConnection
                if (partial.length() > 0) connection.setRequestProperty("Range", "bytes=${partial.length()}-")
                connection.instanceFollowRedirects = true
                val code = connection.responseCode
                if (code == 416) { partial.renameTo(target); return }
                check(code in 200..299) { "HTTP $code" }
                val total = if (code == 206) connection.getHeaderField("Content-Range")?.substringAfter('/')?.toLongOrNull()
                    else connection.contentLengthLong
                connection.inputStream.use { input -> java.io.FileOutputStream(partial, code == 206).use { input.copyTo(it, 1 shl 20) } }
                check(total == null || total <= 0 || partial.length() == total) { "${partial.length()} of $total bytes" }
                check(partial.renameTo(target))
                Log.i(TAG, "downloaded ${target.length()} bytes in ${SystemClock.elapsedRealtime() - started} ms")
                return
            } catch (e: java.io.IOException) {
                Log.w(TAG, "Download failed (try ${attempt + 1}): $e")
                Thread.sleep(10_000)
            }
        }
        error("Could not download the model")
    }

    private companion object {
        const val TAG = "ImportedGemma4"
    }
}
