package com.llmhub.llmhub.inference

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.FeatureStatus
import com.llmhub.llmhub.MainActivity
import com.llmhub.llmhub.data.GeminiNano
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelData
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Gemini Nano (ML Kit Prompt API, Android AICore) run the way the app runs it: the catalog entry, the system's status
 * and download, then chat through [UnifiedInferenceService] with the chat screen's "user: ...\nassistant:" transcript.
 * The Prompt API only answers a foreground app, so the app's own activity is opened first. Results go to logcat, tag
 * GeminiNanoChat ("RESULT {json}" lines).
 */
class GeminiNanoChatDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun chat() = runBlocking {
        val aicore = runCatching { context.packageManager.getPackageInfo("com.google.android.aicore", 0).versionName }.getOrNull()
        Log.i(TAG, "DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} sdk=${Build.VERSION.SDK_INT} aicore=$aicore")
        val model = ModelData.models.first { GeminiNano.isGeminiNano(it) }

        ActivityScenario.launch(MainActivity::class.java).use {
            var status = GeminiNano.status()
            result("status", JSONObject().put("status", status).put("aicore", aicore))
            assertTrue("AICore reports Gemini Nano unavailable on ${Build.MODEL} (aicore=$aicore)", status != FeatureStatus.UNAVAILABLE)
            if (status != FeatureStatus.AVAILABLE) status = download()
            assertEquals("Gemini Nano must be ready after the system download", FeatureStatus.AVAILABLE, status)

            val service = UnifiedInferenceService(context)
            try {
                service.setGenerationParameters(null, null, null, 0.2f, null, false, null)
                val started = SystemClock.elapsedRealtime()
                assertTrue("Gemini Nano must load", service.loadModel(model, null, false, false, null))
                result("load", JSONObject().put("loadMs", SystemClock.elapsedRealtime() - started)
                    .put("contextTokens", service.getLoadedContextSize()))

                val first = chat(service, model, "capital", "user: What is the capital of France? Answer in one word.\nassistant:")
                assertTrue("Unexpected answer: $first", first.contains("Paris", ignoreCase = true))
                val second = chat(service, model, "followUp", "user: What is the capital of France? Answer in one word.\n\nassistant: $first\n\n" +
                    "user: And what river runs through it? Answer in one word.\nassistant:")
                assertTrue("Unexpected follow-up: $second", second.contains("Seine", ignoreCase = true))
                val story = chat(service, model, "story", "user: Write a short story of about 150 words about a lighthouse keeper.\nassistant:")
                assertTrue("Story too short: $story", story.split(Regex("\\s+")).size >= 60)
                val colour = chat(service, model, "vision", "user: What colour fills this image? Answer in one word.\nassistant:",
                    listOf(solidImage(Color.RED)))
                assertTrue("Unexpected colour: $colour", colour.contains("red", ignoreCase = true))
            } finally {
                service.unloadModel()
            }
        }
    }

    /** Starts the system download and waits for the system to report Gemini Nano ready (up to 30 minutes). */
    private suspend fun download(): Int {
        val flow = GeminiNano.download() ?: return FeatureStatus.UNAVAILABLE
        var total = 0L
        var lastLog = 0L
        val started = SystemClock.elapsedRealtime()
        withTimeoutOrNull(30 * 60_000L) {
            flow.takeWhile { status ->
                when (status) {
                    is DownloadStatus.DownloadStarted -> { total = status.bytesToDownload; result("downloadStarted", JSONObject().put("bytes", total)); true }
                    is DownloadStatus.DownloadProgress -> {
                        if (SystemClock.elapsedRealtime() - lastLog > 15_000) {
                            lastLog = SystemClock.elapsedRealtime()
                            Log.i(TAG, "download ${status.totalBytesDownloaded} / $total bytes")
                        }
                        true
                    }
                    is DownloadStatus.DownloadFailed -> { Log.w(TAG, "download failed", status.e); false }
                    else -> false
                }
            }.collect {}
        }
        // The system can report a failure while its own download is still queued, and finish it later.
        var status = GeminiNano.status()
        while (status != FeatureStatus.AVAILABLE && SystemClock.elapsedRealtime() - started < 30 * 60_000L) {
            delay(10_000)
            status = GeminiNano.status()
        }
        result("download", JSONObject().put("ms", SystemClock.elapsedRealtime() - started).put("bytes", total).put("status", status))
        return status
    }

    private suspend fun chat(service: UnifiedInferenceService, model: LLMModel, label: String, prompt: String,
                             images: List<Bitmap> = emptyList()): String {
        val out = StringBuilder()
        val started = SystemClock.elapsedRealtime()
        var firstTokenMs = -1L
        service.generateResponseStreamWithSession(prompt, model, "gemini-nano-test-$label", images, null, false, emptyList())
            .collect { chunk ->
                if (firstTokenMs < 0) firstTokenMs = SystemClock.elapsedRealtime() - started
                out.append(chunk)
            }
        val text = out.toString()
        // Thinking off must mean no thinking at all, not hidden thinking.
        assertFalse("Thinking appeared with thinking off: $text", text.contains(LiteRtLmInferenceService.SENTINEL_THINK))
        result(label, JSONObject().put("firstTokenMs", firstTokenMs).put("totalMs", SystemClock.elapsedRealtime() - started)
            .put("chars", text.length).put("reply", text.take(400)))
        return text.trim()
    }

    private fun solidImage(color: Int): Bitmap =
        Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888).also { Canvas(it).drawColor(color) }

    private fun result(test: String, json: JSONObject) =
        Log.i(TAG, "RESULT " + json.put("test", test).put("device", Build.MODEL).toString())

    companion object {
        private const val TAG = "GeminiNanoChat"
    }
}
