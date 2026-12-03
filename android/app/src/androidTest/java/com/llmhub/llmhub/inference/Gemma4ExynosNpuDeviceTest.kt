package com.llmhub.llmhub.inference

import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.localFileName
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Opt-in check of a community Gemma 4 E2B build for the Exynos 2600 NPU (mortenfc/gemma-4-litert-npu,
 * gemma-4-E2B-it_E9965.litertlm, text only, compiled with Exynos AI LiteCore 1.2.0), run the way the app runs NPU
 * chat models: downloaded by the app's downloader, loaded by [LiteRtLmInferenceService] on LiteRT's Samsung dispatch,
 * asked with the chat screen's prompt format. Skipped on other chips. Logs replies (tag Gemma4Exynos).
 */
class Gemma4ExynosNpuDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun exynos2600BuildChatsOnTheNpu() = runBlocking {
        Log.i(TAG, "DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} api=${Build.VERSION.SDK_INT}")
        assumeTrue("Exynos 2600 only", Build.SOC_MODEL.equals("s5e9965", ignoreCase = true))
        val entry = ModelData.allGemma4E2bNpuModels().first().copy(
            name = "Gemma-4 E2B (NPU Exynos 2600, community)",
            url = "https://huggingface.co/mortenfc/gemma-4-litert-npu/resolve/eb53bbf3c1e416b474c9b966ec3b263ddae777bf/gemma-4-E2B-it_E9965.litertlm?download=true",
            sizeBytes = 4369108085L,
            supportsVision = false,
            supportsAudio = false,
        )
        assertTrue("The Exynos build must take the NPU path", ModelData.isLiteRtLmNpuChatModel(entry))
        val file = File(context.filesDir, "models/${entry.localFileName()}")
        if (file.length() != entry.sizeBytes) {
            val started = SystemClock.elapsedRealtime()
            io.ktor.client.HttpClient(io.ktor.client.engine.android.Android).use { client ->
                com.llmhub.llmhub.data.ModelDownloader(client, context).downloadModel(entry).collect { }
            }
            Log.i(TAG, "downloaded ${entry.name} in ${SystemClock.elapsedRealtime() - started} ms")
        }
        assertTrue("download incomplete: ${file.length()} of ${entry.sizeBytes}", file.length() == entry.sizeBytes)

        val service = LiteRtLmInferenceService(context)
        try {
            service.setGenerationParameters(null, 1, 1.0f, 0.0f, null, false, null)
            var started = SystemClock.elapsedRealtime()
            assertTrue("${entry.name} must load on the NPU", service.loadModel(entry, LlmInference.Backend.CPU, null))
            val loadMs = SystemClock.elapsedRealtime() - started
            suspend fun chat(label: String, prompt: String): String {
                val out = StringBuilder()
                started = SystemClock.elapsedRealtime()
                service.generateResponseStreamWithSession(prompt, entry, "gemma4-exynos-test", emptyList(), null, false, emptyList())
                    .collect { out.append(it) }
                Log.i(TAG, "RESULT " + JSONObject().put("soc", Build.SOC_MODEL).put("test", label).put("loadMs", loadMs)
                    .put("replyMs", SystemClock.elapsedRealtime() - started).put("reply", out.toString().take(1500)))
                return out.toString()
            }
            val first = chat("capital", "user: What is the capital of France? Answer in one word.\nassistant:")
            assertTrue("Unexpected answer: $first", first.contains("Paris", ignoreCase = true))
            val story = chat("story", "user: Write a short story of about 150 words about a lighthouse keeper.\nassistant:")
            assertTrue("Story too short: $story", story.split(Regex("\\s+")).size >= 60)
        } finally {
            service.unloadModel()
        }
    }

    private companion object {
        const val TAG = "Gemma4Exynos"
    }
}
