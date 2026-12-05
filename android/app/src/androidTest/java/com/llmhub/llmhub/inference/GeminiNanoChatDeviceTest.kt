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

    @Test fun chat() = runBlocking<Unit> {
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
                // -e maxTokens 4096 sends a reply length, as AI Chat does; without it AICore uses its own default.
                val maxTokens = InstrumentationRegistry.getArguments().getString("maxTokens")?.toInt()
                service.setGenerationParameters(maxTokens, null, null, 0.2f, null, false, null)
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

    /**
     * The Agent's tools through Gemini Nano's own function calling: each request must come back as a structured call
     * ("<tool_call>{json}</tool_call>", the form the Agent parses) to the right tool with the right argument.
     */
    @Test fun agentTools() = runBlocking<Unit> {
        val model = ModelData.models.first { GeminiNano.isGeminiNano(it) }
        ActivityScenario.launch(MainActivity::class.java).use {
            assertEquals(FeatureStatus.AVAILABLE, GeminiNano.status())
            val service = UnifiedInferenceService(context)
            try {
                service.setGenerationParameters(null, 40, 0.95f, 0.2f, null, false, null)
                assertTrue("Gemini Nano must load", service.loadModel(model, null, false, false, null))
                service.setGeminiNanoTools(com.llmhub.llmhub.agent.GeminiNanoAgentTools.declarations(emptyList()))
                val cases = listOf(
                    Triple("What's the weather like in Tokyo today?", "check_weather", "tokyo"),
                    Triple("What is 15 * 8?", "calculate_math", "15"),
                    Triple("Find a coffee shop near me", "show_map", "coffee"),
                )
                for ((request, tool, argument) in cases) {
                    val prompt = "You are an AI Agent on the user's phone with device tools. Today's date is 2026-12-06.\n" +
                        "When the user asks for something a tool can do, call that tool instead of answering in text.\n\n" +
                        "User Request: $request"
                    val reply = chat(service, model, "tool-$tool", prompt)
                    val call = Regex("<tool_call>(.*?)</tool_call>", RegexOption.DOT_MATCHES_ALL).find(reply)?.groupValues?.get(1)
                    assertTrue("No tool call for \"$request\": $reply", call != null)
                    val json = JSONObject(call!!)
                    assertEquals("Wrong tool for \"$request\"", tool, json.getString("name"))
                    assertTrue("Wrong arguments for \"$request\": $call", json.getJSONObject("arguments").toString().contains(argument, ignoreCase = true))
                }
            } finally {
                service.setGeminiNanoTools(null)
                service.unloadModel()
            }
        }
    }

    /**
     * AICore is asked about Gemini Nano only on the first launch and on Settings > Sync downloaded models: model lists
     * after the first read the record. Each AICore ask logs "Gemini Nano feature status" (tag GeminiNano); the steps
     * log STEP lines so the asks can be counted between them.
     */
    @Test fun checksOnlyFirstLaunchAndSync() = runBlocking<Unit> {
        // A first launch: nothing checked or recorded yet.
        context.getSharedPreferences("gemini_nano", android.content.Context.MODE_PRIVATE).edit().clear().commit()
        com.llmhub.llmhub.data.DownloadedModelsRecord.set(context, GeminiNano.NAME, false)
        Log.i(TAG, "STEP firstList")
        val first = com.llmhub.llmhub.data.ModelAvailabilityProvider.loadAvailableModels(context)
        Log.i(TAG, "STEP secondList")
        val second = com.llmhub.llmhub.data.ModelAvailabilityProvider.loadAvailableModels(context)
        Log.i(TAG, "STEP thirdList")
        com.llmhub.llmhub.data.ModelAvailabilityProvider.loadAvailableModels(context)
        Log.i(TAG, "STEP sync")
        com.llmhub.llmhub.data.ModelAvailabilityProvider.syncWithFiles(context)
        Log.i(TAG, "STEP done")
        val offered = GeminiNano.status() != FeatureStatus.UNAVAILABLE
        result("checks", JSONObject().put("offered", offered)
            .put("listedFirst", first.any { GeminiNano.isGeminiNano(it) })
            .put("listedSecond", second.any { GeminiNano.isGeminiNano(it) }))
        assertEquals(offered, first.any { GeminiNano.isGeminiNano(it) })
        assertEquals(offered, second.any { GeminiNano.isGeminiNano(it) })
    }

    /** AI Models' status check saves whether this phone's Gemini Nano does function calling (the Agent lists it only then). */
    @Test fun functionCallingSaved() = runBlocking<Unit> {
        val status = GeminiNano.status(context)
        val saved = GeminiNano.supportsFunctionCalling(context)
        result("functionCallingSaved", JSONObject().put("status", status).put("functionCalling", saved))
        if (status == FeatureStatus.UNAVAILABLE) assertFalse("No Gemini Nano, so no Agent entry", saved)
    }

    /** What this phone's Gemini Nano offers (a read-only capability lookup: nothing is generated). */
    @Test fun features() = runBlocking<Unit> {
        val client = com.google.mlkit.genai.prompt.Generation.getClient()
        try {
            val names = mapOf(
                com.google.mlkit.genai.prompt.Feature.SYSTEM_PROMPT to "systemPrompt",
                com.google.mlkit.genai.prompt.Feature.THINKING_MODE to "thinking",
                com.google.mlkit.genai.prompt.Feature.PREFIX_CACHING to "prefixCaching",
                com.google.mlkit.genai.prompt.Feature.STRUCTURED_OUTPUT to "structuredOutput",
                com.google.mlkit.genai.prompt.Feature.FUNCTION_CALLING to "functionCalling",
            )
            val available = client.getAvailableFeatures()
            result("features", JSONObject().put("status", client.checkStatus())
                .put("base", runCatching { client.getBaseModelName() }.getOrNull())
                .put("tokenLimit", runCatching { client.getTokenLimit() }.getOrNull())
                .put("available", available.map { names[it] ?: it.toString() }.joinToString(",")))
        } finally {
            client.close()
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
