package com.llmhub.llmhub.inference

import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.ModelRequirements
import com.llmhub.llmhub.data.localFileName
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Opt-in physical-device check of an LFM3-1.7B build compiled for this Snapdragon's NPU (litert-torch export with the
 * unified cache, int8 weights, no aux model, so LiteRT-LM 0.20 runs it on its generic compiled-model NPU path). The
 * file must already be at files/models/LFM3-1.7B_Qualcomm_<SM>.litertlm; it is loaded and asked through
 * [LiteRtLmInferenceService] with the chat screen's prompt format. LiteRT-LM's own prefill and decode speeds are logged
 * by the service (tag LiteRtLmInferenceService); the test logs load and reply times (tag Lfm3Npu).
 */
class Lfm3NpuDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun chatsOnTheNpu() = runBlocking {
        val soc = InstrumentationRegistry.getArguments().getString("soc") ?: Build.SOC_MODEL
        val entry = LLMModel(
            name = "LFM3 1.7B NPU (LiteRT-LM)",
            description = "test build",
            url = "https://example.invalid/LFM3-1.7B_Qualcomm_$soc.litertlm",
            category = "text",
            sizeBytes = 0L,
            source = "Test",
            supportsVision = false,
            supportsThinking = true,
            requirements = ModelRequirements(8, 12),
            modelFormat = "litertlm"
        )
        assertTrue("The LFM3 NPU build must take the NPU path", ModelData.isLiteRtLmNpuChatModel(entry))
        val file = File(context.filesDir, "models/${entry.localFileName()}")
        Log.i(TAG, "DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} file=$file size=${file.length()}")
        assumeTrue("Push the build to $file first", file.isFile)

        val service = LiteRtLmInferenceService(context)
        try {
            service.setGenerationParameters(null, 1, 1.0f, 0.0f, null, false, null)
            var started = SystemClock.elapsedRealtime()
            assertTrue("${entry.name} must load on the NPU", service.loadModel(entry, LlmInference.Backend.CPU, null))
            val loadMs = SystemClock.elapsedRealtime() - started
            suspend fun chat(label: String, prompt: String): String {
                val out = StringBuilder()
                started = SystemClock.elapsedRealtime()
                service.generateResponseStreamWithSession(prompt, entry, "lfm3-npu-test", emptyList(), null, false, emptyList())
                    .collect { out.append(it) }
                Log.i(TAG, "RESULT " + JSONObject().put("model", entry.name).put("soc", Build.SOC_MODEL).put("test", label)
                    .put("loadMs", loadMs).put("replyMs", SystemClock.elapsedRealtime() - started).put("reply", out.toString().take(2000)))
                return out.toString()
            }
            val first = chat("capital", "user: What is the capital of France? Answer in one word.\nassistant:")
            assertTrue("Unexpected answer: $first", first.contains("Paris", ignoreCase = true))
            val second = chat("followUp", "user: What is the capital of France? Answer in one word.\n\nassistant: $first\n\n" +
                "user: And what river runs through it? Answer in one word.\nassistant:")
            assertTrue("Unexpected follow-up: $second", second.contains("Seine", ignoreCase = true))
            val story = chat("story", "user: Write a short story of about 150 words about a lighthouse keeper.\nassistant:")
            assertTrue("Story too short: $story", story.split(Regex("\\s+")).size >= 60)
        } finally {
            service.unloadModel()
        }
    }

    /** Answer quality on the NPU build through the app's service: logs each reply (no asserts), thinking off then on. */
    @Test fun qualityProbe() = runBlocking {
        val soc = Build.SOC_MODEL
        val entry = LLMModel(name = "LFM3 1.7B NPU (LiteRT-LM)", description = "test build",
            url = "https://example.invalid/LFM3-1.7B_Qualcomm_$soc.litertlm", category = "text", sizeBytes = 0L, source = "Test",
            supportsVision = false, supportsThinking = true, requirements = ModelRequirements(8, 12), modelFormat = "litertlm")
        assumeTrue(File(context.filesDir, "models/${entry.localFileName()}").isFile)
        val prompts = listOf(
            "user: What river runs through Paris? Answer in one word.\nassistant:",
            "user: What is 17 times 23?\nassistant:",
            "user: Name three planets in our solar system.\nassistant:",
            "user: Translate to French: Good morning, how are you?\nassistant:",
            "user: Write a short story of about 150 words about a lighthouse keeper.\nassistant:",
        )
        for (thinking in listOf(false, true)) {
            val service = LiteRtLmInferenceService(context)
            try {
                service.setGenerationParameters(null, 1, 1.0f, 0.0f, null, thinking, null)
                assertTrue(service.loadModel(entry, LlmInference.Backend.CPU, null))
                for ((i, prompt) in prompts.withIndex()) {
                    if (thinking && i == prompts.lastIndex) continue
                    val out = StringBuilder(); val started = SystemClock.elapsedRealtime()
                    service.generateResponseStreamWithSession(prompt, entry, "lfm3-quality-$thinking-$i", emptyList(), null, false, emptyList())
                        .collect { out.append(it) }
                    Log.i(TAG, "QUALITY thinking=$thinking ms=${SystemClock.elapsedRealtime() - started} q=${prompt.substringAfter("user: ").substringBefore("\n")} " +
                        "a=${out.toString().replace(LiteRtLmInferenceService.SENTINEL_THINK, "[THINK]").replace(LiteRtLmInferenceService.SENTINEL_ENDTHINK, "[/THINK]").replace("\n", " ").take(1200)}")
                }
            } finally {
                service.unloadModel()
            }
        }
    }

    /**
     * Side by side on this phone, thinking off, same questions: LFM3 1.7B Q4_0 GGUF on llama.cpp's Hexagon NPU path
     * (the app's "NPU" choice: GPU backend with device HTP0), then the LiteRT-LM NPU build. Each engine logs its own
     * token speeds (tags LlamaCppInference / LiteRtLmInference); this logs replies and wall times (tag Lfm3Npu, SIDE).
     */
    @Test fun sideBySideWithLlamaCppNpu() = runBlocking {
        val prompts = listOf(
            "user: What river runs through Paris? Answer in one word.\nassistant:",
            "user: What is 17 times 23?\nassistant:",
            "user: Name three planets in our solar system.\nassistant:",
            "user: Translate to French: Good morning, how are you?\nassistant:",
            "user: Write a short story of about 150 words about a lighthouse keeper.\nassistant:",
        )
        val gguf = ModelData.models.first { it.name == "LFM3 1.7B (Q4_0)" }
        val npuBuild = LLMModel(name = "LFM3 1.7B NPU (LiteRT-LM)", description = "test build",
            url = "https://example.invalid/LFM3-1.7B_Qualcomm_${Build.SOC_MODEL}.litertlm", category = "text", sizeBytes = 0L,
            source = "Test", supportsVision = false, supportsThinking = true, requirements = ModelRequirements(8, 12), modelFormat = "litertlm")
        assumeTrue(File(context.filesDir, "models/${gguf.localFileName()}").isFile && File(context.filesDir, "models/${npuBuild.localFileName()}").isFile)
        suspend fun runAll(label: String, service: InferenceService, model: LLMModel) {
            for ((i, prompt) in prompts.withIndex()) {
                val out = StringBuilder(); var firstMs = -1L; val started = SystemClock.elapsedRealtime()
                service.generateResponseStreamWithSession(prompt, model, "lfm3-side-$label-$i", emptyList(), null, false, emptyList())
                    .collect { if (firstMs < 0 && it.isNotBlank()) firstMs = SystemClock.elapsedRealtime() - started; out.append(it) }
                Log.i(TAG, "SIDE engine=$label firstMs=$firstMs totalMs=${SystemClock.elapsedRealtime() - started} " +
                    "q=${prompt.substringAfter("user: ").substringBefore("\n")} a=${out.toString().replace("\n", " ").take(300)}")
            }
        }
        val llama = LlamaCppInferenceService(context)
        try {
            llama.setGenerationParameters(null, 1, 1.0f, 0.0f, null, false, 2048) // context 2048, as the LiteRT build
            val started = SystemClock.elapsedRealtime()
            assertTrue("GGUF must load on the NPU", llama.loadModel(gguf, LlmInference.Backend.GPU, false, false, "HTP0"))
            Log.i(TAG, "SIDE engine=llama.cpp-NPU loadMs=${SystemClock.elapsedRealtime() - started}")
            runAll("llama.cpp-NPU", llama, gguf)
        } finally {
            llama.unloadModel()
        }
        val litert = LiteRtLmInferenceService(context)
        try {
            litert.setGenerationParameters(null, 1, 1.0f, 0.0f, null, false, null)
            val started = SystemClock.elapsedRealtime()
            assertTrue(litert.loadModel(npuBuild, LlmInference.Backend.CPU, null))
            Log.i(TAG, "SIDE engine=LiteRT-NPU loadMs=${SystemClock.elapsedRealtime() - started}")
            runAll("LiteRT-NPU", litert, npuBuild)
        } finally {
            litert.unloadModel()
        }
    }

    /** Debug: the raw LiteRT-LM stream (text parts and channels) for one prompt, on the same NPU engine settings. */
    @OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
    @Test fun rawStream() = runBlocking {
        // -e backend cpu|gpu runs the uncompiled export (files/models/LFM3-1.7B_export.litertlm) there for comparison.
        val other = InstrumentationRegistry.getArguments().getString("backend") // "cpu" or "gpu": the uncompiled export
        val cpu = other != null
        val file = File(context.filesDir, if (cpu) "models/LFM3-1.7B_export.litertlm" else "models/LFM3-1.7B_Qualcomm_${Build.SOC_MODEL}.litertlm")
        assumeTrue("Push the build to $file first", file.isFile)
        val config = com.google.ai.edge.litertlm.EngineConfig(
            modelPath = file.absolutePath,
            backend = if (other == "gpu") com.google.ai.edge.litertlm.Backend.GPU() else if (cpu) com.google.ai.edge.litertlm.Backend.CPU() else com.google.ai.edge.litertlm.Backend.NPU(LiteRtLmNpu.libraryDir(context)),
            cacheDir = context.cacheDir.path
        )
        Log.i(TAG, "RAW backend=${other ?: "npu"} file=${file.name}")
        com.google.ai.edge.litertlm.ExperimentalFlags.enableBenchmark = true
        val engine = com.google.ai.edge.litertlm.Engine(config)
        engine.initialize()
        try {
            for (thinking in listOf(false, true)) {
                val conv = engine.createConversation(com.google.ai.edge.litertlm.ConversationConfig(
                    samplerConfig = com.google.ai.edge.litertlm.SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                    thinkingConfig = com.google.ai.edge.litertlm.ThinkingConfig(enableThinking = thinking)
                ))
                try {
                    val text = StringBuffer(); val channels = StringBuffer()
                    val done = java.util.concurrent.CountDownLatch(1)
                    var chunks = 0
                    conv.sendMessageAsync(com.google.ai.edge.litertlm.Contents.of("What is the capital of France? Answer in one word."),
                        object : com.google.ai.edge.litertlm.MessageCallback {
                            override fun onMessage(message: com.google.ai.edge.litertlm.Message) {
                                text.append(message.contents.contents.filterIsInstance<com.google.ai.edge.litertlm.Content.Text>().joinToString("") { it.text })
                                message.channels?.forEach { e -> if (e.value.isNotEmpty()) channels.append("[${e.key}]").append(e.value) }
                                if (++chunks == 40) runCatching { conv.cancelProcess() }
                            }
                            override fun onDone() { done.countDown() }
                            override fun onError(throwable: Throwable) { text.append(" <ERROR ${throwable.message?.take(200)}>"); done.countDown() }
                        })
                    done.await(5, java.util.concurrent.TimeUnit.MINUTES)
                    val info = conv.getBenchmarkInfo()
                    Log.i(TAG, "RAW thinking=$thinking text=<${text}> channels=<${channels}> prefill=${info.lastPrefillTokenCount}@" +
                        "${info.lastPrefillTokensPerSecond} decode=${info.lastDecodeTokenCount}@${info.lastDecodeTokensPerSecond}")
                } finally {
                    conv.close()
                }
            }
        } finally {
            engine.close()
        }
    }

    private companion object {
        const val TAG = "Lfm3Npu"
    }
}
