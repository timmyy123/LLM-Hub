package com.llmhub.llmhub.inference

import android.net.Uri
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.data.takesVideo
import com.llmhub.llmhub.utils.VideoSampler
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * AI Chat's video input, as the chat sends it (VideoSampler.forModel and generateResponseStreamWithSession through
 * UnifiedInferenceService), for the video models already downloaded on the device: LFM3 Omni (GGUF, on the NPU where
 * there is one) and Gemma 4 / Gemma 3n (LiteRT-LM, GPU). Nothing is downloaded or deleted. The video (assets/
 * chat_test_video.mp4) is 8 s: a red circle for 4 s, then a blue square, with "The secret word is banana." spoken from 1 s.
 * Logs CHAT_VIDEO lines with each reply and its timing.
 */
class ChatVideoDeviceTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext

    @Test fun chatVideo() = runBlocking<Unit> {
        DeviceInfo.init(context)
        val video = File(context.cacheDir, "chat_test_video.mp4")
        instrumentation.context.assets.open("chat_test_video.mp4").use { input -> video.outputStream().use { input.copyTo(it) } }
        val modelsDir = File(context.filesDir, "models")
        // `-e model <name>`: only that model.
        val only = InstrumentationRegistry.getArguments().getString("model")
        val models = ModelData.models.filter { model ->
            model.takesVideo() && File(modelsDir, model.localFileName()).isFile &&
                (model.name == "LFM3 Omni 2B (Q4_0)" || model.modelFormat == "litertlm") && (only == null || model.name == only)
        }
        Log.i(TAG, "CHAT_VIDEO models ${models.map { it.name }}")
        assertTrue("No downloaded video model", models.isNotEmpty())
        val failures = mutableListOf<String>()
        try {
            for (model in models) failures += ask(model, Uri.fromFile(video))
        } finally {
            video.delete()
        }
        failures.forEach { Log.e(TAG, "CHAT_VIDEO failure: $it") }
    }

    private suspend fun ask(model: LLMModel, video: Uri): List<String> {
        val service = UnifiedInferenceService(context)
        service.setGenerationParameters(null, null, null, null, enableThinking = false, contextWindow = 8192)
        val npu = model.modelFormat == "gguf" && DeviceInfo.isLlamaCppHexagonSupported()
        val loadStart = System.currentTimeMillis()
        val loaded = service.loadModel(model, LlmBackend.GPU, disableVision = false, disableAudio = false,
            deviceId = if (npu) "dev0" else null)
        if (!loaded) return listOf("${model.name}: load failed")
        Log.i(TAG, "CHAT_VIDEO ${model.name} loaded on ${service.getCurrentlyLoadedBackend()}${if (npu) " (NPU)" else ""} " +
            "in ${System.currentTimeMillis() - loadStart} ms")
        try {
            // As the chat sends it: LiteRT-LM gets the note that its images are one video's frames (ChatViewModel).
            val asked = "What shapes and colors appear in this video, in order? What secret word is spoken?"
            val question = if (model.modelFormat == "litertlm")
                "The images are frames of one video, one per second from the start, in order.\n\n$asked" else asked
            val started = System.currentTimeMillis()
            val input = VideoSampler.forModel(context, video, model, hearSound = true)
            val prepared = System.currentTimeMillis() - started
            var firstToken = -1L
            val reply = StringBuilder()
            service.generateResponseStreamWithSession(
                "user: $question\nassistant:", model, "chat_video_test", input.frames, input.audio,
                webSearchEnabled = false, imagePaths = input.paths,
            ).collect { piece ->
                if (firstToken < 0 && piece.isNotEmpty()) firstToken = System.currentTimeMillis() - started
                reply.append(piece)
            }
            val text = reply.toString().replace("\n", " ")
            Log.i(TAG, "CHAT_VIDEO ${model.name}: video ready ${prepared} ms, first token $firstToken ms, total " +
                "${System.currentTimeMillis() - started} ms, reply: ${text.take(400)}")
            return buildList {
                for (word in listOf("red", "blue")) if (!text.contains(word, ignoreCase = true)) add("${model.name} did not mention $word")
                if (!text.contains("banana", ignoreCase = true)) add("${model.name} did not hear the secret word")
            }
        } finally {
            service.unloadModel()
        }
    }

    companion object {
        private const val TAG = "ChatVideoTest"
    }
}
