package com.llmhub.llmhub.inference

import android.app.ActivityManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Build
import android.os.Process
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.imagegen.OnDeviceFixtures
import com.llmhub.llmhub.viewmodels.LiveCameraViewModel
import com.llmhub.llmhub.viewmodels.VibeVoiceViewModel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Opt-in physical-device check of the LFM3 speech models through the app's routing (UnifiedInferenceService +
 * LlamaCppVoiceSession, as VibeVoice and Live Camera use them): spoken questions (androidTest/assets/lfm3voice, made
 * with macOS `say`) go in as audio, and the reply comes back as text and 24 kHz speech. The reply's speech is written
 * down again by the model to check it says what the text says. Models are fetched on the device from the pinned
 * catalog URLs (SHA-256 checked). Results go to logcat (tag LlamaCppVoice). Run one test at a time with
 * `-e class ...LlamaCppVoiceDeviceTest#<name>`; `-e backend gpu` loads on the GPU.
 */
class LlamaCppVoiceDeviceTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private val arguments = InstrumentationRegistry.getArguments()
    private val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
    private val audioModel = ModelData.models.first { it.name == "LFM3 Audio 2B (Q4_0)" }
    private val audioProjector = ModelData.models.first { it.name == "LFM3 Audio 2B (Audio Projector, Q8_0)" }
    private val omniModel = ModelData.models.first { it.name == "LFM3 Omni 2B (Q4_0)" }
    private val omniProjector = ModelData.models.first { it.name == "LFM3 Omni 2B (Vision Projector, Q8_0)" }
    // `-e backend gpu` (OpenCL), `-e backend htp` (llama.cpp on the Hexagon NPU, device HTP0), else CPU.
    private val backend = if (arguments.getString("backend") in setOf("gpu", "htp")) LlmBackend.GPU else LlmBackend.CPU
    private val deviceId = if (arguments.getString("backend") == "htp") "dev0" else null

    @Before fun setUp() {
        DeviceInfo.init(context)
        Log.i(TAG, "DEVICE ${Build.MANUFACTURER} ${Build.MODEL} soc=${DeviceInfo.getDeviceSoc()} backend=$backend")
    }

    /** VibeVoice with LFM3 Audio: three spoken turns; the later ones must remember the first. */
    @Test fun audioConversation() = runBlocking {
        fetch(audioModel, "112e4acb79be79dcd8df5749495614817e51c064cd9ca576aead02b64b2b7584")
        fetch(audioProjector, "2b6648b1fd48af16aa0877b0592b144d15070783673e038a379fdbc51d40e365")
        // `-e system card`: the model card's voice chat prompt alone, to compare with VibeVoice's.
        val prompt = when (arguments.getString("system")) {
            "card" -> "Respond with interleaved text and audio."
            "noecho" -> VibeVoiceViewModel.VIBEVOICE_SPEECH_SYSTEM_PROMPT.replace("Respond with",
                "Reply to what the user says; never repeat their words back. Respond with")
            else -> VibeVoiceViewModel.VIBEVOICE_SPEECH_SYSTEM_PROMPT
        }
        val (service, session) = open(audioModel, vision = false, prompt)
        try {
            turn(session, "name_fruit")
            val fruit = turn(session, "ask_fruit")
            assertTrue("The reply must remember the fruit: $fruit", fruit.contains("mango", ignoreCase = true))
            val name = turn(session, "ask_name")
            assertTrue("The reply must remember the name: $name", name.contains("daniel", ignoreCase = true))
        } finally {
            session.close()
            service.unloadModel()
        }
    }

    /** Transcriber with LFM3 Audio (`-e model omni` for Omni): every test clip in one recording, written down at once. */
    @Test fun transcribe() = runBlocking {
        val omni = arguments.getString("model") == "omni"
        if (omni) fetchOmni() else {
            fetch(audioModel, "112e4acb79be79dcd8df5749495614817e51c064cd9ca576aead02b64b2b7584")
            fetch(audioProjector, "2b6648b1fd48af16aa0877b0592b144d15070783673e038a379fdbc51d40e365")
        }
        val (service, session) = open(if (omni) omniModel else audioModel, vision = false, "")
        try {
            val silence = FloatArray(8000)
            val clips = listOf("name_fruit", "ask_fruit", "ask_name", "ask_color", "ask_shape")
            val pcm = clips.flatMap { asset(it).toList() + silence.toList() }.toFloatArray()
            // `-e repeat 2`: the same recording again in the same session (first use after load vs later).
            repeat((arguments.getString("repeat")?.toIntOrNull() ?: 1) - 1) {
                val t = System.currentTimeMillis()
                session.transcribe(pcm)
                Log.i(TAG, "TRANSCRIBE earlier pass in ${System.currentTimeMillis() - t} ms")
            }
            val pieces = ArrayList<String>()
            val start = System.currentTimeMillis()
            var firstPieceMs = -1L
            val text = session.transcribe(pcm) { piece ->
                if (firstPieceMs < 0) firstPieceMs = System.currentTimeMillis() - start
                pieces.add(piece)
            }.orEmpty()
            Log.i(TAG, "TRANSCRIBE ${pcm.size / 16000.0} s in ${System.currentTimeMillis() - start} ms, first text after $firstPieceMs ms, " +
                "${pieces.size} pieces: '$text' pss=${pssMb()} MB")
            assertTrue("Transcript must have the words: $text", text.contains("mango", true) && text.contains("Daniel", true) &&
                text.contains("shape", true))
            assertTrue("Text must stream", pieces.size > 5)
        } finally {
            session.close()
            service.unloadModel()
        }
    }

    /**
     * AI Chat with spoken input (text reply), through the chat call the screen uses: LFM3 Audio hears a question; with
     * `-e model omni`, LFM3 Omni gets a red circle image and a spoken question about it. Thinking off.
     */
    @Test fun chatAudio() = runBlocking {
        val omni = arguments.getString("model") == "omni"
        if (omni) fetchOmni() else {
            fetch(audioModel, "112e4acb79be79dcd8df5749495614817e51c064cd9ca576aead02b64b2b7584")
            fetch(audioProjector, "2b6648b1fd48af16aa0877b0592b144d15070783673e038a379fdbc51d40e365")
        }
        val model = if (omni) omniModel else audioModel
        val service = UnifiedInferenceService(context)
        service.setGenerationParameters(null, null, null, null, enableThinking = false, contextWindow = 4096)
        service.loadModel(model, backend, disableVision = !omni, disableAudio = false, deviceId = null)
        try {
            val question = if (omni) "ask_color" else "ask_capital"
            val wav = instrumentation.context.assets.open("lfm3voice/$question.wav").readBytes()
            val images = if (omni) listOf(Bitmap.createBitmap(512, 384, Bitmap.Config.ARGB_8888).also { bmp ->
                Canvas(bmp).apply { drawColor(Color.rgb(235, 235, 230)); drawCircle(256f, 192f, 120f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.RED }) }
            }) else emptyList()
            val start = System.currentTimeMillis()
            val reply = StringBuilder()
            service.generateResponseStreamWithSession("user: ", model, "chat-audio-test", images, wav, false, emptyList()).collect { reply.append(it) }
            Log.i(TAG, "CHAT ${model.name} reply='${reply.toString().trim()}' in ${System.currentTimeMillis() - start} ms pss=${pssMb()} MB")
            val expected = if (omni) "red" else "paris"
            assertTrue("The reply must answer the spoken question: $reply", reply.contains(expected, ignoreCase = true))
        } finally {
            service.unloadModel()
        }
    }

    /**
     * Transcriber's live mode with LFM3 Audio (LiveASR): the test clips fed in 100 ms microphone chunks in real time;
     * text must arrive while audio is still going in.
     */
    @Test fun liveTranscribe() = runBlocking {
        fetch(audioModel, "112e4acb79be79dcd8df5749495614817e51c064cd9ca576aead02b64b2b7584")
        fetch(audioProjector, "2b6648b1fd48af16aa0877b0592b144d15070783673e038a379fdbc51d40e365")
        val (service, session) = open(audioModel, vision = false, "")
        try {
            val silence = FloatArray(8000)
            val pcm = listOf("name_fruit", "ask_fruit", "ask_name").flatMap { asset(it).toList() + silence.toList() }.toFloatArray()
            val start = System.currentTimeMillis()
            var firstTextMs = -1L
            var piecesWhileSpeaking = 0
            var feeding = true
            val live = session.startLiveTranscription(this) { _ ->
                if (firstTextMs < 0) firstTextMs = System.currentTimeMillis() - start
                if (feeding) piecesWhileSpeaking++
            }
            val chunk = 1600
            var i = 0
            while (i < pcm.size) {
                val part = pcm.copyOfRange(i, minOf(i + chunk, pcm.size))
                val bytes = java.nio.ByteBuffer.allocate(part.size * 2).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                part.forEach { bytes.putShort((it.coerceIn(-1f, 1f) * 32767).toInt().toShort()) }
                live.feed(bytes.array())
                kotlinx.coroutines.delay(100)
                i += chunk
            }
            feeding = false
            val stopAt = System.currentTimeMillis()
            val text = live.finish()
            Log.i(TAG, "LIVE ${pcm.size / 16000.0} s fed in real time, first text after $firstTextMs ms, $piecesWhileSpeaking pieces while " +
                "speaking, final ${System.currentTimeMillis() - stopAt} ms after the end: '$text' pss=${pssMb()} MB")
            assertTrue("Text arrives while speaking", piecesWhileSpeaking > 3)
            assertTrue("Live transcript: $text", text.contains("mango", true) && text.contains("Daniel", true))
        } finally {
            session.close()
            service.unloadModel()
        }
    }

    /**
     * Live Camera's speed with the model and its Audio Backend on the CPU or the GPU (Vulkan on Mali, BrowserStack's
     * MediaTek, Tensor and Exynos phones): the load, the warm-up and two spoken turns, each logged with its reply time
     * for the seconds of speech (TURN ... timing=). No answer checks.
     */
    @Test fun omniSpeedCpuCpu() = omniSpeed(LlmBackend.CPU, SpeechProjectorBackend.CPU)
    @Test fun omniSpeedGpuCpu() = omniSpeed(LlmBackend.GPU, SpeechProjectorBackend.CPU)
    @Test fun omniSpeedGpuGpu() = omniSpeed(LlmBackend.GPU, SpeechProjectorBackend.GPU)
    @Test fun omniSpeedCpuGpu() = omniSpeed(LlmBackend.CPU, SpeechProjectorBackend.GPU)
    /** Without the warm-up: is the first turn after loading slower than the second on this chip? */
    @Test fun omniSpeedCpuCpuNoWarmup() = omniSpeed(LlmBackend.CPU, SpeechProjectorBackend.CPU, warmUp = false)
    @Test fun omniSpeedGpuCpuNoWarmup() = omniSpeed(LlmBackend.GPU, SpeechProjectorBackend.CPU, warmUp = false)

    private fun omniSpeed(llm: LlmBackend, audio: SpeechProjectorBackend, warmUp: Boolean = true) = runBlocking<Unit> {
        fetchOmni()
        val service = UnifiedInferenceService(context)
        service.setGenerationParameters(null, null, null, null, enableThinking = null, contextWindow = 8192)
        service.setNextSpeechProjectorBackend(audio)
        val start = System.currentTimeMillis()
        service.loadModel(omniModel, llm, disableVision = false, disableAudio = false, deviceId = null)
        val session = service.openVoiceSession(LiveCameraViewModel.SYSTEM_PROMPT)
        assertNotNull("Omni must open a voice session", session)
        Log.i(TAG, "SPEED $llm/$audio loaded on ${service.getCurrentlyLoadedBackend()} in ${System.currentTimeMillis() - start} ms, pss=${pssMb()} MB")
        try {
            val warm = System.currentTimeMillis()
            if (warmUp) session!!.warmUp(LiveCameraViewModel.FRAME_EDGE * 3 / 4, LiveCameraViewModel.FRAME_EDGE)
            Log.i(TAG, "SPEED $llm/$audio warm-up ${if (warmUp) "${System.currentTimeMillis() - warm} ms" else "skipped"}")
            turn(session!!, "ask_capital", listOf(frame(Color.RED, circle = true)), transcribeReply = false)
            turn(session, "ask_fruit", listOf(frame(Color.BLUE, circle = false)), transcribeReply = false)
        } finally {
            session?.close()
            service.unloadModel()
        }
    }

    /**
     * Live Camera with LFM3 Omni: it must answer what the user says, not describe the frame. Questions that have nothing
     * to do with the picture (the capital of France; a fruit named in an earlier turn), each with a camera frame.
     */
    @Test fun omniCameraListens() = runBlocking<Unit> {
        fetchOmni()
        val (service, session) = open(omniModel, vision = true, LiveCameraViewModel.SYSTEM_PROMPT)
        // Like LiveCameraViewModel after its load: the warm-up on a dummy upright frame.
        session.warmUp(LiveCameraViewModel.FRAME_EDGE * 3 / 4, LiveCameraViewModel.FRAME_EDGE)
        try {
            val capital = turn(session, "ask_capital", listOf(frame(Color.RED, circle = true)))
            turn(session, "name_fruit", listOf(frame(Color.BLUE, circle = false)))
            val fruit = turn(session, "ask_fruit", listOf(frame(Color.RED, circle = true)))
            assertTrue("The reply must answer the question: $capital", capital.contains("paris", ignoreCase = true))
            assertTrue("The reply must remember the fruit: $fruit", fruit.contains("mango", ignoreCase = true))
            // The back camera shows what the user is looking at: the answer is "You are looking at", not "I am".
            val looking = turn(session, "what_looking", listOf(frame(Color.RED, circle = true)))
            assertTrue("It answers as you, not as itself: $looking", looking.contains("you", ignoreCase = true) &&
                listOf("i am looking", "i'm looking", "i see").none { looking.contains(it, ignoreCase = true) })
            // Second person: the front camera shows the user, and it talks to them as "you", not about "the man".
            session.restart(LiveCameraViewModel.SYSTEM_PROMPT, emptyList())
            val third = listOf("the person", "the user", "this person", "a person", "the man", "a man", "the woman", " he ", " she ", " his ", " her ")
            val seen = turn(session, "see_me", listOf(face()))
            val shirt = turn(session, "shirt_color", listOf(face()))
            for (reply in listOf(seen, shirt)) {
                assertTrue("Second person, not third: $reply", third.none { " $reply ".contains(it, ignoreCase = true) })
            }
            assertTrue("It talks to the user as you: $seen", seen.contains("you", ignoreCase = true))
        } finally {
            session.close()
            service.unloadModel()
        }
    }

    /** Live Camera with LFM3 Omni: a spoken question about a camera frame, then another about a new frame. */
    @Test fun omniCamera() = runBlocking {
        fetchOmni()
        val (service, session) = open(omniModel, vision = true, LiveCameraViewModel.SYSTEM_PROMPT)
        try {
            val color = turn(session, "ask_color", listOf(frame(Color.RED, circle = true)))
            assertTrue("The reply must name the colour: $color", color.contains("red", ignoreCase = true))
            val shape = turn(session, "ask_shape", listOf(frame(Color.BLUE, circle = false)))
            assertTrue("The reply must name the shape: $shape", shape.contains("square", ignoreCase = true) ||
                shape.contains("rectangle", ignoreCase = true))
        } finally {
            session.close()
            service.unloadModel()
        }
    }

    /** Latency of a Live Camera turn with 1, 2 and 4 frames (each in a fresh conversation). */
    @Test fun omniFrameCountLatency() = runBlocking {
        fetchOmni()
        val (service, session) = open(omniModel, vision = true, LiveCameraViewModel.SYSTEM_PROMPT)
        try {
            for (count in listOf(1, 2, 4)) {
                session.clear()
                val frames = (0 until count).map { frame(if (it % 2 == 0) Color.RED else Color.rgb(200, 0, 0), circle = true) }
                turn(session, "ask_color", frames, transcribeReply = false)
                Log.i(TAG, "FRAMES $count timing=${session.lastTiming} pss=${pssMb()} MB")
            }
        } finally {
            session.close()
            service.unloadModel()
        }
    }

    private fun fetchOmni() {
        fetch(omniModel, "6d2273a383b92dd7c5db0eb4c8dfeae13e805b485a6621c4b391ae179c2b5f28")
        fetch(omniProjector, "8a25f9d1931244429de404fccacfb7fb933970a36aa5688d2f5069f29c6b27b1")
    }

    private fun fetch(model: LLMModel, sha256: String) =
        OnDeviceFixtures.download(File(modelsDir, model.localFileName()), model.url, sha256)

    private suspend fun open(model: LLMModel, vision: Boolean, systemPrompt: String): Pair<UnifiedInferenceService, LlamaCppVoiceSession> {
        val service = UnifiedInferenceService(context)
        service.setGenerationParameters(null, null, null, null, enableThinking = null, contextWindow = 8192)
        val start = System.currentTimeMillis()
        // `-e audio cpu|gpu|npu`: Live Camera's Audio Backend (where the speech projector runs).
        arguments.getString("audio")?.let { service.setNextSpeechProjectorBackend(SpeechProjectorBackend.valueOf(it.uppercase())) }
        service.loadModel(model, backend, disableVision = !vision, disableAudio = false, deviceId = deviceId)
        val session = service.openVoiceSession(systemPrompt)
        assertNotNull("${model.name} must open a voice session (projector loaded)", session)
        Log.i(TAG, "LOADED ${model.name} on ${service.getCurrentlyLoadedBackend()} in ${System.currentTimeMillis() - start} ms, pss=${pssMb()} MB")
        return service to session!!
    }

    /** One spoken turn; returns the reply's text. */
    private suspend fun turn(
        session: LlamaCppVoiceSession,
        question: String,
        frames: List<LlamaCppVoiceSession.Frame> = emptyList(),
        transcribeReply: Boolean = true,
    ): String {
        val pcm = asset(question)
        val text = StringBuilder()
        val speech = ArrayList<Float>()
        session.respond(pcm, frames).collect { event ->
            when (event) {
                is LlamaCppVoiceSession.Event.Text -> text.append(event.text)
                is LlamaCppVoiceSession.Event.Audio -> event.pcm.forEach { speech.add(it) }
            }
        }
        val heard = session.transcribe(pcm)
        val spoken = if (transcribeReply && speech.isNotEmpty()) session.transcribe(resample(speech.toFloatArray(), session.sampleRate, 16000)) else null
        Log.i(TAG, "TURN $question frames=${frames.size} heard='$heard' reply='${text.toString().trim()}' " +
            "speech=${"%.1f".format(speech.size / session.sampleRate.toDouble())} s spoken='$spoken' timing=${session.lastTiming} pss=${pssMb()} MB")
        assertTrue("The reply must have speech", speech.isNotEmpty())
        return text.toString()
    }

    private fun asset(name: String): FloatArray {
        val bytes = instrumentation.context.assets.open("lfm3voice/$name.wav").readBytes()
        // PCM16 mono 16 kHz WAV: find the data chunk.
        var offset = 12
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        while (offset + 8 <= bytes.size) {
            val id = String(bytes, offset, 4)
            val size = buffer.getInt(offset + 4)
            if (id == "data") {
                val count = minOf(size, bytes.size - offset - 8) / 2
                return FloatArray(count) { buffer.getShort(offset + 8 + it * 2) / 32768f }
            }
            offset += 8 + size
        }
        error("No audio in $name")
    }

    private fun resample(pcm: FloatArray, from: Int, to: Int): FloatArray {
        val n = (pcm.size.toLong() * to / from).toInt()
        return FloatArray(n) { i ->
            val x = i.toDouble() * from / to
            val j = x.toInt().coerceAtMost(pcm.size - 1)
            val k = (j + 1).coerceAtMost(pcm.size - 1)
            (pcm[j] + (pcm[k] - pcm[j]) * (x - j)).toFloat()
        }
    }

    /** A camera-like frame (512x384, or `-e edge 384` for 384x288) with one coloured shape on a light background. */
    private fun frame(color: Int, circle: Boolean): LlamaCppVoiceSession.Frame {
        val w = arguments.getString("edge")?.toIntOrNull() ?: 512
        val h = w * 3 / 4
        val k = w / 512f
        val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(bitmap).apply {
            drawColor(Color.rgb(235, 235, 230))
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { this.color = color }
            if (circle) drawCircle(256f * k, 192f * k, 120f * k, paint) else drawRect(146f * k, 82f * k, 366f * k, 302f * k, paint)
        }
        val argb = IntArray(w * h)
        bitmap.getPixels(argb, 0, w, 0, 0, w, h)
        val rgb = ByteArray(argb.size * 3)
        for (i in argb.indices) {
            rgb[i * 3] = (argb[i] shr 16).toByte(); rgb[i * 3 + 1] = (argb[i] shr 8).toByte(); rgb[i * 3 + 2] = argb[i].toByte()
        }
        return LlamaCppVoiceSession.Frame(rgb, w, h)
    }

    /** A drawn face and shoulders, standing in for the user on the front camera. */
    private fun face(): LlamaCppVoiceSession.Frame {
        val w = arguments.getString("edge")?.toIntOrNull() ?: 512
        val h = w * 3 / 4
        val k = w / 512f
        val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        Canvas(bitmap).apply {
            drawColor(Color.rgb(204, 217, 230))
            val p = Paint(Paint.ANTI_ALIAS_FLAG)
            p.color = Color.rgb(51, 89, 178); drawOval(136f * k, 280f * k, 376f * k, 480f * k, p)
            p.color = Color.rgb(237, 194, 158); drawOval(186f * k, 90f * k, 326f * k, 270f * k, p)
            p.color = Color.rgb(64, 38, 26); drawOval(180f * k, 70f * k, 332f * k, 140f * k, p)
            p.color = Color.BLACK; drawCircle(229f * k, 167f * k, 7f * k, p); drawCircle(283f * k, 167f * k, 7f * k, p)
            p.color = Color.rgb(178, 64, 64); p.style = Paint.Style.STROKE; p.strokeWidth = 5f * k
            drawArc(228f * k, 177f * k, 284f * k, 233f * k, 17f, 146f, false, p)
        }
        val argb = IntArray(w * h)
        bitmap.getPixels(argb, 0, w, 0, 0, w, h)
        val rgb = ByteArray(argb.size * 3)
        for (i in argb.indices) {
            rgb[i * 3] = (argb[i] shr 16).toByte(); rgb[i * 3 + 1] = (argb[i] shr 8).toByte(); rgb[i * 3 + 2] = argb[i].toByte()
        }
        return LlamaCppVoiceSession.Frame(rgb, w, h)
    }

    private fun pssMb(): Int {
        val am = context.getSystemService(ActivityManager::class.java)
        return am.getProcessMemoryInfo(intArrayOf(Process.myPid()))[0].totalPss / 1024
    }

    companion object {
        private const val TAG = "LlamaCppVoice"
    }
}
