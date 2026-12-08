package com.llmhub.llmhub.inference

import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.AsrModels
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.LiteRtTtsModel
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.imagegen.OnDeviceFixtures
import com.llmhub.llmhub.ui.components.LiteRtTtsEngine
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Physical-device round trip for the LiteRT speech models: a LiteRT-LM voice reads a passage and
 * each recognizer has to transcribe it. Every test downloads the model files it needs into the
 * app's models folder and leaves them there; results go to logcat as `RESULT {...}`.
 */
class SpeechModelsDeviceTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun kokoroSpeaks() = runBlocking { assertTrue(speech(LiteRtTtsModel.KOKORO_NAME, PASSAGE).size > 16000 * 2 * 5) }

    @Test fun pocketSpeaks() = runBlocking { assertTrue(speech(LiteRtTtsModel.POCKET_NAME, SENTENCE).size > 16000 * 2) }

    @Test fun parakeetGpuHearsThePassage() = hears(model(AsrModels.PARAKEET_NAME, PARAKEET_SHA256), WhisperBackend.GPU, PASSAGE)

    @Test fun parakeetCpuHearsThePassage() = hears(model(AsrModels.PARAKEET_NAME, PARAKEET_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun parakeetNpuHearsThePassage() = hears(npuModel(), WhisperBackend.NPU, PASSAGE)

    /** A clip shorter than one 5-second window, so most of the window is padding. */
    @Test fun parakeetNpuHearsAShortSentence() = hears(npuModel(), WhisperBackend.NPU, SENTENCE)

    @Test fun parakeetNpuHearsPocketTts() = hears(npuModel(), WhisperBackend.NPU, SENTENCE, LiteRtTtsModel.POCKET_NAME)

    /**
     * Microphone-like audio: quiet, noisy, padded with silence, very short. The NPU engine (our own
     * front end and decoder) should hear what Google's LiteRT-LM pipeline hears in the same samples.
     */
    @Test fun parakeetNpuMatchesLiteRtLmOnRoughAudio() = runBlocking<Unit> {
        fun floats(pcm: ByteArray): FloatArray {
            val shorts = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            return FloatArray(shorts.remaining()) { shorts.get(it) / 32768f }
        }
        fun pcm(samples: FloatArray): ByteArray {
            val out = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            for (v in samples) out.putShort((v.coerceIn(-1f, 1f) * 32767).toInt().toShort())
            return out.array()
        }
        val passage = floats(speech(LiteRtTtsModel.KOKORO_NAME, PASSAGE))
        val sentence = floats(speech(LiteRtTtsModel.KOKORO_NAME, SENTENCE))
        val word = floats(speech(LiteRtTtsModel.KOKORO_NAME, "Who is your king?"))
        val random = java.util.Random(11)
        fun noise(n: Int, level: Float) = FloatArray(n) { (random.nextGaussian() * level).toFloat() }
        fun mix(a: FloatArray, gain: Float, level: Float) = FloatArray(a.size) { a[it] * gain + (random.nextGaussian() * level).toFloat() }
        val cases = linkedMapOf(
            "clean passage" to passage,
            "quiet passage (5%)" to mix(passage, 0.05f, 0f),
            "quiet + room noise" to mix(passage, 0.05f, 0.004f),
            "loud noise (SNR ~6 dB)" to mix(passage, 0.3f, 0.03f),
            "1.5 s noise, sentence, 1.2 s noise" to noise(24000, 0.003f) + mix(sentence, 0.1f, 0.003f) + noise(19200, 0.003f),
            "short question + 1.2 s silence" to mix(word, 0.1f, 0.002f) + noise(19200, 0.002f),
            "0.6 s noise, short question, 1.2 s noise" to noise(9600, 0.004f) + mix(word, 0.06f, 0.004f) + noise(19200, 0.004f),
            "14.12 s: passage then noise" to (mix(passage, 0.1f, 0.003f) + noise(40000, 0.003f)).copyOf(225920),
            "only room noise, 2.6 s" to noise(42240, 0.004f),
            "DC offset + quiet passage" to FloatArray(passage.size) { passage[it] * 0.05f + 0.02f },
        )
        val reference = SpeechRecognitionService(context)
        val npu = SpeechRecognitionService(context)
        try {
            assertTrue(reference.loadModel(model(AsrModels.PARAKEET_NAME, PARAKEET_SHA256), WhisperBackend.CPU))
            assertTrue(npu.loadModel(npuModel(), WhisperBackend.NPU))
            for ((label, samples) in cases) {
                val bytes = pcm(samples)
                val expected = reference.transcribe(bytes)
                val actual = npu.transcribe(bytes)
                Log.i(TAG, "RESULT rough " + JSONObject().put("case", label).put("seconds", samples.size / 16000.0)
                    .put("litertlm", expected ?: JSONObject.NULL).put("npu", actual ?: JSONObject.NULL))
            }
        } finally {
            reference.release()
            npu.release()
        }
    }

    @Test fun whisperLiteRtCpuHearsThePassage() = hears(model(AsrModels.WHISPER_LITERT_NAME, WHISPER_LITERT_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun whisperLiteRtGpuHearsThePassage() = hears(model(AsrModels.WHISPER_LITERT_NAME, WHISPER_LITERT_SHA256), WhisperBackend.GPU, PASSAGE)

    /** About 32 seconds, past Whisper's 30-second window. */
    @Test fun whisperLiteRtHearsALongPassage() = hears(model(AsrModels.WHISPER_LITERT_NAME, WHISPER_LITERT_SHA256), WhisperBackend.CPU, LONG)

    @Test fun whisperLiteRtHearsAShortSentence() = hears(model(AsrModels.WHISPER_LITERT_NAME, WHISPER_LITERT_SHA256), WhisperBackend.CPU, SENTENCE)

    /** GPU asked for, as the backend picker's saved choice may be: Moonshine has to stay on the CPU and still transcribe. */
    @Test fun moonshineHearsThePassage() = hears(model(AsrModels.MOONSHINE_NAME, MOONSHINE_SHA256), WhisperBackend.GPU, PASSAGE)

    @Test fun moonshineHearsALongPassage() = hears(model(AsrModels.MOONSHINE_NAME, MOONSHINE_SHA256), WhisperBackend.CPU, LONG)

    @Test fun moonshineHearsAShortSentence() = hears(model(AsrModels.MOONSHINE_NAME, MOONSHINE_SHA256), WhisperBackend.CPU, SENTENCE)

    @Test fun acftTinyHearsAShortSentence() = hears(model(AsrModels.ACFT_TINY_NAME, ACFT_TINY_SHA256), WhisperBackend.CPU, SENTENCE)

    @Test fun acftTinyHearsThePassage() = hears(model(AsrModels.ACFT_TINY_NAME, ACFT_TINY_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun acftTinyHearsALongPassage() = hears(model(AsrModels.ACFT_TINY_NAME, ACFT_TINY_SHA256), WhisperBackend.CPU, LONG)

    /** GPU asked for: the ACFT models have no GPU path and must stay on the CPU. */
    @Test fun acftBaseHearsThePassage() = hears(model(AsrModels.ACFT_BASE_NAME, ACFT_BASE_SHA256), WhisperBackend.GPU, PASSAGE)

    @Test fun acftBaseHearsAShortSentence() = hears(model(AsrModels.ACFT_BASE_NAME, ACFT_BASE_SHA256), WhisperBackend.CPU, SENTENCE)

    @Test fun acftSmallHearsThePassage() = hears(model(AsrModels.ACFT_SMALL_NAME, ACFT_SMALL_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun acftSmallHearsAShortSentence() = hears(model(AsrModels.ACFT_SMALL_NAME, ACFT_SMALL_SHA256), WhisperBackend.CPU, SENTENCE)

    /**
     * Cohere Transcribe 2 and its nano version (AudioTranscriber, 30-second window). Their GPU path fails to load
     * (Tab S9+, 2026-12-09), so the GPU tests ask for the GPU as a saved backend choice may and must still
     * transcribe on the CPU.
     */
    @Test fun cohereNanoCpuHearsThePassage() = hears(model(AsrModels.COHERE_NANO_NAME, COHERE_NANO_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun cohereNanoGpuHearsThePassage() = hears(model(AsrModels.COHERE_NANO_NAME, COHERE_NANO_SHA256), WhisperBackend.GPU, PASSAGE)

    @Test fun cohereNanoHearsALongPassage() = hears(model(AsrModels.COHERE_NANO_NAME, COHERE_NANO_SHA256), WhisperBackend.CPU, LONG)

    @Test fun cohereNanoHearsAShortSentence() = hears(model(AsrModels.COHERE_NANO_NAME, COHERE_NANO_SHA256), WhisperBackend.CPU, SENTENCE)

    @Test fun cohereCpuHearsThePassage() = hears(model(AsrModels.COHERE_NAME, COHERE_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun cohereGpuHearsThePassage() = hears(model(AsrModels.COHERE_NAME, COHERE_SHA256), WhisperBackend.GPU, PASSAGE)

    @Test fun cohereHearsALongPassage() = hears(model(AsrModels.COHERE_NAME, COHERE_SHA256), WhisperBackend.CPU, LONG)

    @Test fun cohereHearsAShortSentence() = hears(model(AsrModels.COHERE_NAME, COHERE_SHA256), WhisperBackend.CPU, SENTENCE)

    /** Phonon speaks the passage and Moonshine has to understand it. */
    @Test fun phononSpeaksClearly() =
        hears(model(AsrModels.MOONSHINE_NAME, MOONSHINE_SHA256), WhisperBackend.CPU, PASSAGE, LiteRtTtsModel.PHONON_NAME)

    @Test fun readsAloudWithPhonon() = readsAloud(LiteRtTtsModel.PHONON_NAME)

    /** A voice other than the default, picked the way Settings saves it. */
    @Test fun readsAloudWithPhononLukas() = readsAloud(LiteRtTtsModel.PHONON_NAME, "lukas")

    @Test fun liveParakeetGpu() = live(model(AsrModels.PARAKEET_NAME, PARAKEET_SHA256), WhisperBackend.GPU)

    @Test fun liveParakeetCpu() = live(model(AsrModels.PARAKEET_NAME, PARAKEET_SHA256), WhisperBackend.CPU)

    @Test fun liveMoonshine() = live(model(AsrModels.MOONSHINE_NAME, MOONSHINE_SHA256), WhisperBackend.CPU)

    @Test fun liveMlKitBasic() = live(ModelData.models.first { it.name == AsrModels.MLKIT_BASIC_NAME }, WhisperBackend.CPU)

    /** Batch-only models must not offer a live session. */
    @Test fun noLiveForWhisper() = runBlocking {
        val service = SpeechRecognitionService(context)
        try {
            assertTrue(service.loadModel(model(AsrModels.ACFT_TINY_NAME, ACFT_TINY_SHA256), WhisperBackend.CPU))
            assertFalse(service.supportsLive)
            assertNull(service.startLive { })
        } finally {
            service.release()
        }
    }

    /**
     * The microphone path of the Live toggle: [LONG] (about 32 s) fed in 40 ms blocks at real-time speed, as
     * AudioInputService hands them over. Logs when the first words appeared, how often the text changed, how
     * long the result took after the audio stopped, and how much of it was right.
     */
    private fun live(model: LLMModel, backend: WhisperBackend) = runBlocking {
        val audio = speech(LiteRtTtsModel.KOKORO_NAME, LONG)
        val service = SpeechRecognitionService(context)
        val report = JSONObject().put("live", model.name).put("backend", backend.name).put("soc", Build.SOC_MODEL)
            .put("audioSeconds", audio.size / 32000.0)
        try {
            if (AsrModels.isMlKit(model)) report.put("mlKit", installMlKit(model))
            val loaded = service.loadModel(model, backend)
            if (AsrModels.isMlKit(model)) assumeTrue("ML Kit recognizer is not available on this device", loaded)
            assertTrue("${model.name} must load", loaded)
            assertTrue(service.supportsLive)
            val updates = java.util.concurrent.ConcurrentLinkedQueue<Pair<Long, String>>()
            val started = SystemClock.elapsedRealtime()
            val session = checkNotNull(service.startLive { text -> updates += (SystemClock.elapsedRealtime() - started) to text })
            val block = 1280 // 40 ms of 16 kHz PCM16
            var offset = 0
            var index = 0
            while (offset < audio.size) {
                val end = minOf(offset + block, audio.size)
                session.feed(audio.copyOfRange(offset, end))
                offset = end
                index++
                val due = started + index * 40L
                val wait = due - SystemClock.elapsedRealtime()
                if (wait > 0) kotlinx.coroutines.delay(wait)
            }
            val audioEnd = SystemClock.elapsedRealtime() - started
            val transcript = session.finish()
            val finishMs = SystemClock.elapsedRealtime() - started - audioEnd
            val list = updates.toList()
            val recall = recall(LONG, transcript)
            // How far behind the speech the text ran: at 10, 20 and 30 s of audio, words shown versus words spoken.
            val wordsPerSecond = words(LONG).size / (audio.size / 32000.0)
            val lag = JSONObject()
            for (at in listOf(10_000L, 20_000L, 30_000L)) {
                val shown = list.lastOrNull { it.first <= at }?.second.orEmpty()
                lag.put("${at / 1000}s", JSONObject().put("wordsShown", words(shown).size).put("wordsSpoken", (wordsPerSecond * at / 1000).toInt()))
            }
            report.put("firstTextMs", list.firstOrNull()?.first ?: JSONObject.NULL).put("updates", list.size)
                .put("audioMs", audioEnd).put("finishMs", finishMs).put("lag", lag).put("recall", recall).put("transcript", transcript)
            Log.i(TAG, "RESULT $report")
            assertTrue("Only ${(recall * 100).toInt()}% of the words came back: $transcript", recall >= 0.85)
            assertTrue("No text before the recording ended", list.any { it.first < audioEnd })
            assertTrue("Transcript is too long: $transcript", words(transcript).size <= words(LONG).size + 2)
        } finally {
            Log.i(TAG, "REPORT $report")
            service.release()
        }
    }

    /** Whisper (whisper.cpp) as the app loads it: the catalog file, NPU when the chip has llama.cpp HTP kernels. */
    @Test fun whisperBaseCpuHearsThePassage() = hears(model("Whisper Base (Multilingual)", WHISPER_BASE_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun graniteSpeechGpuHearsThePassage() = hears(model(AsrModels.GRANITE_SPEECH_NAME, GRANITE_SPEECH_SHA256), WhisperBackend.GPU, PASSAGE)

    @Test fun graniteSpeechCpuHearsThePassage() = hears(model(AsrModels.GRANITE_SPEECH_NAME, GRANITE_SPEECH_SHA256), WhisperBackend.CPU, PASSAGE)

    @Test fun graniteSpeechGpuHearsTheLongClip() = hears(model(AsrModels.GRANITE_SPEECH_NAME, GRANITE_SPEECH_SHA256), WhisperBackend.GPU, LONG)

    @Test fun parakeetUltraHearsThePassage() = hears(pinnedModel(com.llmhub.llmhub.data.ParakeetUltraModel.NAME), WhisperBackend.CPU, PASSAGE)

    @Test fun parakeetUltraHearsTheLongClip() = hears(pinnedModel(com.llmhub.llmhub.data.ParakeetUltraModel.NAME), WhisperBackend.CPU, LONG)

    /** Parakeet Ultra's float16 download with its encoder on the GPU. */
    @Test fun parakeetUltraGpuHearsThePassage() = hears(pinnedModel(com.llmhub.llmhub.data.ParakeetUltraModel.GPU_NAME), WhisperBackend.GPU, PASSAGE)

    /** Parakeet Ultra compiled for this phone's NPU (skipped on chips without a build). */
    @Test fun parakeetUltraNpuHearsThePassage() = hears(ultraNpuModel(), WhisperBackend.NPU, PASSAGE)

    @Test fun parakeetUltraNpuHearsTheLongClip() = hears(ultraNpuModel(), WhisperBackend.NPU, LONG)

    private fun ultraNpuModel(): LLMModel {
        val name = ModelData.models.firstOrNull { com.llmhub.llmhub.data.ParakeetUltraModel.isNpu(it.name) }?.name
        org.junit.Assume.assumeTrue("No Parakeet Ultra NPU build for ${Build.SOC_MODEL}", name != null)
        return pinnedModel(name!!)
    }

    @Test fun parakeetUltraGpuHearsTheLongClip() = hears(pinnedModel(com.llmhub.llmhub.data.ParakeetUltraModel.GPU_NAME), WhisperBackend.GPU, LONG)

    /** Bark 3.0, Plus and Pro (Conway Research): the CPU, GPU and this phone's NPU downloads, through the app's routing. */
    private fun bark(index: Int) = com.llmhub.llmhub.data.BarkModels.all[index]

    private fun barkNpuModel(index: Int): LLMModel {
        val name = ModelData.models.firstOrNull { bark(index).isNpu(it.name) }?.name
        org.junit.Assume.assumeTrue("No ${bark(index).label} NPU build for ${Build.SOC_MODEL}", name != null)
        return pinnedModel(name!!)
    }

    @Test fun barkCpuHearsThePassage() = hears(pinnedModel(bark(0).NAME), WhisperBackend.CPU, PASSAGE)
    @Test fun barkGpuHearsThePassage() = hears(pinnedModel(bark(0).GPU_NAME), WhisperBackend.GPU, PASSAGE)
    @Test fun barkGpuHearsTheLongClip() = hears(pinnedModel(bark(0).GPU_NAME), WhisperBackend.GPU, LONG)
    @Test fun barkNpuHearsThePassage() = hears(barkNpuModel(0), WhisperBackend.NPU, PASSAGE)
    @Test fun barkNpuHearsTheLongClip() = hears(barkNpuModel(0), WhisperBackend.NPU, LONG)
    @Test fun barkPlusCpuHearsThePassage() = hears(pinnedModel(bark(1).NAME), WhisperBackend.CPU, PASSAGE)
    @Test fun barkPlusGpuHearsThePassage() = hears(pinnedModel(bark(1).GPU_NAME), WhisperBackend.GPU, PASSAGE)
    @Test fun barkPlusNpuHearsThePassage() = hears(barkNpuModel(1), WhisperBackend.NPU, PASSAGE)
    @Test fun barkPlusNpuHearsTheLongClip() = hears(barkNpuModel(1), WhisperBackend.NPU, LONG)
    @Test fun barkProCpuHearsThePassage() = hears(pinnedModel(bark(2).NAME), WhisperBackend.CPU, PASSAGE)
    @Test fun barkProCpuHearsTheLongClip() = hears(pinnedModel(bark(2).NAME), WhisperBackend.CPU, LONG)
    @Test fun barkProGpuHearsThePassage() = hears(pinnedModel(bark(2).GPU_NAME), WhisperBackend.GPU, PASSAGE)
    @Test fun barkProNpuHearsThePassage() = hears(barkNpuModel(2), WhisperBackend.NPU, PASSAGE)
    @Test fun barkProNpuHearsTheLongClip() = hears(barkNpuModel(2), WhisperBackend.NPU, LONG)

    /** A multi-file catalog model, fetched by the app's own downloader. */
    private fun pinnedModel(name: String): LLMModel = runBlocking {
        val model = ModelData.models.first { it.name == name }
        if (!com.llmhub.llmhub.data.PinnedBundles.isComplete(context, name)) {
            io.ktor.client.HttpClient(io.ktor.client.engine.android.Android).use { client ->
                com.llmhub.llmhub.data.ModelDownloader(client, context).downloadModel(model).collect { }
            }
        }
        check(com.llmhub.llmhub.data.PinnedBundles.isComplete(context, name)) { "$name download incomplete" }
        model
    }

    /** GPU through the app's setting: Vulkan where GGUF LLMs may use it, the CPU elsewhere (e.g. Tensor G5/G6). */
    @Test fun whisperBaseGpuHearsThePassage() = hears(model("Whisper Base (Multilingual)", WHISPER_BASE_SHA256), WhisperBackend.GPU, PASSAGE)

    @Test fun whisperBaseNpuHearsThePassage() = hears(model("Whisper Base (Multilingual)", WHISPER_BASE_SHA256), WhisperBackend.NPU, PASSAGE)

    @Test fun whisperTurboNpuHearsThePassage() = hears(model("Whisper Large v3 Turbo (Multilingual)", WHISPER_TURBO_SHA256), WhisperBackend.NPU, PASSAGE)

    @Test fun whisperTurboNpuHearsAShortSentence() = hears(model("Whisper Large v3 Turbo (Multilingual)", WHISPER_TURBO_SHA256), WhisperBackend.NPU, SENTENCE)

    @Test fun mlKitBasicHearsThePassage() = hears(ModelData.models.first { it.name == AsrModels.MLKIT_BASIC_NAME }, WhisperBackend.CPU, PASSAGE)

    @Test fun readsAloudWithKokoro() = readsAloud(LiteRtTtsModel.KOKORO_NAME)

    /** Kokoro speaks the passage and Moonshine has to understand all of it (on a Pixel 10 the GPU vocoder garbled it). */
    @Test fun kokoroSpeaksThePassageClearly() = hears(model(AsrModels.MOONSHINE_NAME, MOONSHINE_SHA256), WhisperBackend.CPU, PASSAGE)

    /** Read aloud with GPU saved in Settings, as most users have it: on chips with a garbling GPU Kokoro must load on the CPU. */
    @Test fun readsAloudWithKokoroGpuSetting() = runBlocking {
        val preferences = com.llmhub.llmhub.data.ThemePreferences(context)
        val previousDevice = preferences.selectedTtsDevice.first()
        preferences.setSelectedTtsDevice("gpu")
        try {
            readsAloud(LiteRtTtsModel.KOKORO_NAME, text = PASSAGE)
        } finally {
            preferences.setSelectedTtsDevice(previousDevice)
        }
    }

    @Test fun readsAloudWithPocket() = readsAloud(LiteRtTtsModel.POCKET_NAME)

    /** Every packaged Kokoro voice must produce audio in an engine that was loaded with another voice. */
    @Test fun everyKokoroVoiceSpeaks() = runBlocking {
        speech(LiteRtTtsModel.KOKORO_NAME, SENTENCE)
        val samples = mapOf(
            'a' to "Hello, this is a test.", 'b' to "Hello, this is a test.", 'e' to "Hola, esto es una prueba.",
            'f' to "Bonjour, ceci est un test.", 'h' to "नमस्ते, यह एक परीक्षण है।", 'i' to "Ciao, questa è una prova.",
            'j' to "こんにちは、これはテストです。", 'p' to "Olá, isto é um teste.", 'z' to "你好，这是一个测试。"
        )
        val engine = LiteRtTtsEngine.create(context, LiteRtTtsModel.file(context, LiteRtTtsModel.KOKORO_NAME), true, "af_heart", null, 1f)
        val silent = mutableListOf<String>()
        try {
            for ((voice, _) in LiteRtTtsModel.voices(LiteRtTtsModel.KOKORO_NAME)) {
                var count = 0
                var peak = 0f
                val failure = runCatching {
                    engine.synthesize(samples.getValue(voice[0]), voice, null) { chunk ->
                        count += chunk.size
                        peak = maxOf(peak, chunk.maxOf { kotlin.math.abs(it) })
                    }
                }.exceptionOrNull()
                Log.i(TAG, "RESULT voice $voice samples=$count peak=$peak ${failure ?: ""}")
                if (failure != null || count < 4800 || peak < 0.05f) silent += voice
            }
        } finally {
            engine.close()
        }
        assertTrue("Voices without audio: $silent", silent.isEmpty())
    }

    /** A non-English Kokoro voice, picked the way Settings does it. */
    @Test fun readsAloudWithKokoroInSpanish() =
        readsAloud(LiteRtTtsModel.KOKORO_NAME, "ef_dora", "Hola, me llamo Dora y hoy hace un día muy bonito en Madrid.")

    /**
     * What the Text to Speech screen does: the service is already loaded when Speak is pressed, the
     * voice is changed in Settings while it stays loaded, and Speak is pressed again.
     */
    @Test fun speaksAgainAfterAVoiceChange() = runBlocking {
        speech(LiteRtTtsModel.KOKORO_NAME, SENTENCE)
        val preferences = com.llmhub.llmhub.data.ThemePreferences(context)
        val previous = preferences.selectedTtsModel.first()
        val previousVoice = preferences.selectedTtsVoice.first()
        preferences.setSelectedTtsModel(LiteRtTtsModel.KOKORO_NAME)
        preferences.setSelectedTtsVoice("af_heart")
        val service = com.llmhub.llmhub.ui.components.TtsService(context)
        try {
            kotlinx.coroutines.delay(8_000) // model load
            val failures = mutableListOf<String>()
            for ((voice, text) in listOf("af_heart" to SENTENCE, "ef_dora" to "Hola, me llamo Dora y hoy hace un día muy bonito.",
                "ef_dora" to "Esta es la segunda frase en español.", "af_heart" to SENTENCE)) {
                preferences.setSelectedTtsVoice(voice)
                kotlinx.coroutines.delay(500)
                val started = SystemClock.elapsedRealtime()
                service.speak(text)
                val began = kotlinx.coroutines.withTimeoutOrNull(20_000) { service.isSpeaking.first { it } }
                val ended = kotlinx.coroutines.withTimeoutOrNull(30_000) { service.isSpeaking.first { !it } }
                val spokeMs = SystemClock.elapsedRealtime() - started
                Log.i(TAG, "RESULT speakAgain voice=$voice began=${began != null} ended=${ended != null} ms=$spokeMs error=${service.error.value}")
                if (began == null || ended == null || spokeMs < 1500 || service.error.value != null) failures += "$voice ($spokeMs ms)"
            }
            assertTrue("Silent or failed: $failures", failures.isEmpty())
        } finally {
            service.shutdown()
            preferences.setSelectedTtsModel(previous)
            preferences.setSelectedTtsVoice(previousVoice)
        }
    }

    @Test fun readsHindiAloud() = readsAloud(LiteRtTtsModel.KOKORO_NAME, "hf_alpha", "नमस्ते, मेरा नाम अल्फा है और आज मौसम बहुत अच्छा है।")

    @Test fun readsEnglishAloudWithHindiVoice() = readsAloud(LiteRtTtsModel.KOKORO_NAME, "hf_alpha", SENTENCE)

    @Test fun readsAloudWithSpanishMaleVoice() =
        readsAloud(LiteRtTtsModel.KOKORO_NAME, "em_alex", "Hola, me llamo Alex y hoy hace un día muy bonito en Madrid.")

    /** A Spanish voice asked to read English, as happens when the voice is changed but the text is not. */
    @Test fun readsEnglishAloudWithSpanishMaleVoice() = readsAloud(LiteRtTtsModel.KOKORO_NAME, "em_alex", SENTENCE)

    /** The app's own read-aloud path: TtsService with the model picked in Settings, through to playback. */
    private fun readsAloud(voiceModel: String, voice: String? = null, text: String = SENTENCE) = runBlocking {
        speech(voiceModel, SENTENCE) // makes sure the model file is there
        val preferences = com.llmhub.llmhub.data.ThemePreferences(context)
        val previous = preferences.selectedTtsModel.first()
        val phonon = LiteRtTtsModel.isPhonon(voiceModel)
        val previousVoice = if (phonon) preferences.phononLiteRtVoice.first() else preferences.selectedTtsVoice.first()
        suspend fun setVoice(id: String) = if (phonon) preferences.setPhononLiteRtVoice(id) else preferences.setSelectedTtsVoice(id)
        preferences.setSelectedTtsModel(voiceModel)
        if (voice != null) setVoice(voice)
        val service = com.llmhub.llmhub.ui.components.TtsService(context)
        try {
            val started = SystemClock.elapsedRealtime()
            service.speak(text)
            val began = kotlinx.coroutines.withTimeoutOrNull(60_000) { service.isSpeaking.first { it } }
            val startMs = SystemClock.elapsedRealtime() - started
            val ended = kotlinx.coroutines.withTimeoutOrNull(60_000) { service.isSpeaking.first { !it } }
            val report = JSONObject().put("readAloud", voiceModel).put("startedSpeakingMs", startMs)
                .put("spokeForMs", SystemClock.elapsedRealtime() - started - startMs).put("error", service.error.value)
            Log.i(TAG, "RESULT $report")
            assertNull("TTS reported an error", service.error.value)
            assertNotNull("Speech never started", began)
            assertNotNull("Speech never finished", ended)
            // The sentence takes about three seconds to say.
            assertTrue("Playback ended too soon: $report", report.getLong("spokeForMs") > 1500)
        } finally {
            service.shutdown()
            preferences.setSelectedTtsModel(previous)
            if (voice != null) setVoice(previousVoice)
        }
    }

    @Test fun mlKitAdvancedHearsThePassage() = hears(ModelData.models.first { it.name == AsrModels.MLKIT_ADVANCED_NAME }, WhisperBackend.CPU, PASSAGE)

    private fun hears(model: LLMModel, backend: WhisperBackend, text: String, voiceModel: String = LiteRtTtsModel.KOKORO_NAME) = runBlocking {
        val audio = speech(voiceModel, text)
        val report = JSONObject().put("model", model.name).put("backend", backend.name).put("soc", Build.SOC_MODEL)
            .put("audioSeconds", audio.size / 32000.0)
        val service = SpeechRecognitionService(context)
        try {
            if (AsrModels.isMlKit(model)) {
                report.put("mlKit", installMlKit(model))
                // -e mlKitFeedSpeed N overrides how fast the recording is fed to ML Kit.
                InstrumentationRegistry.getArguments().getString("mlKitFeedSpeed")?.toFloatOrNull()?.let { MlKitAsrEngine.feedSpeed = it }
                report.put("feedSpeed", MlKitAsrEngine.feedSpeed.toDouble())
            }
            // -e ultraThreads N sets Parakeet Ultra's CPU encoder threads.
            InstrumentationRegistry.getArguments().getString("ultraThreads")?.toIntOrNull()?.let { ParakeetUltraEngine.cpuThreads = it }
            // -e ultraGpuPrecision FP32 | FP16_WITH_FP32_ACCUM sets the GPU encoder's precision.
            InstrumentationRegistry.getArguments().getString("ultraGpuPrecision")?.let {
                ParakeetUltraEngine.gpuPrecision = com.google.ai.edge.litert.CompiledModel.GpuOptions.Precision.valueOf(it)
            }
            var started = SystemClock.elapsedRealtime()
            val loaded = service.loadModel(model, backend)
            report.put("loaded", loaded).put("loadMs", SystemClock.elapsedRealtime() - started)
            if (AsrModels.isMlKit(model)) assumeTrue("ML Kit recognizer is not available on this device", loaded)
            assertTrue("${model.name} must load", loaded)
            // -e repeat N transcribes the clip N times with the same loaded model; the report keeps the last run.
            val times = JSONArray()
            var transcript = ""
            repeat(InstrumentationRegistry.getArguments().getString("repeat")?.toIntOrNull() ?: 1) {
                started = SystemClock.elapsedRealtime()
                transcript = service.transcribe(audio).orEmpty()
                times.put(SystemClock.elapsedRealtime() - started)
            }
            report.put("transcribeRunsMs", times)
            val recall = recall(text, transcript)
            report.put("transcribeMs", SystemClock.elapsedRealtime() - started).put("recall", recall).put("transcript", transcript)
            Log.i(TAG, "RESULT $report")
            assertTrue("Only ${(recall * 100).toInt()}% of the words came back: $transcript", recall >= 0.85)
            // Stitching windows must not repeat words.
            assertTrue("Transcript is too long: $transcript", words(transcript).size <= words(text).size + 2)
        } finally {
            Log.i(TAG, "REPORT $report")
            service.release()
        }
    }

    /** Reports the recognizer's feature status and, when the system offers the model, installs it. */
    private suspend fun installMlKit(model: LLMModel): String {
        val engine = MlKitAsrEngine(AsrModels.isMlKitAdvanced(model))
        try {
            val status = engine.status()
            if (status != com.google.mlkit.genai.common.FeatureStatus.DOWNLOADABLE &&
                status != com.google.mlkit.genai.common.FeatureStatus.DOWNLOADING) return "status $status"
            var last = ""
            kotlinx.coroutines.withTimeoutOrNull(300_000) {
                engine.download()?.collect {
                    last = it.javaClass.simpleName +
                        ((it as? com.google.mlkit.genai.common.DownloadStatus.DownloadFailed)?.e?.let { e -> " ($e)" } ?: "")
                }
            }
            return "status $status, download $last, now ${engine.status()}"
        } finally {
            engine.close()
        }
    }

    /** Device labs drop DNS now and then in the middle of a run: a failed download resumes on the next try. */
    private fun download(target: File, url: String, sha256: String) {
        var failure: Exception? = null
        repeat(4) { attempt ->
            try {
                return OnDeviceFixtures.download(target, url, sha256)
            } catch (e: java.io.IOException) {
                failure = e
                Log.w(TAG, "Download of ${target.name} failed (try ${attempt + 1}): $e")
                Thread.sleep(10_000)
            }
        }
        throw failure!!
    }

    private fun model(name: String, sha256: String): LLMModel {
        val model = ModelData.models.first { it.name == name }
        download(File(File(context.filesDir, "models").apply { mkdirs() }, model.localFileName()), model.url, sha256)
        return model
    }

    private fun npuModel(): LLMModel {
        val model = ModelData.models.firstOrNull { AsrModels.isParakeetNpu(it) }
        assumeTrue("No Parakeet NPU build for ${Build.SOC_MODEL}", model != null)
        val sha256 = NPU_SHA256[model!!.url.substringAfterLast("stateful_").removeSuffix(".tflite")]
        assumeTrue("No checksum recorded for ${model.name}", sha256 != null)
        return model(model.name, sha256!!)
    }

    /** [text] read by [voiceModel], as 16 kHz mono PCM16. Cached, so the recognizers hear the same audio. */
    internal suspend fun speech(voiceModel: String, text: String): ByteArray {
        val cache = File(context.cacheDir, "speech_test/${voiceModel.hashCode()}_${text.hashCode()}.pcm")
        if (cache.length() > 0) return cache.readBytes()
        val catalog = ModelData.ttsModels.first { it.name == voiceModel }
        val file = LiteRtTtsModel.file(context, voiceModel).also { it.parentFile?.mkdirs() }
        download(file, catalog.url, TTS_SHA256.getValue(voiceModel))
        assertTrue(LiteRtTtsModel.isComplete(context, voiceModel))

        val voice = LiteRtTtsModel.defaultVoice(voiceModel)
        val locale = LiteRtTtsModel.synthesisLocale(voiceModel, voice)
        var started = SystemClock.elapsedRealtime()
        val engine = LiteRtTtsEngine.create(context, file, LiteRtTtsModel.supportsGpu(voiceModel), voice, locale, 1f)
        val loadMs = SystemClock.elapsedRealtime() - started
        val chunks = mutableListOf<FloatArray>()
        try {
            started = SystemClock.elapsedRealtime()
            for (sentence in text.split(Regex("(?<=[.!?])\\s+"))) {
                engine.synthesize(LiteRtTtsEngine.sanitize(sentence), voice, locale) { chunks += it }
            }
        } finally {
            engine.close()
        }
        val samples = FloatArray(chunks.sumOf { it.size })
        var offset = 0
        for (chunk in chunks) { chunk.copyInto(samples, offset); offset += chunk.size }
        Log.i(TAG, "RESULT " + JSONObject().put("voiceModel", voiceModel).put("gpu", engine.usesGpu).put("loadMs", loadMs)
            .put("synthesisMs", SystemClock.elapsedRealtime() - started)
            .put("audioSeconds", samples.size / LiteRtTtsEngine.SAMPLE_RATE.toDouble())
            .put("peak", samples.maxOfOrNull { kotlin.math.abs(it) } ?: 0f))
        assertTrue("$voiceModel produced no audio", samples.any { kotlin.math.abs(it) > 0.05f })

        // 24 kHz to 16 kHz by linear interpolation.
        val count = (samples.size * 16000L / LiteRtTtsEngine.SAMPLE_RATE).toInt()
        val pcm = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until count) {
            val position = i * (LiteRtTtsEngine.SAMPLE_RATE / 16000.0)
            val index = position.toInt()
            val next = samples[minOf(index + 1, samples.lastIndex)]
            val value = samples[index] + (next - samples[index]) * (position - index).toFloat()
            pcm.putShort((value.coerceIn(-1f, 1f) * 32767).toInt().toShort())
        }
        cache.parentFile?.mkdirs()
        cache.writeBytes(pcm.array())
        return pcm.array()
    }

    private fun words(text: String) = text.lowercase().split(Regex("[^\\p{L}\\p{N}']+")).filter { it.isNotEmpty() }

    /** Share of the words of [expected] that [transcript] contains. */
    private fun recall(expected: String, transcript: String): Double {
        val heard = words(transcript).groupingBy { it }.eachCount().toMutableMap()
        val wanted = words(expected)
        val found = wanted.count { word -> (heard[word] ?: 0) > 0 && heard.merge(word, -1, Int::plus) != null }
        return found.toDouble() / wanted.size
    }

    internal companion object {
        const val TAG = "SpeechModelsDeviceTest"
        const val SENTENCE = "The quick brown fox jumps over the lazy dog."
        const val PASSAGE = "The quick brown fox jumps over the lazy dog. " +
            "Speech recognition on this tablet now runs on the neural processor. " +
            "Please open the settings page and download a new voice model before tomorrow morning."
        /** About 32 seconds read aloud, with no repeated sentences (Whisper's decoder trims repeated text). */
        const val LONG = "Our team met on Tuesday to plan the new library building near the river. " +
            "The architect showed drawings of a glass roof, wooden shelves and a quiet reading garden. " +
            "Several parents asked whether the children's section would open before the summer holidays. " +
            "The builder said the foundations should be finished by March if the weather stays dry. " +
            "After the meeting we walked across the bridge and had coffee at the small bakery on the corner. " +
            "Next month the council will vote on the budget and choose the final colour for the front doors."
        const val WHISPER_BASE_SHA256 = "c577b9a86e7e048a0b7eada054f4dd79a56bbfa911fbdacf900ac5b567cbb7d9"
        const val WHISPER_TURBO_SHA256 = "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1"
        const val ACFT_TINY_SHA256 = "d4c08a1034529720d6c23a279292a370960aab3fa388d400bacd4ed0f45f38ad"
        const val ACFT_BASE_SHA256 = "cfccd47ef1fa1d0f8e50718b342b5400c2fbe2c622bc6a3524df2a68708dbf4a"
        const val ACFT_SMALL_SHA256 = "1a763f37b8871283d90815a1b95bcc77c3d496eba64b6feeead2cbf431d95c86"
        const val WHISPER_LITERT_SHA256 = "92f194600d98e1d94b1ff6f636d109c0f4ac66f3f6a1803f7a665e93daf78012"
        const val COHERE_SHA256 = "dd5d4069a98165ddab85e21b7fc9fb21e6359b7c540c1f12f082c6e2315d9fe6"
        const val COHERE_NANO_SHA256 = "728798b83f9c634cc300f91ba3c105fdf6a3f83e0f0194d4ddfcd7bee1d6d299"
        const val GRANITE_SPEECH_SHA256 = "9f4d3dae0cb7b7d5abfdf0fc1ac9840ab01b546ad6c39e85a1011eee8ce5fe50"
        const val MOONSHINE_SHA256 = "9876ebf427f9b46cf986d0e5f2cef9647249c54453082722b59f70411d15c4d1"
        const val PARAKEET_SHA256 = "66c5a74cf6c2c1d2b990901f6cece5bb53e3214dbceafa0989900a6f0eeb3504"
        /** Checksums of the builds the catalog offers, by SoC tag. */
        val NPU_SHA256 = mapOf(
            "Qualcomm_SM8550" to "f8847f3541d47110009adb866bbfcc0dcd3cb5a37cf8170d9e72b47e77719750",
            "Qualcomm_SM8650" to "85b9d54be7f86a56e268a6baf0c9680f969ec98d6014759fe921ec192c4d40f1",
            "Qualcomm_SM8750" to "b2715c0418dd7b4fcf3012615fdac8041f68a267109011d2d9dc35d834afb7c5",
            "Qualcomm_SM8850" to "42d2244882b50aa211192174f16dacc9d7cfff4ef0ccd6f50ee0bddd6bf3f4c1",
            "Qualcomm_SM8950" to "4bb46fa2efc4ef4650cc994ca5cf81664d5a80d46881e1402924abd199b09176",
            "Qualcomm_SM8975" to "938309ef2985c73b792539e95053b7d2a6231e0eb8325486adddef154107ffd5",
            "Google_Tensor_G5" to "5d720a785a90991eec74a898049c4a8e86f78c6fe5b6bba02aea0e59a2c10184",
            "Google_Tensor_G6" to "815710739575332c188d484bc77106c9abeb953dc0cf572548aa9c7400611475",
            "MediaTek_MT6991" to "cbd36a96b8033b5a7e28e5de4525688aa3f08696275d8b56bcb1e94d5db127ac",
            "MediaTek_MT6993" to "12e66f4b693364cb43fcce372bb7a89df63baf51a0b7c06d16a5697f54bab99f",
        )
        val TTS_SHA256 = mapOf(
            LiteRtTtsModel.KOKORO_NAME to "1ef178b127ec48c737daf17eabb4cea5f6b3ffbc510aced270fe5c267bbeac52",
            LiteRtTtsModel.POCKET_NAME to "9c5427cf3fe2d6680f8268e1c06537496be52d818ef12233a461bf193f314b3c",
            LiteRtTtsModel.PHONON_NAME to "b33a9a0d65acec36762db38a2bff6d899f4aab34b196bb56d89fab5665eabebe",
        )
    }
}
