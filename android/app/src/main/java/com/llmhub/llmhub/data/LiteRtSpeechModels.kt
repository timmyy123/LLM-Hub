package com.llmhub.llmhub.data

import android.content.Context
import android.os.Build
import java.io.File

/**
 * Google's `.litertlm` speech bundles (the formats AI Edge Gallery ships). Each is one file with the
 * voices packaged inside, run by the MediaPipe `tasks-audio` TextToSpeech / AudioTranscriber tasks.
 */
object LiteRtTtsModel {
    const val KOKORO_NAME = "Kokoro-82M (LiteRT-LM)"
    const val POCKET_NAME = "Pocket TTS (LiteRT-LM)"
    const val PHONON_NAME = "Phonon 31M (LiteRT-LM)"

    const val KOKORO_URL =
        "https://huggingface.co/litert-community/Kokoro-82M/resolve/81e43a025bccabcbbd487f08bc3ebd65b5fc7295/kokoro_int8_gpu_fp16.litertlm"
    const val KOKORO_SIZE = 294750530L
    const val POCKET_URL =
        "https://huggingface.co/litert-community/pocket-tts/resolve/bca93d6756489f9403f94d66826cfa65f80023a1/pocket_tts_int8.litertlm"
    const val POCKET_SIZE = 760061960L
    const val PHONON_URL =
        "https://huggingface.co/litert-community/phonon-31m-en/resolve/ee374c33f0f6f8ed1d9f761e21cdb97df6accfe8/phonon_int8.litertlm"
    const val PHONON_SIZE = 87205888L

    const val KOKORO_DEFAULT_VOICE = "af_heart"
    const val POCKET_DEFAULT_VOICE = "alba"
    const val PHONON_DEFAULT_VOICE = "freya"

    fun isModel(name: String?) = name == KOKORO_NAME || name == POCKET_NAME || name == PHONON_NAME
    fun isPocket(name: String?) = name == POCKET_NAME
    fun isPhonon(name: String?) = name == PHONON_NAME

    /**
     * Only the Kokoro bundle has a GPU build; PocketTTS is CPU only. Phonon loads on the GPU but took
     * 7.6 s to load there and was no faster than the CPU on the Tab S9+, so it stays on the CPU.
     * Kokoro also stays on the CPU on [kokoroGpuGarbledSocs].
     */
    fun supportsGpu(name: String?) = name == KOKORO_NAME && !kokoroGpuGarbled()

    /**
     * Chips whose GPU garbles Kokoro's vocoder (LiteRT OpenCL). On a Pixel 10 (Tensor G5) every Kokoro bundle
     * with the vocoder on the GPU turned speech into gibberish or near silence after a sentence or two, with
     * tasks-audio 1.2.0 and 1.2.3, while the CPU gave clean speech at the same speed (about 2 s a sentence).
     * Snapdragon 8 Gen 2, Exynos 1480 and Dimensity 9400 GPUs were clean.
     */
    private val kokoroGpuGarbledSocs = setOf("Tensor G5")

    private fun kokoroGpuGarbled() = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && Build.SOC_MODEL in kokoroGpuGarbledSocs

    fun file(context: Context, name: String): File {
        val model = ModelData.ttsModels.first { it.name == name }
        return File(File(context.filesDir, "models"), model.localFileName())
    }

    fun isComplete(context: Context, name: String): Boolean {
        val model = ModelData.ttsModels.firstOrNull { it.name == name } ?: return false
        val file = file(context, name)
        return file.isFile && file.length() >= (model.sizeBytes * 0.99).toLong()
    }

    private val kokoroLanguages = mapOf(
        'a' to ("American" to "en-US"), 'b' to ("British" to "en-GB"), 'e' to ("Spanish" to "es-ES"),
        'f' to ("French" to "fr-FR"), 'h' to ("Hindi" to "hi-IN"), 'i' to ("Italian" to "it-IT"),
        'j' to ("Japanese" to "ja-JP"), 'p' to ("Portuguese" to "pt-BR"), 'z' to ("Chinese" to "zh-CN")
    )

    private val kokoroVoiceIds = listOf(
        "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova",
        "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
        "am_michael", "am_onyx", "am_puck", "am_santa", "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
        "bm_daniel", "bm_fable", "bm_george", "bm_lewis", "ef_dora", "em_alex", "em_santa", "ff_siwis",
        "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara", "im_nicola", "jf_alpha", "jf_gongitsune",
        "jf_nezumi", "jf_tebukuro", "jm_kumo", "pf_dora", "pm_alex", "pm_santa", "zf_xiaobei", "zf_xiaoni",
        "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"
    )

    /** Voice id to the locale its Flow-LM weights were trained for. */
    private val pocketVoiceLocales = linkedMapOf(
        "alba" to "en-US", "marius" to "en-US", "javert" to "en-US", "jean" to "en-US",
        "fantine" to "en-US", "cosette" to "en-US", "eponine" to "en-US", "azelma" to "en-US",
        "estelle" to "fr-FR", "juergen" to "de-DE", "lola" to "es-ES", "rafael" to "pt-BR",
        "giovanni" to "it-IT", "daan" to "nl-NL"
    )

    /** Phonon 31M's bundled voices, all American English. */
    private val phononVoiceIds = listOf("freya", "claire", "lukas", "sofia", "lucas")

    private val pocketLanguageNames = mapOf(
        "en-US" to "English", "fr-FR" to "French", "de-DE" to "German", "es-ES" to "Spanish",
        "pt-BR" to "Portuguese", "it-IT" to "Italian", "nl-NL" to "Dutch"
    )

    private fun String.capitalized() = replaceFirstChar { it.uppercase() }

    /** Voice id to display label, in the order the picker shows them. */
    fun voices(name: String?): List<Pair<String, String>> = when (name) {
        KOKORO_NAME -> kokoroVoiceIds.map { id ->
            val language = kokoroLanguages[id[0]]?.first ?: ""
            val gender = if (id[1] == 'f') "Female" else "Male"
            id to "$language $gender — ${id.substringAfter('_').capitalized()}"
        }
        POCKET_NAME -> pocketVoiceLocales.map { (id, locale) ->
            id to "${pocketLanguageNames[locale] ?: locale} — ${id.capitalized()}"
        }
        PHONON_NAME -> phononVoiceIds.map { id -> id to "English — ${id.capitalized()}" }
        else -> emptyList()
    }

    fun defaultVoice(name: String?) = when (name) {
        POCKET_NAME -> POCKET_DEFAULT_VOICE
        PHONON_NAME -> PHONON_DEFAULT_VOICE
        else -> KOKORO_DEFAULT_VOICE
    }

    /** The stored voice if this model packages it, otherwise the model's default. */
    fun resolveVoice(name: String?, stored: String?): String =
        stored?.takeIf { id -> voices(name).any { it.first == id } } ?: defaultVoice(name)

    /**
     * Locale to send with a voice. PocketTTS loads language-specific weights from it, so it must be
     * the voice's own; Kokoro derives the language from the voice id and takes none. Phonon is English only.
     */
    fun synthesisLocale(name: String?, voice: String): String? = when (name) {
        POCKET_NAME -> pocketVoiceLocales[voice]
        PHONON_NAME -> "en-US"
        else -> null
    }
}

/** Speech recognition models: whisper.cpp, LiteRT-LM (Parakeet, Moonshine, Whisper), Parakeet NPU and ML Kit. */
object AsrModels {
    const val PARAKEET_NAME = "Parakeet TDT 0.6B v3 (LiteRT-LM)"
    const val PARAKEET_URL =
        "https://huggingface.co/litert-community/parakeet-tdt-0.6b-v3/resolve/3ce205aa928f443f423214195cfe83ebe4802826/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm"
    const val PARAKEET_SIZE = 614588752L

    /** OpenAI Whisper Tiny, int8, in Google's LiteRT-LM bundle; the bundle transcribes English. */
    const val WHISPER_LITERT_NAME = "Whisper Tiny int8 (LiteRT-LM)"
    const val WHISPER_LITERT_URL =
        "https://huggingface.co/litert-community/whisper-tiny/resolve/9d0bc311c487b282cd37dc846a0a75624e0bcd74/whisper_tiny_30s_i8.litertlm"
    const val WHISPER_LITERT_SIZE = 41804416L

    /** Moonshine Tiny (English). Its GPU path returns empty text on the Tab S9+, so it runs on the CPU. */
    const val MOONSHINE_NAME = "Moonshine Tiny (LiteRT-LM)"
    const val MOONSHINE_URL =
        "https://huggingface.co/litert-community/moonshine-tiny/resolve/152d4b5527c532b79cf264a6cf414b7a07978c0b/moonshine_tiny_5s_i8.litertlm"
    const val MOONSHINE_SIZE = 29676624L

    /**
     * FUTO's audio-context fine-tuned Whisper (English), 10-second window, as `.litertlm` bundles we built
     * from litert-community/whisper-acft (see timmyboy26/whisper-acft-en-litertlm): short recordings are not
     * padded to Whisper's usual 30 seconds.
     */
    private const val ACFT_BASE = "https://huggingface.co/timmyboy26/whisper-acft-en-litertlm/resolve/8d44e9fef5a82119d95ce99400ee119c3b66ff9a"
    const val ACFT_TINY_NAME = "Whisper ACFT Tiny English (LiteRT-LM)"
    const val ACFT_TINY_URL = "$ACFT_BASE/whisper_acft_tiny_en_10s.litertlm"
    const val ACFT_TINY_SIZE = 59905680L
    const val ACFT_BASE_NAME = "Whisper ACFT Base English (LiteRT-LM)"
    const val ACFT_BASE_URL = "$ACFT_BASE/whisper_acft_base_en_10s.litertlm"
    const val ACFT_BASE_SIZE = 102045960L
    const val ACFT_SMALL_NAME = "Whisper ACFT Small English (LiteRT-LM)"
    const val ACFT_SMALL_URL = "$ACFT_BASE/whisper_acft_small_en_10s.litertlm"
    const val ACFT_SMALL_SIZE = 286931488L

    /**
     * Cohere Transcribe 2 and its nano version (English, verbatim mode with punctuation), litert-community's
     * `.litertlm` conversions in LiteRT-LM's Whisper speech-to-text form, 30-second window, run by the
     * AudioTranscriber task like the Whisper bundles.
     */
    const val COHERE_NAME = "Cohere Transcribe 2 (LiteRT-LM)"
    const val COHERE_URL =
        "https://huggingface.co/litert-community/cohere-transcribe-2.0/resolve/916e66e6cb8539c1b169464efbd2406be4a97a76/cohere-transcribe-2.0_int8.litertlm"
    const val COHERE_SIZE = 2150788112L
    const val COHERE_NANO_NAME = "Cohere Transcribe 2 Nano (LiteRT-LM)"
    const val COHERE_NANO_URL =
        "https://huggingface.co/litert-community/cohere-transcribe-2.0-nano/resolve/f5426b1e94ab3f4db66fda8fcbe473b39b5b6e4a/cohere-transcribe-2.0-nano_int8.litertlm"
    const val COHERE_NANO_SIZE = 451279680L

    /**
     * Recognizers that can transcribe while recording, with text arriving every few seconds or sooner:
     * Parakeet TDT streams with state between 5-second windows, Moonshine works in 5-second windows and ML Kit
     * is a streaming recognizer. The Whisper models wait for a 10 or 30-second window, and the Parakeet NPU
     * engine takes whole recordings, so they transcribe after the recording stops.
     */
    fun supportsLive(model: LLMModel?) =
        model != null && (model.name == PARAKEET_NAME || model.name == MOONSHINE_NAME || isMlKit(model))

    /** English-only recognizers that load in about a second. */
    fun isQuickEnglish(model: LLMModel) = model.name in setOf(MOONSHINE_NAME, WHISPER_LITERT_NAME, ACFT_TINY_NAME, ACFT_BASE_NAME, ACFT_SMALL_NAME)

    /** Model format of the system-managed ML Kit recognizers: no file of ours, AICore owns the weights. */
    const val MLKIT_FORMAT = "mlkit_asr"
    const val MLKIT_BASIC_NAME = "ML Kit Speech Recognition (Basic)"
    const val MLKIT_ADVANCED_NAME = "ML Kit Speech Recognition (Advanced)"
    const val MLKIT_BASIC_URL = "mlkit://asr/basic"
    const val MLKIT_ADVANCED_URL = "mlkit://asr/advanced"

    fun isMlKit(model: LLMModel?) = model?.modelFormat == MLKIT_FORMAT
    fun isMlKitAdvanced(model: LLMModel) = model.url == MLKIT_ADVANCED_URL

    /**
     * The ML Kit recognizers the system had ready when AI Models last asked (or after their download). Settings reads
     * this to show the AI Chat dictation choice only when more than one is ready, without asking the system itself.
     */
    fun mlKitReadyNames(context: android.content.Context): Set<String> =
        context.getSharedPreferences(MLKIT_PREFS, android.content.Context.MODE_PRIVATE)
            .getStringSet(MLKIT_READY_KEY, emptySet()).orEmpty()

    fun setMlKitReady(context: android.content.Context, name: String, ready: Boolean) {
        val prefs = context.getSharedPreferences(MLKIT_PREFS, android.content.Context.MODE_PRIVATE)
        val current = prefs.getStringSet(MLKIT_READY_KEY, emptySet()).orEmpty()
        val next = if (ready) current + name else current - name
        if (next != current) prefs.edit().putStringSet(MLKIT_READY_KEY, next).apply()
    }

    private const val MLKIT_PREFS = "mlkit_asr"
    private const val MLKIT_READY_KEY = "ready_names"
    /** Whisper on whisper.cpp: one ggml model file from ggerganov/whisper.cpp, pinned to a commit. */
    const val WHISPER_CPP_FORMAT = "whisper_cpp"
    const val WHISPER_CPP_BASE_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1"

    fun isWhisperCpp(model: LLMModel?) = model?.modelFormat == WHISPER_CPP_FORMAT

    /**
     * Whisper on the Hexagon NPU: chips the official llama.cpp Snapdragon release has HTP kernels for. On the
     * Tab S9+ it made Large-v3-Turbo 5 to 25 times faster than the CPU. The Adreno GPU (OpenCL) ran Whisper
     * correctly but 17 times slower than the CPU, so it is not offered.
     */
    fun whisperNpuAvailable() = DeviceInfo.isWhisperHexagonSupported()

    /**
     * Whisper on the GPU through ggml's Vulkan backend, on the same chips as GGUF LLMs on Vulkan. Against the CPU it
     * was 7 to 14 times faster on the Exynos 2500, 4 to 9 on the Exynos 2400 and 1.0 to 1.8 on the Dimensity
     * 9300+/9500; the first transcription after loading also compiles the shaders (about 1 to 5 s).
     */
    fun whisperGpuAvailable() = !DeviceInfo.isLlamaCppVulkanBlocked()

    /** Checkpoints trained on English only, which must not be asked to detect the language. */
    fun isEnglishOnly(model: LLMModel) = model.name.contains("English", ignoreCase = true)

    /** Every `.litertlm` recognizer but Granite Speech (Parakeet, Whisper, Moonshine): they run on the MediaPipe AudioTranscriber task. */
    fun isParakeet(model: LLMModel?) = model?.category == "asr" && model.modelFormat == "litertlm" && !isGraniteSpeech(model)

    /**
     * IBM Granite Speech 5.0 2B: a conformer encoder feeding a Granite language model, as a LiteRT-LM bundle that the
     * LiteRT-LM engine runs (not the AudioTranscriber task). English, French, German, Spanish, Portuguese and
     * Japanese. The `_ekv2048` file: audio encoder on the GPU, about 2 minutes of audio per message.
     */
    const val GRANITE_SPEECH_NAME = "Granite Speech 5.0 2B (LiteRT-LM)"
    const val GRANITE_SPEECH_URL =
        "https://huggingface.co/litert-community/granite-speech-5.0-2b/resolve/12e1641d17d05d0159895675f2bc901d6547b64c/granite-speech-5.0-2b_ekv2048.litertlm"
    const val GRANITE_SPEECH_SIZE = 2824472576L

    fun isGraniteSpeech(model: LLMModel?) = model?.name == GRANITE_SPEECH_NAME

    /** Parakeet Ultra and Bark 3.0 as plain LiteRT graphs (int8 for the CPU, float16 for the GPU and NPUs), run by ParakeetUltraEngine. */
    fun isParakeetUltra(model: LLMModel?) = ParakeetLiteRtFamilies.isModel(model?.name)

    /** Parakeet compiled ahead of time for one SoC's NPU: a bare `.tflite` run by ParakeetNpuEngine. */
    const val PARAKEET_NPU_FORMAT = "tflite"

    /** Google's builds. */
    private const val PARAKEET_NPU_GOOGLE =
        "https://huggingface.co/litert-community/parakeet-tdt-0.6b-v3/resolve/3ce205aa928f443f423214195cfe83ebe4802826"

    /**
     * Our builds of the same model, for chips where Google's do not transcribe. The encoder's
     * LayerNorm inputs overflow float16 on those NPUs; android/tools/parakeet_npu scales them down
     * first (LayerNorm is scale-invariant) and recompiles.
     */
    private const val PARAKEET_NPU_FIXED =
        "https://huggingface.co/timmyboy26/parakeet-tdt-0.6b-v3-LiteRT-NPU/resolve/ce9aa1ac52c81e167f80344fc60596df7e2c4dd2"

    /** The same fixed graph compiled for the 8 Elite Gen 6 chips (QAIRT 2.52), pinned to the commit that added them. */
    private const val PARAKEET_NPU_GEN6 =
        "https://huggingface.co/timmyboy26/parakeet-tdt-0.6b-v3-LiteRT-NPU/resolve/97ca3b68f4efeb6b8974224f0488aed0eda9d99f"

    /** One NPU build: the file's SoC tag, the chip's name, the file size and the repo it comes from. */
    data class ParakeetNpuBuild(val tag: String, val chip: String, val sizeBytes: Long, val repo: String = PARAKEET_NPU_GOOGLE) {
        val name get() = "Parakeet TDT 0.6B v3 (NPU $chip)"
        val url get() = "$repo/parakeet_tdt_0.6b_v3_5s_f32_stateful_$tag.tflite"
    }

    // Every build here transcribed a spoken passage word for word on a real device, except Tensor G5,
    // which the owner asked to keep (it failed to load on a Pixel 10 with July 2025 firmware).
    //   Google's builds: Snapdragon 8 Gen 2 (Tab S9+), 8 Gen 3 (Galaxy S24), Tensor G6 (Pixel 11).
    //   Our builds: Snapdragon 8 Elite (Galaxy S25), 8 Elite Gen 5 (Galaxy S26), Dimensity 9300
    //   (Tab S10 Plus), Dimensity 9400 (Tab S11), Dimensity 9500 (Tab S12 Ultra). Google's builds for
    //   the Snapdragon and Dimensity 9400/9500 chips return NaN or a constant from the encoder.
    // Left out: Snapdragon 8 Gen 1 fails with either build (167 s for 13 s of audio, empty transcript).
    // Our builds for eight more MediaTek chips are in the repo but have not run on a device.
    val parakeetNpuBuilds = listOf(
        ParakeetNpuBuild("Qualcomm_SM8550", "Snapdragon 8 Gen 2", 1274838752L),
        ParakeetNpuBuild("Qualcomm_SM8650", "Snapdragon 8 Gen 3", 1274834656L),
        ParakeetNpuBuild("Qualcomm_SM8750", "Snapdragon 8 Elite", 1273652872L, PARAKEET_NPU_FIXED),
        ParakeetNpuBuild("Qualcomm_SM8850", "Snapdragon 8 Elite Gen 5", 1275852424L, PARAKEET_NPU_FIXED),
        ParakeetNpuBuild("Qualcomm_SM8950", "Snapdragon 8 Elite Gen 6", 1274572656L, PARAKEET_NPU_GEN6),
        ParakeetNpuBuild("Qualcomm_SM8975", "Snapdragon 8 Elite Extreme Gen 6", 1273642864L, PARAKEET_NPU_GEN6),
        ParakeetNpuBuild("Google_Tensor_G5", "Google Tensor G5", 1292830512L),
        ParakeetNpuBuild("Google_Tensor_G6", "Google Tensor G6", 1303768096L),
        ParakeetNpuBuild("MediaTek_MT6989", "MediaTek Dimensity 9300", 1255862476L, PARAKEET_NPU_FIXED),
        ParakeetNpuBuild("MediaTek_MT6991", "MediaTek Dimensity 9400", 1255987308L, PARAKEET_NPU_FIXED),
        ParakeetNpuBuild("MediaTek_MT6993", "MediaTek Dimensity 9500", 1257704612L, PARAKEET_NPU_FIXED),
    )

    /** The NPU build compiled for [soc] (Build.SOC_MODEL), or null when none works on that chip. */
    fun parakeetNpuBuild(soc: String): ParakeetNpuBuild? {
        val chip = soc.uppercase().replace(Regex("[^A-Z0-9]"), "")
        return parakeetNpuBuilds.firstOrNull { build ->
            if (build.tag == "Google_Tensor_G5" && !DeviceInfo.tensorNpuRuntimeReady()) return@firstOrNull false
            val id = build.tag.substringAfter('_').uppercase().replace("_", "")
            // Qualcomm appends a "P" to the same chip's faster bin; MediaTek adds a revision suffix.
            if (build.tag.startsWith("MediaTek")) chip.startsWith(id) else chip == id || chip == id + "P"
        }
    }

    fun isParakeetNpu(model: LLMModel?) = model?.category == "asr" && model.modelFormat == PARAKEET_NPU_FORMAT
}
