package com.llmhub.llmhub.viewmodels

import android.app.Application
import android.os.SystemClock
import androidx.annotation.StringRes
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.ConfigScope
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.hasDownloadedVisionProjector
import com.llmhub.llmhub.data.isLfm3Omni
import com.llmhub.llmhub.inference.LlamaCppVoiceSession
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.inference.SpeechProjectorBackend
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.ui.components.AudioInputService
import com.llmhub.llmhub.ui.components.VoicePcmPlayer
import com.llmhub.llmhub.utils.AudioConversionUtils
import java.util.Locale
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/**
 * A language of the Translator's conversation mode: [englishName] goes into LFM3 Omni's prompts; [speaks] when the model
 * card lists it among the speech languages (the others are translated to text only).
 */
data class LiveTranslatorLanguage(
    val code: String,
    val englishName: String,
    @StringRes val nameRes: Int,
    val speaks: Boolean,
) {
    /** The name in "Perform TTS in <language> ...": the card asks for American or British English. */
    val speechName: String get() = if (code == "en") "American English" else englishName
}

/**
 * LFM3 Omni 2B's languages (its model card): the text languages and the speech languages, together. Translation to or
 * from English works best, says the card.
 */
val liveTranslatorLanguages: List<LiveTranslatorLanguage> = listOf(
    LiveTranslatorLanguage("en", "English", R.string.lang_english, true),
    LiveTranslatorLanguage("ar", "Arabic", R.string.lang_arabic, true),
    LiveTranslatorLanguage("zh", "Chinese", R.string.lang_chinese, true),
    LiveTranslatorLanguage("da", "Danish", R.string.lang_danish, true),
    LiveTranslatorLanguage("nl", "Dutch", R.string.lang_dutch, true),
    LiveTranslatorLanguage("fi", "Finnish", R.string.lang_finnish, true),
    LiveTranslatorLanguage("fr", "French", R.string.lang_french, true),
    LiveTranslatorLanguage("de", "German", R.string.lang_german, true),
    LiveTranslatorLanguage("el", "Greek", R.string.lang_greek, true),
    LiveTranslatorLanguage("he", "Hebrew", R.string.lang_hebrew, true),
    LiveTranslatorLanguage("hi", "Hindi", R.string.lang_hindi, false),
    LiveTranslatorLanguage("id", "Indonesian", R.string.lang_indonesian, false),
    LiveTranslatorLanguage("it", "Italian", R.string.lang_italian, true),
    LiveTranslatorLanguage("ja", "Japanese", R.string.lang_japanese, true),
    LiveTranslatorLanguage("ko", "Korean", R.string.lang_korean, true),
    LiveTranslatorLanguage("pl", "Polish", R.string.lang_polish, true),
    LiveTranslatorLanguage("pt", "Portuguese", R.string.lang_portuguese, true),
    LiveTranslatorLanguage("pt-PT", "European Portuguese", R.string.lang_portuguese_portugal, true),
    LiveTranslatorLanguage("ru", "Russian", R.string.lang_russian, false),
    LiveTranslatorLanguage("es", "Spanish", R.string.lang_spanish, true),
    LiveTranslatorLanguage("es-419", "Latin American Spanish", R.string.lang_spanish_latin_america, true),
    LiveTranslatorLanguage("sv", "Swedish", R.string.lang_swedish, true),
    LiveTranslatorLanguage("th", "Thai", R.string.lang_thai, false),
    LiveTranslatorLanguage("tr", "Turkish", R.string.lang_turkish, true),
    LiveTranslatorLanguage("vi", "Vietnamese", R.string.lang_vietnamese, false),
)

/**
 * The Translator's conversation mode: two people, two languages, one phone. Each person taps their button and speaks;
 * LFM3 Omni 2B translates the phrase into the other person's language as text (its model card's speech translation
 * prompt), then reads it out (its card's speech synthesis prompt), and writes down what was said while the voice plays.
 * Every phrase starts from a fresh conversation, so the wait stays the same however long the two people talk.
 */
class LiveTranslatorViewModel(application: Application) : AndroidViewModel(application) {
    companion object {
        private const val TAG = "LiveTranslator"
        /** LFM3 Omni's speech translation prompt (model card, Translation). */
        fun translatePrompt(from: LiveTranslatorLanguage, to: LiveTranslatorLanguage) =
            "Please translate the following spoken ${from.englishName} into ${to.englishName} text."
        /** The same request for a phrase given as text (the debug screenshot hook, see [translateScripted]). */
        fun translateTextPrompt(from: LiveTranslatorLanguage, to: LiveTranslatorLanguage) =
            "Please translate the following ${from.englishName} text into ${to.englishName} text."
        /** LFM3 Omni's speech synthesis prompt (model card, Speech synthesis). */
        fun speechPrompt(language: LiveTranslatorLanguage, male: Boolean) =
            "Perform TTS in ${language.speechName} using a ${if (male) "male" else "female"} voice."
        /** One phrase at most: the length the model card's examples hear at once. */
        const val MAX_PHRASE_MS = 30_000L
        /** Each phrase starts over, so a short context holds the prompt, 30 s of speech and the reply. */
        private const val CONTEXT_WINDOW = 4096
        private const val MAX_TURNS = 40
    }

    /** [BOTTOM]: the phone's owner, in [languageA]. [TOP]: the person across, in [languageB]. */
    enum class Side { TOP, BOTTOM }

    /** What the conversation is doing now. */
    enum class Phase { IDLE, LISTENING, TRANSLATING, SPEAKING }

    /**
     * One phrase: [from] said [heard] (written down after the translation) in [sourceCode], translated into
     * [targetCode] as [translation]; [speech] is the spoken translation at [sampleRate], for playing it again.
     */
    data class Turn(
        val id: String,
        val from: Side,
        val sourceCode: String,
        val targetCode: String,
        val heard: String = "",
        val translation: String = "",
        val speech: FloatArray? = null,
        val sampleRate: Int = 24000,
        val done: Boolean = false,
    )

    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val prefs = application.getSharedPreferences("live_translator_prefs", android.content.Context.MODE_PRIVATE)

    private val _models = MutableStateFlow<List<LLMModel>>(emptyList())
    val models: StateFlow<List<LLMModel>> = _models.asStateFlow()
    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()
    private val _selectedBackend = MutableStateFlow(LlmBackend.CPU)
    val selectedBackend: StateFlow<LlmBackend> = _selectedBackend.asStateFlow()
    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()
    /** Where the speech projector runs (it hears the phrase and makes the voice), apart from the model; CPU by default. */
    private val _audioBackend = MutableStateFlow(
        prefs.getString("audio_backend", null)?.let { runCatching { SpeechProjectorBackend.valueOf(it) }.getOrNull() }
            // GPU is offered on Exynos only (slower than the CPU elsewhere): a saved GPU choice loads on the CPU there.
            ?.takeIf { it != SpeechProjectorBackend.GPU || DeviceInfo.isExynos() }
            ?: SpeechProjectorBackend.CPU
    )
    val audioBackend: StateFlow<SpeechProjectorBackend> = _audioBackend.asStateFlow()

    private val _isLoadingModel = MutableStateFlow(false)
    val isLoadingModel: StateFlow<Boolean> = _isLoadingModel.asStateFlow()
    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()
    private val _loadError = MutableStateFlow<String?>(null)
    val loadError: StateFlow<String?> = _loadError.asStateFlow()
    /** A short notice for the screen (nothing was heard, say); cleared once shown. */
    private val _notice = MutableStateFlow<Int?>(null)
    val notice: StateFlow<Int?> = _notice.asStateFlow()

    private val _languageA = MutableStateFlow(language(prefs.getString("language_a", null)) ?: defaultLanguageA())
    val languageA: StateFlow<LiveTranslatorLanguage> = _languageA.asStateFlow()
    private val _languageB = MutableStateFlow(language(prefs.getString("language_b", null)) ?: defaultLanguageB(_languageA.value))
    val languageB: StateFlow<LiveTranslatorLanguage> = _languageB.asStateFlow()
    private val _maleVoice = MutableStateFlow(prefs.getBoolean("male_voice", false))
    val maleVoice: StateFlow<Boolean> = _maleVoice.asStateFlow()
    /** The Translator is in conversation mode (its settings sheet's Mode), not text mode. */
    private val _conversationMode = MutableStateFlow(prefs.getBoolean("conversation_mode", false))
    val conversationMode: StateFlow<Boolean> = _conversationMode.asStateFlow()

    fun setConversationMode(on: Boolean) {
        _conversationMode.value = on
        prefs.edit().putBoolean("conversation_mode", on).apply()
    }

    /** Face to face: the top half is turned around for the person across the table. */
    private val _faceToFace = MutableStateFlow(prefs.getBoolean("face_to_face", true))
    val faceToFace: StateFlow<Boolean> = _faceToFace.asStateFlow()

    private val _phase = MutableStateFlow(Phase.IDLE)
    val phase: StateFlow<Phase> = _phase.asStateFlow()
    /** Who is speaking or being translated now. */
    private val _activeSide = MutableStateFlow<Side?>(null)
    val activeSide: StateFlow<Side?> = _activeSide.asStateFlow()
    private val _turns = MutableStateFlow<List<Turn>>(emptyList())
    val turns: StateFlow<List<Turn>> = _turns.asStateFlow()

    val speechPlayer = VoicePcmPlayer()
    private val recorder = AudioInputService(application)
    val audioLevel: StateFlow<Float> get() = recorder.audioLevel

    private var session: LlamaCppVoiceSession? = null
    private var listenJob: Job? = null
    private var translateJob: Job? = null
    private var transcribeJob: Job? = null

    init {
        recorder.onRecordingAutoStopped = { finishListening(manual = false) }
        viewModelScope.launch {
            val all = ModelAvailabilityProvider.loadAvailableModels(getApplication(), includeAsr = false)
            // Omni hears and speaks only through its projector (the vision toggle's check).
            val omni = all.filter { it.isLfm3Omni() && it.hasDownloadedVisionProjector(getApplication()) }
            _models.value = omni
            val saved = prefs.getString("selected_model_name", null)
            val model = omni.firstOrNull { it.name == saved } ?: omni.firstOrNull()
            if (model != null) selectModel(model)
            if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) _isModelLoaded.value = true
        }
    }

    /**
     * Debug screenshot mock mode (the model shows as loaded from init): the conversation holds live_translator.json's entry for
     * [appLanguage] (the app's language code): the bottom person said it in English, the top person reads it in the
     * entry's target language. Face to face is off (nothing upside down); nothing is saved, loaded or run.
     */
    fun showScreenshotMock(appLanguage: String) {
        val all = com.llmhub.llmhub.debug.ScreenshotHooks.mockJson("live_translator.json") ?: return
        val entry = all.optJSONObject(appLanguage) ?: all.optJSONObject(appLanguage.substringBefore('-')) ?: all.optJSONObject("en") ?: return
        val targetCode = entry.optString("target")
        val target = screenshotMockLanguage(targetCode) ?: return
        _languageA.value = language("en") ?: return
        _languageB.value = target
        _faceToFace.value = false
        _phase.value = Phase.IDLE
        _activeSide.value = null
        _turns.value = listOf(
            Turn(id = "screenshot_mock", from = Side.BOTTOM, sourceCode = "en", targetCode = targetCode,
                heard = entry.optString("heard"), translation = entry.optString("reply"), done = true)
        )
    }

    /** A mock entry's target language: one of the conversation languages, else named from the Translator's list. */
    private fun screenshotMockLanguage(code: String): LiveTranslatorLanguage? {
        language(code)?.let { return it }
        val alias = when (code) {
            "zh-Hant" -> "zh-TW"
            "fil" -> "tl"
            "nb" -> "no"
            else -> code
        }
        language(alias)?.let { return it.copy(code = code) }
        val base = language(code.substringBefore('-'))
        if (base != null && alias == code) return base.copy(code = code)
        val nameRes = com.llmhub.llmhub.screens.supportedLanguages.firstOrNull { it.code == alias }?.nameResId ?: return null
        val englishName = com.llmhub.llmhub.screens.languageCodeToEnglishName[alias] ?: code
        return LiveTranslatorLanguage(code, englishName, nameRes, speaks = base?.speaks ?: false)
    }

    private fun language(code: String?) = liveTranslatorLanguages.firstOrNull { it.code == code }

    private fun defaultLanguageA() = language(Locale.getDefault().language) ?: liveTranslatorLanguages.first()

    private fun defaultLanguageB(a: LiveTranslatorLanguage) = if (a.code == "en") language("es")!! else language("en")!!

    fun language(side: Side): LiveTranslatorLanguage = if (side == Side.BOTTOM) _languageA.value else _languageB.value

    fun setLanguage(side: Side, language: LiveTranslatorLanguage) {
        if (side == Side.BOTTOM) _languageA.value = language else _languageB.value = language
        prefs.edit().putString(if (side == Side.BOTTOM) "language_a" else "language_b", language.code).apply()
    }

    fun swapLanguages() {
        val a = _languageA.value
        setLanguage(Side.BOTTOM, _languageB.value)
        setLanguage(Side.TOP, a)
    }

    fun setMaleVoice(male: Boolean) {
        _maleVoice.value = male
        prefs.edit().putBoolean("male_voice", male).apply()
    }

    fun setFaceToFace(on: Boolean) {
        _faceToFace.value = on
        prefs.edit().putBoolean("face_to_face", on).apply()
    }

    fun selectModel(model: LLMModel) {
        if (_isModelLoaded.value) unloadModel()
        _selectedModel.value = model
        val saved = prefs.getString("backend_${model.name}", null)?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
        _selectedBackend.value = when {
            !DeviceInfo.offersGpu(model) -> LlmBackend.CPU
            saved != null -> saved
            else -> model.defaultLlmBackend()
        }
        _selectedNpuDeviceId.value = if (_selectedBackend.value == LlmBackend.GPU) prefs.getString("npu_device_${model.name}", null) else null
        prefs.edit().putString("selected_model_name", model.name).apply()
    }

    fun selectBackend(backend: LlmBackend, deviceId: String?) {
        if (_isModelLoaded.value) unloadModel()
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        _selectedModel.value?.let {
            prefs.edit().putString("backend_${it.name}", backend.name).putString("npu_device_${it.name}", deviceId).apply()
        }
    }

    fun selectAudioBackend(backend: SpeechProjectorBackend) {
        if (backend == _audioBackend.value) return
        if (_isModelLoaded.value) unloadModel()
        _audioBackend.value = backend
        prefs.edit().putString("audio_backend", backend.name).apply()
    }

    fun clearError() { _loadError.value = null }
    fun clearNotice() { _notice.value = null }

    fun loadModel() {
        val model = _selectedModel.value ?: return
        if (_isLoadingModel.value || _isModelLoaded.value) return
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) {
            // Debug screenshot mock mode: the model counts as loaded, nothing is loaded.
            _isModelLoaded.value = true
            return
        }
        if (!model.hasDownloadedVisionProjector(getApplication())) {
            // No projector yet: it can't hear or speak, so it doesn't load.
            _loadError.value = getApplication<Application>().getString(R.string.voice_model_needs_projector, model.name)
            return
        }
        viewModelScope.launch {
            _isLoadingModel.value = true
            _loadError.value = null
            try {
                (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)
                inferenceService.setGenerationParameters(null, null, null, null, enableThinking = null,
                    contextWindow = minOf(model.contextWindowSize, CONTEXT_WINDOW))
                ModelPreferences.activeScope = ConfigScope.LIVE_TRANSLATOR
                (inferenceService as? UnifiedInferenceService)?.setNextSpeechProjectorBackend(_audioBackend.value)
                val start = SystemClock.elapsedRealtime()
                // No camera here: the vision encoder stays off.
                inferenceService.loadModel(model, _selectedBackend.value, disableVision = true, disableAudio = false,
                    deviceId = _selectedNpuDeviceId.value)
                session = (inferenceService as? UnifiedInferenceService)?.openVoiceSession("")
                    ?: throw Exception(getApplication<Application>().getString(R.string.voice_model_needs_projector, model.name))
                android.util.Log.i(TAG, "Loaded ${model.name} in ${SystemClock.elapsedRealtime() - start} ms")
                _isModelLoaded.value = true
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Failed to load model"
                _isModelLoaded.value = false
            } finally {
                _isLoadingModel.value = false
            }
        }
    }

    /** Stops listening, the translation and the voice first, then unloads the model. */
    fun unloadModel() {
        // NonCancellable: leaving the screen clears this view model, whose scope is then cancelled (see Live Camera).
        viewModelScope.launch(NonCancellable) {
            stopEverything()
            session?.let { it.stop(); it.close() }
            session = null
            try {
                inferenceService.unloadModel()
                android.util.Log.i(TAG, "Unloaded the model")
            } catch (e: Exception) {
                android.util.Log.e(TAG, "Unload failed", e)
            }
            _isModelLoaded.value = false
        }
    }

    private suspend fun stopEverything() {
        listenJob?.cancel()
        if (recorder.isRecording()) recorder.stopRecording()
        session?.stop()
        translateJob?.cancel()
        transcribeJob?.cancel()
        speechPlayer.stop()
        _phase.value = Phase.IDLE
        _activeSide.value = null
    }

    /**
     * [side]'s button: starts listening, stops listening (the phrase so far is translated), or stops the voice and
     * listens. Busy while a phrase is being translated.
     */
    fun onSpeakTapped(side: Side) {
        when (_phase.value) {
            Phase.LISTENING -> if (_activeSide.value == side) finishListening(manual = true) else {
                cancelListening()
                startListening(side)
            }
            Phase.TRANSLATING -> Unit
            Phase.SPEAKING, Phase.IDLE -> startListening(side)
        }
    }

    private fun startListening(side: Side) {
        if (!_isModelLoaded.value) return
        speechPlayer.stop()
        // A voice still being made, or a transcription still running, gives way to the new phrase.
        if (translateJob?.isActive == true || transcribeJob?.isActive == true) {
            session?.stop()
            translateJob?.cancel()
            transcribeJob?.cancel()
        }
        _activeSide.value = side
        _phase.value = Phase.LISTENING
        listenJob = viewModelScope.launch {
            recorder.useEchoCanceler = false
            recorder.echoGuard = false
            // Waits for the voice, ends on a pause; the tap ends it too.
            recorder.waitForSpeech = true
            recorder.silenceAutoStopEnabled = true
            recorder.maxDurationMs = MAX_PHRASE_MS
            if (!recorder.startRecording()) {
                _phase.value = Phase.IDLE
                _activeSide.value = null
            }
        }
    }

    private fun cancelListening() {
        listenJob?.cancel()
        viewModelScope.launch { if (recorder.isRecording()) recorder.stopRecording() }
        _phase.value = Phase.IDLE
        _activeSide.value = null
    }

    /** [manual]: the user tapped stop, so what they said is kept even if the level stayed low. */
    private fun finishListening(manual: Boolean) {
        val side = _activeSide.value ?: return
        if (_phase.value != Phase.LISTENING) return
        _phase.value = Phase.TRANSLATING
        translateJob = viewModelScope.launch {
            listenJob?.join()
            val wav = recorder.stopRecording(forceKeep = manual)
            val pcm = wav?.let { AudioConversionUtils.float32WavToFloats(it) } ?: FloatArray(0)
            if (pcm.size < 16000 / 4) {
                _notice.value = R.string.live_translator_nothing_heard
                _phase.value = Phase.IDLE
                _activeSide.value = null
                return@launch
            }
            translate(side, pcm)
        }
    }

    /**
     * Debug screenshot hook only (ScreenshotHooks.translatorUtterance): [side] said [text], given as text instead of
     * the microphone. The translation and its voice are the normal path; nothing needs writing down afterwards.
     */
    fun translateScripted(side: Side, text: String) {
        if (!_isModelLoaded.value || _phase.value == Phase.TRANSLATING || _phase.value == Phase.LISTENING) return
        speechPlayer.stop()
        _activeSide.value = side
        _phase.value = Phase.TRANSLATING
        translateJob = viewModelScope.launch { translate(side, FloatArray(0), heardText = text) }
    }

    /** [heardText]: the phrase as text, instead of [pcm] (the debug screenshot hook, see [translateScripted]). */
    private suspend fun translate(side: Side, pcm: FloatArray, heardText: String? = null) {
        val s = session ?: return
        val from = language(side)
        val to = language(if (side == Side.BOTTOM) Side.TOP else Side.BOTTOM)
        val male = _maleVoice.value
        val turnId = UUID.randomUUID().toString()
        _turns.value = (_turns.value + Turn(turnId, side, from.code, to.code, heard = heardText.orEmpty())).takeLast(MAX_TURNS)
        fun update(change: (Turn) -> Turn) {
            _turns.value = _turns.value.map { if (it.id == turnId) change(it) else it }
        }
        val start = SystemClock.elapsedRealtime()
        var translated = ""
        try {
            // 1. The phrase, translated as text.
            s.restart(if (heardText != null) translateTextPrompt(from, to) else translatePrompt(from, to), emptyList())
            val raw = StringBuilder()
            s.respond(pcm, text = heardText, reply = LlamaCppVoiceSession.Reply.TEXT).collect { event ->
                if (event is LlamaCppVoiceSession.Event.Text) {
                    raw.append(event.text)
                    update { it.copy(translation = cleanTranslation(raw.toString())) }
                }
            }
            translated = cleanTranslation(raw.toString())
            val textMs = SystemClock.elapsedRealtime() - start
            if (translated.isBlank()) {
                _turns.value = _turns.value.filter { it.id != turnId }
                _notice.value = R.string.live_translator_nothing_heard
                return
            }
            update { it.copy(translation = translated) }

            // 2. The translation, read out in the other person's language (when the model speaks it).
            var firstAudioMs = -1L
            if (to.speaks) {
                _phase.value = Phase.SPEAKING
                s.restart(speechPrompt(to, male), emptyList())
                val chunks = ArrayList<FloatArray>()
                speechPlayer.begin(s.sampleRate)
                try {
                    s.respond(FloatArray(0), text = translated, reply = LlamaCppVoiceSession.Reply.SPEECH).collect { event ->
                        if (event is LlamaCppVoiceSession.Event.Audio) {
                            if (firstAudioMs < 0) firstAudioMs = SystemClock.elapsedRealtime() - start
                            chunks += event.pcm
                            speechPlayer.write(event.pcm)
                        }
                    }
                } finally {
                    speechPlayer.end()
                }
                val all = FloatArray(chunks.sumOf { it.size })
                var at = 0
                for (c in chunks) { c.copyInto(all, at); at += c.size }
                update { it.copy(speech = all, sampleRate = s.sampleRate) }
            }
            android.util.Log.i(TAG, "Phrase ${from.code}->${to.code}: ${"%.1f".format(pcm.size / 16000.0)} s heard, " +
                "translation in $textMs ms, first speech at $firstAudioMs ms, all in ${SystemClock.elapsedRealtime() - start} ms: '$translated'")
        } catch (_: CancellationException) {
            return
        } catch (e: Exception) {
            android.util.Log.e(TAG, "Phrase failed", e)
            _loadError.value = e.message ?: "Translation failed"
        } finally {
            update { it.copy(done = true) }
            if (_phase.value == Phase.TRANSLATING || _phase.value == Phase.SPEAKING) {
                _phase.value = Phase.IDLE
                _activeSide.value = null
            }
        }

        // 3. What was said, written down for the speaker while the voice plays (the second sequence: nothing else moves).
        if (translated.isNotBlank() && heardText == null) {
            transcribeJob = viewModelScope.launch {
                val heard = s.transcribe(pcm, from.englishName).orEmpty()
                if (heard.isNotBlank()) update { it.copy(heard = heard) }
            }
        }
    }

    /** The translation as written: no surrounding quotes, no "<Language>:" label in front. */
    private fun cleanTranslation(raw: String): String {
        var text = raw.trim()
        val label = Regex("^[A-Za-z ]{2,24}:\\s*")
        if (label.containsMatchIn(text) && liveTranslatorLanguages.any { text.startsWith("${it.englishName}:") }) {
            text = text.replaceFirst(label, "")
        }
        if (text.length >= 2 && text.first() in "\"“「" && text.last() in "\"”」") {
            text = text.substring(1, text.length - 1).trim()
        }
        return text
    }

    /** Plays a translation's voice again. */
    fun replay(turn: Turn) {
        val speech = turn.speech ?: return
        if (_phase.value == Phase.LISTENING || _phase.value == Phase.TRANSLATING) return
        speechPlayer.stop()
        speechPlayer.begin(turn.sampleRate)
        speechPlayer.write(speech)
        speechPlayer.end()
    }

    fun clearConversation() {
        if (_phase.value == Phase.TRANSLATING) return
        speechPlayer.stop()
        _turns.value = emptyList()
    }

    /** The screen is going away: the microphone closes and the voice stops (the model unloads in [unloadModel]). */
    fun stopListeningAndVoice() {
        viewModelScope.launch(NonCancellable) {
            listenJob?.cancel()
            if (recorder.isRecording()) recorder.stopRecording()
            speechPlayer.stop()
        }
    }

    override fun onCleared() {
        recorder.onRecordingAutoStopped = null
        speechPlayer.release()
        super.onCleared()
    }
}
