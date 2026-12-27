package com.llmhub.llmhub.viewmodels

import com.llmhub.llmhub.data.hasDownloadedVisionProjector

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.inference.SpeechProjectorBackend
import com.llmhub.llmhub.data.CreatorEntity
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.data.hasNativeVoiceSupport
import com.llmhub.llmhub.data.isLfm3
import com.llmhub.llmhub.data.isLfm3Speech
import com.llmhub.llmhub.inference.LlamaCppVoiceSession
import com.llmhub.llmhub.ui.components.VoicePcmPlayer
import com.llmhub.llmhub.data.featureThinking
import com.llmhub.llmhub.data.putFeatureThinking
import com.llmhub.llmhub.inference.WhisperBackend
import com.llmhub.llmhub.inference.InferenceService
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.utils.AudioConversionUtils
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * The system prompt of a voice chat with one of the user's creAItors: [creatorPrompt] (its saved prompt, as in AI Chat)
 * and then what a spoken conversation needs. [speaks]: the model hears and speaks itself (LFM3 Audio / Omni).
 */
internal fun creatorVoicePrompt(creatorPrompt: String, speaks: Boolean): String {
    // The prompt goes out as a "system: / user: / assistant:" transcript: an example dialogue in the creAItor's own text
    // must not start a line with one of those labels, or it would be read as real turns.
    val persona = withoutWrittenLayout(savedCreatorPrompt(creatorPrompt)).trim()
        .replace(Regex("(?im)^[ \\t]*(?=(?:system|user|assistant):)"), "- ")
    val voice = if (speaks) {
        "This is a spoken conversation. Stay in the role described above for all of it. Answer naturally and briefly, " +
            "the way people talk, and give more detail only when asked. Respond with interleaved text and audio."
    } else {
        "This is a spoken conversation: the user talks to you and your reply is read aloud. " +
            "Stay in the role described above for all of it. " +
            "Match the length of your reply to what the user says, and keep it conversational. " +
            "Reply in plain sentences that sound natural when spoken, with no headings, lists, tables or emojis, " +
            "even if the role above asks for them. " +
            "Do not output role labels like 'assistant:' or 'user:'. " +
            "If the user's words are unclear, ask one brief clarification question."
    }
    return "$persona\n\n$voice"
}

/** A creAItor's saved prompt. One made by a thinking model in an older version holds its reasoning too: that part is left out. */
private fun savedCreatorPrompt(saved: String): String {
    val answer = com.llmhub.llmhub.components.getDisplayContentWithoutThinking(saved)
    return if (answer.isBlank() || answer == saved) saved else creatorSystemPrompt(answer)
}

private val FORMAT_LABEL = Regex(
    "(?i)^(\\s*(?:[-*•]\\s+|\\d+[.)]\\s+)?(?:#{1,6}\\s+)?(?:\\*\\*|__)?\\s*(?:\\d+[.)]\\s*)?(?:(?:output|response|reply|answer) )?" +
        "(?:format|formato|formát|formaat|формат|格式|形式|フォーマット|형식|التنسيق)" +
        "\\s*(?:(?:\\*\\*|__)\\s*[:：]?|[:：]\\s*(?:\\*\\*|__)?|$))(.*)$"
)
private val NEXT_SECTION = Regex(
    "(?i)^\\s*(?:#{1,6}\\s+\\S.*|" +
        "(?:[-*•]\\s+|\\d+[.)]\\s+)?(?:\\*\\*|__)?\\s*(?:personality|persona|context|task)\\s*(?:\\*\\*|__|[:：]).*|" +
        "(?:\\*\\*|__)[^*_]{1,60}(?:[:：]\\s*(?:\\*\\*|__).*|(?:\\*\\*|__)\\s*(?:[:：].*)?))$"
)
private val WRITTEN_LAYOUT = Regex(
    "(?i)markdown|\\b(?:headings?|headers?|subheadings?|bullets?|bulleted|bullet-points?|numbered lists?|lists|tables?|sections?|" +
        "code blocks?|bold|bolding|italics?|emojis?)\\b"
)
private val SENTENCE_BREAK = Regex("(?<=[.!?])(?<!e\\.g\\.)(?<!i\\.e\\.)\\s+(?=[\\p{Lu}\\p{Lo}])")
private val LIST_MARK = Regex("^\\s*(?:[-*•]|\\d+[.)])\\s+")

/**
 * [persona] without the sentences of its Format section about how written text looks (markdown, headings, bullet points,
 * sections). creAItors are written for AI Chat, and a small model follows those over the "no headings" that VibeVoice adds
 * after them: it read "Overview" out before every answer. Everything else in the section stays.
 */
internal fun withoutWrittenLayout(persona: String): String {
    fun spoken(text: String): String {
        val mark = LIST_MARK.find(text)?.value.orEmpty()
        val kept = text.removePrefix(mark).split(SENTENCE_BREAK).filterNot { WRITTEN_LAYOUT.containsMatchIn(it) }
        return if (kept.all { it.isBlank() }) "" else mark + kept.joinToString(" ")
    }

    val out = mutableListOf<String>()
    var label: String? = null
    val section = mutableListOf<String>()
    fun closeSection() {
        // A Format label with nothing left under it goes too.
        label?.let { if (section.any { line -> line.isNotBlank() }) { out += it + section.first(); out += section.drop(1) } }
        label = null
        section.clear()
    }
    for (line in persona.lines()) {
        val format = FORMAT_LABEL.find(line)
        when {
            format != null -> {
                closeSection()
                label = format.groupValues[1]
                section += spoken(format.groupValues[2])
            }
            label == null -> out += line
            NEXT_SECTION.matches(line) -> { closeSection(); out += line }
            line.isBlank() -> section += line
            else -> spoken(line).takeIf { it.isNotBlank() }?.let { section += it }
        }
    }
    closeSection()
    return out.joinToString("\n")
}

class VibeVoiceViewModel(application: Application) : AndroidViewModel(application), com.llmhub.llmhub.components.HandsFreeVoiceModel {
    companion object {
        private const val VIBEVOICE_SYSTEM_PROMPT = """
            You are VibeVoice, a natural real-time conversation assistant.
            Keep responses conversational and useful.
            Match response length to the user's request.
            For simple requests, keep it brief.
            For "why/how/explain/compare/steps" requests, give a fuller multi-sentence answer.
            Respond to the meaning of what the user said in audio.
            Do not transcribe or repeat the user's words verbatim.
            Do not output role labels like 'assistant:' or 'user:'.
            If audio is unclear, ask one brief clarification question.
        """

        /** For a model that speaks itself (LFM3 Audio / Omni): short spoken answers. */
        const val VIBEVOICE_SPEECH_SYSTEM_PROMPT =
            "You are VibeVoice, a friendly voice assistant in a spoken conversation. Answer naturally and briefly, " +
            "the way people talk, and give more detail only when asked. Respond with interleaved text and audio."

        private const val VOICE_FALLBACK_REPLY = "I heard you, but I missed part of that. Could you repeat it briefly?"
    }

    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val chatRepository = (application as com.llmhub.llmhub.LlmHubApplication).chatRepository
    private val prefs = application.getSharedPreferences("vibevoice_prefs", android.content.Context.MODE_PRIVATE)

    data class VoiceTurn(
        val id: String,
        val userText: String,
        val assistantText: String
    )

    private val _availableLlmModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableLlmModels: StateFlow<List<LLMModel>> = _availableLlmModels.asStateFlow()

    // Compatibility field so VibeVoiceScreen doesn't break
    val availableModels: StateFlow<List<LLMModel>> = _availableLlmModels.asStateFlow()

    private val _availableAsrModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableAsrModels: StateFlow<List<LLMModel>> = _availableAsrModels.asStateFlow()

    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()

    private val _selectedVoiceModel = MutableStateFlow<LLMModel?>(null)
    val selectedVoiceModel: StateFlow<LLMModel?> = _selectedVoiceModel.asStateFlow()

    private val _hasRequiredModels = MutableStateFlow(false)
    val hasRequiredModels: StateFlow<Boolean> = _hasRequiredModels.asStateFlow()

    private val _selectedBackend = MutableStateFlow(LlmBackend.CPU)
    val selectedBackend: StateFlow<LlmBackend> = _selectedBackend.asStateFlow()

    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()

    private val _selectedAsrBackend = MutableStateFlow(
        if (DeviceInfo.isQualcommNpuSupported()) WhisperBackend.NPU else WhisperBackend.CPU
    )
    val selectedAsrBackend: StateFlow<WhisperBackend> = _selectedAsrBackend.asStateFlow()

    private val _enableThinking = MutableStateFlow(false)
    val enableThinking: StateFlow<Boolean> = _enableThinking.asStateFlow()

    private val _transcription = MutableStateFlow("")
    val transcription: StateFlow<String> = _transcription.asStateFlow()

    /** Transcribe while the user speaks (voice models where [com.llmhub.llmhub.data.AsrModels.supportsLive]). */
    private val _liveEnabled = MutableStateFlow(prefs.getBoolean("live_transcription", false))
    val liveEnabled: StateFlow<Boolean> = _liveEnabled.asStateFlow()

    /**
     * Live conversation: the microphone stays on while the reply plays, so talking over it interrupts it.
     * Off: the microphone is closed while the model answers and opens again after the reply.
     */
    private val _liveConversation = MutableStateFlow(prefs.getBoolean("vibevoice_live_conversation", false))
    override val liveConversation: StateFlow<Boolean> = _liveConversation.asStateFlow()

    /** Hold to talk: the microphone listens only while the orb is held. */
    private val _holdToTalk = MutableStateFlow(prefs.getBoolean("vibevoice_hold_to_talk", false))
    override val holdToTalk: StateFlow<Boolean> = _holdToTalk.asStateFlow()

    /** The conversation mode: take turns (both false), live conversation or hold to talk; never both. */
    fun setConversationMode(live: Boolean, hold: Boolean) {
        _liveConversation.value = live && !hold
        _holdToTalk.value = hold
        prefs.edit().putBoolean("vibevoice_live_conversation", live && !hold).putBoolean("vibevoice_hold_to_talk", hold).apply()
    }

    /** Noise filter and interrupt strength sliders, 0..1 (0.5 = the built-in levels). This feature's own settings. */
    private val _noiseFilter = MutableStateFlow(prefs.getFloat("vibevoice_noise_filter", 0.5f))
    override val noiseFilter: StateFlow<Float> = _noiseFilter.asStateFlow()
    private val _interruptStrength = MutableStateFlow(prefs.getFloat("vibevoice_interrupt_strength", 0.5f))
    override val interruptStrength: StateFlow<Float> = _interruptStrength.asStateFlow()

    override fun setNoiseFilter(value: Float) {
        _noiseFilter.value = value.coerceIn(0f, 1f)
        prefs.edit().putFloat("vibevoice_noise_filter", _noiseFilter.value).apply()
    }

    override fun setInterruptStrength(value: Float) {
        _interruptStrength.value = value.coerceIn(0f, 1f)
        prefs.edit().putFloat("vibevoice_interrupt_strength", _interruptStrength.value).apply()
    }

    /** The user's saved creAItors, newest first. */
    val creators: StateFlow<List<CreatorEntity>> =
        chatRepository.getAllCreators().stateIn(viewModelScope, SharingStarted.Eagerly, emptyList())

    /** The creAItor VibeVoice talks as; null for VibeVoice itself. */
    private val _selectedCreatorId = MutableStateFlow(prefs.getString("selected_creator_id", null))
    val selectedCreatorId: StateFlow<String?> = _selectedCreatorId.asStateFlow()

    /**
     * Talk as [creator] (null: as VibeVoice) from the next turn on, in a new conversation. The loaded model stays loaded:
     * only its system prompt changes.
     */
    fun selectCreator(creator: CreatorEntity?) {
        if (creator?.id == _selectedCreatorId.value) return
        _selectedCreatorId.value = creator?.id
        prefs.edit().putString("selected_creator_id", creator?.id).apply()

        if (_isResponding.value) cancelResponse()
        transcribeJob?.cancel()
        _transcription.value = ""
        forgetTurns()
        voiceSession?.let { session ->
            viewModelScope.launch {
                try {
                    session.restart(speechSystemPrompt(creator), emptyList())
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _loadError.value = e.message ?: "Voice chat failed"
                }
            }
        }
    }

    /** The picked creAItor as saved now; null when none is picked or it was deleted. */
    private suspend fun selectedCreator(): CreatorEntity? = _selectedCreatorId.value?.let { chatRepository.getCreatorById(it) }

    private fun textSystemPrompt(creator: CreatorEntity?): String =
        creator?.let { creatorVoicePrompt(it.pctfPrompt, speaks = false) } ?: VIBEVOICE_SYSTEM_PROMPT

    private fun speechSystemPrompt(creator: CreatorEntity?): String =
        creator?.let { creatorVoicePrompt(it.pctfPrompt, speaks = true) } ?: VIBEVOICE_SPEECH_SYSTEM_PROMPT

    private var live: com.llmhub.llmhub.inference.LiveTranscription? = null

    private val _isLoadingModel = MutableStateFlow(false)
    val isLoadingModel: StateFlow<Boolean> = _isLoadingModel.asStateFlow()

    private val _isModelLoaded = MutableStateFlow(false)
    override val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()

    private val _isRecording = MutableStateFlow(false)
    override val isRecording: StateFlow<Boolean> = _isRecording.asStateFlow()

    private val _isResponding = MutableStateFlow(false)
    override val isResponding: StateFlow<Boolean> = _isResponding.asStateFlow()

    private val _loadError = MutableStateFlow<String?>(null)
    val loadError: StateFlow<String?> = _loadError.asStateFlow()

    private val _audioUri = MutableStateFlow<Uri?>(null)
    val audioUri: StateFlow<Uri?> = _audioUri.asStateFlow()

    private val _audioData = MutableStateFlow<ByteArray?>(null)
    val audioData: StateFlow<ByteArray?> = _audioData.asStateFlow()

    private val _liveResponseText = MutableStateFlow("")
    val liveResponseText: StateFlow<String> = _liveResponseText.asStateFlow()

    private val _conversationTurns = MutableStateFlow<List<VoiceTurn>>(emptyList())
    val conversationTurns: StateFlow<List<VoiceTurn>> = _conversationTurns.asStateFlow()

    private var respondJob: Job? = null
    private var sessionChatId: String = "vibevoice-${UUID.randomUUID()}"
    private var isSessionPrimed: Boolean = false

    /**
     * The selected model speaks for itself (LFM3 Audio / Omni): the turn's audio goes straight to it and its own
     * speech plays through [speechPlayer], with no speech recognizer or TTS voice.
     */
    /**
     * Where LFM3 Audio / Omni's speech projector runs (it hears the user and makes the voice), apart from the model, as
     * in Live Camera; CPU by default, saved for VibeVoice on its own.
     */
    private val _audioBackend = MutableStateFlow(
        prefs.getString("audio_backend", null)?.let { runCatching { SpeechProjectorBackend.valueOf(it) }.getOrNull() }
            // GPU is offered on Exynos only (slower than the CPU elsewhere): a saved GPU choice loads on the CPU there.
            ?.takeIf { it != SpeechProjectorBackend.GPU || com.llmhub.llmhub.data.DeviceInfo.isExynos() }
            ?: SpeechProjectorBackend.CPU
    )
    val audioBackend: StateFlow<SpeechProjectorBackend> = _audioBackend.asStateFlow()

    fun selectAudioBackend(backend: SpeechProjectorBackend) {
        if (backend == _audioBackend.value) return
        if (_isModelLoaded.value) unloadModel()
        _audioBackend.value = backend
        prefs.edit().putString("audio_backend", backend.name).apply()
    }

    private val _usesModelSpeech = MutableStateFlow(false)
    val usesModelSpeech: StateFlow<Boolean> = _usesModelSpeech.asStateFlow()
    val speechPlayer = VoicePcmPlayer()

    override val maxTurnMs: Long
        get() = if (voiceSession != null) com.llmhub.llmhub.data.lfm3AudioLimitMs(inferenceService.getLoadedContextSize()) else 29_500L
    private var voiceSession: LlamaCppVoiceSession? = null
    private var transcribeJob: Job? = null

    private val asrService = com.llmhub.llmhub.inference.SpeechRecognitionService(application)
    private val asrMutex = Mutex()

    init {
        loadAvailableModels()
        loadSavedSettings()
    }

    private fun loadAvailableModels() {
        viewModelScope.launch {
            val context = getApplication<Application>()
            
            // Standard LLM models (not ASR, not embedding, not vision projectors)
            val allModels = ModelAvailabilityProvider.loadAvailableModels(context, includeAsr = false)
            val llmModels = allModels.filter {
                (it.category == "text" || it.category == "multimodal") &&
                !it.name.contains("Projector", ignoreCase = true) &&
                // LFM3 Audio / Omni hear and speak only through their projector (the vision toggle's check).
                (!it.isLfm3Speech() || it.hasDownloadedVisionProjector(context))
            }
            _availableLlmModels.value = llmModels

            // ASR models
            val allWithAsr = ModelAvailabilityProvider.loadAvailableModels(context, includeAsr = true)
            val asrModels = allWithAsr.filter { it.category == "asr" }
            _availableAsrModels.value = asrModels

            // Check if required models are present
            val hasGemmaVoice = llmModels.any { it.hasNativeVoiceSupport() || it.isLfm3Speech() }
            val hasLlmAndAsr = llmModels.isNotEmpty() && asrModels.isNotEmpty()
            _hasRequiredModels.value = hasGemmaVoice || hasLlmAndAsr

            val savedModelName = prefs.getString("selected_model_name", null)
            if (savedModelName != null) {
                val saved = llmModels.find { it.name == savedModelName }
                if (saved != null) _selectedModel.value = saved
            }
            if (llmModels.isNotEmpty() && _selectedModel.value == null) {
                _selectedModel.value = llmModels.first()
            }

            _selectedModel.value?.let { restoreModelSettings(it) }

            val savedVoiceName = prefs.getString("selected_voice_model_name", null)
            if (savedVoiceName != null) {
                if (savedVoiceName == "gemma") {
                    _selectedVoiceModel.value = null
                } else {
                    val savedVoice = asrModels.find { it.name == savedVoiceName }
                    _selectedVoiceModel.value = savedVoice
                }
            } else {
                val currentLlm = _selectedModel.value
                if (currentLlm != null && (currentLlm.hasNativeVoiceSupport() || currentLlm.isLfm3Speech())) {
                    _selectedVoiceModel.value = null
                } else {
                    _selectedVoiceModel.value = asrModels.firstOrNull()
                }
            }
            updateUsesModelSpeech()
            showScreenshotMock()
        }
    }

    /**
     * Debug screenshot mock mode: the model shows as loaded and the conversation holds vibevoice.json's turn for
     * [language] (an app language code: what the user said, the reply), with the orb idle. The screen calls it again
     * when its language changes. Nothing is loaded or run.
     */
    fun showScreenshotMock(language: String = com.llmhub.llmhub.debug.ScreenshotHooks.screenLanguage()) {
        val mock = com.llmhub.llmhub.debug.ScreenshotHooks.mockEntry("vibevoice.json", language) ?: return
        val heard = mock.optString("heard")
        val reply = mock.optString("reply")
        _isModelLoaded.value = true
        _transcription.value = heard
        _liveResponseText.value = reply
        _conversationTurns.value = listOf(VoiceTurn(id = "screenshot_mock", userText = heard, assistantText = reply))
    }

    /**
     * LFM3 Audio / Omni hear and speak themselves unless a speech recognizer is picked in the Voice dropdown (LFM3
     * Audio's voice chat is English only): then it is a text model whose reply the app's voice reads out.
     */
    private fun updateUsesModelSpeech() {
        _usesModelSpeech.value = _selectedModel.value?.isLfm3Speech() == true && _selectedVoiceModel.value == null
    }


    /**
     * The backend and NPU device this feature last used with [model] (saved per model: one model's choice never applies
     * to another), else the model's default.
     */
    private fun restoreBackendFor(model: LLMModel) {
        val saved = prefs.getString("selected_backend_${model.name}", null)?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
        _selectedBackend.value = when {
            model.isLiteRtLmGemma4_12B() -> LlmBackend.GPU
            !DeviceInfo.offersGpu(model) -> LlmBackend.CPU
            saved != null -> saved
            else -> model.defaultLlmBackend()
        }
        _selectedNpuDeviceId.value = if (_selectedBackend.value == LlmBackend.GPU && !model.isLiteRtLmGemma4_12B())
            prefs.getString("selected_npu_device_id_${model.name}", null) else null
    }

    /** [model]'s own backend, NPU device and thinking switch in VibeVoice. */
    private fun restoreModelSettings(model: LLMModel) {
        restoreBackendFor(model)
        _enableThinking.value = prefs.featureThinking(model, "enable_thinking_${model.name}", false)
    }

    private fun loadSavedSettings() {
        val defaultAsrBackend = if (DeviceInfo.isQualcommNpuSupported()) WhisperBackend.NPU else WhisperBackend.CPU
        val savedAsrBackendName = prefs.getString("selected_asr_backend", defaultAsrBackend.name)
        _selectedAsrBackend.value = try {
            WhisperBackend.valueOf(savedAsrBackendName ?: defaultAsrBackend.name)
        } catch (_: IllegalArgumentException) {
            defaultAsrBackend
        }
    }

    private fun saveSettings() {
        prefs.edit().apply {
            putString("selected_model_name", _selectedModel.value?.name)
            putString("selected_voice_model_name", _selectedVoiceModel.value?.name ?: "gemma")
            _selectedModel.value?.let { model ->
                putString("selected_backend_${model.name}", _selectedBackend.value.name)
                putString("selected_npu_device_id_${model.name}", _selectedNpuDeviceId.value)
                putFeatureThinking(model, "enable_thinking_${model.name}", _enableThinking.value)
            }
            putString("selected_asr_backend", _selectedAsrBackend.value.name)
            apply()
        }
    }

    fun selectModel(model: LLMModel) {
        if (_isModelLoaded.value) unloadModel()
        _selectedModel.value = model
        restoreModelSettings(model)

        if (model.isLfm3Speech()) {
            // Its own hearing and speech by default; a speech recognizer can still be picked.
            _selectedVoiceModel.value = null
        } else if (!model.hasNativeVoiceSupport() && _selectedVoiceModel.value == null) {
            _selectedVoiceModel.value = _availableAsrModels.value.firstOrNull()
        }
        updateUsesModelSpeech()
        saveSettings()
        clearConversation()
    }

    fun selectVoiceModel(voiceModel: LLMModel?) {
        if (_isModelLoaded.value) unloadModel()
        _selectedVoiceModel.value = voiceModel
        updateUsesModelSpeech()
        saveSettings()
        clearConversation()
    }

    fun selectBackend(backend: LlmBackend, deviceId: String? = null) {
        if (_isModelLoaded.value) unloadModel()
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        saveSettings()
        clearConversation()
    }

    fun setEnableThinking(enabled: Boolean) {
        _enableThinking.value = enabled
        saveSettings()
        // Read per request, so a loaded model picks it up on the next reply.
        _selectedModel.value?.let { if (_isModelLoaded.value) applyGenerationParameters(it) }
    }

    private fun applyGenerationParameters(model: LLMModel) {
        val isMuseGlimmer = model.name.contains("Muse Glimmer", ignoreCase = true) || model.name.contains("muse-glimmer", ignoreCase = true)
        val isGranite42 = model.name.contains("granite-4.2", ignoreCase = true) || model.name.contains("granite 4.2", ignoreCase = true)
        val useThinking = when {
            model.name.contains("Gemma-4", ignoreCase = true) || isMuseGlimmer || isGranite42 -> false
            model.isLfm3() -> _enableThinking.value
            else -> null
        }
        // A spoken conversation keeps the user's audio and the reply's speech in the context: more room for it.
        val context = if (_usesModelSpeech.value) minOf(model.contextWindowSize, 8192) else minOf(model.contextWindowSize, 4096)
        inferenceService.setGenerationParameters(null, null, null, null, enableThinking = useThinking, contextWindow = context)
    }

    fun selectAsrBackend(backend: WhisperBackend) {
        if (_isModelLoaded.value) unloadModel()
        _selectedAsrBackend.value = backend
        saveSettings()
        clearConversation()
    }

    fun setAudioUri(uri: Uri?) {
        _audioUri.value = uri
        _audioData.value = null
    }

    override fun setAudioData(data: ByteArray?) {
        _audioData.value = data
        if (data != null) _audioUri.value = null
    }

    override fun setRecording(recording: Boolean) {
        _isRecording.value = recording
    }

    fun setLiveEnabled(enabled: Boolean) {
        _liveEnabled.value = enabled
        prefs.edit().putBoolean("live_transcription", enabled).apply()
    }

    /**
     * Called when listening starts. True when the user's words are transcribed as they speak (feed the
     * microphone with [feedLive], end with [finishLiveTurn] or [cancelLive]); false when the recording is
     * transcribed after it stops.
     */
    override fun startLive(): Boolean {
        cancelLive()
        if (!_liveEnabled.value || !_isModelLoaded.value || !com.llmhub.llmhub.data.AsrModels.supportsLive(_selectedVoiceModel.value)) return false
        live = asrService.startLive { text -> _transcription.value = text } ?: return false
        _transcription.value = ""
        return true
    }

    /** Microphone audio (16 kHz mono PCM16) for the live transcription, from the recording thread. */
    override fun feedLive(pcm16Bytes: ByteArray) {
        live?.feed(pcm16Bytes)
    }

    /**
     * The user stopped speaking: their live transcript is sent as the turn, with no second pass over the
     * audio. False when no live transcription was running, so the caller sends the recording instead.
     */
    override fun finishLiveTurn(): Boolean {
        val session = live ?: return false
        live = null
        // Responding from this moment, so hands-free listening doesn't re-arm while the transcript finishes.
        _isResponding.value = true
        viewModelScope.launch {
            sendVoiceTurn(transcriptOverride = session.finish().trim())
        }
        return true
    }

    /** Drops a live transcription (manual stop, a clip too short to send). */
    override fun cancelLive() {
        live?.cancel()
        live = null
    }

    fun clearError() {
        _loadError.value = null
    }

    fun loadModel() {
        val model = _selectedModel.value ?: return
        if (_isLoadingModel.value || _isModelLoaded.value) return
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) {
            // Debug screenshot mock mode: the model counts as loaded, nothing is loaded.
            _isModelLoaded.value = true
            return
        }
        if (_usesModelSpeech.value && !model.hasDownloadedVisionProjector(getApplication())) {
            // No projector yet (the vision toggle's check): it can't hear or speak, so it doesn't load.
            _loadError.value = getApplication<Application>().getString(com.llmhub.llmhub.R.string.voice_model_needs_projector, model.name)
            return
        }

        viewModelScope.launch {
            _isLoadingModel.value = true
            _loadError.value = null
            try {
                val speaks = _usesModelSpeech.value
                val voiceModel = if (speaks) null else _selectedVoiceModel.value
                val isUsingAsr = voiceModel != null
                val disableAudio = isUsingAsr
                (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)
                applyGenerationParameters(model)
                com.llmhub.llmhub.data.ModelPreferences.activeScope = com.llmhub.llmhub.data.ConfigScope.VIBE_VOICE
                if (speaks) (inferenceService as? UnifiedInferenceService)?.setNextSpeechProjectorBackend(_audioBackend.value)
                inferenceService.loadModel(
                    model = model,
                    preferredBackend = _selectedBackend.value,
                    disableVision = true,
                    disableAudio = disableAudio,
                    deviceId = _selectedNpuDeviceId.value
                )
                
                if (speaks) {
                    voiceSession = (inferenceService as? UnifiedInferenceService)?.openVoiceSession(speechSystemPrompt(selectedCreator()))
                        ?: throw Exception(getApplication<Application>().getString(com.llmhub.llmhub.R.string.voice_model_needs_projector, model.name))
                }

                if (isUsingAsr && voiceModel != null) {
                    val loaded = asrMutex.withLock { asrService.loadModel(voiceModel, _selectedAsrBackend.value) }
                    if (!loaded) {
                        throw Exception("Failed to load speech recognition model: ${voiceModel.name}")
                    }
                }
                
                _isModelLoaded.value = true
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Failed to load model"
                _isModelLoaded.value = false
                try {
                    asrMutex.withLock { asrService.release() }
                } catch (_: Exception) {}
            } finally {
                _isLoadingModel.value = false
            }
        }
    }

    fun unloadModel() {
        viewModelScope.launch {
            try {
                respondJob?.cancel()
                transcribeJob?.cancel()
                speechPlayer.stop()
                cancelLive()
                _transcription.value = ""
                asrMutex.withLock {
                    asrService.release()
                }
                voiceSession?.let { it.stop(); it.close() }
                voiceSession = null
                inferenceService.unloadModel()
                _isModelLoaded.value = false
            } catch (e: Exception) {
                _loadError.value = e.message ?: "Failed to unload model"
            }
        }
    }

    override fun cancelResponse() {
        voiceSession?.let { session ->
            // The model's own speech: stop the reply where it is; the conversation keeps what was said.
            session.stop()
            respondJob?.cancel()
            respondJob = null
            speechPlayer.stop()
            _isResponding.value = false
            return
        }
        respondJob?.cancel()
        respondJob = null
        _isResponding.value = false
        _liveResponseText.value = ""
        _transcription.value = ""

        // Ensure the underlying MediaPipe generation is also cancelled so it cannot resume later.
        viewModelScope.launch {
            try {
                inferenceService.resetChatSession(sessionChatId)
                isSessionPrimed = false
            } catch (_: Exception) {
                // Best-effort cancel.
            }
        }
    }

    /**
     * [transcriptOverride] replaces the recorded audio + ASR step with a transcript that is already known:
     * the live transcription's result ([finishLiveTurn]) or the debug screenshot hook's fixed text (see
     * ScreenshotHooks.vibeVoiceTranscript). The rest of the turn (LLM reply, streaming, spoken reply) is the
     * normal ASR path.
     */
    override fun sendVoiceTurn() = sendVoiceTurn(null, null)

    fun sendVoiceTurn(audioUri: Uri? = null, transcriptOverride: String? = null) {
        val model = _selectedModel.value ?: run { _isResponding.value = false; return }
        val session = voiceSession
        if (session != null && transcriptOverride == null) {
            sendSpeechTurn(session, audioUri)
            return
        }
        respondJob?.cancel()
        _isResponding.value = true

        respondJob = viewModelScope.launch {
            _isResponding.value = true
            _liveResponseText.value = ""
            _transcription.value = ""

            try {
                val uriToUse = audioUri ?: _audioUri.value
                val audioBytes = if (transcriptOverride != null) ByteArray(0) else (_audioData.value ?: (uriToUse?.let { readAudioBytes(it) })
                    ?: throw IllegalStateException("Unable to read audio input"))

                val turnId = UUID.randomUUID().toString()
                _conversationTurns.value = _conversationTurns.value + VoiceTurn(
                    id = turnId,
                    userText = "",
                    assistantText = ""
                )

                run {
                    // Native audio models (Gemma) write down what the user said first, then answer that text
                    // with the history like any text turn: with the audio attached, Gemma answered the clip
                    // and ignored the earlier turns. Same as iOS.
                    val transcription = transcriptOverride ?: if (!asrService.isLoaded) {
                        writeDownAudio(audioBytes, model)
                    } else run {
                        val pcm16Wav = AudioConversionUtils.float32WavToPcm16Wav(audioBytes)
                        val pcm16Raw = if (pcm16Wav.size > 44) pcm16Wav.copyOfRange(44, pcm16Wav.size) else pcm16Wav
                        android.util.Log.d("VibeVoiceViewModel", "ASR transcribe: input=${audioBytes.size}B → pcm16=${pcm16Raw.size}B")
                        try {
                            val result = withContext(Dispatchers.IO) {
                                asrMutex.withLock {
                                    asrService.transcribe(pcm16Raw)
                                }
                            }
                            result ?: throw Exception("ASR Transcription failed")
                        } catch (e: Exception) {
                            throw e
                        }
                    }

                    _transcription.value = transcription

                    if (transcription.isBlank()) {
                        // Hands-free: a noise the recognizer found no words in. Listen again without replying.
                        _conversationTurns.value = _conversationTurns.value.filterNot { it.id == turnId }
                        return@launch
                    }

                    // Update userText for the current turn
                    _conversationTurns.value = _conversationTurns.value.map {
                        if (it.id == turnId) it.copy(userText = transcription) else it
                    }

                    // Build multi-turn prompt from history
                    val sb = StringBuilder("system: ${textSystemPrompt(selectedCreator())}")
                    for (turn in _conversationTurns.value) {
                        val uText = turn.userText
                        if (uText.isNotBlank()) {
                            sb.append("\n\nuser: $uText")
                        }
                        val aText = turn.assistantText
                        if (aText.isNotBlank() && turn.id != turnId) {
                            sb.append("\n\nassistant: $aText")
                        }
                    }
                    val turnPrompt = sb.toString()

                    android.util.Log.d("VibeVoiceViewModel", "ASR Transcription: $transcription -> LLM Prompt: $turnPrompt")

                    val responseFlow = inferenceService.generateResponseStreamWithSession(
                        prompt = turnPrompt,
                        model = model,
                        chatId = sessionChatId,
                        images = emptyList(),
                        audioData = null,
                        webSearchEnabled = false
                    )

                    responseFlow.collect { token ->
                        if (token.isNotEmpty()) {
                            _liveResponseText.value += token
                            _conversationTurns.value = _conversationTurns.value.map {
                                if (it.id == turnId) it.copy(assistantText = _liveResponseText.value) else it
                            }
                        }
                    }
                }

                val cleaned = sanitizeVoiceResponse(_liveResponseText.value)
                val finalReply = if (cleaned.isBlank() || isPromptEcho(cleaned)) {
                    VOICE_FALLBACK_REPLY
                } else {
                    cleaned
                }

                _liveResponseText.value = finalReply
                _conversationTurns.value = _conversationTurns.value.map {
                    if (it.id == turnId) it.copy(assistantText = finalReply) else it
                }

            } catch (_: CancellationException) {
                // Ignore cancellations.
            } catch (e: Exception) {
                // Keep one ongoing session for normal turns, but recover automatically if context is full.
                if (isContextLimitError(e)) {
                    try {
                        inferenceService.resetChatSession(sessionChatId)
                    } catch (_: Exception) {
                        // Best-effort reset.
                    }
                    sessionChatId = "vibevoice-${UUID.randomUUID()}"
                    isSessionPrimed = false
                    _loadError.value = "Session context reached limit. Started a fresh voice session."
                } else {
                    _loadError.value = e.message ?: "Voice chat failed"
                }
            } finally {
                _isResponding.value = false
            }
        }
    }

    /**
     * A turn with a model that hears and speaks itself (LFM3 Audio / Omni): the recording goes straight to it, its
     * reply streams as text and speech together, and the user's words are written down by the same model afterwards
     * (while the reply plays) for the screen and the text history.
     */
    private fun sendSpeechTurn(session: LlamaCppVoiceSession, audioUri: Uri?) {
        respondJob?.cancel()
        _isResponding.value = true
        respondJob = viewModelScope.launch {
            _liveResponseText.value = ""
            _transcription.value = ""
            val turnId = UUID.randomUUID().toString()
            try {
                val wav = _audioData.value ?: (audioUri ?: _audioUri.value)?.let { readAudioBytes(it) }
                    ?: throw IllegalStateException("Unable to read audio input")
                val pcm = AudioConversionUtils.float32WavToFloats(wav)
                if (pcm.isEmpty()) return@launch
                val history = _conversationTurns.value.filter { it.userText.isNotBlank() && it.assistantText.isNotBlank() }
                    .map { it.userText to it.assistantText }
                _conversationTurns.value = _conversationTurns.value + VoiceTurn(turnId, "", "")
                speechPlayer.begin(session.sampleRate)
                try {
                    session.respond(pcm, history = { history }).collect { event ->
                        when (event) {
                            is LlamaCppVoiceSession.Event.Audio -> speechPlayer.write(event.pcm)
                            is LlamaCppVoiceSession.Event.Text -> {
                                _liveResponseText.value += event.text
                                val text = _liveResponseText.value.trim()
                                _conversationTurns.value = _conversationTurns.value.map {
                                    if (it.id == turnId) it.copy(assistantText = text) else it
                                }
                            }
                        }
                    }
                } finally {
                    speechPlayer.end()
                }
                _isResponding.value = false
                transcribeTurn(session, turnId, pcm)
            } catch (_: CancellationException) {
                // Interrupted: the reply so far stays.
            } catch (e: Exception) {
                android.util.Log.e("VibeVoiceViewModel", "Speech turn failed", e)
                _loadError.value = e.message ?: "Voice chat failed"
            } finally {
                _isResponding.value = false
            }
        }
    }

    private fun transcribeTurn(session: LlamaCppVoiceSession, turnId: String, pcm: FloatArray) {
        transcribeJob?.cancel()
        transcribeJob = viewModelScope.launch {
            val heard = session.transcribe(pcm).orEmpty()
            android.util.Log.d("VibeVoiceViewModel", "Turn written down: $heard")
            if (heard.isBlank()) return@launch
            _transcription.value = heard
            _conversationTurns.value = _conversationTurns.value.map {
                if (it.id == turnId) it.copy(userText = heard) else it
            }
        }
    }

    /** What the user said in [audioBytes], written down by the loaded audio model ("" if nothing). */
    private suspend fun writeDownAudio(audioBytes: ByteArray, model: LLMModel): String {
        val sb = StringBuilder()
        inferenceService.generateResponseStreamWithSession(
            prompt = "Transcribe this audio.",
            model = model,
            chatId = "$sessionChatId-heard",
            images = emptyList(),
            audioData = audioBytes,
            webSearchEnabled = false
        ).collect { sb.append(it) }
        val heard = sanitizeVoiceResponse(sb.toString()).trim()
        android.util.Log.d("VibeVoiceViewModel", "Audio written down: $heard")
        return heard
    }

    override fun clearCurrentAudioInput() {
        _audioData.value = null
        _audioUri.value = null
    }

    fun clearConversation() {
        voiceSession?.let { session -> viewModelScope.launch { session.clear() } }
        forgetTurns()
    }

    private fun forgetTurns() {
        _conversationTurns.value = emptyList()
        _liveResponseText.value = ""
        sessionChatId = "vibevoice-${UUID.randomUUID()}"
        isSessionPrimed = false
    }

    private fun isContextLimitError(error: Throwable): Boolean {
        val msg = (error.message ?: "").lowercase()
        return msg.contains("out_of_range") ||
            msg.contains("context") ||
            msg.contains("token") ||
            msg.contains("exceed") ||
            msg.contains("capacity") ||
            msg.contains("limit")
    }

    private fun sanitizeVoiceResponse(raw: String): String {
        if (raw.isBlank()) return ""
        var cleaned = raw
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\\n", "\n")
            .trim()

        cleaned = cleaned.replaceFirst(Regex("^(assistant|system|user)\\s*:\\s*", RegexOption.IGNORE_CASE), "")
        cleaned = cleaned.replace(Regex("\n{3,}"), "\n\n").trim()

        return cleaned
    }

    private fun isPromptEcho(text: String): Boolean {
        val t = text.lowercase().trim()
        if (t.isBlank()) return true
        if (t == "assistant" || t == "user" || t == "system") return true
        if (t.startsWith("listen to the audio")) return true
        if (t.startsWith("the user just spoke in audio")) return true
        return false
    }

    override fun onCleared() {
        speechPlayer.release()
        super.onCleared()
    }

    private suspend fun readAudioBytes(uri: Uri): ByteArray? {
        val app = getApplication<Application>()
        return AudioConversionUtils.convertUriToFloat32Wav(app, uri)
    }

}
