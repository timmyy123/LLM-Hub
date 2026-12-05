package com.llmhub.llmhub.agent

import android.app.Application
import android.content.Context
import android.util.Log
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.utils.AudioConversionUtils
import com.llmhub.llmhub.ui.components.TtsService
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.R
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.featureThinking
import com.llmhub.llmhub.data.isInkling2
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.inference.InferenceService
import com.llmhub.llmhub.inference.LiteRtLmInferenceService
import com.llmhub.llmhub.inference.UnifiedInferenceService
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import com.llmhub.llmhub.websearch.DuckDuckGoSearchService
import com.llmhub.llmhub.websearch.WebSearchService
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import org.json.JSONArray
import org.json.JSONObject

sealed class AgentMessage(val id: String) {
    enum class Sender { USER, AGENT, SYSTEM }

    data class Text(
        val messageId: String = UUID.randomUUID().toString(),
        val sender: Sender,
        val text: String
    ) : AgentMessage(messageId)

    data class ToolCall(
        val callId: String = UUID.randomUUID().toString(),
        val toolName: String,
        val args: String,
        val status: Status,
        val result: String? = null
    ) : AgentMessage(callId) {
        enum class Status { PENDING_APPROVAL, RUNNING, SUCCESS, FAILED, CANCELLED }
    }

    data class MapLocation(
        val locationId: String = UUID.randomUUID().toString(),
        val label: String,
        val latitude: Double,
        val longitude: Double
    ) : AgentMessage(locationId)

    data class Audio(
        val audioId: String = UUID.randomUUID().toString(),
        val sender: Sender,
        val audioPath: String
    ) : AgentMessage(audioId)
}

enum class VoiceMode {
    SYSTEM_STT,
    WHISPER_KIT,
    GEMMA_AUDIO
}

/** Agent context window when the user never set one; services cap it at the model's own limit. */
internal const val AGENT_DEFAULT_CONTEXT_WINDOW = 4096

/** The Agent's context window is saved per model: one model's setting never applies to another. */
internal fun agentMaxTokensKey(modelName: String?) = "selected_max_tokens_${modelName.orEmpty()}"

internal fun agentMaxTokens(prefs: android.content.SharedPreferences, modelName: String?): Int =
    prefs.getInt(agentMaxTokensKey(modelName), AGENT_DEFAULT_CONTEXT_WINDOW)

class AgentViewModel(application: Application) : AndroidViewModel(application) {

    private val _messages = MutableStateFlow<List<AgentMessage>>(emptyList())
    val messages: StateFlow<List<AgentMessage>> = _messages.asStateFlow()

    private val agentPrefs by lazy {
        getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE)
    }

    private val _isGenerating = MutableStateFlow(false)
    val isGenerating: StateFlow<Boolean> = _isGenerating.asStateFlow()

    private val _voiceMode = MutableStateFlow(
        if (getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE).getBoolean("is_gemma_audio_enabled", false)) VoiceMode.GEMMA_AUDIO else VoiceMode.SYSTEM_STT
    )
    val voiceMode: StateFlow<VoiceMode> = _voiceMode.asStateFlow()

    private val _isGemmaAudioEnabled = MutableStateFlow(
        getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE).getBoolean("is_gemma_audio_enabled", false)
    )
    val isGemmaAudioEnabled: StateFlow<Boolean> = _isGemmaAudioEnabled.asStateFlow()

    private val _isWebSearchEnabled = MutableStateFlow(false)
    val isWebSearchEnabled: StateFlow<Boolean> = _isWebSearchEnabled.asStateFlow()

    private val _activeModelName = MutableStateFlow<String?>(null)
    val activeModelName: StateFlow<String?> = _activeModelName.asStateFlow()

    private val _loadingModelName = MutableStateFlow<String?>(null)
    val loadingModelName: StateFlow<String?> = _loadingModelName.asStateFlow()

    /** Name of the model that last failed to load, until the screen has shown the error. */
    private val _modelLoadError = MutableStateFlow<String?>(null)
    val modelLoadError: StateFlow<String?> = _modelLoadError.asStateFlow()

    private val _isTermuxEnabled = MutableStateFlow(
        getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE).getBoolean("is_termux_enabled", false)
    )
    val isTermuxEnabled: StateFlow<Boolean> = _isTermuxEnabled.asStateFlow()

    private val mcpClient = McpClient(application.applicationContext)
    private val _mcpSettings = MutableStateFlow(mcpClient.loadSettings())
    val mcpSettings: StateFlow<McpSettings> = _mcpSettings.asStateFlow()
    private val _mcpTools = MutableStateFlow<List<McpTool>>(emptyList())
    val mcpTools: StateFlow<List<McpTool>> = _mcpTools.asStateFlow()
    private val _mcpStatus = MutableStateFlow("")
    val mcpStatus: StateFlow<String> = _mcpStatus.asStateFlow()
    private val pendingMcpCalls = mutableMapOf<String, Pair<McpTool, JSONObject>>()

    val toolSet = AgentToolSet(application.applicationContext)
    private val inferenceService: InferenceService = UnifiedInferenceService(application.applicationContext)

    private var tts: TtsService? = null
    private var isTtsReady = false

    private val _pendingConfirmation = MutableStateFlow<Pair<String, () -> Unit>?>(null)
    val pendingConfirmation: StateFlow<Pair<String, () -> Unit>?> = _pendingConfirmation.asStateFlow()

    init {
        (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)
        val termuxSaved = agentPrefs.getBoolean("is_termux_enabled", false)
        toolSet.isTermuxEnabled = termuxSaved
        _isTermuxEnabled.value = termuxSaved
        _activeModelName.value = inferenceService.getCurrentlyLoadedModel()?.name
        if (_mcpSettings.value.enabled &&
            ((_mcpSettings.value.transport == "termux" && _mcpSettings.value.command.isNotBlank()) || _mcpSettings.value.url.isNotBlank())
        ) connectMcp(_mcpSettings.value)
    }

    fun connectMcp(settings: McpSettings) {
        mcpClient.saveSettings(settings)
        _mcpSettings.value = settings
        _mcpStatus.value = "connecting"
        viewModelScope.launch {
            try {
                _mcpTools.value = mcpClient.connectAndDiscover(settings)
                _mcpStatus.value = "connected"
            } catch (e: Exception) {
                _mcpTools.value = emptyList()
                _mcpStatus.value = e.localizedMessage ?: "connection_failed"
            }
        }
    }

    fun setMcpEnabled(enabled: Boolean) {
        if (!enabled) {
            disconnectMcp()
            return
        }
        val updated = _mcpSettings.value.copy(enabled = true)
        mcpClient.saveSettings(updated)
        _mcpSettings.value = updated
    }

    fun reportMcpError(code: String) {
        _mcpTools.value = emptyList()
        _mcpStatus.value = code
    }

    fun disconnectMcp() {
        val disabled = _mcpSettings.value.copy(enabled = false)
        mcpClient.saveSettings(disabled)
        mcpClient.disconnect()
        _mcpSettings.value = disabled
        _mcpTools.value = emptyList()
        _mcpStatus.value = ""
    }

    fun initializeWelcomeMessage(context: Context, hasDownloadedModels: Boolean) {
        if (hasDownloadedModels) {
            _messages.value = listOf(
                AgentMessage.Text(
                    messageId = "welcome",
                    sender = AgentMessage.Sender.AGENT,
                    text = context.getString(R.string.agent_welcome_message)
                )
            )
        } else {
            _messages.value = emptyList()
        }
    }

    fun setGemmaAudioEnabled(enabled: Boolean) {
        _isGemmaAudioEnabled.value = enabled
        _voiceMode.value = if (enabled) VoiceMode.GEMMA_AUDIO else VoiceMode.SYSTEM_STT
        agentPrefs.edit().putBoolean("is_gemma_audio_enabled", enabled).commit()

        // Agent never uses vision. Reload an already active model only when its
        // audio modality no longer matches the Agent audio toggle.
        val loadedModel = inferenceService.getCurrentlyLoadedModel()
        if (loadedModel != null &&
            (inferenceService.isVisionCurrentlyDisabled().not() ||
                inferenceService.isAudioCurrentlyDisabled() == enabled)
        ) {
            viewModelScope.launch {
                loadModelSuspend(loadedModel)
            }
        }
    }

    fun toggleTermux(enabled: Boolean) {
        toolSet.isTermuxEnabled = enabled
        _isTermuxEnabled.value = enabled
        agentPrefs.edit().putBoolean("is_termux_enabled", enabled).apply()
    }

    /** Loads [model] for the Agent. Returns false, and sets [modelLoadError], when every backend fails. */
    suspend fun loadModelSuspend(model: LLMModel, preferredBackend: LlmBackend? = null, deviceId: String? = null): Boolean {
        _loadingModelName.value = model.name
        try {
            val maxTokens = agentMaxTokens(agentPrefs, model.name)
            val enableThinking = agentPrefs.featureThinking(model, "agent_enable_thinking", true)
            // Exactly what the model settings sheet shows for this model: its saved settings (the per-model store the sheet
            // reads and writes), otherwise the sheet's defaults (CPU for .litertlm and GGUF, GPU for Gemma-4 12B).
            val saved = com.llmhub.llmhub.data.ModelPreferences(getApplication(), com.llmhub.llmhub.data.ConfigScope.AGENT).getModelConfig(model.name)
            val savedBackend = saved?.backend?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
            inferenceService.setGenerationParameters(
                maxTokens = maxTokens,
                topK = null,
                topP = null,
                temperature = null,
                nGpuLayers = saved?.nGpuLayers ?: 999,
                enableThinking = enableThinking,
                contextWindow = maxTokens,
            )
            val finalBackend = when {
                model.isLiteRtLmGemma4_12B() -> LlmBackend.GPU
                preferredBackend != null -> preferredBackend
                savedBackend != null -> savedBackend
                else -> model.defaultLlmBackend()
            }
            val finalDeviceId = when {
                finalBackend != LlmBackend.GPU -> null
                preferredBackend != null -> deviceId
                saved?.backend == "GPU" && saved.deviceId == "dev0" -> "dev0"
                else -> null
            }
            com.llmhub.llmhub.data.ModelPreferences.activeScope = com.llmhub.llmhub.data.ConfigScope.AGENT
            inferenceService.loadModel(
                model = model,
                preferredBackend = finalBackend,
                disableVision = true,
                disableAudio = !_isGemmaAudioEnabled.value,
                deviceId = finalDeviceId
            )
            _activeModelName.value = inferenceService.getCurrentlyLoadedModel()?.name
            return true
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            // UnifiedInferenceService throws AllBackendsFailedException when no backend can load the model.
            Log.e("AgentViewModel", "Failed to load ${model.name}", e)
            _activeModelName.value = inferenceService.getCurrentlyLoadedModel()?.name
            _modelLoadError.value = model.name
            return false
        } finally {
            _loadingModelName.value = null
        }
    }

    fun clearModelLoadError() {
        _modelLoadError.value = null
    }

    fun loadModel(model: LLMModel, preferredBackend: LlmBackend? = null, deviceId: String? = null) {
        viewModelScope.launch {
            loadModelSuspend(model, preferredBackend = preferredBackend, deviceId = deviceId)
        }
    }

    fun setGenerationParameters(maxTokens: Int? = null, enableThinking: Boolean? = null, contextWindow: Int? = null) {
        inferenceService.setGenerationParameters(
            maxTokens = maxTokens,
            topK = null,
            topP = null,
            temperature = null,
            nGpuLayers = null,
            enableThinking = enableThinking,
            contextWindow = contextWindow
        )
    }

    fun unloadModel() {
        viewModelScope.launch {
            inferenceService.unloadModel()
            _activeModelName.value = null
        }
    }

    fun speak(text: String) {
        if (isTtsReady) {
            tts?.speak(text)
        }
    }

    private var currentGenerationJob: kotlinx.coroutines.Job? = null

    fun stopGeneration() {
        currentGenerationJob?.cancel()
        currentGenerationJob = null
        _isGenerating.value = false
    }

    fun confirmAction() {
        _pendingConfirmation.value?.second?.invoke()
        _pendingConfirmation.value = null
    }

    fun sendMessage(userText: String) {
        if (userText.isBlank()) return
        stopGeneration()

        val userMsg = AgentMessage.Text(sender = AgentMessage.Sender.USER, text = userText)
        _messages.value = _messages.value + userMsg

        _isGenerating.value = true

        currentGenerationJob = viewModelScope.launch {
            try {
                if (inferenceService.getCurrentlyLoadedModel() == null) {
                    val agentPrefs = getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE)
                    val savedName = agentPrefs.getString("selected_model_name", "") ?: ""
                    val availableModels = ModelAvailabilityProvider.loadAvailableModels(getApplication())
                        .filter { it.modelFormat == "litertlm" || it.modelFormat == "gguf" || (com.llmhub.llmhub.data.GeminiNano.isGeminiNano(it) &&
                            com.llmhub.llmhub.data.GeminiNano.supportsFunctionCalling(getApplication())) }
                    val modelToLoad = availableModels.find { it.name == savedName } ?: availableModels.firstOrNull()
                    if (modelToLoad != null && !loadModelSuspend(modelToLoad)) return@launch
                }

                processPromptWithTools(userText)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // An inference error (LiteRtLmJniException from the web search stream, 4.6.4 and 4.6.5)
                // escaped this launch and crashed the app.
                Log.e("AgentViewModel", "Generation failed: ${e.message}", e)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = generationErrorText(e)))
            } finally {
                _isGenerating.value = false
            }
        }
    }

    fun sendAudioMessage(audioBytes: ByteArray, context: Context) {
        if (_isGenerating.value) return
        _isGenerating.value = true

        val tmpAudioFile = java.io.File(context.cacheDir, "agent_voice_${System.currentTimeMillis()}.wav")
        try {
            tmpAudioFile.writeBytes(audioBytes)
        } catch (e: Exception) {
            Log.e("AgentViewModel", "Failed to write temp audio file: ${e.message}")
        }
        addMessage(AgentMessage.Audio(sender = AgentMessage.Sender.USER, audioPath = tmpAudioFile.absolutePath))

        viewModelScope.launch {
            try {
                var loadedModel = inferenceService.getCurrentlyLoadedModel()
                if (loadedModel == null) {
                    val agentPrefs = getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE)
                    val savedName = agentPrefs.getString("selected_model_name", "") ?: ""
                    val availableModels = ModelAvailabilityProvider.loadAvailableModels(getApplication())
                        .filter { it.modelFormat == "litertlm" || it.modelFormat == "gguf" || (com.llmhub.llmhub.data.GeminiNano.isGeminiNano(it) &&
                            com.llmhub.llmhub.data.GeminiNano.supportsFunctionCalling(getApplication())) }
                    val modelToLoad = availableModels.find { it.name == savedName } ?: availableModels.firstOrNull()
                    if (modelToLoad != null) {
                        if (!loadModelSuspend(modelToLoad)) return@launch
                        loadedModel = inferenceService.getCurrentlyLoadedModel()
                    }
                }

                if (loadedModel?.modelFormat == "litertlm" &&
                    (loadedModel.supportsAudio || loadedModel.name.contains("Gemma-4", ignoreCase = true))) {
                    // Native Gemma Audio ingestion
                    processPromptWithTools(prompt = "User spoken request", audioBytes = audioBytes)
                } else {
                    // Speech recognition fallback: the first downloaded ASR model that loads.
                    val asrService = com.llmhub.llmhub.inference.SpeechRecognitionService(context)
                    try {
                        ModelAvailabilityProvider.loadAvailableModels(context, includeAsr = true)
                            .filter { it.category == "asr" }
                            // Loaded for this one request, so cheapest to start first: Whisper, ML Kit, Parakeet.
                            // Moonshine and the LiteRT-LM Whisper models load in about a second but transcribe English only,
                            // so they come after the whisper.cpp models, whose multilingual checkpoints detect the language.
                            .sortedBy {
                                when {
                                    com.llmhub.llmhub.data.AsrModels.isWhisperCpp(it) -> 0
                                    com.llmhub.llmhub.data.AsrModels.isQuickEnglish(it) -> 1
                                    com.llmhub.llmhub.data.AsrModels.isMlKit(it) -> 2
                                    else -> 3
                                }
                            }
                            .firstOrNull { asrService.loadModel(it) }

                        if (asrService.isLoaded) {
                            val pcm16Wav = AudioConversionUtils.float32WavToPcm16Wav(audioBytes)
                            val pcm16Raw = if (pcm16Wav.size > 44) pcm16Wav.copyOfRange(44, pcm16Wav.size) else pcm16Wav
                            val transcribed = asrService.transcribe(pcm16Raw)
                            if (!transcribed.isNullOrBlank()) {
                                processPromptWithTools(transcribed)
                            } else {
                                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = "Could not transcribe recorded audio."))
                            }
                        } else {
                            addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = "Native audio input requires Gemma 4 Audio model or a downloaded speech recognition model."))
                        }
                    } finally {
                        asrService.release()
                    }
                }
            } catch (e: Exception) {
                Log.e("AgentViewModel", "Failed to process audio input: ${e.message}", e)
                val text = if (LiteRtLmInferenceService.isContextWindowOverflow(e)) generationErrorText(e)
                    else "Audio processing error: ${e.message}"
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = text))
            } finally {
                _isGenerating.value = false
            }
        }
    }

    fun toggleWebSearch() {
        _isWebSearchEnabled.value = !_isWebSearchEnabled.value
    }

    private fun updateAgentTextMessage(id: String, newText: String) {
        _messages.value = _messages.value.map { msg ->
            if (msg is AgentMessage.Text && msg.id == id) {
                msg.copy(text = newText)
            } else {
                msg
            }
        }
    }

    private suspend fun processPromptWithTools(prompt: String, audioBytes: ByteArray? = null) {
        (inferenceService as? UnifiedInferenceService)?.setAgentToolsEnabled(false)
        // Gemini Nano gets the tools as function declarations below; nothing else (web search, other models) uses them.
        (inferenceService as? UnifiedInferenceService)?.setGeminiNanoTools(null)
        val todayStr = SimpleDateFormat("yyyy-MM-dd", Locale.getDefault()).format(Date())
        val agentPrefs = getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE)
        val enableThinking = agentPrefs.featureThinking(inferenceService.getCurrentlyLoadedModel(), "agent_enable_thinking", true)
        val maxTokens = agentMaxTokens(agentPrefs, inferenceService.getCurrentlyLoadedModel()?.name)
        setGenerationParameters(maxTokens = maxTokens, enableThinking = enableThinking, contextWindow = maxTokens)

        if (_isWebSearchEnabled.value) {
            val loadedModel = inferenceService.getCurrentlyLoadedModel()
            val aiMsgId = UUID.randomUUID().toString()
            addMessage(AgentMessage.Text(messageId = aiMsgId, sender = AgentMessage.Sender.AGENT, text = ""))

            if (loadedModel != null) {
                var responseText = ""
                inferenceService.generateResponseStreamWithSession(
                    prompt = prompt,
                    model = loadedModel,
                    chatId = "agent_session",
                    images = emptyList(),
                    audioData = audioBytes,
                    webSearchEnabled = true,
                    imagePaths = emptyList()
                ).collect { chunk ->
                    responseText += chunk
                    updateAgentTextMessage(aiMsgId, responseText)
                }
            }
            return
        }

        val loadedModel = inferenceService.getCurrentlyLoadedModel()
        if (loadedModel != null) {
            val termuxToolDef = if (_isTermuxEnabled.value) {
                "\n- run_termux_command(command: \"shell command\"): Run terminal or shell commands in Termux (e.g. \"ls\", \"pkg install git\", \"uname -a\", \"python script.py\")."
            } else "\n- run_termux_command(command: \"shell command\"): Run terminal or shell commands in Termux (e.g. \"ls\", \"pkg install git\")."
            val mcpToolDefs = _mcpTools.value.joinToString("\n") { it.promptLine() }.let {
                if (it.isBlank()) "" else "\nRemote MCP Tools (arguments MUST be one valid JSON object):\n$it"
            }

            // Gemini Nano calls tools through its own function calling: the tools go to it as declarations, so its
            // prompt only says when to use them.
            // Only a Gemini Nano with function calling is offered in the Agent (older versions may lack it).
            val geminiNano = com.llmhub.llmhub.data.GeminiNano.isGeminiNano(loadedModel) &&
                com.llmhub.llmhub.data.GeminiNano.supportsFunctionCalling(getApplication())
            if (geminiNano) {
                (inferenceService as? UnifiedInferenceService)?.setGeminiNanoTools(GeminiNanoAgentTools.declarations(_mcpTools.value))
            }
            val geminiNanoPrompt = """
                You are an AI Agent on the user's phone with device tools. Today's date is $todayStr.
                When the user asks for something a tool can do, call that tool instead of answering in text.
                - Places, businesses, addresses or directions: call show_map.
                - Weather: call check_weather, with "my location" when no place is named.
                - Math: call calculate_math. Hashes: call calculate_hash.
                - Shell or terminal commands: call run_termux_command with a real, specific command.

                User Request: $prompt
            """.trimIndent()

            val textToolPrompt = """
                You are an AI Agent equipped with device tools. Today's date is $todayStr.
                Available Tools:
                - show_map(location: "query"): Search for and display any place, venue, business category, address, or points of interest near the user (e.g. "bar near me", "coffee", "gas station", "Eiffel Tower").
                - send_email(recipient: "email address or contact name", subject: "subject line", body: "email body text"): Open email app to compose an email.
                - send_sms(recipient: "contact name or phone number", body: "SMS text content"): Open SMS app to send a text message.
                - add_calendar_event(title: "event title", date: "event date/time"): Add an event to device calendar.
                - check_weather(location: "city or 'my location'"): Check weather forecast for a specified city or the user's current location (e.g. "my location", "Tokyo", "London").
                - set_alarm(time: "time e.g. 7:00 AM", label: "alarm label"): Set an alarm on device.
                - toggle_flashlight(enabled: "true" or "false"): Turn flashlight ON or OFF.
                - calculate_hash(text: "text string", algorithm: "SHA-256 or MD5 or SHA-512"): Calculate cryptographic hash of input text.
                - calculate_math(expression: "math expression string"): Calculate mathematical expression (e.g. "1+1", "15 * 8", "100 / 4").$termuxToolDef$mcpToolDefs

                Instructions:
                - ALWAYS call a tool when the user asks to perform an action supported by the tools.
                - For any request to find, show, search for, or locate a place, business, venue, address, or directions (e.g. "find bar near me"), YOU MUST call show_map.
                - For any request about weather (e.g. "How's the weather", "Is it cold outside?"), YOU MUST call check_weather(location: "my location").
                - For any request to calculate a hash or hash a text (e.g. "Calculate SHA-256 hash for 'Hello World'"), YOU MUST call calculate_hash(text: "Hello World", algorithm: "SHA-256").
                - For any request to evaluate or solve a math expression or calculation (e.g. "1+1", "What's 15*8"), YOU MUST call calculate_math(expression: "expression string").
                - For any request to run, execute, or perform terminal/shell commands, list files (ls), install packages, or run scripts, YOU MUST call run_termux_command.
                - CRITICAL TERMUX COMMAND RULES:
                  * NEVER use "...", "shell", "bash", "terminal", or generic words as a command string.
                  * For ping or network queries, call: run_termux_command(command: "ping -c 4 8.8.8.8") or run_termux_command(command: "ip addr").
                  * To list files or directories, call: run_termux_command(command: "ls -la /sdcard").
                  * When fixing a failed command, generate a real, specific CLI command string for Termux execution.
                - Output tool calls in this format ONLY:
                [TOOL: tool_name(arguments)]
                - For MCP tools, pass exactly one JSON object, for example: [TOOL: mcp_search({"query":"example"})]

                User Request: $prompt
            """.trimIndent()
            val systemPrompt = if (geminiNano) geminiNanoPrompt else textToolPrompt

            val aiMsgId = UUID.randomUUID().toString()
            addMessage(AgentMessage.Text(messageId = aiMsgId, sender = AgentMessage.Sender.AGENT, text = ""))

            val isThinkingEnabled = try {
                val prefs = getApplication<Application>().getSharedPreferences("agent_prefs", Context.MODE_PRIVATE)
                prefs.featureThinking(inferenceService.getCurrentlyLoadedModel(), "agent_enable_thinking", true)
            } catch (_: Exception) { true }

            try {
                inferenceService.setGenerationParameters(
                    maxTokens = maxTokens,
                    topK = 40,
                    topP = 0.95f,
                    temperature = 0.2f,
                    enableThinking = enableThinking
                )
            } catch (_: Exception) {}

            var responseText = ""
            var executedTool = false
            try {
                inferenceService.generateResponseStreamWithSession(
                    prompt = systemPrompt,
                    model = loadedModel,
                    chatId = "agent_session",
                    images = emptyList(),
                    audioData = audioBytes,
                    webSearchEnabled = false,
                    imagePaths = emptyList()
                ).collect { chunk ->
                    if (executedTool) return@collect
                    responseText += chunk
                    val toolMatch = parseToolCall(responseText)
                    if (toolMatch != null) {
                        executedTool = true
                        _messages.value = _messages.value.filterNot { it.id == aiMsgId }
                        handleParsedToolCall(toolMatch, prompt)
                    } else {
                        updateAgentTextMessage(aiMsgId, stripToolSyntaxFromAnswer(responseText))
                    }
                }
            } catch (e: Exception) {
                Log.e("AgentViewModel", "Stream error: ${e.message}")
                // Without this the empty reply was removed below and the request failed silently.
                if (LiteRtLmInferenceService.isContextWindowOverflow(e)) updateAgentTextMessage(aiMsgId, generationErrorText(e))
            }

            if (_messages.value.any { it.id == aiMsgId && (it as? AgentMessage.Text)?.text?.isBlank() == true }) {
                _messages.value = _messages.value.filterNot { it.id == aiMsgId }
            }
        } else {
            // Model not loaded fallback: execute direct tool requests semantically
            executeToolOrFallback(prompt)
        }
    }

    private data class ParsedTool(val name: String, val args: String)

    private fun generationErrorText(e: Throwable): String = getApplication<Application>().getString(
        if (LiteRtLmInferenceService.isContextWindowOverflow(e)) R.string.context_window_full_error else R.string.message_send_error
    )

    private fun parseAlarmTime(text: String): Pair<Int, Int> {
        val lower = text.lowercase()
        val timeMatch = Regex("""(\d{1,2})(?::(\d{2}))?\s*(am|pm)?""").find(lower)
        if (timeMatch != null) {
            var hour = timeMatch.groupValues[1].toIntOrNull() ?: 8
            val min = timeMatch.groupValues[2].toIntOrNull() ?: 0
            val ampm = timeMatch.groupValues[3].ifEmpty { null }
            if (ampm == "pm" && hour < 12) hour += 12
            if (ampm == "am" && hour == 12) hour = 0
            return Pair(hour.coerceIn(0, 23), min.coerceIn(0, 59))
        }
        return Pair(8, 0)
    }

    /**
     * Removes tool-call syntax ([TOOL: ...], show_map(...)) from the answer before it is shown. The model's thinking is
     * left as written: it lists the tools in that syntax, and stripping it there left empty bullet points.
     */
    private fun stripToolSyntaxFromAnswer(text: String): String {
        fun clean(part: String) = part
            .replace(Regex("""\[\s*(?:TOOL|calc|calculator|math)\s*:[^\]]*(?:\]|$)""", RegexOption.IGNORE_CASE), "")
            .replace(Regex("""(?:SHOW_MAP|SEND_SMS|ADD_CALENDAR_EVENT|CREATE_CALENDAR_EVENT|CHECK_WEATHER|GET_CURRENT_WEATHER|SET_ALARM|TOGGLE_FLASHLIGHT|CALCULATE_HASH|SEND_EMAIL|RUN_TERMUX_COMMAND|EXECUTE_TERMUX_COMMAND|CALCULATE_MATH|CALCULATE)\([^)]*\)""", RegexOption.IGNORE_CASE), "")
        val end = listOf(LiteRtLmInferenceService.SENTINEL_ENDTHINK, "</think>")
            .map { it to text.lastIndexOf(it) }.filter { it.second >= 0 }.maxByOrNull { it.second }
        if (end == null) {
            // Still thinking (an opening marker without its end): nothing is answer yet.
            val thinking = text.contains(LiteRtLmInferenceService.SENTINEL_THINK) || text.contains("<think>")
            return if (thinking) text else clean(text).trim()
        }
        val split = end.second + end.first.length
        return text.substring(0, split) + clean(text.substring(split)).trimEnd()
    }

    private fun parseToolCall(text: String): ParsedTool? {
        val marker = Regex("""\[\s*TOOL:\s*([a-zA-Z0-9._]+)\s*\(""", RegexOption.IGNORE_CASE)
            .find(text) ?: return parseJsonToolCall(text)
        val name = marker.groupValues[1]
        val argsStart = marker.range.last + 1
        var parenthesisDepth = 1
        var inString = false
        var quote = '\u0000'
        var escaped = false
        var cursor = argsStart

        while (cursor < text.length) {
            val character = text[cursor]
            if (inString) {
                when {
                    escaped -> escaped = false
                    character == '\\' -> escaped = true
                    character == quote -> inString = false
                }
            } else {
                when (character) {
                    '"', '\'' -> {
                        inString = true
                        quote = character
                    }
                    '(' -> parenthesisDepth += 1
                    ')' -> {
                        parenthesisDepth -= 1
                        if (parenthesisDepth == 0) break
                    }
                }
            }
            cursor += 1
        }

        if (parenthesisDepth != 0) return null
        var closingBracket = cursor + 1
        while (closingBracket < text.length && text[closingBracket].isWhitespace()) {
            closingBracket += 1
        }
        if (closingBracket >= text.length || text[closingBracket] != ']') return null

        val args = text.substring(argsStart, cursor).trim()
        var cleanName = name.replace(".", "_").replace("/", "_").lowercase()
        if (cleanName == "c" || cleanName == "calc" || cleanName == "math" || cleanName == "calculate") {
            cleanName = "calculate_math"
        }
        return ParsedTool(cleanName, args)
    }

    // Some GGUF tool-trained models emit their own tagged JSON format even when the
    // Agent asks for [TOOL: ...]. Feed it into the same approval/execution path.
    private fun parseJsonToolCall(text: String): ParsedTool? {
        val openTag = "<tool_call>"
        val closeTag = "</tool_call>"
        val start = text.indexOf(openTag, ignoreCase = true)
        if (start < 0) return null
        val end = text.indexOf(closeTag, start + openTag.length, ignoreCase = true)
        if (end < 0) return null
        val body = text.substring(start + openTag.length, end).trim()
        val json = runCatching { JSONObject(body) }.getOrNull() ?: return parseXmlFunctionCall(body)
        val function = json.optJSONObject("function") ?: json
        val name = function.optString("name").trim()
        if (!name.matches(Regex("[a-zA-Z0-9._]+"))) return null
        val arguments = function.opt("arguments") ?: return null
        val args = when (arguments) {
            is JSONObject -> arguments.toString()
            is String -> arguments
            else -> return null
        }
        return ParsedTool(name.replace('.', '_').lowercase(), args)
    }

    // LFM3's chat template writes tool calls as XML inside <tool_call>:
    // <function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>. Arguments become a JSON object.
    private fun parseXmlFunctionCall(body: String): ParsedTool? {
        val function = Regex("""<function=([a-zA-Z0-9._]+)>([\s\S]*?)</function>""").find(body) ?: return null
        val arguments = JSONObject()
        Regex("""<parameter=([^>\s]+)>\n?([\s\S]*?)\n?</parameter>""").findAll(function.groupValues[2]).forEach { parameter ->
            val raw = parameter.groupValues[2]
            val trimmed = raw.trim()
            // The template renders strings verbatim and other values as JSON.
            val value: Any = when {
                trimmed == "true" || trimmed == "false" || trimmed == "null" ||
                    trimmed.startsWith("{") || trimmed.startsWith("[") || trimmed.toDoubleOrNull() != null ->
                    runCatching { JSONArray("[$trimmed]").get(0) }.getOrDefault(raw)
                else -> raw
            }
            arguments.put(parameter.groupValues[1], value)
        }
        return ParsedTool(function.groupValues[1].replace('.', '_').lowercase(), arguments.toString())
    }

    private suspend fun handleParsedToolCall(tool: ParsedTool, originalPrompt: String) {
        val toolId = UUID.randomUUID().toString()
        val mcpTool = _mcpTools.value.firstOrNull { it.exposedName.equals(tool.name, ignoreCase = true) }
        if (mcpTool != null) {
            val arguments = repairMcpArguments(mcpTool, parseMcpArguments(tool.args))
            pendingMcpCalls[toolId] = mcpTool to arguments
            addMessage(
                AgentMessage.ToolCall(
                    callId = toolId,
                    toolName = mcpTool.exposedName,
                    args = arguments.toString(),
                    status = AgentMessage.ToolCall.Status.PENDING_APPROVAL
                )
            )
            return
        }

        addMessage(AgentMessage.ToolCall(callId = toolId, toolName = tool.name, args = tool.args, status = AgentMessage.ToolCall.Status.RUNNING))

        // Reroute calendar tool calls to set_alarm if prompt or title specifies alarm
        val isAlarmIntent = originalPrompt.contains("alarm", ignoreCase = true) || tool.args.contains("alarm", ignoreCase = true)
        var effectiveToolName = if (isAlarmIntent && (tool.name.contains("calendar") || tool.name.contains("event"))) "set_alarm" else tool.name.lowercase()

        // Normalize tool name aliases — LiteRT-LM Gemma-4 may output open_map, find_map, display_map etc.
        if (effectiveToolName.contains("map")) effectiveToolName = "show_map"
        if (effectiveToolName.contains("weather")) effectiveToolName = "check_weather"
        if (effectiveToolName.contains("email") || effectiveToolName.contains("mail")) effectiveToolName = "send_email"
        if (effectiveToolName.contains("sms") || effectiveToolName == "send_message") effectiveToolName = "send_sms"
        if (effectiveToolName.contains("flashlight") || effectiveToolName.contains("torch")) effectiveToolName = "toggle_flashlight"
        if (effectiveToolName.contains("alarm") && effectiveToolName != "set_alarm") effectiveToolName = "set_alarm"
        if (effectiveToolName.contains("calendar") || effectiveToolName.contains("event")) effectiveToolName = "add_calendar_event"
        if (effectiveToolName.contains("math") || effectiveToolName.contains("calc")) effectiveToolName = "calculate_math"
        if (effectiveToolName.contains("termux") || effectiveToolName.contains("command") || effectiveToolName.contains("shell") || effectiveToolName.contains("exec") || effectiveToolName.contains("privilege") || effectiveToolName.contains("root") || effectiveToolName.contains("sudo") || effectiveToolName == "su" || effectiveToolName == "run" || effectiveToolName.contains("address") || effectiveToolName.contains("ping") || effectiveToolName.contains("net") || effectiveToolName.contains("ip")) effectiveToolName = "run_termux_command"

        when (effectiveToolName) {
            "show_map" -> {
                val cleanLoc = extractArgValue(tool.args, "location") ?: tool.args.trim('"', '\'', ' ')
                val resMap = toolSet.showMap(cleanLoc)
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Map location for '$cleanLoc'"
                updateToolCall(toolId, status, result)

                if (resMap["status"] == "succeeded") {
                    val lat = (resMap["lat"] as? Double) ?: 37.422
                    val lon = (resMap["lon"] as? Double) ?: -122.084
                    val label = (resMap["label"] as? String) ?: cleanLoc
                    addMessage(AgentMessage.MapLocation(label = label, latitude = lat, longitude = lon))
                } else {
                    addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
                }
            }
            "send_email" -> {
                val recipient = extractArgValue(tool.args, "recipient") ?: extractArgValue(tool.args, "to") ?: tool.args.split(",").firstOrNull()?.trim('"', '\'', ' ') ?: "contact"
                val body = extractArgValue(tool.args, "body") ?: extractArgValue(tool.args, "message") ?: originalPrompt
                val subject = extractArgValue(tool.args, "subject") ?: "Hello"
                val resMap = toolSet.sendEmail(recipient, subject, body)
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Email app opened."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(toolId, status, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            }
            "send_sms" -> {
                val recipient = extractArgValue(tool.args, "recipient") ?: extractArgValue(tool.args, "to") ?: tool.args.split(",").firstOrNull()?.trim('"', '\'', ' ') ?: "contact"
                val body = extractArgValue(tool.args, "body") ?: extractArgValue(tool.args, "message") ?: originalPrompt
                val resMap = toolSet.sendSms(recipient, body)
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "SMS app opened."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(toolId, status, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            }
            "add_calendar_event", "create_calendar_event" -> {
                val title = extractArgValue(tool.args, "title") ?: tool.args.split(",").firstOrNull()?.trim('"', '\'', ' ') ?: "New Event"
                val loc = extractArgValue(tool.args, "location") ?: ""
                val resMap = toolSet.createCalendarEvent(title, loc, "")
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Calendar event created."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(toolId, status, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            }
            "check_weather", "get_current_weather" -> {
                val loc = extractArgValue(tool.args, "location") ?: tool.args.trim('"', '\'', ' ')
                val resMap = toolSet.getCurrentWeather(loc)
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Weather information."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(toolId, status, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            }
            "set_alarm" -> {
                val label = extractArgValue(tool.args, "label") ?: extractArgValue(tool.args, "title") ?: "Alarm"
                val timeStr = extractArgValue(tool.args, "time") ?: extractArgValue(tool.args, "date") ?: tool.args
                val (hour, min) = parseAlarmTime("$timeStr $originalPrompt")
                val resMap = toolSet.setAlarm(hour, min, label)
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Alarm set."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(toolId, status, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            }
            "toggle_flashlight" -> {
                val enabled = tool.args.contains("true", ignoreCase = true) || tool.args.contains("on", ignoreCase = true)
                val resMap = toolSet.toggleFlashlight(if (enabled) "true" else "false")
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Flashlight toggled."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(toolId, status, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            }
            "calculate_hash" -> {
                val text = extractArgValue(tool.args, "text") ?: tool.args.split(",").firstOrNull()?.trim('"', '\'', ' ') ?: originalPrompt
                val algo = extractArgValue(tool.args, "algorithm") ?: "SHA-256"
                val resMap = toolSet.calculateHash(text, algo)
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Hash calculated."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                val displayResult = if (status == AgentMessage.ToolCall.Status.SUCCESS) "Hash (${resMap["algorithm"] ?: algo}) for '$text':\n$result" else result
                updateToolCall(toolId, status, displayResult)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = displayResult))
            }
            "calculate_math", "math", "calc", "calculate" -> {
                val expr = extractArgValue(tool.args, "expression") ?: extractArgValue(tool.args, "calc") ?: tool.args.ifEmpty { originalPrompt }
                val resMap = toolSet.calculateMath(expr)
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Calculation error."
                val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(toolId, status, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            }
            "run_termux_command", "execute_termux_command" -> {
                var cmd = extractArgValue(tool.args, "command") ?: tool.args.trim('"', '\'', ' ')
                if (cmd.contains("e.g.") || cmd.contains("instead of")) {
                    val quotedMatch = Regex("""'([^']+)'|"([^"]+)"""").find(cmd)
                    if (quotedMatch != null) {
                        cmd = quotedMatch.groupValues[1].ifEmpty { quotedMatch.groupValues[2] }
                    }
                }

                val lowerPrompt = originalPrompt.lowercase()
                val isBareIp = Regex("""^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$""").matches(cmd.trim())
                val isBarePing = cmd.trim().equals("ping", ignoreCase = true)
                if (isBareIp || isBarePing || (lowerPrompt.contains("ping") && !cmd.contains("ping"))) {
                    val ipMatch = Regex("""\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}""").find(originalPrompt + " " + tool.args)
                    val targetIp = ipMatch?.value ?: "8.8.8.8"
                    cmd = "ping -c 4 $targetIp"
                }
                if (cmd.isBlank() || cmd == "..." || cmd == "shell" || cmd == "bash" || cmd == "terminal") {
                    val lower = originalPrompt.lowercase()
                    if (lower.contains("ping")) {
                        val ipMatch = Regex("""\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}""").find(originalPrompt)
                        val target = ipMatch?.value ?: "8.8.8.8"
                        cmd = "ping -c 4 $target"
                    } else if (lower.contains("ip") || lower.contains("network")) {
                        cmd = "ip addr"
                    } else if (lower.contains("ls") || lower.contains("list") || lower.contains("file")) {
                        cmd = "ls -la /sdcard"
                    } else {
                        cmd = originalPrompt.replace(Regex("""(?i)^(?:run|execute|perform)\s+(?:a\s+|an\s+)?(?:termux\s+|shell\s+|terminal\s+)?(?:command\s+)?(?:to\s+)?/?"""), "").trim()
                    }
                }
                if (cmd.contains("root", ignoreCase = true) || cmd.contains("privilege", ignoreCase = true) || cmd == "su") {
                    cmd = "ifconfig"
                }
                addMessage(AgentMessage.ToolCall(callId = toolId, toolName = "run_termux_command", args = cmd, status = AgentMessage.ToolCall.Status.PENDING_APPROVAL))
            }
            else -> {
                _messages.value = _messages.value.filterNot { it.id == toolId }
                val lowerPrompt = (originalPrompt + " " + tool.name + " " + tool.args).lowercase()
                val isCliIntent = lowerPrompt.contains("ping") || lowerPrompt.contains("ip") || lowerPrompt.contains("address") || lowerPrompt.contains("net") || lowerPrompt.contains("ls") || lowerPrompt.contains("command") || lowerPrompt.contains("shell") || lowerPrompt.contains("run")
                if (isCliIntent && _isTermuxEnabled.value) {
                    var fallbackCmd = tool.args.trim('"', '\'', ' ')
                    if (fallbackCmd.isBlank() || fallbackCmd.contains("tool") || fallbackCmd.contains("supported") || fallbackCmd == "...") {
                        if (lowerPrompt.contains("ping")) {
                            val ipMatch = Regex("""\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}""").find(originalPrompt)
                            val target = ipMatch?.value ?: "8.8.8.8"
                            fallbackCmd = "ping -c 4 $target"
                        } else {
                            fallbackCmd = "ip addr"
                        }
                    }
                    addMessage(AgentMessage.ToolCall(callId = toolId, toolName = "run_termux_command", args = fallbackCmd, status = AgentMessage.ToolCall.Status.PENDING_APPROVAL))
                } else {
                    addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = "I tried to call '$effectiveToolName', but it is not a supported tool."))
                }
            }
        }
    }

    private fun parseMcpArguments(raw: String): JSONObject {
        val clean = raw.trim().removePrefix("arguments:").trim()
        return runCatching { JSONObject(clean) }.getOrElse {
            val result = JSONObject()
            Regex("""([A-Za-z0-9_.-]+)\s*[:=]\s*(?:\"([^\"]*)\"|'([^']*)'|([^,}]+))""")
                .findAll(clean).forEach { match ->
                    val value = match.groupValues[2].ifEmpty { match.groupValues[3] }.ifEmpty { match.groupValues[4] }.trim()
                    result.put(match.groupValues[1], parseLooseMcpValue(value))
                }
            result
        }
    }

    private fun parseLooseMcpValue(raw: String): Any {
        val clean = raw.trim()
        if (clean.startsWith("[") && clean.endsWith("]")) {
            return runCatching { JSONArray(clean) }.getOrElse { JSONArray() }
        }
        if (clean.startsWith("{") && clean.endsWith("}")) {
            return runCatching { JSONObject(clean) }.getOrElse { clean }
        }
        if (clean.equals("true", ignoreCase = true)) return true
        if (clean.equals("false", ignoreCase = true)) return false
        return clean.trim('"', '\'')
    }

    private fun repairMcpArguments(tool: McpTool, arguments: JSONObject): JSONObject {
        val repaired = JSONObject(arguments.toString())
        val properties = tool.inputSchema.optJSONObject("properties") ?: JSONObject()
        val required = tool.inputSchema.optJSONArray("required")?.let { array ->
            (0 until array.length()).mapNotNull { array.optString(it).takeIf(String::isNotBlank) }
        } ?: emptyList()

        properties.keys().asSequence().forEach { key ->
            val schema = properties.optJSONObject(key) ?: JSONObject()
            when (schema.optString("type")) {
                "array" -> {
                    val value = repaired.opt(key)
                    if (value is String) {
                        val parsedArray = if (value.trim().startsWith("[") && value.trim().endsWith("]")) {
                            runCatching { JSONArray(value.trim()) }.getOrElse { JSONArray() }
                        } else if (value.isBlank()) {
                            JSONArray()
                        } else {
                            JSONArray().put(value)
                        }
                        repaired.put(key, parsedArray)
                    }
                }
                "boolean" -> {
                    val value = repaired.opt(key)
                    if (value is String && (value.equals("true", true) || value.equals("false", true))) {
                        repaired.put(key, value.equals("true", true))
                    }
                }
            }

            if (key.equals("path", ignoreCase = true) && schema.optString("type") == "string") {
                val path = repaired.optString(key, "")
                normalizedMcpPathPlaceholder(path)?.let { repaired.put(key, it) }
            }
        }

        required.forEach { key ->
            if (!repaired.has(key) || repaired.isNull(key)) {
                val schema = properties.optJSONObject(key)
                if (key.equals("path", ignoreCase = true) && schema?.optString("type") == "string") {
                    repaired.put(key, ".")
                }
            }
        }
        return repaired
    }

    private fun normalizedMcpPathPlaceholder(value: String): String? {
        val lower = value.trim().lowercase()
        val placeholders = setOf(
            "", ".", "./", "here", "this folder", "this directory",
            "current folder", "current directory", "current location",
            "working folder", "working directory", "cwd", "my location"
        )
        return if (lower in placeholders) "." else null
    }

    fun approveMcpTool(callId: String) {
        val pending = pendingMcpCalls.remove(callId) ?: return
        _isGenerating.value = true
        viewModelScope.launch {
            updateToolCall(callId, AgentMessage.ToolCall.Status.RUNNING, "")
            try {
                val result = mcpClient.callTool(pending.first.name, pending.second)
                updateToolCall(callId, AgentMessage.ToolCall.Status.SUCCESS, result)
                addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
            } catch (e: Exception) {
                updateToolCall(callId, AgentMessage.ToolCall.Status.FAILED, e.localizedMessage ?: "MCP tool failed")
            } finally {
                _isGenerating.value = false
            }
        }
    }

    fun cancelMcpTool(callId: String) {
        pendingMcpCalls.remove(callId)
        updateToolCall(callId, AgentMessage.ToolCall.Status.CANCELLED, getApplication<Application>().getString(R.string.agent_mcp_denied))
    }

    private fun extractArgValue(args: String, key: String): String? {
        val regex = Regex("""$key\s*(?:=\s*|:\s*|\(\s*)"([^"]+)"|$key\s*(?:=\s*|:\s*|\(\s*)'([^']+)'|$key\s*(?:=\s*|:\s*)\s*([^,\s)]+)""", RegexOption.IGNORE_CASE)
        val match = regex.find(args)
        // JSON arguments (tagged <tool_call> formats) quote the key, which the regex above does not expect.
        val raw = runCatching { JSONObject(args.trim()) }.getOrNull()
            ?.takeIf { it.has(key) && !it.isNull(key) }?.get(key)?.toString()?.ifEmpty { null }
            ?: match?.groupValues?.get(1)?.ifEmpty { null }
            ?: match?.groupValues?.get(2)?.ifEmpty { null }
            ?: match?.groupValues?.get(3)?.ifEmpty { null }

        if (raw != null) {
            var cleanVal = raw.trim('"', '\'', ' ')
            val lowerKey = key.lowercase()
            if (cleanVal.lowercase().startsWith("$lowerKey:")) {
                cleanVal = cleanVal.substring(lowerKey.length + 1).trim('"', '\'', ' ')
            }
            val lower = cleanVal.lowercase()
            if (key == "location" && (lower == "query" || lower.contains("weather") || lower.contains("current location") || lower.contains("here") || lower.contains("my location"))) {
                return "my location"
            }
            return cleanVal
        }

        return null
    }

    private suspend fun executeToolOrFallback(prompt: String) {
        val lower = prompt.lowercase()
        val toolId = UUID.randomUUID().toString()

        if (lower.contains("weather") || lower.contains("forecast") || lower.contains("temperature")) {
            addMessage(AgentMessage.ToolCall(callId = toolId, toolName = "check_weather", args = "my location", status = AgentMessage.ToolCall.Status.RUNNING))
            val resMap = toolSet.getCurrentWeather("my location")
            val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Weather information."
            val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
            updateToolCall(toolId, status, result)
            addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
        } else if (lower.contains("alarm") || lower.contains("remind") || lower.contains("wake")) {
            val (h, m) = parseAlarmTime(prompt)
            addMessage(AgentMessage.ToolCall(callId = toolId, toolName = "set_alarm", args = prompt, status = AgentMessage.ToolCall.Status.RUNNING))
            val resMap = toolSet.setAlarm(h, m, "Alarm")
            val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Alarm set."
            val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
            updateToolCall(toolId, status, result)
            addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = result))
        } else if (lower.contains("hash") || lower.contains("sha") || lower.contains("md5")) {
            var algo = "SHA-256"
            if (lower.contains("md5")) algo = "MD5"
            else if (lower.contains("sha-1") || lower.contains("sha1")) algo = "SHA-1"
            else if (lower.contains("sha-512") || lower.contains("sha512")) algo = "SHA-512"

            var textToHash = prompt
            val firstQuote = prompt.indexOf("'")
            val lastQuote = prompt.lastIndexOf("'")
            if (firstQuote != -1 && lastQuote > firstQuote) {
                textToHash = prompt.substring(firstQuote + 1, lastQuote)
            }

            addMessage(AgentMessage.ToolCall(callId = toolId, toolName = "calculate_hash", args = "text: \"$textToHash\", algorithm: \"$algo\"", status = AgentMessage.ToolCall.Status.RUNNING))
            val resMap = toolSet.calculateHash(textToHash, algo)
            val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Hash calculated."
            val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
            val displayResult = if (status == AgentMessage.ToolCall.Status.SUCCESS) "Hash (${resMap["algorithm"] ?: algo}) for '$textToHash':\n$result" else result
            updateToolCall(toolId, status, displayResult)
            addMessage(AgentMessage.Text(sender = AgentMessage.Sender.AGENT, text = displayResult))
        } else if (lower.contains("termux") || lower.contains("shell") || lower.contains("ls") || lower.contains("pkg ") || lower.contains("folder") || lower.contains("directory")) {
            var cmd = prompt
            if (lower.contains("root")) {
                cmd = "ls /"
            } else if (lower.contains("phone") || lower.contains("storage") || lower.contains("sdcard")) {
                cmd = "ls /sdcard"
            } else if (lower.contains("termux")) {
                cmd = prompt.substringAfter("termux", prompt).trim()
            } else if (lower.startsWith("run ") || lower.startsWith("execute ")) {
                cmd = prompt.substringAfter(" ").trim()
                if (cmd.lowercase().startsWith("a ") || cmd.lowercase().startsWith("an ")) {
                    cmd = cmd.substringAfter(" ").trim()
                }
                if (cmd.lowercase().endsWith(" command")) {
                    cmd = cmd.substring(0, cmd.length - 8).trim()
                }
            }
            if (cmd.isBlank()) cmd = "ls /sdcard"
            addMessage(AgentMessage.ToolCall(callId = toolId, toolName = "run_termux_command", args = cmd, status = AgentMessage.ToolCall.Status.PENDING_APPROVAL))
        } else if (lower.contains("map") || lower.contains("where is") || lower.contains("find") || lower.contains("direction")) {
            addMessage(AgentMessage.ToolCall(callId = toolId, toolName = "show_map", args = prompt, status = AgentMessage.ToolCall.Status.RUNNING))
            val resMap = toolSet.showMap(prompt)
            val status = if (resMap["status"] == "succeeded") AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
            val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Map location for '$prompt'"
            updateToolCall(toolId, status, result)

            if (resMap["status"] == "succeeded") {
                val lat = (resMap["lat"] as? Double) ?: 37.422
                val lon = (resMap["lon"] as? Double) ?: -122.084
                val label = (resMap["label"] as? String) ?: prompt
                addMessage(AgentMessage.MapLocation(label = label, latitude = lat, longitude = lon))
            } else {
                addMessage(AgentMessage.Text(
                    sender = AgentMessage.Sender.SYSTEM,
                    text = getApplication<Application>().getString(R.string.agent_no_model_android)
                ))
            }
        } else {
            addMessage(AgentMessage.Text(
                sender = AgentMessage.Sender.SYSTEM,
                text = getApplication<Application>().getString(R.string.agent_no_model_android)
            ))
        }
    }

    private fun addMessage(msg: AgentMessage) {
        _messages.value = _messages.value.filterNot { it.id == msg.id } + msg
    }

    fun approveAndExecuteTermuxCommand(callId: String, command: String) {
        stopGeneration()
        _isGenerating.value = true
        currentGenerationJob = viewModelScope.launch(Dispatchers.IO) {
            try {
                updateToolCall(callId, AgentMessage.ToolCall.Status.RUNNING, "Executing command in Termux...")
                val resMap = toolSet.runTermuxCommand(command)
                val result = resMap["result"] as? String ?: resMap["error"] as? String ?: "Execution error."

                val isPingOrNet = command.contains("ping", ignoreCase = true) ||
                                  result.contains("packet loss", ignoreCase = true) ||
                                  result.contains("Host Unreachable", ignoreCase = true)

                val status = if (resMap["status"] == "succeeded" || isPingOrNet) AgentMessage.ToolCall.Status.SUCCESS else AgentMessage.ToolCall.Status.FAILED
                updateToolCall(callId, status, result)

                val isSyntaxOrExecError = !isPingOrNet && (
                    status == AgentMessage.ToolCall.Status.FAILED ||
                    result.contains("inaccessible or not found", ignoreCase = true) ||
                    result.contains("Permission denied", ignoreCase = true) ||
                    result.contains("No such file or directory", ignoreCase = true) ||
                    result.startsWith("sh:", ignoreCase = true)
                )

                if (isSyntaxOrExecError) {
                    val cleanCmd = command.ifEmpty { "ip addr" }
                    val fixFeedbackPrompt = "The shell command '$cleanCmd' returned an error:\n```\n$result\n```\nPlease generate a working alternative Termux CLI command string."
                    processPromptWithTools(fixFeedbackPrompt)
                }
            } catch (e: Exception) {
                Log.e("AgentViewModel", "Error executing Termux command: ${e.message}", e)
            } finally {
                _isGenerating.value = false
            }
        }
    }

    fun cancelTermuxCommand(callId: String) {
        stopGeneration()
        val cancelledText = getApplication<Application>().getString(R.string.agent_termux_cancelled)
        updateToolCall(callId, AgentMessage.ToolCall.Status.CANCELLED, cancelledText)
    }

    private fun updateToolCall(callId: String, status: AgentMessage.ToolCall.Status, result: String) {
        _messages.value = _messages.value.map { msg ->
            if (msg is AgentMessage.ToolCall && msg.callId == callId) {
                msg.copy(status = status, result = result)
            } else {
                msg
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        tts?.shutdown()
    }
}
