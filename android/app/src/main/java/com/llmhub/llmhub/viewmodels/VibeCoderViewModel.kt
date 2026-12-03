package com.llmhub.llmhub.viewmodels

import android.app.Application
import android.content.Context
import android.util.Log
import com.llmhub.llmhub.R
import com.llmhub.llmhub.vibecode.ClaudeCodeAgent
import com.llmhub.llmhub.vibecode.CodexAgent
import com.llmhub.llmhub.vibecode.CodexActivity
import com.llmhub.llmhub.agent.TerminalOutputBuffer
import com.llmhub.llmhub.agent.TermuxStreamingCommand
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.data.isLiteRtLmGemma4_12B
import com.llmhub.llmhub.data.defaultLlmBackend
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.featureThinking
import com.llmhub.llmhub.data.isGemma4GgufThinking
import com.llmhub.llmhub.data.isLfm3
import com.llmhub.llmhub.data.putFeatureThinking
import com.llmhub.llmhub.data.effectiveContextWindow
import com.llmhub.llmhub.data.ModelAvailabilityProvider
import com.llmhub.llmhub.data.ModelConfig
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.inference.UnifiedInferenceService
import com.llmhub.llmhub.inference.LlmBackend
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class CodeLanguage {
    HTML,
    PYTHON,
    JAVASCRIPT,
    TYPESCRIPT,
    JAVA,
    KOTLIN,
    CSHARP,
    C,
    CPP,
    GO,
    RUST,
    SWIFT,
    DART,
    PHP,
    RUBY,
    LUA,
    SHELL,
    SQL,
    UNKNOWN
}

enum class ProgrammingLanguage {
    WEB,
    PYTHON,
    JAVASCRIPT,
    TYPESCRIPT,
    C,
    CPP,
    CSHARP,
    DART,
    GO,
    LUA,
    PHP,
    RUBY,
    RUST,
    SHELL,
    SQL,
    SWIFT,
    JAVA,
    KOTLIN
}

data class VibeChatMessage(
    val id: String = UUID.randomUUID().toString(),
    val role: String,
    val text: String,
    val activityState: String? = null
)

data class CodeProposal(
    val id: String = UUID.randomUUID().toString(),
    val prompt: String,
    val promptMessageId: String?,
    val code: String,
    val language: CodeLanguage
)

data class EditCheckpoint(
    val id: String = UUID.randomUUID().toString(),
    val prompt: String,
    val promptMessageId: String?,
    val beforeCode: String,
    val afterCode: String,
    val changedLines: Int
)

data class VibeChatSessionSummary(
    val id: String,
    val title: String
)

/**
 * VibeCoderViewModel handles code generation using LLM inference.
 * Users provide a prompt, and the model generates HTML/Python/JavaScript code.
 */
class VibeCoderViewModel(application: Application) : AndroidViewModel(application) {
    private companion object {
        const val CODEX_MIN_CONTEXT = 16384
    }

    
    private val inferenceService = (application as com.llmhub.llmhub.LlmHubApplication).inferenceService
    private val prefs = application.getSharedPreferences("vibe_coder_prefs", Context.MODE_PRIVATE)
    private val modelPrefs = ModelPreferences(application, com.llmhub.llmhub.data.ConfigScope.VIBE_CODER)

    private val _codexEnabled = MutableStateFlow(prefs.getBoolean("codex_enabled", false))
    val codexEnabled = _codexEnabled.asStateFlow()
    private val _workspaceRevision = MutableStateFlow(0)
    val workspaceRevision = _workspaceRevision.asStateFlow()
    private val codexInferenceLock = Mutex()

    /** Claude Code in Termux on the local model; at most one of Codex and Claude Code mode is on. */
    private val _claudeCodeEnabled = MutableStateFlow(prefs.getBoolean("claude_code_enabled", false) && !_codexEnabled.value)
    val claudeCodeEnabled = _claudeCodeEnabled.asStateFlow()
    private fun agentModeOn() = _codexEnabled.value || _claudeCodeEnabled.value

    fun setCodexEnabled(enabled: Boolean) {
        if (_isProcessing.value) return
        _codexEnabled.value = enabled
        if (enabled) _claudeCodeEnabled.value = false
        prefs.edit().putBoolean("codex_enabled", enabled).putBoolean("claude_code_enabled", _claudeCodeEnabled.value).apply()
        saveSettings()
    }

    fun setClaudeCodeEnabled(enabled: Boolean) {
        if (_isProcessing.value) return
        _claudeCodeEnabled.value = enabled
        if (enabled) _codexEnabled.value = false
        prefs.edit().putBoolean("claude_code_enabled", enabled).putBoolean("codex_enabled", _codexEnabled.value).apply()
        saveSettings()
    }

    private fun codexMessageUpdater(): (CodexActivity) -> Unit {
        val ids = java.util.concurrent.ConcurrentHashMap<String, String>()
        return { activity ->
            val id = ids.getOrPut(activity.key) { UUID.randomUUID().toString() }
            _chatMessages.update { messages ->
                val message = VibeChatMessage(id, activity.role, activity.text, activity.state)
                if (messages.any { it.id == id }) messages.map { if (it.id == id) message else it }
                else messages + message
            }
        }
    }

    private fun finishCodexActivities(state: String) {
        _chatMessages.update { messages -> messages.map {
            if (it.activityState == "running") it.copy(activityState = state) else it
        } }
    }

    fun installCodex() = installAgent(CodexAgent.INSTALL, R.string.vibe_codex_installing, R.string.vibe_codex_installed)

    fun installClaudeCode() = installAgent(ClaudeCodeAgent.INSTALL, R.string.vibe_claude_code_installing, R.string.vibe_claude_code_installed)

    private fun installAgent(script: String, installing: Int, installed: Int) {
        if (_isProcessing.value) return
        _isProcessing.value = true
        _errorMessage.value = null
        val update = codexMessageUpdater()
        processingJob = viewModelScope.launch {
            val output = TerminalOutputBuffer()
            var state = "failed"
            try {
                appendChat("assistant", getApplication<Application>().getString(installing))
                update(CodexActivity("install", "$ $script\n", "terminal", "running"))
                TermuxStreamingCommand.run(getApplication(), script, 20 * 60_000L) { chunk ->
                    update(CodexActivity("install", "$ $script\n" + output.append(chunk), "terminal", "running"))
                }
                state = "succeeded"
                appendChat("assistant", getApplication<Application>().getString(installed))
            } catch (e: CancellationException) { state = "stopped"; throw e }
            catch (e: Exception) { reportCodexError(e) }
            finally {
                finishCodexActivities(state)
                _isProcessing.value = false
                persistActiveSession()
            }
        }
    }

    private fun reportCodexError(error: Exception) {
        Log.e("VibeCoderVM", "Codex mode failed", error)
        val app = getApplication<Application>()
        _errorMessage.value = when (error.message) {
            "termux_permission_required" -> app.getString(R.string.agent_mcp_termux_permission_required)
            "termux_run_command_unavailable" -> app.getString(R.string.agent_mcp_termux_run_command_unavailable)
            "termux_disabled" -> app.getString(R.string.agent_mcp_termux_disabled)
            "termux_not_installed" -> app.getString(R.string.agent_mcp_termux_not_installed)
            "workspace_conflict" -> app.getString(R.string.vibe_codex_conflict)
            app.getString(R.string.vibe_codex_requirements) -> app.getString(R.string.vibe_codex_requirements)
            app.getString(R.string.vibe_codex_connection_error) -> app.getString(R.string.vibe_codex_connection_error)
            app.getString(R.string.vibe_claude_code_folder_required) -> app.getString(R.string.vibe_claude_code_folder_required)
            else -> if (error.message?.contains(app.getString(R.string.vibe_codex_model_error)) == true)
                app.getString(R.string.vibe_codex_model_error)
            else app.getString(if (_claudeCodeEnabled.value) R.string.vibe_claude_code_failed else R.string.vibe_codex_failed)
        }
        appendChat("assistant", _errorMessage.value.orEmpty())
        error.message?.takeIf { it != _errorMessage.value }?.let {
            _chatMessages.update { messages -> messages + VibeChatMessage(role = "terminal", text = it.takeLast(8000), activityState = "failed") }
        }
    }

    private fun generateWithAgent(prompt: String, claudeCode: Boolean) {
        if (_isProcessing.value) return
        val model = _selectedModel.value ?: return
        val app = getApplication<Application>()
        val folder = _currentFolderUri.value ?: run {
            val defaultCodexDir = java.io.File("/storage/emulated/0/Codex")
            runCatching { defaultCodexDir.mkdirs() }
            val path = defaultCodexDir.canonicalPath
            _currentFolderUri.value = path
            path
        }
        if (android.os.Build.VERSION.SDK_INT < 29) {
            _errorMessage.value = app.getString(R.string.vibe_codex_requirements)
            return
        }
        val chatId = _activeChatSessionId.value ?: return
        val session = UUID.nameUUIDFromBytes("$chatId|$folder|${model.name}".toByteArray()).toString()
        val editorUri = _currentFileUri.value
        val editorName = _currentFileName.value
        val editorCode = _generatedCode.value
        val editorDirty = _isDirty.value
        val target = languagePromptConfig()?.let { (name, rule, _) -> "$name. $rule" }
        appendChat("user", prompt.trim())
        _lastUserPrompt.value = prompt.trim()
        _isProcessing.value = true
        _errorMessage.value = null
        processingJob = viewModelScope.launch {
            val update = codexMessageUpdater()
            var finalState = "failed"
            try {
                loadModelInternal(lazy = !_isModelLoaded.value)
                check(_isModelLoaded.value) { "local_model_unavailable" }
                val codexContextWindow = inferenceService.getLoadedContextSize() ?: _selectedMaxTokens.value
                // Context capacity and one tool-response budget are different limits.
                applyGenerationParametersToService(maxTokens = codexContextWindow, topK = 40, topP = 0.95f,
                    temperature = 0.2f, responseMaxTokens = 4096)
                val infer: suspend (String, String?, (String) -> Unit) -> String = { request, grammar, onDelta ->
                    codexInferenceLock.withLock {
                        val output = StringBuilder()
                        inferenceService.setOutputGrammar(grammar)
                        try {
                            inferenceService.generateResponseStream(request, model).collect { chunk ->
                                output.append(chunk)
                                onDelta(chunk)
                            }
                        } finally {
                            inferenceService.setOutputGrammar(null)
                        }
                        // Agent events own assistant messages; rendering here duplicates every answer.
                        output.toString()
                    }
                }
                val published = withContext(Dispatchers.IO) {
                    if (claudeCode) {
                        // Claude Code edits the project folder in place; the editor reloads the active file below.
                        ClaudeCodeAgent(app).run(prompt.trim(), folder, prefs.getString("claude_session_$session", null),
                            editorUri, editorName, editorCode, editorDirty, codexContextWindow, infer,
                            onSession = { prefs.edit().putString("claude_session_$session", it).apply() }, onMessage = update,
                            target = target)
                        emptyMap()
                    } else CodexAgent(app).run(prompt.trim(), folder, session, prefs.getString("codex_thread_$session", null),
                        editorUri, editorName, editorCode, codexContextWindow, infer,
                        onThread = { prefs.edit().putString("codex_thread_$session", it).apply() },
                        onMessage = update, editorDirty = editorDirty, target = target)
                }
                val activeUri = (if (editorName != null) published[editorName] else null)
                    ?: published.values.firstOrNull { it.toString() == editorUri }
                    ?: (if (editorName == null && published.isNotEmpty()) published.values.first() else null)
                    ?: (if (editorUri != null) android.net.Uri.parse(editorUri) else null)

                if (activeUri != null) {
                    val content = withContext(Dispatchers.IO) {
                        runCatching {
                            app.contentResolver.openInputStream(activeUri)?.bufferedReader()?.use { it.readText() }
                        }.getOrNull() ?: runCatching {
                            if (activeUri.scheme == "file" || activeUri.scheme.isNullOrEmpty()) {
                                java.io.File(activeUri.path ?: activeUri.toString()).readText()
                            } else null
                        }.getOrNull()
                    }
                    if (content != null) {
                        val resolvedName = editorName ?: published.entries.firstOrNull { it.value == activeUri }?.key
                        _currentFileUri.value = activeUri.toString()
                        if (resolvedName != null) {
                            _currentFileName.value = resolvedName
                            _codeLanguage.value = languageFromFileName(resolvedName)
                        }
                        _generatedCode.value = content
                        _isDirty.value = false
                    }
                }
                finalState = "succeeded"
            } catch (e: CancellationException) { finalState = "stopped"; throw e }
            catch (e: Exception) { reportCodexError(e) }
            finally {
                // A tool can edit successfully before a later model step fails or is stopped.
                // Show the actual saved contents instead of leaving the stale pre-run editor visible.
                if (finalState != "succeeded" && !editorDirty && editorUri != null && _currentFileUri.value == editorUri) {
                    withContext(kotlinx.coroutines.NonCancellable + Dispatchers.IO) {
                        val uri = android.net.Uri.parse(editorUri)
                        val saved = runCatching {
                            if (uri.scheme == "file" || uri.scheme.isNullOrEmpty()) {
                                java.io.File(uri.path ?: editorUri).readText()
                            } else app.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
                        }.getOrNull()
                        if (saved != null) {
                            _generatedCode.value = saved
                            _isDirty.value = false
                        }
                    }
                }
                _workspaceRevision.value++
                finishCodexActivities(finalState)
                _isProcessing.value = false
                persistActiveSession()
                saveSettings()
            }
        }
    }

    private var lastAppliedModelName: String? = null
    private var lastAppliedConfig: ModelConfig? = null
    
    private var processingJob: Job? = null
    private var streamingAssistantMessageId: String? = null
    private var currentPromptMessageId: String? = null
    // Chars of chat messages that have already been "forgotten" by a context reset.
    // Subtracted from the ring so it drops after reset without removing visible messages from UI.
    private var ringCharOffset = 0
    private val chatSessionStore = mutableMapOf<String, SessionPayload>()
    
    // Available models
    private val _availableModels = MutableStateFlow<List<LLMModel>>(emptyList())
    val availableModels: StateFlow<List<LLMModel>> = _availableModels.asStateFlow()
    
    // Model selection & backend
    private val _selectedModel = MutableStateFlow<LLMModel?>(null)
    val selectedModel: StateFlow<LLMModel?> = _selectedModel.asStateFlow()
    
    private val _selectedBackend = MutableStateFlow<LlmBackend?>(null)
    val selectedBackend: StateFlow<LlmBackend?> = _selectedBackend.asStateFlow()
    
    // Optional selected NPU device id when user chooses NPU for GGUF
    private val _selectedNpuDeviceId = MutableStateFlow<String?>(null)
    val selectedNpuDeviceId: StateFlow<String?> = _selectedNpuDeviceId.asStateFlow()

    private val _selectedNGpuLayers = MutableStateFlow<Int?>(null)

    private val _selectedMaxTokens = MutableStateFlow(4096)
    val selectedMaxTokens: StateFlow<Int> = _selectedMaxTokens.asStateFlow()

    // Loading states
    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()
    
    private val _isLoading = MutableStateFlow(false)
    val isLoading: StateFlow<Boolean> = _isLoading.asStateFlow()
    
    private val _isProcessing = MutableStateFlow(false)
    val isProcessing: StateFlow<Boolean> = _isProcessing.asStateFlow()
    
    private val _isPlanning = MutableStateFlow(false)
    val isPlanning: StateFlow<Boolean> = _isPlanning.asStateFlow()
    
    private var currentSpec: String = ""
    
    // Generated code & metadata
    private val _generatedCode = MutableStateFlow("")
    val generatedCode: StateFlow<String> = _generatedCode.asStateFlow()
    private val _currentFileUri = MutableStateFlow<String?>(null)
    val currentFileUri: StateFlow<String?> = _currentFileUri.asStateFlow()
    private val _currentFileName = MutableStateFlow<String?>(null)
    val currentFileName: StateFlow<String?> = _currentFileName.asStateFlow()
    private val _currentFolderUri = MutableStateFlow<String?>(null)
    val currentFolderUri: StateFlow<String?> = _currentFolderUri.asStateFlow()
    private val _isDirty = MutableStateFlow(false)
    val isDirty: StateFlow<Boolean> = _isDirty.asStateFlow()
    private val _chatMessages = MutableStateFlow<List<VibeChatMessage>>(emptyList())
    val chatMessages: StateFlow<List<VibeChatMessage>> = _chatMessages.asStateFlow()
    private val _pendingProposal = MutableStateFlow<CodeProposal?>(null)
    val pendingProposal: StateFlow<CodeProposal?> = _pendingProposal.asStateFlow()
    private val _editCheckpoints = MutableStateFlow<List<EditCheckpoint>>(emptyList())
    val editCheckpoints: StateFlow<List<EditCheckpoint>> = _editCheckpoints.asStateFlow()
    private val _lastUserPrompt = MutableStateFlow<String?>(null)
    val lastUserPrompt: StateFlow<String?> = _lastUserPrompt.asStateFlow()
    private val _chatSessions = MutableStateFlow<List<VibeChatSessionSummary>>(emptyList())
    val chatSessions: StateFlow<List<VibeChatSessionSummary>> = _chatSessions.asStateFlow()
    private val _activeChatSessionId = MutableStateFlow<String?>(null)
    val activeChatSessionId: StateFlow<String?> = _activeChatSessionId.asStateFlow()
    
    private val _codeLanguage = MutableStateFlow(CodeLanguage.UNKNOWN)
    val codeLanguage: StateFlow<CodeLanguage> = _codeLanguage.asStateFlow()
    
    private val _promptInput = MutableStateFlow("")
    val promptInput: StateFlow<String> = _promptInput.asStateFlow()
    private val _contextUsageFraction = MutableStateFlow(0f)
    val contextUsageFraction: StateFlow<Float> = _contextUsageFraction.asStateFlow()
    private val _contextUsageLabel = MutableStateFlow("0%")
    val contextUsageLabel: StateFlow<String> = _contextUsageLabel.asStateFlow()
    
    // Error handling
    private val _errorMessage = MutableStateFlow<String?>(null)
    val errorMessage: StateFlow<String?> = _errorMessage.asStateFlow()
    
    private val _enableThinking = MutableStateFlow(true)
    val enableThinking: StateFlow<Boolean> = _enableThinking.asStateFlow()
    private val _preferredLanguage = MutableStateFlow(ProgrammingLanguage.WEB)
    val preferredLanguage: StateFlow<ProgrammingLanguage> = _preferredLanguage.asStateFlow()

    private var pendingSavedModelName: String? = null

    private data class SessionPayload(
        val id: String,
        var title: String,
        var inferenceChatId: String,
        var messages: MutableList<VibeChatMessage>,
        var checkpoints: MutableList<EditCheckpoint>,
        var lastPrompt: String?
    )
    
    init {
        loadSavedSettings()
        loadAvailableModels()
    }
    
    /**
     * Load previously saved settings (model, backend)
     */
    private fun loadSavedSettings() {
        pendingSavedModelName = prefs.getString("selected_model_name", null)
        _currentFileUri.value = prefs.getString("last_opened_file_uri", null)
        _currentFileName.value = prefs.getString("last_opened_file_name", null)
        _currentFolderUri.value = prefs.getString("last_opened_folder_uri", null)
        _generatedCode.value = prefs.getString("last_draft_code", "") ?: ""
        _isDirty.value = prefs.getBoolean("last_draft_dirty", false)
        if (_generatedCode.value.isNotBlank() && _currentFileName.value != null) {
            _codeLanguage.value = languageFromFileName(_currentFileName.value)
        }
        loadPersistedChatSessions()
        recalculateContextUsage()
    }

    private fun restoreSettingsForModel(model: LLMModel) {
        val savedTokens = prefs.getInt("max_tokens_${model.name}", minOf(4096, model.effectiveContextWindow(getApplication<Application>())))
        _selectedMaxTokens.value = savedTokens.coerceIn(1, model.effectiveContextWindow(getApplication<Application>()))

        val isGemma4_12B = model.isLiteRtLmGemma4_12B()
        val defaultBackendName = model.defaultLlmBackend().name
        val savedBackendName = prefs.getString("selected_backend_${model.name}", defaultBackendName)
        val restoredBackend = try {
            LlmBackend.valueOf(savedBackendName ?: defaultBackendName)
        } catch (_: IllegalArgumentException) {
            LlmBackend.valueOf(defaultBackendName)
        }
        _selectedBackend.value = if (isGemma4_12B) {
            LlmBackend.GPU
        } else if (model.supportsGpu) {
            restoredBackend
        } else {
            LlmBackend.CPU
        }

        _selectedNpuDeviceId.value = if (isGemma4_12B) {
            null
        } else if (_selectedBackend.value == LlmBackend.GPU) {
            prefs.getString("selected_npu_device_id_${model.name}", null)
        } else {
            null
        }

        _enableThinking.value = if (model.isLfm3()) prefs.featureThinking(model, "enable_thinking", true)
            else prefs.getBoolean("enable_thinking_${model.name}", prefs.getBoolean("enable_thinking", true))
        _selectedNGpuLayers.value = prefs.getInt("n_gpu_layers_${model.name}", 999).let { if (it == 999) null else it }
        val savedLangName = prefs.getString("code_language_${model.name}", prefs.getString("code_language", ProgrammingLanguage.WEB.name))
        _preferredLanguage.value = try {
            ProgrammingLanguage.valueOf(savedLangName ?: ProgrammingLanguage.WEB.name)
        } catch (_: Exception) {
            ProgrammingLanguage.WEB
        }
    }
    
    /**
     * Save current model and backend preferences
     */
    private fun saveSettings() {
        prefs.edit().apply {
            putString("selected_model_name", _selectedModel.value?.name)
            _selectedModel.value?.let { model ->
                putString("selected_backend_${model.name}", _selectedBackend.value?.name)
                putString("selected_npu_device_id_${model.name}", _selectedNpuDeviceId.value)
                putInt("max_tokens_${model.name}", _selectedMaxTokens.value)
                putBoolean("enable_thinking_${model.name}", _enableThinking.value)
                putInt("n_gpu_layers_${model.name}", _selectedNGpuLayers.value ?: 999)
                putString("code_language_${model.name}", _preferredLanguage.value.name)
            }
            putString("selected_backend", _selectedBackend.value?.name)
            putString("selected_npu_device_id", _selectedNpuDeviceId.value)
            putFeatureThinking(_selectedModel.value, "enable_thinking", _enableThinking.value)
            putString("code_language", _preferredLanguage.value.name)
            putString("last_opened_file_uri", _currentFileUri.value)
            putString("last_opened_file_name", _currentFileName.value)
            putString("last_opened_folder_uri", _currentFolderUri.value)
            putString("last_draft_code", _generatedCode.value)
            putBoolean("last_draft_dirty", _isDirty.value)
            putString("active_chat_session_id", _activeChatSessionId.value)
            putString("chat_sessions_json", serializeChatSessions())
            apply()
        }
    }

    private fun serializeChatSessions(): String {
        val arr = JSONArray()
        chatSessionStore.values.forEach { s ->
            val obj = JSONObject()
            obj.put("id", s.id)
            obj.put("title", s.title)
            obj.put("inferenceChatId", s.inferenceChatId)
            obj.put("lastPrompt", s.lastPrompt ?: JSONObject.NULL)
            val mArr = JSONArray()
            s.messages.forEach { m ->
                val mo = JSONObject()
                mo.put("id", m.id)
                mo.put("role", m.role)
                mo.put("text", m.text)
                mo.put("activityState", m.activityState ?: JSONObject.NULL)
                mArr.put(mo)
            }
            obj.put("messages", mArr)
            val cArr = JSONArray()
            s.checkpoints.forEach { c ->
                val co = JSONObject()
                co.put("id", c.id)
                co.put("prompt", c.prompt)
                co.put("promptMessageId", c.promptMessageId ?: JSONObject.NULL)
                co.put("beforeCode", c.beforeCode)
                co.put("afterCode", c.afterCode)
                co.put("changedLines", c.changedLines)
                cArr.put(co)
            }
            obj.put("checkpoints", cArr)
            arr.put(obj)
        }
        return arr.toString()
    }

    private fun loadPersistedChatSessions() {
        chatSessionStore.clear()
        val raw = prefs.getString("chat_sessions_json", null)
        if (!raw.isNullOrBlank()) {
            runCatching {
                val arr = JSONArray(raw)
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val id = o.optString("id")
                    if (id.isBlank()) continue
                    val title = o.optString("title", "Chat")
                    val inferenceChatId = o.optString("inferenceChatId", "vibe-coder-$id")
                    val lastPrompt = if (o.isNull("lastPrompt")) null else o.optString("lastPrompt")
                    val messages = mutableListOf<VibeChatMessage>()
                    val mArr = o.optJSONArray("messages") ?: JSONArray()
                    for (j in 0 until mArr.length()) {
                        val mo = mArr.getJSONObject(j)
                        messages.add(
                            VibeChatMessage(
                                id = mo.optString("id", UUID.randomUUID().toString()),
                                role = mo.optString("role", "assistant"),
                                text = mo.optString("text", ""),
                                activityState = mo.optString("activityState").takeIf { it.isNotBlank() && it != "null" }
                                    ?.let { if (it == "running") "stopped" else it }
                            )
                        )
                    }
                    val checkpoints = mutableListOf<EditCheckpoint>()
                    val cArr = o.optJSONArray("checkpoints") ?: JSONArray()
                    for (j in 0 until cArr.length()) {
                        val co = cArr.getJSONObject(j)
                        checkpoints.add(
                            EditCheckpoint(
                                id = co.optString("id", UUID.randomUUID().toString()),
                                prompt = co.optString("prompt", ""),
                                promptMessageId = if (co.isNull("promptMessageId")) null else co.optString("promptMessageId"),
                                beforeCode = co.optString("beforeCode", ""),
                                afterCode = co.optString("afterCode", ""),
                                changedLines = co.optInt("changedLines", 0)
                            )
                        )
                    }
                    chatSessionStore[id] = SessionPayload(id, title, inferenceChatId, messages, checkpoints, lastPrompt)
                }
            }
        }
        if (chatSessionStore.isEmpty()) {
            val id = UUID.randomUUID().toString()
            chatSessionStore[id] = SessionPayload(id, "Chat 1", "vibe-coder-$id", mutableListOf(), mutableListOf(), null)
        }
        _chatSessions.value = chatSessionStore.values.map { VibeChatSessionSummary(it.id, it.title) }
        val savedActive = prefs.getString("active_chat_session_id", null)
        val active = if (savedActive != null && chatSessionStore.containsKey(savedActive)) savedActive else chatSessionStore.keys.first()
        selectChatSession(active)
    }

    private fun persistActiveSession() {
        val id = _activeChatSessionId.value ?: return
        val s = chatSessionStore[id] ?: return
        s.messages = _chatMessages.value.toMutableList()
        s.checkpoints = _editCheckpoints.value.toMutableList()
        s.lastPrompt = _lastUserPrompt.value
        _chatSessions.value = chatSessionStore.values.map { VibeChatSessionSummary(it.id, it.title) }
        saveSettings()
    }

    fun createNewChatSession() {
        if (agentModeOn() && _isProcessing.value) return
        val index = chatSessionStore.size + 1
        val id = UUID.randomUUID().toString()
        chatSessionStore[id] = SessionPayload(id, "Chat $index", "vibe-coder-$id", mutableListOf(), mutableListOf(), null)
        _chatSessions.value = chatSessionStore.values.map { VibeChatSessionSummary(it.id, it.title) }
        selectChatSession(id)
        saveSettings()
    }

    fun selectChatSession(sessionId: String) {
        if (agentModeOn() && _isProcessing.value) return
        val s = chatSessionStore[sessionId] ?: return
        _activeChatSessionId.value = sessionId
        _chatMessages.value = s.messages.toList()
        _editCheckpoints.value = s.checkpoints.toList()
        _lastUserPrompt.value = s.lastPrompt
        _pendingProposal.value = null
        streamingAssistantMessageId = null
        currentPromptMessageId = null
        ringCharOffset = 0
        recalculateContextUsage()
        saveSettings()
    }

    fun deleteChatSession(sessionId: String) {
        if (agentModeOn() && _isProcessing.value) return
        if (!chatSessionStore.containsKey(sessionId)) return
        if (chatSessionStore.size <= 1) {
            // Keep at least one session available.
            clearChatSession()
            return
        }
        chatSessionStore.remove(sessionId)
        val nextId = if (_activeChatSessionId.value == sessionId) {
            chatSessionStore.keys.firstOrNull()
        } else {
            _activeChatSessionId.value
        }
        _chatSessions.value = chatSessionStore.values.map { VibeChatSessionSummary(it.id, it.title) }
        if (nextId != null) {
            selectChatSession(nextId)
        } else {
            createNewChatSession()
        }
        saveSettings()
    }
    
    /**
     * Load all available models from device
     */
    private fun loadAvailableModels() {
        viewModelScope.launch {
            val context = getApplication<Application>()
            val available = ModelAvailabilityProvider.loadAvailableModels(context)
                .filter { it.category != "embedding" && it.category != "tts" && it.category != "asr" && !it.name.contains("Projector", ignoreCase = true) }
            _availableModels.value = available
            if (_selectedModel.value == null) {
                val modelToSelect = pendingSavedModelName?.let { savedName ->
                    available.find { it.name == savedName }
                } ?: available.firstOrNull()
                modelToSelect?.let {
                    _selectedModel.value = it
                    restoreSettingsForModel(it)
                }
                pendingSavedModelName = null
            }
        }
    }
    
    /**
     * Select a different model for code generation
     */
    fun selectModel(model: LLMModel) {
        if (agentModeOn() && _isProcessing.value) return
        if (_isModelLoaded.value) {
            unloadModel()
        }
        
        _selectedModel.value = model
        _isModelLoaded.value = false
        restoreSettingsForModel(model)
        recalculateContextUsage()

        saveSettings()
    }

    fun setMaxTokens(maxTokens: Int) {
        val cap = _selectedModel.value?.effectiveContextWindow(getApplication<Application>()) ?: 4096
        val clamped = maxTokens.coerceIn(1, cap)
        if (_selectedMaxTokens.value != clamped) {
            _selectedMaxTokens.value = clamped
            if (_isModelLoaded.value && lastAppliedConfig?.contextWindow != clamped) {
                unloadModel()
            }
            recalculateContextUsage()
            saveSettings()
            applyGenerationParametersToService()
        }
    }

    /**
     * Select inference backend (GPU, CPU, etc.)
     */
    fun selectBackend(backend: LlmBackend, deviceId: String? = null) {
        if (_isModelLoaded.value) {
            unloadModel()
        }
        
        _selectedBackend.value = backend
        _selectedNpuDeviceId.value = deviceId
        _isModelLoaded.value = false
        saveSettings()
    }

    fun setNGpuLayers(n: Int) {
        if (_selectedNGpuLayers.value != n) {
            _selectedNGpuLayers.value = n
            if (_isModelLoaded.value && lastAppliedConfig?.nGpuLayers != n) {
                unloadModel()
            }
            saveSettings()
            applyGenerationParametersToService()
        }
    }
    
    /**
     * Load the selected model into memory
     */
    fun lfm3Thinking(model: LLMModel): Boolean = prefs.featureThinking(model, "enable_thinking", true)

    /** Vibe Coder's saved context window for [model] (the sheet shows it when switching to that model). */
    fun savedMaxTokens(model: LLMModel): Int = prefs.getInt("max_tokens_${model.name}", minOf(4096, model.contextWindowSize))

    fun setEnableThinking(enabled: Boolean) {
        _enableThinking.value = enabled
        saveSettings()
        applyGenerationParametersToService()
    }

    fun setPreferredLanguage(language: ProgrammingLanguage) {
        _preferredLanguage.value = language
        saveSettings()
    }

    fun openEditorFile(fileUri: String, fileName: String, content: String) {
        if (agentModeOn() && _isProcessing.value) return
        _currentFileUri.value = fileUri
        _currentFileName.value = fileName
        _generatedCode.value = content
        _codeLanguage.value = languageFromFileName(fileName)
        _isDirty.value = false
        _pendingProposal.value = null
        recalculateContextUsage()
        saveSettings()
        appendChat("assistant", "Opened $fileName")
    }

    fun openFolder(folderUri: String) {
        if (agentModeOn() && _isProcessing.value) return
        _currentFolderUri.value = folderUri
        saveSettings()
        appendChat("assistant", "Opened folder workspace")
    }

    fun createNewEditorFile(fileName: String) {
        _currentFileUri.value = null
        _currentFileName.value = fileName
        _generatedCode.value = ""
        _codeLanguage.value = languageFromFileName(fileName)
        _isDirty.value = false
        _pendingProposal.value = null
        recalculateContextUsage()
        saveSettings()
        appendChat("assistant", "Started new file: $fileName")
    }

    fun clearCurrentFileSession() {
        _currentFileUri.value = null
        _currentFileName.value = null
        _generatedCode.value = ""
        _codeLanguage.value = CodeLanguage.UNKNOWN
        _isDirty.value = false
        _pendingProposal.value = null
        recalculateContextUsage()
        saveSettings()
    }

    fun markSaved(fileUri: String, fileName: String) {
        _currentFileUri.value = fileUri
        _currentFileName.value = fileName
        _isDirty.value = false
        saveSettings()
    }

    private fun appendChat(role: String, text: String) {
        _chatMessages.value = _chatMessages.value + VibeChatMessage(role = role, text = text)
        recalculateContextUsage()
        persistActiveSession()
    }

    private fun beginStreamingAssistant() {
        val msg = VibeChatMessage(role = "assistant", text = "")
        streamingAssistantMessageId = msg.id
        _chatMessages.value = _chatMessages.value + msg
        recalculateContextUsage()
    }

    private fun updateStreamingAssistant(text: String) {
        val id = streamingAssistantMessageId ?: return
        _chatMessages.value = _chatMessages.value.map { msg ->
            if (msg.id == id) msg.copy(text = text) else msg
        }
        recalculateContextUsage()
    }

    private fun endStreamingAssistant(finalText: String) {
        val id = streamingAssistantMessageId
        if (id == null) {
            appendChat("assistant", finalText)
            return
        }
        _chatMessages.value = _chatMessages.value.map { msg ->
            if (msg.id == id) msg.copy(text = finalText) else msg
        }
        streamingAssistantMessageId = null
        recalculateContextUsage()
        persistActiveSession()
    }

    fun clearChatSession() {
        if (agentModeOn() && _isProcessing.value) return
        val session = UUID.nameUUIDFromBytes("${_activeChatSessionId.value}|${_currentFolderUri.value}|${_selectedModel.value?.name}".toByteArray()).toString()
        prefs.edit().remove("codex_thread_$session").apply()
        _chatMessages.value = emptyList()
        _pendingProposal.value = null
        streamingAssistantMessageId = null
        _editCheckpoints.value = emptyList()
        _lastUserPrompt.value = null
        ringCharOffset = 0
        resetActiveInferenceSession()
        recalculateContextUsage()
        persistActiveSession()
    }

    fun applyPendingProposal() {
        val proposal = _pendingProposal.value ?: return
        val before = _generatedCode.value
        if (!isSafeFullFileUpdate(before, proposal.code)) {
            appendChat(
                "assistant",
                "Blocked apply: model output looks partial and would overwrite file. Please ask AI to return the complete file."
            )
            return
        }
        _generatedCode.value = proposal.code
        _codeLanguage.value = languageFromFileName(_currentFileName.value)
        _isDirty.value = true
        recalculateContextUsage()
        val changed = countChangedLines(before, proposal.code)
        _editCheckpoints.value = (listOf(
            EditCheckpoint(
                prompt = proposal.prompt,
                promptMessageId = proposal.promptMessageId,
                beforeCode = before,
                afterCode = proposal.code,
                changedLines = changed
            )
        ) + _editCheckpoints.value).take(30)
        _pendingProposal.value = null
        saveSettings()
        appendChat("assistant", "Applied proposed changes to editor.")
        persistActiveSession()
    }

    private fun applyAutoProposal(
        prompt: String,
        promptMessageId: String?,
        proposedCode: String,
        @Suppress("UNUSED_PARAMETER") proposedLanguage: CodeLanguage
    ) {
        val before = _generatedCode.value
        if (!isSafeFullFileUpdate(before, proposedCode)) {
            appendChat(
                "assistant",
                "Blocked apply: model output looks partial and would overwrite file. Please ask AI to return the complete file."
            )
            return
        }
        _generatedCode.value = proposedCode
        val extLanguage = languageFromFileName(_currentFileName.value)
        _codeLanguage.value = extLanguage
        _isDirty.value = true
        recalculateContextUsage()
        val changed = countChangedLines(before, proposedCode)
        _editCheckpoints.value = (listOf(
            EditCheckpoint(
                prompt = prompt,
                promptMessageId = promptMessageId,
                beforeCode = before,
                afterCode = proposedCode,
                changedLines = changed
            )
        ) + _editCheckpoints.value).take(30)
        _pendingProposal.value = null
        saveSettings()
        appendChat("assistant", "Applied AI edit automatically. Use Discard to revert.")
        persistActiveSession()
    }

    fun discardPendingProposal() {
        if (_pendingProposal.value != null) {
            _pendingProposal.value = null
            appendChat("assistant", "Discarded proposed changes.")
        }
    }

    fun revertLastCheckpoint() {
        val cp = _editCheckpoints.value.firstOrNull() ?: return
        _generatedCode.value = cp.beforeCode
        _isDirty.value = true
        _pendingProposal.value = null
        _editCheckpoints.value = _editCheckpoints.value.drop(1)
        recalculateContextUsage()
        saveSettings()
        appendChat("assistant", "Reverted last edit (${cp.changedLines} changed lines).")
        persistActiveSession()
    }

    fun resendLastPrompt() {
        val last = _lastUserPrompt.value ?: return
        generateCode(last)
    }

    fun editAndResendFromPrompt(promptMessageId: String, newPrompt: String) {
        val edited = newPrompt.trim()
        if (edited.isBlank()) return

        val currentMessages = _chatMessages.value
        val promptIndex = currentMessages.indexOfFirst { it.id == promptMessageId && it.role == "user" }
        if (promptIndex < 0) return

        // Remove the selected prompt and everything after it.
        // The edited prompt will be re-added as a fresh user message by generateCode().
        _chatMessages.value = currentMessages.take(promptIndex)

        _pendingProposal.value = null
        streamingAssistantMessageId = null

        val idx = _editCheckpoints.value.indexOfFirst { it.promptMessageId == promptMessageId }
        if (idx >= 0) {
            val checkpoint = _editCheckpoints.value[idx]
            _generatedCode.value = checkpoint.beforeCode
            _isDirty.value = true
            _pendingProposal.value = null
            _editCheckpoints.value = _editCheckpoints.value.drop(idx + 1)
            appendChat("assistant", "Branched from selected prompt checkpoint and regenerated.")
            saveSettings()
        }

        persistActiveSession()
        generateCode(edited)
    }

    private fun languageFromFileName(fileName: String?): CodeLanguage {
        return when (normalizedExtension(fileName)) {
            "py" -> CodeLanguage.PYTHON
            "js" -> CodeLanguage.JAVASCRIPT
            "ts" -> CodeLanguage.TYPESCRIPT
            "java" -> CodeLanguage.JAVA
            "kt" -> CodeLanguage.KOTLIN
            "cs" -> CodeLanguage.CSHARP
            "cpp", "cc", "cxx" -> CodeLanguage.CPP
            "c", "h" -> CodeLanguage.C
            "go" -> CodeLanguage.GO
            "rs" -> CodeLanguage.RUST
            "swift" -> CodeLanguage.SWIFT
            "dart" -> CodeLanguage.DART
            "php" -> CodeLanguage.PHP
            "rb" -> CodeLanguage.RUBY
            "lua" -> CodeLanguage.LUA
            "sh", "bash", "zsh" -> CodeLanguage.SHELL
            "sql" -> CodeLanguage.SQL
            "html", "htm", "css" -> CodeLanguage.HTML
            else -> CodeLanguage.UNKNOWN
        }
    }

    private fun languagePromptConfig(): Triple<String, String, String>? {
        val selectedLanguage: ProgrammingLanguage? = when (normalizedExtension(_currentFileName.value)) {
            "py" -> ProgrammingLanguage.PYTHON
            "js" -> ProgrammingLanguage.JAVASCRIPT
            "ts" -> ProgrammingLanguage.TYPESCRIPT
            "c", "h" -> ProgrammingLanguage.C
            "php" -> ProgrammingLanguage.PHP
            "rb" -> ProgrammingLanguage.RUBY
            "swift" -> ProgrammingLanguage.SWIFT
            "dart" -> ProgrammingLanguage.DART
            "lua" -> ProgrammingLanguage.LUA
            "sh", "bash", "zsh" -> ProgrammingLanguage.SHELL
            "sql" -> ProgrammingLanguage.SQL
            "java" -> ProgrammingLanguage.JAVA
            "kt" -> ProgrammingLanguage.KOTLIN
            "cs" -> ProgrammingLanguage.CSHARP
            "cpp", "cc", "cxx" -> ProgrammingLanguage.CPP
            "go" -> ProgrammingLanguage.GO
            "rs" -> ProgrammingLanguage.RUST
            "html", "htm", "css" -> ProgrammingLanguage.WEB
            else -> null
        }
        if (selectedLanguage == null) return null
        return when (selectedLanguage) {
            ProgrammingLanguage.WEB -> Triple(
                "Web App (HTML/CSS/JS)",
                "Build a single self-contained HTML file with embedded CSS and JavaScript.",
                "html"
            )
            ProgrammingLanguage.PYTHON -> Triple("Python", "Build a runnable Python script using only standard library.", "python")
            ProgrammingLanguage.JAVASCRIPT -> Triple("JavaScript", "Build a runnable JavaScript program (no TypeScript).", "javascript")
            ProgrammingLanguage.TYPESCRIPT -> Triple("TypeScript", "Build a runnable TypeScript program with clear types.", "typescript")
            ProgrammingLanguage.C -> Triple("C", "Build a runnable C program with int main().", "c")
            ProgrammingLanguage.PHP -> Triple("PHP", "Build a runnable PHP script.", "php")
            ProgrammingLanguage.RUBY -> Triple("Ruby", "Build a runnable Ruby script.", "ruby")
            ProgrammingLanguage.SWIFT -> Triple("Swift", "Build a runnable Swift program.", "swift")
            ProgrammingLanguage.DART -> Triple("Dart", "Build a runnable Dart program.", "dart")
            ProgrammingLanguage.LUA -> Triple("Lua", "Build a runnable Lua script.", "lua")
            ProgrammingLanguage.SHELL -> Triple("Shell", "Build a runnable POSIX shell script.", "sh")
            ProgrammingLanguage.SQL -> Triple("SQL", "Build valid SQL statements with clear schema assumptions.", "sql")
            ProgrammingLanguage.JAVA -> Triple("Java", "Build a runnable Java program with a main method.", "java")
            ProgrammingLanguage.KOTLIN -> Triple("Kotlin", "Build a runnable Kotlin console program with a main function.", "kotlin")
            ProgrammingLanguage.CSHARP -> Triple("C#", "Build a runnable C# console app entry point.", "csharp")
            ProgrammingLanguage.CPP -> Triple("C++", "Build a runnable modern C++ program (C++17 style).", "cpp")
            ProgrammingLanguage.GO -> Triple("Go", "Build a runnable Go program with package main and func main().", "go")
            ProgrammingLanguage.RUST -> Triple("Rust", "Build a runnable Rust program with fn main().", "rust")
        }
    }

    private fun normalizedExtension(fileName: String?): String? {
        val name = fileName?.substringAfterLast('/')?.trim()?.lowercase() ?: return null
        val parts = name.split('.').filter { it.isNotBlank() }
        if (parts.size < 2) return null
        // Handle provider-coerced "foo.ext.txt": keep the intended extension.
        return if (parts.last() == "txt" && parts.size >= 3) parts[parts.size - 2] else parts.last()
    }

    private fun applyGenerationParametersToService(
        maxTokens: Int? = null,
        topK: Int? = null,
        topP: Float? = null,
        temperature: Float? = null,
        responseMaxTokens: Int? = null
    ) {
        val model = _selectedModel.value
        val effectiveMaxTokens = when {
            maxTokens != null && model != null -> maxTokens.coerceIn(1, model.effectiveContextWindow(getApplication<Application>()))
            maxTokens != null -> maxTokens
            model != null -> _selectedMaxTokens.value.coerceIn(1, model.effectiveContextWindow(getApplication<Application>()))
            else -> _selectedMaxTokens.value
        }

        val isMuseGlimmer = model?.name?.contains("Muse Glimmer", ignoreCase = true) == true || model?.name?.contains("muse-glimmer", ignoreCase = true) == true
        val isGranite42 = model?.name?.contains("granite-4.2", ignoreCase = true) == true || model?.name?.contains("granite 4.2", ignoreCase = true) == true
        val useThinking = if ((model?.name?.contains("Gemma-4", ignoreCase = true) == true && model.isGemma4GgufThinking() != true) || isMuseGlimmer || isGranite42) false else _enableThinking.value
        inferenceService.setGenerationParameters(
            maxTokens = responseMaxTokens?.coerceIn(1, effectiveMaxTokens) ?: effectiveMaxTokens,
            topK = topK,
            topP = topP,
            temperature = temperature,
            nGpuLayers = _selectedNGpuLayers.value,
            enableThinking = useThinking,
            contextWindow = effectiveMaxTokens
        )
    }
    
    /**
     * Loads the selected model. [lazy] is a load started by a request rather than by the sheet's Load button: it uses
     * the model's saved settings, which are what the model sheet shows (backend, NPU device, GPU layers, thinking), so
     * a choice saved for the model in another feature's sheet is not replaced by this feature's older copy.
     */
    suspend fun loadModelInternal(lazy: Boolean = false) {
        val model = _selectedModel.value ?: return
        if (lazy) {
            val saved = modelPrefs.getModelConfig(model.name)
            val savedBackend = saved?.backend?.let { runCatching { LlmBackend.valueOf(it) }.getOrNull() }
            val backend = when {
                model.isLiteRtLmGemma4_12B() -> LlmBackend.GPU
                !com.llmhub.llmhub.data.DeviceInfo.offersGpu(model) -> LlmBackend.CPU
                savedBackend != null -> savedBackend
                // Nothing saved yet: the sheet shows the model's default, so load that.
                else -> model.defaultLlmBackend()
            }
            _selectedBackend.value = backend
            _selectedNpuDeviceId.value = if (backend == LlmBackend.GPU && saved?.deviceId == "dev0") "dev0" else null
            _selectedNGpuLayers.value = saved?.nGpuLayers?.takeIf { it != 999 }
            if (saved != null && !model.isLfm3()) _enableThinking.value = saved.enableThinking
        }
        // An agent's instructions, tools and history alone take about 3,000 tokens, so a small context
        // leaves no room for a reply; Codex and Claude Code modes load with at least CODEX_MIN_CONTEXT.
        val contextWindow = if (!agentModeOn()) _selectedMaxTokens.value
            else maxOf(_selectedMaxTokens.value, CODEX_MIN_CONTEXT).coerceAtMost(model.effectiveContextWindow(getApplication<Application>()))
        val isSameConfig = lastAppliedConfig != null &&
            lastAppliedConfig?.contextWindow == contextWindow &&
            lastAppliedConfig?.maxTokens == contextWindow &&
            lastAppliedConfig?.backend == _selectedBackend.value?.name &&
            lastAppliedConfig?.deviceId == _selectedNpuDeviceId.value &&
            lastAppliedConfig?.nGpuLayers == (_selectedNGpuLayers.value ?: 999) &&
            lastAppliedConfig?.enableThinking == _enableThinking.value

        if (_isModelLoaded.value && lastAppliedModelName == model.name && isSameConfig) {
            Log.d("VibeCoderVM", "Skipping reload — model already loaded with same config")
            return
        }
        _isLoading.value = true
        _errorMessage.value = null
        try {
            inferenceService.unloadModel()
            val success = com.llmhub.llmhub.data.loadModelWithSavedConfig(
                model = model,
                modelPrefs = modelPrefs,
                inferenceService = inferenceService,
                backendOverride = _selectedBackend.value,
                deviceIdOverride = _selectedNpuDeviceId.value,
                contextWindowOverride = contextWindow,
                maxTokensOverride = contextWindow,
                nGpuLayersOverride = _selectedNGpuLayers.value,
                enableThinkingOverride = _enableThinking.value,
                onConfigApplied = { cfg ->
                    lastAppliedModelName = model.name
                    lastAppliedConfig = cfg
                }
            )
            if (success) _isModelLoaded.value = true
            else _errorMessage.value = "Failed to load model"
        } catch (e: Exception) {
            _errorMessage.value = e.message ?: "Unknown error"
        } finally {
            _isLoading.value = false
        }
    }

    fun loadModel() {
        if (_isLoading.value || _isModelLoaded.value) {
            return
        }
        viewModelScope.launch {
            loadModelInternal()
        }
    }
    
    /**
     * Unload the current model from memory
     */
    fun unloadModel() {
        if (agentModeOn() && _isProcessing.value) return
        viewModelScope.launch {
            try {
                cancelGenerationInternal()
                inferenceService.unloadModel()
                _isModelLoaded.value = false
                lastAppliedModelName = null
                lastAppliedConfig = null
            } catch (e: Exception) {
                _errorMessage.value = e.message ?: "Failed to unload model"
            }
        }
    }
    
    /**
     * Update the prompt input text
     */
    fun updatePromptInput(text: String) {
        _promptInput.value = text
    }
    
    /**
     * Generate code based on the user's prompt
     */
    fun generateCode(prompt: String) {
        if (prompt.isBlank()) return
        if (agentModeOn()) { generateWithAgent(prompt, claudeCode = _claudeCodeEnabled.value); return }
        val model = _selectedModel.value ?: return
        
        if (_currentFileName.value.isNullOrBlank()) {
            _errorMessage.value = "Create or open a file first (e.g. .py, .js, .ts)"
            return
        }
        if (languagePromptConfig() == null) {
            _errorMessage.value = "Unsupported or unknown file extension. Use a code file like .py, .js, .ts, .java, .kt, .go, .rs, .cpp, .cs, .html"
            return
        }
        val normalizedPrompt = prompt.trim()

        // Proactively reset GenieX KV cache at 90% context — keeps all chat messages visible.
        val needsContextReset = shouldResetSessionBeforeMessage(normalizedPrompt)
        if (needsContextReset) {
            // Advance the ring offset to the current message chars so the ring drops back down.
            // Messages stay in the UI; only the KV cache and ring baseline are reset.
            ringCharOffset = _chatMessages.value.sumOf { it.text.length }
            recalculateContextUsage()
            Log.w("VibeCoderVM", "Context at 90% — resetting ring offset to $ringCharOffset")
        }

        val userMsg = VibeChatMessage(role = "user", text = normalizedPrompt)
        _chatMessages.value = _chatMessages.value + userMsg
        currentPromptMessageId = userMsg.id
        _lastUserPrompt.value = normalizedPrompt
        persistActiveSession()
        
        processingJob?.cancel()
        
        processingJob = viewModelScope.launch {
            _isProcessing.value = true
            _errorMessage.value = null
            
            // Auto-load model if not loaded
            if (!_isModelLoaded.value) {
                loadModelInternal(lazy = true)
                if (!_isModelLoaded.value) {
                    _isProcessing.value = false
                    return@launch
                }
            }
            
            val currentCode = _generatedCode.value
            var codeChatId: String? = null
            // Hoisted so the SDK-Error retry path in catch can also access it
            val implementationPrompt = buildFileAwareEditPrompt(prompt, currentCode)
            
            try {
                // Reset the inference session synchronously (before generation) when context was at 75%.
                // This clears the GenieX KV cache via destroy+reload so the new generation starts fresh.
                if (needsContextReset) {
                    val session = chatSessionStore[_activeChatSessionId.value]
                    if (session != null) {
                        val oldChatId = session.inferenceChatId
                        session.inferenceChatId = "vibe-coder-${UUID.randomUUID()}"
                        saveSettings()
                        runCatching { inferenceService.resetChatSession(oldChatId) }
                            .onFailure { Log.w("VibeCoderVM", "Context reset failed: ${it.message}") }
                    }
                }

                val coderMaxTokens = _selectedMaxTokens.value.coerceAtLeast(512)
                applyGenerationParametersToService(
                    maxTokens = coderMaxTokens,
                    topK = 40,
                    topP = 0.95f,
                    temperature = 0.2f
                )
                
                val activeSession = chatSessionStore[_activeChatSessionId.value]
                codeChatId = activeSession?.inferenceChatId ?: "vibe-coder-${UUID.randomUUID()}"
                beginStreamingAssistant()
                
                val responseFlow = inferenceService.generateResponseStreamWithSession(
                    prompt = implementationPrompt,
                    model = model,
                    chatId = codeChatId,
                    images = emptyList(),
                    audioData = null,
                    webSearchEnabled = false
                )
                
                var responseText = ""
                responseFlow.collect { token ->
                    responseText += token
                    updateStreamingAssistant(responseText)
                }

                // If MediaPipe reset the session during generation (typically token overflow),
                // treat this response as invalid/partial and do NOT apply it to the editor.
                if (codeChatId != null && inferenceService.wasSessionRecentlyReset(codeChatId)) {
                    handleSessionResetDuringGeneration(codeChatId)
                    return@launch
                }
                
                // Parse generated code and auto-apply immediately.
                val (proposedCode, proposedLanguage) = extractCodeAndLanguage(responseText)
                if (proposedCode.isNotBlank() && isUsableGeneratedFile(proposedCode)) {
                    applyAutoProposal(prompt, currentPromptMessageId, proposedCode, proposedLanguage)
                    // Keep the model's full final response (including thinking trace) in chat
                    // so users can expand/collapse and inspect thinking history after completion.
                    endStreamingAssistant(responseText.ifBlank { "Updated `${_currentFileName.value}`." })
                } else {
                    _errorMessage.value = "Model returned malformed/partial file. Nothing was applied."
                    endStreamingAssistant(responseText.ifBlank { "No usable code was produced. Try refining your prompt." })
                }
                
            } catch (e: kotlinx.coroutines.CancellationException) {
                Log.d("VibeCoderVM", "Generation cancelled")
                endStreamingAssistant("Generation cancelled.")
            } catch (e: Exception) {
                val message = e.message ?: ""

                // SDK Error (e.g. KV cache overflow when actual tokens exceed the context window).
                // Auto-reset the session and retry the generation once before surfacing the error.
                if (message.contains("SDK Error")) {
                    Log.w("VibeCoderVM", "SDK Error (likely KV full) — auto-resetting session and retrying: $message")
                    try {
                        val session = chatSessionStore[_activeChatSessionId.value]
                        val oldId = session?.inferenceChatId ?: codeChatId ?: ""
                        val newId = "vibe-coder-${UUID.randomUUID()}"
                        if (session != null) {
                            session.inferenceChatId = newId
                            saveSettings()
                        }
                        ringCharOffset = _chatMessages.value.sumOf { it.text.length }
                        recalculateContextUsage()
                        runCatching { inferenceService.resetChatSession(oldId) }
                        val retryMaxTokens = _selectedMaxTokens.value.coerceAtLeast(512)
                        applyGenerationParametersToService(
                            maxTokens = retryMaxTokens, topK = 40, topP = 0.95f, temperature = 0.2f
                        )
                        codeChatId = newId
                        beginStreamingAssistant()
                        val retryFlow = inferenceService.generateResponseStreamWithSession(
                            prompt = implementationPrompt,
                            model = model,
                            chatId = newId,
                            images = emptyList(),
                            audioData = null,
                            webSearchEnabled = false
                        )
                        var retryText = ""
                        retryFlow.collect { token ->
                            retryText += token
                            updateStreamingAssistant(retryText)
                        }
                        val (proposedCode, proposedLanguage) = extractCodeAndLanguage(retryText)
                        if (proposedCode.isNotBlank() && isUsableGeneratedFile(proposedCode)) {
                            applyAutoProposal(normalizedPrompt, currentPromptMessageId, proposedCode, proposedLanguage)
                            endStreamingAssistant(retryText.ifBlank { "Updated `${_currentFileName.value}`." })
                        } else {
                            endStreamingAssistant(retryText.ifBlank { "No usable code produced. Try refining your prompt." })
                        }
                        return@launch
                    } catch (retryEx: Exception) {
                        Log.e("VibeCoderVM", "Retry after SDK Error also failed: ${retryEx.message}", retryEx)
                        // fall through to normal error handling
                    }
                }

                // If a reset happened while streaming, discard partial output and clear chat history.
                if (codeChatId != null && inferenceService.wasSessionRecentlyReset(codeChatId)) {
                    handleSessionResetDuringGeneration(codeChatId)
                    return@launch
                }
                val shouldShowError = !message.contains("cancelled", ignoreCase = true) &&
                                    !message.contains("Previous invocation still processing", ignoreCase = true) &&
                                    !message.contains("StandaloneCoroutine", ignoreCase = true)
                
                if (shouldShowError) {
                    _errorMessage.value = message.ifBlank { "Generation failed" }
                    endStreamingAssistant("Generation failed: ${_errorMessage.value}")
                    Log.e("VibeCoderVM", "Generation error: $message", e)
                } else {
                    Log.d("VibeCoderVM", "Suppressed error: $message")
                }
            } finally {
                // The generation settings are set again before every request; clearing them here left the engine on
                // its defaults (1024 output tokens) for any feature reusing the loaded model.
                _isProcessing.value = false
                _isPlanning.value = false
                processingJob = null
            }
        }
    }

    private fun countChangedLines(oldCode: String, newCode: String): Int {
        val a = oldCode.lines()
        val b = newCode.lines()
        val max = maxOf(a.size, b.size)
        var changed = 0
        for (i in 0 until max) {
            val av = a.getOrNull(i).orEmpty()
            val bv = b.getOrNull(i).orEmpty()
            if (av != bv) changed++
        }
        return changed
    }

    private fun isSafeFullFileUpdate(currentCode: String, proposedCode: String): Boolean {
        if (currentCode.isBlank()) return proposedCode.isNotBlank()
        if (proposedCode.isBlank()) return false
        val currLen = currentCode.trim().length
        val nextLen = proposedCode.trim().length
        if (currLen < 200) return true
        val ratio = nextLen.toDouble() / currLen.toDouble()
        if (ratio >= 0.60) return true

        val n = (_currentFileName.value ?: "").lowercase()
        return when {
            n.endsWith(".html") || n.endsWith(".htm") ->
                proposedCode.contains("<html", true) || proposedCode.contains("<!doctype", true)
            n.endsWith(".py") ->
                proposedCode.contains("def ") || proposedCode.contains("class ") || proposedCode.contains("import ")
            n.endsWith(".js") || n.endsWith(".ts") ->
                proposedCode.contains("function ") || proposedCode.contains("const ") || proposedCode.contains("let ") || proposedCode.contains("class ")
            else -> false
        }
    }
    
    /**
     * Detect code language and extract clean code from the response.
     * Supports HTML, Python, JavaScript wrapped in markdown code blocks or XML tags.
     * Handles edge cases where code block markers aren't perfectly formatted.
     */
    private fun extractCodeAndLanguage(response: String): Pair<String, CodeLanguage> {
        val fileLanguage = languageFromFileName(_currentFileName.value)
        val markerMatch = Regex("(?s)<<<FULL_FILE_START>>>\\s*(.*?)\\s*<<<FULL_FILE_END>>>").find(response)
        if (markerMatch != null) {
            val extracted = sanitizeExtractedCode(markerMatch.groupValues[1].trim())
            return Pair(extracted, fileLanguage)
        }

        // Try to extract from markdown code blocks with language hints (```html, ```python, etc.)
        // Relaxed regex to allow immediate content after language tag (no newline required)
        val htmlMatch = Regex("```(?:html|htm)\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE)
            .findAll(response).maxByOrNull { it.groupValues[1].length }
        if (htmlMatch != null) {
            return Pair(sanitizeExtractedCode(htmlMatch.groupValues[1].trim()), fileLanguage)
        }
        
        val pythonMatch = Regex("```(?:python|py)\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE)
            .findAll(response).maxByOrNull { it.groupValues[1].length }
        if (pythonMatch != null) {
            return Pair(sanitizeExtractedCode(pythonMatch.groupValues[1].trim()), fileLanguage)
        }
        
        val jsMatch = Regex("```(?:javascript|js)\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE)
            .findAll(response).maxByOrNull { it.groupValues[1].length }
        if (jsMatch != null) {
            return Pair(sanitizeExtractedCode(jsMatch.groupValues[1].trim()), fileLanguage)
        }
        
        // Fallback: Extract any content between ``` markers (handles malformed responses)
        val genericMatch = Regex("```\\s*([\\s\\S]*?)```").find(response)
        if (genericMatch != null) {
            val extracted = sanitizeExtractedCode(genericMatch.groupValues[1].trim())
            return Pair(extracted, fileLanguage)
        }
        
        // If no code block is found, assume the entire response is code if it loosely fits a pattern
        val isLikelyCode = response.contains("<!DOCTYPE", ignoreCase = true) || 
                           response.contains("<html", ignoreCase = true) || 
                           response.contains("def ") || 
                           response.contains("function ")
        
        if (isLikelyCode && !response.contains("```")) {
            val extracted = sanitizeExtractedCode(response.trim())
            return Pair(extracted, fileLanguage)
        }
        
        // Try to extract from XML-like tags (fallback)
        val xmlHtmlMatch = Regex("<code[^>]*>([\\s\\S]*?)</code>", RegexOption.IGNORE_CASE).find(response)
        if (xmlHtmlMatch != null) {
            val extracted = sanitizeExtractedCode(xmlHtmlMatch.groupValues[1].trim())
            return Pair(extracted, fileLanguage)
        }

        val cleaned = sanitizeExtractedCode(response.trim())
        return Pair(cleaned, fileLanguage)
    }

    private fun sanitizeExtractedCode(raw: String): String {
        val lines = raw.lines()
        val startIndex = lines.indexOfFirst { line ->
            val t = line.trimStart()
            t.startsWith("<") ||
                t.startsWith("#!") ||
                t.startsWith("import ") ||
                t.startsWith("from ") ||
                t.startsWith("def ") ||
                t.startsWith("class ") ||
                t.startsWith("function ") ||
                t.startsWith("const ") ||
                t.startsWith("let ") ||
                t.startsWith("var ")
        }
        val trimmed = if (startIndex > 0) lines.drop(startIndex).joinToString("\n") else raw
        return trimmed
            .replace(Regex("(?m)^\\s*File\\s*:.*$"), "")
            .replace(Regex("(?m)^\\s*TARGET\\s+LANGUAGE\\s*:.*$"), "")
            .replace(Regex("(?m)^\\s*TARGET\\s+RULE\\s*:.*$"), "")
            .replace("<<<FULL_FILE_START>>>", "")
            .replace("<<<FULL_FILE_END>>>", "")
            .replace("```", "")
            .trim()
    }

    private fun isUsableGeneratedFile(code: String): Boolean {
        val c = code.trim()
        if (c.isBlank()) return false
        val lc = c.lowercase()
        if (lc.contains("target language:") || lc.contains("target rule:") || lc.contains("instructions:")) return false
        if (lc.contains("full_file_start") || lc.contains("full_file_end")) return false

        val ext = normalizedExtension(_currentFileName.value)
        return when (ext) {
            "html", "htm" -> c.contains("<html", ignoreCase = true) || c.contains("<!doctype", ignoreCase = true) || c.contains("<body", ignoreCase = true)
            "css" -> c.contains("{") && c.contains("}")
            "py" -> c.contains("def ") || c.contains("class ") || c.contains("import ") || c.contains("print(")
            "js", "ts" -> c.contains("function ") || c.contains("const ") || c.contains("let ") || c.contains("class ")
            "java" -> c.contains("class ") || c.contains("public static void main")
            "kt" -> c.contains("fun ") || c.contains("class ")
            "c", "h", "cpp", "cc", "cxx" -> c.contains("#include") || c.contains("int main")
            "go" -> c.contains("package main") || c.contains("func main")
            "rs" -> c.contains("fn main")
            "php" -> c.contains("<?php")
            "rb" -> c.contains("def ") || c.contains("class ")
            "swift" -> c.contains("import ") || c.contains("func ")
            "dart" -> c.contains("void main") || c.contains("class ")
            "lua" -> c.contains("function ") || c.contains("local ")
            "sh", "bash", "zsh" -> c.startsWith("#!") || c.contains("echo ") || c.contains("if ")
            "sql" -> c.contains("select ", ignoreCase = true) || c.contains("create ", ignoreCase = true) || c.contains("insert ", ignoreCase = true)
            else -> c.length >= 20
        }
    }

    /**
     * Cancel ongoing code generation
     */
    fun cancelGeneration() {
        viewModelScope.launch {
            cancelGenerationInternal()
        }
    }

    /**
     * Safe cleanup path when leaving Vibe screen:
     * stop streaming generation first, then unload model.
     */
    fun stopAndUnloadOnExit() {
        viewModelScope.launch {
            try {
                cancelGenerationInternal()
                inferenceService.unloadModel()
                _isModelLoaded.value = false
            } catch (e: Exception) {
                Log.w("VibeCoderVM", "stopAndUnloadOnExit failed: ${e.message}")
            }
        }
    }

    private suspend fun cancelGenerationInternal() {
        val activeJob = processingJob
        if (activeJob != null) {
            activeJob.cancel()
            try {
                activeJob.cancelAndJoin()
            } catch (_: Exception) {
            }
            processingJob = null
        }
        _isProcessing.value = false
        _isPlanning.value = false
    }
    
    /**
     * Clear generated code
     */
    fun clearCode() {
        _generatedCode.value = ""
        _codeLanguage.value = CodeLanguage.UNKNOWN
        _isDirty.value = true
        _pendingProposal.value = null
        recalculateContextUsage()
        currentSpec = ""
    }

    /**
     * Update generated code (user edits)
     */
    fun updateGeneratedCode(code: String) {
        _generatedCode.value = code
        _isDirty.value = true
        recalculateContextUsage()
        saveSettings()
    }

    private fun shouldResetSessionBeforeMessage(newPrompt: String): Boolean {
        val model = _selectedModel.value ?: return false
        val maxTokens = _selectedMaxTokens.value.coerceAtMost(model.effectiveContextWindow(getApplication<Application>()))
        // Same formula as ring, plus the incoming prompt chars
        val rawChars = _chatMessages.value.sumOf { it.text.length }
        val effectiveChars = (rawChars - ringCharOffset).coerceAtLeast(0) +
                _generatedCode.value.length + newPrompt.length
        val estimatedTokens = (effectiveChars / 4).coerceAtLeast(0)
        val threshold = (maxTokens * 0.75).toInt().coerceAtLeast(1)
        Log.d("VibeCoderVM", "Context pre-check: est=$estimatedTokens threshold=$threshold (75%) max=$maxTokens")
        return estimatedTokens >= threshold
    }

    private fun resetActiveInferenceSession() {
        val activeId = _activeChatSessionId.value ?: return
        val session = chatSessionStore[activeId] ?: return
        val oldChatId = session.inferenceChatId
        session.inferenceChatId = "vibe-coder-${UUID.randomUUID()}"
        saveSettings()
        viewModelScope.launch {
            runCatching { inferenceService.resetChatSession(oldChatId) }
                .onFailure { Log.w("VibeCoderVM", "Failed to reset session $oldChatId: ${it.message}") }
        }
    }

    private fun recalculateContextUsage() {
        val model = _selectedModel.value
        val maxTokens = if (model != null) {
            _selectedMaxTokens.value.coerceAtMost(model.effectiveContextWindow(getApplication<Application>()))
        } else {
            _selectedMaxTokens.value.coerceAtLeast(1)
        }
        val rawChars = _chatMessages.value.sumOf { it.text.length }
        val effectiveChars = (rawChars - ringCharOffset).coerceAtLeast(0) + _generatedCode.value.length
        val usedTokens = (effectiveChars / 4).coerceAtLeast(0)
        val fraction = (usedTokens.toFloat() / maxTokens.toFloat()).coerceIn(0f, 1f)
        _contextUsageFraction.value = fraction
        _contextUsageLabel.value = "${(fraction * 100).toInt()}%"
    }

    private fun handleSessionResetDuringGeneration(chatId: String) {
        Log.w("VibeCoderVM", "Session reset detected during generation for $chatId; discarding partial output")
        streamingAssistantMessageId = null
        currentPromptMessageId = null
        _pendingProposal.value = null
        _lastUserPrompt.value = null
        _chatMessages.value = listOf(
            VibeChatMessage(
                role = "assistant",
                text = "Session was reset due to context limit. Chat history was cleared; editor code was kept."
            )
        )
        recalculateContextUsage()
        persistActiveSession()
    }

    /**
     * Clear error message
     */
    fun clearError() {
        _errorMessage.value = null
    }

    fun setError(message: String) {
        _errorMessage.value = message
    }
    
    /**
     * Build the Architect Spec Prompt (Step 1)
     * Simplified to a "Technical Assistant" role that generates a concise Requirements List.
     */
    private fun buildSpecPrompt(userRequest: String, currentCode: String): String {
        val isRevision = currentCode.isNotBlank()
        return """
            You are a helpful Technical Assistant.
            Your goal is to expand the user's request into a clear, concise list of functional requirements.

            CONTEXT:
            ${if (isRevision) "The user wants to MODIFY this existing code:\n$currentCode" else "This is a NEW project request."}

            USER REQUEST: "$userRequest"

            TASK:
            1. Identify the core features needed.
            2. List specific UI elements required (buttons, inputs, displays).
            3. Define the basic logic flow (e.g., "User clicks -> Update Score").
            4. Keep it brief and actionable.

            OUTPUT FORMAT:
            - Feature: [Description]
            - UI: [Element]
            - Logic: [Rule]

            Output ONLY the list. Do not write code or introductions.
            IMPORTANT: Respond in the same language as the user's request.
        """.trimIndent()
    }

    /**
     * Build the Developer Implementation Prompt (Step 2)
     */
    /**
     * Build the Developer Implementation Prompt (Step 2 - New Project)
     */
    private fun buildImplementationPrompt(requirements: String): String {
        val config = languagePromptConfig()
            ?: throw IllegalStateException("Unsupported file extension for code generation")
        val (languageName, targetRule, fenceLanguage) = config
        return """
            You are a senior software engineer.
            Produce exactly what the user asked for as working code.
            REQUIREMENTS:
            $requirements

            TARGET LANGUAGE: $languageName
            TARGET RULE: $targetRule

            RULES:
            - Return only code in one markdown code block fenced as ```$fenceLanguage
            - No explanations.
            - Language in UI/messages must match user language.
            - Include reset behavior where stateful interactions exist.
        """.trimIndent()
    }

    /**
     * Build the Developer Modification Prompt (Step 2 - Revision)
     * Direct Code Modification skipping the Architect.
     */
    private fun buildModificationPrompt(userRequest: String, currentCode: String): String {
        val config = languagePromptConfig()
            ?: throw IllegalStateException("Unsupported file extension for code generation")
        val (languageName, targetRule, fenceLanguage) = config
        // Keep prompt size bounded to avoid context overflow during refine mode.
        val maxChars = 12_000
        val trimmedCode = if (currentCode.length > maxChars) {
            currentCode.take(maxChars) + "\n\n/* ... truncated for prompt size ... */"
        } else {
            currentCode
        }
        return """
            You are a senior software engineer.
            Rewrite the full code to satisfy the user's modification request.
            EXISTING CODE:
            ```
            $trimmedCode
            ```
            
            USER REQUEST: "$userRequest"

            TARGET LANGUAGE: $languageName
            TARGET RULE: $targetRule

            RULES:
            - Return the full updated code, not a diff.
            - Return only code in one markdown code block fenced as ```$fenceLanguage
            - No explanations.
            - Preserve existing behavior unless user asked to change it.
            - Keep text/output language aligned with user request.
            - If input code was truncated, infer missing parts conservatively and output a complete working file.
        """.trimIndent()
    }

    /**
     * Legacy Prompt Builder (Fallback for v0.4 behavior)
     * Used when Planning Phase fails or times out.
     */
    private fun buildPrompt(userPrompt: String): String {
        val config = languagePromptConfig()
            ?: throw IllegalStateException("Unsupported file extension for code generation")
        val (languageName, targetRule, fenceLanguage) = config
        return """
            You are a senior software engineer.
            Generate code that directly fulfills the user's request.

            User request: $userPrompt

            TARGET LANGUAGE: $languageName
            TARGET RULE: $targetRule

            RULES:
            - Return only code in one markdown code block fenced as ```$fenceLanguage
            - No explanations.
            - Keep UI/messages in the user's language.
            - For interactive apps, include clear state and reset behavior.
        """.trimIndent()
    }

    private fun buildFileAwareEditPrompt(userPrompt: String, currentCode: String): String {
        val config = languagePromptConfig()
            ?: throw IllegalStateException("Unsupported file extension for code generation")
        val (languageName, targetRule, fenceLanguage) = config
        val fileName = _currentFileName.value ?: "untitled"
        val codeSection = if (currentCode.isBlank()) {
            "FILE_IS_EMPTY"
        } else {
            currentCode.take(20_000)
        }
        return """
            You are an expert coding assistant working on a real file.
            FILE: $fileName
            TARGET LANGUAGE: $languageName
            TARGET RULE: $targetRule

            USER REQUEST:
            $userPrompt

            CURRENT FILE CONTENT:
            ```$fenceLanguage
            $codeSection
            ```

            INSTRUCTIONS:
            - Produce the FULL updated file content.
            - Do not return partial snippets or patch hunks.
            - Wrap the final full file between markers:
              <<<FULL_FILE_START>>>
              [full file content]
              <<<FULL_FILE_END>>>
            - Respect the FILE extension/language exactly.
            - If file is empty, create a complete starter implementation for this request.
            - Do not output explanations.
            - Output only one fenced code block using ```$fenceLanguage.
        """.trimIndent()
    }
    
    override fun onCleared() {
        super.onCleared()
        viewModelScope.launch {
            try { inferenceService.unloadModel() } catch (_: Exception) {}
            inferenceService.onCleared()
        }
    }
}
