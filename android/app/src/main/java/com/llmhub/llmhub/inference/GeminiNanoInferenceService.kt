package com.llmhub.llmhub.inference

import android.content.Context
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.common.StreamingCallback
import com.google.mlkit.genai.prompt.Content
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.GenerativeModel
import com.google.mlkit.genai.prompt.SystemInstruction
import com.google.mlkit.genai.prompt.content
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.utils.LocaleHelper
import com.llmhub.llmhub.websearch.DuckDuckGoSearchService
import com.llmhub.llmhub.websearch.SearchIntentDetector
import com.llmhub.llmhub.websearch.WebSearchCitationStore
import com.llmhub.llmhub.websearch.WebSearchService
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.FlowCollector
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.ConcurrentHashMap

/**
 * Gemini Nano through the ML Kit GenAI Prompt API (Android AICore). The system owns the model: "loading" takes a
 * client once the system reports Gemini Nano AVAILABLE, and every reply is one stateless request carrying the chat so
 * far. Inference is allowed only while the app is in the foreground (BACKGROUND_USE_BLOCKED otherwise), and AICore
 * enforces a per-app quota (BUSY, PER_APP_BATTERY_USE_QUOTA_EXCEEDED).
 */
class GeminiNanoInferenceService(private val context: Context) : InferenceService {

    companion object {
        private const val TAG = "GeminiNanoInference"
        private const val MAX_BUSY_RETRIES = 5
        private const val SENTINEL_THINK = LiteRtLmInferenceService.SENTINEL_THINK
        private const val SENTINEL_ENDTHINK = LiteRtLmInferenceService.SENTINEL_ENDTHINK
    }

    private val applicationContext = context.applicationContext
    private val webSearchService: WebSearchService = DuckDuckGoSearchService()
    private val lock = Mutex()

    @Volatile private var client: GenerativeModel? = null
    @Volatile private var currentModel: LLMModel? = null
    @Volatile private var systemPromptAvailable = false
    @Volatile private var thinkingAvailable = false
    @Volatile private var tokenLimit: Int? = null

    private var overrideMaxTokens: Int? = null
    private var overrideTopK: Int? = null
    private var overrideTemperature: Float? = null
    private var overrideEnableThinking: Boolean? = null
    private val sessionResetTimes = ConcurrentHashMap<String, Long>()

    override suspend fun loadModel(model: LLMModel, preferredBackend: LlmBackend?, deviceId: String?): Boolean =
        loadModel(model, preferredBackend, disableVision = false, disableAudio = false, deviceId = deviceId)

    override suspend fun loadModel(
        model: LLMModel,
        preferredBackend: LlmBackend?,
        disableVision: Boolean,
        disableAudio: Boolean,
        deviceId: String?,
    ): Boolean = lock.withLock {
        if (client != null && currentModel?.name == model.name) return@withLock true
        closeClient()
        val candidate = Generation.getClient()
        val status = try {
            candidate.checkStatus()
        } catch (e: CancellationException) {
            candidate.close()
            throw e
        } catch (e: Exception) {
            candidate.close()
            throw IllegalStateException("Gemini Nano status check failed: ${e.message}", e)
        }
        if (status != FeatureStatus.AVAILABLE) {
            candidate.close()
            Log.w(TAG, "Gemini Nano not ready (feature status $status)")
            return@withLock false
        }
        // What this device's Gemini Nano offers: these are capability lookups, nothing is generated.
        systemPromptAvailable = runCatching { candidate.isSystemPromptAvailable() }.getOrDefault(false)
        thinkingAvailable = runCatching { candidate.isThinkingModeAvailable() }.getOrDefault(false)
        tokenLimit = runCatching { candidate.getTokenLimit() }.getOrNull()?.takeIf { it > 0 }
        val baseModel = runCatching { candidate.getBaseModelName() }.getOrNull()
        Log.i(TAG, "Gemini Nano ready: base=$baseModel tokenLimit=$tokenLimit systemPrompt=$systemPromptAvailable thinking=$thinkingAvailable")
        client = candidate
        currentModel = model
        true
    }

    override suspend fun unloadModel() = lock.withLock { closeClient() }

    private fun closeClient() {
        client?.let { runCatching { it.close() } }
        client = null
        currentModel = null
    }

    override suspend fun generateResponse(prompt: String, model: LLMModel): String {
        val sb = StringBuilder()
        generateResponseStream(prompt, model).collect { sb.append(it) }
        return sb.toString().replace(SENTINEL_THINK, "").replace(SENTINEL_ENDTHINK, "")
    }

    override suspend fun generateResponseStream(prompt: String, model: LLMModel): Flow<String> = flow {
        val request = buildRequest(listOf(content(Content.Role.USER) { text(prompt) }), system = null)
        streamReply(request)
    }

    override suspend fun generateResponseStreamWithSession(
        prompt: String,
        model: LLMModel,
        chatId: String,
        images: List<Bitmap>,
        audioData: ByteArray?,
        webSearchEnabled: Boolean,
        imagePaths: List<String>,
    ): Flow<String> {
        if (audioData != null) {
            return flow { throw UnsupportedOperationException("Gemini Nano does not take audio input") }
        }
        val localCtx = run {
            val cfg = Configuration(applicationContext.resources.configuration)
            cfg.setLocale(LocaleHelper.getCurrentLocale(applicationContext))
            applicationContext.createConfigurationContext(cfg)
        }
        return flow {
            var effectivePrompt = prompt
            if (webSearchEnabled) {
                val currentUserMessage = parseVlmPromptTurns(prompt).lastOrNull { it.role == "user" }?.text ?: prompt.trim()
                emit(localCtx.getString(R.string.web_searching))
                try {
                    val query = SearchIntentDetector.extractSearchQuery(currentUserMessage)
                    val results = webSearchService.search(query, maxResults = 5)
                    WebSearchCitationStore.put(chatId, results)
                    if (results.isNotEmpty()) {
                        emit(localCtx.getString(R.string.web_search_found_results, results.size))
                        val resultsText = results.joinToString("\n\n") {
                            "SOURCE: ${it.source}\nTITLE: ${it.title}\nURL: ${it.url}\nCONTENT: ${it.snippet}\n---"
                        }
                        effectivePrompt = "CURRENT WEB SEARCH RESULTS:\n$resultsText\n\n" +
                            "Based on the above, answer: \"$currentUserMessage\"\n\n" +
                            "Answer directly and clearly. Cite factual claims with the provided source URLs when possible:"
                    } else {
                        emit(localCtx.getString(R.string.web_search_no_results) + "\n\n")
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    emit(localCtx.getString(R.string.web_search_failed, e.message ?: "Unknown error") + "\n\n")
                }
            }

            val bitmaps = if (model.supportsVision) images + imagePaths.mapNotNull { BitmapFactory.decodeFile(it) } else emptyList()
            val turns = parseVlmPromptTurns(effectivePrompt)
            val system = turns.filter { it.role == "system" }.joinToString("\n\n") { it.text }.ifBlank { null }
            val contents = toContents(turns.filter { it.role != "system" }, if (systemPromptAvailable) null else system, bitmaps)
                .ifEmpty { listOf(content(Content.Role.USER) { text(effectivePrompt) }) }
            val request = fitToTokenLimit(contents, if (systemPromptAvailable) system else null)
            streamReply(request)
        }
    }

    /**
     * The chat's turns as Prompt API contents: alternating user and model turns that start with a user turn, the system
     * text in front of the first user turn when this Gemini Nano takes no system prompt, and the images with the newest
     * user turn.
     */
    private fun toContents(turns: List<VlmPromptTurn>, inlineSystem: String?, images: List<Bitmap>): List<Content> {
        data class Turn(val user: Boolean, val text: StringBuilder)
        val merged = mutableListOf<Turn>()
        for (turn in turns) {
            val user = turn.role != "assistant"
            val last = merged.lastOrNull()
            if (last != null && last.user == user) last.text.append("\n\n").append(turn.text)
            else merged += Turn(user, StringBuilder(turn.text))
        }
        while (merged.isNotEmpty() && !merged.first().user) merged.removeAt(0)
        if (inlineSystem != null) {
            merged.firstOrNull()?.text?.insert(0, "$inlineSystem\n\n") ?: run { merged += Turn(true, StringBuilder(inlineSystem)) }
        }
        val lastUser = merged.indexOfLast { it.user }
        return merged.mapIndexed { index, turn ->
            content(if (turn.user) Content.Role.USER else Content.Role.MODEL) {
                // The Prompt API takes one image per request.
                if (index == lastUser) images.firstOrNull()?.let { image(it) }
                text(turn.text.toString())
            }
        }
    }

    private fun buildRequest(contents: List<Content>, system: String?): GenerateContentRequest =
        GenerateContentRequest.Builder(contents).apply {
            if (system != null) systemInstruction = SystemInstruction(system)
            // The Prompt API takes temperatures from 0 to 1 only.
            overrideTemperature?.let { temperature = it.coerceIn(0f, 1f) }
            overrideTopK?.let { topK = it }
            overrideMaxTokens?.let { maxOutputTokens = it }
            // The model's own switch: with thinking off it does not think at all.
            enableThinking = thinkingEnabled()
        }.build()

    private fun thinkingEnabled(): Boolean =
        thinkingAvailable && currentModel?.supportsThinking == true && overrideEnableThinking != false

    /**
     * Drops the oldest exchanges while the request is longer than Gemini Nano's input limit, so a long chat keeps going
     * with its most recent turns (the newest user turn always stays).
     */
    private suspend fun fitToTokenLimit(contents: List<Content>, system: String?): GenerateContentRequest {
        val model = client ?: error("Gemini Nano is not loaded")
        val limit = tokenLimit ?: return buildRequest(contents, system)
        var kept = contents
        while (true) {
            val request = buildRequest(kept, system)
            val tokens = try {
                model.countTokens(request).totalTokens
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "countTokens failed; sending the request as it is", e)
                return request
            }
            if (tokens <= limit || kept.size <= 1) return request
            Log.d(TAG, "Request has $tokens tokens (limit $limit): dropping the oldest exchange")
            kept = kept.drop(2).dropWhile { it.role != Content.Role.USER }.ifEmpty { listOf(kept.last()) }
        }
    }

    /** Streams one reply: its thought process (when the model thinks) inside the thinking sentinels, then the answer. */
    private suspend fun FlowCollector<String>.streamReply(request: GenerateContentRequest) {
        val model = client ?: error("Gemini Nano is not loaded")
        var attempt = 0
        while (true) {
            var emittedAny = false
            try {
                channelFlow {
                    var thinkingOpen = false
                    val callback = object : StreamingCallback {
                        override fun onNewText(text: String) {
                            if (thinkingOpen) { trySend(SENTINEL_ENDTHINK); thinkingOpen = false }
                            if (text.isNotEmpty()) trySend(text)
                        }

                        override fun onNewThought(thought: String) {
                            if (!thinkingOpen) { trySend(SENTINEL_THINK); thinkingOpen = true }
                            if (thought.isNotEmpty()) trySend(thought)
                        }
                    }
                    model.generateContent(request, callback)
                    if (thinkingOpen) send(SENTINEL_ENDTHINK)
                }.buffer(Channel.UNLIMITED).collect { chunk ->
                    emittedAny = true
                    emit(chunk)
                }
                return
            } catch (e: GenAiException) {
                // AICore is busy with another request: wait as it says, or back off, as long as nothing was shown yet.
                if (e.errorCode == GenAiException.ErrorCode.BUSY && !emittedAny && attempt < MAX_BUSY_RETRIES) {
                    val wait = e.retryDelay?.toMillis()?.takeIf { it > 0 } ?: (1_000L shl attempt)
                    attempt++
                    Log.w(TAG, "Gemini Nano busy; retry $attempt in $wait ms")
                    delay(wait)
                    continue
                }
                Log.e(TAG, "Gemini Nano generation failed (error ${e.errorCode})", e)
                throw e
            }
        }
    }

    override suspend fun resetChatSession(chatId: String) {
        sessionResetTimes[chatId] = System.currentTimeMillis()
    }

    override suspend fun onCleared() = unloadModel()

    override fun getCurrentlyLoadedModel(): LLMModel? = currentModel

    override fun getCurrentlyLoadedBackend(): LlmBackend? = null

    override fun getMemoryWarningForImages(images: List<Bitmap>): String? = null

    override fun wasSessionRecentlyReset(chatId: String): Boolean {
        val t = sessionResetTimes[chatId] ?: return false
        return System.currentTimeMillis() - t < 10_000
    }

    override fun setGenerationParameters(
        maxTokens: Int?,
        topK: Int?,
        topP: Float?,
        temperature: Float?,
        nGpuLayers: Int?,
        enableThinking: Boolean?,
        contextWindow: Int?,
    ) {
        overrideMaxTokens = maxTokens
        overrideTopK = topK
        overrideTemperature = temperature
        if (enableThinking != null) overrideEnableThinking = enableThinking
    }

    override fun isVisionCurrentlyDisabled(): Boolean = currentModel?.supportsVision != true

    override fun isAudioCurrentlyDisabled(): Boolean = true

    override fun isGpuBackendEnabled(): Boolean = false

    override fun getLoadedContextSize(): Int? = tokenLimit

    override fun getEffectiveMaxTokens(model: LLMModel): Int = overrideMaxTokens ?: 256
}
