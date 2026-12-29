package com.llmhub.llmhub.inference

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.utils.CrashNotice
import com.llmhub.llmhub.data.GgufLayerLimits
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.isAionGguf
import com.llmhub.llmhub.data.isGemma4GgufThinking
import com.llmhub.llmhub.data.isInkling2
import com.llmhub.llmhub.data.isMistral5Nano
import com.llmhub.llmhub.data.isMuseGlimmer15
import com.llmhub.llmhub.data.isLfm3Omni
import com.llmhub.llmhub.data.isLfm3Speech
import com.llmhub.llmhub.data.effectiveContextWindow
import com.llmhub.llmhub.data.isOtherCatalogModelsProjector
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.ThemePreferences
import com.llmhub.llmhub.websearch.DuckDuckGoSearchService
import com.llmhub.llmhub.websearch.SearchIntentDetector
import com.llmhub.llmhub.websearch.WebSearchCitationStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Gets a transcription's text as it is written (nativeVoiceTranscribe). */
fun interface LlamaCppTextSink {
    fun onText(text: String)
}

internal interface LlamaCppRuntime {
    fun nativeInit(libraryDir: String, htpDir: String?): Int
    /** [flashAttention]: -1 lets llama.cpp decide, 0 disables it, 1 enables it. */
    fun nativeLoadModel(modelPath: String, mmprojPath: String?, contextSize: Int, threadCount: Int, deviceName: String?, gpuLayers: Int, flashAttention: Int): Int
    fun nativeSupportsVision(): Boolean
    /** The device of the next load's LFM3 speech projector (null: the CPU); only llama_cpp_jni.cpp has accelerators. */
    fun nativeSetSpeechProjectorDevice(deviceName: String?) {}
    fun nativeMediaMarker(): String
    fun nativeFormatChat(roles: Array<String>, contents: Array<String>): String?
    fun nativeStartCompletion(formattedPrompt: String, imagePaths: Array<String>, maxTokens: Int, temperature: Float, topK: Int, topP: Float, grammar: String?): Int
    fun nativeNextToken(): String?
    fun nativeStop()
    fun nativeReset()
    fun nativeUnload()
    fun nativeDecodeSpeed(): Double
    /** Changes on every native load/unload; see llama_cpp_jni.cpp. */
    fun nativeModelEpoch(): Int

    // Spoken conversation with an LFM3 speech model (llmhub_voice.h, LHV_* results); see LlamaCppVoiceSession.
    // Only llama_cpp_jni.cpp has it: flash streaming (llama_stream_jni.cpp) keeps these defaults.
    fun nativeSupportsSpeech(): Boolean = false
    fun nativeVoiceOpen(systemPrompt: String, thinkHeader: Boolean): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeVoiceReset(systemPrompt: String): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeVoiceWarmup(width: Int, height: Int): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeVoiceSetRepeatPenalty(penalty: Float, lastN: Int): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeVoiceAddTextTurn(userText: String, assistantText: String): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeVoiceUserTurn(pcm: FloatArray, frames: Array<ByteArray>?, widths: IntArray?, heights: IntArray?, text: String?): Int = LlamaCppVoiceSession.UNSUPPORTED
    /** [mode]: LlamaCppVoiceSession.Reply's native value (LHV_REPLY_*). */
    fun nativeVoiceRespondStart(maxSteps: Int, mode: Int): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeVoiceRespondStep(): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeVoiceEndReply() {}
    fun nativeVoiceText(): String? = null
    fun nativeVoicePcm(): FloatArray? = null
    fun nativeVoiceTranscribe(pcm: FloatArray, language: String?, sink: LlamaCppTextSink?): String? = null
    fun nativeVoiceSampleRate(): Int = 0
    fun nativeVoiceContextUse(): IntArray? = null
    fun nativeVoiceClose() {}
    fun nativeLiveAsrSupported(): Boolean = false
    fun nativeLiveAsrStart(): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeLiveAsrPush(pcm: FloatArray, sink: LlamaCppTextSink?): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeLiveAsrFinish(sink: LlamaCppTextSink?): Int = LlamaCppVoiceSession.UNSUPPORTED
    fun nativeLiveAsrCancel() {}
}

/** CPU runtime for every arm64 device; loads the best libllmhub_ggml-cpu-* variant for the chip. */
internal object LlamaCppNative : LlamaCppRuntime {
    init {
        System.loadLibrary("llmhub_llama_cpu")
    }

    external fun nativeHasIlrcpc(): Boolean

    /** Per-token hidden states of [text] (n_tokens * n_embd), from a model loaded only for this call; null on failure. */
    external fun nativeTokenEmbeddings(modelPath: String, text: String, maxTokens: Int, threads: Int): FloatArray?
    external override fun nativeInit(libraryDir: String, htpDir: String?): Int
    external override fun nativeLoadModel(
        modelPath: String,
        mmprojPath: String?,
        contextSize: Int,
        threadCount: Int,
        deviceName: String?,
        gpuLayers: Int,
        flashAttention: Int,
    ): Int
    external override fun nativeSupportsVision(): Boolean
    external override fun nativeSetSpeechProjectorDevice(deviceName: String?)
    external override fun nativeMediaMarker(): String
    external override fun nativeFormatChat(roles: Array<String>, contents: Array<String>): String?
    external override fun nativeStartCompletion(
        formattedPrompt: String,
        imagePaths: Array<String>,
        maxTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        grammar: String?,
    ): Int
    external override fun nativeNextToken(): String?
    external override fun nativeStop()
    external override fun nativeReset()
    external override fun nativeUnload()
    external override fun nativeDecodeSpeed(): Double
    external override fun nativeModelEpoch(): Int
    external override fun nativeSupportsSpeech(): Boolean
    external override fun nativeVoiceOpen(systemPrompt: String, thinkHeader: Boolean): Int
    external override fun nativeVoiceReset(systemPrompt: String): Int
    external override fun nativeVoiceWarmup(width: Int, height: Int): Int
    external override fun nativeVoiceSetRepeatPenalty(penalty: Float, lastN: Int): Int
    external override fun nativeVoiceAddTextTurn(userText: String, assistantText: String): Int
    external override fun nativeVoiceUserTurn(pcm: FloatArray, frames: Array<ByteArray>?, widths: IntArray?, heights: IntArray?, text: String?): Int
    external override fun nativeVoiceRespondStart(maxSteps: Int, mode: Int): Int
    external override fun nativeVoiceRespondStep(): Int
    external override fun nativeVoiceEndReply()
    external override fun nativeVoiceText(): String?
    external override fun nativeVoicePcm(): FloatArray?
    external override fun nativeVoiceTranscribe(pcm: FloatArray, language: String?, sink: LlamaCppTextSink?): String?
    external override fun nativeVoiceSampleRate(): Int
    external override fun nativeVoiceContextUse(): IntArray?
    external override fun nativeVoiceClose()
    external override fun nativeLiveAsrSupported(): Boolean
    external override fun nativeLiveAsrStart(): Int
    external override fun nativeLiveAsrPush(pcm: FloatArray, sink: LlamaCppTextSink?): Int
    external override fun nativeLiveAsrFinish(sink: LlamaCppTextSink?): Int
    external override fun nativeLiveAsrCancel()
}

/** Official b13708 Snapdragon OpenCL/Hexagon runtime, loaded only for GPU/NPU selection. */
internal object LlamaCppSnapdragonNative : LlamaCppRuntime {
    init { System.loadLibrary("llmhub_llama_snapdragon") }

    external override fun nativeInit(libraryDir: String, htpDir: String?): Int
    external override fun nativeLoadModel(modelPath: String, mmprojPath: String?, contextSize: Int, threadCount: Int, deviceName: String?, gpuLayers: Int, flashAttention: Int): Int
    external override fun nativeSupportsVision(): Boolean
    external override fun nativeSetSpeechProjectorDevice(deviceName: String?)
    external override fun nativeMediaMarker(): String
    external override fun nativeFormatChat(roles: Array<String>, contents: Array<String>): String?
    external override fun nativeStartCompletion(formattedPrompt: String, imagePaths: Array<String>, maxTokens: Int, temperature: Float, topK: Int, topP: Float, grammar: String?): Int
    external override fun nativeNextToken(): String?
    external override fun nativeStop()
    external override fun nativeReset()
    external override fun nativeUnload()
    external override fun nativeDecodeSpeed(): Double
    external override fun nativeModelEpoch(): Int
    external override fun nativeSupportsSpeech(): Boolean
    external override fun nativeVoiceOpen(systemPrompt: String, thinkHeader: Boolean): Int
    external override fun nativeVoiceReset(systemPrompt: String): Int
    external override fun nativeVoiceWarmup(width: Int, height: Int): Int
    external override fun nativeVoiceSetRepeatPenalty(penalty: Float, lastN: Int): Int
    external override fun nativeVoiceAddTextTurn(userText: String, assistantText: String): Int
    external override fun nativeVoiceUserTurn(pcm: FloatArray, frames: Array<ByteArray>?, widths: IntArray?, heights: IntArray?, text: String?): Int
    external override fun nativeVoiceRespondStart(maxSteps: Int, mode: Int): Int
    external override fun nativeVoiceRespondStep(): Int
    external override fun nativeVoiceEndReply()
    external override fun nativeVoiceText(): String?
    external override fun nativeVoicePcm(): FloatArray?
    external override fun nativeVoiceTranscribe(pcm: FloatArray, language: String?, sink: LlamaCppTextSink?): String?
    external override fun nativeVoiceSampleRate(): Int
    external override fun nativeVoiceContextUse(): IntArray?
    external override fun nativeVoiceClose()
    external override fun nativeLiveAsrSupported(): Boolean
    external override fun nativeLiveAsrStart(): Int
    external override fun nativeLiveAsrPush(pcm: FloatArray, sink: LlamaCppTextSink?): Int
    external override fun nativeLiveAsrFinish(sink: LlamaCppTextSink?): Int
    external override fun nativeLiveAsrCancel()
}

/** Portable llama.cpp source with its Vulkan GPU backend. */
internal object LlamaCppVulkanNative : LlamaCppRuntime {
    init { System.loadLibrary("llmhub_llama_vulkan") }

    external override fun nativeInit(libraryDir: String, htpDir: String?): Int
    external override fun nativeLoadModel(modelPath: String, mmprojPath: String?, contextSize: Int, threadCount: Int, deviceName: String?, gpuLayers: Int, flashAttention: Int): Int
    external override fun nativeSupportsVision(): Boolean
    external override fun nativeSetSpeechProjectorDevice(deviceName: String?)
    external override fun nativeMediaMarker(): String
    external override fun nativeFormatChat(roles: Array<String>, contents: Array<String>): String?
    external override fun nativeStartCompletion(formattedPrompt: String, imagePaths: Array<String>, maxTokens: Int, temperature: Float, topK: Int, topP: Float, grammar: String?): Int
    external override fun nativeNextToken(): String?
    external override fun nativeStop()
    external override fun nativeReset()
    external override fun nativeUnload()
    external override fun nativeDecodeSpeed(): Double
    external override fun nativeModelEpoch(): Int
    external override fun nativeSupportsSpeech(): Boolean
    external override fun nativeVoiceOpen(systemPrompt: String, thinkHeader: Boolean): Int
    external override fun nativeVoiceReset(systemPrompt: String): Int
    external override fun nativeVoiceWarmup(width: Int, height: Int): Int
    external override fun nativeVoiceSetRepeatPenalty(penalty: Float, lastN: Int): Int
    external override fun nativeVoiceAddTextTurn(userText: String, assistantText: String): Int
    external override fun nativeVoiceUserTurn(pcm: FloatArray, frames: Array<ByteArray>?, widths: IntArray?, heights: IntArray?, text: String?): Int
    external override fun nativeVoiceRespondStart(maxSteps: Int, mode: Int): Int
    external override fun nativeVoiceRespondStep(): Int
    external override fun nativeVoiceEndReply()
    external override fun nativeVoiceText(): String?
    external override fun nativeVoicePcm(): FloatArray?
    external override fun nativeVoiceTranscribe(pcm: FloatArray, language: String?, sink: LlamaCppTextSink?): String?
    external override fun nativeVoiceSampleRate(): Int
    external override fun nativeVoiceContextUse(): IntArray?
    external override fun nativeVoiceClose()
    external override fun nativeLiveAsrSupported(): Boolean
    external override fun nativeLiveAsrStart(): Int
    external override fun nativeLiveAsrPush(pcm: FloatArray, sink: LlamaCppTextSink?): Int
    external override fun nativeLiveAsrFinish(sink: LlamaCppTextSink?): Int
    external override fun nativeLiveAsrCancel()
}

/**
 * Flash streaming for MoE GGUF models (BigMoeOnEdge's engine on the same llama.cpp, llama_stream_jni.cpp). The routed
 * experts stay in the file and are read from storage as tokens need them, into a cache sized from the free RAM (at most
 * 30% of the device's RAM), so a model larger than the phone's memory runs. Decode on the CPU; with the GPU selected
 * (Vulkan), the prompt is read on it.
 */
internal object LlamaCppStreamNative : LlamaCppRuntime {
    init { System.loadLibrary("llmhub_llama_stream") }

    private external fun nativeInitStream(libraryDir: String, htpDir: String?): Int
    override fun nativeInit(libraryDir: String, htpDir: String?): Int {
        // Registers the CPU backend variant in the ggml both runtimes share.
        val result = LlamaCppNative.nativeInit(libraryDir, null)
        return if (result == 0) nativeInitStream(libraryDir, null) else result
    }
    external override fun nativeLoadModel(modelPath: String, mmprojPath: String?, contextSize: Int, threadCount: Int, deviceName: String?, gpuLayers: Int, flashAttention: Int): Int
    external override fun nativeSupportsVision(): Boolean
    external override fun nativeMediaMarker(): String
    external override fun nativeFormatChat(roles: Array<String>, contents: Array<String>): String?
    external override fun nativeStartCompletion(formattedPrompt: String, imagePaths: Array<String>, maxTokens: Int, temperature: Float, topK: Int, topP: Float, grammar: String?): Int
    external override fun nativeNextToken(): String?
    external override fun nativeStop()
    external override fun nativeReset()
    external override fun nativeUnload()
    external override fun nativeDecodeSpeed(): Double
    external override fun nativeModelEpoch(): Int
}

/**
 * Flash streaming on the official Snapdragon release libraries: the prompt is read on the Hexagon NPU ("HTP0"), decode
 * stays on the CPU. Same JNI as [LlamaCppStreamNative] (llama_stream_jni.cpp built with LLMHUB_SNAPDRAGON).
 */
internal object LlamaCppStreamSnapdragonNative : LlamaCppRuntime {
    init { System.loadLibrary("llmhub_llama_stream_snapdragon") }

    private external fun nativeInitStream(libraryDir: String, htpDir: String?): Int
    override fun nativeInit(libraryDir: String, htpDir: String?): Int = nativeInitStream(libraryDir, htpDir)
    external override fun nativeLoadModel(modelPath: String, mmprojPath: String?, contextSize: Int, threadCount: Int, deviceName: String?, gpuLayers: Int, flashAttention: Int): Int
    external override fun nativeSupportsVision(): Boolean
    external override fun nativeMediaMarker(): String
    external override fun nativeFormatChat(roles: Array<String>, contents: Array<String>): String?
    external override fun nativeStartCompletion(formattedPrompt: String, imagePaths: Array<String>, maxTokens: Int, temperature: Float, topK: Int, topP: Float, grammar: String?): Int
    external override fun nativeNextToken(): String?
    external override fun nativeStop()
    external override fun nativeReset()
    external override fun nativeUnload()
    external override fun nativeDecodeSpeed(): Double
    external override fun nativeModelEpoch(): Int
}

/** GGUF text/vision inference with shared chat, search, and RAG behavior across devices. */
private enum class LlamaHarmonyState { BEFORE_HEADER, IN_ANALYSIS, IN_TRANSITION, IN_FINAL }
private enum class LlamaMuseState { BEFORE_HEADER, IN_REASONING, IN_TRANSITION, IN_FINAL }
private enum class LlamaGemma4State { BEFORE_CHANNEL, IN_THOUGHT, IN_ANSWER }

/** Where an LFM3 speech projector (vision encoder, audio encoder, voice decoder) runs: Live Camera's Audio Backend. */
enum class SpeechProjectorBackend { CPU, GPU, NPU }

class LlamaCppInferenceService(private val context: Context) : InferenceService {
    /** The speech projector's device for the next load only (Live Camera sets it); every other load keeps the CPU. */
    @Volatile var nextSpeechProjectorBackend: SpeechProjectorBackend = SpeechProjectorBackend.CPU
    /** The Audio Backend the loaded speech model was loaded with; null when none is loaded. */
    @Volatile var loadedSpeechProjectorBackend: SpeechProjectorBackend? = null
        private set
    companion object {
        private const val TAG = "LlamaCppFallback"
        private const val DEFAULT_MAX_TOKENS = 1024
        /** nativeStartCompletion result when a stop arrived during prompt evaluation (llama_cpp_jni.cpp). */
        private const val STOPPED_DURING_PROMPT = 11
        private const val MAX_IMAGE_DIMENSION = 300
        private const val SYSTEM_PLACEHOLDER = "{{SYSTEM}}"
        private const val USER_PLACEHOLDER = "{{USER}}"
        private const val ASSISTANT_PLACEHOLDER = "{{ASSISTANT}}"
        private const val FLASH_STREAMING = "FlashStreaming"
        private const val FLASH_STREAMING_NPU = "FlashStreamingNpu"
        private const val FLASH_STREAMING_VULKAN = "FlashStreamingVulkan"

        /** The accelerator a flash-streaming attempt uses, by the device name llama.cpp registers. */
        private fun flashStreamingDevice(attempt: String?): String? = when (attempt) {
            FLASH_STREAMING_NPU -> "HTP0"
            FLASH_STREAMING_VULKAN -> "Vulkan0"
            else -> null
        }
        private const val GEMMA4_CHANNEL_OPEN = "<|channel>"
        private const val GEMMA4_CHANNEL_CLOSE = "<channel|>"
        private const val GEMMA4_THOUGHT_LABEL = "thought\n"
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    private val dispatcher = Dispatchers.IO.limitedParallelism(1)
    private val webSearchService = DuckDuckGoSearchService()

    private var nativeInitialized = false
    private var runtime: LlamaCppRuntime = LlamaCppNative
    private var loadedBackend: LlmBackend? = null
    private var loadedDeviceId: String? = null
    private var loadedRuntimeName: String? = null
    private var overrideGpuLayers: Int? = null

    /** llama.cpp flash attention: -1 lets llama.cpp decide, 0 disables it, 1 enables it. */
    internal var flashAttention = -1
    private var currentModel: LLMModel? = null
    // Native epoch of this service's load. Chat and Agent each own a service but share the one model
    // slot of a native library, so another service's load silently replaces this one's model.
    private var loadedEpoch = -1

    private fun ownsNativeModel(): Boolean =
        nativeInitialized && currentModel != null && runtime.nativeModelEpoch() == loadedEpoch
    private var contextSize = 4096
    @Volatile private var lastDecodeSpeed: Double? = null
    @Volatile private var lastGeneratedTokens: Int? = null
    private var visionDisabled = true
    private var audioDisabled = true
    private val chatSessions = mutableMapOf<String, MutableList<VlmPromptTurn>>()
    private val sentinelThink = "\u200B\u200BTHINK\u200B\u200B"
    private val sentinelEndThink = "\u200B\u200BENDTHINK\u200B\u200B"
    private val harmonyBuffer = StringBuilder()
    private var harmonyState = LlamaHarmonyState.BEFORE_HEADER
    private val museBuffer = StringBuilder()
    private var museState = LlamaMuseState.BEFORE_HEADER
    private val gemma4Buffer = StringBuilder()
    private var gemma4State = LlamaGemma4State.BEFORE_CHANNEL
    private var gemma4ThinkingEnabled = true
    private var gemma4ThinkingOpened = false
    private val inklingParser = InklingOutputParser(sentinelThink, sentinelEndThink)
    /** The model's thinking level (ThinkingLevels), read before each prompt is built. */
    private var thinkingEffort = com.llmhub.llmhub.data.INKLING_DEFAULT_EFFORT
    private var sentInitialThinkingSentinel = false

    private var overrideMaxTokens: Int? = null
    private var overrideContextWindow: Int? = null
    private var overrideTopK: Int? = null
    @Volatile private var outputGrammar: String? = null
    private var overrideTopP: Float? = null
    private var overrideTemperature: Float? = null
    private var overrideEnableThinking: Boolean? = null

    private fun prepareHtpLibraries(): String = LlamaHtpLibraries.prepare(context)

    override suspend fun loadModel(
        model: LLMModel,
        preferredBackend: LlmBackend?,
        deviceId: String?,
    ): Boolean = loadModel(model, preferredBackend, false, false, deviceId)

    override suspend fun loadModel(
        model: LLMModel,
        preferredBackend: LlmBackend?,
        disableVision: Boolean,
        disableAudio: Boolean,
        deviceId: String?,
    ): Boolean = withContext(dispatcher) {
        val projectorChoice = nextSpeechProjectorBackend
        nextSpeechProjectorBackend = SpeechProjectorBackend.CPU
        try {
            val useVulkan = ThemePreferences(context).ggufUseVulkan.first()
            // Inkling 2 has no NPU path: its prompt graph on the Hexagon NPU outgrows a 12 GB phone, and with that cut
            // down the NPU computes it wrong. A choice saved before the option was hidden loads like the GPU one.
            val wantsNpu = !deviceId.isNullOrBlank() && !model.isInkling2() &&
                (deviceId.startsWith("dev", true) || deviceId.startsWith("htp", true))
            val accelerator = when {
                preferredBackend != LlmBackend.GPU -> null
                !wantsNpu && useVulkan -> "Vulkan0"
                // No GPU runtime: the OpenCL build is for Snapdragon, Vulkan needs a 1.2 driver and hangs on the
                // PowerVR GPUs of Tensor G5 and later.
                !wantsNpu && !DeviceInfo.isSnapdragon() && DeviceInfo.isLlamaCppVulkanBlocked() -> null
                !LlamaCppNative.nativeHasIlrcpc() -> {
                    // The packaged Snapdragon libggml-cpu.so uses STLUR during prompt decode.
                    // Loading on GPU/NPU may succeed without ILRCPC, then SIGILL on generation.
                    Log.w(TAG, "Snapdragon runtime requires ILRCPC; loading GGUF on CPU instead")
                    null
                }
                wantsNpu -> "HTP0"
                else -> "GPUOpenCL"
            }
            if (nativeInitialized) runtime.nativeUnload()
            CrashNotice.setGgufLayersOnAccelerator(context, false)
            currentModel = null
            loadedBackend = null
            loadedDeviceId = null
            loadedSpeechProjectorBackend = null
            loadedRuntimeName = null

            val modelFile = resolveModelFile(model)
            if (!modelFile.isFile || !modelFile.canRead()) {
                Log.e(TAG, "GGUF file is missing or unreadable: ${modelFile.absolutePath}")
                return@withContext false
            }

            val modelContextLimit = model.effectiveContextWindow(context)
            contextSize = (overrideContextWindow?.takeIf { it > 0 }
                ?: overrideMaxTokens?.takeIf { it > 0 }
                ?: modelContextLimit)
                .coerceIn(512, modelContextLimit.coerceAtLeast(512))
            val threads = (Runtime.getRuntime().availableProcessors() - 2).coerceIn(2, 8)
            val modelDir = modelFile.parentFile ?: File(context.filesDir, "models")
            // An LFM3 speech model needs its projector to hear and speak (audio encoder, speech decoder).
            val wantsSpeech = model.isLfm3Speech() && !disableAudio
            val mmprojFile = if ((model.supportsVision && !disableVision) || wantsSpeech) {
                findMmprojFile(modelDir, modelFile, model)
            } else {
                null
            }
            if (model.supportsVision && !disableVision && mmprojFile == null) {
                Log.w(TAG, "Vision projector not found for '${model.name}'; loading text-only")
            }
            // MoE models stream their experts from storage unless the user turned it off for this model.
            val flashStreaming = GgufLayerLimits.isMoe(context, model) &&
                (ModelPreferences.active(context).getModelConfig(model.name)?.flashStreaming ?: true)
            // The speech projector's own device (Live Camera's Audio Backend). It must be in the runtime the text model
            // loads in: the GPU is the text model's GPU runtime (Vulkan, else OpenCL on Snapdragon), the NPU is HTP0.
            val snapdragonRuntime = DeviceInfo.isSnapdragon() && LlamaCppNative.nativeHasIlrcpc()
            val projectorAccelerator: String? = if (!wantsSpeech || mmprojFile == null || flashStreaming) null else when (projectorChoice) {
                SpeechProjectorBackend.CPU -> null
                SpeechProjectorBackend.NPU -> when {
                    accelerator == "Vulkan0" -> {
                        Log.w(TAG, "Audio on the NPU needs the Snapdragon runtime; the model is on Vulkan, so audio runs on the CPU")
                        null
                    }
                    snapdragonRuntime -> "HTP0"
                    else -> null
                }
                SpeechProjectorBackend.GPU -> when (accelerator) {
                    "Vulkan0" -> "Vulkan0"
                    "HTP0", "GPUOpenCL" -> "GPUOpenCL"
                    // The text model on the CPU: the GPU runtime the GPU backend would use.
                    else -> when {
                        snapdragonRuntime && !useVulkan -> "GPUOpenCL"
                        useVulkan || !DeviceInfo.isLlamaCppVulkanBlocked() -> "Vulkan0"
                        else -> null
                    }
                }
            }
            // The runtime of the accelerated attempt: the text model's accelerator, or the projector's when the text
            // model is on the CPU.
            val runtimeAccelerator = accelerator ?: projectorAccelerator
            // Retry only accelerator load failures, using the same model and settings on CPU.
            val attempts: List<String?> = when {
                // GPU or NPU selected: the prompt on it, decode on the CPU (no layers setting), retried with CPU
                // streaming if the device cannot open, like any accelerator load. Adreno OpenCL cannot take the
                // prompt: its split Q4_0 layout cannot hold one streamed expert at a time, so it streams on the CPU.
                flashStreaming && accelerator == "HTP0" -> listOf(FLASH_STREAMING_NPU, FLASH_STREAMING)
                flashStreaming && accelerator == "Vulkan0" -> listOf(FLASH_STREAMING_VULKAN, FLASH_STREAMING)
                flashStreaming -> listOf(FLASH_STREAMING)
                runtimeAccelerator == null -> listOf(null)
                else -> listOf(runtimeAccelerator, null)
            }
            for (attemptAccelerator in attempts) {
                currentCoroutineContext().ensureActive()
                val attemptName = when (attemptAccelerator) {
                    null -> "CPU"
                    FLASH_STREAMING -> "CPU flash streaming"
                    FLASH_STREAMING_NPU -> "NPU flash streaming"
                    FLASH_STREAMING_VULKAN -> "Vulkan flash streaming"
                    else -> attemptAccelerator
                }
                val onCpu = attemptAccelerator == null || attemptAccelerator == FLASH_STREAMING
                // The text model on the CPU: the CPU runtime, or an accelerator runtime opened for the projector only.
                val llmOnCpu = onCpu || accelerator == null
                var attemptInitialized = false
                try {
                    runtime = when (attemptAccelerator) {
                        null -> LlamaCppNative
                        FLASH_STREAMING -> LlamaCppStreamNative
                        FLASH_STREAMING_NPU -> LlamaCppStreamSnapdragonNative
                        FLASH_STREAMING_VULKAN -> LlamaCppStreamNative
                        "Vulkan0" -> LlamaCppVulkanNative
                        else -> LlamaCppSnapdragonNative
                    }
                    nativeInitialized = false
                    val htpDir = if (attemptAccelerator == "HTP0" || attemptAccelerator == "GPUOpenCL" ||
                        attemptAccelerator == FLASH_STREAMING_NPU) prepareHtpLibraries() else null
                    // The streaming runtime shares the source build's ggml: the Vulkan runtime's init registers the CPU
                    // variant and the Vulkan backend in it.
                    if (attemptAccelerator == FLASH_STREAMING_VULKAN) {
                        check(LlamaCppVulkanNative.nativeInit(context.applicationInfo.nativeLibraryDir, null) == 0) {
                            "Vulkan initialization failed on $attemptName"
                        }
                    }
                    check(runtime.nativeInit(context.applicationInfo.nativeLibraryDir, htpDir) == 0) {
                        "llama.cpp initialization failed on $attemptName"
                    }
                    nativeInitialized = true
                    attemptInitialized = true
                    val projectorDevice = if (onCpu) null else projectorAccelerator
                    // A normal NPU load of a model (with its projector and this context's cache) over the NPU budget puts at most
                    // the layers that fit the NPU's budget there, whatever the saved count (flash streaming loads no layers).
                    val requestedLayers = overrideGpuLayers ?: 999
                    val gpuLayers = if (attemptAccelerator == "HTP0") {
                        val total = GgufLayerLimits.forModel(context, model)
                        if (total == null) requestedLayers
                        else minOf(requestedLayers, GgufLayerLimits.npuLoadSize(context, modelFile, mmprojFile).layerCap(total, contextSize))
                    } else requestedLayers
                    Log.i(
                        TAG,
                        "Loading '${model.name}' with llama.cpp $attemptName: context=$contextSize " +
                            "threads=$threads layers=${if (llmOnCpu) 0 else gpuLayers} " +
                            "mmproj=${mmprojFile?.name ?: "none"}" +
                            if (wantsSpeech) " audio=${projectorDevice ?: "CPU"}" else "",
                    )
                    runtime.nativeSetSpeechProjectorDevice(projectorDevice)
                    val result = runtime.nativeLoadModel(
                        modelFile.absolutePath,
                        mmprojFile?.absolutePath,
                        contextSize,
                        threads,
                        when {
                            llmOnCpu -> null
                            else -> flashStreamingDevice(attemptAccelerator) ?: attemptAccelerator
                        },
                        // Flash streaming: 0 layers, the prompt on the accelerator and decode on the CPU.
                        if (llmOnCpu || flashStreamingDevice(attemptAccelerator) != null) 0 else gpuLayers,
                        flashAttention,
                    )
                    check(result == 0) { "llama.cpp model load failed on $attemptName with code $result" }

                    currentModel = model
                    loadedEpoch = runtime.nativeModelEpoch()
                    loadedBackend = if (llmOnCpu) LlmBackend.CPU else LlmBackend.GPU
                    loadedDeviceId = if (llmOnCpu) null else deviceId
                    loadedSpeechProjectorBackend = if (wantsSpeech) projectorChoice else null
                    loadedRuntimeName = attemptName
                    // Layers on the GPU or NPU: if the app dies now, the crash hint suggests fewer GPU Layers.
                    CrashNotice.setGgufLayersOnAccelerator(
                        context,
                        !llmOnCpu && flashStreamingDevice(attemptAccelerator) == null && (overrideGpuLayers ?: 999) > 0,
                    )
                    chatSessions.clear()
                    visionDisabled = disableVision || !model.supportsVision || !runtime.nativeSupportsVision()
                    // Only an LFM3 speech model with its projector hears audio (through a voice session).
                    audioDisabled = !(wantsSpeech && runtime.nativeSupportsSpeech())
                    lastDecodeSpeed = null
                    lastGeneratedTokens = null
                    Log.i(TAG, "Loaded '${model.name}' using llama.cpp $attemptName")
                    return@withContext true
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (fatal: VirtualMachineError) {
                    throw fatal
                } catch (error: Throwable) {
                    Log.e(TAG, "llama.cpp failed to load '${model.name}' on $attemptName", error)
                    if (attemptInitialized) {
                        try {
                            runtime.nativeUnload()
                        } catch (cleanupError: Throwable) {
                            Log.e(TAG, "Failed to clean up $attemptName load", cleanupError)
                        }
                    }
                    nativeInitialized = false
                    if (!onCpu) Log.w(TAG, "Retrying '${model.name}' on CPU")
                }
            }
            false
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (fatal: VirtualMachineError) {
            throw fatal
        } catch (error: Throwable) {
            Log.e(TAG, "llama.cpp failed to load '${model.name}'", error)
            currentModel = null
            loadedBackend = null
            loadedDeviceId = null
            loadedSpeechProjectorBackend = null
            loadedRuntimeName = null
            false
        }
    }

    /**
     * Stops a reply still running on this service's model before anything else happens. Generation
     * holds [dispatcher] until it returns, so a stop queued behind it (inside nativeUnload/nativeReset)
     * only landed after the whole reply: leaving or switching chats waited on it (ANRs in 4.6.7/4.6.8).
     * Sent from an IO thread: the plain runtime's stop is a lock-free flag, the streaming runtime's
     * joins its worker. Only for our own model, so another service's reply on the shared slot runs on.
     */
    private suspend fun stopRunningGeneration() {
        if (ownsNativeModel()) withContext(Dispatchers.IO) { runtime.nativeStop() }
    }

    override suspend fun unloadModel() {
        stopRunningGeneration()
        withContext(dispatcher) { unloadOnDispatcher() }
    }

    private fun unloadOnDispatcher() {
        // Never free a model another service loaded into the shared native slot.
        if (ownsNativeModel()) runtime.nativeUnload()
        CrashNotice.setGgufLayersOnAccelerator(context, false)
        currentModel = null
        loadedBackend = null
        loadedDeviceId = null
        loadedSpeechProjectorBackend = null
        loadedRuntimeName = null
        lastDecodeSpeed = null
        lastGeneratedTokens = null
        chatSessions.clear()
    }

    override suspend fun generateResponse(prompt: String, model: LLMModel): String {
        val output = StringBuilder()
        generateResponseStream(prompt, model).collect { output.append(it) }
        return output.toString()
    }

    override suspend fun generateResponseStream(prompt: String, model: LLMModel): Flow<String> =
        generateInternal(prompt, model, webSearchEnabled = false, chatId = "")

    override suspend fun generateResponseStreamWithSession(
        prompt: String,
        model: LLMModel,
        chatId: String,
        images: List<Bitmap>,
        audioData: ByteArray?,
        webSearchEnabled: Boolean,
        imagePaths: List<String>,
    ): Flow<String> {
        // LFM3 Audio / Omni hear audio through their projector (audio encoder); other GGUF models take text and images.
        if (audioData != null && (!model.isLfm3Speech() || audioDisabled)) {
            return flow {
                throw UnsupportedOperationException(
                    "The llama.cpp CPU fallback does not currently support audio input",
                )
            }
        }
        if ((images.isNotEmpty() || imagePaths.isNotEmpty()) &&
            (!model.supportsVision || visionDisabled)
        ) {
            return flow {
                throw UnsupportedOperationException(
                    "Vision is unavailable because this model's multimodal projector is not loaded",
                )
            }
        }
        return flow {
            val generatedFiles = mutableListOf<File>()
            try {
                val allImagePaths = imagePaths.toMutableList()
                images.forEachIndexed { index, bitmap ->
                    val scaled = if (
                        bitmap.width > MAX_IMAGE_DIMENSION || bitmap.height > MAX_IMAGE_DIMENSION
                    ) {
                        val scale = MAX_IMAGE_DIMENSION.toFloat() / maxOf(bitmap.width, bitmap.height)
                        Bitmap.createScaledBitmap(
                            bitmap,
                            (bitmap.width * scale).toInt().coerceAtLeast(1),
                            (bitmap.height * scale).toInt().coerceAtLeast(1),
                            true,
                        )
                    } else {
                        bitmap
                    }
                    val file = File(
                        context.cacheDir,
                        "llamacpp_vlm_${System.currentTimeMillis()}_$index.jpg",
                    )
                    file.outputStream().use { scaled.compress(Bitmap.CompressFormat.JPEG, 70, it) }
                    if (scaled !== bitmap) scaled.recycle()
                    generatedFiles += file
                    allImagePaths += file.absolutePath
                }
                if (audioData != null) {
                    // The recording goes in after the images, as LFM3 Omni's "spoken question about an image"; mtmd
                    // reads the WAV file and resamples it to the encoder's 16 kHz.
                    val file = File(context.cacheDir, "llamacpp_audio_${System.currentTimeMillis()}.wav")
                    file.writeBytes(audioData)
                    generatedFiles += file
                    allImagePaths += file.absolutePath
                }
                generateInternal(prompt, model, webSearchEnabled, chatId, allImagePaths)
                    .collect { emit(it) }
            } finally {
                generatedFiles.forEach { it.delete() }
            }
        }.flowOn(dispatcher)
    }

    private fun generateInternal(
        prompt: String,
        model: LLMModel,
        webSearchEnabled: Boolean,
        chatId: String,
        imagePaths: List<String> = emptyList(),
    ): Flow<String> = flow {
        check(currentModel?.name == model.name && ownsNativeModel()) { "Model not loaded in llama.cpp CPU fallback" }

        var effectivePrompt = prompt
        if (webSearchEnabled) {
            val userText = extractUserTextForSearch(prompt)
            Log.d(TAG, "Web search detected for chat $chatId. Current message: '$userText'")
            emit(context.getString(R.string.web_searching))
            try {
                val query = SearchIntentDetector.extractSearchQuery(userText)
                Log.d(TAG, "Extracted search query: '$query'")
                val results = webSearchService.search(query, maxResults = 5)
                WebSearchCitationStore.put(chatId, results)
                if (results.isNotEmpty()) {
                    Log.d(TAG, "Found ${results.size} search results")
                    emit(context.getString(R.string.web_search_found_results, results.size))
                    val sources = results.joinToString("\n\n") {
                        "SOURCE: ${it.source}\nTITLE: ${it.title}\nURL: ${it.url}\nCONTENT: ${it.snippet}\n---"
                    }
                    effectivePrompt = """
                        CURRENT WEB SEARCH RESULTS:
                        $sources

                        Based on the above current web search results, please answer the user's question: "$userText"

                        IMPORTANT INSTRUCTIONS:
                        - Use ONLY the information from the web search results above
                        - If the search results contain the answer, provide a clear and specific response
                        - If the search results don't contain enough information, say so clearly
                        - For dates and events, be specific based on what you find in the results
                        - Do not make up information not found in the search results
                        - Cite factual claims with the provided source URLs when possible

                        Answer the question directly and clearly:
                    """.trimIndent()
                    Log.d(TAG, "Enhanced prompt created with ${results.size} search results")
                } else {
                    Log.w(TAG, "No search results found for query: '$query'")
                    emit(context.getString(R.string.web_search_no_results) + "\n\n")
                }
            } catch (error: Exception) {
                Log.e(TAG, "Web search failed for chat $chatId", error)
                emit(context.getString(R.string.web_search_failed, error.message ?: "Unknown error") + "\n\n")
            }
        }

        val sessionPrompt = mergePromptIntoChatSession(chatId, effectivePrompt)
        val promptWithMedia = if (imagePaths.isNotEmpty()) {
            // LFM3's and Mistral 5 Nano's templates put each image span directly before the text it belongs to.
            injectMediaMarkersIntoLatestUser(sessionPrompt, imagePaths.size, if (isLfm3Model(model) || model.isMistral5Nano()) "" else "\n")
        } else {
            sessionPrompt
        }
        // LFM3 Omni is a non-reasoning model: its template always opens the answer with an empty think block.
        val thinkingEnabled = if (model.isLfm3Omni()) false else overrideEnableThinking ?: true
        com.llmhub.llmhub.data.ThinkingLevels.forModel(model)?.let { levels ->
            thinkingEffort = levels.resolve(ModelPreferences.active(context).getModelConfig(model.name)?.thinkingEffort)
        }
        val formattedPrompt = formatPromptLikeGeniex(promptWithMedia, model, thinkingEnabled)
        resetTextOutputBehavior(model, thinkingEnabled)

        // Pass the configuration-sheet value through unchanged. Native llama.cpp tokenizes the
        // completed prompt and caps generation only to the context space that actually remains.
        val maxTokens = overrideMaxTokens ?: DEFAULT_MAX_TOKENS
        val temperature = overrideTemperature ?: 0.7f
        val topK = overrideTopK ?: 40
        val topP = overrideTopP ?: 0.9f
        Log.d(
            TAG,
            "Generation config: maxTokens=$maxTokens context=$contextSize " +
                "temperature=$temperature topK=$topK topP=$topP",
        )
        lastDecodeSpeed = null
        lastGeneratedTokens = null
        val startResult = runtime.nativeStartCompletion(
            formattedPrompt,
            imagePaths.toTypedArray(),
            maxTokens,
            temperature,
            topK,
            topP,
            outputGrammar,
        )
        if (startResult == STOPPED_DURING_PROMPT) {
            // Stopped while reading the prompt (Stop, chat switch, leaving the feature): no reply, no error.
            Log.i(TAG, "Generation stopped during prompt evaluation")
            return@flow
        }
        check(startResult == 0) { "llama.cpp prompt evaluation failed with code $startResult" }

        try {
            val assistantResponse = StringBuilder()
            // Each non-null nativeNextToken() is one decoded token (an empty string is a token whose
            // UTF-8 is still incomplete). Timed from the end of prompt reading, like llama.cpp's own
            // eval timing, and updated per token so a stopped reply keeps real numbers.
            val decodeStartNanos = System.nanoTime()
            var decodedTokens = 0
            while (true) {
                val token = runtime.nativeNextToken() ?: break
                decodedTokens++
                val elapsedNanos = System.nanoTime() - decodeStartNanos
                lastGeneratedTokens = decodedTokens
                if (elapsedNanos > 0) lastDecodeSpeed = decodedTokens * 1_000_000_000.0 / elapsedNanos
                if (token.isNotEmpty()) {
                    filterTextOutputToken(token, model, thinkingEnabled)
                        .forEach {
                            assistantResponse.append(it)
                            emit(it)
                        }
                }
            }
            finishTextOutput(model).forEach {
                assistantResponse.append(it)
                emit(it)
            }
            rememberAssistantResponse(chatId, assistantResponse.toString())
            Log.i(
                TAG,
                "llama.cpp ${loadedRuntimeName ?: "unknown"} generation completed: $decodedTokens tokens at " +
                    "${lastDecodeSpeed ?: 0.0} tok/s (native ${runtime.nativeDecodeSpeed()} tok/s)",
            )
        } catch (cancelled: CancellationException) {
            runtime.nativeStop()
            throw cancelled
        } finally {
            runtime.nativeStop()
        }
    }.flowOn(dispatcher)

    override suspend fun resetChatSession(chatId: String) {
        stopRunningGeneration()
        withContext(dispatcher) {
            if (nativeInitialized) runtime.nativeReset()
            chatSessions.remove(chatId)
        }
    }

    override suspend fun onCleared() {
        unloadModel()
    }

    // Null once another service replaced the native model, so callers load theirs again.
    override fun getCurrentlyLoadedModel(): LLMModel? = currentModel?.takeIf { ownsNativeModel() }
    override fun getCurrentlyLoadedBackend(): LlmBackend? = loadedBackend
    fun getCurrentlyLoadedDeviceId(): String? = loadedDeviceId
    internal fun isFlashStreamingLoaded(): Boolean =
        currentModel != null && (runtime === LlamaCppStreamNative || runtime === LlamaCppStreamSnapdragonNative)
    /** The loaded runtime's name, e.g. "OpenCL flash streaming"; null when nothing is loaded. */
    internal fun activeRuntimeName(): String? = if (currentModel != null) loadedRuntimeName else null
    override fun getMemoryWarningForImages(images: List<Bitmap>): String? = null
    override fun wasSessionRecentlyReset(chatId: String): Boolean = false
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
        overrideTopP = topP
        overrideTemperature = temperature
        overrideGpuLayers = nGpuLayers
        overrideEnableThinking = enableThinking
        overrideContextWindow = contextWindow
    }
    override fun setOutputGrammar(grammar: String?) {
        outputGrammar = grammar
    }
    override fun isVisionCurrentlyDisabled(): Boolean = visionDisabled
    override fun isAudioCurrentlyDisabled(): Boolean = audioDisabled
    override fun isGpuBackendEnabled(): Boolean = loadedBackend == LlmBackend.GPU
    override fun isNpuBackendEnabled(): Boolean =
        loadedBackend == LlmBackend.GPU && !loadedDeviceId.isNullOrBlank()
    override fun getLastDecodeSpeedTokPerSec(): Double? = lastDecodeSpeed

    override fun getLastGeneratedTokenCount(): Int? = lastGeneratedTokens
    override fun getLoadedContextSize(): Int = contextSize
    override fun getEffectiveMaxTokens(model: LLMModel): Int =
        overrideMaxTokens ?: DEFAULT_MAX_TOKENS

    /** Keep web-search extraction byte-for-byte equivalent to GeniexInferenceService. */
    private fun extractUserTextForSearch(prompt: String): String {
        val lines = prompt.trim().split('\n')
        for (i in lines.lastIndex downTo 0) {
            val line = lines[i].trim()
            if (line.startsWith("user:")) return line.removePrefix("user:").trim()
        }
        if (!prompt.contains("assistant:") && !prompt.contains("user:")) return prompt.trim()
        for (i in lines.lastIndex downTo 0) {
            val line = lines[i].trim()
            if (line.isNotEmpty() && !line.startsWith("assistant:")) return line
        }
        return prompt.trim()
    }

    /**
     * Maintain real chat state for callers that send only the newest turn. When ChatViewModel
     * supplies a complete/trimmed transcript, that transcript becomes the source of truth; when
     * it supplies one user turn, it is appended to the existing chatId session.
     */
    private fun mergePromptIntoChatSession(chatId: String, prompt: String): String {
        if (chatId.isBlank()) return prompt
        val incoming = parseVlmPromptTurns(prompt).toMutableList().apply {
            if (isEmpty() && prompt.isNotBlank()) add(VlmPromptTurn("user", prompt.trim()))
        }
        val session = chatSessions.getOrPut(chatId) { mutableListOf() }
        val containsTranscript = incoming.size > 1 || incoming.any { it.role != "user" }
        if (containsTranscript) {
            session.clear()
            session.addAll(incoming)
        } else {
            incoming.firstOrNull()?.let { currentUser ->
                if (session.lastOrNull()?.role == "user") {
                    session[session.lastIndex] = currentUser
                } else {
                    session += currentUser
                }
            }
        }
        return buildString {
            session.forEach { turn ->
                append(turn.role).append(": ").append(turn.text).append("\n\n")
            }
            append("assistant:")
        }
    }

    /** Put mtmd media markers inside the newest user turn before applying the model chat template. */
    private fun injectMediaMarkersIntoLatestUser(prompt: String, imageCount: Int, separator: String = "\n"): String {
        if (imageCount <= 0) return prompt
        val userMarker = "user: "
        val lastUser = prompt.lastIndexOf(userMarker)
        check(lastUser >= 0) { "Cannot attach an image because the prompt has no user turn" }
        val insertAt = lastUser + userMarker.length
        val mediaMarkers = buildString {
            repeat(imageCount) { append(runtime.nativeMediaMarker()) }
            append(separator)
        }
        return prompt.substring(0, insertAt) + mediaMarkers + prompt.substring(insertAt)
    }

    private fun rememberAssistantResponse(chatId: String, response: String) {
        if (chatId.isBlank() || response.isBlank()) return
        val session = chatSessions.getOrPut(chatId) { mutableListOf() }
        if (session.lastOrNull()?.role == "assistant") {
            session[session.lastIndex] = VlmPromptTurn("assistant", response)
        } else {
            session += VlmPromptTurn("assistant", response)
        }
    }

    private fun resetTextOutputBehavior(model: LLMModel, thinkingEnabled: Boolean) {
        val harmony = isHarmonyModel(model)
        val muse = isMuseModel(model)
        sentInitialThinkingSentinel = false
        harmonyBuffer.clear()
        harmonyState = if (!thinkingEnabled && harmony) LlamaHarmonyState.IN_FINAL else LlamaHarmonyState.BEFORE_HEADER
        museBuffer.clear()
        museState = if (!thinkingEnabled && muse) LlamaMuseState.IN_FINAL else LlamaMuseState.BEFORE_HEADER
        gemma4Buffer.clear()
        gemma4State = LlamaGemma4State.BEFORE_CHANNEL
        gemma4ThinkingEnabled = thinkingEnabled
        gemma4ThinkingOpened = false
        inklingParser.reset(thinkingEnabled)
    }

    private fun filterTextOutputToken(
        text: String,
        model: LLMModel,
        thinkingEnabled: Boolean,
    ): List<String> {
        val output = mutableListOf<String>()
        val isGranite42 = isGranite42Model(model)
        val thinking = (((model.name.contains("Thinking", true) ||
            model.name.contains("Reasoning", true) ||
            model.name.contains("LFM2.5-8B-A1B", true) ||
            model.name.contains("LFM2.5-24B-A2B", true) ||
            model.name.contains("LFM-2.5 2.6B", true)) && !model.name.contains("muse", true)) ||
            ((isGranite42 || isLfm3Model(model)) && thinkingEnabled))
        when {
            model.isGemma4GgufThinking() -> emitGemma4(text, output::add)
            model.isInkling2() -> inklingParser.accept(text, output::add)
            // [THINK] and [/THINK] are single tokens, so they never arrive in pieces.
            model.isMistral5Nano() -> output += text.replace(Mistral5Format.THINK, sentinelThink).replace(Mistral5Format.END_THINK, sentinelEndThink)
            isMuseModel(model) -> emitMuse(text, thinkingEnabled, output::add)
            isHarmonyModel(model) -> emitHarmony(text, output::add)
            thinking -> {
                var token = text
                if (!sentInitialThinkingSentinel && !token.contains("<think>")) {
                    sentInitialThinkingSentinel = true
                    token = sentinelThink + token
                }
                if (token.contains("<think>")) {
                    sentInitialThinkingSentinel = true
                    token = token.replace("<think>", sentinelThink)
                }
                if (token.contains("</think>")) token = token.replace("</think>", sentinelEndThink)
                if (token.contains("<|im_end|>")) token = token.replace("<|im_end|>", "")
                output += token
            }
            else -> {
                var token = text
                if (isGranite42 && token.contains("<|im_end|>")) {
                    token = token.replace("<|im_end|>", "")
                }
                output += token
            }
        }
        return output
    }

    private fun finishTextOutput(model: LLMModel): List<String> {
        val output = mutableListOf<String>()
        sentInitialThinkingSentinel = false
        if (model.isInkling2()) inklingParser.finish(output::add)
        if (model.isGemma4GgufThinking()) {
            val remaining = gemma4Buffer.toString()
            when (gemma4State) {
                LlamaGemma4State.IN_THOUGHT -> {
                    if (gemma4ThinkingEnabled) sendGemma4Thought(remaining, output::add)
                    if (gemma4ThinkingOpened) output += sentinelEndThink
                }
                // A reply that stopped inside "<|channel>thought" never reached its answer.
                LlamaGemma4State.BEFORE_CHANNEL -> if (!remaining.trimStart().startsWith(GEMMA4_CHANNEL_OPEN)) {
                    if (remaining.isNotEmpty()) output += remaining
                }
                LlamaGemma4State.IN_ANSWER -> if (remaining.isNotEmpty()) output += remaining
            }
            gemma4Buffer.clear()
            gemma4State = LlamaGemma4State.BEFORE_CHANNEL
            gemma4ThinkingOpened = false
        }
        if (isMuseModel(model)) {
            if (museState == LlamaMuseState.IN_REASONING) {
                var remaining = museBuffer.toString().replace("<|eot|>", "").replace("<|end_of_text|>", "")
                val userIndex = findMuseUserHeaderIndex(remaining)
                if (userIndex >= 0) remaining = remaining.substring(0, userIndex)
                if (remaining.isNotEmpty()) output += remaining
                output += sentinelEndThink
            } else if (museState == LlamaMuseState.IN_FINAL || museState == LlamaMuseState.IN_TRANSITION) {
                var remaining = museBuffer.toString().replace("<|eot|>", "").replace("<|end_of_text|>", "")
                stripLeadingMuseUserHeader(remaining)?.let { remaining = it }
                if (remaining.startsWith("<|message|>")) {
                    remaining = remaining.removePrefix("<|message|>").trimStart('\n', '\r', ' ')
                }
                if (remaining.isNotEmpty()) output += remaining
            }
            museBuffer.clear()
            museState = LlamaMuseState.BEFORE_HEADER
        }
        return output
    }

    /**
     * Gemma 4 writes its reasoning as "<|channel>thought\n...<channel|>" before the answer. Shown as the app's
     * thinking block when thinking is on; dropped when it is off (the prompt asks for no thinking then, but a
     * stray thought channel must still never reach the answer).
     */
    private fun emitGemma4(tokenText: String, send: (String) -> Unit) {
        gemma4Buffer.append(tokenText)
        when (gemma4State) {
            LlamaGemma4State.BEFORE_CHANNEL -> {
                val value = gemma4Buffer.toString()
                val leading = value.trimStart()
                val open = value.indexOf(GEMMA4_CHANNEL_OPEN)
                if (open >= 0) {
                    val afterOpen = value.substring(open + GEMMA4_CHANNEL_OPEN.length)
                    // Wait for the channel name ("thought\n"), which may arrive in later tokens.
                    if (afterOpen.length < GEMMA4_THOUGHT_LABEL.length && GEMMA4_THOUGHT_LABEL.startsWith(afterOpen)) return
                    val before = value.substring(0, open)
                    if (before.isNotBlank()) send(before)
                    gemma4Buffer.clear().append(afterOpen.removePrefix("thought").removePrefix("\n"))
                    gemma4State = LlamaGemma4State.IN_THOUGHT
                    emitGemma4("", send)
                } else if (leading.isEmpty() || GEMMA4_CHANNEL_OPEN.startsWith(leading)) {
                    return
                } else {
                    gemma4State = LlamaGemma4State.IN_ANSWER
                    emitGemma4("", send)
                }
            }
            LlamaGemma4State.IN_THOUGHT -> {
                val value = gemma4Buffer.toString()
                val close = value.indexOf(GEMMA4_CHANNEL_CLOSE)
                if (close >= 0) {
                    if (gemma4ThinkingEnabled) sendGemma4Thought(value.substring(0, close), send)
                    if (gemma4ThinkingOpened) send(sentinelEndThink)
                    gemma4Buffer.clear().append(value.substring(close + GEMMA4_CHANNEL_CLOSE.length).trimStart('\n', '\r', ' '))
                    gemma4State = LlamaGemma4State.IN_ANSWER
                    if (gemma4Buffer.isNotEmpty()) emitGemma4("", send)
                } else {
                    val safeLength = (value.length - GEMMA4_CHANNEL_CLOSE.length).coerceAtLeast(0)
                    if (safeLength > 0) {
                        if (gemma4ThinkingEnabled) sendGemma4Thought(value.substring(0, safeLength), send)
                        gemma4Buffer.delete(0, safeLength)
                    }
                }
            }
            LlamaGemma4State.IN_ANSWER -> if (gemma4Buffer.isNotEmpty()) {
                send(gemma4Buffer.toString().replace("<turn|>", ""))
                gemma4Buffer.clear()
            }
        }
    }

    /** Opens the thinking block on the first visible reasoning, so an empty thought channel shows nothing. */
    private fun sendGemma4Thought(text: String, send: (String) -> Unit) {
        if (!gemma4ThinkingOpened) {
            val visible = text.trimStart()
            if (visible.isEmpty()) return
            gemma4ThinkingOpened = true
            send(sentinelThink)
            send(visible)
        } else if (text.isNotEmpty()) {
            send(text)
        }
    }

    private fun emitHarmony(tokenText: String, send: (String) -> Unit) {
        harmonyBuffer.append(tokenText)
        val analysisHeader = "<|channel|>analysis<|message|>"
        val endTag = "<|end|>"
        val finalHeader = "<|start|>assistant<|channel|>final<|message|>"
        when (harmonyState) {
            LlamaHarmonyState.BEFORE_HEADER -> {
                val headerIndex = harmonyBuffer.indexOf(analysisHeader)
                if (headerIndex >= 0) {
                    val remainder = harmonyBuffer.substring(headerIndex + analysisHeader.length)
                    harmonyBuffer.clear().append(remainder)
                    harmonyState = LlamaHarmonyState.IN_ANALYSIS
                    send(sentinelThink)
                    if (harmonyBuffer.isNotEmpty()) emitHarmony("", send)
                }
            }
            LlamaHarmonyState.IN_ANALYSIS -> {
                val value = harmonyBuffer.toString()
                val endIndex = value.indexOf(endTag)
                if (endIndex >= 0) {
                    value.substring(0, endIndex).takeIf { it.isNotEmpty() }?.let(send)
                    send(sentinelEndThink)
                    harmonyBuffer.clear().append(value.substring(endIndex + endTag.length))
                    harmonyState = LlamaHarmonyState.IN_TRANSITION
                    if (harmonyBuffer.isNotEmpty()) emitHarmony("", send)
                } else {
                    val safeLength = (value.length - (endTag.length - 1)).coerceAtLeast(0)
                    if (safeLength > 0) {
                        send(value.substring(0, safeLength))
                        harmonyBuffer.delete(0, safeLength)
                    }
                }
            }
            LlamaHarmonyState.IN_TRANSITION -> {
                val value = harmonyBuffer.toString()
                val finalIndex = value.indexOf(finalHeader)
                if (finalIndex >= 0) {
                    harmonyBuffer.clear().append(value.substring(finalIndex + finalHeader.length))
                    harmonyState = LlamaHarmonyState.IN_FINAL
                    if (harmonyBuffer.isNotEmpty()) emitHarmony("", send)
                }
            }
            LlamaHarmonyState.IN_FINAL -> if (harmonyBuffer.isNotEmpty()) {
                send(harmonyBuffer.toString())
                harmonyBuffer.clear()
            }
        }
    }

    private fun emitMuse(tokenText: String, thinkingEnabled: Boolean, send: (String) -> Unit) {
        museBuffer.append(tokenText)
        when (museState) {
            LlamaMuseState.BEFORE_HEADER -> {
                val value = museBuffer.toString()
                if (!thinkingEnabled) {
                    val cleaned = stripLeadingMuseUserHeader(value)
                    if (cleaned != null) {
                        museBuffer.clear().append(cleaned)
                        museState = LlamaMuseState.IN_FINAL
                        if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    } else if (!isPotentialMuseHeaderPrefix(value)) {
                        museState = LlamaMuseState.IN_FINAL
                        if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    }
                    return
                }
                val self = stripLeadingMuseSelfHeader(value)
                if (self != null) {
                    museBuffer.clear().append(self)
                    museState = LlamaMuseState.IN_REASONING
                    send(sentinelThink)
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                val user = stripLeadingMuseUserHeader(value)
                if (user != null) {
                    museBuffer.clear().append(user)
                    museState = LlamaMuseState.IN_FINAL
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                if (isPotentialMuseHeaderPrefix(value)) return
                if (value.length >= 40) {
                    museState = LlamaMuseState.IN_REASONING
                    send(sentinelThink)
                    val safeLength = (museBuffer.length - 20).coerceAtLeast(0)
                    if (safeLength > 0) {
                        send(museBuffer.substring(0, safeLength))
                        museBuffer.delete(0, safeLength)
                    }
                }
            }
            LlamaMuseState.IN_REASONING -> {
                val value = museBuffer.toString()
                val eomIndex = value.indexOf("<|eom|>")
                if (eomIndex >= 0) {
                    value.substring(0, eomIndex).takeIf { it.isNotEmpty() }?.let(send)
                    send(sentinelEndThink)
                    museBuffer.clear().append(value.substring(eomIndex + "<|eom|>".length))
                    museState = LlamaMuseState.IN_TRANSITION
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                val userIndex = findMuseUserHeaderIndex(value)
                if (userIndex >= 0) {
                    value.substring(0, userIndex).takeIf { it.isNotEmpty() }?.let(send)
                    send(sentinelEndThink)
                    museBuffer.clear().append(value.substring(userIndex))
                    museState = LlamaMuseState.IN_TRANSITION
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                val eotIndex = value.indexOf("<|eot|>")
                if (eotIndex >= 0) {
                    value.substring(0, eotIndex).takeIf { it.isNotEmpty() }?.let(send)
                    send(sentinelEndThink)
                    museBuffer.clear()
                    museState = LlamaMuseState.IN_FINAL
                    return
                }
                val safeLength = (value.length - 45).coerceAtLeast(0)
                if (safeLength > 0) {
                    send(value.substring(0, safeLength))
                    museBuffer.delete(0, safeLength)
                }
            }
            LlamaMuseState.IN_TRANSITION -> {
                val value = museBuffer.toString()
                val cleaned = stripLeadingMuseUserHeader(value)
                if (cleaned != null) {
                    museBuffer.clear().append(cleaned)
                    museState = LlamaMuseState.IN_FINAL
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                val messageIndex = value.indexOf("<|message|>")
                if (messageIndex >= 0) {
                    val remainder = value.substring(messageIndex + "<|message|>".length).trimStart('\n', '\r', ' ')
                    museBuffer.clear().append(remainder)
                    museState = LlamaMuseState.IN_FINAL
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                if (isPotentialMuseUserHeaderPrefix(value)) return
                museBuffer.clear().append(value.trimStart('\n', '\r', ' '))
                museState = LlamaMuseState.IN_FINAL
                if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
            }
            LlamaMuseState.IN_FINAL -> {
                val value = museBuffer.toString()
                val cleaned = stripLeadingMuseUserHeader(value)
                if (cleaned != null) {
                    museBuffer.clear().append(cleaned)
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                if (value.startsWith("<|message|>")) {
                    museBuffer.clear().append(value.removePrefix("<|message|>").trimStart('\n', '\r', ' '))
                    if (museBuffer.isNotEmpty()) emitMuse("", thinkingEnabled, send)
                    return
                }
                val eot = value.indexOf("<|eot|>")
                val end = value.indexOf("<|end_of_text|>")
                val stop = when {
                    eot >= 0 && end >= 0 -> minOf(eot, end)
                    eot >= 0 -> eot
                    else -> end
                }
                if (stop >= 0) {
                    value.substring(0, stop).takeIf { it.isNotEmpty() }?.let(send)
                    museBuffer.clear()
                    return
                }
                val safeLength = (value.length - 15).coerceAtLeast(0)
                if (safeLength > 0) {
                    send(value.substring(0, safeLength))
                    museBuffer.delete(0, safeLength)
                }
            }
        }
    }

    private fun stripLeadingMuseUserHeader(text: String): String? = stripMuseHeader(text, "user")
    private fun stripLeadingMuseSelfHeader(text: String): String? = stripMuseHeader(text, "self")

    private fun stripMuseHeader(text: String, recipient: String): String? {
        val trimmed = text.trimStart('\n', '\r', ' ')
        if (recipient == "user" && trimmed.startsWith("<|message|>")) {
            return trimmed.removePrefix("<|message|>").trimStart('\n', '\r', ' ')
        }
        val headers = listOf(
            "<|start|>assistant to=$recipient<|message|>",
            "<|start|>assistant to=$recipient\n<|message|>",
            "<|start|>assistant\nto=$recipient<|message|>",
            "<|start|>assistant\nto=$recipient\n<|message|>",
            "assistant to=$recipient<|message|>",
            "assistant to=$recipient\n<|message|>",
            "to=$recipient<|message|>",
            "to=$recipient\n<|message|>",
        )
        headers.firstOrNull { trimmed.startsWith(it) }?.let {
            return trimmed.substring(it.length).trimStart('\n', '\r', ' ')
        }
        val recipientIndex = trimmed.indexOf("to=$recipient")
        if (recipientIndex in 0..25) {
            val messageIndex = trimmed.indexOf("<|message|>", recipientIndex)
            if (messageIndex >= 0 && messageIndex - recipientIndex < 30) {
                return trimmed.substring(messageIndex + "<|message|>".length).trimStart('\n', '\r', ' ')
            }
        }
        return null
    }

    private fun isPotentialMuseUserHeaderPrefix(text: String): Boolean {
        val trimmed = text.trimStart('\n', '\r', ' ')
        if (trimmed.isEmpty()) return true
        return listOf(
            "<|start|>assistant to=user<|message|>",
            "assistant to=user<|message|>",
            "to=user<|message|>",
            "<|message|>",
        ).any { it.startsWith(trimmed) }
    }

    private fun isPotentialMuseHeaderPrefix(text: String): Boolean {
        val trimmed = text.trimStart('\n', '\r', ' ')
        if (trimmed.isEmpty()) return true
        return listOf(
            "<|start|>assistant to=self<|message|>",
            "<|start|>assistant to=user<|message|>",
            "assistant to=self<|message|>",
            "assistant to=user<|message|>",
            "to=self<|message|>",
            "to=user<|message|>",
            "<|message|>",
        ).any { it.startsWith(trimmed) }
    }

    private fun findMuseUserHeaderIndex(text: String): Int = listOf(
        "<|start|>assistant to=user<|message|>",
        "assistant to=user<|message|>",
        "to=user<|message|>",
        "<|start|>assistant to=user",
        "assistant to=user",
        "to=user",
    ).map { text.indexOf(it) }.firstOrNull { it >= 0 } ?: -1

    /**
     * GPT-OSS's reasoning level. llama.cpp's built-in gpt-oss format writes each message as it is, with no system
     * header, so the header the model's own template writes is added: "Reasoning: low / medium / high" (the template's
     * default is medium). A system prompt becomes the developer message's instructions, as in that template.
     */
    private fun withHarmonyReasoning(formatted: String, effort: Float): String {
        val date = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())
        val header = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n" +
            "Knowledge cutoff: 2024-06\nCurrent date: $date\n\n" +
            "Reasoning: ${com.llmhub.llmhub.data.ThinkingLevels.word(effort.coerceAtMost(com.llmhub.llmhub.data.ThinkingLevels.HIGH))}\n\n" +
            "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        val body = if (formatted.startsWith("<|start|>system<|message|>")) {
            "<|start|>developer<|message|># Instructions\n\n" + formatted.removePrefix("<|start|>system<|message|>")
        } else {
            formatted
        }
        return header + body
    }

    private fun isHarmonyModel(model: LLMModel): Boolean =
        model.name.contains("gpt-oss", true) || model.name.contains("gpt_oss", true)

    private fun isMuseModel(model: LLMModel): Boolean =
        model.name.contains("muse glimmer", true) || model.name.contains("muse-glimmer", true)

    private fun isGranite42Model(model: LLMModel): Boolean =
        model.name.contains("granite-4.2", true) || model.name.contains("granite 4.2", true)

    /** LFM3 text and VL models (catalog names "LFM3 ..." and imported files such as "LFM3-1.7B-Q4_K_M"). */
    private fun isLfm3Model(model: LLMModel): Boolean = model.name.contains("lfm3", true)

    /**
     * GenieX's text prompt pipeline, using llama.cpp only for the model-owned chat template.
     * Conversation parsing, feature/RAG preservation, thinking controls and manual fallbacks are
     * deliberately kept equivalent to GeniexInferenceService.formatPrompt.
     */
    private fun formatPromptLikeGeniex(
        prompt: String,
        model: LLMModel,
        thinkingEnabled: Boolean,
    ): String {
        val cleanPrompt = if (prompt.trimEnd().endsWith("assistant:")) {
            prompt.substringBeforeLast("assistant:").trimEnd()
        } else {
            prompt
        }
        val messages = parseMessagesLikeGeniex(cleanPrompt)

        // An imported model's own prompt template, set in the model download screen, replaces every built-in format.
        model.promptTemplate?.takeIf { it.contains(USER_PLACEHOLDER) }?.let { template ->
            return buildCustomTemplatePrompt(template, messages)
        }

        if (model.isMuseGlimmer15()) {
            val turns = if (messages.any { it.role != "system" }) messages else messages + VlmPromptTurn("user", cleanPrompt.trim())
            val date = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())
            return MuseGlimmer15Format.buildPrompt(turns, thinkingEnabled, thinkingEffort, date, ::stripThinkingForHistory)
        }
        val isMuseGlimmer =model.name.contains("muse glimmer", ignoreCase = true) ||
            model.name.contains("muse-glimmer", ignoreCase = true)
        if (isMuseGlimmer) {
            return buildMuseGlimmerPrompt(messages, cleanPrompt, thinkingEnabled)
        }

        if (isGranite42Model(model)) {
            return buildGranite42Prompt(messages, cleanPrompt, thinkingEnabled)
        }

        // llama.cpp's built-in template list has no Gemma 4 format, so it is written here like the file's template.
        if (model.isGemma4GgufThinking()) {
            return buildGemma4Prompt(messages, thinkingEnabled)
        }

        if (isLfm3Model(model)) {
            return buildLfm3Prompt(messages, thinkingEnabled)
        }

        // llama.cpp's built-in template list has no Inkling format either.
        if (model.isInkling2()) {
            return InklingFormat.buildPrompt(messages, thinkingEnabled, runtime.nativeMediaMarker(), thinkingEffort, ::stripThinkingForHistory)
        }

        if (model.isMistral5Nano()) {
            return Mistral5Format.buildPrompt(messages, thinkingEnabled, thinkingEffort, runtime.nativeMediaMarker(), ::stripThinkingForHistory)
        }

        if (model.isAionGguf()) {
            // Read again from the transcript: [messages] has the system text inside the first user turn.
            val turns = AionFormat.turnsOf(cleanPrompt) ?: messages
            return AionFormat.buildPrompt(
                turns.ifEmpty { listOf(VlmPromptTurn("user", cleanPrompt.trim())) },
                SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date()),
            )
        }

        val formatted = runtime.nativeFormatChat(
            messages.map { it.role }.toTypedArray(),
            messages.map { it.text }.toTypedArray(),
        )
        if (!formatted.isNullOrEmpty()) {
            val isThinkingModel = model.name.contains("Thinking", ignoreCase = true) ||
                model.name.contains("Reasoning", ignoreCase = true) ||
                model.name.contains("LFM2.5-8B-A1B", ignoreCase = true)
            val isHarmonyModel = model.name.contains("gpt-oss", ignoreCase = true) ||
                model.name.contains("gpt_oss", ignoreCase = true)
            var result = if (!thinkingEnabled && isThinkingModel && !isHarmonyModel) {
                injectNoThinkIntoFormatted(formatted)
            } else {
                formatted
            }
            if (isHarmonyModel) result = withHarmonyReasoning(result, if (thinkingEnabled) thinkingEffort else com.llmhub.llmhub.data.ThinkingLevels.LOW)
            if (!thinkingEnabled && isHarmonyModel) {
                result = result.trimEnd() +
                    "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
            }
            return result
        }

        if (model.name.contains("Ministral", ignoreCase = true) ||
            model.name.contains("Mistral", ignoreCase = true)
        ) {
            val sb = StringBuilder("<s>")
            val isReasoning = model.name.contains("Reasoning", ignoreCase = true) ||
                model.name.contains("Thinking", ignoreCase = true)
            var systemInstructions = if (isReasoning) {
                "You are a reasoning model. Always output your internal thought process within <think> and </think> tags before your final answer.\n\n"
            } else {
                ""
            }
            messages.filter { it.role == "system" }.forEach {
                systemInstructions += it.text + "\n\n"
            }
            var isFirstUser = true
            messages.forEachIndexed { index, message ->
                when (message.role) {
                    "system" -> Unit
                    "user" -> {
                        if (!isFirstUser) sb.append(' ')
                        sb.append("[INST] ")
                        if (isFirstUser && systemInstructions.isNotEmpty()) {
                            sb.append(systemInstructions)
                            isFirstUser = false
                        }
                        sb.append(message.text).append(" [/INST]")
                    }
                    "assistant" -> if (!(index == messages.lastIndex && message.text.isEmpty())) {
                        sb.append(' ').append(message.text).append("</s>")
                    }
                }
            }
            return sb.toString()
        }

        val sb = StringBuilder()
        val isThinkingModel = model.name.contains("Thinking", ignoreCase = true) ||
            model.name.contains("Reasoning", ignoreCase = true) ||
            model.name.contains("LFM2.5-8B-A1B", ignoreCase = true)
        sb.append("<|im_start|>system\n")
        if (isThinkingModel) {
            sb.append("You are a reasoning model. Always output your internal thought process within <think> and </think> tags before your final answer.\n")
        } else {
            sb.append("You are a helpful assistant.\n")
        }
        sb.append("<|im_end|>\n")
        messages.forEachIndexed { index, message ->
            if (message.role != "assistant" || message.text.isNotEmpty() || index != messages.lastIndex) {
                sb.append("<|im_start|>${message.role}\n${message.text}<|im_end|>\n")
            }
        }
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

    /**
     * Writes the conversation with a user-typed template describing one exchange, e.g.
     * `<|im_start|>user\n{{USER}}<|im_end|>\n<|im_start|>assistant\n{{ASSISTANT}}<|im_end|>\n`.
     * Each finished exchange fills the whole template; the last user turn stops where {{ASSISTANT}} starts, so the
     * model writes the reply. The system text fills {{SYSTEM}} in the first exchange, or opens the first user
     * message when the template has no {{SYSTEM}}.
     */
    private fun buildCustomTemplatePrompt(template: String, messages: List<VlmPromptTurn>): String {
        val system = messages.filter { it.role == "system" }.joinToString("\n\n") { it.text.trim() }.trim()
        val hasSystemSlot = template.contains(SYSTEM_PLACEHOLDER)
        val assistantAt = template.indexOf(ASSISTANT_PLACEHOLDER)
        val openTurn = if (assistantAt >= 0) template.substring(0, assistantAt) else template

        val sb = StringBuilder()
        var first = true
        var pendingUser: String? = null

        fun fill(part: String, user: String, assistant: String): String {
            val systemText = if (first) system else ""
            return part
                .replace(SYSTEM_PLACEHOLDER, systemText)
                .replace(USER_PLACEHOLDER, user)
                .replace(ASSISTANT_PLACEHOLDER, assistant)
        }

        fun userText(text: String): String =
            if (first && !hasSystemSlot && system.isNotEmpty()) "$system\n\n$text" else text

        messages.filter { it.role != "system" }.forEach { turn ->
            when (turn.role) {
                "user" -> {
                    // Two user turns in a row: close the earlier one with an empty reply.
                    pendingUser?.let { sb.append(fill(template, it, "")); first = false }
                    pendingUser = userText(turn.text)
                }
                "assistant" -> {
                    val reply = stripThinkingForHistory(turn.text).ifBlank { turn.text }.trim()
                    // An empty assistant turn is the reply still to be written; the open turn below covers it.
                    if (reply.isNotEmpty()) {
                        sb.append(fill(template, pendingUser ?: userText(""), reply))
                        first = false
                        pendingUser = null
                    }
                }
            }
        }
        sb.append(fill(openTurn, pendingUser ?: userText(""), ""))
        return sb.toString()
    }

    private fun parseMessagesLikeGeniex(cleanPrompt: String): MutableList<VlmPromptTurn> {
        val messages = mutableListOf<VlmPromptTurn>()
        if (cleanPrompt.contains("user: ") || cleanPrompt.contains("assistant: ")) {
            var systemPromptText = ""
            cleanPrompt.split("\n\n").filter { it.isNotBlank() }.forEach { segment ->
                when {
                    segment.startsWith("system: ") -> {
                        val content = segment.removePrefix("system: ").trim()
                        if (content.isNotEmpty()) systemPromptText += "$content\n\n"
                    }
                    segment.startsWith("user: ") -> {
                        val content = segment.removePrefix("user: ").trim()
                        if (messages.isEmpty() && systemPromptText.isNotEmpty()) {
                            messages += VlmPromptTurn("user", systemPromptText + content)
                            systemPromptText = ""
                        } else {
                            messages += VlmPromptTurn("user", content)
                        }
                    }
                    segment.startsWith("assistant: ") ->
                        messages += VlmPromptTurn("assistant", segment.removePrefix("assistant: ").trim())
                    messages.isEmpty() -> systemPromptText += segment.trim() + "\n\n"
                    else -> {
                        val last = messages.last()
                        messages[messages.lastIndex] = last.copy(text = last.text + "\n\n" + segment.trim())
                    }
                }
            }
            if (systemPromptText.isNotEmpty()) {
                messages.add(0, VlmPromptTurn("system", systemPromptText.trimEnd()))
            }
        }

        if (messages.isEmpty()) {
            val quotedRequest = Regex("""(?is)\bUSER REQUEST\s*:\s*\"([\s\S]*?)\"""").find(cleanPrompt)
            val plainRequest = Regex("""(?im)^\s*User request\s*:\s*(.+)$""").find(cleanPrompt)
            val request = quotedRequest ?: plainRequest
            if (request != null) {
                val userContent = request.groupValues.getOrNull(1)?.trim().orEmpty()
                val systemContent = cleanPrompt.removeRange(request.range).trim()
                if (userContent.isNotEmpty() && systemContent.isNotEmpty()) {
                    messages += VlmPromptTurn("system", systemContent)
                    messages += VlmPromptTurn("user", userContent)
                }
            }

            if (messages.isEmpty()) {
                val creator = Regex(
                    """(?is)\bUser Description\s*:\s*"([\s\S]*?)"\s*(?=\n+\s*Structure your response EXACTLY)""",
                ).find(cleanPrompt)
                if (creator != null) {
                    val userContent = creator.groupValues.getOrNull(1)?.trim().orEmpty()
                    val systemContent = cleanPrompt.removeRange(creator.range).trim()
                    if (userContent.isNotEmpty() && systemContent.isNotEmpty()) {
                        messages += VlmPromptTurn("system", systemContent)
                        messages += VlmPromptTurn("user", userContent)
                    }
                }
            }

            if (messages.isEmpty()) {
                val separators = listOf(
                    "Text to rewrite:\n",
                    "Content to analyze:\n",
                    "Text to translate:\n",
                    "Text to transcribe:\n",
                    "Text to process:\n",
                )
                val separator = separators.firstOrNull { cleanPrompt.contains(it) }
                if (separator != null) {
                    val index = cleanPrompt.indexOf(separator)
                    val instructions = cleanPrompt.substring(0, index).trimEnd()
                    val userContent = cleanPrompt.substring(index + separator.length).trim()
                    if (instructions.isNotEmpty() && userContent.isNotEmpty()) {
                        messages += VlmPromptTurn("system", instructions)
                        messages += VlmPromptTurn("user", userContent)
                    } else {
                        messages += VlmPromptTurn("user", cleanPrompt.trim())
                    }
                } else {
                    messages += VlmPromptTurn("user", cleanPrompt.trim())
                }
            }
        }
        return messages
    }

    private fun injectNoThinkIntoFormatted(formatted: String): String {
        val chatMlMarker = "<|im_start|>user\n"
        val lastChatMl = formatted.lastIndexOf(chatMlMarker)
        if (lastChatMl >= 0) {
            val insert = lastChatMl + chatMlMarker.length
            return formatted.substring(0, insert) + "/no_think " + formatted.substring(insert)
        }
        val lastInst = formatted.lastIndexOf("[INST]")
        if (lastInst >= 0) {
            val insert = lastInst + "[INST]".length + 1
            return formatted.substring(0, insert) + "/no_think " + formatted.substring(insert)
        }
        return "/no_think $formatted"
    }

    private fun buildGranite42Prompt(
        messages: List<VlmPromptTurn>,
        cleanPrompt: String,
        thinkingEnabled: Boolean,
    ): String {
        val systemContent = messages.filter { it.role == "system" }
            .joinToString("\n\n") { it.text }.trim()
        val history = messages.filter { it.role != "system" }
        val sb = StringBuilder()
        if (systemContent.isNotEmpty()) {
            sb.append("<|im_start|>system\n$systemContent<|im_end|>\n")
        }
        // Low thinking level: the template appends this to the last user message.
        val lowEffort = thinkingEnabled && thinkingEffort <= com.llmhub.llmhub.data.ThinkingLevels.LOW
        val lastUser = history.indexOfLast { it.role == "user" && it.text.isNotBlank() }
        fun userText(content: String, last: Boolean) = if (last && lowEffort) "$content\n\n{reasoning effort: low}" else content
        if (history.isEmpty()) {
            val userContent = cleanPrompt.trim()
            if (userContent.isNotEmpty()) {
                sb.append("<|im_start|>user\n${userText(userContent, true)}<|im_end|>\n")
            }
        } else {
            history.forEachIndexed { index, message ->
                val content = message.text.trim()
                if (content.isNotEmpty()) {
                    if (message.role == "user") {
                        sb.append("<|im_start|>user\n${userText(content, index == lastUser)}<|im_end|>\n")
                    } else {
                        val formattedAssistant = if (content.contains("<think>") && content.contains("</think>")) {
                            "<think></think>" + content.substringAfterLast("</think>").trim()
                        } else if (!content.startsWith("<think>")) {
                            "<think></think>$content"
                        } else {
                            content
                        }
                        sb.append("<|im_start|>assistant\n$formattedAssistant<|im_end|>\n")
                    }
                }
            }
        }
        if (thinkingEnabled) {
            sb.append("<|im_start|>assistant\n<think>\n")
        } else {
            sb.append("<|im_start|>assistant\n<think></think>")
        }
        return sb.toString()
    }

    /**
     * The chat template embedded in LFM3 1.7B and LFM3 VL 2B GGUFs, rendered by hand for text turns.
     * llama.cpp's built-in template matcher treats it as plain ChatML, which drops two things LFM3
     * needs: the leading <|startoftext|> (the GGUFs set add_bos_token=false and the template emits
     * bos_token itself) and the <think> opener that turns reasoning on, or the empty <think></think>
     * block that turns it off. Earlier assistant turns keep only their answer, after an empty think
     * block, as the template does for every turn before the last user message.
     */
    private fun buildLfm3Prompt(messages: List<VlmPromptTurn>, thinkingEnabled: Boolean): String {
        val sb = StringBuilder("<|startoftext|>")
        var turns: List<VlmPromptTurn> = messages
        turns.firstOrNull()?.takeIf { it.role == "system" }?.let { system ->
            turns = turns.drop(1)
            if (system.text.isNotEmpty()) sb.append("<|im_start|>system\n").append(system.text).append("<|im_end|>\n")
        }
        turns.forEach { turn ->
            if (turn.role == "assistant") {
                val answer = stripThinkingForHistory(turn.text)
                if (answer.isNotEmpty()) {
                    sb.append("<|im_start|>assistant\n<think></think>").append(answer).append("<|im_end|>\n")
                }
            } else {
                sb.append("<|im_start|>").append(turn.role).append('\n').append(turn.text).append("<|im_end|>\n")
            }
        }
        sb.append("<|im_start|>assistant\n").append(if (thinkingEnabled) "<think>" else "<think></think>")
        return sb.toString()
    }

    /**
     * The GGUF's own Gemma 4 chat template, text path: <|think|> opens the system turn when thinking is on, and an
     * empty thought channel after "<|turn>model" asks for a direct answer when it is off. llama.cpp adds <bos>.
     */
    private fun buildGemma4Prompt(messages: List<VlmPromptTurn>, thinkingEnabled: Boolean): String {
        val sb = StringBuilder()
        var turns: List<VlmPromptTurn> = messages
        val system = turns.firstOrNull()?.takeIf { it.role == "system" }?.text?.trim().orEmpty()
        if (turns.firstOrNull()?.role == "system") turns = turns.drop(1)
        if (thinkingEnabled || system.isNotEmpty()) {
            sb.append("<|turn>system\n")
            if (thinkingEnabled) sb.append("<|think|>\n")
            sb.append(system).append("<turn|>\n")
        }
        turns.forEach { turn ->
            if (turn.role == "assistant") {
                val answer = stripThinkingForHistory(turn.text)
                if (answer.isNotEmpty()) sb.append("<|turn>model\n").append(answer).append("<turn|>\n")
            } else {
                sb.append("<|turn>").append(turn.role).append('\n').append(turn.text.trim()).append("<turn|>\n")
            }
        }
        sb.append("<|turn>model\n")
        if (!thinkingEnabled) sb.append(GEMMA4_CHANNEL_OPEN).append(GEMMA4_THOUGHT_LABEL).append(GEMMA4_CHANNEL_CLOSE)
        return sb.toString()
    }

    /** The answer of an earlier reply: what follows its thinking block, or nothing if it never left it. */
    private fun stripThinkingForHistory(reply: String): String {
        var answer = reply
        for (tag in listOf(sentinelEndThink, "</think>")) {
            val end = answer.lastIndexOf(tag)
            if (end >= 0) answer = answer.substring(end + tag.length)
        }
        if (answer.contains(sentinelThink) || answer.contains("<think>")) return ""
        return answer.trim()
    }

    private fun buildMuseGlimmerPrompt(
        messages: List<VlmPromptTurn>,
        cleanPrompt: String,
        thinkingEnabled: Boolean,
    ): String {
        val systemContent = messages.filter { it.role == "system" }
            .joinToString("\n\n") { it.text }
        val history = messages.filter { it.role != "system" }
        val effectiveSystem = systemContent.ifBlank { "You are a helpful AI assistant." }.trim()
        val currentDate = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())
        val validRecipients = if (thinkingEnabled) "\"self\", \"user\"" else "\"user\""
        val sb = StringBuilder()
        sb.append("<|start|>system<|message|>$effectiveSystem\nKnowledge cutoff: 2026-01-04.\nCurrent date: $currentDate.\n\nReasoning strength: ${com.llmhub.llmhub.data.ThinkingLevels.word(thinkingEffort)}.\n\n# Valid recipients: $validRecipients.<|eot|>")
        if (history.isEmpty()) {
            sb.append("<|start|>user<|message|>${cleanPrompt.trim()}<|eot|>")
        } else {
            history.forEach { message ->
                val content = message.text.trim()
                if (content.isNotEmpty()) {
                    if (message.role == "user") {
                        sb.append("<|start|>user<|message|>$content<|eot|>")
                    } else {
                        sb.append("<|start|>assistant to=user<|message|>$content<|eot|>")
                    }
                }
            }
        }
        if (thinkingEnabled) sb.append("<|start|>assistant")
        else sb.append("<|start|>assistant to=user<|message|>")
        return sb.toString()
    }

    /** Match the same local mmproj/projector discovery rules used by the GenieX backend. */
    private fun findMmprojFile(modelDir: File, modelFile: File, model: LLMModel): File? =
        findGgufProjectorFile(context, modelDir, modelFile, model)

    /**
     * A spoken conversation on the loaded LFM3 speech model ([com.llmhub.llmhub.data.isLfm3Speech]), with its
     * projector; null when another model is loaded or the projector can't speak. Its native calls run on this
     * service's thread, like generation.
     */
    suspend fun openVoiceSession(systemPrompt: String): LlamaCppVoiceSession? = withContext(dispatcher) {
        val model = currentModel ?: return@withContext null
        if (!ownsNativeModel() || !model.isLfm3Speech() || !runtime.nativeSupportsSpeech()) return@withContext null
        val result = runtime.nativeVoiceOpen(systemPrompt, model.isLfm3Omni())
        if (result != LlamaCppVoiceSession.OK) {
            Log.e(TAG, "Voice session did not open for '${model.name}': $result")
            runtime.nativeVoiceClose()
            return@withContext null
        }
        LlamaCppVoiceSession(runtime, dispatcher, systemPrompt, runtime.nativeModelEpoch())
    }

    private fun resolveModelFile(model: LLMModel): File {
        val modelsDir = File(context.filesDir, "models")
        if (model.source == "Custom" && model.url.startsWith("content://")) {
            val target = File(modelsDir, model.localFileName())
            target.parentFile?.mkdirs()
            if (!target.exists()) {
                context.contentResolver.openInputStream(Uri.parse(model.url))?.use { input ->
                    target.outputStream().use { output -> input.copyTo(output) }
                }
            }
            return target
        }

        val modelDirectoryName = model.name
            .replace(" ", "_")
            .replace(Regex("[^a-zA-Z0-9_.-]"), "")
        val ownDir = File(modelsDir, modelDirectoryName).takeIf { it.isDirectory }
        val modelDir = ownDir ?: modelsDir
        val expected = File(modelDir, model.localFileName())
        if (expected.isFile) return expected
        val rootExpected = File(modelsDir, model.localFileName())
        if (rootExpected.isFile) return rootExpected
        // Another GGUF is taken only from the model's own folder. The shared models folder holds other models' files:
        // picking its first GGUF loaded a different model under a deleted model's name.
        if (ownDir == null) return expected
        return ownDir.listFiles { file ->
            file.isFile && file.extension.equals("gguf", true) &&
                !file.name.contains("mmproj", true) &&
                !file.name.contains("projector", true)
        }?.firstOrNull() ?: expected
    }
}

/**
 * Stages the Hexagon skels of the official llama.cpp Snapdragon release (assets/llama_htp) in a directory the
 * DSP loader can read (ADSP_LIBRARY_PATH). Shared by the llama.cpp and whisper.cpp Hexagon runtimes.
 */
internal object LlamaHtpLibraries {
    @Synchronized
    fun prepare(context: android.content.Context): String {
        val directory = File(context.filesDir, "llama_htp_b13708")
        // Skels staged for an older llama.cpp release are unused after an upgrade.
        context.filesDir.listFiles { file -> file.isDirectory && file.name.startsWith("llama_htp_") && file != directory }
            ?.forEach { it.deleteRecursively() }
        check(directory.isDirectory || directory.mkdirs()) { "Cannot create Hexagon library directory" }
        // Play delivers only this chip's Hexagon version (hexagon_pack); APK builds carry every version.
        val names = context.assets.list("llama_htp").orEmpty().filter { it.startsWith("libggml-htp-") && it.endsWith(".so") }
        check(names.isNotEmpty()) { "No Hexagon HTP kernel for this chip in assets/llama_htp" }
        for (name in names) {
            val target = File(directory, name)
            if (target.isFile && target.length() > 0L) continue
            val temporary = File(directory, "$name.tmp")
            context.assets.open("llama_htp/$name").use { input ->
                temporary.outputStream().use { output -> input.copyTo(output) }
            }
            check(temporary.renameTo(target)) { "Cannot prepare $name" }
        }
        return directory.absolutePath
    }
}

/** The projector (mmproj) GGUF llama.cpp loads with [model], or null. */
internal fun findGgufProjectorFile(context: Context, modelDir: File, modelFile: File, model: LLMModel): File? {
    val modelsDir = File(context.filesDir, "models")

    model.additionalFiles.forEach { urlOrPath ->
        val fileName = urlOrPath.substringAfterLast("/").substringBefore("?").substringBefore("#")
        listOf(
            File(modelDir, fileName),
            File(modelsDir, fileName),
            File(modelDir, urlOrPath),
            File(modelsDir, urlOrPath),
        ).firstOrNull { it.isFile }?.let { return it }
    }

    val searchDirs = buildList {
        if (modelDir.isDirectory) add(modelDir)
        if (modelDir.absolutePath != modelsDir.absolutePath && modelsDir.isDirectory) add(modelsDir)
    }
    val allProjectors = searchDirs.flatMap { directory ->
        directory.listFiles { file ->
            file.isFile && file.extension.equals("gguf", true) &&
                (file.name.contains("mmproj", true) || file.name.contains("projector", true)) &&
                !model.isOtherCatalogModelsProjector(file.name)
        }?.toList().orEmpty()
    }.distinctBy { it.absolutePath }
    if (allProjectors.isEmpty()) return null
    if (allProjectors.size == 1) return allProjectors.first()

    val variantRegex = Regex(
        """(?:q\d(?:_[a-z0-9]+)?|bf16|f16|f32)""",
        RegexOption.IGNORE_CASE,
    )
    fun normalizedVariant(name: String): String? {
        return when (val value = variantRegex.find(name)?.value?.lowercase()) {
            "f16", "bf16" -> "bf16"
            else -> value
        }
    }
    fun cleanName(name: String): String = name.lowercase()
        .replace("mmproj", "")
        .replace("projector", "")
        .replace("vision", "")
        .replace(
            Regex("""[-_](?:q\d(?:_[a-z0-9]+)?|bf16|f16|f32|ud-[a-z0-9_]+|instruct|it|preview)"""),
            "",
        )
        .replace(Regex("""[^a-z0-9]"""), "")

    val modelCore = cleanName(modelFile.nameWithoutExtension)
    val namedCandidates = allProjectors.filter { candidate ->
        val candidateCore = cleanName(candidate.nameWithoutExtension)
        candidateCore.isNotEmpty() && modelCore.isNotEmpty() &&
            (modelCore.contains(candidateCore) || candidateCore.contains(modelCore))
    }.ifEmpty { allProjectors }

    val modelVariant = normalizedVariant(modelFile.nameWithoutExtension)
    if (modelVariant != null) {
        namedCandidates.firstOrNull {
            normalizedVariant(it.nameWithoutExtension) == modelVariant
        }?.let { return it }
    }
    return namedCandidates.firstOrNull {
        it.name.contains("bf16", true) || it.name.contains("f16", true)
    } ?: namedCandidates.first()
}
