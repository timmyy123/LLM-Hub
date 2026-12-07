package com.llmhub.llmhub.data

import android.content.Context
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.core.MutablePreferences
import kotlinx.coroutines.flow.first
import org.json.JSONObject

/** Inkling 2's template default thinking level ("high"). */
const val INKLING_DEFAULT_EFFORT = 0.7f

data class ModelConfig(
    val maxTokens: Int,
    val topK: Int,
    val topP: Float,
    val temperature: Float,
    val backend: String?, // "CPU" or "GPU" or null
    val deviceId: String?, // e.g. "dev0" for NPU, "gpu" for GPU
    val disableVision: Boolean,
    val disableAudio: Boolean,
    val nGpuLayers: Int = 999, // layers offloaded to GPU/NPU (GGUF/GenieX SDK only)
    val enableThinking: Boolean = true, // whether thinking/reasoning output is enabled
    val systemPrompt: String = "", // optional per-model system prompt injected for chat generation
    val contextWindow: Int = 0, // KV cache allocation (context window size); 0 = use model default
    val agentToolsEnabled: Boolean = true, // whether Gemma-4 agent tools are active
    val flashStreaming: Boolean = true, // MoE GGUF only: stream the experts from storage (llama.cpp CPU)
    val thinkingEffort: Float = INKLING_DEFAULT_EFFORT, // Inkling 2: thinking level while thinking is on (InklingFormat)
    val mtpEnabled: Boolean? = null // LiteRT-LM MTP (speculative decoding); null = the model's default (ModelData.defaultMtpEnabled)
) {
    fun toJson(): JSONObject {
        val obj = JSONObject()
        obj.put("maxTokens", maxTokens)
        obj.put("topK", topK)
        // JSONObject.put has no overload for Float on some Android runtimes — use Double
        obj.put("topP", topP.toDouble())
        obj.put("temperature", temperature.toDouble())
        if (backend != null) obj.put("backend", backend) else obj.put("backend", JSONObject.NULL)
        if (deviceId != null) obj.put("deviceId", deviceId) else obj.put("deviceId", JSONObject.NULL)
        obj.put("disableVision", disableVision)
        obj.put("disableAudio", disableAudio)
        obj.put("nGpuLayers", nGpuLayers)
        obj.put("enableThinking", enableThinking)
        obj.put("systemPrompt", systemPrompt)
        obj.put("contextWindow", contextWindow)
        obj.put("agentToolsEnabled", agentToolsEnabled)
        if (mtpEnabled != null) obj.put("mtpEnabled", mtpEnabled)
        obj.put("flashStreaming", flashStreaming)
        obj.put("thinkingEffort", thinkingEffort.toDouble())
        return obj
    }

    companion object {
        fun fromJson(obj: JSONObject): ModelConfig {
            return ModelConfig(
                maxTokens = obj.optInt("maxTokens", 0),
                topK = obj.optInt("topK", 64),
                topP = obj.optDouble("topP", 0.95).toFloat(),
                temperature = obj.optDouble("temperature", 1.0).toFloat(),
                backend = if (obj.has("backend") && !obj.isNull("backend")) obj.optString("backend") else null,
                deviceId = if (obj.has("deviceId") && !obj.isNull("deviceId")) obj.optString("deviceId") else null,
                disableVision = obj.optBoolean("disableVision", false),
                disableAudio = obj.optBoolean("disableAudio", false),
                nGpuLayers = obj.optInt("nGpuLayers", 999),
                enableThinking = obj.optBoolean("enableThinking", true),
                systemPrompt = obj.optString("systemPrompt", ""),
                contextWindow = obj.optInt("contextWindow", 0),
                agentToolsEnabled = obj.optBoolean("agentToolsEnabled", true),
                flashStreaming = obj.optBoolean("flashStreaming", true),
                thinkingEffort = obj.optDouble("thinkingEffort", INKLING_DEFAULT_EFFORT.toDouble()).toFloat(),
                mtpEnabled = if (obj.has("mtpEnabled")) obj.optBoolean("mtpEnabled") else null
            )
        }

    }
}

/**
 * The feature a model's load settings belong to. Every feature keeps its own settings per model (backend, NPU device,
 * context, GPU layers, thinking, MTP, flash streaming, sampling); nothing is shared between features. AI Chat's
 * settings use no scope (the keys saved before features had their own).
 */
object ConfigScope {
    const val TRANSLATOR = "translator"
    const val WRITING_AID = "writing_aid"
    const val SCAM_DETECTOR = "scam_detector"
    const val CREATOR = "creator"
    const val VIBE_CODER = "vibe_coder"
    const val AGENT = "agent"
    const val TRANSCRIBER = "transcriber"
    const val VIBE_VOICE = "vibe_voice"
    const val LIVE_CAMERA = "live_camera"
    /** The Translator's conversation mode (LFM3 Omni): its own settings, apart from the Translator's text mode. */
    const val LIVE_TRANSLATOR = "live_translator"
}

/**
 * Per-model load settings of one feature: [scope] is a [ConfigScope] value, or null for AI Chat.
 */
class ModelPreferences(private val context: Context, val scope: String? = null) {
    companion object {
        private val MODEL_CONFIGS_KEY = stringPreferencesKey("model_configs_json")

        /**
         * The feature that loaded the model now in memory. The engines read settings that apply while a model runs
         * (MTP, flash streaming, thinking level, a backend nobody passed) from this feature's settings, so a model
         * loaded by the Translator runs with the Translator's settings, not AI Chat's.
         */
        @Volatile
        var activeScope: String? = null

        /** The settings of the feature that loaded the model now in memory ([activeScope]). */
        fun active(context: Context) = ModelPreferences(context, activeScope)

        // The stored JSON as last read or written, so a model sheet can show a picked model's settings in the same
        // frame (peekModelConfig) instead of a frame later from DataStore.
        @Volatile
        private var snapshot: String? = null
    }

    /**
     * The saved config from the in-memory copy, without waiting for DataStore: null when that copy is not loaded yet
     * (any getModelConfig loads it), otherwise a result holding the config or null when none is saved.
     */
    fun peekModelConfig(modelName: String): Result<ModelConfig?>? {
        val json = snapshot ?: return null
        return runCatching {
            val root = JSONObject(json)
            val key = key(modelName)
            if (root.has(key)) ModelConfig.fromJson(root.getJSONObject(key)) else null
        }
    }

    private fun key(modelName: String) = scope?.let { "$it::$modelName" } ?: modelName

    suspend fun getModelConfig(modelName: String): ModelConfig? {
        val data = context.dataStore.data.first()
        snapshot = data[MODEL_CONFIGS_KEY] ?: "{}"
        val jsonStr = data[MODEL_CONFIGS_KEY] ?: return null
        try {
            val root = JSONObject(jsonStr)
            val key = key(modelName)
            if (!root.has(key)) return null
            val obj = root.getJSONObject(key)
            return ModelConfig.fromJson(obj)
        } catch (_: Exception) {
            return null
        }
    }

    suspend fun setModelConfig(modelName: String, config: ModelConfig) {
        context.dataStore.edit { prefs: MutablePreferences ->
            val current = prefs[MODEL_CONFIGS_KEY] ?: "{}"
            try {
                val root = JSONObject(current)
                root.put(key(modelName), config.toJson())
                prefs[MODEL_CONFIGS_KEY] = root.toString()
            } catch (e: Exception) {
                val root = JSONObject()
                root.put(key(modelName), config.toJson())
                prefs[MODEL_CONFIGS_KEY] = root.toString()
            }
            snapshot = prefs[MODEL_CONFIGS_KEY]
        }
    }

    suspend fun removeModelConfig(modelName: String) {
        context.dataStore.edit { prefs: MutablePreferences ->
            val current = prefs[MODEL_CONFIGS_KEY] ?: return@edit
            try {
                val root = JSONObject(current)
                if (root.has(key(modelName))) {
                    root.remove(key(modelName))
                    prefs[MODEL_CONFIGS_KEY] = root.toString()
                    snapshot = prefs[MODEL_CONFIGS_KEY]
                }
            } catch (_: Exception) {
                // if parsing fails do nothing
            }
        }
    }
}
