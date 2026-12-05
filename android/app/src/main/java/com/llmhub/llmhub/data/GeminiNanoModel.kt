package com.llmhub.llmhub.data

import android.util.Log
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.prompt.Generation
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.onCompletion

/**
 * Gemini Nano through the ML Kit GenAI Prompt API, the Android counterpart of Apple's Foundation Models. The system
 * (Android AICore) owns the weights and keeps them up to date, so there is no file of ours: "downloaded" means the
 * feature reports AVAILABLE. Devices without Gemini Nano report UNAVAILABLE and never list the model.
 */
object GeminiNano {
    private const val TAG = "GeminiNano"

    const val FORMAT = "mlkit_prompt"
    const val NAME = "Gemini Nano"
    const val URL = "mlkit://prompt/gemini-nano"

    fun isGeminiNano(model: LLMModel?) = model?.modelFormat == FORMAT

    /**
     * Whether Gemini Nano is listed, from the download record. Only the first time ever (nothing recorded yet) is
     * AICore asked, so a new install lists it in AI Chat without opening AI Models first; AI Models asks again once
     * per launch and keeps the record current.
     */
    suspend fun listed(context: android.content.Context, recorded: Set<String>): Boolean {
        if (NAME in recorded) return true
        val prefs = context.getSharedPreferences("gemini_nano", android.content.Context.MODE_PRIVATE)
        if (prefs.getBoolean("checked", false)) return false
        val offered = status() != FeatureStatus.UNAVAILABLE
        prefs.edit().putBoolean("checked", true).apply()
        if (offered) DownloadedModelsRecord.set(context, NAME, true)
        return offered
    }

    /** The system's status for Gemini Nano (a FeatureStatus value). */
    suspend fun status(): Int {
        val client = try {
            Generation.getClient()
        } catch (e: Exception) {
            Log.w(TAG, "Prompt API client unavailable", e)
            return FeatureStatus.UNAVAILABLE
        }
        return try {
            client.checkStatus().also { Log.d(TAG, "Gemini Nano feature status $it") }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "checkStatus failed", e)
            FeatureStatus.UNAVAILABLE
        } finally {
            runCatching { client.close() }
        }
    }

    /** Starts the system download of Gemini Nano. Null when this device cannot run it. */
    suspend fun download(): Flow<DownloadStatus>? {
        val client = try {
            Generation.getClient()
        } catch (e: Exception) {
            Log.w(TAG, "Prompt API client unavailable", e)
            return null
        }
        val status = try {
            client.checkStatus()
        } catch (e: CancellationException) {
            client.close()
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "checkStatus failed", e)
            FeatureStatus.UNAVAILABLE
        }
        if (status == FeatureStatus.UNAVAILABLE) {
            runCatching { client.close() }
            return null
        }
        return client.download().onCompletion { runCatching { client.close() } }
    }
}

/** Models whose weights belong to the system (ML Kit speech recognition, Gemini Nano): there is no file of ours. */
fun LLMModel.isSystemManaged(): Boolean = AsrModels.isMlKit(this) || GeminiNano.isGeminiNano(this)
