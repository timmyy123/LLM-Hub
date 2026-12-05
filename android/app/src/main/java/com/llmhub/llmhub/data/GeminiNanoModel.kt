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
     * Whether Gemini Nano is downloaded (AICore reports it AVAILABLE), from the download record: only then is it listed
     * in AI Chat, the features and the Agent. Only the first time ever is AICore asked, so a new install knows without
     * opening AI Models; after that only Settings > Sync downloaded models asks again ([recheck]).
     */
    suspend fun listed(context: android.content.Context, recorded: Set<String>): Boolean {
        if (NAME in recorded) return true
        val prefs = prefs(context)
        if (prefs.getBoolean("checked", false)) return false
        val status = status(context)
        saveOffered(context, status)
        prefs.edit().putBoolean("checked", true).apply()
        val downloaded = status == FeatureStatus.AVAILABLE
        if (downloaded) DownloadedModelsRecord.set(context, NAME, true)
        return downloaded
    }

    /**
     * Whether AICore offers Gemini Nano on this phone at all (downloaded or not), as saved when AICore was last asked.
     * AI Models lists it with a Download button when it is offered but not downloaded.
     */
    fun offered(context: android.content.Context): Boolean = prefs(context).getBoolean(KEY_OFFERED, false)

    private fun saveOffered(context: android.content.Context, status: Int) {
        prefs(context).edit().putBoolean(KEY_OFFERED, status != FeatureStatus.UNAVAILABLE).apply()
    }

    /**
     * Settings > Sync downloaded models: asks AICore again (status and features) and returns whether Gemini Nano is
     * downloaded. The only check after the first launch.
     */
    suspend fun recheck(context: android.content.Context): Boolean {
        prefs(context).edit().remove(KEY_FUNCTION_CALLING).putBoolean("checked", true).apply()
        val status = status(context)
        saveOffered(context, status)
        return status == FeatureStatus.AVAILABLE
    }

    /**
     * Whether this phone's Gemini Nano does function calling (the Agent needs it), as saved the one time AICore was
     * asked. Gemini Nano 4 does; older versions may not.
     */
    fun supportsFunctionCalling(context: android.content.Context): Boolean =
        prefs(context).getBoolean(KEY_FUNCTION_CALLING, false)

    /**
     * Saves what this phone's Gemini Nano offers (a capability lookup: nothing is generated). Asked once: the answer
     * is kept and never asked for again.
     */
    suspend fun saveFeatures(context: android.content.Context, client: com.google.mlkit.genai.prompt.GenerativeModel) {
        if (prefs(context).contains(KEY_FUNCTION_CALLING)) return
        // Only asked once Gemini Nano is ready: while AICore is still setting it up, this call does not return.
        val features = try {
            client.getAvailableFeatures()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "getAvailableFeatures failed", e)
            return
        }
        val functionCalling = com.google.mlkit.genai.prompt.Feature.FUNCTION_CALLING in features
        Log.d(TAG, "Gemini Nano features $features (function calling: $functionCalling)")
        prefs(context).edit().putBoolean(KEY_FUNCTION_CALLING, functionCalling).apply()
    }

    private fun prefs(context: android.content.Context) =
        context.getSharedPreferences("gemini_nano", android.content.Context.MODE_PRIVATE)

    private const val KEY_FUNCTION_CALLING = "function_calling"
    private const val KEY_OFFERED = "offered"

    /**
     * The system's status for Gemini Nano (a FeatureStatus value). With a context, the first time Gemini Nano is
     * offered, what it offers is saved too (see [supportsFunctionCalling]).
     */
    suspend fun status(context: android.content.Context? = null): Int {
        val client = try {
            Generation.getClient()
        } catch (e: Exception) {
            Log.w(TAG, "Prompt API client unavailable", e)
            return FeatureStatus.UNAVAILABLE
        }
        return try {
            client.checkStatus().also {
                Log.d(TAG, "Gemini Nano feature status $it")
                // The feature list only once Gemini Nano is ready; before that, loading it reads the list.
                if (context != null && it == FeatureStatus.AVAILABLE) saveFeatures(context, client)
            }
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
