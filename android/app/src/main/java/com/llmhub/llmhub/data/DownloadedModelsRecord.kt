package com.llmhub.llmhub.data

import android.content.Context

/**
 * The names of downloaded catalog models, saved so the app knows what it has without checking files. Updated when a
 * download finishes or a model is deleted (ModelDownloadViewModel.updateModel); read by AI Models, ModelAvailabilityProvider
 * (AI Chat and the LLM features), Music Generator and Video Generator. It covers every catalog model, music, video,
 * image, speech and embedding models included. Imported models keep their own list (imported_models).
 *
 * A second list keeps the models whose download was started and has not finished or been cancelled, so AI Models can
 * show the bytes of a paused or interrupted download without checking every model's files.
 */
object DownloadedModelsRecord {
    private const val PREFS_NAME = "model_prefs"
    // v1 held only the LLM-like models; v2 is built again by a check of every catalog model.
    private const val OLD_KEY = "downloaded_model_names_v1"
    private const val KEY = "downloaded_model_names_v2"
    private const val STARTED_KEY = "started_download_names_v1"

    /**
     * The saved names, or null before the record has been built (first launch with this version). In the debug
     * screenshot mock mode the mock models are added (ScreenshotHooks.mockModels); they are never saved.
     */
    fun names(context: Context): Set<String>? {
        val saved = savedNames(context)
        val mock = com.llmhub.llmhub.debug.ScreenshotHooks.activeMockModels()
        return if (mock.isEmpty()) saved else saved.orEmpty() + mock
    }

    private fun savedNames(context: Context): Set<String>? =
        prefs(context).getStringSet(KEY, null)?.toSet()

    /** Models whose download was started and not finished or cancelled, or null before the record has been built. */
    fun startedNames(context: Context): Set<String>? =
        prefs(context).getStringSet(STARTED_KEY, null)?.toSet()

    /** Saves the names found by the one-time check, unless a record was saved meanwhile. */
    @Synchronized
    fun initialize(context: Context, names: Set<String>, started: Set<String>): Set<String> {
        savedNames(context)?.let { return it }
        prefs(context).edit()
            .putStringSet(KEY, names)
            .putStringSet(STARTED_KEY, started)
            .remove(OLD_KEY)
            .apply()
        return names
    }

    /** Replaces the record with the names found by a full check (Settings > Sync downloaded models). */
    @Synchronized
    fun replace(context: Context, names: Set<String>, started: Set<String>) {
        prefs(context).edit()
            .putStringSet(KEY, names)
            .putStringSet(STARTED_KEY, started)
            .remove(OLD_KEY)
            .apply()
        _replaced.value = _replaced.value + 1
    }

    private val _replaced = kotlinx.coroutines.flow.MutableStateFlow(0)
    /**
     * Counts replacements of the whole record (Settings > Sync downloaded models), so a list read from it earlier (the
     * AI Models screen's, which lives as long as the app's window) reads it again.
     */
    val replaced: kotlinx.coroutines.flow.StateFlow<Int> = _replaced

    /** Records a finished download or a deletion. Before the record is built there is nothing to update: the
     *  one-time check that builds it sees the files. */
    @Synchronized
    fun set(context: Context, name: String, downloaded: Boolean) {
        val current = savedNames(context) ?: return
        val next = if (downloaded) current + name else current - name
        val started = startedNames(context).orEmpty()
        val editor = prefs(context).edit()
        if (next != current) editor.putStringSet(KEY, next)
        // A finished download is no longer a started one.
        if (downloaded && name in started) editor.putStringSet(STARTED_KEY, started - name)
        editor.apply()
    }

    /** Records that a download was started, or that it was cancelled and left nothing behind. */
    @Synchronized
    fun setStarted(context: Context, name: String, started: Boolean) {
        val current = startedNames(context) ?: return
        val next = if (started) current + name else current - name
        if (next != current) prefs(context).edit().putStringSet(STARTED_KEY, next).apply()
    }

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
}
