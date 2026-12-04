package com.llmhub.llmhub.data

import android.content.Context

/**
 * The names of downloaded catalog models, saved so the app knows what it has without checking files. Updated when a
 * download finishes or a model is deleted (ModelDownloadViewModel.updateModel); read by ModelAvailabilityProvider for
 * AI Chat and every feature. Imported models keep their own list (imported_models).
 */
object DownloadedModelsRecord {
    private const val PREFS_NAME = "model_prefs"
    private const val KEY = "downloaded_model_names_v1"

    /** The saved names, or null before the record has been built (first launch with this version). */
    fun names(context: Context): Set<String>? =
        prefs(context).getStringSet(KEY, null)?.toSet()

    /** Saves the names found by the one-time check, unless a record was saved meanwhile. */
    @Synchronized
    fun initialize(context: Context, names: Set<String>): Set<String> {
        names(context)?.let { return it }
        prefs(context).edit().putStringSet(KEY, names).apply()
        return names
    }

    /** Replaces the record with the names found by a full check (Settings > Sync downloaded models). */
    @Synchronized
    fun replace(context: Context, names: Set<String>) {
        prefs(context).edit().putStringSet(KEY, names).apply()
    }

    /** Records a finished download or a deletion. Before the record is built there is nothing to update: the
     *  one-time check that builds it sees the files. */
    @Synchronized
    fun set(context: Context, name: String, downloaded: Boolean) {
        val current = names(context) ?: return
        val next = if (downloaded) current + name else current - name
        if (next != current) prefs(context).edit().putStringSet(KEY, next).apply()
    }

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
}
