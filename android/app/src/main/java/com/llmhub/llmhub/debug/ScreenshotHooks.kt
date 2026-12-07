package com.llmhub.llmhub.debug

import android.content.Context
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.os.LocaleList
import android.view.ContextThemeWrapper
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalResources
import androidx.compose.ui.unit.LayoutDirection
import com.llmhub.llmhub.BuildConfig
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Debug-only hooks for the Play Store screenshot instrumentation test (StoreScreenshotTest).
 *
 * Every value is null/false by default and is only ever set by instrumentation tests. All reads
 * from app code go through the accessors below, which return the default when
 * [BuildConfig.DEBUG] is false, so release builds behave exactly as if this object did not exist
 * (R8 folds the constant and drops the reads).
 */
object ScreenshotHooks {
    /** App language code (e.g. "ja", "ar") to render the UI in without recreating the activity. */
    var localeOverride by mutableStateOf<String?>(null)

    /** When set, tapping the VibeVoice globe submits this text as the user's turn (no mic/ASR). */
    var vibeVoiceTranscript by mutableStateOf<String?>(null)

    /** When true, the Image Generator does not auto-start generating the next variation. */
    var disableAutoVariation by mutableStateOf(false)

    /**
     * When set, a speak button in the Translator's conversation mode submits this text as the phrase that person
     * said (no mic): the model translates it and reads the translation out as for a spoken phrase.
     */
    var translatorUtterance by mutableStateOf<String?>(null)

    /** When set, Live Camera shows this image file instead of the camera and gives it to the model as the frame. */
    var liveCameraFramePath by mutableStateOf<String?>(null)

    /** When set, tapping the Live Camera orb submits this text as the user's turn (no mic/transcription). */
    var liveCameraTranscript by mutableStateOf<String?>(null)

    /**
     * Mock mode for store screenshots: a folder of finished results (image.png, video.mp4, video_input.png, music.wav,
     * upscale_output.png, chat_mock.json, vibevoice.json, live_translator.json, live_camera.json,
     * live_camera_frame.png, bg_output.png). While set, the features show these results as if their model had made them, and loading
     * or generating runs nothing: no model is downloaded, loaded or run. chat_mock.json, vibevoice.json,
     * live_translator.json and live_camera.json hold one entry per app language (see [mockEntry]), and the screens
     * show the entry for the language they are drawn in ([screenLanguage]).
     */
    var mockDir by mutableStateOf<String?>(null)

    /** Catalog model names that mock mode lists as downloaded (and the features show as loaded); nothing is on disk. */
    var mockModels by mutableStateOf<Set<String>>(emptySet())

    /** Mock mode is on (debug builds only). */
    fun mockActive(): Boolean = BuildConfig.DEBUG && mockDir != null

    /** The mock models listed as downloaded, empty outside mock mode. */
    fun activeMockModels(): Set<String> = if (mockActive()) mockModels else emptySet()

    fun isMockModel(name: String): Boolean = mockActive() && name in mockModels

    /** A file of the mock folder, or null outside mock mode or when the folder has no such file. */
    fun mockFile(name: String): File? {
        if (!mockActive()) return null
        val dir = mockDir ?: return null
        return File(dir, name).takeIf { it.isFile && it.length() > 0 }
    }

    /** A JSON file of the mock folder, parsed; null outside mock mode or when it is missing or unreadable. */
    fun mockJson(name: String): JSONObject? =
        mockFile(name)?.let { file -> runCatching { JSONObject(file.readText()) }.getOrNull() }

    /**
     * The entry for [language] (an app language code) of a per-language mock file ({"<app language code>": {...}}):
     * the exact code, else its base language, else "en". Null outside mock mode or when the file has none of them.
     */
    fun mockEntry(name: String, language: String): JSONObject? {
        val all = mockJson(name) ?: return null
        val code = when (language) {
            "iw" -> "he"
            "in" -> "id"
            else -> language
        }
        return all.optJSONObject(code) ?: all.optJSONObject(code.substringBefore('-')) ?: all.optJSONObject("en")
    }

    /**
     * The app language code the screens show now: [localeOverride] while a capture switches languages, else the
     * app's language (the default locale, folded to an app code as LocaleHelper does). Reading it in composition
     * follows the override.
     */
    fun screenLanguage(): String = activeLocaleOverride() ?: appLanguageCode(Locale.getDefault())

    private fun appLanguageCode(locale: Locale): String {
        val language = locale.language
        return when {
            language == "zh" && (locale.script == "Hant" || locale.country in setOf("TW", "HK", "MO")) -> "zh-Hant"
            language == "pt" && locale.country == "PT" -> "pt-PT"
            language == "iw" -> "he"
            language == "in" -> "id"
            language == "no" || language == "nn" -> "nb"
            language == "tl" -> "fil"
            else -> language
        }
    }

    /** An image of the mock folder, decoded; null outside mock mode or when it is missing. */
    fun mockBitmap(name: String): Bitmap? = mockFile(name)?.let { BitmapFactory.decodeFile(it.absolutePath) }

    /** Length of an audio or video file of the mock folder in milliseconds, or null. */
    fun mockMediaDurationMs(name: String): Long? = mockFile(name)?.let { file ->
        mediaInfo(file) { it.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() }
    }

    /** Width, height and frame count of a mock video, or null. */
    fun mockVideoInfo(file: File): Triple<Int, Int, Int>? = if (!mockActive()) null else mediaInfo(file) { retriever ->
        val width = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull()
        val height = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull()
        val frames = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toIntOrNull()
        if (width != null && height != null) Triple(width, height, frames ?: 0) else null
    }

    /** The first frame of a mock video, or null. */
    fun mockVideoThumbnail(file: File): Bitmap? = if (!mockActive()) null else mediaInfo(file) { it.getFrameAtTime(0) }

    private fun <T> mediaInfo(file: File, read: (MediaMetadataRetriever) -> T?): T? {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(file.absolutePath)
            read(retriever)
        } catch (_: Exception) {
            null
        } finally {
            runCatching { retriever.release() }
        }
    }

    fun activeLocaleOverride(): String? = if (BuildConfig.DEBUG) localeOverride else null

    fun activeVibeVoiceTranscript(): String? = if (BuildConfig.DEBUG) vibeVoiceTranscript else null

    fun activeTranslatorUtterance(): String? = if (BuildConfig.DEBUG) translatorUtterance else null

    /** [liveCameraFramePath], else in mock mode the mock folder's live_camera_frame.png. */
    fun activeLiveCameraFramePath(): String? =
        if (BuildConfig.DEBUG) liveCameraFramePath ?: mockFile("live_camera_frame.png")?.absolutePath else null

    fun activeLiveCameraTranscript(): String? = if (BuildConfig.DEBUG) liveCameraTranscript else null

    fun autoVariationDisabled(): Boolean = BuildConfig.DEBUG && disableAutoVariation

    /**
     * Provides [layoutDirection] to [content]. In debug builds it also applies [localeOverride] live:
     * LocalContext/LocalConfiguration/LocalResources resolve the override language so every
     * stringResource re-resolves without recreating the activity. The provider is always present in
     * debug builds (the tree shape never changes when the override toggles), so screen state survives.
     * Release builds (BuildConfig.DEBUG == false) only get the plain layout-direction provider.
     */
    @Composable
    fun LocaleOverrideProvider(activity: Context, layoutDirection: LayoutDirection, content: @Composable () -> Unit) {
        if (!BuildConfig.DEBUG) {
            CompositionLocalProvider(LocalLayoutDirection provides layoutDirection, content = content)
            return
        }
        val override = localeOverride
        val baseContext = LocalContext.current
        val baseConfiguration = LocalConfiguration.current
        val baseResources = LocalResources.current
        val localized = remember(override, baseConfiguration) { override?.let { localizedContext(activity, it) } }
        SideEffect {
            if (override != null) Locale.setDefault(localeFor(override))
        }
        val direction = when {
            override == null -> layoutDirection
            isRtl(override) -> LayoutDirection.Rtl
            else -> LayoutDirection.Ltr
        }
        CompositionLocalProvider(
            LocalContext provides (localized?.first ?: baseContext),
            LocalConfiguration provides (localized?.second ?: baseConfiguration),
            LocalResources provides (localized?.first?.resources ?: baseResources),
            LocalLayoutDirection provides direction,
            content = content
        )
    }

    private val rtlLanguages = setOf("ar", "fa", "he", "iw", "ur")

    fun isRtl(languageCode: String): Boolean = languageCode in rtlLanguages

    /** Same platform mapping as LocaleHelper: Hebrew resources resolve through the legacy "iw" code. */
    fun localeFor(languageCode: String): Locale = when (languageCode) {
        "he" -> Locale("iw")
        else -> Locale.forLanguageTag(languageCode)
    }

    /**
     * A context whose resources resolve [languageCode], still wrapping [base] (the activity) so
     * code that unwraps LocalContext to the activity keeps working.
     */
    fun localizedContext(base: Context, languageCode: String): Pair<Context, Configuration> {
        val locale = localeFor(languageCode)
        val config = Configuration(base.resources.configuration).apply {
            setLocale(locale)
            setLocales(LocaleList(locale))
            setLayoutDirection(locale)
        }
        val wrapper = ContextThemeWrapper(base, base.theme).apply { applyOverrideConfiguration(config) }
        return wrapper to Configuration(wrapper.resources.configuration)
    }
}
