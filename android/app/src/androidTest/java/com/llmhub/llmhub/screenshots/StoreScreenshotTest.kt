package com.llmhub.llmhub.screenshots

import android.Manifest
import android.app.Activity
import android.app.Instrumentation
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.util.Log
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.SemanticsNodeInteraction
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isEnabled
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performSemanticsAction
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.text.AnnotatedString
import androidx.core.content.FileProvider
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ActivityScenario
import androidx.test.espresso.intent.Intents
import androidx.test.espresso.intent.Intents.intending
import androidx.test.espresso.intent.matcher.IntentMatchers.hasAction
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.By
import androidx.test.uiautomator.UiDevice
import com.llmhub.llmhub.LlmHubApplication
import com.llmhub.llmhub.MainActivity
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.BgRemovalModels
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.GgufLayerLimits
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.ModelPreferences
import com.llmhub.llmhub.data.defaultConfigForModel
import com.llmhub.llmhub.data.ThemeMode
import com.llmhub.llmhub.data.ThemePreferences
import com.llmhub.llmhub.debug.ScreenshotHooks
import com.llmhub.llmhub.imagegen.ModelType
import com.llmhub.llmhub.imagegen.StableDiffusionHelper
import com.llmhub.llmhub.utils.LocaleHelper
import com.llmhub.llmhub.videogen.VideoGenBackend
import com.llmhub.llmhub.videogen.VideoGenEngine
import com.llmhub.llmhub.videogen.VideoGenFormats
import com.llmhub.llmhub.viewmodels.ModelDownloadViewModel
import com.llmhub.llmhub.viewmodels.liveTranslatorLanguages
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.FixMethodOrder
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import org.hamcrest.CoreMatchers.anyOf
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Play Store screenshots with real on-device results (Device Farm: Galaxy S25 / Galaxy Tab S11).
 *
 * Each feature is run once in English, then the same screen is re-captured in every app language
 * through the debug-only [ScreenshotHooks.localeOverride] (no activity recreation, results stay).
 *
 * Opt-in: `am instrument -e store_screenshots true -e class com.llmhub.llmhub.screenshots.StoreScreenshotTest#<method>`.
 * Output: `<external files>/store_screenshots/<lang>/<NN>_<feature>.png`, failures as
 * `store_screenshots/debug_<feature>_failure.png`. Logcat tag `StoreScreenshots`, `SHOT_OK <feature> <lang>`.
 *
 * Optional args: `langs` (comma list, default every app language), `llm_model` (default LFM-2.5 1.2B Instruct (Q4_0)),
 * `image_steps` (20), `image_seed`, `video_model` (substring), `video_backend`
 * (NPU/GPU/CPU), `video_steps` (8), `video_width`/`video_height`/`video_frames` (GGUF only; 512/320/25),
 * `video_seed` (42).
 * s07 translator (conversation mode, LFM3 Omni): `translate_to` (default ja), `translator_utterance` (the phrase the
 * bottom person "says"), `translator_face_to_face` (true/false, default the app's own), `translator_mode=text` for the
 * older text-mode shot with `llm_model`.
 * s08 Live Camera (LFM3 Omni): `live_camera_frame` (an image path on the device, e.g. /sdcard/Download/x.jpg or
 * /data/local/tmp/x.jpg, read through the shell and shown instead of the camera; without it the real camera is used),
 * `live_camera_question` (the user's turn).
 * s09 flash streaming (AI Chat): `flash_model` (default Inkling-2-Mini (UD-Q2_K_XL, GGUF)), `flash_prompt`.
 * s10 Background Remover: `bg_input` (an image path on the device; default the bundled sample), `bg_model` (default ormbg 1024).
 *
 * Mock mode: `-e mock_dir /sdcard/Download/llmhub_mock` (a folder on the device, copied into the app's files through the
 * shell). s01 to s10 then download, load and run no model: each feature shows the folder's result as if its model had
 * made it (debug-only [ScreenshotHooks.mockDir]), with the model listed as downloaded and shown as loaded
 * ([ScreenshotHooks.mockModels]). Files: image.png (s02), video.mp4 + video_input.png (+ optional video.json
 * {"elapsed_seconds": n}) (s03), music.wav (s04), upscale_input.png + upscale_output.png (s05), vibevoice.json (s06),
 * live_translator.json (s07, one entry per app language), live_camera.json + live_camera_frame.png (s08),
 * chat_mock.json (s09), bg_output.png (s10, the cut-out of bg_input; without it s10 runs its model). s01 only lists
 * its model as downloaded (the request is not sent); s00 runs as without it.
 *
 * Methods run in name order; s02 (image) saves the image that s05 (upscale) uses.
 */
@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class StoreScreenshotTest {

    @get:Rule
    val compose = createEmptyComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val args = InstrumentationRegistry.getArguments()
    private val ctx: Context = instrumentation.targetContext
    private val device: UiDevice = UiDevice.getInstance(instrumentation)

    private var scenario: ActivityScenario<MainActivity>? = null
    private lateinit var activity: MainActivity

    private val outRoot: File by lazy {
        File(ctx.getExternalFilesDir(null), "store_screenshots").apply { mkdirs() }
    }
    private val languages: List<String> by lazy {
        args.getString("langs")?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() } ?: ALL_LANGUAGES
    }
    private val llmName: String get() = args.getString("llm_model") ?: DEFAULT_LLM

    /** Mock mode (`-e mock_dir <device folder>`): the folder copied into the app's files, or null without the argument. */
    private val mockDir: File? by lazy { args.getString("mock_dir")?.let(::copyMockDir) }

    @Before
    fun setUp() {
        assumeTrue("Enable explicitly with -e store_screenshots true", args.getString("store_screenshots") == "true")
        runBlocking {
            ThemePreferences(ctx).setIsPremium(true)
            ThemePreferences(ctx).setAppLanguage("en")
            // The store deck is dark: the app's own theme is dark whatever the device's system theme is.
            ThemePreferences(ctx).setThemeMode(ThemeMode.DARK)
        }
        instrumentation.runOnMainSync { LocaleHelper.applyLocale(ctx.applicationContext, "en") }
        Locale.setDefault(Locale.ENGLISH)
        val permissions = buildList {
            add(Manifest.permission.RECORD_AUDIO)
            add(Manifest.permission.CAMERA)
            if (Build.VERSION.SDK_INT >= 33) add(Manifest.permission.POST_NOTIFICATIONS)
        }
        for (permission in permissions) {
            runCatching { instrumentation.uiAutomation.grantRuntimePermission(ctx.packageName, permission) }
                .onFailure { Log.w(TAG, "grant $permission failed: ${it.message}") }
        }
        runCatching { device.setOrientationPortrait() }.onFailure { Log.w(TAG, "setOrientationPortrait: ${it.message}") }
        runCatching { device.freezeRotation() }
        instrumentation.runOnMainSync {
            ScreenshotHooks.localeOverride = null
            ScreenshotHooks.vibeVoiceTranscript = null
            ScreenshotHooks.translatorUtterance = null
            ScreenshotHooks.liveCameraFramePath = null
            ScreenshotHooks.liveCameraTranscript = null
            ScreenshotHooks.mockDir = null
            ScreenshotHooks.mockModels = emptySet()
            ScreenshotHooks.disableAutoVariation = true
        }
        Log.i(TAG, "device=${Build.MANUFACTURER} ${Build.MODEL} soc=${soc()} qualcommNpu=${DeviceInfo.isQualcommNpuSupported()} " +
            "display=${device.displayWidth}x${device.displayHeight} langs=$languages")
    }

    @After
    fun tearDown() {
        instrumentation.runOnMainSync {
            ScreenshotHooks.localeOverride = null
            ScreenshotHooks.vibeVoiceTranscript = null
            ScreenshotHooks.translatorUtterance = null
            ScreenshotHooks.liveCameraFramePath = null
            ScreenshotHooks.liveCameraTranscript = null
            ScreenshotHooks.mockDir = null
            ScreenshotHooks.mockModels = emptySet()
            ScreenshotHooks.disableAutoVariation = false
        }
        Locale.setDefault(Locale.ENGLISH)
        runCatching { scenario?.close() }
        scenario = null
        runCatching { device.unfreezeRotation() }
    }

    // ---------------------------------------------------------------------------------------------
    // Features
    // ---------------------------------------------------------------------------------------------

    @Test
    fun s00_home() {
        runFeature("home") {
            launchApp()
            sleep(2_000) // entrance animations
            captureAllLanguages("00_home", settleMs = 800)
        }
    }

    @Test
    fun s01_vibecode() {
        runFeature("vibecode") {
            val llm = llmName
            val project = File(ctx.filesDir, "vibe_demo").apply { deleteRecursively(); mkdirs() }
            File(project, "index.html").writeText(VIBE_SKELETON)
            ctx.getSharedPreferences("vibe_coder_prefs", Context.MODE_PRIVATE).edit().clear()
                .putString("selected_model_name", llm)
                .putString("selected_backend", "CPU")
                .putString("selected_backend_$llm", "CPU")
                .putBoolean("enable_thinking", false)
                .putBoolean("enable_thinking_$llm", false)
                .putInt("max_tokens_$llm", 8192)
                .putBoolean("codex_enabled", false)
                .putString("last_opened_folder_uri", project.absolutePath)
                .commit()

            // The request is never sent, so mock mode only lists the model as downloaded (nothing is downloaded).
            if (mockDir != null) useMock(llm)
            launchApp()
            if (mockDir == null) ensureDownloaded(llm, timeoutMin = 25)
            openFeature(R.string.feature_vibe_coder)

            val chatInput = waitForChatInput(str(R.string.vibe_coder_ask_ai_edit))
            // Editor and chat box only: the request is typed but not sent (no generation).
            // Mock mode: the request is prompts.json's vibecode_android for the language each shot is drawn in.
            var typed = mockPrompt("vibecode_android", "en") ?: VIBE_PROMPT
            chatInput.performTextInput(typed)
            hideKeyboard()
            sleep(1_500)
            captureAllLanguages("01_vibecode", settleMs = 800) { lang ->
                mockPrompt("vibecode_android", lang)?.let { typed = replaceFieldText(typed, it) }
            }
        }
    }

    @Test
    fun s02_imageGeneration() {
        runFeature("image") {
            val useNpu = DeviceInfo.isQualcommNpuSupported()
            val model = if (useNpu) ModelData.models.first { it.name.startsWith("Absolute Reality (NPU") }
            else ModelData.models.first { it.name == "Absolute Reality (CPU)" }
            Log.i(TAG, "image model=${model.name} mock=${mockDir != null}")

            if (mockDir != null) {
                useMock(model.name)
                launchApp()
            } else {
                launchApp()
                ensureDownloaded(model.name, timeoutMin = 25)
            }

            val sdModels = runBlocking { StableDiffusionHelper(ctx).listModels() }
            val wantedType = if (useNpu) ModelType.QNN_NPU else ModelType.MNN_CPU
            val sdModel = sdModels.firstOrNull { it.type == wantedType && it.path.contains(model.name.replace(" ", "_")) }
                ?: sdModels.firstOrNull { it.type == wantedType }
                ?: throw AssertionError("Downloaded SD model not found by StableDiffusionHelper: $sdModels")
            ctx.getSharedPreferences("image_generator_prefs", Context.MODE_PRIVATE).edit()
                .putInt("iterations", intArg("image_steps", 20))
                .putInt("seed", intArg("image_seed", 20251))
                .putInt("image_width", 512)
                .putInt("image_height", 512)
                .putString("last_model_path", sdModel.path)
                .putBoolean("use_gpu", false)
                .commit()

            openFeature(R.string.feature_image_generator)
            val field = waitForNode("prompt field", hasSetTextAction(), 60_000)
            field.performTextInput(IMAGE_PROMPT)
            hideKeyboard()
            clickFirst(hasText(str(R.string.image_generator_generate)) and hasClickAction() and isEnabled(), scroll = true)

            val success = hasText(str(R.string.image_generator_success))
            val generate = hasText(str(R.string.image_generator_generate)) and hasClickAction() and isEnabled()
            waitForResult("image generated", timeoutMs = 25 * MIN, done = { exists(success) }, idle = { exists(generate) })
            sleep(1_500)
            if (mockDir == null) saveUpscaleInput()
            scrollIntoView(hasText(str(R.string.image_generator_save)) and hasClickAction())
            hideKeyboard()
            captureAllLanguages("02_image", settleMs = 800)
        }
    }

    @Test
    fun s03_videoGeneration() {
        runFeature("video") {
            val pick = args.getString("video_model")
            val model = when {
                pick != null -> ModelData.videoGenerationModels.first { pick in it.name }
                else -> ModelData.videoGenerationModels.firstOrNull { it.modelFormat == VideoGenFormats.QNN }
                    ?: ModelData.videoGenerationModels.first { it.name.contains("(Q4_0)") }
            }
            val supported = VideoGenEngine.supportedBackends(model)
            val backend = args.getString("video_backend")?.let { VideoGenBackend.valueOf(it) }?.takeIf { it in supported }
                ?: supported.first()
            Log.i(TAG, "video model=${model.name} backend=$backend fixedShape=${VideoGenEngine.fixedShape(model)} mock=${mockDir != null}")
            ctx.getSharedPreferences("video_generator_prefs", Context.MODE_PRIVATE).edit()
                .putString("last_model", model.name)
                .putString("backend_${model.name}", backend.name)
                .putInt("steps", intArg("video_steps", 8))
                .putInt("width", intArg("video_width", 512))
                .putInt("height", intArg("video_height", 320))
                .putInt("num_frames", intArg("video_frames", 25))
                .putInt("fps", 24)
                .putLong("seed", intArg("video_seed", 42).toLong())
                .commit()

            if (mockDir != null) {
                // The mock video's first frame (video_input.png) is set by the app; Generate "loads" and returns video.mp4.
                useMock(model.name)
                launchApp()
                openFeature(R.string.feature_video_generator)
            } else {
                launchApp()
                ensureDownloaded(model.name, timeoutMin = 60)
                openFeature(R.string.feature_video_generator)
                loadModelFromSettingsSheet("video", loadTimeoutMs = 15 * MIN)
            }

            val field = waitForNode("prompt field", hasSetTextAction(), 60_000)
            var typed = args.getString("video_prompt") ?: mockPrompt("video_android", "en")
                ?: if (mockDir != null) MOCK_VIDEO_PROMPT else VIDEO_PROMPT
            field.performTextInput(typed)
            hideKeyboard()
            clickFirst(hasText(str(R.string.video_generator_generate)) and hasClickAction() and isEnabled(), scroll = true)

            val resultTitle = hasText(str(R.string.video_generator_result_title))
            val generate = hasText(str(R.string.video_generator_generate)) and hasClickAction() and isEnabled()
            waitForResult("video generated", timeoutMs = 45 * MIN, done = { exists(resultTitle) }, idle = { exists(generate) })
            scrollIntoView(hasText(str(R.string.video_generator_save)) and hasClickAction())
            hideKeyboard()
            sleep(4_000) // VideoView prepare + first loop
            // Mock mode: the description is prompts.json's video_android for the language each shot is drawn in.
            captureAllLanguages("03_video", settleMs = 1_500) { lang ->
                if (args.getString("video_prompt") == null) mockPrompt("video_android", lang)?.let {
                    typed = replaceFieldText(typed, it)
                    // A longer or shorter description moves the page: keep Save at the bottom edge as in English.
                    scrollIntoView(hasText(localizedStr(lang, R.string.video_generator_save)) and hasClickAction())
                    Thread.sleep(500)
                }
            }
        }
    }

    @Test
    fun s04_musicGeneration() {
        runFeature("music") {
            val model = ModelData.musicGenerationModels.first { it.name == "SoundGen Quick (LiteRT)" }
            ctx.getSharedPreferences("music_generator_prefs", Context.MODE_PRIVATE).edit()
                .putString("selected_model_name", model.name)
                .commit()

            if (mockDir != null) useMock(model.name)
            launchApp()
            if (mockDir == null) ensureDownloaded(model.name, timeoutMin = 20)
            openFeature(R.string.feature_music_generator)

            clickFirst(hasText(MUSIC_PRESET) and hasClickAction())
            hideKeyboard()
            clickFirst(hasText(str(R.string.generate_music)) and hasClickAction() and isEnabled(), scroll = true)

            val generate = hasText(str(R.string.generate_music)) and hasClickAction() and isEnabled()
            waitForResult("music track", timeoutMs = 15 * MIN,
                done = { exists(hasContentDescription("Play") and hasClickAction()) }, idle = { exists(generate) })
            sleep(2_000)
            hideKeyboard()
            // Mock mode: the prompt field follows the language each shot is drawn in (prompts.json "music"); the
            // finished track's title follows it in the app's Debug mock code.
            var typed = MUSIC_PRESET
            captureAllLanguages("04_music", settleMs = 800) { lang ->
                mockPrompt("music", lang)?.let { typed = replaceFieldText(typed, it) }
            }
        }
    }

    @Test
    fun s05_imageUpscale() {
        runFeature("upscale") {
            val model = ModelData.upscalerModels.first { it.name == "Real-ESRGAN General x4v3 (GPU/CPU)" }
            val mock = mockDir
            if (mock != null) useMock(model.name)
            launchApp()
            if (mock == null) ensureDownloaded(model.name, timeoutMin = 10)
            val safeName = model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
            val modelFile = File(ctx.filesDir, "upscaler_models/$safeName/upscaler.tflite")
            if (mock == null) check(modelFile.isFile) { "Upscaler not found at $modelFile" }
            ctx.getSharedPreferences("image_upscale_prefs", Context.MODE_PRIVATE).edit()
                .putString("last_model_path", modelFile.absolutePath)
                .commit()

            val input = if (mock != null) mockFile("upscale_input.png") else upscaleInputFile()
            val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", input)
            Intents.init()
            try {
                intending(hasAction(Intent.ACTION_GET_CONTENT)).respondWith(
                    Instrumentation.ActivityResult(
                        Activity.RESULT_OK,
                        Intent().setData(uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    )
                )
                openFeature(R.string.feature_image_upscale)
                clickFirst(hasText(str(R.string.image_upscale_select_image)) and hasClickAction())
                val upscale = hasText(str(R.string.image_upscale_button)) and hasClickAction() and isEnabled()
                waitUntil("input image loaded", timeoutMs = 30_000) { exists(upscale) }
                clickFirst(upscale)
                waitUntil("image upscaled", timeoutMs = 10 * MIN) {
                    exists(hasText(str(R.string.image_upscale_save)) and hasClickAction())
                }
            } finally {
                Intents.release()
            }
            sleep(1_500)
            captureAllLanguages("05_upscale", settleMs = 800)
        }
    }

    @Test
    fun s06_vibeVoice() {
        runFeature("vibevoice") {
            val llm = llmName
            ctx.getSharedPreferences("vibevoice_prefs", Context.MODE_PRIVATE).edit()
                .putString("selected_model_name", llm)
                .putString("selected_voice_model_name", ASR_MODEL)
                .putString("selected_backend", "CPU")
                .remove("selected_npu_device_id")
                .putString("selected_asr_backend", "CPU")
                .commit()

            if (mockDir != null) {
                // The app shows vibevoice.json's turn (heard + reply) with the model loaded and the orb idle.
                // The orb draws every frame, so Compose never idles here: wait and capture through UiAutomator.
                // The turn is vibevoice.json's entry for the language each shot is drawn in.
                fun reply(lang: String) = mockEntry("vibevoice.json", lang).getString("reply").take(30)
                useMock(llm, ASR_MODEL)
                launchApp()
                openFeature(R.string.feature_vibevoice)
                withManualClock {
                    waitForUiText("vibevoice mock reply", reply("en"), timeoutMs = 60_000)
                    sleep(1_000)
                    captureAllLanguages("06_vibevoice", settleMs = 1_500, composeIdle = false) { lang ->
                        waitForUiText("vibevoice mock reply $lang", reply(lang), timeoutMs = 15_000)
                    }
                }
                return@runFeature
            }
            launchApp()
            // Both must be on disk before the screen opens: hasRequiredModels is computed in the VM init.
            ensureDownloaded(llm, timeoutMin = 20)
            ensureDownloaded(ASR_MODEL, timeoutMin = 10)
            instrumentation.runOnMainSync { ScreenshotHooks.vibeVoiceTranscript = VIBEVOICE_TRANSCRIPT }
            openFeature(R.string.feature_vibevoice)

            loadModelFromSettingsSheet("vibevoice", loadTimeoutMs = 10 * MIN)

            val globe = hasTestTag("vibevoice_globe")
            waitForNode("globe", globe, 60_000)
            clickFirst(globe)

            // Wait until the streamed reply has stopped changing.
            var last = ""
            var stableSince = System.currentTimeMillis()
            waitUntil("vibevoice reply", timeoutMs = 10 * MIN, pollMs = 2_000) {
                val text = textOf(hasTestTag("vibevoice_reply"))
                val now = System.currentTimeMillis()
                if (text != last) {
                    last = text
                    stableSince = now
                }
                text.length > 20 && now - stableSince >= 10_000
            }
            Log.i(TAG, "vibevoice reply: $last")
            hideKeyboard()
            captureAllLanguages("06_vibevoice", settleMs = 800)
        }
    }

    @Test
    fun s07_translator() {
        if (args.getString("translator_mode") == "text") {
            translatorTextMode()
            return
        }
        runFeature("translator") {
            val target = args.getString("translate_to") ?: "ja"
            val prefs = ctx.getSharedPreferences("live_translator_prefs", Context.MODE_PRIVATE).edit()
                .putBoolean("conversation_mode", true)
                .putString("selected_model_name", OMNI_MODEL)
                .putString("language_a", "en")
                .putString("language_b", target)
            args.getString("translator_face_to_face")?.let { prefs.putBoolean("face_to_face", it.toBoolean()) }
            if (mockDir != null) prefs.putBoolean("face_to_face", false)
            prefs.commit()

            if (mockDir != null) {
                // The app shows live_translator.json's entry for each app language as the capture switches language:
                // English at the bottom, the entry's language at the top, face to face off.
                val entries = mockJson("live_translator.json")
                fun expected(lang: String) = (entries.optJSONObject(lang) ?: entries.optJSONObject(lang.substringBefore('-'))
                    ?: entries.getJSONObject("en")).getString("reply")
                useMock(OMNI_MODEL, OMNI_PROJECTOR)
                launchApp()
                openFeature(R.string.feature_translator)
                val translation = hasTestTag("live_translator_translation")
                waitUntil("translator mock conversation", timeoutMs = 60_000) { textOf(translation) == expected("en") }
                sleep(1_000)
                hideKeyboard()
                captureAllLanguages("07_translator", settleMs = 800) { lang ->
                    waitUntil("translator mock $lang", timeoutMs = 15_000, pollMs = 250) { textOf(translation) == expected(lang) }
                }
                return@runFeature
            }

            launchApp()
            // Both must be on disk before the screen opens: the view model lists Omni only with its projector.
            ensureDownloaded(OMNI_MODEL, timeoutMin = 20)
            ensureDownloaded(OMNI_PROJECTOR, timeoutMin = 15)
            instrumentation.runOnMainSync {
                ScreenshotHooks.translatorUtterance = args.getString("translator_utterance") ?: TRANSLATOR_INPUT
            }
            openFeature(R.string.feature_translator)

            loadModelFromSettingsSheet("translator", loadTimeoutMs = 10 * MIN)

            val speak = hasTestTag("live_translator_speak_bottom")
            waitForNode("speak button", speak and isEnabled(), 60_000)
            clickFirst(speak and isEnabled())

            // The translation is written, then read out (when the target language is spoken); done when both finished.
            val translation = hasTestTag("live_translator_translation")
            val busy = hasText(str(R.string.live_translator_translating)) or hasText(str(R.string.live_translator_speaking))
            // A spoken target language gets its Play again button once the voice is made.
            val spoken = liveTranslatorLanguages.firstOrNull { it.code == target }?.speaks == true
            val voiced = hasContentDescription(str(R.string.live_translator_replay))
            var last = ""
            var stableSince = System.currentTimeMillis()
            waitUntil("translator reply", timeoutMs = 10 * MIN, pollMs = 2_000) {
                val text = textOf(translation)
                val now = System.currentTimeMillis()
                if (text != last) {
                    last = text
                    stableSince = now
                }
                text.isNotBlank() && text != "..." && (!spoken || exists(voiced)) && !exists(busy) &&
                    exists(speak and isEnabled()) && now - stableSince >= 6_000
            }
            Log.i(TAG, "translator reply: $last")
            hideKeyboard()
            captureAllLanguages("07_translator", settleMs = 800)
        }
    }

    /** The Translator's text mode (`-e translator_mode text`): types a phrase and translates it with [llmName]. */
    private fun translatorTextMode() {
        runFeature("translator") {
            val llm = llmName
            ctx.getSharedPreferences("live_translator_prefs", Context.MODE_PRIVATE).edit()
                .putBoolean("conversation_mode", false)
                .commit()
            ctx.getSharedPreferences("translator_prefs", Context.MODE_PRIVATE).edit()
                .putString("selected_model_name", llm)
                .putString("selected_backend", "CPU")
                .putString("source_lang", "en")
                .putString("target_lang", args.getString("translate_to") ?: "ja")
                .putBoolean("auto_detect", false)
                .putBoolean("vision_enabled", false)
                .putBoolean("audio_enabled", false)
                .commit()

            launchApp()
            ensureDownloaded(llm, timeoutMin = 20)
            openFeature(R.string.feature_translator)

            val field = waitForNode("input field", hasSetTextAction(), 60_000)
            field.performTextInput(TRANSLATOR_INPUT)
            hideKeyboard()
            val translate = hasText(str(R.string.translator_translate)) and hasClickAction()
            clickFirst(translate and isEnabled())
            sleep(3_000)
            waitUntil("translation", timeoutMs = 10 * MIN, pollMs = 2_000) {
                exists(translate) && exists(hasContentDescription("Copy"))
            }
            sleep(1_500)
            hideKeyboard()
            captureAllLanguages("07_translator", settleMs = 800)
        }
    }

    @Test
    fun s08_liveCamera() {
        runFeature("livecamera") {
            ctx.getSharedPreferences("live_camera_prefs", Context.MODE_PRIVATE).edit()
                .putString("selected_model_name", OMNI_MODEL)
                // Take turns: the orb tap starts the turn (hold to talk would need a held press).
                .putBoolean("live_conversation", false)
                .putBoolean("hold_to_talk", false)
                .commit()
            val frame = copyArgFile("live_camera_frame", "live_camera_frame")
            Log.i(TAG, "live camera frame: ${frame?.absolutePath ?: if (mockDir != null) "the mock frame" else "the camera"}")

            if (mockDir != null) {
                // The app shows live_camera_frame.png for the camera and live_camera.json's turn, model loaded.
                // The turn is live_camera.json's entry for the language each shot is drawn in.
                fun reply(lang: String) = mockEntry("live_camera.json", lang).getString("reply").take(30)
                frame?.let { instrumentation.runOnMainSync { ScreenshotHooks.liveCameraFramePath = it.absolutePath } }
                useMock(OMNI_MODEL, OMNI_PROJECTOR)
                launchApp()
                openFeature(R.string.feature_live_camera)
                // The orb draws every frame, so Compose never idles here: wait and capture through UiAutomator.
                withManualClock {
                    waitForUiText("live camera mock reply", reply("en"), timeoutMs = 60_000)
                    sleep(1_500)
                    captureAllLanguages("08_livecamera", settleMs = 1_500, composeIdle = false) { lang ->
                        waitForUiText("live camera mock reply $lang", reply(lang), timeoutMs = 15_000)
                    }
                }
                return@runFeature
            }

            launchApp()
            ensureDownloaded(OMNI_MODEL, timeoutMin = 20)
            ensureDownloaded(OMNI_PROJECTOR, timeoutMin = 15)
            instrumentation.runOnMainSync {
                ScreenshotHooks.liveCameraFramePath = frame?.absolutePath
                ScreenshotHooks.liveCameraTranscript = args.getString("live_camera_question") ?: LIVE_CAMERA_QUESTION
            }
            openFeature(R.string.feature_live_camera)

            loadModelFromSettingsSheet("livecamera", loadTimeoutMs = 10 * MIN)
            sleep(3_000) // a few frames buffered

            val orb = hasTestTag("live_camera_orb")
            waitForNode("orb", orb, 60_000)
            clickFirst(orb)

            var last = ""
            var stableSince = System.currentTimeMillis()
            waitUntil("live camera reply", timeoutMs = 10 * MIN, pollMs = 2_000) {
                val text = textOf(hasTestTag("live_camera_reply"))
                val now = System.currentTimeMillis()
                if (text != last) {
                    last = text
                    stableSince = now
                }
                text.length > 20 && now - stableSince >= 10_000
            }
            Log.i(TAG, "live camera reply: $last")
            hideKeyboard()
            captureAllLanguages("08_livecamera", settleMs = 800)
        }
    }

    @Test
    fun s09_flashStreaming() {
        runFeature("flashstreaming") {
            val chatMock = mockDir?.let { mockEntry("chat_mock.json", "en") }
            val name = chatMock?.getString("model_android") ?: args.getString("flash_model") ?: FLASH_MODEL
            val model = ModelData.models.firstOrNull { it.name == name }
                ?: throw AssertionError("Model '$name' is not in the catalog")
            // AI Chat's settings for this model (no scope): flash streaming on, on the CPU, thinking off.
            runBlocking {
                val prefs = ModelPreferences(ctx)
                val base = prefs.getModelConfig(model.name) ?: defaultConfigForModel(model)
                prefs.setModelConfig(model.name, base.copy(flashStreaming = true, backend = "CPU", deviceId = null, enableThinking = false))
            }
            ctx.getSharedPreferences("chat_prefs", Context.MODE_PRIVATE).edit()
                .putString("selected_model_name", model.name)
                .putString("selected_backend", "CPU")
                .remove("selected_npu_device")
                .commit()

            if (chatMock != null) {
                // The app shows chat_mock.json's model as loaded; sending its prompt adds its reply with the token stats.
                useMock(model.name)
                launchApp()
                openByText(str(R.string.chat_now))
                val baseName = model.name.substringBefore(" (")
                val input = waitForNode("chat input", hasSetTextAction(), 60_000)
                waitUntil("${model.name} shown as loaded", timeoutMs = 30_000) { exists(hasText(baseName, substring = true)) }
                input.performTextInput(chatMock.getString("prompt"))
                clickFirst(hasContentDescription(str(R.string.send)) and hasClickAction() and isEnabled())
                hideKeyboard()
                val replyStart = chatMock.getString("reply").lineSequence().first().take(30)
                waitUntil("chat mock reply", timeoutMs = 60_000) {
                    exists(hasText(replyStart, substring = true)) && exists(hasText("tok/sec", substring = true))
                }
                sleep(1_500)
                hideKeyboard()
                check(exists(hasText(baseName, substring = true))) { "model name not shown after the reply" }
                // The prompt and the reply are chat_mock.json's entry for the language each shot is drawn in.
                fun replyStart(lang: String) =
                    mockEntry("chat_mock.json", lang).getString("reply").lineSequence().first().replace("*", "").take(30)
                fun promptStart(lang: String) = mockEntry("chat_mock.json", lang).getString("prompt").take(30)
                captureAllLanguages("09_flashstreaming", settleMs = 800) { lang ->
                    waitUntil("chat mock $lang", timeoutMs = 15_000, pollMs = 250) {
                        exists(hasText(replyStart(lang), substring = true)) && exists(hasText(promptStart(lang), substring = true))
                    }
                }
                return@runFeature
            }

            launchApp()
            ensureDownloaded(model.name, timeoutMin = 90)
            check(GgufLayerLimits.isMoe(ctx, model)) { "${model.name} is not a MoE model: flash streaming does not apply" }
            openByText(str(R.string.chat_now))

            val baseName = model.name.substringBefore(" (")
            val loading = hasText(str(R.string.model_loading), substring = true)
            val loaded = { exists(hasText(baseName, substring = true)) && !exists(loading) }
            waitUntil("chat screen", timeoutMs = 30_000) { exists(hasSetTextAction()) }
            sleep(2_000)
            if (!loaded() && !exists(loading)) {
                clickFirst(hasContentDescription(str(R.string.feature_settings_title)) and hasClickAction())
                val load = hasText(str(R.string.load_model)) and hasClickAction()
                waitUntil("chat load button", timeoutMs = 60_000) { exists(load) || exists(hasText(str(R.string.unload_model))) }
                Log.i(TAG, "flash streaming switch shown: ${exists(hasText(str(R.string.flash_streaming_title)))}")
                if (exists(load)) clickFirst(load and isEnabled(), scroll = true) else device.pressBack()
            }
            sleep(5_000)
            waitUntil("${model.name} loaded", timeoutMs = 20 * MIN, pollMs = 2_000) { loaded() }
            val saved = runBlocking { ModelPreferences(ctx).getModelConfig(model.name) }
            check(saved?.flashStreaming == true) { "flash streaming is off in AI Chat's settings for ${model.name}" }
            Log.i(TAG, "loaded ${model.name} with flash streaming on")

            val input = waitForNode("chat input", hasSetTextAction(), 60_000)
            input.performTextInput(args.getString("flash_prompt") ?: FLASH_PROMPT)
            clickFirst(hasContentDescription(str(R.string.send)) and hasClickAction() and isEnabled())
            hideKeyboard()

            // Generating while the stop button shows; done once it is gone and the reply stops changing.
            val stop = hasContentDescription(str(R.string.cancel_generation))
            waitUntil("generation started", timeoutMs = 5 * MIN, pollMs = 1_000) { exists(stop) }
            waitUntil("flash streaming reply", timeoutMs = 45 * MIN, pollMs = 5_000) { !exists(stop) }
            sleep(3_000)
            hideKeyboard()
            check(exists(hasText(baseName, substring = true))) { "model name not shown after the reply" }
            captureAllLanguages("09_flashstreaming", settleMs = 800)
        }
    }

    @Test
    fun s10_backgroundRemover() {
        runFeature("bgremover") {
            val modelName = args.getString("bg_model") ?: BgRemovalModels.ORMBG_NAME
            ctx.getSharedPreferences("bg_removal_prefs", Context.MODE_PRIVATE).edit()
                .putString("model", modelName)
                .commit()
            val input = copyArgFile("bg_input", "bg_input") ?: bundledSample()
            // Mock mode: the model is listed as downloaded and Remove Background shows bg_output.png (nothing is run).
            val mock = mockDir?.takeIf { File(it, "bg_output.png").isFile }
            Log.i(TAG, "background remover input: ${input.absolutePath} mock=${mock != null}")

            if (mock != null) useMock(modelName)
            launchApp()
            if (mock == null) ensureDownloaded(modelName, timeoutMin = 10)

            val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", input)
            Intents.init()
            try {
                // The photo picker (PickVisualMedia) as on this device: system picker, Play's backport or documents.
                intending(
                    anyOf(
                        hasAction(MediaStore.ACTION_PICK_IMAGES),
                        hasAction("androidx.activity.result.contract.action.PICK_IMAGES"),
                        hasAction(Intent.ACTION_OPEN_DOCUMENT),
                        hasAction(Intent.ACTION_GET_CONTENT)
                    )
                ).respondWith(
                    Instrumentation.ActivityResult(
                        Activity.RESULT_OK,
                        Intent().setData(uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    )
                )
                openFeature(R.string.feature_bg_removal)
                clickFirst(hasText(str(R.string.image_inpainting_pick_photo)) and hasClickAction(), timeoutMs = 60_000)
                val remove = hasText(str(R.string.bg_removal_remove)) and hasClickAction() and isEnabled()
                waitUntil("input photo loaded", timeoutMs = 60_000) { exists(remove) }
                clickFirst(remove)
                val save = hasText(str(R.string.image_inpainting_save)) and hasClickAction()
                waitForResult("background removed", timeoutMs = 10 * MIN, done = { exists(save) }, idle = { exists(remove) })
            } finally {
                Intents.release()
            }
            sleep(1_500)
            captureAllLanguages("10_bgremover", settleMs = 800)
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------------------------

    private fun runFeature(feature: String, body: () -> Unit) {
        val t0 = System.currentTimeMillis()
        Log.i(TAG, "FEATURE_START $feature")
        try {
            body()
            Log.i(TAG, "FEATURE_OK $feature in ${(System.currentTimeMillis() - t0) / 1000}s")
        } catch (t: Throwable) {
            Log.e(TAG, "FEATURE_FAILED $feature after ${(System.currentTimeMillis() - t0) / 1000}s", t)
            runCatching { instrumentation.runOnMainSync { ScreenshotHooks.localeOverride = null } }
            runCatching { device.takeScreenshot(File(outRoot, "debug_${feature}_failure.png")) }
            runCatching { dumpTree(feature) }
            throw t
        }
    }

    private fun launchApp() {
        scenario = ActivityScenario.launch(MainActivity::class.java)
        // Keep the screen on while this test's window is open (long generations outlast the screen timeout);
        // the flag goes away with the window, no device setting changes.
        scenario!!.onActivity {
            activity = it
            it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        sleep(1_500)
        dismissSystemDialogs()
        // In-app crash notice ("App closed unexpectedly" / OK) shown after a previous native crash.
        if (exists(hasText(str(R.string.crash_recovery_title)))) {
            Log.w(TAG, "dismissing crash notice")
            clickFirst(hasText(str(R.string.ok)) and hasClickAction())
        }
        waitUntil("premium unlocked", timeoutMs = 20_000) {
            (activity.application as LlmHubApplication).billingManager.isPremium.value
        }
        waitForNode("home", hasText(str(R.string.home_section_tools)), 30_000)
    }

    private fun dismissSystemDialogs() {
        for (label in listOf("Close app", "OK", "Wait")) {
            val obj = device.findObject(By.text(label).pkg("android")) ?: continue
            Log.w(TAG, "dismissing system dialog button '$label'")
            runCatching { obj.click() }
        }
    }

    private fun str(id: Int): String = activity.getString(id)

    private fun intArg(name: String, default: Int): Int = args.getString(name)?.toIntOrNull() ?: default

    private fun soc(): String =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE

    private fun sleep(ms: Long) = Thread.sleep(ms)

    private var lastLookupErrorLog = 0L

    private fun exists(matcher: SemanticsMatcher): Boolean =
        runCatching { compose.onAllNodes(matcher).fetchSemanticsNodes().isNotEmpty() }
            .onFailure { logLookupError(it) }
            .getOrDefault(false)

    private fun logLookupError(t: Throwable) {
        val now = System.currentTimeMillis()
        if (now - lastLookupErrorLog > 30_000) {
            lastLookupErrorLog = now
            Log.w(TAG, "semantics lookup failed: ${t.javaClass.simpleName}: ${t.message?.take(300)}")
        }
    }

    /** Compose + main-looper idle; never throws (a busy app only delays the capture). */
    private fun idle() {
        runCatching { compose.waitForIdle() }.onFailure { logLookupError(it) }
    }

    /**
     * Waits until UiAutomator sees [text] on screen, for screens where Compose never idles. Compose here runs on the
     * test's clock, which only moves when the test waits for idle, so each poll moves it on by a few frames instead.
     */
    private fun waitForUiText(what: String, text: String, timeoutMs: Long) {
        waitUntil(what, timeoutMs = timeoutMs, pollMs = 250) {
            repeat(4) { runCatching { compose.mainClock.advanceTimeByFrame() }.onFailure { logLookupError(it) } }
            // Compose's own semantics first: with the clock driven by the test this does not wait for idle, and it
            // sees the text as soon as it is composed. UiAutomator's view of the screen can lag behind it while the orb
            // animates (the text on screen, the lookup still empty), most on the S26 Ultra.
            runCatching {
                compose.onAllNodes(hasText(text, substring = true), useUnmergedTree = true)
                    .fetchSemanticsNodes(atLeastOneRootRequired = false).isNotEmpty()
            }.getOrDefault(false) || device.hasObject(By.textContains(text))
        }
    }

    /**
     * Runs [body] with the Compose test clock advanced only by the test (autoAdvance off), for screens whose orb asks
     * for a frame every frame. With autoAdvance on, every clock step waits for Compose to go idle, which such a screen
     * never does: each step then blocks until the idling timeout (ComposeNotIdleException), so a language's reply
     * could miss its 15 s wait. With it off, [waitForUiText]'s frame steps return at once and the screen keeps up.
     */
    private fun withManualClock(body: () -> Unit) {
        compose.mainClock.autoAdvance = false
        try {
            body()
        } finally {
            compose.mainClock.autoAdvance = true
        }
    }

    /** [res] as the app shows it in the app language [lang] (a ScreenshotHooks.localeOverride code). */
    private fun localizedStr(lang: String, res: Int): String {
        val locale = ScreenshotHooks.localeFor(lang)
        val config = android.content.res.Configuration(ctx.resources.configuration)
        config.setLocale(locale)
        config.setLocales(android.os.LocaleList(locale))
        return ctx.createConfigurationContext(config).getString(res)
    }

    private fun textOf(matcher: SemanticsMatcher): String = runCatching {
        compose.onAllNodes(matcher, useUnmergedTree = true).fetchSemanticsNodes().firstOrNull()
            ?.config?.getOrNull(SemanticsProperties.Text)?.joinToString("") { it.text }
    }.getOrNull().orEmpty()

    private fun waitUntil(what: String, timeoutMs: Long, pollMs: Long = 1_000, condition: () -> Boolean) {
        val start = System.currentTimeMillis()
        var lastLog = start
        while (true) {
            if (condition()) return
            val now = System.currentTimeMillis()
            if (now - start > timeoutMs) throw AssertionError("Timed out after ${timeoutMs / 1000}s waiting for $what")
            if (now - lastLog > 60_000) {
                Log.i(TAG, "still waiting for $what (${(now - start) / 1000}s)")
                lastLog = now
            }
            Thread.sleep(pollMs)
        }
    }

    /**
     * Waits for [done]. If the screen is back to its idle state ([idle], e.g. the Generate button is
     * enabled again) for 30 s without a result, the run failed: stop early instead of waiting out the timeout.
     */
    private fun waitForResult(what: String, timeoutMs: Long, done: () -> Boolean, idle: () -> Boolean) {
        val start = System.currentTimeMillis()
        var idleSince = 0L
        waitUntil(what, timeoutMs, pollMs = 2_000) {
            if (done()) return@waitUntil true
            val now = System.currentTimeMillis()
            if (now - start > 15_000 && idle()) {
                if (idleSince == 0L) idleSince = now
                if (now - idleSince > 30_000) throw AssertionError("$what: screen went idle without a result")
            } else {
                idleSince = 0L
            }
            false
        }
    }

    private fun waitForNode(what: String, matcher: SemanticsMatcher, timeoutMs: Long): SemanticsNodeInteraction {
        waitUntil(what, timeoutMs) { exists(matcher) }
        return compose.onAllNodes(matcher).onFirst()
    }

    /** Clicks the first node matching [matcher], retrying flaky taps (recomposition, animations). */
    private fun clickFirst(matcher: SemanticsMatcher, scroll: Boolean = false, timeoutMs: Long = 30_000) {
        val start = System.currentTimeMillis()
        var lastError: Throwable? = null
        while (System.currentTimeMillis() - start < timeoutMs) {
            try {
                val node = compose.onAllNodes(matcher).onFirst()
                if (scroll) runCatching { node.performScrollTo() }
                node.performClick()
                idle()
                return
            } catch (t: Throwable) {
                lastError = t
                Thread.sleep(1_000)
            }
        }
        throw AssertionError("Could not click $matcher", lastError)
    }

    private fun scrollIntoView(matcher: SemanticsMatcher) {
        runCatching { compose.onAllNodes(matcher).onFirst().performScrollTo() }
            .onFailure { Log.w(TAG, "scrollIntoView failed: ${it.message}") }
        idle()
    }

    /** Opens a Home tool card by its title, scrolling the Home list when needed. */
    private fun openFeature(titleRes: Int) = openByText(str(titleRes))

    /** Opens the Home card holding [title] (a tool's title, or AI Chat's "Chat Now"). */
    private fun openByText(title: String) {
        val card = hasText(title) and hasClickAction()
        waitUntil("home list", timeoutMs = 30_000) { exists(hasScrollToNodeAction()) }
        if (!exists(card)) {
            runCatching { compose.onAllNodes(hasScrollToNodeAction()).onFirst().performScrollToNode(hasText(title)) }
        }
        runCatching { compose.onAllNodes(card).onFirst().performScrollTo() }
        clickFirst(card)
        waitUntil("$title screen", timeoutMs = 30_000) { !exists(hasText(str(R.string.home_section_tools))) }
        sleep(1_500)
    }

    /** Opens the screen's settings sheet (top bar Tune icon), loads the model and closes the sheet. */
    private fun loadModelFromSettingsSheet(feature: String, loadTimeoutMs: Long) {
        val settings = hasContentDescription(str(R.string.feature_settings_title)) and hasClickAction()
        val load = hasText(str(R.string.load_model)) and hasClickAction()
        val reload = hasText(str(R.string.reload_model))
        val loading = hasText(str(R.string.model_loading), substring = true)
        waitUntil("$feature settings button", timeoutMs = 60_000) { exists(settings) }
        clickFirst(settings)
        waitUntil("$feature load button", timeoutMs = 60_000) { exists(load) || exists(reload) }
        if (!exists(reload)) {
            clickFirst(load and isEnabled(), scroll = true)
            sleep(5_000)
            val start = System.currentTimeMillis()
            waitUntil("$feature model loaded", timeoutMs = loadTimeoutMs, pollMs = 2_000) {
                if (exists(reload)) return@waitUntil true
                // Back to an enabled Load button without the loading spinner = the load failed.
                if (System.currentTimeMillis() - start > 20_000 && !exists(loading) && exists(load and isEnabled())) {
                    throw AssertionError("$feature model failed to load")
                }
                false
            }
        }
        sleep(1_000)
        device.pressBack() // close the bottom sheet
        waitUntil("$feature settings sheet closed", timeoutMs = 20_000) { !exists(reload) }
        sleep(1_000)
    }

    /** The VibeCoder chat input: by placeholder, else the empty text field (the editor holds the file). */
    private fun waitForChatInput(hint: String): SemanticsNodeInteraction {
        val byHint = hasSetTextAction() and hasText(hint, substring = true)
        val emptyField = hasSetTextAction() and SemanticsMatcher("empty editable text") {
            it.config.getOrNull(SemanticsProperties.EditableText)?.text?.isEmpty() == true
        }
        // Fallback only once the editor shows the opened file, so the empty field is the chat input.
        val editorWithFile = hasSetTextAction() and hasText("<title>Coffee Shop</title>", substring = true)
        waitUntil("vibecode chat input", timeoutMs = 120_000) {
            exists(byHint) || (exists(editorWithFile) && exists(emptyField))
        }
        sleep(1_000)
        return compose.onAllNodes(if (exists(byHint)) byHint else emptyField).onFirst()
    }

    /** ActivityScenario tracks recreation; keep [activity] pointing at the live instance. */
    private fun refreshActivity() {
        scenario?.onActivity {
            activity = it
            it.window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun hideKeyboard() {
        refreshActivity()
        instrumentation.runOnMainSync {
            runCatching {
                val window = activity.window
                WindowCompat.getInsetsController(window, window.decorView).hide(WindowInsetsCompat.Type.ime())
                activity.currentFocus?.clearFocus()
            }
        }
        idle()
        Thread.sleep(500)
    }

    /**
     * Downloads [name] through the app's own ModelDownloadViewModel (same files/extraction as the
     * Models screen) and waits for it. Interrupted downloads are resumed.
     */
    private fun ensureDownloaded(name: String, timeoutMin: Long) {
        refreshActivity()
        lateinit var vm: ModelDownloadViewModel
        instrumentation.runOnMainSync {
            vm = ViewModelProvider(activity, ViewModelProvider.AndroidViewModelFactory.getInstance(activity.application))[ModelDownloadViewModel::class.java]
        }
        waitUntil("model catalog", timeoutMs = 30_000) { vm.models.value.isNotEmpty() }
        fun current() = vm.models.value.firstOrNull { it.name == name }
            ?: throw AssertionError("Model '$name' is not in the catalog on this device (${soc()})")
        if (current().isDownloaded) {
            Log.i(TAG, "model ready: $name")
            return
        }
        val start = System.currentTimeMillis()
        var attempts = 0
        var lastLog = 0L
        while (true) {
            val model = current()
            if (model.isDownloaded) break
            if (!model.isDownloading && !model.isExtracting) {
                if (attempts >= 8) throw AssertionError("Download of $name failed after $attempts attempts")
                attempts++
                Log.i(TAG, "downloading $name (attempt $attempts, ${model.downloadedBytes / 1_000_000} MB on disk)")
                instrumentation.runOnMainSync { vm.downloadModel(model) }
                Thread.sleep(10_000)
                continue
            }
            val now = System.currentTimeMillis()
            if (now - start > timeoutMin * MIN) throw AssertionError("Download of $name timed out after $timeoutMin min")
            if (now - lastLog > 30_000) {
                Log.i(TAG, "download $name: ${model.downloadedBytes / 1_000_000}/${(model.totalBytes ?: model.sizeBytes) / 1_000_000} MB " +
                    "extracting=${model.isExtracting}")
                lastLog = now
            }
            Thread.sleep(5_000)
        }
        Log.i(TAG, "model downloaded: $name in ${(System.currentTimeMillis() - start) / 1000}s")
    }

    /**
     * Re-captures the current screen in every app language without leaving it, via the live locale
     * override. Files: store_screenshots/<lang>/<name>.png.
     */
    /**
     * [composeIdle] false: for screens that draw every frame (the voice orb), where Compose never idles. Each language
     * then waits for its own "Tap to start" label through UiAutomator instead of waiting for Compose.
     */
    private fun captureAllLanguages(
        name: String,
        settleMs: Long,
        composeIdle: Boolean = true,
        beforeShot: (lang: String) -> Unit = {}
    ) {
        try {
            for (lang in languages) {
                instrumentation.runOnMainSync { ScreenshotHooks.localeOverride = lang }
                if (composeIdle) {
                    idle()
                    Thread.sleep(settleMs)
                    idle()
                    beforeShot(lang)
                    idle()
                } else {
                    waitForUiText("$lang labels", localizedStr(lang, R.string.vibevoice_tap_to_start), timeoutMs = 15_000)
                    Thread.sleep(settleMs)
                    beforeShot(lang)
                }
                val dir = File(outRoot, lang).apply { mkdirs() }
                val file = File(dir, "$name.png")
                if (!device.takeScreenshot(file)) {
                    Thread.sleep(1_000)
                    check(device.takeScreenshot(file)) { "takeScreenshot failed for $name $lang" }
                }
                Log.i(TAG, "SHOT_OK ${name.substringAfter('_')} $lang ${file.absolutePath}")
            }
        } finally {
            instrumentation.runOnMainSync { ScreenshotHooks.localeOverride = null }
            Locale.setDefault(Locale.ENGLISH)
            idle()
        }
    }

    /**
     * Copies the device file named by the [arg] argument into the app's files (as [name] with its extension), through
     * the runner's shell when the app can't read it (/sdcard, /data/local/tmp). Null when the argument isn't given.
     */
    private fun copyArgFile(arg: String, name: String): File? {
        val path = args.getString(arg) ?: return null
        val dest = File(ctx.filesDir, "store_screenshots_input/$name.${path.substringAfterLast('.', "img")}")
        dest.parentFile?.mkdirs()
        val direct = File(path)
        val copied = direct.canRead() && runCatching { direct.copyTo(dest, overwrite = true) }.isSuccess
        if (!copied) {
            val fd = instrumentation.uiAutomation.executeShellCommand("cat $path")
            ParcelFileDescriptor.AutoCloseInputStream(fd).use { input -> dest.outputStream().use { input.copyTo(it) } }
        }
        check(dest.length() > 0 && BitmapFactory.decodeFile(dest.absolutePath) != null) { "-e $arg $path is not a readable image" }
        return dest
    }

    /** Mock mode for the feature about to open: [models] are listed as downloaded and shown as loaded. */
    private fun useMock(vararg models: String) {
        val dir = mockDir ?: return
        instrumentation.runOnMainSync {
            ScreenshotHooks.mockDir = dir.absolutePath
            ScreenshotHooks.mockModels = models.toSet()
        }
        Log.i(TAG, "mock mode: ${dir.absolutePath} models=${models.toList()}")
    }

    /**
     * Copies the mock folder [path] on the device (e.g. /sdcard/Download/llmhub_mock) into the app's files, through the
     * runner's shell (the app can't read /sdcard). Returns the copy.
     */
    private fun copyMockDir(path: String): File {
        val dest = File(ctx.filesDir, "store_screenshots_input/mock").apply { deleteRecursively(); mkdirs() }
        val names = shell("ls -1 $path").lines().map { it.trim() }.filter { it.isNotEmpty() && !it.contains('/') }
        check(names.isNotEmpty()) { "-e mock_dir $path: no files (push the mock folder first)" }
        for (name in names) {
            val fd = instrumentation.uiAutomation.executeShellCommand("cat $path/$name")
            ParcelFileDescriptor.AutoCloseInputStream(fd).use { input -> File(dest, name).outputStream().use { input.copyTo(it) } }
        }
        Log.i(TAG, "mock files: ${dest.listFiles()?.joinToString { "${it.name} ${it.length()} B" }}")
        return dest
    }

    private fun shell(command: String): String {
        val fd = instrumentation.uiAutomation.executeShellCommand(command)
        return ParcelFileDescriptor.AutoCloseInputStream(fd).use { it.readBytes().toString(Charsets.UTF_8) }
    }

    private fun mockFile(name: String): File {
        val file = File(checkNotNull(mockDir) { "mock mode is off" }, name)
        check(file.isFile && file.length() > 0) { "mock file $name is missing from -e mock_dir" }
        return file
    }

    private fun mockJson(name: String): JSONObject = JSONObject(mockFile(name).readText())

    /** A per-language mock file's entry for [lang], as the app picks it (ScreenshotHooks.mockEntry). */
    private fun mockEntry(name: String, lang: String): JSONObject {
        val all = mockJson(name)
        return all.optJSONObject(lang) ?: all.optJSONObject(lang.substringBefore('-')) ?: all.getJSONObject("en")
    }

    /** prompts.json's [key] for the app language [lang] in mock mode (as [mockEntry] picks it); null without it. */
    private fun mockPrompt(key: String, lang: String): String? {
        val dir = mockDir ?: return null
        if (!File(dir, "prompts.json").isFile) return null
        return mockEntry("prompts.json", lang).optString(key).takeIf { it.isNotBlank() }
    }

    /**
     * Sets the text field holding [current] to [text] through its SetText action: no focus, so no keyboard and no
     * scrolling to the field. Returns [text].
     */
    private fun replaceFieldText(current: String, text: String): String {
        if (text == current) return text
        val field = hasSetTextAction() and SemanticsMatcher("editable text is the typed prompt") {
            it.config.getOrNull(SemanticsProperties.EditableText)?.text == current
        }
        waitUntil("text field holding the typed prompt", timeoutMs = 15_000, pollMs = 250) { exists(field) }
        compose.onAllNodes(field).onFirst().performSemanticsAction(SemanticsActions.SetText) { it(AnnotatedString(text)) }
        idle()
        waitUntil("typed prompt replaced", timeoutMs = 15_000, pollMs = 250) {
            exists(hasSetTextAction() and SemanticsMatcher("editable text is the new prompt") {
                it.config.getOrNull(SemanticsProperties.EditableText)?.text == text
            })
        }
        return text
    }

    /** The bundled sample photo (androidTest assets). */
    private fun bundledSample(): File {
        val file = File(ctx.filesDir, "store_screenshots_input/sample.jpg")
        file.parentFile?.mkdirs()
        instrumentation.context.assets.open("upscale_fallback.jpg").use { input -> file.outputStream().use { input.copyTo(it) } }
        return file
    }

    private val upscaleInput: File get() = File(ctx.filesDir, "store_screenshots_input/upscale_input.png")

    /** Saves the generated image (cropped inside its rounded corners, 512 px) as the upscale input. */
    private fun saveUpscaleInput() {
        runCatching {
            val node = compose.onAllNodes(hasContentDescription("$IMAGE_PROMPT - variation 1")).onFirst()
            val captured = node.captureToImage().asAndroidBitmap()
            val inset = (minOf(captured.width, captured.height) * 0.05f).toInt()
            val side = minOf(captured.width, captured.height) - 2 * inset
            val cropped = Bitmap.createBitmap(captured, inset, inset, side, side)
            val scaled = Bitmap.createScaledBitmap(cropped, 512, 512, true)
            upscaleInput.parentFile?.mkdirs()
            upscaleInput.outputStream().use { scaled.compress(Bitmap.CompressFormat.PNG, 100, it) }
            Log.i(TAG, "saved upscale input ${upscaleInput.absolutePath}")
        }.onFailure { Log.w(TAG, "could not save upscale input: ${it.message}") }
    }

    private fun upscaleInputFile(): File {
        if (upscaleInput.isFile && upscaleInput.length() > 0 && BitmapFactory.decodeFile(upscaleInput.absolutePath) != null) {
            Log.i(TAG, "upscale input: generated image")
            return upscaleInput
        }
        Log.w(TAG, "upscale input: generated image missing, using bundled fallback")
        val fallback = File(ctx.cacheDir, "store_screenshots_input/upscale_fallback.jpg")
        fallback.parentFile?.mkdirs()
        instrumentation.context.assets.open("upscale_fallback.jpg").use { input ->
            fallback.outputStream().use { input.copyTo(it) }
        }
        return fallback
    }

    private fun dumpTree(feature: String) {
        val dump = StringBuilder()
        compose.onAllNodes(SemanticsMatcher("any") { true }).fetchSemanticsNodes().forEach { node ->
            val text = node.config.getOrNull(SemanticsProperties.Text)?.joinToString { it.text }
            val desc = node.config.getOrNull(SemanticsProperties.ContentDescription)?.joinToString()
            val tag = node.config.getOrNull(SemanticsProperties.TestTag)
            if (text != null || desc != null || tag != null) dump.append("text=$text desc=$desc tag=$tag\n")
        }
        File(outRoot, "debug_${feature}_semantics.txt").writeText(dump.toString())
    }

    private companion object {
        const val TAG = "StoreScreenshots"
        const val MIN = 60_000L

        val ALL_LANGUAGES = listOf(
            "en", "es", "pt", "de", "fr", "ru", "it", "tr", "pl", "ar", "ja",
            "id", "ko", "fa", "he", "hi", "uk", "zh", "nl", "da", "th", "vi",
            "zh-Hant", "cs", "hu", "ro", "ms", "fil", "sv", "kk", "el", "nb", "bg", "ka", "fi", "ur", "sk", "pt-PT"
        )

        const val DEFAULT_LLM = "LFM-2.5 1.2B Instruct (Q4_0)"
        const val ASR_MODEL = "Whisper Tiny (English-only)"

        const val VIBE_PROMPT = "Build a beautiful animated landing page for a coffee shop with a hero, " +
            "menu cards and a contact form"
        // Each line is wrapped in left-to-right marks (U+200E, invisible) so the code keeps its order in the
        // right-to-left app languages, where the editor lays its lines out right to left.
        val VIBE_SKELETON = listOf(
            "<!DOCTYPE html>",
            "<html lang=\"en\">",
            "<head>",
            "<meta charset=\"utf-8\">",
            "<title>Coffee Shop</title>",
            "<style>",
            "  body { margin: 0; font-family: system-ui; background: #1b1310; color: #f6ead8; }",
            "  .hero { padding: 72px 24px; text-align: center;",
            "    background: linear-gradient(135deg, #6f3b1f, #2a1710); }",
            "  .hero h1 { font-size: 44px; animation: rise 1s ease-out; }",
            "  .menu { display: grid; gap: 16px; padding: 24px;",
            "    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); }",
            "  .card { background: #2e211b; border-radius: 16px; padding: 18px; }",
            "  @keyframes rise { from { opacity: 0; transform: translateY(20px); } }",
            "</style>",
            "</head>",
            "<body>",
            "  <section class=\"hero\">",
            "    <h1>Ember &amp; Bean</h1>",
            "    <p>Slow roasted coffee, fresh pastries, open from 7am.</p>",
            "  </section>",
            "  <section class=\"menu\">",
            "    <div class=\"card\"><h3>Flat White</h3><p>\$4.50</p></div>",
            "    <div class=\"card\"><h3>Cold Brew</h3><p>\$5.00</p></div>",
            "    <div class=\"card\"><h3>Almond Croissant</h3><p>\$4.00</p></div>",
            "  </section>",
            "  <form class=\"contact\">",
            "    <input placeholder=\"Your email\">",
            "    <button>Get our weekly specials</button>",
            "  </form>",
            "</body>",
            "</html>"
        ).joinToString("") { "\u200E$it\u200E\n" }
        const val IMAGE_PROMPT = "a cozy cabin in a snowy forest at night, warm lights, cinematic, highly detailed"
        const val VIDEO_PROMPT = "a golden retriever running through a sunflower field at sunset, slow motion"
        const val MUSIC_PRESET = "Upbeat 80s Synthwave synth bass & drums"
        const val VIBEVOICE_TRANSCRIPT = "What are three fun facts about octopuses?"
        const val TRANSLATOR_INPUT = "Good morning! Could you recommend a quiet café nearby where I can work for a few hours?"
        const val OMNI_MODEL = "LFM3 Omni 2B (Q4_0)"
        const val OMNI_PROJECTOR = "LFM3 Omni 2B (Vision Projector, Q8_0)"
        const val LIVE_CAMERA_QUESTION = "What am I looking at right now?"
        const val FLASH_MODEL = "Inkling-2-Mini (UD-Q2_K_XL, GGUF)"
        const val MOCK_VIDEO_PROMPT = "snow gently falling on a cozy cabin in a snowy forest at night, warm window lights, slow camera push in"
        const val FLASH_PROMPT = "Plan a relaxing Saturday in Kyoto: a short morning, afternoon and evening plan with one food tip each."
    }
}
