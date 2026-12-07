import Darwin
import UIKit
import XCTest

/// App Store screenshots with real generated results.
///
/// Each test generates one result in English, then flips the app language live through
/// the Debug-only Darwin notification hook (`com.llmhub.screenshots.lang.<code>`) and
/// attaches `XCUIScreen.main.screenshot()` as `<lang>/<NN>_<feature>.png` for every app
/// language, without leaving the screen. Generated files are also attached as
/// `outputs/<file>` (fetched from the app's Debug-only loopback output server).
///
/// Test-runner environment (pass as `TEST_RUNNER_<NAME>` through xcodebuild):
/// - `SCREENSHOT_DUO_INJECT=1`: tests 01 to 09 show prepared results already copied into the app's
///   Documents/screenshot_outputs/ instead of running a model: vibecode.json, image.png, video.mp4, video_input.png,
///   music.wav, upscale_input.png, upscale_output.png, vibevoice.json, live_translator.json (also used by 07b),
///   chat_mock.json, live_camera.json, live_camera_frame.png and prompts.json (the typed prompts). The JSON files hold
///   one entry per app language (`{"<code>": {...}}`, English's used when one is missing) and the screens switch with
///   the capture language. Nothing is loaded (Vibecode still downloads its LLM so the screen opens) and nothing is
///   saved over those files. Works on a real iPhone and on the simulators.
/// - `SCREENSHOT_LLM_MODEL`: LLM for VibeVoice and the Translator's text mode (and Vibecode unless set).
/// - `SCREENSHOT_VIBECODE_MODEL`: LLM for Vibecode (default Gemma 4 E2B (Q3_K_M)).
/// - `SCREENSHOT_FLASH_MODEL`: mixture-of-experts LLM for AI Chat's flash streaming screenshot
///   (default Inkling 2 Mini (UD-Q2_K_XL, GGUF)).
/// - `SCREENSHOT_CHAT_PROMPT`: the flash streaming prompt. `SCREENSHOT_CHAT_THINKING_LEVEL`: the thinking
///   level to pick, as its English menu label (default: the lowest, the menu's first); for a model with a
///   thinking switch instead, `SCREENSHOT_CHAT_THINKING=1` leaves thinking on.
/// - `SCREENSHOT_LIVE_CAMERA_FRAME`: a still image in the app's Documents that Live Camera shows and
///   sends in place of the camera (default: the real camera). `SCREENSHOT_LIVE_CAMERA_QUESTION`: the question.
/// - `SCREENSHOT_LANGUAGES`: comma-separated subset of languages to capture.
/// - `SCREENSHOT_TRANSLATOR_TARGET`: translator target language code (default `es`), both modes.
/// - `SCREENSHOT_TRANSLATOR_FACE_TO_FACE=YES|NO`: conversation mode's face to face layout (default: the app's).
/// - `SCREENSHOT_SETTLE_SECONDS`: wait after each language switch (default 1.5).
/// - `SCREENSHOT_ATTACH=1`: attach to an already running app instead of launching it.
/// - `SCREENSHOT_DUO_POSE=inner-landscape|outer-portrait`: iPhone Duo simulator pose. The
///   test rotates the device, captures the display of that pose (2853x2007 inner,
///   1398x2034 outer) and names files `<lang>/<NN>_<feature>_duo-<pose>.png`. Folding
///   or unfolding itself happens outside the test (Device Hub; a fresh boot is folded).
final class StoreScreenshotTests: XCTestCase {
    static let allLanguages = [
        "en", "ar", "da", "de", "es", "fa", "fr", "he", "hi", "id", "it",
        "ja", "ko", "nl", "pl", "pt", "ru", "th", "tr", "uk", "vi", "zh-TW",
        "cs", "hu", "ro", "ms", "fil", "sv", "kk", "el", "nb", "bg", "ka", "fi", "ur", "sk", "pt-PT",
    ]

    // Model catalog names (ios/LLMHub/Sources/LLMHub/ModelData.swift).
    static let imageModel = CatalogModel(name: "SDXL Turbo (8-bit)", id: "sd_xl_turbo_q6p_q8p.ckpt", categoryKey: "image_generation_models")
    static let videoModel = CatalogModel(name: "AnimateLCM SVD XT v1.1 (8-bit)", id: "animatelcm_svd_xt_v1.1_q6p_q8p.ckpt", categoryKey: "video_generation_models")
    static let musicModel = CatalogModel(name: "Magenta RealTime 2 Small", id: "magenta_realtime_2_small", categoryKey: "music_generation_models")
    static let upscaleModel = CatalogModel(name: "Real-ESRGAN X4+", id: "realesrgan_x4plus_f16.ckpt", categoryKey: "image_upscale_models")
    /// The Translator's conversation mode and Live Camera: LFM3 Omni and its projector (it hears, sees and speaks).
    static let omniModel = CatalogModel(name: "LFM3 Omni 2B (Q4_0)", id: nil, categoryKey: "vision_models")
    static let omniProjector = CatalogModel(name: "LFM3 Omni 2B (Vision Projector, Q8_0)", id: nil, categoryKey: "vision_models")

    static let outputPort: UInt16 = 47_861
    static let vibecodePrompt = "Build a neon Snake game with a score counter, arrow-key and swipe controls, and a glowing grid background."
    static let musicPrompt = "Upbeat 80s synthwave with punchy drums, warm analog bass and a soaring lead"
    // Same scene as the Play Store screenshots.
    static let imagePrompt = "a cozy cabin in a snowy forest at night, warm lights, cinematic, highly detailed"
    static let videoPrompt = "Slow cinematic push-in, snow gently falling, warm window lights flickering"
    static let translatorInput = "Good morning! Could you recommend a quiet café nearby where I can work for a few hours?"
    static let vibeVoiceTranscript = "What are three fun things to do in Tokyo on a rainy day?"
    static let conversationPhrase = "Excuse me, could you tell me how to get to the train station?"
    static let flashPrompt = "Plan a relaxed three-day trip to Kyoto with one highlight for each day."
    static let liveCameraQuestion = "What am I looking at? Tell me one interesting thing about it."

    private var app: XCUIApplication!
    private let environment = ProcessInfo.processInfo.environment

    private var injectMode: Bool { environment["SCREENSHOT_DUO_INJECT"] == "1" }

    /// LLM for VibeVoice and Translator: small and fast (696 MB).
    private var llmModel: CatalogModel {
        Self.catalogLLM(environment["SCREENSHOT_LLM_MODEL"] ?? "LFM-2.5 1.2B Instruct (Q4_0)")
    }

    /// LLM for Vibecode: the 1.2B model writes broken HTML, so default to Gemma 4 E2B (2.5 GB).
    private var vibecodeModel: CatalogModel {
        Self.catalogLLM(environment["SCREENSHOT_VIBECODE_MODEL"] ?? environment["SCREENSHOT_LLM_MODEL"] ?? "Gemma 4 E2B (Q3_K_M)")
    }

    /// AI Chat's flash streaming screenshot: a mixture-of-experts GGUF larger than the phone's memory (9.1 GB).
    private var flashModel: CatalogModel {
        Self.catalogLLM(environment["SCREENSHOT_FLASH_MODEL"] ?? "Inkling 2 Mini (UD-Q2_K_XL, GGUF)")
    }

    private static func catalogLLM(_ name: String) -> CatalogModel {
        // Gemma 4 and Inkling 2 GGUF builds are listed under Multimodal Models, LFM under Text Models.
        CatalogModel(name: name, id: nil,
                     categoryKey: name.hasPrefix("Gemma") || name.hasPrefix("Inkling") ? "vision_models" : "text_models")
    }

    /// llama.cpp's Metal path stalls in the iOS simulator, so LLM features run on the CPU
    /// there (the app reads `gpu_layers_<model id>` from UserDefaults).
    private func llmArguments(_ model: CatalogModel) -> [String] {
        #if targetEnvironment(simulator)
        return ["-gpu_layers_\(model.defaultId)", "0"]
        #else
        return []
        #endif
    }

    private var languages: [String] {
        guard let list = environment["SCREENSHOT_LANGUAGES"], !list.isEmpty else { return Self.allLanguages }
        return list.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    /// iPhone Duo pose for this run, if any.
    private var duoPose: DuoPose? {
        environment["SCREENSHOT_DUO_POSE"].flatMap(DuoPose.init(rawValue:))
    }

    private var settleSeconds: TimeInterval {
        environment["SCREENSHOT_SETTLE_SECONDS"].flatMap(TimeInterval.init) ?? 1.5
    }

    override func setUpWithError() throws {
        continueAfterFailure = false
        executionTimeAllowance = 4 * 60 * 60
        // No UI interruption monitor: it also fires for the app's own alerts (Vibecode's
        // "Create file" prompt) and invalidates their text fields. The one system prompt
        // the tests trigger (adding the generated image to Photos) is handled explicitly.
    }

    // MARK: - 00 Home

    func test00_home() throws {
        launch([])
        // Premium is unlocked (-premium_purchased YES / BYPASS_PREMIUM_UNLOCK), so the
        // grid shows no lock icons.
        XCTAssertTrue(element("home_feature_translator").waitForExistence(timeout: 20))
        pause(2)
        captureAllLanguages(number: "00", feature: "home")
    }

    // MARK: - 01 Vibecode

    func test01_vibecode() throws {
        let llm = llmModel
        var args = [
            "-feature_vibecoder_model_name", llm.name,
            "-feature_vibecoder_enable_thinking", "NO",
            "-screenshot_vibecode_workspace", "LLMHubScreenshots",
            "-screenshot_vibecode_file", "snake.html",
            "-screenshot_vibecode_prompt", Self.vibecodePrompt,
        ]
        // Inject mode: the request already answered (vibecode.json: prompt, reply, code), the code in snake.html.
        if injectMode { args += ["-screenshot_inject_vibecode", "screenshot_outputs/vibecode.json"] }
        launch(args + llmArguments(llm))
        ensureDownloaded(llm)
        openFeature("vibe_coder")

        // Otherwise editor and chat box only: the app opens snake.html in an empty chat and prefills
        // the request (-screenshot_vibecode_file / -screenshot_vibecode_prompt); it is not sent.
        XCTAssertTrue(element("vibecode_chat_input").waitForExistence(timeout: 20))
        dismissKeyboardIfNeeded()
        sleep(1)

        captureAllLanguages(number: "01", feature: "vibecode")
    }

    // MARK: - 02 Image generation

    func test02_image() throws {
        var args = ["-sd_selected_model_id", Self.imageModel.id ?? "", "-screenshot_image_prompt", Self.imagePrompt]
        if injectMode { args += ["-screenshot_inject_image", "screenshot_outputs/image.png"] }
        launch(args)
        if !injectMode { ensureDownloaded(Self.imageModel) }
        openFeature("image_generator")

        // Inject mode: the app prefills the prompt in the app language (prompts.json), so nothing is typed.
        if !injectMode { typeIfEmpty("image_prompt", Self.imagePrompt) }
        tap("image_generate_button")

        let result = element("image_result")
        XCTAssertTrue(waitForElement(result, timeout: 45 * 60), "No generated image")
        waitForIdleProgress()

        if !injectMode {
            attachOutputs(["image.png"])
        }
        reveal(result)

        captureAllLanguages(number: "02", feature: "image")
    }

    // MARK: - 03 Video generation

    func test03_video() throws {
        var args = ["-sd_video_model_id", Self.videoModel.id ?? "", "-sd_video_steps", "6", "-screenshot_video_prompt", Self.videoPrompt]
        if injectMode {
            args += [
                "-screenshot_inject_video", "screenshot_outputs/video.mp4",
                "-screenshot_inject_video_input", "screenshot_outputs/video_input.png",
            ]
        }
        // Real generation from the FLUX cabin shown in the Image Generator screenshot (passed
        // at launch; FLUX is too large to generate on the phone). The Photos picker is
        // unreliable on Device Farm.
        launch(args, environment: injectMode ? [:] : ["SCREENSHOT_INPUT_IMAGE_B64": FluxFixture.jpegBase64])
        if !injectMode { ensureDownloaded(Self.videoModel) }
        openFeature("video_generator")

        if !injectMode { typeIfEmpty("video_prompt", Self.videoPrompt) }
        let generate = element("video_generate_button")
        XCTAssertTrue(waitUntil(timeout: 30) { generate.isEnabled }, "Generate stayed disabled (no input image?)")
        generate.tap()

        let result = element("video_result")
        XCTAssertTrue(waitForElement(result, timeout: 90 * 60), "No generated video")
        if !injectMode { attachOutputs(["video.mp4", "video_input.png"]) }
        reveal(result)

        captureAllLanguages(number: "03", feature: "video", settle: max(settleSeconds, 2.5))
    }

    // MARK: - 04 Music generation

    func test04_music() throws {
        // Live generation: the track plays while it is generated, with no fixed length. Inject mode shows the
        // finished track instead (music.wav in the result player), so live generation is off there.
        var args = ["-feature_music_model_name", Self.musicModel.name, "-screenshot_music_prompt", Self.musicPrompt,
                    "-feature_music_live_generation", injectMode ? "NO" : "YES", "-feature_music_unlimited_duration", "YES"]
        if injectMode { args += ["-screenshot_inject_music", "screenshot_outputs/music.wav"] }
        launch(args)
        if !injectMode { ensureDownloaded(Self.musicModel) }
        openFeature("music_generator")

        if !injectMode, typeIfEmpty("music_prompt", Self.musicPrompt) { dismissKeyboardIfNeeded() }
        tap("music_generate_button")
        if injectMode {
            let track = element("music_track")
            XCTAssertTrue(waitForElement(track, timeout: 60), "No injected music track")
            reveal(track)
            pause(1)
            captureAllLanguages(number: "04", feature: "music")
            return
        }
        // Record the screen shortly after the tap so a stalled run shows why (error, loading...).
        pause(20)
        let afterTap = XCTAttachment(screenshot: XCUIScreen.main.screenshot(), quality: .medium)
        afterTap.name = "debug/04_music_after_generate.png"; afterTap.lifetime = .keepAlways; add(afterTap)
        let error = app.staticTexts.containing(NSPredicate(format: "label CONTAINS[c] 'error'")).firstMatch
        if error.exists { XCTFail("Music generation failed: \(error.label)"); return }

        // While live, the Generate button shows "Stop · mm:ss". Capture it playing.
        let button = element("music_generate_button")
        let live = waitUntil(timeout: 10 * 60, poll: 2) { button.label.range(of: #"\d\d:\d\d"#, options: .regularExpression) != nil }
        XCTAssertTrue(live, "Live generation did not start (button: \(button.label))")
        if !injectMode { pause(10) }
        captureAllLanguages(number: "04", feature: "music")

        if !injectMode {
            // Stop, so the generated audio is saved for the Duo simulator screenshots.
            button.tap()
            XCTAssertTrue(waitForElement(element("music_track"), timeout: 5 * 60), "No track after stopping live generation")
            attachOutputs(["music.wav"])
        }
    }

    // MARK: - 05 Image upscale

    func test05_upscale() throws {
        var args = ["-selected_upscaler_model_id", Self.upscaleModel.id ?? ""]
        if injectMode {
            args += [
                "-screenshot_inject_upscale_input", "screenshot_outputs/upscale_input.png",
                "-screenshot_inject_upscale_output", "screenshot_outputs/upscale_output.png",
            ]
        }
        // Real upscale of the FLUX cabin shown in the Image Generator screenshot (passed at launch).
        launch(args, environment: injectMode ? [:] : ["SCREENSHOT_INPUT_IMAGE_B64": FluxFixture.jpegBase64])
        if !injectMode { ensureDownloaded(Self.upscaleModel) }
        openFeature("image_upscaler")
        let upscale = element("upscale_button")
        XCTAssertTrue(waitUntil(timeout: 30) { upscale.isEnabled }, "Upscale stayed disabled (no input image?)")
        upscale.tap()

        XCTAssertTrue(waitForElement(element("upscale_output"), timeout: 30 * 60), "No upscaled image")
        if !injectMode { attachOutputs(["upscale_input.png", "upscale_output.png"]) }

        captureAllLanguages(number: "05", feature: "upscale")
    }

    // MARK: - 06 VibeVoice

    func test06_vibevoice() throws {
        let llm = llmModel
        if injectMode {
            // The prepared question and reply, shown with the orb idle and no model.
            launch([
                "-feature_vibevoice_model_name", llm.name,
                "-feature_vibevoice_hold_to_talk", "NO",
                "-screenshot_inject_vibevoice", "screenshot_outputs/vibevoice.json",
            ])
            openFeature("vibe_voice")
            let globe = element("vibevoice_globe")
            XCTAssertTrue(globe.waitForExistence(timeout: 30), "VibeVoice did not show its orb")
            // On the iPhone Duo's inner display (landscape) the orb runs past the top edge and an element tap does not
            // start the chat; a tap on the orb's centre does. Tap again only while no reply has shown (a tap after a
            // reply would pause the chat).
            pause(1)
            let reply = element("vibevoice_reply")
            for _ in 0..<3 where !reply.exists {
                globe.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
                if waitForElement(reply, timeout: 10) { break }
            }
            XCTAssertTrue(waitForElement(reply, timeout: 20), "No injected VibeVoice reply")
            XCTAssertTrue(waitUntil(timeout: 30) { (globe.value as? String) == "idle" }, "VibeVoice did not go idle")
            pause(1)
            captureAllLanguages(number: "06", feature: "vibevoice")
            return
        }
        launch([
            "-feature_vibevoice_model_name", llm.name,
            // The orb starts the conversation on a tap (hold to talk would need a press).
            "-feature_vibevoice_hold_to_talk", "NO",
            "-screenshot_vibevoice_transcript", Self.vibeVoiceTranscript,
        ] + llmArguments(llm))
        ensureDownloaded(llm)
        openFeature("vibe_voice")

        // VibeVoice shows the globe only once the model is loaded.
        tap("feature_settings_button")
        tap("feature_settings_load_button")
        XCTAssertTrue(waitForElement(element("feature_settings_unload_button"), timeout: 15 * 60), "LLM did not load")
        tap("feature_settings_done_button")

        let globe = element("vibevoice_globe")
        XCTAssertTrue(globe.waitForExistence(timeout: 30))
        globe.tap()
        XCTAssertTrue(waitForElement(element("vibevoice_reply"), timeout: 15 * 60), "No VibeVoice reply")
        // Wait for the spoken reply to finish so the status stays the same in every language.
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 2) { (globe.value as? String) == "idle" }, "Reply never finished")

        captureAllLanguages(number: "06", feature: "vibevoice")
    }

    // MARK: - 07 Translator

    /// The Translator's conversation mode with LFM3 Omni: the bottom person's phrase (given as text through
    /// -screenshot_live_translator_utterance, as if heard) is translated by the model, read out, and captured once the
    /// voice has finished.
    func test07_translator() throws {
        var args = [
            "-feature_translator_conversation_mode", "YES",
            "-feature_live_translator_model_name", Self.omniModel.name,
            "-feature_live_translator_language_a", "en",
            "-feature_live_translator_language_b", environment["SCREENSHOT_TRANSLATOR_TARGET"] ?? "es",
        ]
        // Face to face (the app's default) turns the top half around for the person across the table; injected
        // screenshots keep it off so nothing is upside down.
        if let faceToFace = environment["SCREENSHOT_TRANSLATOR_FACE_TO_FACE"] ?? (injectMode ? "NO" : nil) {
            args += ["-feature_live_translator_face_to_face", faceToFace]
        }
        if injectMode {
            // English at the bottom, the current app language's translation at the top (English: Spanish).
            args += ["-screenshot_inject_live_translator", "screenshot_outputs/live_translator.json"]
        } else {
            args += ["-screenshot_live_translator_utterance", Self.conversationPhrase]
        }
        launch(args)
        if !injectMode {
            ensureDownloaded(Self.omniModel)
            ensureDownloaded(Self.omniProjector)
        }
        openFeature("translator")
        if !injectMode { loadFromFeatureSettings() }

        let speak = element("live_translator_speak_bottom")
        XCTAssertTrue(speak.waitForExistence(timeout: 30), "Conversation mode did not show its speak button")
        speak.tap()
        XCTAssertTrue(waitUntil(timeout: 15 * 60, poll: 2) { (speak.value as? String) == "done" },
                      "Conversation phrase never finished (state \(String(describing: speak.value)))")
        pause(1)
        if !injectMode { attachOutputs(["live_translator.json"]) }

        captureAllLanguages(number: "07", feature: "translator")
    }

    /// The Translator's text mode (the earlier 07 screenshot). Inject mode shows live_translator.json's phrase for the
    /// current app language, from English.
    func test07b_translator_text() throws {
        let llm = llmModel
        if injectMode {
            launch([
                "-feature_translator_conversation_mode", "NO",
                "-feature_translator_model_name", llm.name,
                "-feature_translator_source_lang", "en",
                "-feature_translator_auto_detect", "NO",
                "-screenshot_inject_live_translator", "screenshot_outputs/live_translator.json",
            ])
            openFeature("translator")
            tap("translator_translate_button")
            let output = element("translator_output")
            XCTAssertTrue(waitForElement(output, timeout: 30), "No injected translation")
            XCTAssertTrue(waitUntil(timeout: 30) { (output.value as? String) == "done" }, "Injected translation never finished")
            pause(1)
            captureAllLanguages(number: "07b", feature: "translator_text")
            return
        }
        launch([
            "-feature_translator_conversation_mode", "NO",
            "-feature_translator_model_name", llm.name,
            "-feature_translator_source_lang", "en",
            "-feature_translator_target_lang", environment["SCREENSHOT_TRANSLATOR_TARGET"] ?? "es",
            "-feature_translator_auto_detect", "NO",
            "-screenshot_translator_input", Self.translatorInput,
        ] + llmArguments(llm))
        ensureDownloaded(llm)
        openFeature("translator")

        // The app prefills the text (-screenshot_translator_input); type it only if that failed.
        if typeIfEmpty("translator_input", Self.translatorInput) {
            dismissKeyboardIfNeeded(tapping: "Text to translate")
        }
        tap("translator_translate_button")

        let output = element("translator_output")
        XCTAssertTrue(waitForElement(output, timeout: 15 * 60), "No translation")
        XCTAssertTrue(waitUntil(timeout: 15 * 60, poll: 2) { (output.value as? String) == "done" }, "Translation never finished")
        // The output scrolls to its end while streaming; show the translation from the start.
        output.swipeDown()
        pause(1)

        captureAllLanguages(number: "07b", feature: "translator_text")
    }

    // MARK: - 08 Flash streaming

    /// AI Chat with a mixture-of-experts model larger than the phone's memory, its experts streamed from storage (flash
    /// streaming on, set by launch argument and checked in the settings sheet). Inkling has no thinking off, only
    /// levels: the lowest level is picked (SCREENSHOT_CHAT_THINKING_LEVEL picks another); a model with a thinking
    /// switch has it off unless SCREENSHOT_CHAT_THINKING=1. Captured once the reply has finished, with the model name
    /// in the top bar.
    func test08_flash_streaming() throws {
        let model = flashModel
        if injectMode {
            // The prepared prompt and reply (with its token stats) under the model's name; no model is loaded.
            launch(["-screenshot_inject_chat", "screenshot_outputs/chat_mock.json", "-flash_streaming_\(model.defaultId)", "YES"])
            openFeature("chat")
            XCTAssertTrue(element("chat_send_button").waitForExistence(timeout: 20), "AI Chat did not open")
            dismissKeyboardIfNeeded()
            pause(1)
            captureAllLanguages(number: "08", feature: "flash_streaming")
            return
        }

        launch(["-flash_streaming_\(model.defaultId)", "YES"])
        ensureDownloaded(model)
        openFeature("chat")
        newChat()
        tap("chat_settings_button")
        tap("chat_settings_model_menu")
        let menuItem = app.buttons[model.name]
        XCTAssertTrue(menuItem.waitForExistence(timeout: 10), "AI Chat does not list \(model.name)")
        menuItem.tap()
        pause(1.5)

        // Flash streaming: shown only once the GGUF header says mixture of experts, and on.
        let flashTitle = app.staticTexts["Flash streaming"]
        reveal(flashTitle)
        XCTAssertTrue(flashTitle.waitForExistence(timeout: 30), "No flash streaming switch for \(model.name) (not MoE?)")
        if let flash = switchInRow(of: flashTitle) {
            XCTAssertEqual(flash.value as? String, "1", "Flash streaming is off")
        }
        if !selectThinkingLevel(environment["SCREENSHOT_CHAT_THINKING_LEVEL"]), let thinking = thinkingSwitch() {
            setSwitch(thinking, on: environment["SCREENSHOT_CHAT_THINKING"] == "1")
        }

        tap("chat_settings_load_button")
        XCTAssertTrue(waitUntil(timeout: 30 * 60, poll: 2) { !self.element("chat_settings_load_button").exists }, "\(model.name) did not load")
        let done = element("chat_settings_done_button")
        for _ in 0..<3 where done.exists {
            done.tap()
            pause(1)
        }

        typeInto("chat_input", environment["SCREENSHOT_CHAT_PROMPT"] ?? Self.flashPrompt)
        tap("chat_send_button")
        let send = element("chat_send_button")
        _ = waitUntil(timeout: 5 * 60, poll: 1) { (send.value as? String) == "generating" }
        XCTAssertTrue(waitUntil(timeout: 60 * 60, poll: 5) { (send.value as? String) == "idle" }, "Reply never finished")
        dismissKeyboardIfNeeded()
        pause(2)
        attachOutputs(["chat_mock.json"])

        captureAllLanguages(number: "08", feature: "flash_streaming")
    }

    // MARK: - 09 Live Camera

    /// Live Camera with LFM3 Omni: the question (given as text through -screenshot_live_camera_transcript, as if
    /// spoken) is answered about the frame: the still image SCREENSHOT_LIVE_CAMERA_FRAME (a file in the app's
    /// Documents, shown in place of the camera) or, without it, the real camera. Captured once the spoken reply ends.
    func test09_live_camera() throws {
        let frame = environment["SCREENSHOT_LIVE_CAMERA_FRAME"].flatMap { $0.isEmpty ? nil : $0 }
        var args = [
            "-feature_live_camera_model_name", Self.omniModel.name,
            "-feature_live_camera_hold_to_talk", "NO",
        ]
        if injectMode {
            args += [
                "-screenshot_inject_live_camera", "screenshot_outputs/live_camera.json",
                "-screenshot_live_camera_frame", "screenshot_outputs/live_camera_frame.png",
            ]
        } else {
            args += ["-screenshot_live_camera_transcript", environment["SCREENSHOT_LIVE_CAMERA_QUESTION"] ?? Self.liveCameraQuestion]
            if let frame { args += ["-screenshot_live_camera_frame", frame] }
        }
        launch(args)
        if !injectMode {
            ensureDownloaded(Self.omniModel)
            ensureDownloaded(Self.omniProjector)
        }
        openFeature("live_camera")
        if !injectMode {
            loadFromFeatureSettings()
            // The real camera asks for access once the model is loaded.
            if frame == nil { handleSystemAlerts(timeout: 5) }
        }

        let orb = element("live_camera_orb")
        XCTAssertTrue(orb.waitForExistence(timeout: 30), "Live Camera did not show its orb")
        orb.tap()
        XCTAssertTrue(waitForElement(element("live_camera_reply"), timeout: 15 * 60), "No Live Camera reply")
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 2) { (orb.value as? String) == "idle" },
                      "Reply never finished (state \(String(describing: orb.value)))")
        pause(1)
        if !injectMode { attachOutputs(["live_camera.json", "live_camera_frame.png"]) }

        captureAllLanguages(number: "09", feature: "live_camera")
    }

    /// Loads the feature's selected model from its settings sheet (VibeVoice, Live Camera, conversation mode).
    private func loadFromFeatureSettings() {
        tap("feature_settings_button")
        tap("feature_settings_load_button")
        XCTAssertTrue(waitForElement(element("feature_settings_unload_button"), timeout: 15 * 60), "Model did not load")
        tap("feature_settings_done_button")
    }

    /// Picks a thinking level in AI Chat settings (models with levels, such as Inkling): `label` (its English menu
    /// label), or the lowest level (the menu's first) when nil. False when the model has no thinking levels.
    private func selectThinkingLevel(_ label: String?) -> Bool {
        let title = app.staticTexts["Thinking level"]
        guard waitUntil(timeout: 5, { title.exists }) else { return false }
        reveal(title)
        let y = title.frame.midY
        guard let menu = app.buttons.allElementsBoundByIndex.first(where: {
            abs($0.frame.midY - y) < 30 && $0.frame.minX > title.frame.maxX
        }) else {
            XCTFail("No thinking level menu"); return false
        }
        menu.tap()
        let levels = ["None", "Minimal", "Low", "Medium", "High", "Max"]
        let wanted = label.map { [$0] } ?? levels
        guard let item = wanted.lazy.map({ self.app.buttons[$0] }).first(where: { $0.waitForExistence(timeout: 3) }) else {
            XCTFail("Thinking level \(label ?? "lowest") is not in the menu"); return false
        }
        let chosen = item.label
        item.tap()
        pause(1)
        print("FLASH_TEST: thinking level \(chosen), menu now shows \(menu.label)")
        return true
    }

    /// The switch on the same row as `title` (a settings tile), or nil.
    private func switchInRow(of title: XCUIElement) -> XCUIElement? {
        guard title.exists else { return nil }
        let y = title.frame.midY
        return app.switches.allElementsBoundByIndex.first { abs($0.frame.midY - y) < 30 }
    }

    // MARK: - Download record

    /// Downloads one small model and deletes it again through the AI Models screen; AI Chat's model menu must list it
    /// only while it is downloaded (the lists read the saved download record, not the files).
    func test90_downloadThenDeleteUpdatesModelLists() throws {
        let model = Self.catalogLLM(environment["RECORD_TEST_MODEL"] ?? "LFM-2.5 1.2B Thinking (Q4_0)")
        launch([])
        XCTAssertFalse(chatListsModel(model.name), "\(model.name) is listed before it was downloaded")
        ensureDownloaded(model)
        XCTAssertTrue(chatListsModel(model.name), "AI Chat does not list \(model.name) after its download")

        tap("home_models_button")
        selectCategory(model.categoryKey)
        let row = element("model_row_\(model.name)")
        if !row.waitForExistence(timeout: 3) {
            let family = element("model_family_\(model.familyTitle)")
            reveal(family)
            family.tap()
        }
        XCTAssertTrue(row.waitForExistence(timeout: 10), "Missing model row \(model.name)")
        reveal(row)
        let delete = element("model_delete_\(model.name)")
        if !delete.exists { row.tap() }
        XCTAssertTrue(delete.waitForExistence(timeout: 10), "Missing delete button for \(model.name)")
        reveal(delete)
        delete.tap()
        XCTAssertTrue(waitUntil(timeout: 30) { (row.value as? String) != "downloaded" }, "\(model.name) still downloaded")
        goBack()
        XCTAssertFalse(chatListsModel(model.name), "AI Chat still lists \(model.name) after it was deleted")
    }

    /// Settings > Sync downloaded models checks the files again and reports how many models are downloaded.
    func test91_syncDownloadedModels() throws {
        launch([])
        tap("home_settings_button")
        let sync = element("settings_sync_models")
        XCTAssertTrue(sync.waitForExistence(timeout: 15), "Missing Sync downloaded models")
        sync.tap()
        let result = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Downloaded models:'")).firstMatch
        XCTAssertTrue(result.waitForExistence(timeout: 60), "Sync did not report a result")
        print("RECORD_TEST: sync result: \(result.label)")
    }

    /// Imports a .litertlm from Hugging Face: the dialog has no Vision, MTP or context switch, and the file's header
    /// (read before the download) marks the model as taking images and audio (Gemma 4 E2B). Removes the import again,
    /// and any earlier test imports, so nothing is left downloading.
    func test92_importLiteRtLmReadsCapabilities() throws {
        let name = environment["IMPORT_TEST_NAME"] ?? "Gemma4E2BImportCheck"
        launch([])
        tap("home_models_button")
        for old in ["Gemma4E2BImportTest", "Gemma4E2BImport2", "Gemma4E2BImport3", name] {
            removeImportedModel(old)
        }

        let importButton = app.buttons["Import External Model"]
        XCTAssertTrue(importButton.waitForExistence(timeout: 15), "Missing import button")
        importButton.tap()
        let liteRT = app.buttons["LiteRT-LM"]
        XCTAssertTrue(liteRT.waitForExistence(timeout: 10), "Missing LiteRT-LM tab")
        liteRT.tap()
        pause(1)
        XCTAssertFalse(app.staticTexts["Supports Vision"].exists, "Vision switch still shown for LiteRT-LM")
        XCTAssertFalse(app.staticTexts["Supports MTP"].exists, "MTP switch still shown for LiteRT-LM")
        XCTAssertFalse(app.staticTexts["Context Window Size"].exists, "Context box still shown for LiteRT-LM")
        let search = app.textFields["Search GGUF or LiteRT-LM models"]
        XCTAssertTrue(search.waitForExistence(timeout: 10), "Missing Hugging Face search")
        search.tap()
        // The keyboard's search key runs the search.
        search.typeText("gemma-4-E2B-it-litert-lm\n")
        let result = app.buttons.matching(NSPredicate(format: "label CONTAINS 'gemma-4-E2B-it.litertlm'")).firstMatch
        XCTAssertTrue(result.waitForExistence(timeout: 60), "No Hugging Face result for gemma-4-E2B-it.litertlm")
        reveal(result)
        result.tap()
        let nameField = app.textFields["Model Name"]
        XCTAssertTrue(nameField.waitForExistence(timeout: 10))
        nameField.tap()
        if let current = nameField.value as? String, !current.isEmpty, current != "Model Name" {
            nameField.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: current.count))
        }
        nameField.typeText(name)
        let importModel = app.buttons["Import Model"]
        XCTAssertTrue(importModel.waitForExistence(timeout: 10))
        importModel.tap()

        // Before the download finishes: already under Multimodal Models with both badges, from the header.
        let row = findImportedRow(name)
        XCTAssertNotNil(row, "Imported model is not under Multimodal Models")
        guard let row else { return }
        let vision = row.staticTexts["Vision"].exists
        let audio = row.staticTexts["Audio"].exists
        print("IMPORT_TEST: \(name) before download vision=\(vision) audio=\(audio) state=\(String(describing: row.value))")
        removeImportedModel(name)
        XCTAssertTrue(vision, "\(name) is not marked as taking images")
        XCTAssertTrue(audio, "\(name) is not marked as taking audio")
    }

    /// Removes the imports test92 may leave behind (cancelling their downloads).
    func test93_removeImportTestModels() throws {
        launch([])
        tap("home_models_button")
        for name in ["Gemma4E2BImportCheck", "Gemma4E2BImportTest", "Gemma4E2BImport2", "Gemma4E2BImport3"] {
            removeImportedModel(name)
            XCTAssertNil(findImportedRow(name), "\(name) is still in the list")
        }
    }

    /// Imports LFM3 1.7B (.litertlm, template switches thinking with enable_thinking) from Hugging Face once, or
    /// reuses the import, waits for the download, then asks the same question in AI Chat with Thinking on and off.
    /// Deletes the model at the end (and in teardown on failure unless THINK_KEEP_ON_FAILURE=1, so a fixed test can
    /// rerun without downloading again).
    func test94_importedLiteRtLmThinkingToggle() throws {
        // THINK_MODEL_NAME: reuse an import that got another name (never import twice).
        let name = environment["THINK_MODEL_NAME"] ?? "LFM3ThinkCheck"
        let fileName = "LFM3-1.7B_mixed_int4_ekv2048.litertlm"
        let question = "What is 17 + 25? Answer briefly."
        var cleanedUp = false
        addTeardownBlock { [weak self] in
            guard let self, !cleanedUp, self.environment["THINK_KEEP_ON_FAILURE"] != "1" else { return }
            self.continueAfterFailure = true
            self.launch([])
            self.tap("home_models_button")
            self.removeImportedModel(name, category: "text_models")
            print("THINK_TEST: teardown removed \(name): \(self.findImportedRow(name, category: "text_models") == nil)")
        }
        launch([])
        tap("home_models_button")

        // (1) Reuse the import, or import it once.
        var row = findImportedRow(name, category: "text_models")
        if row == nil && environment["THINK_NO_IMPORT"] == "1" {
            XCTFail("\(name) is not in the list and THINK_NO_IMPORT=1"); return
        }
        if row == nil {
            print("THINK_TEST: importing \(name)")
            let importButton = app.buttons["Import External Model"]
            XCTAssertTrue(importButton.waitForExistence(timeout: 15), "Missing import button")
            importButton.tap()
            let liteRT = app.buttons["LiteRT-LM"]
            XCTAssertTrue(liteRT.waitForExistence(timeout: 10), "Missing LiteRT-LM tab")
            liteRT.tap()
            pause(1)
            let search = app.textFields["Search GGUF or LiteRT-LM models"]
            XCTAssertTrue(search.waitForExistence(timeout: 10), "Missing Hugging Face search")
            search.tap()
            search.typeText("LFM3-1.7B-LiteRT\n")
            let result = app.buttons.matching(NSPredicate(format: "label CONTAINS %@", fileName)).firstMatch
            XCTAssertTrue(result.waitForExistence(timeout: 60), "No Hugging Face result for \(fileName)")
            reveal(result)
            result.tap()
            let nameField = app.textFields["Model Name"]
            XCTAssertTrue(nameField.waitForExistence(timeout: 10))
            // Put the cursor at the end of the prefilled name before deleting it.
            nameField.coordinate(withNormalizedOffset: CGVector(dx: 0.97, dy: 0.5)).tap()
            if let current = nameField.value as? String, !current.isEmpty, current != "Model Name" {
                nameField.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: current.count + 4))
            }
            nameField.typeText(name)
            XCTAssertEqual(nameField.value as? String, name, "Model Name field does not hold \(name)")
            let importModel = app.buttons["Import Model"]
            XCTAssertTrue(importModel.waitForExistence(timeout: 10))
            importModel.tap()
            row = findImportedRow(name, category: "text_models")
        } else {
            print("THINK_TEST: reusing existing \(name)")
        }
        guard let row else { XCTFail("\(name) is not under Text Models"); return }

        // (2) Wait for the download (resume, never re-import, if it paused or failed).
        var polls = 0
        var resumes = 0
        let downloaded = waitUntil(timeout: 30 * 60, poll: 10) {
            let state = row.value as? String
            if state == "downloaded" { return true }
            if polls % 6 == 0 {
                let progress = self.app.progressIndicators.firstMatch
                print("THINK_TEST: download state=\(state ?? "-") progress=\(progress.exists ? String(describing: progress.value) : "-")")
            }
            polls += 1
            if state == "error" || state == "paused" || state == "notDownloaded", resumes < 3 {
                let download = self.element("model_download_\(name)")
                if download.exists { resumes += 1; download.tap(); print("THINK_TEST: resumed download (\(state ?? "-"))") }
            }
            return false
        }
        XCTAssertTrue(downloaded, "\(name) did not finish downloading (state \(String(describing: row.value)))")
        print("THINK_TEST: downloaded")
        goBack()

        // (3) AI Chat: new chat, select the model, the thinking switch must be shown.
        openFeature("chat")
        newChat()
        tap("chat_settings_button")
        tap("chat_settings_model_menu")
        let menuItem = app.buttons[name]
        XCTAssertTrue(menuItem.waitForExistence(timeout: 10), "AI Chat does not list \(name)")
        menuItem.tap()
        pause(1.5)
        let toggle = thinkingSwitch()
        print("THINK_TEST: thinking toggle shown=\(toggle != nil) value=\(String(describing: toggle?.value))")
        attachScreen("settings_thinking_toggle")
        guard let toggle else { XCTFail("No thinking toggle for \(name)"); return }

        // (4) Thinking ON.
        setSwitch(toggle, on: true)
        print("THINK_TEST: thinking set ON, value=\(String(describing: toggle.value))")
        tap("chat_settings_load_button")
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 1) { !self.element("chat_settings_load_button").exists }, "Model did not load")
        let on = askAndRead(question, label: "ON")

        // (5) Thinking OFF, new chat, same question.
        tap("chat_settings_button")
        guard let toggleOff = thinkingSwitch() else { XCTFail("Thinking toggle gone"); return }
        setSwitch(toggleOff, on: false)
        print("THINK_TEST: thinking set OFF, value=\(String(describing: toggleOff.value))")
        let done = element("chat_settings_done_button")
        for _ in 0..<3 where done.exists {
            done.tap()
            pause(1)
        }
        newChat()
        let off = askAndRead(question, label: "OFF")

        // (6) Summary.
        print("THINK_TEST: SUMMARY toggle=shown ON thinkingPanel=\(on.panel) OFF thinkingPanel=\(off.panel)")
        print("THINK_TEST: SUMMARY ON answer=\(on.answer)")
        print("THINK_TEST: SUMMARY OFF answer=\(off.answer)")

        // (7) Back to Home and delete the model.
        tap("line.3.horizontal")
        tap("arrow.left")
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15))
        tap("home_models_button")
        removeImportedModel(name, category: "text_models")
        pause(2)
        let gone = findImportedRow(name, category: "text_models") == nil
        print("THINK_TEST: model deleted=\(gone)")
        cleanedUp = gone
        XCTAssertTrue(gone, "\(name) is still in the list")
        XCTAssertTrue(on.panel, "Thinking ON showed no thinking panel")
        XCTAssertFalse(off.panel, "Thinking OFF still showed a thinking panel")
    }

    /// Imports Gemma 3 1B (.litertlm) from Hugging Face once, kills the app while it downloads, relaunches, and checks
    /// the import is not marked downloaded (nor offered in AI Chat) until its download, which must resume by itself,
    /// finishes; then it must load and answer in AI Chat. Deletes the model at the end, and in teardown on failure
    /// unless INTERRUPT_KEEP_ON_FAILURE=1 (so a fixed test can rerun on the same import without downloading again).
    func test95_interruptedImportIsNotMarkedDownloaded() throws {
        // INTERRUPT_MODEL_NAME: another import name (an earlier name can be stuck on stale background resume data).
        let name = environment["INTERRUPT_MODEL_NAME"] ?? "Gemma3InterruptMirror"
        let category = "text_models"
        let fileName = "Gemma3-1B-IT_multi-prefill-seq_q4_ekv4096.litertlm"
        var cleanedUp = false
        addTeardownBlock { [weak self] in
            guard let self, !cleanedUp, self.environment["INTERRUPT_KEEP_ON_FAILURE"] != "1" else { return }
            self.continueAfterFailure = true
            self.launch([])
            self.tap("home_models_button")
            self.removeImportedModel(name, category: category)
            print("INTERRUPT_TEST: teardown removed \(name): \(self.findImportedRow(name, category: category) == nil)")
        }
        func progressText() -> String {
            let progress = app.progressIndicators.firstMatch
            return progress.exists ? String(describing: progress.value ?? "-") : "-"
        }
        launch([])
        tap("home_models_button")
        // Earlier test imports whose downloads never started (their saved URLs are local paths): remove them.
        for old in ["Gemma3InterruptCheck", "Gemma3InterruptRun", "Gemma3InterruptFix"] where old != name {
            guard findImportedRow(old, category: category) != nil else { continue }
            removeImportedModel(old, category: category)
            pause(1)
            print("INTERRUPT_TEST: old \(old) removed: \(findImportedRow(old, category: category) == nil)")
        }

        // (1) Import once (reuse an existing import after a failed run; never import twice).
        // A finished import cannot test the interruption: delete it and import once more. An unfinished one is reused.
        var row = findImportedRow(name, category: category)
        var interrupted = false
        if let existing = row, (existing.value as? String) == "downloaded" {
            print("INTERRUPT_TEST: existing \(name) already downloaded, deleting it for one fresh import")
            removeImportedModel(name, category: category)
            pause(2)
            row = findImportedRow(name, category: category)
            XCTAssertNil(row, "Could not delete the finished \(name)")
            if row != nil { return }
        }
        if let existing = row {
            print("INTERRUPT_TEST: reusing existing \(name) state=\(String(describing: existing.value))")
        } else {
            print("INTERRUPT_TEST: importing \(name)")
            let importButton = app.buttons["Import External Model"]
            XCTAssertTrue(importButton.waitForExistence(timeout: 15), "Missing import button")
            importButton.tap()
            let liteRT = app.buttons["LiteRT-LM"]
            XCTAssertTrue(liteRT.waitForExistence(timeout: 10), "Missing LiteRT-LM tab")
            liteRT.tap()
            pause(1)
            let search = app.textFields["Search GGUF or LiteRT-LM models"]
            XCTAssertTrue(search.waitForExistence(timeout: 10), "Missing Hugging Face search")
            search.tap()
            // The app's own public mirror (litert-community/Gemma3-1B-IT is gated: 401 without a token).
            search.typeText("timmyboy26/Gemma3-1B-IT\n")
            let result = app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "timmyboy26/Gemma3-1B-IT/\(fileName)")).firstMatch
            XCTAssertTrue(result.waitForExistence(timeout: 60), "No Hugging Face result for \(fileName)")
            reveal(result)
            result.tap()
            let nameField = app.textFields["Model Name"]
            XCTAssertTrue(nameField.waitForExistence(timeout: 10))
            // Put the cursor at the end of the prefilled name before deleting it.
            nameField.coordinate(withNormalizedOffset: CGVector(dx: 0.97, dy: 0.5)).tap()
            if let current = nameField.value as? String, !current.isEmpty, current != "Model Name" {
                nameField.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: current.count + 4))
            }
            nameField.typeText(name)
            XCTAssertEqual(nameField.value as? String, name, "Model Name field does not hold \(name)")
            let importModel = app.buttons["Import Model"]
            XCTAssertTrue(importModel.waitForExistence(timeout: 10))
            importModel.tap()
            row = findImportedRow(name, category: category)
        }
        if let row {
            // Wait for the download to run, ideally with some progress, then kill the app mid-download.
            var expanded = false
            var resumed = false
            var seen: [String] = []
            let running = waitUntil(timeout: 60, poll: 0.5) {
                let state = row.value as? String ?? "-"
                if seen.last != state { seen.append(state) }
                // A reused import left stopped: resume it once (no new import) so it can be interrupted.
                if !resumed, state == "paused" || state == "notDownloaded" || state == "error" {
                    let resume = self.element("model_download_\(name)")
                    if !resume.exists && !expanded { expanded = true; row.tap(); self.pause(1) }
                    if resume.exists { resumed = true; resume.tap(); print("INTERRUPT_TEST: resumed import once (\(state))") }
                }
                return state == "downloading"
            }
            print("INTERRUPT_TEST: (1) states while waiting for the download: \(seen.joined(separator: " -> "))")
            _ = waitUntil(timeout: 8, poll: 0.5) {
                let text = progressText()
                return text != "-" && text != "0%" && text != "0"
            }
            let stateBefore = row.value as? String ?? "-"
            print("INTERRUPT_TEST: (1) before kill state=\(stateBefore) progress=\(progressText()) running=\(running)")
            attachScreen("interrupt_before_kill")
            XCTAssertNotEqual(stateBefore, "downloaded", "Download finished before the app could be killed")
            guard running, stateBefore != "downloaded" else {
                XCTFail("\(name) download did not start (state \(stateBefore))"); return
            }

            // (2) Kill the app while it downloads, wait, relaunch.
            app.terminate()
            print("INTERRUPT_TEST: (2) app terminated")
            sleep(5)
            interrupted = true
        } else {
            XCTFail("\(name) is not under Text Models"); return
        }

        let relaunched = Date()
        if interrupted {
            launch([])
            tap("home_models_button")
            // (3) Right after relaunch: not downloaded, and not offered in AI Chat.
            guard let after = findImportedRow(name, category: category) else { XCTFail("\(name) gone after relaunch"); return }
            let stateAfter = after.value as? String ?? "-"
            print("INTERRUPT_TEST: (3) after relaunch state=\(stateAfter) progress=\(progressText()) seconds=\(Int(Date().timeIntervalSince(relaunched)))")
            attachScreen("interrupt_after_relaunch")
            XCTAssertNotEqual(stateAfter, "downloaded", "Interrupted import is marked downloaded after relaunch")
            goBack()
            let listed = chatListsModel(name)
            print("INTERRUPT_TEST: (3) AI Chat lists \(name) while incomplete: \(listed)")
            XCTAssertFalse(listed, "AI Chat offers the incomplete import")
            tap("home_models_button")
        }

        // (4) The download must resume by itself (no taps on Resume).
        guard let waitRow = findImportedRow(name, category: category) else { XCTFail("\(name) is not under Text Models"); return }
        var polls = 0
        var states: [String] = []
        let downloaded = waitUntil(timeout: 20 * 60, poll: 10) {
            let state = waitRow.value as? String ?? "-"
            if states.last != state { states.append(state) }
            if state == "downloaded" { return true }
            if polls % 3 == 0 { print("INTERRUPT_TEST: (4) state=\(state) progress=\(progressText())") }
            polls += 1
            return false
        }
        let seconds = Int(Date().timeIntervalSince(relaunched))
        print("INTERRUPT_TEST: (4) resumed by itself and finished=\(downloaded) seconds after relaunch=\(seconds) state sequence=\(states.joined(separator: " -> "))")
        attachScreen("interrupt_download_done")
        XCTAssertTrue(downloaded, "\(name) did not finish downloading by itself (state \(String(describing: waitRow.value)))")
        guard downloaded else { return }
        goBack()

        // (5) AI Chat: select, load, ask.
        openFeature("chat")
        newChat()
        tap("chat_settings_button")
        tap("chat_settings_model_menu")
        let menuItem = app.buttons[name]
        XCTAssertTrue(menuItem.waitForExistence(timeout: 10), "AI Chat does not list \(name)")
        menuItem.tap()
        pause(1.5)
        tap("chat_settings_load_button")
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 1) { !self.element("chat_settings_load_button").exists }, "Model did not load")
        let reply = askAndRead("What is 2 + 3? Answer briefly.", label: "INTERRUPT")
        print("INTERRUPT_TEST: (5) reply=\(reply.answer.prefix(500))")
        XCTAssertFalse(reply.answer.contains("not downloaded locally"), "Model is not downloaded locally")
        XCTAssertTrue(reply.answer.contains("5"), "Reply does not contain 5")

        // (6) Back to Home and delete the model.
        tap("line.3.horizontal")
        tap("arrow.left")
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15))
        tap("home_models_button")
        removeImportedModel(name, category: category)
        pause(2)
        let gone = findImportedRow(name, category: category) == nil
        print("INTERRUPT_TEST: (6) model deleted=\(gone)")
        cleanedUp = gone
        XCTAssertTrue(gone, "\(name) is still in the list")
    }

    /// Removes the imports test95 may leave behind (its failure path keeps the import for a rerun).
    func test96_removeInterruptTestModels() throws {
        launch([])
        tap("home_models_button")
        for name in ["Gemma3InterruptMirror", "Gemma3InterruptFix", "Gemma3InterruptRun", "Gemma3InterruptCheck"] {
            removeImportedModel(name, category: "text_models")
            pause(1)
            let gone = findImportedRow(name, category: "text_models") == nil
            print("INTERRUPT_TEST: cleanup \(name) gone=\(gone)")
            XCTAssertTrue(gone, "\(name) is still in the list")
        }
    }

    /// AI Chat's new-chat button.
    private func newChat() {
        let button = element("square.and.pencil")
        if button.waitForExistence(timeout: 10) { button.tap(); pause(1) } else { print("THINK_TEST: no new-chat button") }
    }

    /// The Enable Thinking switch in AI Chat settings (the switch on the same row as its title), or nil.
    private func thinkingSwitch() -> XCUIElement? {
        let title = app.staticTexts["Enable Thinking"]
        guard waitUntil(timeout: 8, { title.exists }) else { return nil }
        reveal(title)
        let y = title.frame.midY
        let candidates = app.switches.allElementsBoundByIndex.filter { abs($0.frame.midY - y) < 30 }
        return candidates.first
    }

    private func setSwitch(_ toggle: XCUIElement, on: Bool) {
        let wanted = on ? "1" : "0"
        for attempt in 0..<3 where (toggle.value as? String) != wanted {
            if attempt == 0 { toggle.tap() } else { toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.85, dy: 0.5)).tap() }
            pause(0.8)
        }
        XCTAssertEqual(toggle.value as? String, wanted, "Thinking switch did not turn \(on ? "on" : "off")")
    }

    /// Sends a question in AI Chat, waits for the reply, and returns whether a thinking panel showed and the texts.
    private func askAndRead(_ question: String, label: String) -> (panel: Bool, answer: String) {
        typeInto("chat_input", question)
        tap("chat_send_button")
        let send = element("chat_send_button")
        let started = Date()
        var sawPanelWhileStreaming = false
        // The thinking drawer is a button ("AI is thinking..." while streaming, then "Thinking (N tokens)"); the
        // typing indicator shown before the first token is plain text with the same "AI is thinking..." label.
        let panelQuery = app.buttons.matching(
            NSPredicate(format: "label BEGINSWITH 'Thinking (' OR label BEGINSWITH 'AI is thinking'"))
        _ = waitUntil(timeout: 60, poll: 0.5) { (send.value as? String) == "generating" }
        let finished = waitUntil(timeout: 10 * 60, poll: 1) {
            if panelQuery.firstMatch.exists { sawPanelWhileStreaming = true }
            return (send.value as? String) == "idle"
        }
        XCTAssertTrue(finished, "Thinking \(label): reply never finished")
        pause(1.5)
        let seconds = Int(Date().timeIntervalSince(started))
        let panel = panelQuery.firstMatch.exists
        let panelLabel = panel ? panelQuery.firstMatch.label : "-"
        let texts = screenTexts().filter { $0 != question && !$0.hasPrefix("Thinking (") }
        attachScreen("thinking_\(label)_reply")
        print("THINK_TEST: \(label) seconds=\(seconds) thinkingPanel=\(panel) panelLabel=\(panelLabel) sawPanelWhileStreaming=\(sawPanelWhileStreaming)")
        print("THINK_TEST: \(label) screen texts: \(texts.joined(separator: " | ").prefix(800))")
        if panel {
            // Expand the collapsed panel to read the thoughts.
            let before = Set(screenTexts())
            panelQuery.firstMatch.tap()
            pause(1)
            let thoughts = screenTexts().filter { !before.contains($0) }
            attachScreen("thinking_\(label)_expanded")
            print("THINK_TEST: \(label) thinking text: \(thoughts.joined(separator: " | ").prefix(600))")
            panelQuery.firstMatch.tap()
            pause(0.5)
        }
        XCTAssertFalse(texts.contains { $0.contains("not downloaded locally") }, "Thinking \(label): the model did not load")
        return (panel || sawPanelWhileStreaming, texts.joined(separator: " | "))
    }

    private func screenTexts() -> [String] {
        let labels = app.staticTexts.allElementsBoundByIndex.map(\.label)
        let views = app.textViews.allElementsBoundByIndex.compactMap { $0.value as? String }
        return (labels + views).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
    }

    private func attachScreen(_ name: String) {
        let attachment = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    /// The row of an imported model under a category (Multimodal Models by default; opening its family), or nil.
    private func findImportedRow(_ name: String, category: String = "vision_models") -> XCUIElement? {
        selectCategory(category)
        let row = element("model_row_\(name)")
        if row.waitForExistence(timeout: 3) { return row }
        let family = element("model_family_\(name)")
        reveal(family, maxSwipes: 40)
        guard family.exists else { return nil }
        family.tap()
        guard row.waitForExistence(timeout: 10) else { return nil }
        reveal(row)
        return row
    }

    /// Deletes an imported model (cancelling its download) if it is in the list.
    private func removeImportedModel(_ name: String, category: String = "vision_models") {
        guard let row = findImportedRow(name, category: category) else { return }
        for _ in 0..<2 {
            let candidates = [element("model_delete_\(name)"), row.buttons["xmark"], row.buttons["trash"],
                              app.buttons["xmark"], app.buttons["trash"]]
            if let button = candidates.first(where: { $0.exists }) {
                button.tap()
                pause(1)
                if app.alerts.firstMatch.exists { app.alerts.firstMatch.buttons.element(boundBy: app.alerts.firstMatch.buttons.count - 1).tap() }
                print("IMPORT_TEST: removed \(name)")
                return
            }
            row.tap()
            pause(1)
        }
        print("IMPORT_TEST: no delete button for \(name)")
    }

    /// Settings > Storage: waits for the sizes, screenshots every part of the list, prints what it shows, and deletes
    /// only the temporary files (the app rebuilds them). Nothing else is deleted.
    func test97_storageScreen() throws {
        launch([])
        tap("home_settings_button")
        let row = element("settings_storage")
        reveal(row)
        XCTAssertTrue(row.waitForExistence(timeout: 15), "Missing Storage row in Settings")
        row.tap()
        XCTAssertTrue(app.staticTexts["Storage"].waitForExistence(timeout: 10), "Storage screen did not open")
        let started = Date()
        XCTAssertTrue(waitUntil(timeout: 120, poll: 1) {
            app.staticTexts.matching(NSPredicate(format: "label == 'Calculating…'")).count == 0
        }, "Sizes never finished calculating")
        print("STORAGE_TEST: sizes ready after \(Int(Date().timeIntervalSince(started))) s")
        for page in 0..<8 {
            let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot(), quality: .original)
            shot.name = "storage_\(page)"
            shot.lifetime = .keepAlways
            add(shot)
            let texts = app.staticTexts.allElementsBoundByIndex.map(\.label).filter { !$0.isEmpty }
            print("STORAGE_TEST: page \(page): " + texts.joined(separator: " | "))
            let before = texts
            app.swipeUp()
            pause(1)
            if app.staticTexts.allElementsBoundByIndex.map(\.label).filter({ !$0.isEmpty }) == before { break }
        }
        // The trash button on the "Temporary files" row (the same height on screen as its title). The list was
        // scrolled to the end above; go back up until the row is on screen.
        let title = app.staticTexts["Temporary files"]
        for _ in 0..<10 where !(title.exists && title.isHittable) {
            app.swipeDown()
            pause(0.5)
        }
        guard title.exists else { print("STORAGE_TEST: no temporary files item (nothing to delete)"); return }
        let rowY = title.frame.midY
        let trash = app.buttons.allElementsBoundByIndex.first { abs($0.frame.midY - rowY) < 30 && $0.frame.minX > title.frame.maxX }
        XCTAssertNotNil(trash, "No delete button on the Temporary files row")
        guard let trash else { return }
        print("STORAGE_TEST: tapping delete on Temporary files (button \(trash.identifier) \(trash.label))")
        trash.tap()
        pause(1)
        let alert = app.alerts.firstMatch
        if alert.waitForExistence(timeout: 5) {
            print("STORAGE_TEST: confirm: \(alert.label) | " + alert.staticTexts.allElementsBoundByIndex.map(\.label).joined(separator: " | "))
            let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot(), quality: .original)
            shot.name = "storage_confirm"
            shot.lifetime = .keepAlways
            add(shot)
            let delete = alert.buttons.allElementsBoundByIndex.first { $0.label.localizedCaseInsensitiveContains("delete") }
            XCTAssertNotNil(delete, "Confirm dialog has no Delete button")
            delete?.tap()
        } else {
            XCTFail("Deleting temporary files showed no confirm dialog")
            return
        }
        pause(4)
        // The row goes away once nothing is left to delete.
        let tempNow = app.staticTexts["Temporary files"]
        let size = tempNow.exists ? app.staticTexts.allElementsBoundByIndex.first { abs($0.frame.midY - tempNow.frame.midY) < 30 && $0.label.hasSuffix("B") }?.label : nil
        print("STORAGE_TEST: after delete: temporary files row exists=\(tempNow.exists) size=\(size ?? "-")")
        let after = XCTAttachment(screenshot: XCUIScreen.main.screenshot(), quality: .original)
        after.name = "storage_after_delete"
        after.lifetime = .keepAlways
        add(after)
    }

    // MARK: - Storage: deleting models

    static let storageTestLLM = "LFM-2.5 1.2B Thinking (Q4_0)"
    static let storageTestImage = CatalogModel(name: "Stable Diffusion v1.5", id: "sd_v1.5_f16.ckpt", categoryKey: "image_generation_models")
    static let ownerImageModel = CatalogModel(name: "Counterfeit v3.0 (8-bit)", id: "counterfeit_v3.0_q6p_q8p.ckpt", categoryKey: "image_generation_models")

    /// A: downloads one small LLM, loads it in AI Chat and gets a reply, then tries to delete it from Storage (records
    /// whether the in-use notice shows), and finally deletes it and checks Storage, AI Models and AI Chat's menu.
    func test98_storageDeleteLoadedModel() throws {
        let model = Self.catalogLLM(environment["STORAGE_TEST_LLM"] ?? Self.storageTestLLM)
        let itemID = "model:\(model.defaultId)"
        launch([])
        ensureDownloaded(model)

        // Load it in AI Chat and get a reply.
        openFeature("chat")
        tap("chat_settings_button")
        tap("chat_settings_model_menu")
        let menuItem = app.buttons[model.name]
        XCTAssertTrue(menuItem.waitForExistence(timeout: 10), "AI Chat's menu does not list \(model.name)")
        menuItem.tap()
        pause(1)
        tap("chat_settings_load_button")
        XCTAssertTrue(waitUntil(timeout: 5 * 60, poll: 1) { !self.element("chat_settings_done_button").exists },
                      "Chat settings did not close after loading")
        typeInto("chat_input", "Hi")
        tap("chat_send_button")
        let send = element("chat_send_button")
        _ = waitUntil(timeout: 60, poll: 0.5) { (send.value as? String) == "generating" }
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 1) { (send.value as? String) == "idle" }, "Reply never finished")
        pause(1.5)
        let reply = screenTexts().filter { $0 != "Hi" }
        print("STORAGE_A: chat reply screen texts: \(reply.joined(separator: " | ").prefix(600))")
        attachScreen("A1_chat_reply")
        tap("chat_settings_button")
        let unload = app.buttons["Unload model"]
        print("STORAGE_A: chat settings shows Unload model (model loaded): \(unload.waitForExistence(timeout: 5))")
        attachScreen("A2_chat_settings_loaded")
        let done = element("chat_settings_done_button")
        for _ in 0..<3 where done.exists { done.tap(); pause(1) }

        // Storage is reached from Home > Settings: leave AI Chat the normal way.
        tap("line.3.horizontal")
        tap("arrow.left")
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15))
        openStorage()
        let trash = storageButton(itemID)
        XCTAssertTrue(revealStorageItem(trash), "Storage does not list \(itemID)")
        print("STORAGE_A: storage row: \(storageRowTexts(trash))")
        trash.tap()
        pause(1)
        let alert = app.alerts.firstMatch
        XCTAssertTrue(alert.waitForExistence(timeout: 5), "No dialog after tapping delete")
        let firstTexts = alertTexts(alert)
        print("STORAGE_A: first tap (after leaving AI Chat) dialog: \(firstTexts)")
        attachScreen("A3_first_tap_dialog")
        if firstTexts.contains("is in use") {
            alert.buttons["OK"].tap()
        } else {
            alert.buttons["Cancel"].tap()
        }
        pause(1)
        print("STORAGE_A: still listed after first tap: \(storageButton(itemID).exists)")

        // Delete it.
        XCTAssertTrue(revealStorageItem(trash))
        trash.tap()
        XCTAssertTrue(alert.waitForExistence(timeout: 5), "No confirm dialog")
        let confirmTexts = alertTexts(alert)
        print("STORAGE_A: delete dialog: \(confirmTexts)")
        guard alert.label.contains(model.name), let delete = alert.buttons.allElementsBoundByIndex.first(where: { $0.label == "Delete" }) else {
            XCTFail("Dialog does not name \(model.name) or has no Delete: \(confirmTexts)")
            if alert.buttons["Cancel"].exists { alert.buttons["Cancel"].tap() } else if alert.buttons["OK"].exists { alert.buttons["OK"].tap() }
            return
        }
        delete.tap()
        pause(3)
        if app.alerts.firstMatch.exists {
            print("STORAGE_A: dialog after Delete: \(alertTexts(app.alerts.firstMatch))")
            attachScreen("A4_after_delete_dialog")
            app.alerts.firstMatch.buttons.firstMatch.tap()
        }
        _ = waitUntil(timeout: 120, poll: 1) { app.staticTexts.matching(NSPredicate(format: "label == 'Calculating…'")).count == 0 }
        let listed = storageListsItem(itemID)
        print("STORAGE_A: storage lists \(itemID) after delete: \(listed)")
        attachScreen("A5_storage_after_delete")
        XCTAssertFalse(listed, "Storage still lists \(model.name)")
        backToHome()

        // AI Models shows it not downloaded.
        tap("home_models_button")
        selectCategory(model.categoryKey)
        let row = element("model_row_\(model.name)")
        if !row.waitForExistence(timeout: 3) {
            let family = element("model_family_\(model.familyTitle)")
            reveal(family)
            family.tap()
        }
        XCTAssertTrue(row.waitForExistence(timeout: 10), "Missing model row \(model.name)")
        reveal(row)
        print("STORAGE_A: AI Models state of \(model.name): \(String(describing: row.value))")
        attachScreen("A6_ai_models_after_delete")
        XCTAssertNotEqual(row.value as? String, "downloaded")
        goBack()
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15))
        let chatLists = chatListsModel(model.name)
        print("STORAGE_A: AI Chat menu lists \(model.name) after delete: \(chatLists)")
        XCTAssertFalse(chatLists)
    }

    /// B1: downloads Stable Diffusion v1.5 (shares the SD 1.5 VAE with the owner's Counterfeit v3.0) and shows Storage.
    func test99a_drawThingsSharedDownload() throws {
        launch([])
        ensureDownloaded(Self.storageTestImage)
        openStorage()
        for id in ["model:\(Self.storageTestImage.defaultId)", "model:\(Self.ownerImageModel.defaultId)"] {
            let button = storageButton(id)
            let found = revealStorageItem(button)
            print("STORAGE_B: storage lists \(id): \(found) row: \(found ? storageRowTexts(button) : "-")")
            attachScreen("B1_storage_\(id)")
        }
    }

    /// B2: deletes Stable Diffusion v1.5 from Storage, then checks Counterfeit v3.0 is still downloaded and generates
    /// one image with it.
    func test99b_drawThingsSharedDelete() throws {
        let test = Self.storageTestImage
        let owner = Self.ownerImageModel
        launch(["-sd_selected_model_id", owner.defaultId,
                "-screenshot_image_prompt", "a wooden cabin in snowy mountains at sunset, detailed"])
        openStorage()
        let itemID = "model:\(test.defaultId)"
        let trash = storageButton(itemID)
        XCTAssertTrue(revealStorageItem(trash), "Storage does not list \(itemID)")
        print("STORAGE_B: storage row before delete: \(storageRowTexts(trash))")
        trash.tap()
        let alert = app.alerts.firstMatch
        XCTAssertTrue(alert.waitForExistence(timeout: 5), "No confirm dialog")
        let texts = alertTexts(alert)
        print("STORAGE_B: delete dialog: \(texts)")
        attachScreen("B2_confirm")
        guard alert.label.contains(test.name), !alert.label.contains("Counterfeit"),
              let delete = alert.buttons.allElementsBoundByIndex.first(where: { $0.label == "Delete" }) else {
            XCTFail("Dialog does not name \(test.name): \(texts)")
            if alert.buttons["Cancel"].exists { alert.buttons["Cancel"].tap() } else if alert.buttons["OK"].exists { alert.buttons["OK"].tap() }
            return
        }
        delete.tap()
        pause(3)
        if app.alerts.firstMatch.exists {
            print("STORAGE_B: dialog after Delete: \(alertTexts(app.alerts.firstMatch))")
            app.alerts.firstMatch.buttons.firstMatch.tap()
        }
        _ = waitUntil(timeout: 120, poll: 1) { app.staticTexts.matching(NSPredicate(format: "label == 'Calculating…'")).count == 0 }
        print("STORAGE_B: storage lists \(itemID) after delete: \(storageListsItem(itemID))")
        let ownerButton = storageButton("model:\(owner.defaultId)")
        let ownerListed = revealStorageItem(ownerButton)
        print("STORAGE_B: storage lists \(owner.name) after delete: \(ownerListed) row: \(ownerListed ? storageRowTexts(ownerButton) : "-")")
        attachScreen("B3_storage_after_delete")
        backToHome()

        // AI Models: the test model is not downloaded, Counterfeit still is.
        tap("home_models_button")
        selectCategory(test.categoryKey)
        for model in [test, owner] {
            let row = element("model_row_\(model.name)")
            if !row.waitForExistence(timeout: 3) {
                let family = element("model_family_\(model.familyTitle)")
                reveal(family, maxSwipes: 20)
                if family.exists { family.tap() }
            }
            reveal(row, maxSwipes: 20)
            print("STORAGE_B: AI Models state of \(model.name): \(row.exists ? String(describing: row.value) : "row not found")")
        }
        attachScreen("B4_ai_models")
        goBack()
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15))

        // Counterfeit still loads and generates.
        openFeature("image_generator")
        pause(2)
        attachScreen("B5_image_generator")
        tap("image_generate_button")
        let result = element("image_result")
        let started = Date()
        let generated = waitForElement(result, timeout: 20 * 60)
        _ = waitUntil(timeout: 120, poll: 1) { !self.app.activityIndicators.firstMatch.exists }
        print("STORAGE_B: Counterfeit generated an image: \(generated) after \(Int(Date().timeIntervalSince(started))) s")
        attachScreen("B6_counterfeit_result")
        XCTAssertTrue(generated, "Counterfeit did not generate an image")
        goBack()
    }

    // MARK: - Model folder move (Documents/RunAnywhere/Models -> Application Support/Models)
    /// Loads one small owner LLM in AI Chat from the new folder and gets a reply to "Hi".
    func test101_chatAfterMove() throws {
        let name = environment["MOVE_TEST_LLM"] ?? "LFM-2.5 1.2B Instruct (Q4_0)"
        launch([])
        openFeature("chat")
        tap("chat_settings_button")
        tap("chat_settings_model_menu")
        let menuItem = app.buttons[name]
        XCTAssertTrue(menuItem.waitForExistence(timeout: 10), "AI Chat's menu does not list \(name)")
        menuItem.tap()
        pause(1)
        tap("chat_settings_load_button")
        let started = Date()
        XCTAssertTrue(waitUntil(timeout: 5 * 60, poll: 1) { !self.element("chat_settings_done_button").exists },
                      "Chat settings did not close after loading")
        print("MOVE_TEST: chat model loaded after \(Int(Date().timeIntervalSince(started))) s")
        newChat()
        typeInto("chat_input", "Hi")
        tap("chat_send_button")
        let send = element("chat_send_button")
        _ = waitUntil(timeout: 60, poll: 0.5) { (send.value as? String) == "generating" }
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 1) { (send.value as? String) == "idle" }, "Reply never finished")
        pause(1.5)
        let reply = screenTexts().filter { $0 != "Hi" }
        print("MOVE_TEST: chat reply screen texts: \(reply.joined(separator: " | ").prefix(600))")
        attachScreen("C1_chat_reply")
        XCTAssertFalse(reply.contains { $0.contains("not downloaded locally") }, "Model did not load")
        // Unload so the next test starts clean.
        tap("chat_settings_button")
        let unload = app.buttons["Unload model"]
        if unload.waitForExistence(timeout: 5) { unload.tap(); pause(2) }
        let done = element("chat_settings_done_button")
        for _ in 0..<3 where done.exists { done.tap(); pause(1) }
    }

    /// Generates one image with the owner's Counterfeit v3.0 (Draw Things files at the top of the new folder).
    func test102_imageAfterMove() throws {
        launch(["-sd_selected_model_id", Self.ownerImageModel.defaultId,
                "-screenshot_image_prompt", "a wooden cabin in snowy mountains at sunset, detailed"])
        openFeature("image_generator")
        pause(2)
        attachScreen("I1_image_generator")
        let texts = screenTexts()
        print("MOVE_TEST: image generator texts: \(texts.joined(separator: " | ").prefix(500))")
        tap("image_generate_button")
        let result = element("image_result")
        let started = Date()
        let generated = waitForElement(result, timeout: 20 * 60)
        _ = waitUntil(timeout: 120, poll: 1) { !self.app.activityIndicators.firstMatch.exists }
        print("MOVE_TEST: Counterfeit generated an image: \(generated) after \(Int(Date().timeIntervalSince(started))) s")
        attachScreen("I2_counterfeit_result")
        XCTAssertTrue(generated, "Counterfeit did not generate an image")
        if !generated { print("MOVE_TEST: screen after failure: \(screenTexts().joined(separator: " | ").prefix(600))") }
        goBack()
    }

    private func dumpButtons(_ tag: String) {
        for b in app.buttons.allElementsBoundByIndex where b.identifier.hasPrefix("storage_") || b.identifier.hasPrefix("media_") {
            print("MOVE_TEST: \(tag) button id=\(b.identifier) label=\(b.label) y=\(Int(b.frame.midY))")
        }
    }

    /// Storage: groups start collapsed; Generated music plays in the in-app player; the test image is listed, opens,
    /// exports (share sheet, cancelled) and is deleted. Deletes only the image test102 generated.
    func test103_storageMediaAfterMove() throws {
        launch([])
        openStorage()
        attachScreen("S1_storage_entry")
        let itemRows = app.descendants(matching: .any).matching(NSPredicate(format: "identifier BEGINSWITH 'storage_item_'"))
        let groups = app.descendants(matching: .any).matching(NSPredicate(format: "identifier BEGINSWITH 'storage_group_'"))
        print("MOVE_TEST: on entry: item rows=\(itemRows.count) groups=\(groups.count)")
        for g in groups.allElementsBoundByIndex { print("MOVE_TEST: group \(g.identifier) label=\(g.label) value=\(String(describing: g.value ?? "-"))") }
        // Scroll through: still no item rows anywhere.
        var collapsedEverywhere = itemRows.count == 0
        for _ in 0..<6 { app.swipeUp(); pause(0.5); if itemRows.count > 0 { collapsedEverywhere = false } }
        attachScreen("S2_storage_entry_bottom")
        print("MOVE_TEST: every group collapsed on entry: \(collapsedEverywhere)")
        XCTAssertTrue(collapsedEverywhere, "Some group was open on entry")

        // Open "Made in the app".
        let generated = element("storage_group_generated")
        XCTAssertTrue(generated.waitForExistence(timeout: 10), "No Made in the app group")
        reveal(generated)
        generated.tap()
        pause(1)
        attachScreen("S3_generated_open")
        print("MOVE_TEST: generated group texts: \(screenTexts().joined(separator: " | ").prefix(800))")

        // Generated music: expand by tapping its title (never its trash button).
        let musicTitle = app.staticTexts["Generated music"]
        XCTAssertTrue(musicTitle.waitForExistence(timeout: 10), "No Generated music row")
        reveal(musicTitle)
        musicTitle.tap()
        pause(1.5)
        attachScreen("S4_music_expanded")
        dumpButtons("music")
        let openButtons = app.buttons.matching(identifier: "storage_media_open")
        print("MOVE_TEST: music tracks listed: \(openButtons.count)")
        XCTAssertGreaterThan(openButtons.count, 0, "Generated music lists no tracks")
        if openButtons.count > 0 {
            openButtons.firstMatch.tap()
            let play = element("media_audio_play")
            XCTAssertTrue(play.waitForExistence(timeout: 10), "Player did not open")
            pause(1)
            let timeTexts = { self.app.staticTexts.allElementsBoundByIndex.map(\.label).filter { $0.contains(":") } }
            let first = timeTexts()
            print("MOVE_TEST: player opened, play label=\(play.label) times=\(first)")
            if play.label == "Play" { play.tap() }
            pause(3)
            let second = timeTexts()
            attachScreen("S5_music_playing")
            print("MOVE_TEST: player after 3 s: play label=\(play.label) times=\(second)")
            XCTAssertNotEqual(first, second, "Player time did not advance")
            tap("media_viewer_close")
            pause(1)
        }
        // Collapse music again.
        if musicTitle.exists { reveal(musicTitle); musicTitle.tap(); pause(1) }

        // Generated images: must hold only the test image (the folder is new in this build).
        let imagesTitle = app.staticTexts["Generated images"]
        XCTAssertTrue(imagesTitle.waitForExistence(timeout: 10), "No Generated images row")
        reveal(imagesTitle)
        print("MOVE_TEST: images row: \(app.staticTexts.allElementsBoundByIndex.filter { abs($0.frame.midY - imagesTitle.frame.midY) < 34 }.map(\.label))")
        imagesTitle.tap()
        pause(1.5)
        attachScreen("S6_images_expanded")
        dumpButtons("images")
        let imageRows = app.buttons.matching(identifier: "storage_media_open")
        print("MOVE_TEST: images listed: \(imageRows.count) labels=\(imageRows.allElementsBoundByIndex.map(\.label))")
        guard imageRows.count == 1 else {
            XCTFail("Expected exactly the one test image, found \(imageRows.count); not deleting anything")
            return
        }
        let imageLabel = imageRows.firstMatch.label
        imageRows.firstMatch.tap()
        let image = element("media_image")
        print("MOVE_TEST: image viewer shows image: \(image.waitForExistence(timeout: 10))")
        attachScreen("S7_image_viewer")

        // Export: the share sheet appears, then cancel it.
        tap("media_viewer_export")
        pause(2)
        let sheet = app.otherElements["ActivityListView"]
        let sheetShown = sheet.waitForExistence(timeout: 8) || app.navigationBars["UIActivityContentView"].exists
            || app.buttons["Copy"].exists || app.cells["Copy"].exists || app.buttons["Save Image"].exists || app.cells["Save Image"].exists
        attachScreen("S8_share_sheet")
        print("MOVE_TEST: share sheet shown: \(sheetShown) buttons=\(app.buttons.allElementsBoundByIndex.prefix(25).map(\.label))")
        XCTAssertTrue(sheetShown, "Share sheet did not appear")
        let close = app.buttons["Close"].exists ? app.buttons["Close"] : app.buttons["Cancel"]
        if close.exists { close.tap() } else { app.swipeDown() }
        pause(1.5)
        print("MOVE_TEST: share sheet gone: \(!sheet.exists)")
        tap("media_viewer_close")
        pause(1)

        // Delete the test image from its row.
        let deleteButtons = app.buttons.matching(identifier: "storage_media_delete")
        XCTAssertEqual(deleteButtons.count, 1, "Expected one media delete button")
        guard deleteButtons.count == 1 else { return }
        deleteButtons.firstMatch.tap()
        let alert = app.alerts.firstMatch
        XCTAssertTrue(alert.waitForExistence(timeout: 5), "No confirm dialog")
        let texts = alertTexts(alert)
        print("MOVE_TEST: delete dialog: \(texts) (row label \(imageLabel))")
        attachScreen("S9_delete_confirm")
        guard let delete = alert.buttons.allElementsBoundByIndex.first(where: { $0.label == "Delete" }) else {
            XCTFail("No Delete in dialog"); return
        }
        delete.tap()
        pause(3)
        _ = waitUntil(timeout: 60, poll: 1) { app.staticTexts.matching(NSPredicate(format: "label == 'Calculating…'")).count == 0 }
        let left = app.buttons.matching(identifier: "storage_media_open").count
        let imagesRowExists = app.staticTexts["Generated images"].exists
        attachScreen("S10_after_delete")
        print("MOVE_TEST: after delete: media rows=\(left) Generated images row exists=\(imagesRowExists)")
        XCTAssertEqual(left, 0, "Test image still listed")
    }

    /// Quick check after the cleanup: model sizes in Storage (models still there after the App Group move), one
    /// Transcriber recording plays, and the About screen text.
    func test104_storageRecordingsAndAbout() throws {
        launch([])
        openStorage()
        attachScreen("Q1_storage")
        print("QUICK_TEST: storage: \(screenTexts().joined(separator: " | ").prefix(600))")
        let generated = element("storage_group_generated")
        XCTAssertTrue(generated.waitForExistence(timeout: 10), "No Made in the app group")
        reveal(generated)
        generated.tap()
        pause(1)
        let rec = app.staticTexts["Transcriber recordings"]
        XCTAssertTrue(rec.waitForExistence(timeout: 10), "No Transcriber recordings row")
        reveal(rec)
        rec.tap()
        pause(1.5)
        // The files are listed under the row, often below the bottom edge: scroll them into view.
        app.swipeUp()
        pause(1)
        attachScreen("Q1b_recordings_expanded")
        let openButtons = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'storage_media_'"))
        print("QUICK_TEST: recordings listed: \(openButtons.count) \(openButtons.allElementsBoundByIndex.map(\.identifier))")
        XCTAssertGreaterThan(openButtons.count, 0, "Transcriber recordings lists no files")
        if openButtons.count > 0 {
            openButtons.firstMatch.tap()
            let play = element("media_audio_play")
            XCTAssertTrue(play.waitForExistence(timeout: 10), "Player did not open")
            pause(1)
            let times = { self.app.staticTexts.allElementsBoundByIndex.map(\.label).filter { $0.contains(":") } }
            let first = times()
            if play.label == "Play" { play.tap() }
            pause(3)
            let second = times()
            attachScreen("Q2_recording_playing")
            print("QUICK_TEST: player times \(first) -> \(second)")
            XCTAssertNotEqual(first, second, "Recording did not play")
            tap("media_viewer_close")
            pause(1)
        }
        backToHome()
        tap("home_settings_button")
        let about = app.staticTexts["About"]
        reveal(about)
        about.tap()
        XCTAssertTrue(app.staticTexts["About LLM Hub"].waitForExistence(timeout: 10), "About did not open")
        pause(1)
        attachScreen("Q3_about")
        print("QUICK_TEST: about: \(screenTexts().joined(separator: " | "))")
    }

    /// Fixed translations: Settings, About, Terms of Service and Storage in Dutch, Danish, Vietnamese and Thai
    /// (screenshots only; the language comes from launch arguments, so the app's saved language is unchanged).
    func test105_fixedLocales() throws {
        let labels: [String: (about: String, terms: String, done: String)] = [
            "nl": ("Over", "Servicevoorwaarden", "Klaar"),
            "da": ("Om", "Servicevilkår", "Udført"),
            "vi": ("Giới thiệu", "Điều khoản dịch vụ", "Xong"),
            "th": ("เกี่ยวกับ", "ข้อกำหนดในการให้บริการ", "เสร็จแล้ว"),
        ]
        for lang in ["nl", "da", "vi", "th"] {
            guard let l = labels[lang] else { continue }
            launch(["-app_language", lang, "-AppleLanguages", "(\(lang))", "-AppleLocale", lang])
            tap("home_settings_button")
            pause(1)
            attachScreen("L_\(lang)_1_settings")
            let about = app.staticTexts[l.about].firstMatch
            reveal(about)
            about.tap()
            pause(1.5)
            attachScreen("L_\(lang)_2_about")
            print("LOCALE_TEST \(lang) about: \(screenTexts().joined(separator: " | ").prefix(700))")
            app.buttons[l.done].firstMatch.tap()
            pause(1)
            let terms = app.staticTexts[l.terms].firstMatch
            reveal(terms)
            terms.tap()
            pause(1.5)
            attachScreen("L_\(lang)_3_terms")
            app.swipeUp()
            pause(0.8)
            attachScreen("L_\(lang)_4_terms_more")
            app.swipeUp()
            pause(0.8)
            attachScreen("L_\(lang)_5_terms_end")
            print("LOCALE_TEST \(lang) terms: \(screenTexts().joined(separator: " | ").prefix(900))")
            app.buttons[l.done].firstMatch.tap()
            pause(1)
            // Storage is near the top of Settings, which is still scrolled down to the Information rows.
            for _ in 0..<4 { app.swipeDown(); pause(0.3) }
            let storage = element("settings_storage")
            if storage.waitForExistence(timeout: 5) {
                storage.tap()
                pause(3)
                attachScreen("L_\(lang)_6_storage")
            } else {
                print("LOCALE_TEST \(lang): Storage row not found")
            }
            app.terminate()
        }
    }

    private func openStorage() {
        tap("home_settings_button")
        let row = element("settings_storage")
        reveal(row)
        XCTAssertTrue(row.waitForExistence(timeout: 15), "Missing Storage row in Settings")
        row.tap()
        XCTAssertTrue(app.staticTexts["Storage"].waitForExistence(timeout: 10), "Storage screen did not open")
        XCTAssertTrue(waitUntil(timeout: 180, poll: 1) {
            app.staticTexts.matching(NSPredicate(format: "label == 'Calculating…'")).count == 0
        }, "Sizes never finished calculating")
        pause(1)
    }

    /// The delete button of a Storage item (it carries the row's identifier).
    private func storageButton(_ itemID: String) -> XCUIElement {
        app.buttons.matching(identifier: "storage_item_\(itemID)").firstMatch
    }

    /// Scrolls the Storage list (from the top) until the button is on screen.
    private func revealStorageItem(_ button: XCUIElement) -> Bool {
        if button.exists && button.isHittable { return true }
        for _ in 0..<12 { app.swipeDown(); if button.exists && button.isHittable { return true } }
        var previous: [String] = []
        for _ in 0..<40 {
            if button.exists && button.isHittable { return true }
            let texts = app.staticTexts.allElementsBoundByIndex.map(\.label)
            if texts == previous { break }
            previous = texts
            app.swipeUp()
            pause(0.6)
        }
        if button.exists && !button.isHittable {
            // Partly under the navigation bar or the bottom edge.
            app.swipeDown()
            pause(0.6)
        }
        return button.exists && button.isHittable
    }

    /// Whether the Storage list shows the item anywhere (scrolls through all of it).
    private func storageListsItem(_ itemID: String) -> Bool {
        let any = app.descendants(matching: .any).matching(identifier: "storage_item_\(itemID)").firstMatch
        for _ in 0..<12 { app.swipeDown() }
        var previous: [String] = []
        for _ in 0..<40 {
            if any.exists { return true }
            let texts = app.staticTexts.allElementsBoundByIndex.map(\.label)
            if texts == previous { break }
            previous = texts
            app.swipeUp()
            pause(0.6)
        }
        return any.exists
    }

    /// The texts on the same line as a Storage delete button (name, subtitle, size).
    private func storageRowTexts(_ button: XCUIElement) -> String {
        let frame = button.frame
        return app.staticTexts.allElementsBoundByIndex
            .filter { abs($0.frame.midY - frame.midY) < 34 && $0.frame.maxX <= frame.minX + 4 }
            .map(\.label).joined(separator: " | ")
    }

    private func alertTexts(_ alert: XCUIElement) -> String {
        ([alert.label] + alert.staticTexts.allElementsBoundByIndex.map(\.label)
            + alert.buttons.allElementsBoundByIndex.map { "[\($0.label)]" }).joined(separator: " | ")
    }

    /// Back buttons (Storage, Settings) until Home shows.
    private func backToHome() {
        for _ in 0..<4 where !element("home_models_button").exists {
            let back = app.navigationBars.buttons.matching(NSPredicate(format: "label == 'Back'")).firstMatch
            if back.exists { back.tap() } else { app.buttons["Back"].firstMatch.tap() }
            pause(1)
        }
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15), "Did not get back to Home")
    }

    /// Opens AI Chat's settings, reads its model menu, and returns to Home.
    private func chatListsModel(_ name: String) -> Bool {
        openFeature("chat")
        tap("chat_settings_button")
        tap("chat_settings_model_menu")
        let listed = app.buttons[name].waitForExistence(timeout: 5)
        print("RECORD_TEST: AI Chat lists \(name): \(listed)")
        // The first tap on Done only closes the menu; tap until the sheet is gone.
        let done = element("chat_settings_done_button")
        for _ in 0..<3 where done.exists {
            done.tap()
            pause(1)
        }
        // AI Chat goes back to Home from its chat list: open the list, then its back arrow.
        tap("line.3.horizontal")
        tap("arrow.left")
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15))
        return listed
    }

    // MARK: - Launch and navigation

    private func launch(_ extraArguments: [String], environment launchEnv: [String: String] = [:]) {
        app = XCUIApplication()
        app.launchEnvironment.merge(launchEnv) { _, new in new }
        if let duoPose {
            // SCREENSHOT_DUO_ORIENTATION (portrait|landscapeLeft|landscapeRight|portraitUpsideDown)
            // overrides the pose's rotation: folded, the simulator's orientations are relative to
            // the inner display.
            let overrides: [String: UIDeviceOrientation] = [
                "portrait": .portrait, "landscapeLeft": .landscapeLeft,
                "landscapeRight": .landscapeRight, "portraitUpsideDown": .portraitUpsideDown,
            ]
            XCUIDevice.shared.orientation = environment["SCREENSHOT_DUO_ORIENTATION"].flatMap { overrides[$0] } ?? duoPose.orientation
        }
        app.launchArguments = [
            "-app_language", "en",
            "-AppleLanguages", "(en)",
            "-AppleLocale", "en_US",
            "-premium_purchased", "YES",
            "-screenshot_disable_auto_variation", "YES",
        ]
        // Inject mode shows prepared files from screenshot_outputs: nothing is saved there, so they stay as copied.
        // Typed prompts come from prompts.json there, in the app language of each capture.
        if injectMode {
            app.launchArguments += ["-screenshot_inject_prompts", "screenshot_outputs/prompts.json"]
        } else {
            app.launchArguments += ["-screenshot_save_outputs", "YES", "-screenshot_output_port", "\(Self.outputPort)"]
        }
        app.launchArguments += extraArguments
        if environment["SCREENSHOT_ATTACH"] == "1" {
            // Debugging: drive an app instance that was started separately (for example
            // with `simctl launch --console-pty` and the same arguments) to see its stdout.
            app.activate()
        } else {
            app.launch()
        }
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 30), "Home screen did not appear")
    }

    private func openFeature(_ route: String) {
        let card = element("home_feature_\(route)")
        XCTAssertTrue(card.waitForExistence(timeout: 20), "Missing Home card \(route)")
        reveal(card)
        card.tap()
    }

    private func goBack() {
        tap("nav_back_button")
    }

    /// Downloads a catalog model through the AI Models screen unless it is already there.
    /// Selects a model category chip, scrolling the chip row as needed.
    private func selectCategory(_ key: String) {
        let category = element("model_category_\(key)")
        XCTAssertTrue(category.waitForExistence(timeout: 15), "Missing category \(key)")
        // The chip row is wider than the screen (iPhone and iPad), and asking an off-screen chip
        // for isHittable fails the test. Compare frames instead and drag the row by coordinates
        // along its own y until the chip is fully on screen.
        let window = app.windows.firstMatch.frame
        let rowY = category.frame.midY
        func chipOnScreen() -> Bool {
            let frame = category.frame
            // Mostly visible is enough to tap: the last chip of the row can end a point or two past the screen edge
            // when the row is scrolled all the way, and no drag moves it further.
            let visible = frame.intersection(window)
            return !frame.isEmpty && !visible.isNull && visible.width >= frame.width * 0.8
        }
        let origin = app.coordinate(withNormalizedOffset: .zero)
        var chipSwipes = 0
        while !chipOnScreen() && chipSwipes < 8 {
            // Drag exactly the distance needed (slow drag, then hold: no momentum).
            let frame = category.frame
            let shift = frame.maxX > window.maxX ? -(frame.maxX - window.maxX + 16) : (window.minX + 16 - frame.minX)
            let distance = max(-window.width * 0.7, min(window.width * 0.7, shift))
            let startX = distance < 0 ? window.width * 0.85 : window.width * 0.15
            let from = origin.withOffset(CGVector(dx: startX, dy: rowY))
            let to = origin.withOffset(CGVector(dx: startX + distance, dy: rowY))
            from.press(forDuration: 0.05, thenDragTo: to, withVelocity: .slow, thenHoldForDuration: 0.3)
            pause(0.5)
            chipSwipes += 1
        }
        XCTAssertTrue(chipOnScreen(), "Category \(key) chip stayed off screen")
        category.tap()
    }

    private func ensureDownloaded(_ model: CatalogModel) {
        // Built into the OS (e.g. the iPhone Duo simulator): nothing to download.
        if model.name == "Apple Foundation Model" { return }
        tap("home_models_button")
        XCTAssertTrue(app.navigationBars["AI Models"].waitForExistence(timeout: 15) || element("model_category_text_models").exists)

        selectCategory(model.categoryKey)

        let row = element("model_row_\(model.name)")
        if !row.waitForExistence(timeout: 3) {
            let family = element("model_family_\(model.familyTitle)")
            reveal(family)
            XCTAssertTrue(family.exists, "Missing model family \(model.familyTitle)")
            family.tap()
        }
        XCTAssertTrue(row.waitForExistence(timeout: 10), "Missing model row \(model.name)")
        reveal(row)

        if (row.value as? String) != "downloaded" {
            let download = element("model_download_\(model.name)")
            if !download.exists { row.tap() }
            XCTAssertTrue(download.waitForExistence(timeout: 10), "Missing download button for \(model.name)")
            reveal(download)
            download.tap()

            var retries = 0
            let finished = waitUntil(timeout: 2 * 60 * 60, poll: 10) {
                let state = row.value as? String
                if state == "error" || state == "paused", retries < 5, download.exists {
                    retries += 1
                    download.tap()
                }
                return state == "downloaded"
            }
            XCTAssertTrue(finished, "\(model.name) did not finish downloading (state \(String(describing: row.value)))")
        }
        goBack()
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 15))
    }

    // MARK: - Capture

    private func captureAllLanguages(number: String, feature: String, settle: TimeInterval? = nil) {
        let wait = settle ?? settleSeconds
        for language in languages {
            postLanguage(language)
            pause(wait)
            let suffix = duoPose.map { "_duo-\($0.rawValue)" } ?? ""
            let name = "\(language)/\(number)_\(feature)\(suffix).png"
            if let hostDir = hostCaptureDirectory {
                requestHostCapture(name, in: hostDir)
                continue
            }
            let attachment = XCTAttachment(screenshot: captureScreen(), quality: .original)
            attachment.name = name
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        postLanguage("en")
        pause(0.5)
    }

    /// `SCREENSHOT_HOST_CAPTURE_DIR`: XCUIScreen cannot capture the unfolded iPhone Duo's inner
    /// display, so the Mac captures it with `simctl io screenshot` (run_duo_simulator.sh). The
    /// test writes the file name to `<dir>/request` and waits for the same name in `<dir>/done`.
    private var hostCaptureDirectory: URL? {
        environment["SCREENSHOT_HOST_CAPTURE_DIR"].map { URL(fileURLWithPath: $0, isDirectory: true) }
    }

    private func requestHostCapture(_ name: String, in directory: URL) {
        let done = directory.appendingPathComponent("done")
        try? FileManager.default.removeItem(at: done)
        XCTAssertNoThrow(try name.write(to: directory.appendingPathComponent("request"), atomically: true, encoding: .utf8))
        let captured = waitUntil(timeout: 60, poll: 0.25) { (try? String(contentsOf: done, encoding: .utf8)) == name }
        XCTAssertTrue(captured, "Host did not capture \(name)")
    }

    /// The screen to capture. Real iPhones and iPads have one; the iPhone Duo simulator
    /// reports several, of which only the display of the current pose shows the app.
    private func captureScreen() -> XCUIScreenshot {
        // Device Farm iPhones list an extra screen that cannot be captured, so only the Duo
        // simulator (a pose is set) looks beyond the main screen.
        let screens = XCUIScreen.screens
        guard duoPose != nil, screens.count > 1 else { return XCUIScreen.main.screenshot() }
        let shots = screens.map { $0.screenshot() }
        if let expected = duoPose?.pixelSize {
            if let match = shots.first(where: { Self.pixelSize(of: $0) == expected }) { return match }
            let sizes = shots.map { "\(Self.pixelSize(of: $0))" }.joined(separator: ", ")
            XCTFail("No \(duoPose!.rawValue) display (\(expected)) is active; screens are \(sizes). Fold or unfold the iPhone Duo first.")
        }
        // Otherwise the screen that is lit.
        return shots.max { Self.brightness(of: $0) < Self.brightness(of: $1) } ?? XCUIScreen.main.screenshot()
    }

    private static func pixelSize(of shot: XCUIScreenshot) -> CGSize {
        let image = shot.image
        return CGSize(width: (image.size.width * image.scale).rounded(), height: (image.size.height * image.scale).rounded())
    }

    private static func brightness(of shot: XCUIScreenshot) -> Double {
        guard let cgImage = shot.image.cgImage else { return 0 }
        var pixels = [UInt8](repeating: 0, count: 16 * 16 * 4)
        guard let context = CGContext(data: &pixels, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 64,
                                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return 0 }
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: 16, height: 16))
        return Double(pixels.reduce(0) { $0 + Int($1) }) / Double(pixels.count)
    }

    private func postLanguage(_ code: String) {
        let name = CFNotificationName("com.llmhub.screenshots.lang.\(code)" as CFString)
        CFNotificationCenterPostNotification(CFNotificationCenterGetDarwinNotifyCenter(), name, nil, nil, true)
    }

    /// Attaches result files the app saved to Documents/screenshot_outputs/.
    private func attachOutputs(_ names: [String]) {
        for name in names {
            var data: Data?
            _ = waitUntil(timeout: 30, poll: 2) {
                data = Self.httpGet(port: Self.outputPort, path: "/\(name)")
                return data?.isEmpty == false
            }
            guard let data, !data.isEmpty else {
                XCTContext.runActivity(named: "Output \(name) unavailable") { _ in }
                continue
            }
            let type: String
            switch (name as NSString).pathExtension.lowercased() {
            case "png": type = "public.png"
            case "mp4": type = "public.mpeg-4"
            case "wav": type = "com.microsoft.waveform-audio"
            case "json": type = "public.json"
            default: type = "public.data"
            }
            let attachment = XCTAttachment(data: data, uniformTypeIdentifier: type)
            attachment.name = "outputs/\(name)"
            attachment.lifetime = .keepAlways
            add(attachment)
        }
    }

    // MARK: - Element helpers

    private func element(_ identifier: String) -> XCUIElement {
        app.descendants(matching: .any).matching(identifier: identifier).firstMatch
    }

    private func tap(_ identifier: String, timeout: TimeInterval = 20) {
        let target = element(identifier)
        XCTAssertTrue(target.waitForExistence(timeout: timeout), "Missing element \(identifier)")
        reveal(target)
        target.tap()
    }

    /// Types `text` unless the app already prefilled it through a screenshot hook (typing is
    /// unreliable on Device Farm iPads). Returns true when it had to type.
    @discardableResult
    private func typeIfEmpty(_ identifier: String, _ text: String) -> Bool {
        let field = element(identifier)
        XCTAssertTrue(field.waitForExistence(timeout: 20), "Missing text input \(identifier)")
        if ((field.value as? String) ?? "").contains(text.prefix(12)) { return false }
        typeInto(identifier, text)
        return true
    }

    private func typeInto(_ identifier: String, _ text: String) {
        let field = element(identifier)
        XCTAssertTrue(field.waitForExistence(timeout: 20), "Missing text input \(identifier)")
        reveal(field)
        // A tap occasionally lands while the screen is still settling; retry until the
        // field owns the keyboard.
        for _ in 0..<4 {
            field.tap()
            if waitUntil(timeout: 3, { (field.value(forKey: "hasKeyboardFocus") as? Bool) == true }) { break }
        }
        field.typeText(text)
    }

    /// Scrolls the main scroll view until the element is fully visible (above the keyboard).
    private func reveal(_ target: XCUIElement, maxSwipes: Int = 10) {
        let windowElement = app.windows.firstMatch
        var swipes = 0
        while swipes < maxSwipes {
            let window = windowElement.frame
            let keyboard = app.keyboards.firstMatch
            let visibleBottom = keyboard.exists ? min(window.maxY, keyboard.frame.minY) : window.maxY
            let visible = CGRect(x: window.minX, y: window.minY, width: window.width, height: visibleBottom - window.minY)
            if target.exists, target.isHittable,
               visible.contains(target.frame) || target.frame.height > visible.height * 0.8 {
                return
            }
            let below = !target.exists || target.frame.maxY > visibleBottom - 8
            // Drag inside the visible area: content moves up to reveal what is below.
            let top = (visible.minY + visible.height * 0.3 - window.minY) / window.height
            let bottom = (visible.minY + visible.height * 0.7 - window.minY) / window.height
            let start = windowElement.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: below ? bottom : top))
            let end = windowElement.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: below ? top : bottom))
            start.press(forDuration: 0.05, thenDragTo: end)
            swipes += 1
        }
    }

    /// Hides the keyboard: the keyboard toolbar's Done (Vibecode), or a tap on a
    /// non-interactive label on screens that dismiss on tap (Translator).
    private func dismissKeyboardIfNeeded(tapping label: String? = nil) {
        guard app.keyboards.firstMatch.exists else { return }
        let done = app.toolbars.buttons["Done"]
        if done.exists {
            done.tap()
        } else if let label, app.staticTexts[label].exists {
            app.staticTexts[label].tap()
        }
        _ = waitUntil(timeout: 3) { !self.app.keyboards.firstMatch.exists }
    }

    /// Waits while a spinner (a generation in progress) is still on screen.
    private func waitForIdleProgress() {
        _ = waitUntil(timeout: 60, poll: 1) { !self.app.activityIndicators.firstMatch.exists }
    }

    /// Picks the newest photo in the system photo picker (the image the image test saved).
    private func pickMostRecentPhoto() {
        let photos = app.images.matching(NSPredicate(format: "label BEGINSWITH[c] 'Photo'"))
        let anyImage = app.scrollViews.images.firstMatch
        XCTAssertTrue(waitUntil(timeout: 30) { photos.firstMatch.exists || anyImage.exists }, "Photo picker showed no photos")
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US")
        formatter.dateFormat = "MMMM d"
        let today = formatter.string(from: Date())
        let fromToday = photos.matching(NSPredicate(format: "label CONTAINS %@", today))
        let choice = fromToday.count > 0 ? fromToday.element(boundBy: 0) : (photos.count > 0 ? photos.element(boundBy: 0) : anyImage)
        choice.tap()
        _ = waitUntil(timeout: 15) { !photos.firstMatch.exists }
        pause(2)
    }

    private func handleSystemAlerts(timeout: TimeInterval) {
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        _ = waitUntil(timeout: timeout, poll: 1) {
            let alert = springboard.alerts.firstMatch
            if alert.exists { return Self.tapAllowButton(in: alert) }
            return false
        }
    }

    @discardableResult
    private static func tapAllowButton(in alert: XCUIElement) -> Bool {
        for label in ["Allow Full Access", "Allow Access", "Allow", "OK", "Continue"] {
            let button = alert.buttons[label]
            if button.exists {
                button.tap()
                return true
            }
        }
        return false
    }

    // MARK: - Waiting

    private func pause(_ seconds: TimeInterval) {
        RunLoop.current.run(until: Date().addingTimeInterval(seconds))
    }

    /// Polls for an element without `waitForExistence`, which attaches a debug
    /// description to the result bundle on every check during long waits.
    private func waitForElement(_ target: XCUIElement, timeout: TimeInterval) -> Bool {
        waitUntil(timeout: timeout, poll: 3) { target.exists }
    }

    @discardableResult
    private func waitUntil(timeout: TimeInterval, poll: TimeInterval = 0.5, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            pause(poll)
        }
        return condition()
    }

    // MARK: - Loopback HTTP (no ATS, no Network framework)

    static func httpGet(port: UInt16, path: String) -> Data? {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var timeout = timeval(tv_sec: 20, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        addr.sin_addr.s_addr = UInt32(INADDR_LOOPBACK).bigEndian
        let connected = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard connected == 0 else { return nil }
        let request = Array("GET \(path) HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".utf8)
        guard send(fd, request, request.count, 0) == request.count else { return nil }
        var response = Data()
        var buffer = [UInt8](repeating: 0, count: 64 * 1024)
        while true {
            let count = recv(fd, &buffer, buffer.count, 0)
            if count <= 0 { break }
            response.append(buffer, count: count)
        }
        guard let split = response.range(of: Data("\r\n\r\n".utf8)) else { return nil }
        let header = String(decoding: response[..<split.lowerBound], as: UTF8.self)
        guard header.hasPrefix("HTTP/1.1 200") else { return nil }
        return response[split.upperBound...]
    }
}

enum DuoPose: String {
    case innerLandscape = "inner-landscape"
    case outerPortrait = "outer-portrait"

    var orientation: UIDeviceOrientation {
        switch self {
        case .innerLandscape: return .landscapeLeft
        case .outerPortrait: return .portrait
        }
    }

    /// App Store pixel size of the display in this pose.
    var pixelSize: CGSize {
        switch self {
        case .innerLandscape: return CGSize(width: 2853, height: 2007)
        case .outerPortrait: return CGSize(width: 1398, height: 2034)
        }
    }
}

struct CatalogModel {
    let name: String
    let id: String?
    /// `ModelCategory.titleKey` of the model's AI Models tab.
    let categoryKey: String

    /// `AIModel.id` default: the lowercased name with spaces replaced by underscores.
    var defaultId: String { id ?? name.lowercased().replacingOccurrences(of: " ", with: "_") }

    /// Family header title, derived like `ModelDownloadViewModel.familyName(for:)`.
    var familyTitle: String {
        guard let open = name.lastIndex(of: "("), let close = name.lastIndex(of: ")"), open < close else { return name }
        let suffix = name[name.index(after: open)..<close].uppercased().replacingOccurrences(of: "-", with: "_")
        let markers = ["Q", "IQ", "F16", "BF16", "INT", "FP16", "FP8", "F32"]
        guard markers.contains(where: { suffix.contains($0) }) else { return name }
        return name[..<open].trimmingCharacters(in: .whitespaces)
    }
}

/// Real-UI check of every LLM feature's model settings on a device: each feature's sheet loads the model, the feature
/// runs, and a GPU layer count set in one feature's sheet stays that feature's own (not shown in another feature's
/// sheet or AI Chat's, still there when the feature is reopened). Uses LFM3 1.7B (Q4_0), downloaded in the app.
/// The Writing Aid layer count it changes is put back at the end.
final class FeatureSettingsUITests: XCTestCase {
    private var app: XCUIApplication!
    private let modelName = "LFM3 1.7B (Q4_0)"

    override func setUpWithError() throws {
        continueAfterFailure = true
        executionTimeAllowance = 2 * 60 * 60
    }

    func testEveryFeatureLoadsAndRunsWithItsOwnSettings() throws {
        app = XCUIApplication()
        app.launchArguments = [
            "-app_language", "en", "-AppleLanguages", "(en)", "-AppleLocale", "en_US",
            "-premium_purchased", "YES",
            "-chat_selected_model_name", modelName,
            "-feature_writing_model_name", modelName,
            "-feature_translator_model_name", modelName,
            "-feature_translator_source_lang", "en", "-feature_translator_target_lang", "es",
            "-feature_translator_auto_detect", "NO",
            "-screenshot_translator_input", "The capital of France is Paris.",
            "-feature_scam_model_name", modelName,
            "-feature_vibecoder_model_name", modelName,
            "-feature_vibevoice_model_name", modelName,
            "-screenshot_vibevoice_transcript", "What is the capital of France? Answer in one word.",
            "-agent_model_name", modelName,
            "-screenshot_vibecode_workspace", "LLMHubFeatureTest",
            "-screenshot_vibecode_file", "hello.html",
            "-screenshot_vibecode_prompt", "Write a one-line HTML page that shows the heading Hello.",
        ]
        app.launch()
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 30), "Home screen did not appear")

        // Writing Aid: set its own GPU layer count, load from the sheet, rewrite a sentence.
        openFeature("writing_aid")
        tap("feature_settings_button")
        let writingOriginal = gpuLayers()
        let maxLayers = writingOriginal ?? 0
        setGpuLayers(fraction: 0.2)
        let writingLayers = gpuLayers()
        log("Writing Aid GPU layers \(writingOriginal.map(String.init) ?? "-") -> \(writingLayers.map(String.init) ?? "-")")
        XCTAssertNotNil(writingLayers, "Writing Aid sheet shows no GPU layers slider")
        loadFromFeatureSheet("Writing Aid")
        typeInto("writing_input", "the capitol of france is paris and its very beatiful")
        tap("writing_process_button")
        expectDone("writing_output", contains: "Paris", feature: "Writing Aid")
        goBack()

        // Translator: its own sheet must not show Writing Aid's layer count.
        openFeature("translator")
        tap("feature_settings_button")
        let translatorLayers = gpuLayers()
        log("Translator GPU layers \(translatorLayers.map(String.init) ?? "-")")
        XCTAssertNotEqual(translatorLayers, writingLayers, "Translator shows Writing Aid's GPU layer count")
        loadFromFeatureSheet("Translator")
        // Prefilled through the app's screenshot hook (-screenshot_translator_input).
        tap("translator_translate_button")
        expectDone("translator_output", contains: "Par", feature: "Translator")
        goBack()

        // Scam Detector.
        openFeature("scam_detector")
        tap("feature_settings_button")
        log("Scam Detector GPU layers \(gpuLayers().map(String.init) ?? "-")")
        loadFromFeatureSheet("Scam Detector")
        typeInto("scam_input", "Congratulations! You won a $1000 gift card. Click http://bit.ly/claim-now and enter your bank PIN to claim it today.")
        tap("scam_analyze_button")
        expectDone("scam_output", contains: nil, feature: "Scam Detector")
        goBack()

        // Vibe Coder.
        openFeature("vibe_coder")
        tap("feature_settings_button")
        loadFromFeatureSheet("Vibe Coder")
        // The request is prefilled through the app's screenshot hook (-screenshot_vibecode_prompt).
        dismissKeyboard()
        tap("vibecode_send_button")
        expectIdleAfterGenerating("vibecode_send_button", feature: "Vibe Coder")
        goBack()

        // Agent: loads its own model from its sheet and answers.
        openFeature("agent")
        tap("agent_settings_button")
        loadFromFeatureSheet("Agent")
        typeInto("agent_input", "What is the capital of France? Answer in one word.")
        tap("agent_send_button")
        expectIdleAfterGenerating("agent_send_button", feature: "Agent")
        XCTAssertTrue(textOnScreen(containing: "Paris"), "Agent: no answer containing Paris")
        goBack()

        // VibeVoice: the transcript hook stands in for speech.
        openFeature("vibe_voice")
        tap("feature_settings_button")
        loadFromFeatureSheet("VibeVoice")
        let globe = element("vibevoice_globe")
        if globe.waitForExistence(timeout: 30) {
            globe.tap()
            XCTAssertTrue(element("vibevoice_reply").waitForExistence(timeout: 10 * 60), "VibeVoice: no reply")
            _ = waitUntil(timeout: 5 * 60, poll: 2) { (globe.value as? String) == "idle" }
        } else {
            XCTFail("VibeVoice: no globe after loading")
        }
        goBack()

        // Transcriber: its sheet loads its model.
        openFeature("transcriber")
        tap("feature_settings_button")
        let transcriberLoad = element("feature_settings_load_button")
        if transcriberLoad.waitForExistence(timeout: 10) {
            transcriberLoad.tap()
            XCTAssertTrue(element("feature_settings_unload_button").waitForExistence(timeout: 10 * 60), "Transcriber: model did not load")
        } else {
            log("Transcriber: no LLM to load (system transcriber selected)")
        }
        tap("feature_settings_done_button")
        goBack()

        // AI Chat: its own sheet and layer count, then a reply.
        // AI Chat is the "Chat Now" panel at the top of Home, not a card in the grid.
        let chatNow = app.buttons["Chat Now"].exists ? app.buttons["Chat Now"] : app.staticTexts["Chat Now"]
        XCTAssertTrue(chatNow.waitForExistence(timeout: 20), "Missing Chat Now on Home")
        app.windows.firstMatch.swipeDown()
        chatNow.tap()
        tap("chat_settings_button")
        let chatLayers = gpuLayers()
        log("AI Chat GPU layers \(chatLayers.map(String.init) ?? "-")")
        XCTAssertNotEqual(chatLayers, writingLayers, "AI Chat shows Writing Aid's GPU layer count")
        tap("chat_settings_load_button")
        _ = waitUntil(timeout: 10 * 60, poll: 1) { !self.element("chat_settings_load_button").exists }
        typeInto("chat_input", "What is the capital of France? Answer in one word.")
        tap("chat_send_button")
        expectIdleAfterGenerating("chat_send_button", feature: "AI Chat")
        XCTAssertTrue(textOnScreen(containing: "Paris"), "AI Chat: no answer containing Paris")
        goBack()

        // Writing Aid again: still its own layer count; then put the original back.
        openFeature("writing_aid")
        tap("feature_settings_button")
        let writingAgain = gpuLayers()
        log("Writing Aid GPU layers after the other features \(writingAgain.map(String.init) ?? "-")")
        XCTAssertEqual(writingAgain, writingLayers, "Writing Aid lost its own GPU layer count")
        // Back to all layers on the GPU (the default, and what this iPhone had before these runs).
        setGpuLayers(fraction: 1.0)
        log("Writing Aid GPU layers restored to \(gpuLayers().map(String.init) ?? "-")")
        _ = writingOriginal
        _ = maxLayers
        tap("feature_settings_done_button")
    }

    /// Image Generator through the real UI with the downloaded Counterfeit v3.0 (Draw Things engine).
    func testImageGeneration() throws {
        app = XCUIApplication()
        app.launchArguments = ["-app_language", "en", "-AppleLanguages", "(en)", "-premium_purchased", "YES",
                               "-sd_selected_model_id", "counterfeit_v3.0_q6p_q8p.ckpt",
                               "-screenshot_image_prompt", "a wooden cabin in snowy mountains at sunset, detailed"]
        app.launch()
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 30), "Home screen did not appear")
        openFeature("image_generator")
        tap("image_generate_button")
        let result = element("image_result")
        XCTAssertTrue(result.waitForExistence(timeout: 30 * 60), "No generated image")
        _ = waitUntil(timeout: 120, poll: 1) { !self.app.activityIndicators.firstMatch.exists }
        snapshot("Image Generator")
        log("Image Generator: result shown")
    }

    /// Sets Writing Aid's GPU layers for the test model back to all layers (the default).
    func testRestoreWritingAidGpuLayers() throws {
        app = XCUIApplication()
        app.launchArguments = ["-app_language", "en", "-AppleLanguages", "(en)", "-premium_purchased", "YES",
                               "-feature_writing_model_name", modelName]
        app.launch()
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 30), "Home screen did not appear")
        openFeature("writing_aid")
        tap("feature_settings_button")
        setGpuLayers(fraction: 1.0)
        log("Writing Aid GPU layers now \(gpuLayers().map(String.init) ?? "-")")
        tap("feature_settings_done_button")
    }

    // MARK: - Helpers

    private func log(_ line: String) { print("FEATURE_UI: \(line)") }

    private func element(_ identifier: String) -> XCUIElement {
        app.descendants(matching: .any).matching(identifier: identifier).firstMatch
    }

    private func openFeature(_ route: String) {
        let card = element("home_feature_\(route)")
        XCTAssertTrue(card.waitForExistence(timeout: 20), "Missing Home card \(route)")
        reveal(card)
        card.tap()
    }

    private func goBack() {
        let back = element("nav_back_button")
        if back.waitForExistence(timeout: 10) { back.tap() } else { app.navigationBars.buttons.firstMatch.tap() }
        _ = element("home_models_button").waitForExistence(timeout: 20)
    }

    private func tap(_ identifier: String, timeout: TimeInterval = 20) {
        let target = element(identifier)
        XCTAssertTrue(target.waitForExistence(timeout: timeout), "Missing element \(identifier)")
        reveal(target)
        target.tap()
    }

    private func typeInto(_ identifier: String, _ text: String) {
        let field = element(identifier)
        XCTAssertTrue(field.waitForExistence(timeout: 20), "Missing text input \(identifier)")
        reveal(field)
        var focused = false
        for _ in 0..<4 {
            field.tap()
            if waitUntil(timeout: 3, { (field.value(forKey: "hasKeyboardFocus") as? Bool) == true || self.app.keyboards.firstMatch.exists }) {
                focused = true
                break
            }
        }
        XCTAssertTrue(focused, "No keyboard focus on \(identifier)")
        if focused { app.typeText(text) }
    }

    private func dismissKeyboard() {
        guard app.keyboards.firstMatch.exists else { return }
        let done = app.toolbars.buttons["Done"]
        if done.exists { done.tap() } else { app.keyboards.buttons["return"].firstMatch.tap() }
    }

    /// The GPU layer count the open sheet shows, or nil when it shows no slider.
    private func gpuLayers() -> Int? {
        let value = element("gpu_layers_value")
        guard value.waitForExistence(timeout: 10) else { return nil }
        return Int(value.label.trimmingCharacters(in: .whitespaces))
    }

    private func setGpuLayers(fraction: Double) {
        let slider = element("gpu_layers_slider")
        guard slider.waitForExistence(timeout: 10) else { return }
        reveal(slider)
        slider.adjust(toNormalizedSliderPosition: CGFloat(min(max(fraction, 0), 1)))
    }

    private func loadFromFeatureSheet(_ feature: String) {
        tap("feature_settings_load_button")
        let unload = element("feature_settings_unload_button")
        let done = element("feature_settings_done_button")
        // Some sheets (Agent) close themselves once the model is loaded.
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 1) { unload.exists || !done.exists }, "\(feature): model did not load")
        if done.exists { done.tap() }
    }

    private func expectDone(_ identifier: String, contains text: String?, feature: String) {
        let output = element(identifier)
        XCTAssertTrue(output.waitForExistence(timeout: 10 * 60), "\(feature): no output")
        _ = waitUntil(timeout: 120, poll: 0.5) { (output.value as? String) == "generating" }
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 2) { (output.value as? String) == "done" }, "\(feature): never finished")
        Thread.sleep(forTimeInterval: 1)
        snapshot(feature)
        log("\(feature) output label: \(output.label.prefix(160))")
        if let text { XCTAssertTrue(textOnScreen(containing: text), "\(feature): no text containing \(text) on screen") }
    }

    /// A screenshot of the screen as it is, kept in the result bundle.
    private func snapshot(_ name: String) {
        let attachment = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func expectIdleAfterGenerating(_ identifier: String, feature: String) {
        let button = element(identifier)
        _ = waitUntil(timeout: 60, poll: 0.5) { (button.value as? String) == "generating" }
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 2) { (button.value as? String) == "idle" }, "\(feature): never finished")
        Thread.sleep(forTimeInterval: 1)
        snapshot(feature)
        log("\(feature) finished")
    }

    private func textOnScreen(containing text: String) -> Bool {
        let predicate = NSPredicate(format: "label CONTAINS[c] %@ OR value CONTAINS[c] %@", text, text)
        return app.descendants(matching: .any).matching(predicate).firstMatch.waitForExistence(timeout: 10)
    }

    private func reveal(_ target: XCUIElement, maxSwipes: Int = 8) {
        let window = app.windows.firstMatch
        var swipes = 0
        while swipes < maxSwipes, !(target.exists && target.isHittable) {
            window.swipeUp()
            swipes += 1
        }
    }

    private func waitUntil(timeout: TimeInterval, poll: TimeInterval = 0.5, _ condition: () -> Bool) -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if condition() { return true }
            Thread.sleep(forTimeInterval: poll)
        }
        return condition()
    }
}
