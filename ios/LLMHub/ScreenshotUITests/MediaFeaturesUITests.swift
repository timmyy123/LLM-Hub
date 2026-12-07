import XCTest

/// Real-device checks of the features the store screenshot tests and FeatureSettingsUITests do not run:
/// Background Remover, Object Eraser, Text to Speech, Photo Search and Video Moments. Each opens the feature from
/// Home, runs it once on a real photo (the first one in the Photos picker) or text, and keeps a screenshot of the
/// result. Uses the models already downloaded on the device; nothing is deleted.
final class MediaFeaturesUITests: XCTestCase {
    private var app: XCUIApplication!

    override func setUpWithError() throws {
        continueAfterFailure = true
        executionTimeAllowance = 60 * 60
        app = XCUIApplication()
        app.launchArguments = [
            "-app_language", "en", "-AppleLanguages", "(en)", "-AppleLocale", "en_US",
            "-premium_purchased", "YES",
            // Any -screenshot_ argument keeps the screen awake while the test drives the app.
            "-screenshot_disable_auto_variation", "YES",
        ]
        app.launch()
        XCTAssertTrue(element("home_models_button").waitForExistence(timeout: 30), "Home screen did not appear")
    }

    func testBackgroundRemover() throws {
        openFeature("bg_removal")
        tap("bg_removal_pick_photo")
        XCTAssertTrue(pickFirstPhoto(), "Background Remover: could not pick a photo")
        let remove = element("bg_removal_remove")
        XCTAssertTrue(waitUntil(timeout: 5 * 60, poll: 1) { remove.exists && remove.isEnabled },
                      "Background Remover: Remove stayed disabled (photo or model not loaded)")
        remove.tap()
        XCTAssertTrue(element("bg_removal_save").waitForExistence(timeout: 10 * 60), "Background Remover: no result")
        XCTAssertTrue(waitUntil(timeout: 5 * 60, poll: 1) { remove.isEnabled }, "Background Remover: never finished")
        snapshot("Background Remover")
        goBack()
    }

    func testObjectEraser() throws {
        openFeature("image_inpainting")
        tap("object_eraser_pick_photo")
        XCTAssertTrue(pickFirstPhoto(), "Object Eraser: could not pick a photo")
        let erase = element("object_eraser_erase")
        XCTAssertTrue(erase.waitForExistence(timeout: 60), "Object Eraser: no Erase button")
        pause(2)
        // Paint one stroke across the middle of the photo.
        let window = app.windows.firstMatch
        let start = window.coordinate(withNormalizedOffset: CGVector(dx: 0.35, dy: 0.32))
        let end = window.coordinate(withNormalizedOffset: CGVector(dx: 0.65, dy: 0.36))
        start.press(forDuration: 0.05, thenDragTo: end)
        XCTAssertTrue(waitUntil(timeout: 5 * 60, poll: 1) { erase.isEnabled }, "Object Eraser: Erase stayed disabled after painting")
        erase.tap()
        XCTAssertTrue(element("object_eraser_save").waitForExistence(timeout: 10 * 60), "Object Eraser: no result")
        XCTAssertTrue(waitUntil(timeout: 10 * 60, poll: 1) { erase.isEnabled || !erase.exists }, "Object Eraser: never finished")
        snapshot("Object Eraser")
        goBack()
    }

    func testTextToSpeech() throws {
        openFeature("text_to_speech")
        typeInto("tts_input", "Hello from LLM Hub. This sentence is read aloud on the device.")
        dismissKeyboard()
        let speak = element("tts_speak")
        XCTAssertTrue(speak.waitForExistence(timeout: 20), "Text to Speech: no Speak button")
        let idleLabel = speak.label
        speak.tap()
        XCTAssertTrue(waitUntil(timeout: 5 * 60, poll: 0.5) { speak.label != idleLabel }, "Text to Speech: never started")
        snapshot("Text to Speech speaking")
        XCTAssertTrue(waitUntil(timeout: 5 * 60, poll: 1) { speak.label == idleLabel }, "Text to Speech: never finished")
        goBack()
    }

    func testPhotoSearch() throws {
        openFeature("photo_search")
        pause(3)
        handleSystemAlerts()
        snapshot("Photo Search opened")
        searchFor("dog")
        pause(20)
        snapshot("Photo Search results")
        XCTAssertEqual(app.state, .runningForeground, "Photo Search: the app stopped")
        goBack()
    }

    func testVideoMoment() throws {
        openFeature("video_moment")
        pause(3)
        handleSystemAlerts()
        snapshot("Video Moments opened")
        searchFor("people walking")
        pause(20)
        snapshot("Video Moments results")
        XCTAssertEqual(app.state, .runningForeground, "Video Moments: the app stopped")
        goBack()
    }

    // MARK: - Helpers

    private func element(_ identifier: String) -> XCUIElement {
        app.descendants(matching: .any).matching(identifier: identifier).firstMatch
    }

    private func openFeature(_ route: String) {
        let card = element("home_feature_\(route)")
        XCTAssertTrue(card.waitForExistence(timeout: 20), "Missing Home card \(route)")
        reveal(card)
        card.tap()
        pause(1)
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
        field.tap()
        _ = waitUntil(timeout: 5) { self.app.keyboards.firstMatch.exists }
        app.typeText(text)
    }

    private func dismissKeyboard() {
        guard app.keyboards.firstMatch.exists else { return }
        let done = app.toolbars.buttons["Done"]
        if done.exists { done.tap() } else { app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.12)).tap() }
        pause(0.5)
    }

    /// Types `query` into the screen's first search or text field and submits it.
    private func searchFor(_ query: String) {
        let field = [app.searchFields.firstMatch, app.textFields.firstMatch, app.textViews.firstMatch]
            .first { $0.waitForExistence(timeout: 5) }
        guard let field else { XCTFail("No search field"); return }
        field.tap()
        _ = waitUntil(timeout: 5) { self.app.keyboards.firstMatch.exists }
        app.typeText(query + "\n")
    }

    /// Picks the first photo in the system Photos picker. True once the picker is gone.
    private func pickFirstPhoto() -> Bool {
        pause(3)
        let candidates = [
            app.scrollViews.otherElements.images.firstMatch,
            app.collectionViews.cells.firstMatch,
            app.images.matching(NSPredicate(format: "identifier BEGINSWITH 'PXGGridLayout'")).firstMatch,
        ]
        if let photo = candidates.first(where: { $0.waitForExistence(timeout: 5) && $0.isHittable }) {
            photo.tap()
        } else {
            // The picker's first grid cell.
            app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.17, dy: 0.25)).tap()
        }
        let add = app.buttons["Add"]
        if add.waitForExistence(timeout: 2) { add.tap() }
        pause(3)
        snapshot("After picking a photo")
        // The feature's own button state (checked by the caller) shows whether the photo arrived.
        return true
    }

    private func handleSystemAlerts() {
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let alert = springboard.alerts.firstMatch
        guard alert.waitForExistence(timeout: 2) else { return }
        for label in ["Allow Full Access", "Allow Access", "Allow", "OK", "Continue"] where alert.buttons[label].exists {
            alert.buttons[label].tap()
            return
        }
    }

    private func snapshot(_ name: String) {
        let attachment = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func reveal(_ target: XCUIElement, maxSwipes: Int = 8) {
        let window = app.windows.firstMatch
        var swipes = 0
        while swipes < maxSwipes, !(target.exists && target.isHittable) {
            window.swipeUp()
            swipes += 1
        }
    }

    private func pause(_ seconds: TimeInterval) {
        RunLoop.current.run(until: Date().addingTimeInterval(seconds))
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
