import SwiftUI

struct ContentView: View {
    @State private var path = Self.launchPath()
    @State private var showPremium = false
    @State private var isShowingSplash = true

    /// Settings > Open at launch: the chosen feature over Home, so back leads there as it does after tapping its card.
    private static func launchPath() -> [Screen] {
        let settings = AppSettings.shared
        guard let feature = HomeScreen.launchFeature(
                route: settings.launchFeature, lastUsed: settings.lastFeature, isPremium: PurchaseManager.shared.isPremium),
              let screen = Screen(homeRoute: feature.route) else { return [] }
        return [screen]
    }

    var body: some View {
        ZStack {
            // Home is built at once, under the splash, so launch takes no longer than without it.
            Group {
                NavigationStack(path: $path) {
                    HomeScreen(
                        onNavigateToChat: { path.append(Screen.chat) },
                        onNavigateToModels: { path.append(Screen.models) },
                        onNavigateToSettings: { path.append(Screen.settings) },
                        onNavigateToRoute: { route in
                            guard let screen = Screen(homeRoute: route) else { return }
                            if PurchaseManager.shared.isPremium || !HomeScreen.lockedRoutes.contains(route) {
                                path.append(screen)
                            } else {
                                showPremium = true
                            }
                        }
                    )
                    .navigationDestination(for: Screen.self) { screen in
                        switch screen {
                        case .chat:
                            ChatScreen(
                                onNavigateToModels: { path.append(Screen.models) },
                                onNavigateBack: { path.removeLast() }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .models:
                            ModelDownloadScreen(
                                onNavigateBack: { path.removeLast() },
                                onShowPremium: { showPremium = true }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .modelsTab(let category):
                            ModelDownloadScreen(
                                onNavigateBack: { path.removeLast() },
                                onShowPremium: { showPremium = true },
                                initialCategory: category
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .settings:
                            SettingsScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.models) },
                                onShowPremium: { showPremium = true },
                                onNavigateToStorage: { path.append(Screen.storage) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .storage:
                            StorageScreen(onNavigateBack: { path.removeLast() })
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        case .writingAid:
                            WritingAidScreen(onNavigateBack: { path.removeLast() })
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        case .translator:
                            TranslatorScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.models) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .transcriber:
                            TranscriberScreen(onNavigateBack: { path.removeLast() })
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        case .scamDetector:
                            ScamDetectorScreen(onNavigateBack: { path.removeLast() })
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        case .vibeCoder:
                            VibeCoderScreen(onNavigateBack: { path.removeLast() })
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        case .vibeVoice:
                            VibeVoiceScreen(onNavigateBack: { path.removeLast() })
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        case .liveCamera:
                            LiveCameraScreen(onNavigateBack: { path.removeLast() })
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        case .imageGenerator:
                            ImageGeneratorScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.imageGeneration)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .videoGenerator:
                            VideoGeneratorScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.videoGeneration)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .imageUpscaler:
                            ImageUpscalerScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.models) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .objectEraser:
                            ObjectEraserScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.imageInpainting)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .backgroundRemover:
                            BackgroundRemoverScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.backgroundRemoval)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .musicGenerator:
                            MusicGeneratorScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.musicGeneration)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .photoSearch:
                            PhotoSearchScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.embedding)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .videoMoment:
                            VideoMomentScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.embedding)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .audioSearch:
                            AudioSearchScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToModels: { path.append(Screen.modelsTab(.embedding)) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .textToSpeech:
                            TextToSpeechScreen(
                                onNavigateBack: { path.removeLast() },
                                onNavigateToSettings: { path.append(Screen.settings) }
                            )
                            .navigationBarBackButtonHidden(true)
                            .enableSwipeBack()
                        case .agent:
                            AgentScreen()
                                .navigationBarBackButtonHidden(true)
                                .enableSwipeBack()
                        }
                    }

                }
                .apolloSheet(isPresented: $showPremium) {
                    PremiumScreen()
                        .environmentObject(AppSettings.shared)
                }
            }
            if isShowingSplash {
                SplashScreenView(onFinished: {
                    isShowingSplash = false
                })
                .transition(.identity)
                .zIndex(1)
            }
        }
        .apolloProvidesWindowWidth()
        .onChange(of: path, initial: true) { _, path in
            // For "Last used feature" in Open at launch. Screens that aren't on Home (Settings, Models) don't count.
            if let route = path.last?.homeRoute { AppSettings.shared.lastFeature = route }
        }
        #if DEBUG
        .task {
            // Unattended music test (Mac "Designed for iPad"): see ScreenshotHooks.autotest.
            // Unattended feature test: -screenshot_autotest music|image (-screenshot_autotest_model <name>).
            let openRoutes: [String: Screen] = [
                "chat": .chat, "writing_aid": .writingAid, "translator": .translator, "agent": .agent,
                "live_camera": .liveCamera,
            ]
            if let route = ScreenshotHooks.openScreen, let screen = openRoutes[route] {
                isShowingSplash = false
                path = []
                path.append(screen)
                return
            }
            let screens: [String: (Screen, String)] = [
                "music": (.musicGenerator, "Magenta RealTime 2 Small"),
                "image": (.imageGenerator, "FLUX.1 [schnell] (5-bit)"),
            ]
            guard let test = ScreenshotHooks.autotest, let (screen, defaultModel) = screens[test] else { return }
            let modelName = UserDefaults.standard.string(forKey: "screenshot_autotest_model") ?? defaultModel
            guard await ScreenshotHooks.ensureModelDownloaded(named: modelName) else { return }
            isShowingSplash = false
            path = []
            path.append(screen)
            ScreenshotHooks.autotestLog("opened \(test) screen")
        }
        #endif
        .onOpenURL { url in
            guard AudioSearchModel.isAudioURL(url) else { return }
            AudioSearchModel.importShared([url])
            isShowingSplash = false
            path = []
            path.append(Screen.audioSearch)
        }
    }
}

enum Screen: Hashable {
    case chat
    case models
    /// The download screen opened on one tab (a feature's "download a model" button).
    case modelsTab(ModelCategory)
    case settings
    case storage
    case writingAid
    case translator
    case transcriber
    case scamDetector
    case vibeCoder
    case vibeVoice
    case liveCamera
    case imageGenerator
    case videoGenerator
    case imageUpscaler
    case objectEraser
    case backgroundRemover
    case musicGenerator
    case photoSearch
    case audioSearch
    case videoMoment
    case textToSpeech
    case agent

    /// Where a Home feature card leads (see `HomeScreen.features`), or nil for an unknown route.
    init?(homeRoute: String) {
        switch homeRoute {
        case "chat": self = .chat
        case "writing_aid": self = .writingAid
        case "translator": self = .translator
        case "transcriber": self = .transcriber
        case "scam_detector": self = .scamDetector
        case "image_generator": self = .imageGenerator
        case "video_generator": self = .videoGenerator
        case "vibe_coder": self = .vibeCoder
        case "image_upscaler": self = .imageUpscaler
        case "image_inpainting": self = .objectEraser
        case "bg_removal": self = .backgroundRemover
        case "vibe_voice": self = .vibeVoice
        case "live_camera": self = .liveCamera
        case "agent": self = .agent
        case "text_to_speech": self = .textToSpeech
        case "music_generator": self = .musicGenerator
        case "photo_search": self = .photoSearch
        case "audio_search": self = .audioSearch
        case "video_moment": self = .videoMoment
        default: return nil
        }
    }

    /// The Home feature this screen is, or nil for a screen that has no card on Home.
    var homeRoute: String? {
        HomeScreen.features.first { Screen(homeRoute: $0.route) == self }?.route
    }
}
