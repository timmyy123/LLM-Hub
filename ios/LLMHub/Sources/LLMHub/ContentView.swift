import SwiftUI

struct ContentView: View {
    @State private var path = NavigationPath()
    @State private var showPremium = false
    @State private var isShowingSplash = true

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
                            switch route {
                            case "writing_aid":
                                path.append(Screen.writingAid)
                            case "translator":
                                path.append(Screen.translator)
                            case "transcriber":
                                path.append(Screen.transcriber)
                            case "scam_detector":
                                path.append(Screen.scamDetector)
                            case "image_generator":
                                path.append(Screen.imageGenerator)
                            case "vibe_coder":
                                path.append(Screen.vibeCoder)
                            case "vibe_voice":
                                path.append(Screen.vibeVoice)
                            case "live_camera":
                                path.append(Screen.liveCamera)
                            case "video_generator":
                                path.append(Screen.videoGenerator)
                            case "image_upscaler":
                                path.append(Screen.imageUpscaler)
                            case "music_generator":
                                path.append(Screen.musicGenerator)
                            case "image_inpainting":
                                if PurchaseManager.shared.isPremium {
                                    path.append(Screen.objectEraser)
                                } else {
                                    showPremium = true
                                }
                            case "bg_removal":
                                if PurchaseManager.shared.isPremium {
                                    path.append(Screen.backgroundRemover)
                                } else {
                                    showPremium = true
                                }
                            case "photo_search":
                                path.append(Screen.photoSearch)
                            case "audio_search":
                                path.append(Screen.audioSearch)
                            case "video_moment":
                                path.append(Screen.videoMoment)
                            case "text_to_speech":
                                path.append(Screen.textToSpeech)
                            case "agent":
                                if PurchaseManager.shared.isPremium {
                                    path.append(Screen.agent)
                                } else {
                                    showPremium = true
                                }
                            default:
                                break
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
                path = NavigationPath()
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
            path = NavigationPath()
            path.append(screen)
            ScreenshotHooks.autotestLog("opened \(test) screen")
        }
        #endif
        .onOpenURL { url in
            guard AudioSearchModel.isAudioURL(url) else { return }
            AudioSearchModel.importShared([url])
            isShowingSplash = false
            path = NavigationPath()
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
}

