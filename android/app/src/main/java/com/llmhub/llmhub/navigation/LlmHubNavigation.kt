package com.llmhub.llmhub.navigation

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.compose.material3.DrawerState
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.Text
import androidx.compose.ui.res.stringResource
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import com.llmhub.llmhub.LlmHubApplication
import com.llmhub.llmhub.data.ThemePreferences
import com.llmhub.llmhub.screens.*
import com.llmhub.llmhub.viewmodels.ChatViewModelFactory
import com.llmhub.llmhub.viewmodels.ThemeViewModel
import com.llmhub.llmhub.R
import androidx.compose.runtime.collectAsState

sealed class Screen(val route: String) {
    object Home : Screen("home")
    object Chat : Screen("chat/{chatId}?creatorId={creatorId}") {
        fun createRoute(chatId: String = "new", creatorId: String? = null): String {
            return if (creatorId != null) "chat/$chatId?creatorId=$creatorId" else "chat/$chatId"
        }
    }
    object ChatHistory : Screen("chat_history")
    object WritingAid : Screen("writing_aid")
    object Translator : Screen("translator")
    object Transcriber : Screen("transcriber")
    object ScamDetector : Screen("scam_detector")
    object VideoGenerator : Screen("video_generator")
    object VibeCoder : Screen("vibe_coder")
    object VibeVoice : Screen("vibevoice")
    object LiveCamera : Screen("live_camera")
    object ImageUpscale : Screen("image_upscale")
    object ImageInpainting : Screen("image_inpainting")
    object BgRemoval : Screen("bg_removal")
    object CodeCanvas : Screen("code_canvas") {
        fun createRoute(codeContent: String, codeType: String = "html") =
            "code_canvas?code=${android.net.Uri.encode(codeContent)}&type=$codeType"
    }
    object Settings : Screen("settings")
    object Storage : Screen("storage")
    object Models : Screen("models")
    /** Model download screen opened on a specific category tab (e.g. from a feature's download gate). */
    object ModelsCategory : Screen("models/{category}") {
        fun createRoute(category: DownloadCategory) = "models/${category.name}"
    }
    object About : Screen("about")
    object Terms : Screen("terms")
    object CreatorGeneration : Screen("creator_generation")
    object Premium : Screen("premium")
    object Agent : Screen("agent")
    object TextToSpeech : Screen("text_to_speech")
    object MusicGenerator : Screen("music_generator")
    object PhotoSearch : Screen("photo_search")
    object AudioSearch : Screen("audio_search")
    object VideoMoment : Screen("video_moment")
}

/** Where a Home feature card leads (see HOME_FEATURES), or null for an unknown route. */
internal fun homeFeatureDestination(route: String): String? = when (route) {
    "chat" -> Screen.Chat.createRoute("new")
    "writing_aid" -> Screen.WritingAid.route
    "translator" -> Screen.Translator.route
    "transcriber" -> Screen.Transcriber.route
    "scam_detector" -> Screen.ScamDetector.route
    "video_generator" -> Screen.VideoGenerator.route
    "vibe_coder" -> Screen.VibeCoder.route
    "creator_generation" -> Screen.CreatorGeneration.route
    "vibevoice" -> Screen.VibeVoice.route
    "live_camera" -> Screen.LiveCamera.route
    "image_upscale" -> Screen.ImageUpscale.route
    "image_inpainting" -> Screen.ImageInpainting.route
    "bg_removal" -> Screen.BgRemoval.route
    "agent" -> Screen.Agent.route
    "text_to_speech" -> Screen.TextToSpeech.route
    "music_generator" -> Screen.MusicGenerator.route
    "photo_search" -> Screen.PhotoSearch.route
    "audio_search" -> Screen.AudioSearch.route
    "video_moment" -> Screen.VideoMoment.route
    else -> null
}

/** The Home feature a screen is, from its navigation route, or null for a screen that has no card on Home. */
internal fun homeFeatureOf(screenRoute: String?): String? = HOME_FEATURES.firstOrNull {
    // AI Chat's route carries the chat's id after a slash.
    homeFeatureDestination(it.route)?.substringBefore('/') == screenRoute?.substringBefore('/')
}?.route

@Composable
fun LlmHubNavigation(
    navController: NavHostController,
    chatViewModelFactory: ChatViewModelFactory,
    themeViewModel: ThemeViewModel,
    startDestination: String = Screen.Home.route,
    /** Home feature to open over Home as the app starts (Settings > Open at launch), or null to stay on Home. */
    launchFeature: String? = null,
    onLaunchFeatureShown: () -> Unit = {}
) {
    val drawerState = rememberSaveable(saver = DrawerState.Saver(confirmStateChange = { true })) {
        DrawerState(DrawerValue.Closed)
    }

    // Unload model when leaving Chat or Agent route (e.g. to Home).
    val navBackStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = navBackStackEntry?.destination?.route
    val isMainFeatureRoute = currentRoute == Screen.Chat.route || currentRoute?.startsWith(Screen.Agent.route) == true
    var wasInMainFeatureRoute by remember { mutableStateOf(isMainFeatureRoute) }
    val context = LocalContext.current
    // Billing — observe premium status for paywall gating
    val billingManager = (context.applicationContext as LlmHubApplication).billingManager
    val isPremium by billingManager.isPremium.collectAsState()

    LaunchedEffect(isMainFeatureRoute) {
        if (wasInMainFeatureRoute && !isMainFeatureRoute) {
            (context.applicationContext as? LlmHubApplication)?.inferenceService?.unloadModel()
            com.llmhub.llmhub.embedding.RagServiceManager.getInstance(context.applicationContext).cleanup()
        }
        wasInMainFeatureRoute = isMainFeatureRoute
    }

    // For "Last used feature" in Open at launch. Screens that aren't on Home (Settings, Models) don't count.
    LaunchedEffect(currentRoute) {
        homeFeatureOf(currentRoute)?.let { ThemePreferences(context).setLastFeature(it) }
    }

    // Opened over Home, so back leads there as it does after tapping the feature's card.
    var openingLaunchFeature by remember { mutableStateOf(launchFeature != null) }
    LaunchedEffect(Unit) {
        if (!openingLaunchFeature) return@LaunchedEffect
        val destination = launchFeature?.let(::homeFeatureDestination)
        if (destination != null) {
            navController.navigate(destination)
        } else {
            openingLaunchFeature = false
            onLaunchFeatureShown()
        }
    }
    LaunchedEffect(currentRoute) {
        if (openingLaunchFeature && currentRoute != null && currentRoute != Screen.Home.route) {
            openingLaunchFeature = false
            onLaunchFeatureShown()
        }
    }

    NavHost(
        navController = navController,
        startDestination = startDestination,
        // The launch feature is simply there when the splash leaves; every other screen fades (Navigation's default).
        enterTransition = {
            if (openingLaunchFeature) androidx.compose.animation.EnterTransition.None
            else androidx.compose.animation.fadeIn(androidx.compose.animation.core.tween(700))
        },
        exitTransition = {
            if (openingLaunchFeature) androidx.compose.animation.ExitTransition.None
            else androidx.compose.animation.fadeOut(androidx.compose.animation.core.tween(700))
        },
        // The back swipe plays the same fade as a normal back, not Navigation's default predictive-back animation that
        // shrinks the screen being left into a floating card (default since Navigation Compose 2.8).
        predictivePopEnterTransition = { androidx.compose.animation.fadeIn(androidx.compose.animation.core.tween(700)) },
        predictivePopExitTransition = { androidx.compose.animation.fadeOut(androidx.compose.animation.core.tween(700)) }
    ) {
        // Home/Landing Screen
        composable(Screen.Home.route) {
            HomeScreen(
                onNavigateToFeature = { route ->
                    homeFeatureDestination(route)?.let { destination ->
                        val locked = !isPremium && route in PREMIUM_ROUTES
                        navController.navigate(if (locked) Screen.Premium.route else destination)
                    }
                },
                onNavigateToSettings = {
                    navController.navigate(Screen.Settings.route)
                },
                onNavigateToModels = {
                    navController.navigate(Screen.Models.route)
                },
                onNavigateToChatHistory = {
                    navController.navigate(Screen.ChatHistory.route)
                },
                onNavigateToPremium = {
                    navController.navigate(Screen.Premium.route)
                },
                isPremium = isPremium
            )
        }
        
        // Chat History Screen
        composable(Screen.ChatHistory.route) {
            ChatHistoryScreen(
                onNavigateBack = {
                    navController.popBackStack()
                },
                onNavigateToChat = { chatId ->
                    navController.navigate(Screen.Chat.createRoute(chatId))
                },
                onCreateNewChat = {
                    navController.navigate(Screen.Chat.createRoute("new"))
                }
            )
        }
        
        // Chat Screen (existing functionality preserved)
        composable(
            route = Screen.Chat.route,
            arguments = listOf(
                androidx.navigation.navArgument("chatId") { defaultValue = "new" },
                androidx.navigation.navArgument("creatorId") { nullable = true; defaultValue = null }
            )
        ) { backStackEntry ->
            val chatId = backStackEntry.arguments?.getString("chatId") ?: "new"
            val creatorId = backStackEntry.arguments?.getString("creatorId")


            // We need to pass creatorId to ChatScreen/ViewModel somehow.
            // Since ChatScreen takes a ViewModel, we might need to update ChatScreen signature
            // or rely on ViewModel to handle "new" chat with params.
            // Actually, ChatScreen instantiates the ViewModel. We should pass arguments there.
            
            ChatScreen(
                chatId = chatId,
                creatorId = creatorId,
                viewModelFactory = chatViewModelFactory,
                onNavigateToSettings = {
                    navController.navigate(Screen.Settings.route)
                },
                onNavigateToModels = {
                    navController.navigate(Screen.Models.route)
                },
                onNavigateToChat = { newChatId ->
                    navController.navigate(Screen.Chat.createRoute(newChatId)) {
                        popUpTo(Screen.Chat.route) { inclusive = true }
                    }
                },
                onNavigateToCreatorChat = { newCreatorId ->
                    navController.navigate(Screen.Chat.createRoute("new", newCreatorId)) {
                        popUpTo(Screen.Chat.route) { inclusive = true }
                    }
                },
                onNavigateBack = {
                    navController.popBackStack(Screen.Home.route, inclusive = false)
                },
                drawerState = drawerState
            )
        }
        
        // Feature Screens
        composable(Screen.WritingAid.route) {
            WritingAidScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }
        
        composable(Screen.Translator.route) {
            TranslatorScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }
        
        composable(Screen.Transcriber.route) {
            TranscriberScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }
        
        composable(Screen.ScamDetector.route) {
            ScamDetectorScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }
        
        composable(Screen.VideoGenerator.route) {
            VideoGeneratorScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = {
                    navController.navigate(Screen.ModelsCategory.createRoute(DownloadCategory.VIDEO_GENERATION))
                }
            )
        }
        
        composable(Screen.VibeCoder.route) {
            VibeCoderScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) },
                onNavigateToCanvas = { code, type ->
                    navController.navigate(Screen.CodeCanvas.createRoute(code, type))
                }
            )
        }

        composable(Screen.VibeVoice.route) {
            VibeVoiceScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }

        composable(Screen.LiveCamera.route) {
            LiveCameraScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }
        composable(Screen.ImageUpscale.route) {
            ImageUpscaleScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }

        composable(Screen.ImageInpainting.route) {
            ImageInpaintScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = {
                    navController.navigate(Screen.ModelsCategory.createRoute(DownloadCategory.IMAGE_INPAINTING))
                }
            )
        }

        composable(Screen.BgRemoval.route) {
            BgRemovalScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = {
                    navController.navigate(Screen.ModelsCategory.createRoute(DownloadCategory.BG_REMOVAL))
                }
            )
        }

        composable(
            route = "code_canvas?code={code}&type={type}",
            arguments = listOf(
                androidx.navigation.navArgument("code") { type = androidx.navigation.NavType.StringType },
                androidx.navigation.navArgument("type") { type = androidx.navigation.NavType.StringType }
            )
        ) { backStackEntry ->
            val codeContent = android.net.Uri.decode(backStackEntry.arguments?.getString("code") ?: "")
            val codeType = backStackEntry.arguments?.getString("type") ?: "html"
            
            CodeCanvasScreen(
                codeContent = codeContent,
                codeType = codeType,
                onNavigateBack = { navController.popBackStack() }
            )
        }
        
        composable(Screen.Settings.route) {
            SettingsScreen(
                onNavigateBack = {
                    navController.popBackStack()
                },
                onNavigateToModels = {
                    navController.navigate(Screen.Models.route)
                },
                onNavigateToAbout = {
                    navController.navigate(Screen.About.route)
                },
                onNavigateToTerms = {
                    navController.navigate(Screen.Terms.route)
                },
                onNavigateToPremium = {
                    navController.navigate(Screen.Premium.route)
                },
                onNavigateToStorage = {
                    navController.navigate(Screen.Storage.route)
                },
                themeViewModel = themeViewModel
            )
        }

        composable(Screen.Storage.route) {
            com.llmhub.llmhub.screens.StorageScreen(
                onNavigateBack = {
                    navController.popBackStack()
                }
            )
        }
        
        composable(Screen.Models.route) {
            ModelDownloadScreen(
                onNavigateBack = {
                    navController.popBackStack()
                },
                onNavigateToPremium = {
                    navController.navigate(Screen.Premium.route)
                }
            )
        }
        
        composable(
            route = Screen.ModelsCategory.route,
            arguments = listOf(
                androidx.navigation.navArgument("category") { type = androidx.navigation.NavType.StringType }
            )
        ) { backStackEntry ->
            val category = backStackEntry.arguments?.getString("category")
                ?.let { name -> DownloadCategory.entries.firstOrNull { it.name == name } }
            ModelDownloadScreen(
                onNavigateBack = {
                    navController.popBackStack()
                },
                onNavigateToPremium = {
                    navController.navigate(Screen.Premium.route)
                },
                initialCategory = category
            )
        }
        
        composable(Screen.About.route) {
            AboutScreen(
                onNavigateBack = {
                    navController.popBackStack()
                }
            )
        }
        
        composable(Screen.Terms.route) {
            TermsOfServiceScreen(
                onNavigateBack = {
                    navController.popBackStack()
                }
            )
        }

        composable(Screen.CreatorGeneration.route) {
            CreatorGenerationScreen(
                onNavigateBack = {
                    navController.popBackStack()
                },
                onNavigateToChat = { creatorId ->
                    navController.navigate(Screen.Chat.createRoute("new", creatorId)) {
                        popUpTo(Screen.Home.route)
                    }
                },
                viewModelFactory = chatViewModelFactory
            )
        }

        composable(Screen.Premium.route) {
            PremiumScreen(
                onNavigateBack = { navController.popBackStack() }
            )
        }

        composable(Screen.Agent.route) {
            AgentScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModels = { navController.navigate(Screen.Models.route) }
            )
        }

        composable(Screen.TextToSpeech.route) {
            TextToSpeechScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToSettings = { navController.navigate(Screen.Settings.route) }
            )
        }

        composable(Screen.MusicGenerator.route) {
            MusicGeneratorScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModelDownload = { navController.navigate(Screen.ModelsCategory.createRoute(DownloadCategory.MUSIC_GENERATION)) }
            )
        }

        composable(Screen.PhotoSearch.route) {
            com.llmhub.llmhub.mediasearch.PhotoSearchScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModelDownload = { navController.navigate(Screen.ModelsCategory.createRoute(DownloadCategory.EMBEDDING)) }
            )
        }

        composable(Screen.VideoMoment.route) {
            com.llmhub.llmhub.mediasearch.VideoMomentScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModelDownload = { navController.navigate(Screen.ModelsCategory.createRoute(DownloadCategory.EMBEDDING)) }
            )
        }

        composable(Screen.AudioSearch.route) {
            com.llmhub.llmhub.mediasearch.AudioSearchScreen(
                onNavigateBack = { navController.popBackStack() },
                onNavigateToModelDownload = { navController.navigate(Screen.ModelsCategory.createRoute(DownloadCategory.EMBEDDING)) }
            )
        }
    }
}
