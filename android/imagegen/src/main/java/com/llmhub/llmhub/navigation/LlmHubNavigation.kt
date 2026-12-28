package com.llmhub.llmhub.navigation

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import com.llmhub.llmhub.screens.*
import com.llmhub.llmhub.viewmodels.ThemeViewModel

sealed class Screen(val route: String) {
    object Home : Screen("home")
    object Settings : Screen("settings")
    object Storage : Screen("storage")
    object Models : Screen("models")
    object ModelsCategory : Screen("models/{category}") {
        fun createRoute(category: DownloadCategory) = "models/${category.name}"
    }
    object About : Screen("about")
    object Terms : Screen("terms")
}

@Composable
fun LlmHubNavigation(
    navController: NavHostController,
    themeViewModel: ThemeViewModel,
    startDestination: String = Screen.Home.route
) {
    val currentEntry by navController.currentBackStackEntryAsState()
    val toolsVisible = currentEntry.let { it == null || it.destination.route == Screen.Home.route }

    // Under the NavHost, not a destination of it: Navigation drops a destination's state when another one opens, which
    // would unload the model and lose the pictures on every visit to Settings or Models.
    Box(modifier = if (toolsVisible) Modifier else Modifier.clearAndSetSemantics { }) {
        ImageToolsScreen(
            visible = toolsVisible,
            onNavigateToModels = { navController.navigate(Screen.Models.route) },
            onNavigateToModelsCategory = { navController.navigate(Screen.ModelsCategory.createRoute(it)) },
            onNavigateToSettings = { navController.navigate(Screen.Settings.route) }
        )
    }

    NavHost(
        navController = navController,
        modifier = Modifier.fillMaxSize(),
        startDestination = startDestination,
        // The back swipe plays the same fade as a normal back, not Navigation's default predictive-back animation that
        // shrinks the screen being left into a floating card (default since Navigation Compose 2.8).
        predictivePopEnterTransition = { androidx.compose.animation.fadeIn(androidx.compose.animation.core.tween(700)) },
        predictivePopExitTransition = { androidx.compose.animation.fadeOut(androidx.compose.animation.core.tween(700)) }
    ) {
        composable(Screen.Home.route) {
            // Empty: ImageToolsScreen shows through.
            Spacer(modifier = Modifier.fillMaxSize())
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
    }
}
