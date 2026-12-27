package com.llmhub.llmhub.navigation

import com.llmhub.llmhub.screens.HOME_FEATURES
import com.llmhub.llmhub.screens.LAST_USED_ROUTE
import com.llmhub.llmhub.screens.LAUNCH_CHOICES
import com.llmhub.llmhub.screens.PREMIUM_ROUTES
import com.llmhub.llmhub.screens.launchFeatureFor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

/** Settings > Open at launch: which Home feature the app opens, and that each one leads to a screen. */
class LaunchFeatureTest {
    @Test
    fun everyHomeFeatureLeadsToAScreen() {
        HOME_FEATURES.forEach { assertNotNull(it.route, homeFeatureDestination(it.route)) }
        assertEquals(HOME_FEATURES.size, HOME_FEATURES.map { it.route }.toSet().size)
    }

    @Test
    fun everyPremiumRouteIsAHomeFeature() {
        PREMIUM_ROUTES.forEach { route -> assertNotNull(route, HOME_FEATURES.find { it.route == route }) }
    }

    @Test
    fun nothingChosenOrUnknownOpensHome() {
        assertNull(launchFeatureFor(null, lastUsed = "chat", isPremium = true))
        assertNull(launchFeatureFor("removed_feature", lastUsed = "chat", isPremium = true))
    }

    @Test
    fun onlyPremiumOpensTheChosenFeature() {
        HOME_FEATURES.forEach {
            assertEquals(it.route, launchFeatureFor(it.route, lastUsed = null, isPremium = true)?.route)
            assertNull(it.route, launchFeatureFor(it.route, lastUsed = null, isPremium = false))
        }
    }

    @Test
    fun lastUsedOpensTheFeatureOpenedLast() {
        HOME_FEATURES.forEach {
            assertEquals(it.route, launchFeatureFor(LAST_USED_ROUTE, lastUsed = it.route, isPremium = true)?.route)
            assertNull(it.route, launchFeatureFor(LAST_USED_ROUTE, lastUsed = it.route, isPremium = false))
        }
        assertNull(launchFeatureFor(LAST_USED_ROUTE, lastUsed = null, isPremium = true))
        assertNull(launchFeatureFor(LAST_USED_ROUTE, lastUsed = "removed_feature", isPremium = true))
    }

    @Test
    fun onlyHomeFeaturesCountAsLastUsed() {
        assertEquals("chat", homeFeatureOf(Screen.Chat.route))
        HOME_FEATURES.filter { it.route != "chat" }.forEach {
            assertEquals(it.route, homeFeatureOf(homeFeatureDestination(it.route)))
        }
        listOf(Screen.Home, Screen.ChatHistory, Screen.Settings, Screen.Models, Screen.ModelsCategory, Screen.Premium)
            .forEach { assertNull(it.route, homeFeatureOf(it.route)) }
        assertNull(homeFeatureOf(null))
    }

    @Test
    fun everyChoiceIsOfferedOnce() {
        assertEquals(listOf(null, LAST_USED_ROUTE) + HOME_FEATURES.map { it.route }, LAUNCH_CHOICES.map { it.first })
        assertEquals(LAUNCH_CHOICES.size, LAUNCH_CHOICES.toSet().size)
    }
}
