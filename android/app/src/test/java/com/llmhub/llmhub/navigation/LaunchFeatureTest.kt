package com.llmhub.llmhub.navigation

import com.llmhub.llmhub.screens.HOME_FEATURES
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
        assertNull(launchFeatureFor(null, isPremium = true))
        assertNull(launchFeatureFor("removed_feature", isPremium = true))
    }

    @Test
    fun onlyPremiumOpensTheChosenFeature() {
        HOME_FEATURES.forEach {
            assertEquals(it.route, launchFeatureFor(it.route, isPremium = true)?.route)
            assertNull(it.route, launchFeatureFor(it.route, isPremium = false))
        }
    }
}
