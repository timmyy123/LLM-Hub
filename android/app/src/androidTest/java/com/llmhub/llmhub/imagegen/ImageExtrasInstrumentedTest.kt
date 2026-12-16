package com.llmhub.llmhub.imagegen

import android.net.Uri
import androidx.compose.material3.MaterialTheme
import com.llmhub.llmhub.screens.ImageGeneratorScreen
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.R
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import java.io.File

class ImageExtrasInstrumentedTest {
    @get:Rule val compose = createComposeRule()
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun translationsUseUnicodeWordBoundariesAndNeverCascade() {
        val options = ImageGenerationOptions(assets = listOf(ImageExtra(name = "translations", kind = "translations",
            mappings = mapOf("cat" to "dog", "dog" to "wolf", "猫" to "cat", "red cat" to "\$1\\cat"))))
        assertEquals("dog catfish cat_2 猫咪 cat, wolf; \$1\\cat", options.translatedPrompt("cat catfish cat_2 猫咪 猫, dog; red cat"))
        assertEquals("cat", options.copy(assets = options.assets.map { it.copy(enabled = false) }).translatedPrompt("cat"))
    }

    @Test fun importsPortablePromptResourcesAndPersistsSourceText() {
        val store = ImageExtrasStore(context)
        val original = store.load()
        val file = File(context.cacheDir, "modifier-test.txt")
        try {
            file.writeText("cat=dog\ndog=wolf")
            val translation = store.importFile(Uri.fromFile(file), "translations")
            file.writeText("cinematic\nsoft light")
            val tags = store.importFile(Uri.fromFile(file), "tags")
            file.writeText("{\"portrait\":\"a detailed portrait, soft lighting\"}")
            val definitions = store.importFile(Uri.fromFile(file), "definitions")
            val options = ImageGenerationOptions(negativePrompt = "cat", assets = listOf(translation, tags, definitions))
            store.save(options)
            assertEquals("cat", store.load().negativePrompt)
            assertEquals("dog", store.load().json().getString("negativePrompt"))
            assertTrue(store.load().promptItems().contains("portrait" to "a detailed portrait, soft lighting"))
            assertTrue(store.load().promptItems().contains("cinematic" to "cinematic"))
            file.writeText("missing separator")
            assertThrows(IllegalArgumentException::class.java) { store.importFile(Uri.fromFile(file), "translations") }
            file.writeText("x".repeat(2_000_001))
            assertThrows(IllegalArgumentException::class.java) { store.importFile(Uri.fromFile(file), "tags") }
        } finally { store.save(original); file.delete() }
    }

    @Test fun modifiersAreOnlyInSettingsSheet() {
        compose.setContent { MaterialTheme { ImageGeneratorScreen(onNavigateBack = {}, onNavigateToModels = {}) } }
        compose.onAllNodesWithText(context.getString(R.string.image_extras_title)).assertCountEquals(0)
        compose.onNodeWithContentDescription("Settings").performClick()
        compose.onAllNodesWithText(context.getString(R.string.image_extras_title))[0].assertIsDisplayed()
    }
}
