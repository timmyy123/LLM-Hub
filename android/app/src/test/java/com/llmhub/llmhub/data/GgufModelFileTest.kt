package com.llmhub.llmhub.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

/** Whose header a model's settings are read from (layers, MoE, whether the NPU is offered): its own file's, or none. */
class GgufModelFileTest {
    @get:Rule
    val models = TemporaryFolder()

    private val lfm3 = ModelData.models.first { it.name == "LFM3 1.7B (Q4_0)" }

    private fun file(path: String): File = File(models.root, path).apply { parentFile?.mkdirs(); writeText("GGUF") }

    @Test
    fun anotherModelsFileIsNeverUsedForAMissingOne() {
        file("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf")
        assertNull(GgufLayerLimits.modelFile(models.root, lfm3))
    }

    @Test
    fun ownFileIsFoundNextToOthers() {
        file("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf")
        val own = file(lfm3.localFileName())
        assertEquals(own, GgufLayerLimits.modelFile(models.root, lfm3))
    }

    @Test
    fun anyModelFileInItsOwnFolderIsItsOwn() {
        file("LFM3_1.7B_Q4_0/mmproj-F16.gguf")
        val own = file("LFM3_1.7B_Q4_0/renamed.gguf")
        assertEquals(own, GgufLayerLimits.modelFile(models.root, lfm3))
    }
}
