package com.llmhub.llmhub.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AionFormatTest {
    private val head = "<|system|>You are Aion Instruct, a large language model trained by Microsoft." +
        "\nKnowledge cutoff: 2025-12\nCurrent date: 2026-12-30"

    private fun prompt(transcript: String) = AionFormat.buildPrompt(AionFormat.turnsOf(transcript)!!, "2026-12-30")

    @Test
    fun oneMessageGetsTheIdentityAndNoNewlinesAfterMarkers() {
        assertEquals("$head<|end|><|user|>Hi<|end|><|assistant|>", prompt("user: Hi\nassistant:"))
    }

    @Test
    fun appInstructionsGoInTheSystemTurn() {
        assertEquals("$head\n\nBe brief.<|end|><|user|>Hi<|end|><|assistant|>", prompt("system: Be brief.\n\nuser: Hi\nassistant:"))
    }

    @Test
    fun earlierTurnsKeepTheirRoles() {
        assertEquals(
            "$head<|end|><|user|>Hi<|end|><|assistant|>Hello<|end|><|user|>Bye<|end|><|assistant|>",
            prompt("user: Hi\n\nassistant: Hello\n\nuser: Bye\n\nassistant:"),
        )
    }

    @Test
    fun textWithoutTurnsIsNotATranscript() {
        assertNull(AionFormat.turnsOf("Translate this: hello"))
    }
}
