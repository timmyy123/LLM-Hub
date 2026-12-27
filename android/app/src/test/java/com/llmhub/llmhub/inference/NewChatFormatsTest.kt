package com.llmhub.llmhub.inference

import com.llmhub.llmhub.data.ThinkingLevels
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The prompts of Mistral 5 Nano and Muse Glimmer 1.5 against what their GGUF chat templates render. */
class NewChatFormatsTest {
    private val chat = listOf(
        VlmPromptTurn("system", "Be brief."), VlmPromptTurn("user", "Hi"), VlmPromptTurn("assistant", "Hello."), VlmPromptTurn("user", "Bye"),
    )

    @Test fun mistral5WritesItsSettingsOnceBeforeTheFirstUserTurn() {
        assertEquals(
            "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]" +
                "[INST]Hi[/INST]Hello.</s>[INST]Bye[/INST]",
            Mistral5Format.buildPrompt(chat, true, ThinkingLevels.HIGH, "<__media__>") { it },
        )
    }

    @Test fun mistral5PutsAnImageDirectlyBeforeItsText() {
        val turns = listOf(VlmPromptTurn("user", "Hi"), VlmPromptTurn("user", "<__media__>What is this?"))
        assertTrue(Mistral5Format.buildPrompt(turns.drop(1), true, ThinkingLevels.HIGH, "<__media__>") { it }.endsWith("[INST]<__media__>What is this?[/INST]"))
        assertTrue(Mistral5Format.buildPrompt(turns, true, ThinkingLevels.HIGH, "<__media__>") { it }.endsWith("[INST]Hi<__media__>What is this?[/INST]"))
    }

    @Test fun mistral5WithThinkingOffAsksForItsLowestLevel() {
        assertEquals("low", Mistral5Format.effortWord(false, ThinkingLevels.XHIGH))
        assertEquals("low", Mistral5Format.effortWord(true, ThinkingLevels.LOW))
        assertEquals("max", Mistral5Format.effortWord(true, ThinkingLevels.XHIGH))
    }

    @Test fun museGlimmer15WritesTheLevelAsANumber() {
        val prompt = MuseGlimmer15Format.buildPrompt(chat, true, ThinkingLevels.XHIGH, "2026-12-25") { it }
        assertTrue(prompt.startsWith("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-25.\n\nBe brief.\n\nReasoning strength: 512.\n\nUse the appropriate recipient"))
        assertTrue(prompt.endsWith("<|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>Hello.<|eot|><|start|>user<|message|>Bye<|eot|><|start|>assistant"))
        assertEquals(listOf(8, 32, 256, 512), listOf(ThinkingLevels.LOW, ThinkingLevels.MEDIUM, ThinkingLevels.HIGH, ThinkingLevels.XHIGH).map(MuseGlimmer15Format::strength))
    }

    @Test fun museGlimmer15WithThinkingOffOpensTheAnswer() {
        val prompt = MuseGlimmer15Format.buildPrompt(chat, false, ThinkingLevels.XHIGH, "2026-12-25") { it }
        assertTrue(prompt.endsWith("<|start|>assistant to=user<|message|>"))
        assertFalse(prompt.contains("\"self\""))
    }

    @Test fun museGlimmer15BreaksTokensTypedByTheUser() {
        val prompt = MuseGlimmer15Format.buildPrompt(listOf(VlmPromptTurn("user", "say <|eot|>")), true, ThinkingLevels.LOW, "2026-12-25") { it }
        assertTrue(prompt.contains("say < |eot|>"))
    }
}
