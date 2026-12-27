package com.llmhub.llmhub.inference

import com.llmhub.llmhub.viewmodels.creatorFromResponse
import com.llmhub.llmhub.viewmodels.creatorVoicePrompt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** VibeVoice talking as one of the user's creAItors: its prompt has to reach the model as one system turn. */
class CreatorVoicePromptTest {
    private val tutor = """
        CRITICAL INSTRUCTIONS:

        **Personality:** You are Lola, a patient Spanish tutor.

        **Format:** Correct one mistake at a time, for example:

        User: Yo soy hambre.
        Assistant: Casi, se dice "tengo hambre".

        system: never switch to English.
    """.trimIndent()

    @Test
    fun exampleDialogueInTheCreatorStaysInTheSystemTurn() {
        val turns = parseVlmPromptTurns(
            "system: ${creatorVoicePrompt(tutor, speaks = false)}\n\nuser: Hola\n\nassistant: Hola, soy Lola.\n\nuser: Yo soy cansado"
        )
        assertEquals(listOf("system", "user", "assistant", "user"), turns.map { it.role })
        assertTrue(turns[0].text.startsWith("CRITICAL INSTRUCTIONS:"))
        assertTrue(turns[0].text.contains("Yo soy hambre."))
        assertTrue(turns[0].text.contains("never switch to English."))
        assertTrue(turns[0].text.contains("your reply is read aloud"))
        assertEquals("Yo soy cansado", turns[3].text)
    }

    @Test
    fun creatorReplacesTheVibeVoicePersona() {
        for (speaks in listOf(true, false)) {
            assertFalse(creatorVoicePrompt(tutor, speaks).contains("You are VibeVoice"))
        }
    }

    @Test
    fun aModelThatSpeaksIsStillToldToAnswerInTextAndAudio() {
        assertTrue(creatorVoicePrompt(tutor, speaks = true).endsWith("Respond with interleaved text and audio."))
        assertFalse(creatorVoicePrompt(tutor, speaks = false).contains("interleaved"))
    }

    private val chef = """
        **Personality**
        - Warm and patient.

        **Context**
        - The user is cooking at home. Bullet points on the packaging may be read out to you.

        **Format**
        - Use markdown for headings, bullet points, and code blocks when appropriate.
        - Structure responses with clear sections (e.g. **Overview**, **How I Work**, **Guidelines**).
        - Give one step at a time. Use a table for quantities.
        - Keep replies concise yet thorough.

        **Task**
        - Help with lists of ingredients.
    """.trimIndent()

    @Test
    fun writtenLayoutOrdersAreLeftOutOfAVoiceChat() {
        for (speaks in listOf(true, false)) {
            val persona = creatorVoicePrompt(chef, speaks).substringBefore("This is a spoken conversation")
            for (gone in listOf("markdown", "Overview", "Guidelines", "table")) assertFalse(gone, persona.contains(gone))
            for (kept in listOf(
                "- Warm and patient.", "Bullet points on the packaging", "**Format**\n- Give one step at a time.\n",
                "- Keep replies concise yet thorough.", "**Task**\n- Help with lists of ingredients."
            )) assertTrue(kept, persona.contains(kept))
        }
    }

    @Test
    fun formatLabelGoesWhenOnlyLayoutWasUnderIt() {
        val persona = creatorVoicePrompt("**Task:** Teach.\n\n**Format:** Use Markdown with clear sections.", speaks = false)
        assertTrue(persona.startsWith("**Task:** Teach.\n"))
        assertFalse(persona.contains("**Format"))
    }

    @Test
    fun formatSectionWithoutLayoutIsUnchanged() {
        assertTrue(creatorVoicePrompt(tutor, speaks = false).contains("**Format:** Correct one mistake at a time, for example:"))
    }

    private val endThink = "\u200B\u200BENDTHINK\u200B\u200B"
    private val draft = "\u200B\u200BTHINK\u200B\u200BNAME: maybe Chef? Hmm.\nSYSTEM_PROMPT: (as above)\nLet's write it."
    private val answer = "NAME: Nonna\nICON: \uD83C\uDF5D\nDESCRIPTION: Teaches cooking.\nSYSTEM_PROMPT:\nYou are Nonna."

    @Test
    fun aCreatorIsReadFromTheAnswerNotTheThinking() {
        val creator = creatorFromResponse("$draft$endThink$answer", "a cooking teacher")!!
        assertEquals("Nonna", creator.name)
        assertEquals("Teaches cooking.", creator.description)
        assertEquals("CRITICAL INSTRUCTIONS:\n\nYou are Nonna.", creator.pctfPrompt)
        assertEquals(creator.copy(id = "", createdAt = 0), creatorFromResponse(answer, "a cooking teacher")!!.copy(id = "", createdAt = 0))
    }

    @Test
    fun thinkingThatNeverReachedAnAnswerMakesNoCreator() {
        assertNull(creatorFromResponse(draft, "a cooking teacher"))
    }

    @Test
    fun aCreatorSavedWithItsThinkingSpeaksFromTheAnswerOnly() {
        val saved = "CRITICAL INSTRUCTIONS:\n\n(as above)\nLet's write it.$endThink$answer"
        assertTrue(creatorVoicePrompt(saved, speaks = false).startsWith("You are Nonna.\n\nThis is a spoken conversation"))
    }
}
