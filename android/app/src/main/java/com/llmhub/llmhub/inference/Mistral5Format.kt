package com.llmhub.llmhub.inference

import com.llmhub.llmhub.data.ThinkingLevels

/**
 * Mistral 5 Nano (NemoChonk) chat format, written like the GGUF's chat template (llama.cpp's built-in Mistral formats
 * have no settings block). System text goes in [SYSTEM_PROMPT]; the thinking level goes in [MODEL_SETTINGS] before the
 * first user turn. The model writes its reasoning as [THINK]...[/THINK] before the answer. It has no thinking-off, only
 * levels: with thinking off the lowest one is asked for, and that thought is shown. An image comes first in its user turn,
 * directly before the text.
 */
internal object Mistral5Format {
    const val THINK = "[THINK]"
    const val END_THINK = "[/THINK]"

    /** The template's words: low, high (its default) and max. */
    fun effortWord(thinkingEnabled: Boolean, effort: Float): String = when {
        !thinkingEnabled || effort <= ThinkingLevels.LOW -> "low"
        effort <= ThinkingLevels.HIGH -> "high"
        else -> "max"
    }

    /**
     * [answerOf] turns an earlier reply into the answer alone (its thinking is not fed back). [mediaMarker] is what stands
     * for an image in a user turn.
     */
    fun buildPrompt(
        messages: List<VlmPromptTurn>,
        thinkingEnabled: Boolean,
        effort: Float,
        mediaMarker: String,
        answerOf: (String) -> String,
    ): String {
        val sb = StringBuilder()
        var settingsWritten = false
        var userOpen = false
        messages.forEach { turn ->
            val text = if (turn.role == "assistant") answerOf(turn.text) else turn.text.trim()
            if (text.isEmpty()) return@forEach
            if (userOpen && turn.role != "user") {
                sb.append("[/INST]")
                userOpen = false
            }
            when (turn.role) {
                "system" -> sb.append("[SYSTEM_PROMPT]").append(text).append("[/SYSTEM_PROMPT]")
                "assistant" -> sb.append(text).append("</s>")
                else -> {
                    if (!settingsWritten) {
                        sb.append("[MODEL_SETTINGS]{\"reasoning_effort\": \"").append(effortWord(thinkingEnabled, effort))
                            .append("\"}[/MODEL_SETTINGS]")
                        settingsWritten = true
                    }
                    // User turns in a row share one [INST] block; nothing separates an image from the text before it.
                    sb.append(if (!userOpen) "[INST]" else if (text.startsWith(mediaMarker)) "" else "\n\n").append(text)
                    userOpen = true
                }
            }
        }
        if (userOpen) sb.append("[/INST]")
        return sb.toString()
    }
}
