package com.llmhub.llmhub.inference

import com.llmhub.llmhub.data.ThinkingLevels

/**
 * Muse Glimmer 1.5 chat format, written like the GGUF's chat template: Meta's fixed opening, the date, the app's system
 * text, "Reasoning strength" as a number and the list of recipients. Turns and replies are as in Muse Glimmer 30B. The
 * template also names a "commentary" recipient for updates between tool calls; the app makes none, so it is left out.
 */
internal object MuseGlimmer15Format {
    /** The template's numbers for low, medium, high and xhigh (its default). */
    fun strength(effort: Float): Int = when {
        effort <= ThinkingLevels.LOW -> 8
        effort <= ThinkingLevels.MEDIUM -> 32
        effort <= ThinkingLevels.HIGH -> 256
        else -> 512
    }

    /** The template breaks "<|" in message text, so typed text can't be read as one of the model's own tokens. */
    private fun escape(text: String): String = text.replace("<|", "< |")

    /** [date] is yyyy-MM-dd. With thinking off the reply is opened to the user, so the model writes the answer at once. */
    fun buildPrompt(
        messages: List<VlmPromptTurn>,
        thinkingEnabled: Boolean,
        effort: Float,
        date: String,
        answerOf: (String) -> String,
    ): String {
        val system = messages.filter { it.role == "system" }.joinToString("\n\n") { it.text.trim() }.trim()
        val parts = mutableListOf(
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28.",
            "Current date: $date.",
        )
        if (system.isNotEmpty()) parts += escape(system)
        parts += "Reasoning strength: ${if (thinkingEnabled) strength(effort) else strength(ThinkingLevels.LOW)}."
        parts += "Use the appropriate recipient for each message:\n\n" +
            (if (thinkingEnabled) "- \"self\": private reasoning and tool planning.\n" else "") +
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that " +
            "waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" +
            "# Valid recipients: ${if (thinkingEnabled) "\"self\", " else ""}\"user\"."
        val sb = StringBuilder("<|start|>system<|message|>").append(parts.joinToString("\n\n")).append("<|eot|>")
        messages.filter { it.role != "system" }.forEach { turn ->
            val text = if (turn.role == "assistant") answerOf(turn.text) else turn.text.trim()
            if (text.isEmpty()) return@forEach
            sb.append(if (turn.role == "assistant") "<|start|>assistant to=user<|message|>" else "<|start|>user<|message|>")
                .append(escape(text)).append("<|eot|>")
        }
        return sb.append(if (thinkingEnabled) "<|start|>assistant" else "<|start|>assistant to=user<|message|>").toString()
    }
}
