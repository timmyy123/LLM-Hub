package com.llmhub.llmhub.inference

/**
 * Aion 1.0 Instruct chat format for GGUF builds, written like the file's chat template: a system turn that always has the
 * model's identity, knowledge cutoff and date, then the app's own text after a blank line. Turns close with <|end|>, and
 * no newline follows a marker. llama.cpp without LLM Hub's patch takes this template for Phi-3's.
 */
internal object AionFormat {
    private val TURN = Regex("(?m)^(user|assistant):")

    /** The turns of a "system: / user: / assistant:" transcript, or null for a prompt that is not one. */
    fun turnsOf(prompt: String): List<VlmPromptTurn>? =
        if (TURN.containsMatchIn(prompt)) parseVlmPromptTurns(prompt) else null

    fun buildPrompt(messages: List<VlmPromptTurn>, date: String): String {
        val sb = StringBuilder("<|system|>You are Aion Instruct, a large language model trained by Microsoft.")
            .append("\nKnowledge cutoff: 2025-12\nCurrent date: ").append(date)
        val system = messages.filter { it.role == "system" }.joinToString("\n\n") { it.text.trim() }.trim()
        if (system.isNotEmpty()) sb.append("\n\n").append(system)
        sb.append("<|end|>")
        messages.filter { it.role != "system" }.forEach { turn ->
            val text = turn.text.trim()
            if (text.isEmpty()) return@forEach
            sb.append(if (turn.role == "assistant") "<|assistant|>" else "<|user|>").append(text).append("<|end|>")
        }
        return sb.append("<|assistant|>").toString()
    }
}
