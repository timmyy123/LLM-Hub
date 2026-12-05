package com.llmhub.llmhub.agent

import com.google.mlkit.genai.schema.tools.FunctionDeclaration
import com.google.mlkit.genai.schema.tools.FunctionSchema
import com.google.mlkit.genai.schema.tools.FunctionType
import org.json.JSONObject

/**
 * The Agent's tools as Gemini Nano function declarations (ML Kit Prompt API function calling), so Gemini Nano returns
 * structured calls instead of the "[TOOL: ...]" text the other models write. The names and arguments match the ones
 * AgentViewModel.handleParsedToolCall reads.
 */
object GeminiNanoAgentTools {

    fun declarations(mcpTools: List<McpTool>): List<FunctionDeclaration> = builtIn + mcpTools.map(::fromMcp)

    private val builtIn = listOf(
        tool("show_map", "Search for and show a place, business, venue, address or points of interest near the user (e.g. \"bar near me\", \"coffee\", \"Eiffel Tower\").",
            "location" to "What to look for, e.g. \"coffee near me\" or \"Eiffel Tower\""),
        tool("send_email", "Open the email app to compose an email.",
            "recipient" to "Email address or contact name", "subject" to "Subject line", "body" to "Email body text"),
        tool("send_sms", "Open the messaging app to send a text message.",
            "recipient" to "Contact name or phone number", "body" to "Message text"),
        tool("add_calendar_event", "Add an event to the device calendar.",
            "title" to "Event title", "date" to "Event date and time"),
        tool("check_weather", "Check the weather forecast for a city or the user's current location.",
            "location" to "City name, or \"my location\" for where the user is"),
        tool("set_alarm", "Set an alarm on the device.",
            "time" to "Alarm time, e.g. \"7:00 AM\"", "label" to "Alarm label"),
        tool("toggle_flashlight", "Turn the flashlight on or off.",
            "enabled" to "\"true\" to turn it on, \"false\" to turn it off"),
        tool("calculate_hash", "Calculate a cryptographic hash of a text.",
            "text" to "The text to hash", "algorithm" to "SHA-256, MD5 or SHA-512"),
        tool("calculate_math", "Evaluate a math expression.",
            "expression" to "The expression, e.g. \"15 * 8\""),
        tool("run_termux_command", "Run a real shell command in Termux (e.g. \"ls -la /sdcard\", \"ping -c 4 8.8.8.8\", \"pkg install git\").",
            "command" to "The exact shell command to run"),
    )

    private fun tool(name: String, description: String, vararg params: Pair<String, String>) = FunctionDeclaration(
        name,
        description,
        FunctionSchema(
            FunctionType.OBJECT,
            null,
            params.associate { (key, text) -> key to FunctionSchema(FunctionType.STRING, text) },
            params.map { it.first },
        ),
    )

    /** An MCP tool's JSON schema as a function declaration (nested objects and arrays included). */
    private fun fromMcp(tool: McpTool): FunctionDeclaration =
        FunctionDeclaration(tool.exposedName, tool.description.ifBlank { tool.name }, schema(tool.inputSchema).let {
            if (it.type == FunctionType.OBJECT) it else FunctionSchema(FunctionType.OBJECT)
        })

    private fun schema(json: JSONObject): FunctionSchema {
        val type = when (json.optString("type")) {
            "string" -> FunctionType.STRING
            "number" -> FunctionType.NUMBER
            "integer" -> FunctionType.INTEGER
            "boolean" -> FunctionType.BOOLEAN
            "array" -> FunctionType.ARRAY
            "object" -> FunctionType.OBJECT
            else -> if (json.has("properties")) FunctionType.OBJECT else FunctionType.STRING
        }
        val description = json.optString("description").ifBlank { null }
        val properties = json.optJSONObject("properties")?.let { props ->
            props.keys().asSequence().mapNotNull { key -> props.optJSONObject(key)?.let { key to schema(it) } }.toMap()
        }
        val required = json.optJSONArray("required")?.let { array -> List(array.length()) { array.optString(it) } }
        val enum = json.optJSONArray("enum")?.let { array -> List(array.length()) { array.opt(it).toString() } }
        val items = json.optJSONObject("items")?.let { schema(it) }
        return FunctionSchema(type, description, properties, required, enum, null, null, items)
    }
}
