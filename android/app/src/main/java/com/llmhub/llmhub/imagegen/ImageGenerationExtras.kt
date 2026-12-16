package com.llmhub.llmhub.imagegen

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

// Prompt resource files use the same portable format on Android and iOS.
data class ImageExtra(
    val id: String = UUID.randomUUID().toString(),
    val name: String,
    val path: String = "",
    val kind: String,
    val weight: Float = 1f,
    val enabled: Boolean = true,
    val tags: List<String> = emptyList(),
    val mappings: Map<String, String> = emptyMap()
) {
    fun json() = JSONObject().apply {
        put("id", id); put("name", name); put("path", path); put("kind", kind)
        put("weight", weight); put("enabled", enabled)
        put("tags", JSONArray(tags)); put("mappings", JSONObject(mappings))
    }
}

data class ImageGenerationOptions(
    val negativePrompt: String = StableDiffusionHelper.DEFAULT_NEGATIVE_PROMPT,
    val guidance: Float = 7f,
    val assets: List<ImageExtra> = emptyList()
) {
    fun json() = JSONObject().apply {
        put("negativePrompt", translatedPrompt(negativePrompt)); put("guidance", guidance)
        put("assets", JSONArray().apply { assets.forEach { put(it.json()) } })
    }
    fun translatedPrompt(prompt: String): String {
        val mappings = assets.filter { it.enabled && it.kind == "translations" }.flatMap { it.mappings.entries }.associate { it.toPair() }
        if (mappings.isEmpty()) return prompt
        val keys = mappings.keys.filter { it.isNotEmpty() }.sortedByDescending { it.length }
        if (keys.isEmpty()) return prompt
        val regex = Regex("(?<![\\p{L}\\p{N}_])(?:" + keys.joinToString("|") { Regex.escape(it) } + ")(?![\\p{L}\\p{N}_])")
        return regex.replace(prompt) { mappings[it.value] ?: it.value }
    }
    fun promptItems(): List<Pair<String, String>> = assets.filter { it.enabled }.flatMap {
        when (it.kind) {
            "tags" -> it.tags.map { tag -> tag to tag }
            "definitions" -> it.mappings.entries.sortedBy { entry -> entry.key }.map { entry -> entry.key to entry.value }
            else -> emptyList()
        }
    }
}

class ImageExtrasStore(context: Context) {
    companion object {
        /** Prompt lists, imported in Image Generator's Image modifiers panel; they work with every model. */
        val kinds = listOf("tags", "definitions", "translations")
    }
    private val app = context.applicationContext
    private val prefs = app.getSharedPreferences("image_generation_extras_v1", Context.MODE_PRIVATE)
    fun load(): ImageGenerationOptions = runCatching {
        val objectValue = JSONObject(prefs.getString("options", "{}") ?: "{}")
        val values = objectValue.optJSONArray("assets") ?: JSONArray()
        val assets = (0 until values.length()).map { index ->
            val item = values.getJSONObject(index)
            val tags = item.optJSONArray("tags") ?: JSONArray()
            val mappings = item.optJSONObject("mappings") ?: JSONObject()
            ImageExtra(item.getString("id"), item.getString("name"), item.optString("path"), item.getString("kind"),
                item.optDouble("weight", 1.0).toFloat().coerceIn(-2f, 2f), item.optBoolean("enabled", true),
                (0 until tags.length()).map { tags.getString(it) }, mappings.keys().asSequence().associateWith { mappings.getString(it) })
        }
        // Imported checkpoints and their add-ons (LoRA, encoders, VAE, embeddings) are no longer supported:
        // drop them and delete the copies the app made of them.
        val (kept, dropped) = assets.partition { it.kind in kinds }
        val options = ImageGenerationOptions(objectValue.optString("negativePrompt", StableDiffusionHelper.DEFAULT_NEGATIVE_PROMPT),
            objectValue.optDouble("guidance", 7.0).toFloat().coerceIn(0f,20f), kept)
        if (dropped.isNotEmpty()) { dropped.forEach { remove(it) }; save(options) }
        options
    }.getOrDefault(ImageGenerationOptions())
    fun save(options: ImageGenerationOptions) {
        // Persist the source prompt, rather than applying translation mappings twice.
        val json = options.json().put("negativePrompt", options.negativePrompt)
        prefs.edit().putString("options", json.toString()).apply()
    }
    fun remove(asset: ImageExtra) {
        val file = File(asset.path)
        val directory = File(app.filesDir, "image_extras")
        if (file.parentFile?.canonicalFile == directory.canonicalFile && file.name.startsWith(asset.id + ".")) file.delete()
    }
    /** Records an imported prompt list. */
    fun add(asset: ImageExtra) {
        val previous = load()
        save(previous.copy(assets = previous.assets + asset))
    }

    fun importFile(uri: Uri, kind: String, displayNameOverride: String? = null): ImageExtra {
        val displayName = app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) it.getString(0) else null
        } ?: "model"
        val name = displayNameOverride?.trim()?.takeIf { it.isNotEmpty() } ?: displayName.substringBeforeLast('.')
        val id = UUID.randomUUID().toString()
        require(kind in kinds)
        val bytes = app.contentResolver.openInputStream(uri)?.use { input ->
            val output = java.io.ByteArrayOutputStream()
            val buffer = ByteArray(8192)
            while (output.size() <= 2_000_000) {
                val count = input.read(buffer, 0, minOf(buffer.size, 2_000_001 - output.size()))
                if (count < 0) break
                output.write(buffer, 0, count)
            }
            output.toByteArray()
        } ?: error("File cannot be read")
        require(bytes.size <= 2_000_000)
        val text = bytes.toString(Charsets.UTF_8)
        if (kind == "tags") {
            val tags = if (text.trimStart().startsWith("[")) {
                val array = JSONArray(text); (0 until array.length()).map { array.getString(it) }
            } else text.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
            require(tags.isNotEmpty())
            return ImageExtra(id, name, kind = kind, tags = tags)
        }
        val mappings = if (text.trimStart().startsWith("{")) {
            val values = JSONObject(text); values.keys().asSequence().associateWith { values.getString(it) }
        } else text.lineSequence().filter { it.isNotBlank() }.associate {
            require(it.contains('=')); it.substringBefore('=').trim() to it.substringAfter('=').trim()
        }
        require(mappings.isNotEmpty() && mappings.keys.none { it.isEmpty() })
        return ImageExtra(id, name, kind = kind, mappings = mappings)
    }
}
