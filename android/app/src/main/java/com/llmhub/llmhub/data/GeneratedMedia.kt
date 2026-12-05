package com.llmhub.llmhub.data

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.core.content.FileProvider
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import java.io.File

/**
 * The music, videos and images the generators made, for Settings > Storage: where they are, listing them with cheap
 * details, and saving them to the device's Music, Movies and Pictures (the same MediaStore folders the generators use).
 */
object GeneratedMedia {
    enum class Type { AUDIO, VIDEO, IMAGE }

    /** One generated file. [durationMs] for audio and video, [width] and [height] for images and videos, when known. */
    data class MediaFile(
        val file: File,
        val type: Type,
        val modified: Long,
        val bytes: Long,
        val durationMs: Long? = null,
        val width: Int? = null,
        val height: Int? = null
    ) {
        val name: String get() = file.name
    }

    private const val TAG = "GeneratedMedia"

    /** Images the Image Generator and Image Upscale made (written by [keepImage]). */
    const val IMAGES_DIR = "generated_images"

    /** Videos VideoGenEngine writes (sana_*.mp4, ltxv_*.mp4). */
    const val VIDEOS_DIR = "generated_videos"

    /**
     * Music Generator's output folders in cache/: MusicGeneratorBackend writes magenta_*, stableaudio3_*, soundgen_*
     * and soundgenhd_*.wav there, MagentaLiveService its live_*.wav recordings. Every WAV in them is a finished piece.
     */
    val MUSIC_CACHE_DIRS = listOf("stableaudio3", "magenta_rt2", "soundgen", "soundgenhd", "soundgenhd_long")

    private val AUDIO_EXTENSIONS = setOf("wav", "m4a", "mp3", "ogg", "flac", "aac")
    private val VIDEO_EXTENSIONS = setOf("mp4", "webm", "3gp", "mkv")
    private val IMAGE_EXTENSIONS = setOf("png", "jpg", "jpeg", "webp")

    private val keepScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    fun folders(context: Context, type: Type): List<File> = when (type) {
        Type.AUDIO -> MUSIC_CACHE_DIRS.map { File(context.cacheDir, it) }
        Type.VIDEO -> listOf(File(context.filesDir, VIDEOS_DIR))
        Type.IMAGE -> listOf(File(context.filesDir, IMAGES_DIR))
    }

    /**
     * Keeps a copy of a generated image in files/generated_images so Settings > Storage lists it. Written in the
     * background (PNG compression of a large image takes a moment) into a temporary name first, so a half-written
     * file is never listed. [jpeg] for very large results (Image Upscale), as that feature saves them.
     */
    fun keepImage(context: Context, bitmap: Bitmap, prefix: String, jpeg: Boolean = false) {
        val appContext = context.applicationContext
        keepScope.launch {
            runCatching {
                val dir = File(appContext.filesDir, IMAGES_DIR).apply { mkdirs() }
                val name = "${prefix}_${System.currentTimeMillis()}." + if (jpeg) "jpg" else "png"
                val temp = File(dir, "$name.tmp")
                temp.outputStream().buffered().use { out ->
                    val ok = if (jpeg) bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)
                    else bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                    check(ok) { "Could not encode the image" }
                }
                if (!temp.renameTo(File(dir, name))) temp.delete()
            }.onFailure { Log.w(TAG, "Could not keep a generated image", it) }
        }
    }

    private fun typeOf(file: File): Type? = when (file.extension.lowercase()) {
        in AUDIO_EXTENSIONS -> Type.AUDIO
        in VIDEO_EXTENSIONS -> Type.VIDEO
        in IMAGE_EXTENSIONS -> Type.IMAGE
        else -> null
    }

    /**
     * The finished files of [type], newest first. [known] holds files listed before: their details are reused when
     * the file has not changed, so a list is only read once. Call off the main thread.
     */
    fun list(context: Context, type: Type, known: Map<String, MediaFile> = emptyMap()): List<MediaFile> {
        // Magenta's live session is still writing its newest recording.
        val liveActive = type == Type.AUDIO && com.llmhub.llmhub.service.MagentaLiveService.state.value.active
        val files = folders(context, type).flatMap { dir ->
            dir.listFiles()?.filter { it.isFile && typeOf(it) == type && it.length() > 44L }.orEmpty()
        }
        val newestLive = if (liveActive) files.filter { it.name.startsWith("live_") }.maxByOrNull { it.lastModified() } else null
        return files.filter { it != newestLive }.map { file ->
            val modified = file.lastModified()
            val bytes = file.length()
            known[file.path]?.takeIf { it.modified == modified && it.bytes == bytes } ?: details(file, type, modified, bytes)
        }.sortedByDescending { it.modified }
    }

    private fun details(file: File, type: Type, modified: Long, bytes: Long): MediaFile = when (type) {
        Type.IMAGE -> {
            val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            runCatching { BitmapFactory.decodeFile(file.path, options) }
            MediaFile(file, type, modified, bytes, width = options.outWidth.takeIf { it > 0 }, height = options.outHeight.takeIf { it > 0 })
        }
        else -> {
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(file.path)
                fun number(key: Int) = retriever.extractMetadata(key)?.toLongOrNull()
                MediaFile(
                    file, type, modified, bytes,
                    durationMs = number(MediaMetadataRetriever.METADATA_KEY_DURATION),
                    width = if (type == Type.VIDEO) number(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toInt() else null,
                    height = if (type == Type.VIDEO) number(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toInt() else null
                )
            } catch (e: Exception) {
                MediaFile(file, type, modified, bytes)
            } finally {
                runCatching { retriever.release() }
            }
        }
    }

    fun mimeType(file: File): String = when (file.extension.lowercase()) {
        "wav" -> "audio/wav"
        "m4a", "aac" -> "audio/mp4"
        "mp3" -> "audio/mpeg"
        "ogg" -> "audio/ogg"
        "flac" -> "audio/flac"
        "mp4" -> "video/mp4"
        "webm" -> "video/webm"
        "3gp" -> "video/3gpp"
        "mkv" -> "video/x-matroska"
        "png" -> "image/png"
        "jpg", "jpeg" -> "image/jpeg"
        "webp" -> "image/webp"
        else -> "application/octet-stream"
    }

    /** A share sheet for [file] through the app's FileProvider, or null when the file cannot be shared. */
    fun shareIntent(context: Context, file: File, chooserTitle: String): Intent? = try {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = mimeType(file)
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        Intent.createChooser(send, chooserTitle)
    } catch (e: Exception) {
        Log.e(TAG, "Could not share ${file.name}", e)
        null
    }

    /** Music Generator's save: Music/LLMHub. */
    fun saveAudio(context: Context, source: File): Boolean = saveToMediaStore(
        context, source,
        collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) MediaStore.Audio.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        else MediaStore.Audio.Media.EXTERNAL_CONTENT_URI,
        relativePath = Environment.DIRECTORY_MUSIC + "/LLMHub",
        displayName = "LLMHub_Music_${System.currentTimeMillis()}.${source.extension.ifEmpty { "wav" }}"
    )

    /** Video Generator's save: Movies/LLM Hub. */
    fun saveVideo(context: Context, source: File): Boolean = saveToMediaStore(
        context, source,
        collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        else MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
        relativePath = Environment.DIRECTORY_MOVIES + "/LLM Hub",
        displayName = "LLMHub_Video_${System.currentTimeMillis()}.${source.extension.ifEmpty { "mp4" }}"
    )

    /** An image file into Pictures, in the folder of the feature that made it (Image Generator: LLM-Hub, Image Upscale: LLM Hub). */
    fun saveImage(context: Context, source: File): Boolean {
        val upscaled = source.name.startsWith("upscaled_")
        return saveToMediaStore(
            context, source,
            collection = MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            relativePath = Environment.DIRECTORY_PICTURES + if (upscaled) "/LLM Hub" else "/LLM-Hub",
            displayName = (if (upscaled) "upscaled_" else "IMG_") + "${System.currentTimeMillis()}.${source.extension}"
        )
    }

    /** Copies [file] into the device's Music, Movies or Pictures. Call off the main thread. */
    fun saveToDevice(context: Context, file: MediaFile): Boolean = when (file.type) {
        Type.AUDIO -> saveAudio(context, file.file)
        Type.VIDEO -> saveVideo(context, file.file)
        Type.IMAGE -> saveImage(context, file.file)
    }

    private fun saveToMediaStore(context: Context, source: File, collection: Uri, relativePath: String, displayName: String): Boolean {
        if (!source.isFile) return false
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
            put(MediaStore.MediaColumns.MIME_TYPE, mimeType(source))
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
        }
        val resolver = context.contentResolver
        val uri = try {
            resolver.insert(collection, values)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to create MediaStore entry", e)
            null
        } ?: return false
        return try {
            resolver.openOutputStream(uri)?.use { output -> source.inputStream().use { it.copyTo(output) } }
                ?: error("Could not open MediaStore output")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
            }
            true
        } catch (e: Throwable) {
            resolver.delete(uri, null, null)
            Log.e(TAG, "Failed to save ${source.name}", e)
            false
        }
    }
}
