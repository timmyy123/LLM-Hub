package com.llmhub.llmhub.utils

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.util.Log
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.isLfm3Omni
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A video for a vision model in AI Chat, sampled on the phone (phones have no ffmpeg): frames at a fixed rate from the
 * start of the video, upright and scaled, and optionally its soundtrack.
 * - llama.cpp (GGUF): [writeRaw] writes the "LHVID001" file that the voice core's lhv_raw_video_decoder hands to mtmd,
 *   which lays the frames out in its model's video template (LFM3 Omni also hears the soundtrack).
 * - LiteRT-LM (Gemma 4, Gemma 3n): its released API has no video type, so [sampleFrames] gives the frames as images.
 */
object VideoSampler {
    private const val TAG = "VideoSampler"

    /** The longest stretch of a video a model sees: its frames must fit the chat's context. */
    const val MAX_SECONDS = 20

    /** A video as its model takes it (LLMModel.takesVideo): images, a soundtrack, or llama.cpp's video file. */
    class ModelVideo(val frames: List<Bitmap>, val audio: ByteArray?, val paths: List<String>)

    /**
     * GGUF: up to [MAX_SECONDS] at 2 frames a second in llama.cpp's video file (LFM3 Omni also gets the soundtrack),
     * from which mtmd picks its model's frames. Gemma 4 / 3n on LiteRT-LM: 1 frame a second as images and the
     * soundtrack as audio. The length is cut so the frames fit the context (about 110 tokens a frame for llama.cpp's
     * small video frames, 256 for a Gemma image).
     */
    /** [hearSound]: the chat's audio switch is on; without it the model gets the frames only. */
    suspend fun forModel(context: Context, uri: Uri, model: LLMModel, hearSound: Boolean): ModelVideo = withContext(Dispatchers.IO) {
        val contextSize = model.contextWindowSize.coerceAtLeast(2048)
        if (model.modelFormat == "gguf") {
            val seconds = ((contextSize - 1536) / 220).coerceIn(2, MAX_SECONDS)
            val frames = sampleFrames(context, uri, 2f, seconds, 512)
            if (frames.isEmpty()) return@withContext ModelVideo(emptyList(), null, emptyList())
            val audio = if (hearSound && model.isLfm3Omni()) soundtrack16k(context, uri, frames.size / 2f) else null
            // One video file at a time in the cache: the previous one is done with.
            context.cacheDir.listFiles { f -> f.name.startsWith("chat_video_") }?.forEach { it.delete() }
            val file = File(context.cacheDir, "chat_video_${System.currentTimeMillis()}.lhvid")
            writeRaw(file, frames, 2f, audio)
            frames.forEach { it.recycle() }
            Log.i(TAG, "Video for ${model.name}: ${file.length() / 1024} KB, soundtrack ${audio?.size ?: 0} samples")
            ModelVideo(emptyList(), null, listOf(file.absolutePath))
        } else {
            val seconds = ((contextSize - 1536) / 260).coerceIn(1, MAX_SECONDS)
            val frames = sampleFrames(context, uri, 1f, seconds, 768)
            val audio = if (hearSound && model.supportsAudio && frames.isNotEmpty()) soundtrackWav(context, uri, frames.size.toFloat()) else null
            Log.i(TAG, "Video for ${model.name}: ${frames.size} frames, soundtrack ${audio != null}")
            ModelVideo(frames, audio, emptyList())
        }
    }

    /** Frames at [fps] over the first [maxSeconds] (at least one), upright, longest side at most [maxSide]. */
    fun sampleFrames(context: Context, uri: Uri, fps: Float, maxSeconds: Int, maxSide: Int): List<Bitmap> {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            val rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            val spanMs = minOf(durationMs, maxSeconds * 1000L)
            val count = maxOf(1, (spanMs / 1000f * fps).toInt())
            val frames = ArrayList<Bitmap>(count)
            var width = 0
            var height = 0
            for (i in 0 until count) {
                val timeUs = (i * 1_000_000.0 / fps).toLong()
                val raw = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                val upright = upright(raw, rotation)
                if (width == 0) {
                    val scale = minOf(1f, maxSide.toFloat() / maxOf(upright.width, upright.height))
                    width = maxOf(1, (upright.width * scale).toInt())
                    height = maxOf(1, (upright.height * scale).toInt())
                }
                // Every frame the same size: the raw file stores one frame size.
                val scaled = if (upright.width == width && upright.height == height) upright
                    else Bitmap.createScaledBitmap(upright, width, height, true)
                if (scaled !== upright) upright.recycle()
                if (upright !== raw && scaled !== raw) raw.recycle()
                frames += scaled
            }
            Log.i(TAG, "Sampled ${frames.size} frames ${width}x$height at $fps fps from ${durationMs / 1000f} s")
            frames
        } catch (e: Exception) {
            Log.e(TAG, "Could not sample the video", e)
            emptyList()
        } finally {
            retriever.release()
        }
    }

    /** The video's soundtrack as 16 kHz mono floats, cut to [seconds]; null without one. */
    suspend fun soundtrack16k(context: Context, uri: Uri, seconds: Float): FloatArray? {
        val wav = AudioConversionUtils.convertUriToFloat32Wav(context, uri) ?: return null
        val pcm = AudioConversionUtils.float32WavToFloats(wav)
        val keep = minOf(pcm.size, (seconds * 16000).toInt())
        return if (keep <= 0) null else pcm.copyOf(keep)
    }

    /** The video's soundtrack as a float32 WAV (the chat's audio input), cut to [seconds]; null without one. */
    suspend fun soundtrackWav(context: Context, uri: Uri, seconds: Float): ByteArray? {
        val pcm = soundtrack16k(context, uri, seconds) ?: return null
        val data = ByteBuffer.allocate(44 + pcm.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        data.put("RIFF".toByteArray()).putInt(36 + pcm.size * 4).put("WAVE".toByteArray())
        data.put("fmt ".toByteArray()).putInt(16).putShort(3).putShort(1).putInt(16000).putInt(16000 * 4)
            .putShort(4).putShort(32)
        data.put("data".toByteArray()).putInt(pcm.size * 4)
        pcm.forEach { data.putFloat(it) }
        return data.array()
    }

    /** Writes [frames] (all the same size) at [fps] and the optional 16 kHz [audio] as an "LHVID001" file. */
    fun writeRaw(file: File, frames: List<Bitmap>, fps: Float, audio: FloatArray?) {
        require(frames.isNotEmpty())
        val width = frames[0].width
        val height = frames[0].height
        file.outputStream().buffered().use { out ->
            val header = ByteBuffer.allocate(8 + 6 * 4).order(ByteOrder.LITTLE_ENDIAN)
            header.put("LHVID001".toByteArray())
            header.putInt(width).putInt(height).putFloat(fps).putInt(frames.size)
            header.putInt(if (audio != null) 16000 else 0).putInt(audio?.size ?: 0)
            out.write(header.array())
            val pixels = IntArray(width * height)
            val rgb = ByteArray(width * height * 3)
            for (frame in frames) {
                frame.getPixels(pixels, 0, width, 0, 0, width, height)
                for (i in pixels.indices) {
                    val p = pixels[i]
                    rgb[i * 3] = (p shr 16).toByte()
                    rgb[i * 3 + 1] = (p shr 8).toByte()
                    rgb[i * 3 + 2] = p.toByte()
                }
                out.write(rgb)
            }
            if (audio != null) {
                val samples = ByteBuffer.allocate(audio.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                audio.forEach { samples.putFloat(it) }
                out.write(samples.array())
            }
        }
    }

    private fun upright(frame: Bitmap, rotation: Int): Bitmap {
        // Some Android versions return frames as stored, before the video's rotation. A portrait video (90 or 270) whose
        // frame is still landscape is turned upright; 180 can't be told apart from an upright frame, so it is left.
        if ((rotation != 90 && rotation != 270) || frame.height >= frame.width) return frame
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(frame, 0, 0, frame.width, frame.height, matrix, true)
    }
}
