package com.llmhub.llmhub.videogen

import android.util.Base64
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelData
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * The app's own NPU video paths on a MediaTek / Google Tensor phone: the catalog's "ltxv_litert" model for this SoC
 * (default; stable-diffusion.cpp for T5, sampling and the VAE, the transformer chunks on the NPU through LiteRT) or
 * with `-e format sana_litert` the SANA-Video one (Gemma-2 through llama.cpp, chunks and decoder through LiteRT),
 * downloaded into the app's model folder, loaded and run through [VideoGenEngine] as the Video Generator screen does.
 *
 * Device farms limit each test case to 15 minutes, so the ~10 GB download is split over a_..d_; e_generate makes one
 * clip and logs the MP4 as numbered base64 lines (VIDEO_BEGIN / VIDEO_B64 i/n / VIDEO_END) since farms cannot pull
 * files. Downloads resume from partial files and are kept; nothing is deleted.
 */
@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class LtxLiteRtAppVideoDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    // `-e format sana_litert` runs the SANA-Video catalog model instead of LTX-Video.
    private val format = InstrumentationRegistry.getArguments().getString("format") ?: VideoGenFormats.LITERT

    // `-e name 5s` picks the catalog entry whose name contains it (e.g. the 5-second SANA-Video model).
    private val nameFilter = InstrumentationRegistry.getArguments().getString("name")

    private fun model(): LLMModel {
        val model = ModelData.models.firstOrNull { it.modelFormat == format && (nameFilter == null || it.name.contains(nameFilter)) }
        assumeTrue("No $format NPU build for ${android.os.Build.SOC_MODEL}", model != null)
        return model!!
    }

    // `-e mirror https://storage.googleapis.com/<bucket>/hf/` fetches each Hugging Face file from a copy kept at the
    // same path there (Firebase's phones download far faster from Google Cloud Storage than from Hugging Face).
    private val mirror = InstrumentationRegistry.getArguments().getString("mirror")

    // `-e image <url>` starts the clip from that picture (image-to-video), as picking a start image in the app does;
    // `-e end_image <url>` ends it on one, and `-e keyframe <url>@<frame>` (several separated by spaces) passes
    // through pictures at given frames.
    private val image = InstrumentationRegistry.getArguments().getString("image")
    private val endImage = InstrumentationRegistry.getArguments().getString("end_image")
    private val keyframeArgs = InstrumentationRegistry.getArguments().getString("keyframe")
        ?.split(' ')?.filter { it.contains('@') }.orEmpty()

    // Device farms reject ':' in test options, so a Hugging Face path without the scheme also works.
    private fun picture(location: String, name: String): android.graphics.Bitmap {
        val url = if (location.startsWith("http")) location else HF + location.trimStart('/')
        val file = File(context.cacheDir, name)
        download(url, file)
        return checkNotNull(android.graphics.BitmapFactory.decodeFile(file.path)) { "cannot decode $url" }
            .also { log(JSONObject().put("step", "image").put("name", name).put("width", it.width).put("height", it.height)) }
    }

    private fun urls(model: LLMModel) = (listOf(model.url) + model.additionalFiles).map { url ->
        if (mirror == null) url else url.replace(HF, mirror.trimEnd('/') + "/")
    }

    private fun fetch(vararg names: String) {
        val model = model()
        val dir = VideoGenEngine.modelDir(context, model).apply { mkdirs() }
        // No names: every file of the model (whatever is already complete is skipped).
        for (url in urls(model).filter { url -> names.isEmpty() || names.any { url.substringBefore('?').endsWith(it) } }) {
            val target = File(dir, url.substringBefore('?').substringAfterLast('/'))
            val started = System.currentTimeMillis()
            download(url, target)
            log(JSONObject().put("step", "download").put("file", target.name).put("bytes", target.length()).put("ms", System.currentTimeMillis() - started))
        }
    }

    @Test fun a_downloadChunks01() = fetch("chunk0.tflite", "chunk1.tflite")

    @Test fun b_downloadChunks23() = fetch("chunk2.tflite", "chunk3.tflite")

    @Test fun c_downloadTextEncoder() = fetch(".gguf")

    @Test fun d_downloadRest() = fetch()

    @Test fun e_generate() = runBlocking {
        val model = model()
        val engine = VideoGenEngine(context)
        log(JSONObject().put("step", "device").put("model", android.os.Build.MODEL).put("soc", android.os.Build.SOC_MODEL).put("catalog", model.name))
        val loadStarted = System.currentTimeMillis()
        engine.load(model, VideoGenBackend.NPU).getOrThrow()
        log(JSONObject().put("step", "load").put("ms", System.currentTimeMillis() - loadStarted))
        try {
            val prompt = InstrumentationRegistry.getArguments().getString("prompt")
                ?: if (format == VideoGenFormats.SANA) "A red fox trots through fresh snow in a quiet pine forest at sunrise, breath steaming, soft golden light between the trees, the camera tracks alongside at ground level."
                else "A golden retriever puppy runs across a sunny meadow toward the camera, ears flapping, soft afternoon light"
            var lastStep = -1
            // The NPU builds are compiled for one clip shape; use it as the Video Generator screen does.
            val shape = VideoGenEngine.fixedShape(model)
            val start = image?.let { picture(it, "start_image") }
            val end = endImage?.let { picture(it, "end_image") }
            val keyframes = keyframeArgs.mapIndexed { i, arg ->
                VideoKeyframe(picture(arg.substringBeforeLast('@'), "keyframe_$i"), arg.substringAfterLast('@').toInt())
            }
            val base = if (shape == null) VideoGenRequest(prompt = prompt, seed = 42)
                else VideoGenRequest(prompt = prompt, seed = 42, width = shape.first, height = shape.second, numFrames = shape.third)
            val request = base.copy(initImage = start, endImage = end, keyframes = keyframes)
            val result = engine.generate(request) { progress ->
                if (progress is VideoGenProgress.Denoising && progress.step != lastStep) {
                    lastStep = progress.step
                    log(JSONObject().put("step", "denoise").put("i", progress.step).put("of", progress.totalSteps))
                    keepAlive("denoise ${progress.step}/${progress.totalSteps}")
                } else if (progress !is VideoGenProgress.Denoising) {
                    log(JSONObject().put("step", "stage").put("stage", progress.javaClass.simpleName))
                    keepAlive(progress.javaClass.simpleName)
                }
            }.getOrThrow()
            log(JSONObject().put("step", "summary").put("frames", result.frameCount).put("fps", result.fps)
                .put("elapsedMs", result.elapsedMs).put("mp4Bytes", result.videoFile.length()))
            logFile(result.videoFile)
        } finally {
            engine.unload()
        }
    }

    /**
     * Downloads [url] in [SEGMENTS] parallel byte ranges (Firebase's phones get only ~2-3 MB/s per connection from
     * Hugging Face, too slow for the ~10 GB within a test run). Skips a file whose size already matches.
     */
    private fun download(url: String, target: File) {
        val head = (URL(url).openConnection() as HttpURLConnection).apply { requestMethod = "HEAD"; instanceFollowRedirects = true }
        val size = head.contentLengthLong.takeIf { it > 0 } ?: head.getHeaderField("x-linked-size")?.toLongOrNull() ?: -1L
        val finalUrl = head.url.toString()
        head.disconnect()
        if (target.isFile && target.length() == size) return
        val partial = File(target.path + ".part")
        if (size <= 0) {
            URL(url).openStream().use { input -> FileOutputStream(partial).use { input.copyTo(it, 1 shl 20) } }
        } else {
            java.io.RandomAccessFile(partial, "rw").use { it.setLength(size) }
            val step = (size + SEGMENTS - 1) / SEGMENTS
            val errors = java.util.concurrent.ConcurrentLinkedQueue<Throwable>()
            val threads = (0 until SEGMENTS).map { i ->
                Thread {
                    val start = i * step
                    val end = minOf(size, start + step) - 1
                    if (start > end) return@Thread
                    var position = start
                    repeat(5) attempt@{
                        if (position > end) return@attempt
                        runCatching {
                            val c = URL(finalUrl).openConnection() as HttpURLConnection
                            c.setRequestProperty("Range", "bytes=$position-$end")
                            c.connectTimeout = 30_000
                            c.readTimeout = 60_000
                            check(c.responseCode == 206) { "HTTP ${c.responseCode} for a range of ${target.name}" }
                            java.io.RandomAccessFile(partial, "rw").use { out ->
                                out.seek(position)
                                c.inputStream.use { input ->
                                    val buffer = ByteArray(1 shl 20)
                                    while (true) {
                                        val n = input.read(buffer)
                                        if (n < 0) break
                                        out.write(buffer, 0, n)
                                        position += n
                                    }
                                }
                            }
                        }.onFailure { if (it is IllegalStateException) errors += it }
                    }
                    if (position <= end) errors += IllegalStateException("${target.name}: range $start-$end stopped at $position")
                }.apply { start() }
            }
            threads.forEach(Thread::join)
            errors.firstOrNull()?.let { throw it }
        }
        check(size <= 0 || partial.length() == size) { "${target.name}: ${partial.length()} of $size bytes" }
        check(partial.renameTo(target)) { "could not move ${partial.name}" }
    }

    private fun logFile(file: File) {
        val bytes = file.readBytes()
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        val lines = Base64.encodeToString(bytes, Base64.NO_WRAP).chunked(900)
        // Twice, paced: device farm log capture drops lines under load, and the second copy fills the gaps.
        repeat(2) {
            Log.i(TAG, "VIDEO_BEGIN ${file.name} ${bytes.size} $sha ${lines.size}")
            lines.forEachIndexed { i, line ->
                Log.i(TAG, "VIDEO_B64 ${i + 1}/${lines.size} $line")
                if (i % 10 == 9) Thread.sleep(40)
            }
            Log.i(TAG, "VIDEO_END ${file.name}")
        }
    }

    private fun log(report: JSONObject) = Log.i(TAG, "PROBE $report")

    /**
     * An "in progress" instrumentation status (code 2, which test runners ignore) so device farms that stop a test
     * after 15 minutes without runner output (BrowserStack) let a long generation finish.
     */
    private fun keepAlive(what: String) = runCatching {
        InstrumentationRegistry.getInstrumentation().sendStatus(2, android.os.Bundle().apply { putString("progress", what) })
    }

    private companion object {
        const val TAG = "LtxLiteRtApp"
        const val SEGMENTS = 8
        const val HF = "https://huggingface.co/"
    }
}
