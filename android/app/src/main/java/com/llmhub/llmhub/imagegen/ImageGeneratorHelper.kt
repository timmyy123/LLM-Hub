package com.llmhub.llmhub.imagegen

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.GeneratedMedia
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.OutputStream

/**
 * Image Generator Helper: loads and runs the Image Generator's models (LiteRT NPU builds and imported checkpoints).
 */
class ImageGeneratorHelper(private val context: Context) {
    private val TAG = "ImageGeneratorHelper"
    private var currentModelType: ModelType? = null
    private var checkpointRuntime: SdCppImageRuntime? = null
    private var liteRt: LiteRtSdClient? = null
    
    suspend fun initialize(modelPath: String? = null, modelType: ModelType? = null, useGpu: Boolean = false): Boolean = withContext(Dispatchers.IO) {
        // Debug screenshot mock mode: the model counts as loaded, nothing is loaded.
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) {
            currentModelType = modelType
            return@withContext true
        }
        try {
            // Check if model is available
            val modelInfo = if (modelPath != null && modelType != null && File(modelPath).exists()) {
                ModelInfo(File(modelPath).name, modelType, File(modelPath).absolutePath, true)
            } else {
                null
            }

            if (modelInfo == null) {
                Log.e(TAG, "No SD model found. Please download a model first.")
                return@withContext false
            }

            checkpointRuntime?.close()
            checkpointRuntime = null
            liteRt?.close()
            liteRt = null
            when (modelInfo.type) {
                ModelType.LITERT_NPU -> {
                    val client = LiteRtSdClient(context)
                    if (!client.load(File(modelInfo.path))) {
                        client.close()
                        return@withContext false
                    }
                    liteRt = client
                }
                ModelType.SDCPP -> {
                    val runtime = SdCppImageRuntime()
                    runtime.load(modelInfo.path, ImageExtrasStore(context).load(), useGpu)
                    checkpointRuntime = runtime
                }
            }
            currentModelType = modelInfo.type
            Log.i(TAG, "ImageGenerator initialized: ${modelInfo.name} (${modelInfo.type})")
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize ImageGenerator: ${e.message}", e)
            false
        }
    }
    
    /** Generates one image and keeps a PNG copy in files/generated_images for Settings > Storage. */
    suspend fun generateImage(
        prompt: String,
        iterations: Int = 28,  // Renamed from 'steps' for API compatibility
        seed: Int = 0,
        width: Int = 256,
        height: Int = 256,
        inputImage: Bitmap? = null,
        denoiseStrength: Float = 0.7f,
        useGpu: Boolean = false
    ): Bitmap? {
        // Debug screenshot mock mode: the mock folder's image.png is the result, nothing runs.
        if (com.llmhub.llmhub.debug.ScreenshotHooks.mockActive()) {
            return withContext(Dispatchers.IO) { com.llmhub.llmhub.debug.ScreenshotHooks.mockBitmap("image.png") }
        }
        return generateBitmap(prompt, iterations, seed, width, height, inputImage, denoiseStrength, useGpu)
            ?.also { GeneratedMedia.keepImage(context, it, "image") }
    }

    private suspend fun generateBitmap(
        prompt: String,
        iterations: Int,
        seed: Int,
        width: Int,
        height: Int,
        inputImage: Bitmap?,
        denoiseStrength: Float,
        useGpu: Boolean
    ): Bitmap? = withContext(Dispatchers.IO) {
        liteRt?.let { return@withContext generateLiteRt(it, prompt, iterations, seed, inputImage) }
        try {
            val extras = ImageExtrasStore(context).load()
            val runtime = checkpointRuntime ?: run {
                Log.e(TAG, "No image model loaded")
                return@withContext null
            }
            runtime.generate(prompt, extras, width, height, iterations, if (seed == 0) -1L else seed.toLong(), inputImage, denoiseStrength)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to generate image: ${e.message}", e)
            null
        }
    }

    /**
     * Fixed 512x512 text-to-image on a LiteRT NPU build; the screen hides image-to-image for these models.
     * Throws with a readable message when the NPU process crashes, which the screen shows as the error.
     */
    private suspend fun generateLiteRt(client: LiteRtSdClient, prompt: String, steps: Int, seed: Int, inputImage: Bitmap?): Bitmap? {
        if (inputImage != null) Log.w(TAG, "LiteRT NPU models have no image encoder; ignoring the input image")
        val extras = ImageExtrasStore(context).load()
        val output = File(context.cacheDir, "litert_sd_output.png").apply { delete() }
        val ok = client.generate(
            extras.translatedPrompt(prompt), extras.translatedPrompt(extras.negativePrompt),
            steps, extras.guidance, if (seed == 0) System.nanoTime() else seed.toLong(), output
        ) { step, total -> Log.d(TAG, "Generation progress: $step/$total") }
        if (!ok && client.crashed) throw IllegalStateException(context.getString(R.string.image_generator_npu_crashed))
        return if (ok) BoundedBitmapDecoder.decodeFile(output.path).also { output.delete() } else null
    }

    /**
     * Save bitmap to gallery
     */
    suspend fun saveImageToGallery(bitmap: Bitmap, title: String): Uri? = withContext(Dispatchers.IO) {
        try {
            val filename = "IMG_${System.currentTimeMillis()}.png"
            val contentValues = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/LLM-Hub")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
            }

            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)

            if (uri != null) {
                resolver.openOutputStream(uri)?.use { stream ->
                    if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream)) {
                        throw Exception("Failed to compress bitmap")
                    }
                }

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    contentValues.clear()
                    contentValues.put(MediaStore.Images.Media.IS_PENDING, 0)
                    resolver.update(uri, contentValues, null, null)
                }
                
                Log.i(TAG, "Image saved to gallery: $uri")
                return@withContext uri
            } else {
                Log.e(TAG, "Failed to create MediaStore entry")
                return@withContext null
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to save image: ${e.message}", e)
            return@withContext null
        }
    }
    
    fun close() {
        try {
            checkpointRuntime?.close()
            checkpointRuntime = null
            liteRt?.close()
            liteRt = null
            currentModelType = null
            Log.i(TAG, "ImageGenerator closed")
        } catch (e: Exception) {
            Log.e(TAG, "Error closing ImageGenerator: ${e.message}", e)
        }
    }
}
