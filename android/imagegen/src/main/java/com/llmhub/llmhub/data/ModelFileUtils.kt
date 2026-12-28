package com.llmhub.llmhub.data

import android.content.Context
import java.io.File

/**
 * Returns a stable filename to store the downloaded model for this LLMModel.
 * Supports both GGUF and MediaPipe .task formats based on the modelFormat field.
 * Prefer the last path segment of the URL (without query parameters) so that
 * future renames of the model's user-visible name do **not** break the
 * detection logic.
 */
fun LLMModel.localFileName(): String {
    val candidate = url.substringAfterLast('/')
        .substringBefore('?')
        .substringBefore('#')

    // Determine the appropriate extension based on model format
    val extension = when (modelFormat.lowercase()) {
        "task" -> ".task"
        "litertlm" -> ".litertlm"
        "tflite" -> ".tflite"
        "model" -> ".model"
        "bin" -> ".bin"
        "upscaler_bin" -> ".bin"
        "gguf" -> ".gguf"
        "onnx" -> ".onnx"
        else -> ".gguf" // Default fallback
    }
    
    // Use URL-derived filename if available, otherwise create from model name
    return if (candidate.isNotBlank() && !candidate.endsWith("/")) {
        // If the URL already has the correct extension, use it as-is
        if (candidate.endsWith(extension)) {
            candidate
        } else {
            // Replace any existing extension with the correct one
            val nameWithoutExt = candidate.substringBeforeLast('.')
            "${nameWithoutExt}${extension}"
        }
    } else {
        // Fallback to sanitized model name with appropriate extension
        "${name.replace(" ", "_").replace("[^a-zA-Z0-9_-]".toRegex(), "")}${extension}"
    }
}

/**
 * True for this model's own file or a partial download of it (`.part`, `.tmp`).
 * A longer sibling such as `embeddinggemma-2-740m_Qualcomm_SM8550.litertlm` must not
 * count as `embeddinggemma-2-740m.litertlm`.
 */
fun LLMModel.matchesOwnModelFile(fileName: String): Boolean {
    val local = localFileName()
    if (fileName == local) return true
    val base = local.substringBeforeLast('.')
    if (!fileName.startsWith("$base.")) return false
    return base.endsWith(".en") || !fileName.contains(".en")
} 

/** Where a single-file download is written until it is complete (ModelDownloader), next to the model's file. */
fun File.partialDownload(): File = File(parentFile, "$name.part")

/**
 * This catalog model's downloaded or partly downloaded state, read from its files: complete bundles, and the bytes of
 * a download that was paused or cut off (resume after the app was killed). Used by AI Models for models whose download
 * was started, and once for every model to build DownloadedModelsRecord (first launch, Settings > Sync).
 */
fun LLMModel.localDownloadState(context: Context): LLMModel {
    val model = this
    val modelsDir = File(context.filesDir, "models")
    // Handle Stable Diffusion NPU models (QNN format)
    return if (model.modelFormat == "qnn_npu") {
        val sdModelsDir = File(context.filesDir, "sd_models")
        // Check in model-specific folder
        val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))
        val isDownloaded = sdModelExists(modelTargetDir, "qnn")
        if (isDownloaded) {
            model.copy(
                isDownloaded = true,
                isDownloading = false,
                downloadProgress = 1f,
                downloadedBytes = model.sizeBytes,
                totalBytes = model.sizeBytes
            )
        } else {
            // Detect partial ZIPs stored in files/sd_downloads to allow resume after kill
            val sdTempFiles = File(context.filesDir, "sd_downloads")
            var partialBytes = 0L
            if (sdTempFiles.exists() && sdTempFiles.isDirectory) {
                val base = model.name.replace(" ", "_")
                val found = sdTempFiles.listFiles()?.firstOrNull { it.name.startsWith(base) && it.name.endsWith(".zip") }
                if (found != null) partialBytes = found.length()
            }

            val progress = if (model.sizeBytes > 0 && partialBytes > 0) {
                (partialBytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
            } else 0f

            model.copy(isDownloaded = false, isDownloading = false, downloadProgress = progress, downloadedBytes = partialBytes, totalBytes = model.sizeBytes)
        }
    }
    // Handle Stable Diffusion CPU models (MNN format)
    else if (model.modelFormat == "mnn_cpu") {
        val sdModelsDir = File(context.filesDir, "sd_models")
        // Check in model-specific folder
        val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))
        val isDownloaded = sdModelExists(modelTargetDir, "mnn")
        if (isDownloaded) {
            model.copy(
                isDownloaded = true,
                isDownloading = false,
                downloadProgress = 1f,
                downloadedBytes = model.sizeBytes,
                totalBytes = model.sizeBytes
            )
        } else {
            // Detect partial ZIPs stored in files/sd_downloads to allow resume after kill
            val sdTempFiles = File(context.filesDir, "sd_downloads")
            var partialBytes = 0L
            if (sdTempFiles.exists() && sdTempFiles.isDirectory) {
                val base = model.name.replace(" ", "_")
                val found = sdTempFiles.listFiles()?.firstOrNull { it.name.startsWith(base) && it.name.endsWith(".zip") }
                if (found != null) partialBytes = found.length()
            }

            val progress = if (model.sizeBytes > 0 && partialBytes > 0) {
                (partialBytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
            } else 0f

            model.copy(isDownloaded = false, isDownloading = false, downloadProgress = progress, downloadedBytes = partialBytes, totalBytes = model.sizeBytes)
        }
    }
    // Per-SoC LiteRT Stable Diffusion builds: plain files in sd_models/<model name>/
    else if (model.modelFormat == "litert_npu") {
        val (bytes, complete) = liteRtSdState(context, model)
        model.copy(
            isDownloaded = complete,
            isDownloading = false,
            downloadProgress = if (complete) 1f else if (model.sizeBytes > 0) (bytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f) else 0f,
            downloadedBytes = if (complete) model.sizeBytes else bytes,
            totalBytes = model.sizeBytes
        )
    }
    else if (model.category == "image_upscale") {
        val upscalerModelsDir = File(context.filesDir, "upscaler_models")
        val safeName = model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")
        val targetFileName = if (model.modelFormat == "tflite" || model.localFileName().endsWith(".tflite")) {
            "upscaler.tflite"
        } else {
            "upscaler.bin"
        }
        val modelFile = File(upscalerModelsDir, "$safeName/upscaler.tflite").takeIf { it.exists() }
            ?: File(upscalerModelsDir, "$safeName/upscaler.bin").takeIf { it.exists() }
            ?: File(upscalerModelsDir, "$safeName/${model.localFileName()}").takeIf { it.exists() }
            ?: File(upscalerModelsDir, "$safeName/$targetFileName")
        val downloaded = modelFile.exists() && modelFile.length() > 0
        val fileSize = if (downloaded) modelFile.length() else 0L
        model.copy(
            isDownloaded = downloaded,
            isDownloading = false,
            downloadProgress = if (downloaded) 1f else 0f,
            downloadedBytes = fileSize,
            totalBytes = if (downloaded) fileSize else null,
            sizeBytes = if (downloaded) fileSize else model.sizeBytes
        )
    } else {
        // Regular single-file models
        val primaryFile = File(modelsDir, model.localFileName())
        val legacyFile = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")

        if (!primaryFile.exists() && legacyFile.exists()) {
            legacyFile.renameTo(primaryFile)
        }

        // Prefer the canonical primary file, but also detect partial/temp files that
        // may have different extensions (e.g., .part, .tmp) by searching for files
        // that start with the base name. This helps detect partial downloads after
        // the app was killed and allow resume.
        var file: File = primaryFile
        if (!file.exists()) {
            val found = modelsDir.listFiles()?.firstOrNull { model.matchesOwnModelFile(it.name) }
            if (found != null) file = found
        }

        if (file.exists()) {
            val sizeKnown = model.sizeBytes > 0
            val completeEnough = sizeKnown && file.length() >= (model.sizeBytes * 0.98).toLong()
            // Only the model's own file name is a finished download; a .part (or other partial) file never is.
            val valid = file == primaryFile && isModelFileValid(file, model.modelFormat)

            if (completeEnough && valid) {
                model.copy(
                    isDownloaded = true,
                    isDownloading = false,
                    sizeBytes = file.length(),
                    downloadProgress = 1f,
                    downloadedBytes = file.length(),
                    totalBytes = file.length()
                )
            } else {
                val progress = if (sizeKnown) (file.length().toFloat() / model.sizeBytes).coerceIn(0f, 1f) else -1f
                model.copy(
                    isDownloaded = false,
                    isDownloading = false,
                    downloadProgress = progress,
                    downloadedBytes = file.length(),
                    totalBytes = if (sizeKnown) model.sizeBytes else null
                )
            }
        } else {
            model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
        }
    }
}

/** Bytes present for a LiteRT SD build and whether every expected file is complete. */
fun liteRtSdState(context: Context, model: LLMModel): Pair<Long, Boolean> {
    val dir = File(File(context.filesDir, "sd_models"), model.name.replace(" ", "_"))
    val bytes = dir.listFiles()?.filter { it.isFile }?.sumOf { it.length() } ?: 0L
    val allFiles = com.llmhub.llmhub.imagegen.StableDiffusionHelper.LITERT_FILES.all { File(dir, it).length() > 0 }
    return bytes to (allFiles && bytes >= model.sizeBytes)
}

/**
 * Check if SD model exists in the given directory or subdirectories
 * @param baseDir The base directory to search (e.g., sd_models)
 * @param modelType "qnn" for QNN models (unet.bin) or "mnn" for MNN models (unet.mnn)
 */
fun sdModelExists(baseDir: File, modelType: String): Boolean {
    if (!baseDir.exists() || !baseDir.isDirectory) return false

    // Accept variants like "unet_qnn.bin" or "unet-qnn.bin" by searching
    // recursively for any file that starts with "unet" and ends with the
    // expected extension. This is more robust across ZIPs that contain a
    // top-level folder or slightly different filenames.
    val expectedExt = if (modelType == "qnn") ".bin" else ".mnn"

    fun search(dir: File, depth: Int): Boolean {
        if (depth > 4 || !dir.exists() || !dir.isDirectory) return false
        dir.listFiles()?.forEach { f ->
            try {
                if (f.isFile) {
                    val name = f.name.lowercase()
                    if (name.startsWith("unet") && name.endsWith(expectedExt)) return true
                } else if (f.isDirectory) {
                    if (search(f, depth + 1)) return true
                }
            } catch (_: Exception) { /* ignore permission issues */ }
        }
        return false
    }

    return search(baseDir, 0)
}
