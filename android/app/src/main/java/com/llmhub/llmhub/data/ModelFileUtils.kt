package com.llmhub.llmhub.data

import android.content.Context
import com.llmhub.llmhub.videogen.VideoGenFormats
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

    // Video generation bundles keep every file under its original name (see VideoGenEngine.modelDir).
    if (isVideoGenerationModel() && candidate.isNotBlank()) return candidate
    
    // Determine the appropriate extension based on model format
    val extension = when (modelFormat.lowercase()) {
        "task" -> ".task"
        "litertlm" -> ".litertlm"
        "tflite" -> ".tflite"
        "model" -> ".model"
        "bin" -> ".bin"
        "upscaler_bin" -> ".bin"
        AsrModels.WHISPER_CPP_FORMAT -> ".bin"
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
 * True for LTX-Video models (any runtime format: "ltxv_gguf" for Vulkan/CPU, "ltxv_qnn" / "ltxv_litert" for the NPU).
 * These are always multi-file bundles stored in filesDir/models/<sanitized name>/.
 */
fun LLMModel.isVideoGenerationModel(): Boolean =
    category == VideoGenFormats.CATEGORY ||
        modelFormat == VideoGenFormats.GGUF ||
        modelFormat == VideoGenFormats.QNN ||
        modelFormat == VideoGenFormats.LITERT ||
        modelFormat == VideoGenFormats.SANA

/** Directory that holds a multi-file model bundle (same sanitizing rule as ModelDownloader). */
fun LLMModel.bundleDirectory(context: Context): File =
    File(File(context.filesDir, "models"), name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), ""))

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
 * GGUF vision models require an external mmproj file for image input in GenieX VLM mode. LFM3 speech models
 * (LFM3 Audio / Omni) need theirs to hear and speak.
 */
fun LLMModel.requiresExternalVisionProjector(): Boolean {
    return modelFormat.equals("gguf", ignoreCase = true) && (supportsVision || isLfm3Speech())
}

/**
 * Returns true only when every file declared by a model is present and non-empty.
 *
 * Multi-file models are stored in a model-specific directory by ModelDownloader.
 * Checking only the primary file is unsafe: older app versions may have downloaded
 * that file before the rest of the model bundle was added to the manifest.
 */
fun LLMModel.hasCompleteDownloadedBundle(context: Context): Boolean {
    if (com.llmhub.llmhub.debug.ScreenshotHooks.isMockModel(name)) return true // debug screenshot mock: nothing on disk
    if (name == PocketTtsModel.NAME) return PocketTtsModel.isComplete(context)
    if (SupertonicModel.isModel(name)) return SupertonicModel.isComplete(context, name)
    if (PinnedBundles.isPinned(name)) return PinnedBundles.isComplete(context, name)
    val modelsDir = File(context.filesDir, "models")
    val targetDir = if (additionalFiles.isNotEmpty() || isVideoGenerationModel()) {
        val safeName = name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
        File(modelsDir, safeName)
    } else {
        modelsDir
    }

    val primaryFile = File(targetDir, localFileName())
    if (!primaryFile.isFile || !isModelFileValid(primaryFile, modelFormat)) return false

    val additional = additionalFiles.map { urlOrPath ->
        val fileName = urlOrPath.substringAfterLast('/').substringBefore('?').substringBefore('#')
        if (fileName.isBlank()) return false
        File(targetDir, fileName)
    }
    if (additional.any { !it.isFile || it.length() <= 0L }) return false

    val downloadedBytes = primaryFile.length() + additional.sumOf { it.length() }
    return sizeBytes <= 0L || downloadedBytes >= (sizeBytes * 0.98).toLong()
}

/**
 * Mirrors GeniexInferenceService mmproj lookup logic to determine if vision can be enabled.
 */
fun LLMModel.hasDownloadedVisionProjector(context: Context): Boolean {
    if (!requiresExternalVisionProjector()) return true
    if (com.llmhub.llmhub.debug.ScreenshotHooks.isMockModel(name)) return true // debug screenshot mock: nothing on disk

    val modelsDir = File(context.filesDir, "models")
    val modelDirName = name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
    val modelDir = File(modelsDir, modelDirName)

    // 1) If this is an imported model and additionalFiles are defined (e.g. HuggingFace search import)
    if (additionalFiles.isNotEmpty()) {
        for (urlOrPath in additionalFiles) {
            val fileName = urlOrPath.substringAfterLast('/').substringBefore('?').substringBefore('#')
            if (File(modelDir, fileName).exists() || File(modelsDir, fileName).exists() ||
                File(modelDir, urlOrPath).exists() || File(modelsDir, urlOrPath).exists()) {
                return true
            }
        }
    }

    // 2) Check if any mmproj / projector exists in the model-specific directory
    if (modelDir.exists() && modelDir.isDirectory) {
        val projInDir = modelDir.listFiles { _, name ->
            name.endsWith(".gguf", ignoreCase = true) &&
                (name.contains("mmproj", ignoreCase = true) || name.contains("projector", ignoreCase = true))
        }
        if (!projInDir.isNullOrEmpty()) return true
    }

    // 3) Fallback: look for known projector entries in ModelData (for bundled/catalog models)
    val compatibleProjectors = ModelData.models.filter { candidate ->
        candidate.modelFormat.equals("gguf", ignoreCase = true) &&
            candidate.name.contains("Projector", ignoreCase = true) &&
            normalizeVisionPairBaseName(candidate.name) == normalizeVisionPairBaseName(name)
    }

    if (compatibleProjectors.isNotEmpty()) {
        val found = compatibleProjectors.any { projector ->
            val projectorFileName = projector.localFileName()
            File(modelDir, projectorFileName).exists() || File(modelsDir, projectorFileName).exists()
        }
        if (found) return true
    }

    // 4) Check root models directory for any matching projector file
    val rootProj = modelsDir.listFiles { _, name ->
        name.endsWith(".gguf", ignoreCase = true) &&
            (name.contains("mmproj", ignoreCase = true) || name.contains("projector", ignoreCase = true))
    }
    if (!rootProj.isNullOrEmpty()) {
        val modelCore = name.lowercase().replace(" ", "").replace(Regex("[^a-z0-9]"), "")
        return rootProj.any { f ->
            val fCore = f.nameWithoutExtension.lowercase().replace("mmproj", "").replace("projector", "").replace("vision", "").replace(Regex("[^a-z0-9]"), "")
            fCore.isNotEmpty() && (modelCore.contains(fCore) || fCore.contains(modelCore))
        }
    }

    return false
}

/**
 * True when [fileName] is the download of a catalog vision projector for a different catalog model
 * family (e.g. an LFM-2.5 VL projector seen while loading LFM3 VL 2B). Both families use 2048-wide
 * embeddings, so the wrong projector can load without an error and garble image input instead.
 * Imported models keep matching any projector by file name.
 */
fun LLMModel.isOtherCatalogModelsProjector(fileName: String): Boolean {
    if (source == "Custom" || ModelData.models.none { it.name == name }) return false
    // Several families ship a projector under the same file name (Gemma 4 12B, 26B-A4B and 31B all use
    // mmproj-F16.gguf), so the file is another model's only when none of its catalog owners is this model's family.
    val owners = ModelData.models.filter { candidate ->
        candidate.modelFormat.equals("gguf", ignoreCase = true) &&
            candidate.name.contains("Projector", ignoreCase = true) &&
            candidate.localFileName().equals(fileName, ignoreCase = true)
    }
    if (owners.isEmpty()) return false
    val family = normalizeVisionPairBaseName(name)
    return owners.none { normalizeVisionPairBaseName(it.name) == family }
}

private fun normalizeVisionPairBaseName(modelName: String): String {
    return modelName
        .substringBefore(" (")
        .replace("Vision Projector", "", ignoreCase = true)
        .replace("Projector", "", ignoreCase = true)
        .trim()
        .lowercase()
}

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
    // Handle image_generator models specially (multi-file format)
    else if (model.modelFormat == "image_generator") {
        val imageGenDir = File(context.filesDir, "image_generator/bins")
            if (imageGenDir.exists() && imageGenDir.isDirectory) {
            val files = imageGenDir.listFiles() ?: emptyArray()
            val fileCount = files.filter { it.length() > 0 }.size
            val totalDownloaded = files.sumOf { it.length() }

            if (fileCount > 0) {
                android.util.Log.d("ModelDownloadViewModel", "[loadModels:image_gen] dir=${imageGenDir.absolutePath} fileCount=$fileCount totalDownloaded=$totalDownloaded model.sizeBytes=${model.sizeBytes}")
                // The manifest fetch that used to sit here always failed on the main thread, so
                // the size check was the only one in use; it stays that way off the main thread.
                val completeEnough = model.sizeBytes > 0 && totalDownloaded >= (model.sizeBytes * 0.95).toLong()

                if (completeEnough) {
                    model.copy(
                        isDownloaded = true,
                        isDownloading = false,
                        downloadProgress = 1f,
                        downloadedBytes = totalDownloaded,
                        totalBytes = totalDownloaded
                    )
                } else {
                    // Partial download: if total size unknown, set a small positive
                    // progress so the UI treats this as a resumable partial instead
                    // of showing the full "Download" button.
                    val progress = if (model.sizeBytes > 0) {
                        (totalDownloaded.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
                    } else 0.0001f
                    model.copy(
                        isDownloaded = false,
                        isDownloading = false,
                        downloadProgress = progress,
                        downloadedBytes = totalDownloaded,
                        totalBytes = if (model.sizeBytes > 0) model.sizeBytes else null
                    )
                }
            } else {
                model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
            }
        } else {
            model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
        }
    } else if ((model.modelFormat == "onnx") && model.additionalFiles.isNotEmpty()) {
        // ONNX models with additional files (tokenizer, data files, TFLite files, etc.)
        val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
        val onnxModelDir = File(modelsDir, modelDirName)
        
        if (onnxModelDir.exists() && onnxModelDir.isDirectory) {
            val files = onnxModelDir.listFiles() ?: emptyArray()
            val fileCount = files.filter { it.length() > 0 }.size
            val totalDownloaded = files.sumOf { it.length() }
            
            // Expected file count = 1 main file + additionalFiles count
            val expectedFileCount = 1 + model.additionalFiles.size
            
            if (fileCount > 0) {
                android.util.Log.d("ModelDownloadViewModel", "[loadModels:onnx] dir=${onnxModelDir.absolutePath} fileCount=$fileCount totalDownloaded=$totalDownloaded expectedFileCount=$expectedFileCount")
                
                // Check if we have all expected files AND if the size is close to expected
                val completeEnough = if ((com.llmhub.llmhub.data.SupertonicModel.isModel(model.name) || model.name == com.llmhub.llmhub.data.PocketTtsModel.NAME || com.llmhub.llmhub.data.PinnedBundles.isPinned(model.name))) model.hasCompleteDownloadedBundle(context)
                else fileCount >= expectedFileCount && (model.sizeBytes <= 0 || totalDownloaded >= (model.sizeBytes * 0.98).toLong())
                
                if (completeEnough) {
                    model.copy(
                        isDownloaded = true,
                        isDownloading = false,
                        downloadProgress = 1f,
                        downloadedBytes = totalDownloaded,
                        totalBytes = totalDownloaded,
                        sizeBytes = totalDownloaded
                    )
                } else {
                    // Partial download
                    val progress = if (model.sizeBytes > 0) {
                        (totalDownloaded.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
                    } else 0.0001f
                    model.copy(
                        isDownloaded = false,
                        isDownloading = false,
                        downloadProgress = progress,
                        downloadedBytes = totalDownloaded,
                        totalBytes = if (model.sizeBytes > 0) model.sizeBytes else null
                    )
                }
            } else {
                model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
            }
        } else {
            model.copy(isDownloaded = false, isDownloading = false, downloadProgress = 0f, downloadedBytes = 0, totalBytes = model.sizeBytes)
        }
    } else if (((model.modelFormat == "gguf" || model.modelFormat == "tflite") && model.additionalFiles.isNotEmpty()) ||
        (model.category == "music_generation" && model.additionalFiles.isNotEmpty()) ||
        model.isVideoGenerationModel()) {
        // GGUF or TFLite models with additional files, music bundles (ModelDownloader keeps every music model with
        // extra files in its own folder, Magenta's .bin files too) and video generation bundles (ltxv_gguf / ltxv_qnn)
        val modelDirName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
        val modelDir = File(modelsDir, modelDirName)
        if (!modelDir.exists()) modelDir.mkdirs()
        val primaryFile = File(modelDir, model.localFileName())

        // Calculate total size of all files found on disk (within model dir)
        var totalFoundBytes = if (primaryFile.isFile) primaryFile.length() else 0L
        var allFilesFound = primaryFile.isFile && primaryFile.length() > 0L

        // Check additional files
        val baseUrl = model.url.substringBefore("?").substringBeforeLast("/") + "/"
        for (fileUrlOrPath in model.additionalFiles) {
            val fileUrl = if (fileUrlOrPath.startsWith("http")) fileUrlOrPath else baseUrl + fileUrlOrPath
            val fileName = fileUrl.substringAfterLast("/").substringBefore("?")
            val file = File(modelDir, fileName)
            if (file.isFile && file.length() > 0L) {
                totalFoundBytes += file.length()
                android.util.Log.d("ModelDownloadViewModel", "Found additional file in model dir: ${fileName} (${file.length()} bytes)")
            } else {
                android.util.Log.d("ModelDownloadViewModel", "Missing additional file in model dir: ${fileName}")
                allFilesFound = false
            }
        }

        val sizeKnown = model.sizeBytes > 0
        // 98% threshold to account for minor size differences or overhead
        val completeEnough = allFilesFound && (!sizeKnown || totalFoundBytes >= (model.sizeBytes * 0.98).toLong())

        if (completeEnough) {
            model.copy(
                isDownloaded = true,
                isDownloading = false,
                sizeBytes = totalFoundBytes, // Use actual size
                downloadProgress = 1f,
                downloadedBytes = totalFoundBytes,
                totalBytes = totalFoundBytes
            )
        } else {
            val progress = if (sizeKnown) (totalFoundBytes.toFloat() / model.sizeBytes).coerceIn(0f, 1f) else -1f
            model.copy(
                isDownloaded = false,
                isDownloading = false,
                downloadProgress = progress,
                downloadedBytes = totalFoundBytes,
                totalBytes = if (sizeKnown) model.sizeBytes else null
            )
        }
    } else if (com.llmhub.llmhub.data.SingleTfliteModels.handles(model)) {
        // Object Eraser and Background Remover models: finished files live in <tool folder>/<safe name>/model.tflite,
        // a partial download stays in models/<file name> until it is complete.
        val modelFile = com.llmhub.llmhub.data.SingleTfliteModels.modelFile(context, model)
        val partial = com.llmhub.llmhub.data.SingleTfliteModels.downloadFile(context, model)
        if (modelFile.isFile && modelFile.length() > 0) {
            val fileSize = modelFile.length()
            model.copy(
                isDownloaded = true,
                isDownloading = false,
                downloadProgress = 1f,
                downloadedBytes = fileSize,
                totalBytes = fileSize,
                sizeBytes = fileSize
            )
        } else {
            val partialBytes = if (partial.isFile) partial.length() else 0L
            model.copy(
                isDownloaded = false,
                isDownloading = false,
                downloadProgress = if (partialBytes > 0 && model.sizeBytes > 0) (partialBytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f) else 0f,
                downloadedBytes = partialBytes,
                totalBytes = if (partialBytes > 0 && model.sizeBytes > 0) model.sizeBytes else null
            )
        }
    } else if (model.category == "image_upscale") {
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
