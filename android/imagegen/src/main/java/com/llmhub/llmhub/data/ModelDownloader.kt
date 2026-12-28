package com.llmhub.llmhub.data

import io.ktor.client.* // kept for potential future use but NOT used for large downloads
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import java.io.File
import java.io.RandomAccessFile
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import android.util.Log
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.data.isModelFileValid
import org.json.JSONObject

private const val TAG = "ModelDownloader"

data class DownloadStatus(
    val downloadedBytes: Long,
    val totalBytes: Long,
    val downloadSpeedBytesPerSec: Long,
    val isExtracting: Boolean = false
)

class ModelDownloader(
    private val client: HttpClient,
    private val context: android.content.Context,
    private val hfToken: String? = null // optional Hugging Face access token
) {
    /**
     * Validates if the HuggingFace token has access to a specific model by testing a HEAD request
     * to the file itself. This is more accurate than the API for gated/private models.
     * Returns a detailed message about the access status.
     */
    fun validateTokenAccess(repoId: String, fileUrl: String? = null): String {
        return try {
            // If we have the actual file URL, test access directly (most reliable)
            if (!fileUrl.isNullOrBlank()) {
                Log.i(TAG, "Testing token access via HEAD request to file: $fileUrl")

                val url = URL(fileUrl)
                val connection = (url.openConnection() as HttpURLConnection).apply {
                    requestMethod = "HEAD"
                    connectTimeout = 10_000
                    readTimeout = 10_000
                    instanceFollowRedirects = false // Don't auto-follow, we want to see the actual response
                    setRequestProperty("User-Agent", "Mozilla/5.0")
                    if (!hfToken.isNullOrBlank()) {
                        setRequestProperty("Authorization", "Bearer $hfToken")
                        Log.d(TAG, "[validateTokenAccess] Sending Authorization header for HEAD request")
                    }
                }

                val responseCode = connection.responseCode
                Log.d(TAG, "HEAD request response code: $responseCode")
                connection.disconnect()

                val isPubliclyAccessible = if (!hfToken.isNullOrBlank() && (responseCode == 401 || responseCode == 403)) {
                    try {
                        val pubConn = (URL(fileUrl).openConnection() as HttpURLConnection).apply {
                            requestMethod = "HEAD"
                            connectTimeout = 5000
                            readTimeout = 5000
                            instanceFollowRedirects = false
                            setRequestProperty("User-Agent", "Mozilla/5.0")
                        }
                        val pubCode = pubConn.responseCode
                        pubConn.disconnect()
                        pubCode in 200..299 || pubCode == 206 || pubCode in 301..308
                    } catch (_: Exception) {
                        false
                    }
                } else false

                return when (responseCode) {
                    in 200..299, 206 -> {
                        "Token HAS ACCESS to the model file"
                    }
                    401 -> {
                        if (isPubliclyAccessible) {
                            "Model is PUBLIC (accessible without token), but your saved token is INVALID (HTTP 401). The app will download it unauthenticated."
                        } else {
                            "Token is INVALID or REVOKED (HTTP 401).\n" +
                            "Check the token saved in Settings\n" +
                            "Visit: https://huggingface.co/settings/tokens to verify"
                        }
                    }
                    403 -> {
                        if (isPubliclyAccessible) {
                            "Model is PUBLIC (accessible without token), but your saved token is FORBIDDEN (HTTP 403). The app will download it unauthenticated."
                        } else {
                            "Access DENIED (HTTP 403).\n" +
                            "This model may be GATED and require:\n" +
                            "  1. Accepting the license on HuggingFace\n" +
                            "  2. Using a token with sufficient permissions\n" +
                            "Visit: https://huggingface.co/$repoId"
                        }
                    }
                    404 -> {
                        "File not found (HTTP 404).\nCheck: File path/name in model config"
                    }
                    else -> {
                        "HTTP $responseCode - Unexpected response from HuggingFace"
                    }
                }
            }

            // Fallback: Try API endpoint
            val parts = repoId.split("/")
            if (parts.size < 2) {
                return "Invalid repo format. Expected: owner/repo_name"
            }

            Log.i(TAG, "Checking token access via HuggingFace API for repo: $repoId")
            val apiUrl = "https://huggingface.co/api/models/$repoId"

            val url = URL(apiUrl)
            val connection = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "HEAD"
                connectTimeout = 10_000
                readTimeout = 10_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "Mozilla/5.0")
                if (!hfToken.isNullOrBlank()) {
                    setRequestProperty("Authorization", "Bearer $hfToken")
                }
            }

            val responseCode = connection.responseCode
            Log.d(TAG, "API HEAD response code: $responseCode")
            connection.disconnect()

            when (responseCode) {
                in 200..299 -> "Repo exists and token has access"
                401 -> "Token invalid/expired (HTTP 401)"
                403 -> "Access denied - likely gated model (HTTP 403)\nVisit: https://huggingface.co/$repoId to accept license"
                404 -> "Repo not found (HTTP 404) or is private without access"
                else -> "HTTP $responseCode - unclear access status"
            }
        } catch (e: Exception) {
            "Could not validate token: ${e.message}"
        }
    }

    private fun getActiveToken(): String? {
        val custom = com.llmhub.llmhub.viewmodels.ModelDownloadViewModel.getCustomToken(context)
        if (custom.isNotEmpty()) {
            return custom
        }
        return hfToken
    }

    /**
     * Opens an HttpURLConnection with proper redirect handling that preserves Authorization headers.
     * HuggingFace redirects downloads, but Java's default behavior drops auth headers on redirect.
     * This manually follows redirects while re-applying the Authorization header each time.
     * Always attempts unauthenticated download first. If authentication is required (HTTP 401/403,
     * indicating a gated repository or license requirement), it retries using the Hugging Face token.
     */
    private fun openConnectionWithAuthRedirects(
        initialUrl: String,
        rangeStart: Long? = null,
        useToken: Boolean = false
    ): HttpURLConnection {
        var currentUrl = initialUrl
        var redirectCount = 0
        val maxRedirects = 10

        while (redirectCount < maxRedirects) {
            val url = URL(currentUrl)
            val connection = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 15_000
                readTimeout = 60_000
                instanceFollowRedirects = false // Manually handle redirects to preserve auth header
                setRequestProperty("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")

                // Only send HuggingFace token to huggingface.co or hf.co domains.
                // Sending it to a redirected domain (like an AWS S3 pre-signed URL) will cause
                // the S3 strictly-enforced signature verification to fail with a 403 Forbidden.
                val host = url.host ?: ""
                val isHuggingFaceDomain = host == "huggingface.co" || host.endsWith(".huggingface.co") ||
                                          host == "hf.co" || host.endsWith(".hf.co")

                val activeToken = getActiveToken()
                if (useToken && isHuggingFaceDomain && !activeToken.isNullOrBlank()) {
                    setRequestProperty("Authorization", "Bearer $activeToken")
                }
                if (rangeStart != null && rangeStart > 0) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }

            val responseCode = connection.responseCode
            Log.d(TAG, "Connection attempt $redirectCount (useToken=$useToken): HTTP $responseCode from $currentUrl")

            when {
                responseCode in 200..299 || responseCode == 206 -> {
                    // Success - return connection
                    return connection
                }
                responseCode in 301..308 -> {
                    // Redirect - close this connection and follow it
                    val location = connection.getHeaderField("Location")
                    connection.disconnect()
                    if (location == null) {
                        throw RuntimeException("HTTP $responseCode received but no Location header found")
                    }
                    // Handle relative redirects by resolving against current URL
                    val prevUrl = URL(currentUrl)
                    currentUrl = URL(prevUrl, location).toString()
                    redirectCount++
                    Log.d(TAG, "Redirect: $responseCode to $location")
                }
                responseCode == 416 -> {
                    // Range not satisfiable means we already have the whole file.
                    // Let the caller handle this response code.
                    return connection
                }
                else -> {
                    // Error
                    connection.disconnect()

                    // If request failed with 401/403 without token, retry with active token if available
                    // in case the repository is gated and requires authentication/license.
                    val activeToken = getActiveToken()
                    if (!useToken && !activeToken.isNullOrBlank() && (responseCode == 401 || responseCode == 403)) {
                        Log.i(TAG, "HTTP $responseCode without token. Repository appears gated, retrying with token...")
                        try {
                            return openConnectionWithAuthRedirects(initialUrl, rangeStart, useToken = true)
                        } catch (retryEx: Exception) {
                            Log.w(TAG, "Authenticated retry with token failed: ${retryEx.message}")
                            // Fall through to report original/diagnostic error
                        }
                    }

                    // For 403 errors, try to provide diagnostic information
                    val errorMsg = if (responseCode == 403) {
                        try {
                            // Try to extract repo ID from URL (format: https://huggingface.co/owner/repo/resolve/...)
                            val repoMatch = Regex("huggingface\\.co/([^/]+/[^/]+)").find(currentUrl)
                            val repoId = repoMatch?.groupValues?.get(1) ?: "unknown/repo"
                            val diagnostics = validateTokenAccess(repoId, currentUrl)
                            "HTTP 403 Forbidden at URL $currentUrl\n\nDiagnosis:\n$diagnostics"
                        } catch (diagError: Exception) {
                            "HTTP $responseCode at URL $currentUrl (diagnosis failed: ${diagError.message})"
                        }
                    } else {
                        "HTTP $responseCode at URL $currentUrl"
                    }

                    throw RuntimeException("Download failed with $errorMsg")
                }
            }
        }

        throw RuntimeException("Too many redirects (>$maxRedirects) for URL $initialUrl")
    }

    fun downloadModel(model: LLMModel): Flow<DownloadStatus> = flow {
        Log.i(TAG, "Preparing to download model: ${model.name} from ${model.url}")

        // Per-SoC LiteRT Stable Diffusion builds: plain files into sd_models/<model name>/
        if (model.modelFormat == "litert_npu") {
            downloadLiteRtSdModel(model).collect { emit(it) }
            return@flow
        }

        // Handle stable_diffusion models (ZIP extraction) - check by category
        if (model.category == "image_generation") {
            Log.i(TAG, "Routing to Stable Diffusion downloader for: ${model.name}")
            downloadStableDiffusionModel(model).collect { emit(it) }
            return@flow
        }

        val modelsDir = File(context.filesDir, "models")
        if (!modelsDir.exists()) {
            modelsDir.mkdirs()
        }
        val modelFile = File(modelsDir, model.localFileName())
        val legacyFile = File(modelsDir, "${model.name.replace(" ", "_")}.gguf")
        if (!modelFile.exists() && legacyFile.exists()) {
            legacyFile.renameTo(modelFile)
        }

        // The download goes into <file>.part and takes the model's file name only once every byte is there, so a
        // download in progress (or cut off) never looks like a downloaded model: the model lists, the vision projector
        // check and the projector lookup all go by the final name.
        val partFile = modelFile.partialDownload()
        // An older build downloaded into the final name: a file short of the expected size is a partial one.
        if (modelFile.exists() && model.sizeBytes > 0 && modelFile.length() < model.sizeBytes && !partFile.exists()) {
            modelFile.renameTo(partFile)
        }

        // Check for partial file
        var downloadedBytes = if (partFile.exists()) partFile.length() else 0L
        var inferredTotalBytes = if (model.sizeBytes > 0) model.sizeBytes else -1L
        // The size the server reported (some catalog sizes are estimates).
        var totalFromServer = false

        Log.d(TAG, "File check for ${model.name}: exists=${modelFile.exists()}, size=${if (modelFile.exists()) modelFile.length() else 0}, expectedSize=$inferredTotalBytes, path=${modelFile.absolutePath}")

        // If file exists and we know the exact size and it's complete, short-circuit
        if (modelFile.exists() && inferredTotalBytes > 0 && modelFile.length() >= inferredTotalBytes) {
            // Double-check that the file is actually valid by checking if it's not corrupted
            val fileIsValid = try {
                isModelFileValid(modelFile, model.modelFormat)
            } catch (e: Exception) {
                Log.w(TAG, "Error validating model file ${modelFile.absolutePath}: ${e.message}")
                false
            }

            if (fileIsValid) {
                emit(DownloadStatus(inferredTotalBytes, inferredTotalBytes, 0))
                Log.i(TAG, "Model already fully downloaded and validated: ${model.name}")
                return@flow
            } else {
                Log.w(TAG, "Model file exists but is invalid, redownloading: ${model.name}")
                // Delete the invalid file and continue with download
                modelFile.delete()
                downloadedBytes = 0L
            }
        }

        // For unknown totals, emit 0 so UI shows indeterminate
        emit(DownloadStatus(downloadedBytes, if (inferredTotalBytes > 0) inferredTotalBytes else 0L, 0))
        Log.d(TAG, "Start downloading ${model.name} from byte $downloadedBytes")

        val connection = openConnectionWithAuthRedirects(model.url, if (downloadedBytes > 0) downloadedBytes else null)

        val responseCode = connection.responseCode

        // HTTP 416 = "Range Not Satisfiable" - file is already complete
        if (responseCode == 416) {
            connection.disconnect()
            Log.i(TAG, "HTTP 416: File already complete at $downloadedBytes bytes")
            if (partFile.exists()) finishPartialDownload(partFile, modelFile)
            emit(DownloadStatus(downloadedBytes, downloadedBytes, 0))
            return@flow
        }

        if (responseCode !in 200..299 && responseCode != 206) {
            connection.disconnect()
            throw RuntimeException("Download failed with HTTP $responseCode at final URL ${connection.url}")
        }

        // Try to infer total size from headers
        try {
            val contentRange = connection.getHeaderField("Content-Range") // bytes start-end/total
            val contentLength = connection.getHeaderField("Content-Length")?.toLongOrNull()
            if (contentRange != null) {
                val rangePart = contentRange.substringAfter(' ').substringBefore('/') // e.g. bytes 100-999
                val start = rangePart.substringBefore('-').toLongOrNull()
                val total = contentRange.substringAfter('/').toLongOrNull()
                if (total != null && total > 0) { inferredTotalBytes = total; totalFromServer = true }
                if (start != null && start >= 0 && start != downloadedBytes) {
                    Log.w(TAG, "Server resumed at $start but local file is $downloadedBytes. Truncating to $start.")
                    // Truncate local file to server start
                    if (partFile.exists()) {
                        RandomAccessFile(partFile, "rw").use { raf ->
                            raf.setLength(start)
                        }
                    }
                    downloadedBytes = start
                }
            } else if (contentLength != null && contentLength > 0) {
                inferredTotalBytes = if (downloadedBytes > 0 && responseCode == 206) downloadedBytes + contentLength else contentLength
                totalFromServer = true
            }
        } catch (_: Exception) { /* ignore */ }

        // If we attempted resume but got 200 (no Range support), restart from 0
        if (downloadedBytes > 0 && responseCode == 200) {
            Log.w(TAG, "Server ignored Range header. Restarting full download and overwriting partial file.")
            if (partFile.exists()) partFile.delete()
            partFile.parentFile?.mkdirs()
            partFile.createNewFile()
            downloadedBytes = 0L
            emit(DownloadStatus(0, if (inferredTotalBytes > 0) inferredTotalBytes else 0L, 0))
        }

        Log.i(TAG, "Connected. HTTP $responseCode, final URL: ${connection.url}, total=${inferredTotalBytes}")

        var lastEmitTime = System.currentTimeMillis()
        var bytesSinceLastEmit = 0L
        var lastSpeed = 0L

        try {
            connection.inputStream.use { input ->
                // Open output and position at downloadedBytes
                partFile.parentFile?.mkdirs()
                RandomAccessFile(partFile, "rw").use { raf ->
                    raf.seek(downloadedBytes)
                    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                    while (true) {
                        kotlinx.coroutines.currentCoroutineContext().ensureActive()
                        val read = input.read(buffer)
                        if (read == -1) break
                        kotlinx.coroutines.currentCoroutineContext().ensureActive()
                        raf.write(buffer, 0, read)
                        downloadedBytes += read
                        bytesSinceLastEmit += read

                        val currentTime = System.currentTimeMillis()
                        val elapsedTime = currentTime - lastEmitTime
                        val shouldEmit = if (downloadedBytes < 10_000_000) {
                            elapsedTime > 250
                        } else {
                            elapsedTime > 1000
                        }
                        if (shouldEmit) {
                            val speed = if (elapsedTime > 0) (bytesSinceLastEmit * 1000 / elapsedTime) else 0L
                            emit(DownloadStatus(downloadedBytes, if (inferredTotalBytes > 0) inferredTotalBytes else 0L, speed))
                            Log.d(TAG, "Progress ${downloadedBytes}/${inferredTotalBytes} bytes. Speed ${speed} B/s")
                            lastEmitTime = currentTime
                            bytesSinceLastEmit = 0L
                        }
                        if (inferredTotalBytes > 0 && downloadedBytes >= inferredTotalBytes) break
                    }
                }
            }
            // A connection that ended early is not a finished download: it resumes from the .part file next time.
            if (totalFromServer && downloadedBytes < inferredTotalBytes) {
                throw java.io.IOException("Download of ${model.name} ended at $downloadedBytes of $inferredTotalBytes bytes")
            }
            finishPartialDownload(partFile, modelFile)
            val finalTotalBytes = if (inferredTotalBytes > 0) maxOf(inferredTotalBytes, downloadedBytes) else downloadedBytes
            emit(DownloadStatus(downloadedBytes, finalTotalBytes, 0))
            Log.d(TAG, "Download complete: ${downloadedBytes}/${finalTotalBytes} bytes, saved as ${modelFile.name}")
        } catch (e: Exception) {
            Log.e(TAG, "Download error for ${model.name}: ${e.message}", e)
            throw e
        } finally {
            connection.disconnect()
        }

        Log.i(TAG, "Finished downloading ${model.name}. Total bytes written: $downloadedBytes")
    }.flowOn(Dispatchers.IO)

    /** A finished download takes its model's file name. */
    private fun finishPartialDownload(partFile: File, modelFile: File) {
        if (modelFile.exists()) modelFile.delete()
        if (!partFile.renameTo(modelFile)) throw java.io.IOException("Could not save ${modelFile.name}")
    }

    /**
     * Downloads Stable Diffusion models (ZIP format from HuggingFace)
     * Downloads ZIP, then extracts to sd_models directory
     */
    private fun downloadStableDiffusionModel(model: LLMModel): Flow<DownloadStatus> = flow {
        Log.i(TAG, "Downloading Stable Diffusion model: ${model.name}")

        // Target directory for extracted model files
        val sdModelsDir = File(context.filesDir, "sd_models")
        if (!sdModelsDir.exists()) {
            sdModelsDir.mkdirs()
            Log.d(TAG, "Created directory: ${sdModelsDir.absolutePath}")
        }

        // Model-specific folder for this model
        val modelTargetDir = File(sdModelsDir, model.name.replace(" ", "_"))

        // Check if model already extracted by searching recursively for unet files
        val modelType = if (model.name.contains("NPU", ignoreCase = true) ||
                            model.modelFormat.contains("qnn", ignoreCase = true)) "qnn" else "mnn"

        fun findUnetFile(dir: File, depth: Int = 0): Boolean {
            if (depth > 6 || !dir.exists() || !dir.isDirectory) return false
            val files = dir.listFiles() ?: return false
            for (f in files) {
                if (f.isFile) {
                    val name = f.name.lowercase()
                    if ((modelType == "qnn" && name.contains("unet") && name.endsWith(".bin")) ||
                        (modelType == "mnn" && name.contains("unet") && name.endsWith(".mnn"))) {
                        return true
                    }
                } else if (f.isDirectory && findUnetFile(f, depth + 1)) {
                    return true
                }
            }
            return false
        }

        val modelAlreadyExtracted = modelTargetDir.exists() && findUnetFile(modelTargetDir)
        Log.i(TAG, "Model type detected: $modelType, checking in: ${modelTargetDir.absolutePath}, exists: $modelAlreadyExtracted")

        if (modelAlreadyExtracted) {
            Log.i(TAG, "Model already extracted at ${modelTargetDir.absolutePath}")
            emit(DownloadStatus(model.sizeBytes, model.sizeBytes, 0))
            return@flow
        }

        // Download ZIP to a persistent temp location so it survives process death and
        // the user can resume after killing/restarting the app.
        val tempDir = File(context.filesDir, "sd_downloads")
        if (!tempDir.exists()) {
            tempDir.mkdirs()
        }
        val zipFile = File(tempDir, "${model.name.replace(" ", "_")}.zip")

        // Download the ZIP if not already present
        if (!zipFile.exists() || zipFile.length() < model.sizeBytes * 0.9) {
            Log.d(TAG, "Downloading ZIP from: ${model.url}")

            // Support resume: if a partial zip exists, request Range header and append to file
            val existingBytes = if (zipFile.exists()) zipFile.length() else 0L

            val connection = openConnectionWithAuthRedirects(model.url, if (existingBytes > 0) existingBytes else null)

            val responseCode = connection.responseCode
            val acceptRanges = connection.getHeaderField("Accept-Ranges")
            val contentRangeHeader = connection.getHeaderField("Content-Range")
            val contentLengthHeader = connection.getHeaderField("Content-Length")
            Log.d(TAG, "ZIP download HTTP response: $responseCode, Accept-Ranges=$acceptRanges, Content-Range=$contentRangeHeader, Content-Length=$contentLengthHeader, localZipSize=$existingBytes")

            // Compute total bytes: if server returned 206 with Content-Range/Content-Length, account for existing
            val totalBytes = when {
                responseCode == 206 && contentLengthHeader != null -> existingBytes + (contentLengthHeader.toLongOrNull() ?: 0L)
                connection.contentLengthLong > 0L -> connection.contentLengthLong
                else -> model.sizeBytes
            }

            var downloadedBytes = existingBytes
            var lastEmitTime = System.currentTimeMillis()
            var bytesSinceLastEmit = 0L

            try {
                connection.inputStream.use { input ->
                    // Use RandomAccessFile to append to existing partial file when resuming
                    RandomAccessFile(zipFile, "rw").use { raf ->
                        raf.seek(existingBytes)
                        val buffer = ByteArray(8192)
                        var bytesRead: Int
                        while (input.read(buffer).also { bytesRead = it } != -1) {
                            raf.write(buffer, 0, bytesRead)
                            downloadedBytes += bytesRead
                            bytesSinceLastEmit += bytesRead

                            val currentTime = System.currentTimeMillis()
                            val elapsed = currentTime - lastEmitTime
                            if (elapsed > 1000) {
                                val speed = if (elapsed > 0) (bytesSinceLastEmit * 1000 / elapsed) else 0L
                                // Report download as 90% of total progress (extraction is remaining 10%)
                                val progressBytes = (downloadedBytes * 0.9).toLong()
                                emit(DownloadStatus(progressBytes, totalBytes, speed))
                                lastEmitTime = currentTime
                                bytesSinceLastEmit = 0L
                            }
                        }
                    }
                }
                if (zipFile.length() != downloadedBytes) {
                    // The file was removed or truncated while downloading (for example by another
                    // model's cleanup); extracting it would only fail with a confusing error.
                    throw java.io.IOException("Download of ${model.name} was interrupted: ZIP is ${zipFile.length()} of $downloadedBytes bytes")
                }
                Log.i(TAG, "Downloaded ZIP: ${zipFile.length()} bytes")
                Log.d(TAG, "Post-download zip size: ${zipFile.length()} bytes (path=${zipFile.absolutePath})")
            } catch (e: Exception) {
                Log.e(TAG, "Download error: ${e.message}", e)
                throw e
            } finally {
                connection.disconnect()
            }
        } else {
            Log.i(TAG, "Using existing ZIP file: ${zipFile.absolutePath}")
        }

        // Clean up model folder if it exists (from a previous failed extraction)
        if (modelTargetDir.exists()) {
            modelTargetDir.deleteRecursively()
        }
        modelTargetDir.mkdirs()

        // Extract the ZIP with progress updates
        // Reset progress to 0 for extraction phase (separate from download progress)
        Log.i(TAG, "Extracting model files to ${modelTargetDir.absolutePath}...")
        emit(DownloadStatus(0, model.sizeBytes, 0, isExtracting = true))

        // Use atomic reference to track progress from callback
        val extractProgress = java.util.concurrent.atomic.AtomicReference(0f)
        var extractSuccess = false

        // Run extraction in a separate coroutine so we can poll progress
        coroutineScope {
            val extractJob = async(Dispatchers.IO) {
                com.llmhub.llmhub.utils.ZipExtractor.extractZip(
                    zipFile = zipFile,
                    targetDir = modelTargetDir,
                    onProgress = { progress ->
                        extractProgress.set(progress)
                    }
                )
            }

            // Poll and emit progress while extraction is running
            while (!extractJob.isCompleted) {
                val progress = extractProgress.get()
                val progressBytes = (progress * model.sizeBytes).toLong()
                emit(DownloadStatus(progressBytes, model.sizeBytes, 0, isExtracting = true))
                delay(100)
            }

            extractSuccess = extractJob.await()
        }

        if (!extractSuccess) {
            throw RuntimeException("Failed to extract model ZIP")
        }

        // Clean up ZIP file
        try {
            zipFile.delete()
            Log.d(TAG, "Cleaned up temporary ZIP file")
        } catch (e: Exception) {
            Log.w(TAG, "Failed to delete temp ZIP: ${e.message}")
        }

        // Final emit
        emit(DownloadStatus(model.sizeBytes, model.sizeBytes, 0))
        Log.i(TAG, "Completed downloading and extracting ${model.name}")
    }.flowOn(Dispatchers.IO)

    /**
     * Downloads a LiteRT Stable Diffusion build (the URL plus additionalFiles) into sd_models/<model name>/,
     * keeping each file's base name, which is what StableDiffusionHelper detects. Partial files resume.
     */
    private fun downloadLiteRtSdModel(model: LLMModel): Flow<DownloadStatus> = flow {
        val modelDir = File(File(context.filesDir, "sd_models"), model.name.replace(" ", "_")).apply { mkdirs() }
        val urls = listOf(model.url) + model.additionalFiles
        var completed = urls.sumOf { url -> File(modelDir, url.substringAfterLast("/").substringBefore("?")).length() }
        var lastEmit = System.currentTimeMillis()
        var bytesSinceEmit = 0L
        for (url in urls) {
            val target = File(modelDir, url.substringAfterLast("/").substringBefore("?"))
            val existing = target.length()
            val connection = openConnectionWithAuthRedirects(url, existing.takeIf { it > 0 })
            try {
                val code = connection.responseCode
                if (code == 416) continue // Already complete.
                if (code !in 200..299) throw RuntimeException("Download failed for ${target.name}: HTTP $code")
                if (code == 200 && existing > 0) {
                    // The server ignored the range; start this file again.
                    completed -= existing
                    target.delete()
                }
                connection.inputStream.use { input ->
                    java.io.FileOutputStream(target, code == 206).use { output ->
                        val buffer = ByteArray(1 shl 16)
                        while (true) {
                            val read = input.read(buffer)
                            if (read < 0) break
                            output.write(buffer, 0, read)
                            completed += read
                            bytesSinceEmit += read
                            val now = System.currentTimeMillis()
                            if (now - lastEmit >= 500) {
                                emit(DownloadStatus(completed, model.sizeBytes, bytesSinceEmit * 1000 / (now - lastEmit)))
                                lastEmit = now
                                bytesSinceEmit = 0
                            }
                        }
                    }
                }
            } finally {
                connection.disconnect()
            }
        }
        emit(DownloadStatus(model.sizeBytes, model.sizeBytes, 0))
    }.flowOn(Dispatchers.IO)
}
