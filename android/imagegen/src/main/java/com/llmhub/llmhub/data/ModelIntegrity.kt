package com.llmhub.llmhub.data

import java.io.File
import java.io.RandomAccessFile
import java.util.zip.ZipFile

/**
 * Lightweight integrity checks for downloaded model files.
 * For now, we just verify the file exists and has a reasonable size.
 * Future versions could add more sophisticated validation like checksum verification.
 */
fun isModelFileValid(file: File, modelFormat: String): Boolean {
    android.util.Log.d("ModelIntegrity", "Validating file: ${file.absolutePath}, format: $modelFormat, exists: ${file.exists()}, size: ${file.length()}")
    
    if (!file.exists()) {
        android.util.Log.d("ModelIntegrity", "File does not exist")
        return false
    }
    
    // Check if file is at least 1MB (very basic check)
    if (file.length() < 1L * 1024 * 1024) {
        android.util.Log.d("ModelIntegrity", "File too small: ${file.length()} bytes")
        return false
    }

    // Perform format-specific validation
    val valid = when (modelFormat) {
        "bin" -> isBinValid(file)
        else -> true // Fallback for unknown formats
    }
    
    android.util.Log.d("ModelIntegrity", "File validation result: $valid for ${file.name}")
    return valid
}

private fun isBinValid(file: File): Boolean {
    return try {
        RandomAccessFile(file, "r").use { raf ->
            if (raf.length() < 1024) return false
            val magic = ByteArray(4)
            raf.readFully(magic)
            val magicStr = String(magic)
            magicStr == "GGUF" || 
            magicStr == "ggml" || magicStr == "lmgg" || 
            magicStr == "ggmf" || magicStr == "fmgg" || 
            magicStr == "ggjt" || magicStr == "jmgg" ||
            file.length() >= 10L * 1024 * 1024
        }
    } catch (_: Exception) {
        file.length() >= 10L * 1024 * 1024
    }
}
