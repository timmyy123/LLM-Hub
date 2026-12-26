package com.llmhub.llmhub.data

import android.content.Context
import android.os.Build
import java.io.File

/** LiteRT's NPU libraries for this phone's chip, for the features that run LiteRT models on the NPU (video, speech). */
object LiteRtNpuLibraries {
    /**
     * The app bundles the Google Tensor, Qualcomm and MediaTek NPU libraries in one native library folder. Given
     * that folder, LiteRT 2.3.0 loads the first dispatch library (Google Tensor's) whatever the SoC, so the SoC
     * vendor's dispatch library and compiler plugin are copied into a folder of their own.
     */
    fun vendorLibraryDir(context: Context): File? {
        val manufacturer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else ""
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else ""
        val vendor = when {
            manufacturer.equals("Mediatek", ignoreCase = true) || soc.startsWith("MT", ignoreCase = true) -> "MediaTek"
            soc.startsWith("Tensor", ignoreCase = true) -> "GoogleTensor"
            DeviceInfo.isSnapdragon() -> "Qualcomm"
            else -> return null
        }
        val plugin = if (vendor == "GoogleTensor") "google_tensor" else vendor
        val libraries = listOf("libLiteRtDispatch_$vendor.so", "libLiteRtCompilerPlugin_$plugin.so")
            .map { File(context.applicationInfo.nativeLibraryDir, it) }
        if (!libraries[0].isFile) return null
        val dir = File(context.noBackupFilesDir, "litert_npu/$vendor").apply { mkdirs() }
        for (library in libraries.filter { it.isFile }) {
            val copy = File(dir, library.name)
            if (copy.length() != library.length() || copy.lastModified() < library.lastModified()) library.copyTo(copy, overwrite = true)
        }
        return dir
    }
}
