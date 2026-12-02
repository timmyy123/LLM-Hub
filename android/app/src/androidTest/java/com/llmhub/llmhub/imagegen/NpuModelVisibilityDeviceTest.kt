package com.llmhub.llmhub.imagegen

import android.os.Build
import android.util.Log
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ModelData
import org.junit.Assert.assertTrue
import org.junit.Test

/** QNN image models and upscalers are offered on Snapdragon only; other chips cannot run their Hexagon packages. */
class NpuModelVisibilityDeviceTest {
    @Test fun qnnModelsOnlyOnSnapdragon() {
        val qnn = ModelData.models.filter { it.modelFormat == "qnn_npu" || it.modelFormat == "upscaler_bin" }
        Log.i(TAG, "${Build.MODEL} ${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}: snapdragon=${DeviceInfo.isSnapdragon()}, " +
            "qnn=${qnn.size}, image models=${ModelData.models.count { it.category == "image_generation" }}")
        if (DeviceInfo.isSnapdragon()) assertTrue("Snapdragon must list QNN models", qnn.isNotEmpty())
        else assertTrue("Non-Snapdragon lists QNN models: ${qnn.map { it.name }}", qnn.isEmpty())
    }

    /** Tensor G5 NPU builds (video and Stable Diffusion) need Android 17's system NPU library: Android 16 and older must not list them. */
    @Test fun tensorG5NpuModelsNeedAndroid17() {
        val video = ModelData.models.filter { it.category == "video_generation" }
        Log.i(TAG, "${Build.MODEL} ${Build.SOC_MODEL} API ${Build.VERSION.SDK_INT}: video models ${video.map { it.name }}, " +
            "image NPU models ${ModelData.models.filter { it.modelFormat == "litert_npu" }.map { it.name }}")
        val g5 = video.filter { "Tensor G5" in it.name || "TENSOR_G5" in it.url }
        if (Build.VERSION.SDK_INT < 37) assertTrue("Android ${Build.VERSION.RELEASE} lists Tensor G5 video models: ${g5.map { it.name }}", g5.isEmpty())
        // Every Tensor G5 NPU build (chat, embedding, speech, image, video) is named after the chip.
        val g5Any = ModelData.models.filter { "Tensor G5" in it.name }
        Log.i(TAG, "Tensor G5 NPU models listed: ${g5Any.map { it.name }}")
        if (Build.VERSION.SDK_INT < 37) assertTrue("Android ${Build.VERSION.RELEASE} lists Tensor G5 NPU models: ${g5Any.map { it.name }}", g5Any.isEmpty())
    }

    private companion object { const val TAG = "NpuModelVisibility" }
}
