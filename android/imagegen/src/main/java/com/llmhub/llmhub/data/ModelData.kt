package com.llmhub.llmhub.data

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build

/**
 * Device SOC detection for optimal model selection
 */
object DeviceInfo {
    /**
     * ggml's Vulkan backend needs a Vulkan 1.2 driver. Mali-G57 phones ship 1.1 and crashed loading
     * models on the GPU (null vkGetBufferDeviceAddress, 4.5.7-4.5.8). Set by [init] at app start.
     */
    @Volatile var hasVulkan12 = true
        private set

    fun init(context: Context) {
        hasVulkan12 = context.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION, 0x402000)
    }

    fun getDeviceSoc(): String {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            "UNKNOWN"
        }
    }

    fun isTensorG5(): Boolean =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && Build.SOC_MODEL.equals("Tensor G5", ignoreCase = true)

    /** Snapdragon (Adreno) devices. */
    fun isSnapdragon(): Boolean {
        // Null-safe: the Build fields are null off-device (JVM unit tests that build the catalog).
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            Build.SOC_MANUFACTURER.orEmpty().contains("qualcomm", ignoreCase = true)
        ) return true
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL.orEmpty() else ""
        return listOf(soc, Build.HARDWARE.orEmpty(), Build.BOARD.orEmpty()).any { identifier ->
            identifier.startsWith("SM", ignoreCase = true) ||
                identifier.startsWith("SDM", ignoreCase = true) ||
                identifier.startsWith("MSM", ignoreCase = true) ||
                identifier.startsWith("QCS", ignoreCase = true) ||
                identifier.startsWith("QCM", ignoreCase = true) ||
                identifier.contains("qcom", ignoreCase = true) ||
                identifier.contains("qualcomm", ignoreCase = true)
        }
    }

    private val chipsetModelSuffixes = mapOf(
        "SM8350" to "888",    // Snapdragon 888
        "SM8350P" to "888",   // Snapdragon 888+
        "SM8475" to "8gen1",  // 8+ Gen 1
        "SM8450" to "8gen1",  // 8 Gen 1
        "SM8550" to "8gen2",  // 8 Gen 2
        "SM8550P" to "8gen2",
        "QCS8550" to "8gen2",
        "QCM8550" to "8gen2",
        "SM8650" to "8gen3",  // 8 Gen 3
        "SM8650P" to "8gen3",
        "SM8735" to "8gen3",  // 8s Gen 3
        "SM8750" to "8gen4",  // 8 Elite / Gen 4
        "SM8750P" to "8gen4",
        "SM8845" to "8gen5",  // Snapdragon 8 Gen 5
        "SM8850" to "8gen5",  // Snapdragon 8 Elite Gen 5
        "SM8850P" to "8gen5",
        "SM8950" to "8gen6",  // Snapdragon 8 Elite Gen 6 (Hexagon v85, QAIRT soc_model 113)
        "SM8975" to "8gen6",  // Snapdragon 8 Elite Extreme Gen 6 (Hexagon v85, soc_model 103)
        "SM7675" to "7gen4",  // Snapdragon 7 Gen 4
        "SM7675P" to "7gen4"
    )

    fun getChipsetSuffix(): String? {
        val soc = getDeviceSoc()
        return chipsetModelSuffixes[soc] ?: if (soc.startsWith("SM")) "min" else null
    }

    // Snapdragons below Hexagon V68 (SoC model names): the QNN SD 1.5 "min" builds and upscalers need V68 or newer.
    // 855/860, 865/870, 765/765G, 750G, 730/730G/732G, 720G, 690, 695, 680, 678/675, 665, 662, 480, 460.
    private val preV68Snapdragons = setOf(
        "SM8150", "SM8150P", "SM8250", "SM8250P", "SM7250", "SM7225", "SM7150", "SM7125",
        "SM6350", "SM6375", "SM6225", "SM6150", "SM6125", "SM6115", "SM4350", "SM4250",
    )

    /**
     * Snapdragons whose Hexagon NPU runs the QNN image models and upscalers: V68 or newer. The 8 Gen chips get their own
     * builds; other SM chips with V68+ (6 Gen 4, 7 Gen 4, 778G, ...) get the generic "min" build. SDM/MSM chips and the
     * SM chips in preV68Snapdragons are older and cannot run them.
     */
    fun hasQnnImageNpu(): Boolean {
        if (!isSnapdragon()) return false
        val soc = getDeviceSoc().uppercase()
        return soc.startsWith("SM") && soc !in preV68Snapdragons
    }

    /**
     * Tensor G5 NPU builds need Android 17's system TPU runtime. On a Pixel 10 with Android 16 every one failed to load
     * on BrowserStack (2026-12-03): LiteRT's Google Tensor dispatch returns no hooks and the runtime reports "Unsupported
     * graph version 7, runtime supports up to 6" (Gemma 3 1B, Gemma 4 E2B, EmbeddingGemma 2, Stable Diffusion, video).
     */
    fun tensorNpuRuntimeReady(): Boolean = !isTensorG5() || Build.VERSION.SDK_INT >= 37

    /**
     * Normalize chipset suffix for SD QNN package naming.
     * Current hosted SD-QNN variants are keyed as 8gen1 and 8gen2, where 8gen2 is
     * also used for newer chips (8gen3/8gen4/8s/Elite class) for compatibility.
     */
    fun getSdQnnPackageSuffix(): String {
        return when (getChipsetSuffix()) {
            "8gen1" -> "8gen1"
            // 8gen6 (v85) runs the 8gen2 context binaries through QAIRT 2.53 (SDBackendService).
            "8gen2", "8gen3", "8gen4", "8gen5", "8gen6" -> "8gen2"
            else -> "min"
        }
    }

    /**
     * Normalize chipset suffix specifically for Hugging Face upscaler models path.
     * Currently hosted upscaler models in xororz/upscaler have binaries up to 8gen4.
     * Snapdragon 8 Gen 5 devices fall back to the 8gen2 binary (exactly like local dream).
     */
    fun getUpscalerSuffix(): String {
        return when (val suffix = getChipsetSuffix()) {
            "8gen1" -> "8gen1"
            "8gen2" -> "8gen2"
            "8gen3" -> "8gen3"
            "8gen4" -> "8gen4"
            "8gen5", "8gen6" -> "8gen2"
            else -> "min"
        }
    }
}

object ModelData {
    val upscalerModels = listOf(
        LLMModel(
            name = "Real-ESRGAN Anime Upscaler (NPU)",
            description = "Real-ESRGAN x4plus anime upscaler optimized for Qualcomm NPU. Upscales anime/illustration images 4x. Requires Snapdragon 8 Gen 1+. ~70 MB download.",
            url = "https://huggingface.co/xororz/upscaler/resolve/main/realesrgan_x4plus_anime_6b/upscaler_${DeviceInfo.getUpscalerSuffix()}.bin",
            category = "image_upscale",
            sizeBytes = 0L,
            source = "Real-ESRGAN (QNN via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "upscaler_bin"
        ),
        LLMModel(
            name = "UltraSharp Realistic Upscaler (NPU)",
            description = "4x UltraSharpV2 Lite upscaler optimized for Qualcomm NPU. Upscales realistic photos 4x. Requires Snapdragon 8 Gen 1+. ~70 MB download.",
            url = "https://huggingface.co/xororz/upscaler/resolve/main/4x_UltraSharpV2_Lite/upscaler_${DeviceInfo.getUpscalerSuffix()}.bin",
            category = "image_upscale",
            sizeBytes = 0L,
            source = "4x UltraSharpV2 Lite (QNN via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "upscaler_bin"
        ),
        LLMModel(
            name = "Real-ESRGAN General x4v3 (GPU/CPU)",
            description = "Real-ESRGAN general x4v3 upscaler powered by LiteRT. Fast 4x super-resolution with GPU acceleration and automatic CPU fallback. Works on all devices. ~3.5 MB download.",
            url = "https://huggingface.co/litert-community/real-esrgan-x4v3-litert/resolve/0a6fc35ba3e34e80b53f43089c1d2b612d33bea9/realesr_general_x4v3.tflite",
            category = "image_upscale",
            sizeBytes = 3549456L,
            source = "litert-community/real-esrgan-x4v3-litert",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "tflite"
        )
    )

    private val sdxlModels = listOf(
        LLMModel(
            name = "Anikawa V4 (NPU)",
            description = "Anikawa V4 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/anikawa_v4_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3729112783L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Animagine V4 (NPU)",
            description = "Animagine V4 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/animagine_v4_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3752469362L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Chenkinnoob V0.5 DMD2 (NPU)",
            description = "Chenkinnoob V0.5 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.22 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/chenkinnoob_v0.5_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3456740577L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Chenkinnoob V0.5 (NPU)",
            description = "Chenkinnoob V0.5 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.21 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/chenkinnoob_v0.5_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3448038228L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Counterfeit V2.5 (NPU)",
            description = "Counterfeit V2.5 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/counterfeit_v2.5_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3750506037L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Cyber Realistic V10 DMD2 (NPU)",
            description = "Cyber Realistic V10 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/cyber_realistic_v10_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3745395451L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Cyber Realistic V10 (NPU)",
            description = "Cyber Realistic V10 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/cyber_realistic_v10_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3745235842L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Dreamshaper (NPU)",
            description = "Dreamshaper SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.50 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/dreamshaper_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3753755544L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Epic Realism (NPU)",
            description = "Epic Realism SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.26 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/epic_realism_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3502991005L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Furrytoonmix V3 (NPU)",
            description = "Furrytoonmix V3 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/furrytoonmix_v3_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3728917179L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Gonzalomo V7 DMD2 (NPU)",
            description = "Gonzalomo V7 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/gonzalomo_v7_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3746696804L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Gonzalomo V7 (NPU)",
            description = "Gonzalomo V7 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/gonzalomo_v7_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3748103946L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Illustrij V21 (NPU)",
            description = "Illustrij V21 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.46 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/illustrij_v21_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3716099909L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Illustrious V16 DMD2 (NPU)",
            description = "Illustrious V16 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/illustrious_v16_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3722127035L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Illustrious V16 (NPU)",
            description = "Illustrious V16 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/illustrious_v16_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3726876852L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Illustrious V17 DMD2 (NPU)",
            description = "Illustrious V17 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.46 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/illustrious_v17_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3720464362L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Illustrious V17 (NPU)",
            description = "Illustrious V17 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/illustrious_v17_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3723557978L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Intorealism Ultra V11 (NPU)",
            description = "Intorealism Ultra V11 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/intorealism_ultra_v11_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3745911651L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Juggernaut DMD2 (NPU)",
            description = "Juggernaut DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/juggernaut_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3748655389L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Juggernaut (NPU)",
            description = "Juggernaut SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.49 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/juggernaut_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3747687306L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Lemonsugarmix V3 (NPU)",
            description = "Lemonsugarmix V3 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/lemonsugarmix_v3_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3722930867L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Miaomiao Harem V2 (NPU)",
            description = "Miaomiao Harem V2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.21 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/miaomiao_harem_v2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3445585440L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Miaomiao Realskin V1.4 (NPU)",
            description = "Miaomiao Realskin V1.4 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.22 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/miaomiao_realskin_v1.4_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3461578277L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Noobai Vpred (NPU)",
            description = "Noobai Vpred SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.21 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/noobai_vpred_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3443971931L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Nova Orange Rex V1 (NPU)",
            description = "Nova Orange Rex V1 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/nova_orange_rex_v1_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3723477809L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Novaanime V18 (NPU)",
            description = "Novaanime V18 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/novaanime_v18_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3724396542L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Novaanime V19 DMD2 (NPU)",
            description = "Novaanime V19 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/novaanime_v19_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3733213121L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Novaanime V19 (NPU)",
            description = "Novaanime V19 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/novaanime_v19_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3732162768L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Novafurry V18 (NPU)",
            description = "Novafurry V18 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/novafurry_v18_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3724017895L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Perfect Deliberate V9 (NPU)",
            description = "Perfect Deliberate V9 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/perfect_deliberate_v9_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3724959205L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Perfection Realistic V8 (NPU)",
            description = "Perfection Realistic V8 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/perfection_realistic_v8_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3735902139L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Ponydiffusion V6XL (NPU)",
            description = "Ponydiffusion V6XL SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/ponydiffusion_v6xl_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3725876252L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Pppanimix V20 (NPU)",
            description = "Pppanimix V20 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/pppanimix_v20_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3731176662L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Prefect Illustrious V8 (NPU)",
            description = "Prefect Illustrious V8 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/prefect_illustrious_v8_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3732606258L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Raehoshi V10 DMD2 (NPU)",
            description = "Raehoshi V10 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/raehoshi_v10_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3739505928L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Raehoshi V10 (NPU)",
            description = "Raehoshi V10 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/raehoshi_v10_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3737860487L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Realvis XL V5 DMD2 (NPU)",
            description = "Realvis XL V5 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.26 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/realvis_xl_v5_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3504486107L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Realvis XL V5 (NPU)",
            description = "Realvis XL V5 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.26 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/realvis_xl_v5_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3499694289L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Reed Xxx V14 (NPU)",
            description = "Reed Xxx V14 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/reed_xxx_v14_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3727643206L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Rin Anime Blend V4 (NPU)",
            description = "Rin Anime Blend V4 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.47 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/rin_anime_blend_v4_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3727548766L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Rin Animepopcute V4 DMD2 (NPU)",
            description = "Rin Animepopcute V4 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/rin_animepopcute_v4_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3736410551L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Rin Animepopcute V4 (NPU)",
            description = "Rin Animepopcute V4 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/rin_animepopcute_v4_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3735458342L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Rin Featherfall V4 (NPU)",
            description = "Rin Featherfall V4 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/rin_featherfall_v4_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3736269305L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Rin Flanime V4 DMD2 (NPU)",
            description = "Rin Flanime V4 DMD2 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/rin_flanime_v4_dmd2_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3735667929L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Rin Flanime V4 (NPU)",
            description = "Rin Flanime V4 SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.48 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/rin_flanime_v4_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3734846226L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "SDXL Base (NPU)",
            description = "SDXL Base SDXL model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 1024x1024 resolution. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.50 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sdxl-qnn/resolve/ead90f4635e21e7412b8200a5efd220b0193beeb/sdxl_base_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 3753226114L,
            source = "Stable Diffusion XL (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
       LLMModel(
           name = "Anima Base V1 Turbo (NPU)",
           description = "Anima Base V1 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~4.00 GB download from HuggingFace.",
           url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/anima_base_v1_turbo_qnn2.28_8gen3.zip",
           category = "image_generation",
           sizeBytes = 4290828128L,
           source = "Stable Diffusion (QNN SDK via xororz)",
           supportsVision = false,
           supportsAudio = false,
           supportsGpu = false,
           requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
           contextWindowSize = 0,
           modelFormat = "qnn_npu"
       ),
       LLMModel(
           name = "Animayume V1 Turbo (NPU)",
           description = "Animayume V1 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.99 GB download from HuggingFace.",
           url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/animayume_v1_turbo_qnn2.28_8gen3.zip",
           category = "image_generation",
           sizeBytes = 4287096388L,
           source = "Stable Diffusion (QNN SDK via xororz)",
           supportsVision = false,
           supportsAudio = false,
           supportsGpu = false,
           requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
           contextWindowSize = 0,
           modelFormat = "qnn_npu"
       ),
        LLMModel(
            name = "CyberRealistic V3 Turbo (NPU)",
            description = "CyberRealistic V3 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~4.52 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/cyberrealistic_v3_turbo_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 4853683064L,
            source = "Stable Diffusion (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Miaomiao V1.4 Turbo (NPU)",
            description = "Miaomiao V1.4 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~4.00 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/miaomiao_v1.4_turbo_qnn2.28_8gen3.zip",
            category = "image_generation",
            sizeBytes = 4299044507L,
            source = "Stable Diffusion (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
       LLMModel(
           name = "Nova Anime V2.5 Turbo (NPU)",
           description = "Nova Anime V2.5 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~4.00 GB download from HuggingFace.",
           url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/novaanime_v2.5_turbo_qnn2.28_8gen3.zip",
           category = "image_generation",
           sizeBytes = 4290744025L,
           source = "Stable Diffusion (QNN SDK via xororz)",
           supportsVision = false,
           supportsAudio = false,
           supportsGpu = false,
           requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
           contextWindowSize = 0,
           modelFormat = "qnn_npu"
       ),
       LLMModel(
           name = "Nova Anime V3 Turbo (NPU)",
           description = "Nova Anime V3 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~4.00 GB download from HuggingFace.",
           url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/novaanime_v3_turbo_qnn2.28_8gen3.zip",
           category = "image_generation",
           sizeBytes = 4292018537L,
           source = "Stable Diffusion (QNN SDK via xororz)",
           supportsVision = false,
           supportsAudio = false,
           supportsGpu = false,
           requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
           contextWindowSize = 0,
           modelFormat = "qnn_npu"
       ),
       LLMModel(
           name = "Rin Flanime V1 Turbo (NPU)",
           description = "Rin Flanime V1 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~4.52 GB download from HuggingFace.",
           url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/rin_flanime_v1_turbo_qnn2.28_8gen3.zip",
           category = "image_generation",
           sizeBytes = 4854654219L,
           source = "Stable Diffusion (QNN SDK via xororz)",
           supportsVision = false,
           supportsAudio = false,
           supportsGpu = false,
           requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
           contextWindowSize = 0,
           modelFormat = "qnn_npu"
       ),
       LLMModel(
           name = "Sam Anima Realistic V2.3 Turbo (NPU)",
           description = "Sam Anima Realistic V2.3 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~4.00 GB download from HuggingFace.",
           url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/sam_anima_realistic_v2.3_turbo_qnn2.28_8gen3.zip",
           category = "image_generation",
           sizeBytes = 4290163015L,
           source = "Stable Diffusion (QNN SDK via xororz)",
           supportsVision = false,
           supportsAudio = false,
           supportsGpu = false,
           requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
           contextWindowSize = 0,
           modelFormat = "qnn_npu"
       ),
       LLMModel(
           name = "Wai Anima V1 Turbo (NPU)",
           description = "Wai Anima V1 Turbo model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation. Requires Snapdragon 8 Gen 3 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~3.99 GB download from HuggingFace.",
           url = "https://huggingface.co/xororz/anima-qnn/resolve/69016e97f681a6de9aa34e55222c2ba697b7ec8e/wai_anima_v1_turbo_qnn2.28_8gen3.zip",
           category = "image_generation",
           sizeBytes = 4281870655L,
           source = "Stable Diffusion (QNN SDK via xororz)",
           supportsVision = false,
           supportsAudio = false,
           supportsGpu = false,
           requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
           contextWindowSize = 0,
           modelFormat = "qnn_npu"
       )
    )

    private val sd15Models = listOf(
        // Image Generation Models - Absolute Reality (Stable Diffusion 1.5)
        LLMModel(
            name = "Absolute Reality (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "Absolute Reality SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.06 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/AbsoluteReality_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1138900992L    // 1.06 GB
                "8gen2" -> 1128267776L    // 1.05 GB
                else -> 1041235968L       // 993 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false, // Uses NPU, not GPU
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu" // QNN SDK format for NPU acceleration
        ),
        LLMModel(
            name = "Absolute Reality (CPU)",
            description = "Absolute Reality SD1.5 model for CPU inference using MNN framework. Works on all Android devices without NPU requirements. Supports txt2img generation with flexible resolutions (128x128 to 512x512). Slower than NPU but compatible with all devices. ~1.2 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-mnn/resolve/main/AbsoluteReality.zip",
            category = "image_generation",
            sizeBytes = 1288490188L, // ~1.2 GB
            source = "Stable Diffusion 1.5 (MNN via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false, // CPU only
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "mnn_cpu" // MNN framework for CPU inference
        ),

        // Additional SD-QNN Image Generation Models (xororz) - Device chip filtering
        LLMModel(
            name = "Realisian V6 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "Realisian V6 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/RealisianV6_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1044639038L    // 996 MB
                "8gen2" -> 1043759055L    // 995 MB
                else -> 1166389677L       // 1.11 GB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false, // Uses NPU, not GPU
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Realistic Vision Hyper (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "Realistic Vision Hyper SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/RealisticVisionHyper_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1072234959L    // 1.02 GB
                "8gen2" -> 1068141522L    // 1.02 GB
                else -> 1005957458L       // 959 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "SweetMix V22 Flat (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "SweetMix V22 Flat SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/SweetMixV22Flat_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1032689513L    // 985 MB
                "8gen2" -> 1032146162L    // 984 MB
                else -> 1157637084L       // 1.10 GB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Anything V5 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "Anything V5 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/AnythingV5_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1061290117L    // 1.01 GB
                "8gen2" -> 1057820237L    // 1.01 GB
                else -> 995100213L        // 949 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Anything V5 (CPU)",
            description = "Anything V5 SD1.5 model for CPU inference using MNN framework. Highly popular anime-style model. Works on all Android devices without NPU requirements. Supports txt2img generation with flexible resolutions. 1.1 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-mnn/resolve/main/AnythingV5.zip",
            category = "image_generation",
            sizeBytes = 1191044427L, // 1.1 GB
            source = "Stable Diffusion 1.5 (MNN via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "mnn_cpu"
        ),

        LLMModel(
            name = "ChilloutMix (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "ChilloutMix SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/ChilloutMix_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1073617353L    // 1.02 GB
                "8gen2" -> 1069856038L    // 1.02 GB
                else -> 1007485231L       // 961 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "ChilloutMix (CPU)",
            description = "ChilloutMix SD1.5 model for CPU inference using MNN framework. Works on all Android devices without NPU requirements. Supports txt2img generation with flexible resolutions. 1.2 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-mnn/resolve/main/ChilloutMix.zip",
            category = "image_generation",
            sizeBytes = 1203917293L, // 1.2 GB
            source = "Stable Diffusion 1.5 (MNN via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "mnn_cpu"
        ),

        LLMModel(
            name = "CrossKemono 2.5 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "CrossKemono 2.5 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/CrossKemono2.5_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1072385058L    // 1.02 GB
                "8gen2" -> 1068054709L    // 1.02 GB
                else -> 1006705044L       // 960 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "CuteYukiMix (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "CuteYukiMix SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/CuteYukiMix_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1059582346L    // 1.01 GB
                "8gen2" -> 1057299173L    // 1.01 GB
                else -> 993526703L        // 947 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "CuteYukiMix (CPU)",
            description = "CuteYukiMix SD1.5 model for CPU inference using MNN framework. Works on all Android devices without NPU requirements. Supports txt2img generation with flexible resolutions. 1.1 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-mnn/resolve/main/CuteYukiMix.zip",
            category = "image_generation",
            sizeBytes = 1188112898L, // 1.1 GB
            source = "Stable Diffusion 1.5 (MNN via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "mnn_cpu"
        ),

        LLMModel(
            name = "DarkSushi V4 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "DarkSushi V4 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/DarkSushiV4_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1033284420L    // 986 MB
                "8gen2" -> 1033065066L    // 985 MB
                else -> 1157705057L       // 1.10 GB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "DreamShaper V8 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "DreamShaper V8 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/DreamShaperV8_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1032481706L    // 985 MB
                "8gen2" -> 1032290626L    // 985 MB
                else -> 1154529244L       // 1.10 GB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "HyperSpire V5 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "HyperSpire V5 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/HyperSpireV5_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1071984420L    // 1.02 GB
                "8gen2" -> 1067653544L    // 1.02 GB
                else -> 1005874378L       // 959 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Majicmix Realistic V7 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "Majicmix Realistic V7 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/MajicmixRealisticV7_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1059073569L    // 1.01 GB
                "8gen2" -> 1055975131L    // 1.01 GB
                else -> 993001718L        // 947 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "MeinaMix V12 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "MeinaMix V12 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/MeinaMixV12_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1032314916L    // 985 MB
                "8gen2" -> 1031765133L    // 984 MB
                else -> 1156786441L       // 1.10 GB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Mistoon Anime V3 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "Mistoon Anime V3 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/MistoonAnimeV3_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1057071590L    // 1.01 GB
                "8gen2" -> 1052577511L    // 1.00 GB
                else -> 990892974L        // 945 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "Nai Anime V2 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "Nai Anime V2 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/NaiAnimeV2_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1055448913L    // 1.01 GB
                "8gen2" -> 1052105518L    // 1.00 GB
                else -> 989892898L        // 944 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "NeverEndingDream V122 (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "NeverEndingDream V122 SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/NeverEndingDreamV122_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1032366907L    // 985 MB
                "8gen2" -> 1031689930L    // 984 MB
                else -> 1156937629L       // 1.10 GB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "QteaMix (NPU - ${DeviceInfo.getSdQnnPackageSuffix()})",
            description = "QteaMix SD1.5 model optimized for Qualcomm NPU acceleration using QNN SDK. Supports txt2img generation at 512x512 resolution. Requires Snapdragon 8 Gen 1 or newer with Hexagon NPU. Device detected: ${DeviceInfo.getDeviceSoc()}. ~1.0 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-qnn/resolve/main/QteaMix_qnn2.28_${DeviceInfo.getSdQnnPackageSuffix()}.zip",
            category = "image_generation",
            sizeBytes = when(DeviceInfo.getSdQnnPackageSuffix()) {
                "8gen1" -> 1061160208L    // 1.01 GB
                "8gen2" -> 1056615116L    // 1.01 GB
                else -> 995347176L        // 949 MB (min)
            },
            source = "Stable Diffusion 1.5 (QNN SDK via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "qnn_npu"
        ),
        LLMModel(
            name = "QteaMix (CPU)",
            description = "QteaMix SD1.5 model for CPU inference using MNN framework. Works on all Android devices without NPU requirements. Supports txt2img generation with flexible resolutions. 1.1 GB download from HuggingFace.",
            url = "https://huggingface.co/xororz/sd-mnn/resolve/main/QteaMix.zip",
            category = "image_generation",
            sizeBytes = 1191096924L, // 1.1 GB
            source = "Stable Diffusion 1.5 (MNN via xororz)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "mnn_cpu"
        )
    )

    // Stable Diffusion 1.5 LiteRT builds, AOT-compiled per chip (Google Tensor TPU with the Tensor SDK beta, MediaTek NPU).
    private const val SD15_LITERT_REPO =
        "https://huggingface.co/timmyboy26/stable-diffusion-v1-5-LiteRT-NPU/resolve/d0c6f9809413f01da4621362e20707160f98eba2"
    private const val SD15_LITERT_TOKENIZER_SIZE = 1059962L + 524619L

    /** One per-SoC build: the Build.SOC_MODEL values it runs on and its (path, size) files. */
    private data class SdLiteRtNpuBuild(
        val chip: String, val folder: String, val socs: Set<String>, val files: List<Pair<String, Long>>,
        // Lowest Android API level whose system NPU library opens the build's graphs.
        val minSdk: Int = 0
    )

    // A getter: `models` (declared below) reads it while the object is still initializing.
    private val sdLiteRtNpuBuilds: List<SdLiteRtNpuBuild> get() = listOf(
        // Android 17 and later: on Android 16 a Pixel 10's Google Tensor dispatch library returns no hooks and the model
        // never loads (after a 2.07 GB download), as for the Tensor G5 video builds.
        SdLiteRtNpuBuild("Google Tensor G5", "tensor_g5", setOf("TENSOR G5"), listOf(
            "tensor_g5/diffusion.tflite" to 1811265200L, "tensor_g5/decoder.tflite" to 123913648L, "tensor_g5/clip.tflite" to 129846528L
        ), minSdk = 37),
        SdLiteRtNpuBuild("Google Tensor G6", "tensor_g6", setOf("TENSOR G6"), listOf(
            "tensor_g6/diffusion.tflite" to 1861651888L, "tensor_g6/decoder.tflite" to 131456176L, "tensor_g6/clip.tflite" to 133277696L
        )),
        SdLiteRtNpuBuild("MediaTek Dimensity 9400", "mt6991", setOf("MT6991"), listOf(
            "mt6991/diffusion.tflite" to 1728578572L, "mt6991/decoder.tflite" to 107177232L, "mt6991/clip.tflite" to 209757436L
        )),
        // MediaTek builds use fp16-safe GroupNorm/LayerNorm (MDLA computes in fp16; the plain UNet and decoder gave +inf, a
        // blank image) and a text encoder with a rank-4 attention mask and hybrid token lookup (see the repo README).
        SdLiteRtNpuBuild("MediaTek Dimensity 9500", "mt6993", setOf("MT6993"), listOf(
            "mt6993/diffusion.tflite" to 1726459672L, "mt6993/decoder.tflite" to 101269348L, "mt6993/clip.tflite" to 125947832L
        ))
    )

    private fun sdLiteRtNpuModels(): List<LLMModel> {
        val soc = DeviceInfo.getDeviceSoc().uppercase()
        return sdLiteRtNpuBuilds.filter { soc in it.socs && Build.VERSION.SDK_INT >= it.minSdk }.map { build ->
            LLMModel(
                name = "Stable Diffusion 1.5 (NPU ${build.chip.removePrefix("Google ")})",
                description = "Stable Diffusion 1.5 compiled for the ${build.chip} ${if (build.chip.startsWith("Google")) "TPU" else "NPU"} with LiteRT. 512x512 text-to-image. " +
                    "FP16 UNet and image decoder, INT8 text encoder. CreativeML OpenRAIL-M license.",
                url = "$SD15_LITERT_REPO/${build.files.first().first}",
                category = "image_generation",
                sizeBytes = build.files.sumOf { it.second } + SD15_LITERT_TOKENIZER_SIZE,
                source = "Stable Diffusion v1.5 (LiteRT build by LLM Hub)",
                supportsVision = false,
                supportsGpu = false,
                requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
                contextWindowSize = 0,
                modelFormat = "litert_npu",
                additionalFiles = build.files.drop(1).map { "$SD15_LITERT_REPO/${it.first}" } + listOf(
                    "$SD15_LITERT_REPO/tokenizer/vocab.json",
                    "$SD15_LITERT_REPO/tokenizer/merges.txt"
                )
            )
        }
    }

    /** Stock Stable Diffusion 1.5, compiled for the Snapdragon NPU with QNN 2.28: one zip per chip group. */
    private const val SD15_QNN_REPO = "https://huggingface.co/timmyboy26/stable-diffusion-v1-5-QNN/resolve/102c3275a69dbc95a49dae373b6c45c5be0d6ddd"
    private val SD15_QNN_ZIP_BYTES = mapOf("8gen2" to 988838976L, "8gen1" to 988931595L, "min" to 1007910402L)

    private fun sdQnnNpuModels(): List<LLMModel> {
        if (!DeviceInfo.hasQnnImageNpu()) return emptyList()
        val suffix = DeviceInfo.getSdQnnPackageSuffix()
        return listOf(
            LLMModel(
                name = "Stable Diffusion 1.5 (NPU Snapdragon)",
                description = "Stable Diffusion 1.5 compiled for the Snapdragon NPU with Qualcomm QNN. 512x512 text-to-image and image-to-image. CreativeML OpenRAIL-M license.",
                url = "$SD15_QNN_REPO/sd15_qnn2.28_$suffix.zip",
                category = "image_generation",
                sizeBytes = SD15_QNN_ZIP_BYTES.getValue(suffix),
                source = "Stable Diffusion v1.5 (QNN build by LLM Hub)",
                supportsVision = false,
                supportsGpu = false,
                requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
                contextWindowSize = 0,
                modelFormat = "qnn_npu"
            )
        )
    }

    val models: List<LLMModel> = (sdQnnNpuModels() + sdLiteRtNpuModels() + sd15Models + upscalerModels + (if (DeviceInfo.getChipsetSuffix() in setOf("8gen3", "8gen4", "8gen5", "8gen6")) sdxlModels else emptyList()))
        // QNN image models and upscalers need a Snapdragon Hexagon NPU of V68 or newer: MediaTek, Exynos and Tensor
        // phones, and older Snapdragons (855, 865, 765, ...), would download a package that cannot run.
        .filter { DeviceInfo.hasQnnImageNpu() || it.modelFormat !in setOf("qnn_npu", "upscaler_bin") }

    /**
     * Helper to detect model type based on its registry details (URL) or path keywords.
     */
    private fun matchesTypeKeyword(modelPathOrName: String?, keyword: String): Boolean {
        if (modelPathOrName == null) return false
        val pathLower = modelPathOrName.lowercase()
        
        // 1. Check if the path or name explicitly contains the keyword (case-insensitive)
        if (pathLower.contains(keyword)) return true
        
        // 2. Try to match the folder name with predefined models in ModelData
        val file = java.io.File(modelPathOrName)
        val folderName = file.name.lowercase().replace("_", " ").trim()
        
        // Find matching predefined model (ignoring case, spaces, and NPU/CPU suffixes). An exact match wins over a
        // partial one: "Dreamshaper (NPU)" (SDXL) must not resolve to "DreamShaper V8 (NPU - 8gen2)" (SD 1.5).
        fun normalize(name: String) = name.lowercase().replace("(npu)", "").replace("(cpu)", "").replace(" ", "").trim()
        val normalizedFolder = normalize(folderName)
        val matchedModel = models.find { normalize(it.name) == normalizedFolder }
            ?: models.find { model ->
                val normalizedPredefined = normalize(model.name)
                normalizedFolder.contains(normalizedPredefined) || normalizedPredefined.contains(normalizedFolder)
            }
        
        if (matchedModel != null) {
            return matchedModel.url.lowercase().contains(keyword)
        }
        
        return false
    }

    fun isSdxlModel(modelPathOrName: String?): Boolean {
        return matchesTypeKeyword(modelPathOrName, "sdxl-qnn")
    }

    fun isAnimaModel(modelPathOrName: String?): Boolean {
        return matchesTypeKeyword(modelPathOrName, "anima-qnn")
    }

}
