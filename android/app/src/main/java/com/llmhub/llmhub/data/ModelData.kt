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

    /** Total RAM as Android reports it, below the marketed size (a "12 GB" Tab S9+ shows 10.9 GiB). 0 until [init]. */
    @Volatile var totalRamBytes = 0L
        private set

    fun init(context: Context) {
        hasVulkan12 = context.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION, 0x402000)
        val memory = android.app.ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as? android.app.ActivityManager)?.getMemoryInfo(memory)
        totalRamBytes = memory.totalMem
    }
    /**
     * Unit tests only: the SoC to report instead of the device's. DownloadLinksExportTest sets it to list the
     * download links of every chip. Always null in the app.
     */
    @JvmField @Volatile var socOverride: String? = null

    fun getDeviceSoc(): String {
        socOverride?.let { return it }
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            "UNKNOWN"
        }
    }

    /** The Tensor G5's PowerVR driver runs ggml's Vulkan graphs but returns noise. */
    fun isTensorG5(): Boolean =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && Build.SOC_MODEL.equals("Tensor G5", ignoreCase = true)

    /**
     * Tensor G5 and later, which have PowerVR GPUs. ggml's Vulkan backend returns noise there (Whisper on the
     * Pixel 10 and Pixel 11) or never finishes a reply (a GGUF LLM on the Pixel 11 produced no token in 25 minutes).
     */
    fun isTensorPowerVr(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return false
        val generation = TENSOR_GENERATION.matchEntire(Build.SOC_MODEL.trim())?.groupValues?.get(1)?.toIntOrNull()
        return generation != null && generation >= 5
    }

    private val TENSOR_GENERATION = Regex("""Tensor G(\d+)""", RegexOption.IGNORE_CASE)

    /** Snapdragon (Adreno) devices, where ggml's Vulkan backend is not usable. */
    fun isSnapdragon(): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            Build.SOC_MANUFACTURER.contains("qualcomm", ignoreCase = true)
        ) return true
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else ""
        return listOf(soc, Build.HARDWARE, Build.BOARD).any { identifier ->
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

    // Snapdragon chips that default speech recognition to an accelerator and get the GGUF NPU badge. The list
    // dates from WhisperKit (gone), whose QNN 2.34 runtime had no Hexagon v85, hence no 8gen6.
    fun isQualcommNpuSupported(): Boolean {
        return getChipsetSuffix() in setOf("888", "8gen1", "8gen2", "8gen3", "8gen4", "8gen5", "7gen4")
    }

    /** llama.cpp b12631 ships Hexagon HTP kernels for v73/v75/v79/v81/v85 (SM8950 and SM8975, the 8 Elite Gen 6 chips, are v85), not v69. */
    fun isLlamaCppHexagonSupported(): Boolean = getDeviceSoc() in setOf(
        "SM8550", "SM8550P", "QCS8550", "QCM8550",
        "SM8650", "SM8650P", "SM8750", "SM8750P",
        "SM8845", "SM8850", "SM8850P", "SM8950", "SM8975",
    )

    /**
     * Snapdragons where GGUF models run on the GPU: LlamaCppInferenceService uses the OpenCL backend only when the CPU
     * also has ILRCPC (its packaged libggml-cpu needs it; otherwise GGUF falls back to the CPU). This reads the same
     * HWCAP_ILRCPC bit from /proc/cpuinfo ("ilrcpc") so the model catalog can check it without loading llama.cpp.
     */
    fun isGgufGpuSupported(): Boolean = isSnapdragon() && hasIlrcpc

    /**
     * Snapdragons where GGUF models get no GPU option: the Snapdragon llama.cpp runtime needs ILRCPC (ARMv8.4, first
     * in the ARMv9 Snapdragons: 8 Gen 1, 7 Gen 1 and newer). This hides it on the 888 (Galaxy S21 Ultra, Remote Test
     * Lab, 2026-12-03), 870, 855 and older, where old Adreno OpenCL drivers can crash on the GPU (Play vitals 4.7.2).
     */
    fun isGgufGpuBlockedChip(): Boolean = isSnapdragon() && !hasIlrcpc

    /** Whether the model settings offer the GPU for [model] on this device. */
    fun offersGpu(model: LLMModel?): Boolean =
        model?.supportsGpu == true && !(model.modelFormat == "gguf" && isGgufGpuBlockedChip())

    private val hasIlrcpc: Boolean by lazy {
        runCatching {
            java.io.File("/proc/cpuinfo").readLines()
                .filter { it.startsWith("Features") }
                .any { line -> line.substringAfter(':').split(' ').any { it == "ilrcpc" } }
        }.getOrDefault(false)
    }

    /**
     * llama.cpp Vulkan is unusable on Adreno drivers (Snapdragon uses OpenCL), on drivers below
     * Vulkan 1.2 and on the PowerVR GPUs of Tensor G5 and later, so the setting is hidden there.
     * Whisper (whisper.cpp) follows the same rule for its GPU option.
     */
    fun isLlamaCppVulkanBlocked(): Boolean = isSnapdragon() || !hasVulkan12 || isTensorPowerVr()

    /**
     * SoC tag used in the chip-specific EmbeddingGemma 2 file names
     * (e.g. `embeddinggemma-2-740m_Qualcomm_SM8650.litertlm`), or null when no
     * NPU build exists for this device.
     */
    /**
     * Tensor G5 NPU builds need Android 17's system TPU runtime. On a Pixel 10 with Android 16 every one failed to load
     * on BrowserStack (2026-12-03): LiteRT's Google Tensor dispatch returns no hooks and the runtime reports "Unsupported
     * graph version 7, runtime supports up to 6" (Gemma 3 1B, Gemma 4 E2B, EmbeddingGemma 2, Stable Diffusion, video).
     */
    fun tensorNpuRuntimeReady(): Boolean = !isTensorG5() || Build.VERSION.SDK_INT >= 37

    fun getEmbeddingGemma2NpuTag(): String? {
        val soc = getDeviceSoc().uppercase().replace(Regex("[^A-Z0-9]"), "")
        return when (soc) {
            "TENSORG5" -> "Google_Tensor_G5".takeIf { tensorNpuRuntimeReady() }
            "TENSORG6" -> "Google_Tensor_G6"
            "SM8550", "SM8550P" -> "Qualcomm_SM8550"
            "SM8650", "SM8650P" -> "Qualcomm_SM8650"
            "SM8750", "SM8750P" -> "Qualcomm_SM8750"
            "SM8850", "SM8850P" -> "Qualcomm_SM8850"
            "QCS8275" -> "Qualcomm_QCS8275"
            else -> when {
                soc.startsWith("MT6991") -> "MediaTek_MT6991"
                soc.startsWith("MT6993") -> "MediaTek_MT6993"
                else -> null
            }
        }
    }

    /**
     * Normalize chipset suffix for SD QNN package naming.
     * Current hosted SD-QNN variants are keyed as 8gen1 and 8gen2, where 8gen2 is
     * also used for newer chips (8gen3/8gen4/8s/Elite class) for compatibility.
     */
    fun getSdQnnPackageSuffix(): String {
        return when (getChipsetSuffix()) {
            "8gen1" -> "8gen1"
            // 8gen6 (v85) runs the 8gen2 context binaries through QAIRT 2.52 (SDBackendService).
            "8gen2", "8gen3", "8gen4", "8gen5", "8gen6" -> "8gen2"
            else -> "min"
        }
    }

    /** Hexagon v85 and newer: QNN 2.28 (assets/qnnlibs) cannot drive the HTP; QAIRT 2.52 can. */
    fun needsQairtForQnn(): Boolean = getChipsetSuffix() == "8gen6"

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

    /**
     * Object Eraser (image inpainting) models, run with LiteRT CompiledModel on the GPU with automatic CPU
     * fallback (no NPU). Stored in files/inpaint_models/<safe name>/model.tflite (see InpaintModels).
     */
    val inpaintingModels = listOf(
        LLMModel(
            name = InpaintModels.MIGAN_NAME,
            description = "MI-GAN 512 (Places2) object eraser powered by LiteRT. Fast fill for small objects, GPU with automatic CPU fallback. Works on all devices. ~16 MB download.",
            url = "https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT/resolve/179a35d8e8a518f6253f9c42fc9b412c6438cf7c/migan_fp16.tflite",
            category = InpaintModels.CATEGORY,
            sizeBytes = 16312640L,
            source = "litert-community/MI-GAN-512-Places2-LiteRT (Picsart AI Research, MIT)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = InpaintModels.LAMA_NAME,
            description = "Big LaMa 512 object eraser powered by LiteRT. Better fill for larger objects, GPU with automatic CPU fallback (slow on CPU). ~104 MB download.",
            url = "https://huggingface.co/Dineshsoudagar/big-lama-512-LiteRT/resolve/32e8ffaa7149aa2d679e0f5bb821b41ece9b5a04/lama_512_fp16.tflite",
            category = InpaintModels.CATEGORY,
            sizeBytes = 104462512L,
            source = "Dineshsoudagar/big-lama-512-LiteRT (Samsung AI Center LaMa, Apache-2.0)",
            supportsVision = false,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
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

    val ttsModels = listOf(
        LLMModel(
            name = PocketTtsModel.NAME,
            description = "PocketTTS.cpp: English speech with on-device voice cloning. Import a reference clip in Settings or Text to Speech.",
            url = PocketTtsModel.url(PocketTtsModel.coreFiles.keys.first()),
            category = "tts",
            sizeBytes = PocketTtsModel.coreFiles.values.sum(),
            source = "Kyutai · CC-BY-4.0 / PocketTTS.cpp · MIT",
            supportsVision = false, supportsAudio = true, supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0, modelFormat = "onnx",
            additionalFiles = PocketTtsModel.coreFiles.keys.drop(1).map(PocketTtsModel::url)
        ),
        LLMModel(
            name = SupertonicModel.NAME,
            description = "Supertonic 3: offline speech in 31 languages. Download preset voices in Settings.",
            url = "${SupertonicModel.BASE_URL}/onnx/duration_predictor.onnx",
            category = "tts",
            sizeBytes = SupertonicModel.coreFiles.values.sum(),
            source = "Supertone · OpenRAIL-M",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "onnx",
            additionalFiles = SupertonicModel.coreFiles.keys.drop(1).map { "${SupertonicModel.BASE_URL}/onnx/$it" }
        ),
        LLMModel(
            name = SupertonicModel.FP16_NAME,
            description = "Supertonic 3 FP16: smaller offline speech model for 31 languages. Uses the same preset and imported voices in Settings.",
            url = "${SupertonicModel.FP16_BASE_URL}/fp16/onnx/duration_predictor.onnx",
            category = "tts",
            sizeBytes = SupertonicModel.fp16CoreFiles.values.sum(),
            source = "Supertone · Kyumdroid · OpenRAIL-M",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "onnx",
            additionalFiles = SupertonicModel.fp16CoreFiles.keys.drop(1).map { "${SupertonicModel.FP16_BASE_URL}/fp16/onnx/$it" }
        ),
        LLMModel(
            name = LiteRtTtsModel.KOKORO_NAME,
            description = "Kokoro-82M in Google's LiteRT-LM format, as used by AI Edge Gallery. One file with all 54 voices in 9 languages built in, GPU accelerated. ~295 MB download.",
            url = LiteRtTtsModel.KOKORO_URL,
            category = "tts",
            sizeBytes = LiteRtTtsModel.KOKORO_SIZE,
            source = "hexgrad (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = LiteRtTtsModel.POCKET_NAME,
            description = "PocketTTS 100M in Google's LiteRT-LM format, as used by AI Edge Gallery. 14 built-in voices across English, French, German, Spanish, Italian, Portuguese and Dutch. ~760 MB download.",
            url = LiteRtTtsModel.POCKET_URL,
            category = "tts",
            sizeBytes = LiteRtTtsModel.POCKET_SIZE,
            source = "Kyutai · CC-BY-4.0 (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = LiteRtTtsModel.PHONON_NAME,
            description = "Phonon 31M by Gradium in Google's LiteRT-LM format. Small, fast English speech with 5 built-in voices; starts speaking in about 50 ms. ~84 MB download.",
            url = LiteRtTtsModel.PHONON_URL,
            category = "tts",
            sizeBytes = LiteRtTtsModel.PHONON_SIZE,
            source = "Gradium · Apache-2.0 (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = "Kokoro-82M (ONNX Quantized)",
            description = "8-bit integer quantized Kokoro-82M ONNX model. Good balance of speed and size. ~92 MB download.",
            url = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/468588286ebb2dd77c25b9771e5d165896538cce/onnx/model_quantized.onnx",
            category = "tts",
            sizeBytes = 92361116L,
            source = "hexgrad (ONNX Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/468588286ebb2dd77c25b9771e5d165896538cce/tokenizer.json",
                "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/468588286ebb2dd77c25b9771e5d165896538cce/config.json",
                "https://raw.githubusercontent.com/puff-dayo/Kokoro-82M-Android/latest/app/src/main/res/raw/cmudict_ipa.dict"
            )
        ),
        LLMModel(
            name = "Kokoro-82M (ONNX FP32)",
            description = "Full-precision floating-point Kokoro-82M ONNX model. Maximum quality speech synthesis. ~326 MB download.",
            url = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/468588286ebb2dd77c25b9771e5d165896538cce/onnx/model.onnx",
            category = "tts",
            sizeBytes = 325532232L,
            source = "hexgrad (ONNX Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/468588286ebb2dd77c25b9771e5d165896538cce/tokenizer.json",
                "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/468588286ebb2dd77c25b9771e5d165896538cce/config.json",
                "https://raw.githubusercontent.com/puff-dayo/Kokoro-82M-Android/latest/app/src/main/res/raw/cmudict_ipa.dict"
            )
        )
    )

    val baseModels = listOf(
        // Gemma-3 1B Models
        LLMModel(
            name = "Gemma-3 1B (INT4, 2k)",
            description = "Google Gemma-3 1B with INT4 quantization and a 2k context window. Optimized for mobile devices. Ready to download from HuggingFace (529MB)",
            url = "https://huggingface.co/timmyboy26/Gemma3-1B-IT/resolve/cd5aed3aa79603a6e3fabd7fc1e5ce19de10be98/Gemma3-1B-IT_multi-prefill-seq_q4_ekv2048.task?download=true",
            category = "text",
            sizeBytes = 554661246L, // 529MB (actual size from HuggingFace)
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 2048,
            modelFormat = "task"
        ),
        LLMModel(
            name = "Gemma-3 1B (INT8, 1.2k)",
            description = "Higher quality INT8 version of Gemma-3 1B with a 1.2k context window. Ready to download from HuggingFace (1005MB)",
            url = "https://huggingface.co/timmyboy26/Gemma3-1B-IT/resolve/cd5aed3aa79603a6e3fabd7fc1e5ce19de10be98/Gemma3-1B-IT_multi-prefill-seq_q8_ekv1280.task?download=true",
            category = "text",
            sizeBytes = 1054012582L, // 1005MB (actual size from HuggingFace)
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 1280,
            modelFormat = "task"
        ),
        LLMModel(
            name = "Gemma-3 1B (INT8, 2k)",
            description = "Higher quality INT8 version of Gemma-3 1B with a 2k context window. Ready to download from HuggingFace (1024MB)",
            url = "https://huggingface.co/timmyboy26/Gemma3-1B-IT/resolve/cd5aed3aa79603a6e3fabd7fc1e5ce19de10be98/Gemma3-1B-IT_multi-prefill-seq_q8_ekv2048.task?download=true",
            category = "text",
            sizeBytes = 1073765694L, // 1024MB (actual size from HuggingFace)
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 2048,
            modelFormat = "task"
        ),
        LLMModel(
            name = "Gemma-3 1B (INT8, 4k)",
            description = "Higher quality INT8 version of Gemma-3 1B with a large 4k context window. Ready to download from HuggingFace (1005MB)",
            url = "https://huggingface.co/timmyboy26/Gemma3-1B-IT/resolve/cd5aed3aa79603a6e3fabd7fc1e5ce19de10be98/Gemma3-1B-IT_multi-prefill-seq_q8_ekv4096.task?download=true",
            category = "text",
            sizeBytes = 1054023846L, // 1005MB (actual size from HuggingFace)
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 4096,
            modelFormat = "task"
        ),

        // Llama-3.2 1B GGUF Models from bartowski
        LLMModel(
            name = "Llama-3.2 1B (IQ3_M)",
            description = "Llama 3.2 1B with IQ3_M quantization. Smallest size, great for low-memory devices. 128k context. (657MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-IQ3_M.gguf?download=true",
            category = "text",
            sizeBytes = 657000000L, // 657 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (IQ4_XS)",
            description = "Llama 3.2 1B with IQ4_XS quantization. Optimized 4-bit. 128k context. (743MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-IQ4_XS.gguf?download=true",
            category = "text",
            sizeBytes = 743000000L, // 743 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q3_K_L)",
            description = "Llama 3.2 1B with Q3_K_L quantization. Large 3-bit variant. 128k context. (733MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q3_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 733000000L, // 733 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q3_K_XL)",
            description = "Llama 3.2 1B with Q3_K_XL quantization. Extra-large 3-bit variant. 128k context. (796MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q3_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 796000000L, // 796 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q4_0)",
            description = "Llama 3.2 1B with Q4_0 quantization. Standard 4-bit, good balance. 128k context. (773MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 773000000L, // 773 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q4_0_4_4)",
            description = "Llama 3.2 1B with Q4_0_4_4 quantization. 4-bit ARM-optimized. 128k context. (771MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0_4_4.gguf?download=true",
            category = "text",
            sizeBytes = 771000000L, // 771 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q4_0_4_8)",
            description = "Llama 3.2 1B with Q4_0_4_8 quantization. 4-bit ARM-optimized. 128k context. (771MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0_4_8.gguf?download=true",
            category = "text",
            sizeBytes = 771000000L, // 771 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q4_0_8_8)",
            description = "Llama 3.2 1B with Q4_0_8_8 quantization. 4-bit ARM-optimized. 128k context. (771MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0_8_8.gguf?download=true",
            category = "text",
            sizeBytes = 771000000L, // 771 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q4_K_L)",
            description = "Llama 3.2 1B with Q4_K_L quantization. Large K-quant 4-bit. 128k context. (871MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 871000000L, // 871 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q4_K_M)",
            description = "Llama 3.2 1B with Q4_K_M quantization. Medium K-quant 4-bit, recommended. 128k context. (808MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 808000000L, // 808 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q4_K_S)",
            description = "Llama 3.2 1B with Q4_K_S quantization. Small K-quant 4-bit. 128k context. (776MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 776000000L, // 776 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q5_K_L)",
            description = "Llama 3.2 1B with Q5_K_L quantization. Large K-quant 5-bit. 128k context. (975MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q5_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 975000000L, // 975 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q5_K_M)",
            description = "Llama 3.2 1B with Q5_K_M quantization. Medium K-quant 5-bit, high quality. 128k context. (912MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 912000000L, // 912 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q5_K_S)",
            description = "Llama 3.2 1B with Q5_K_S quantization. Small K-quant 5-bit. 128k context. (893MB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q5_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 893000000L, // 893 MB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q6_K)",
            description = "Llama 3.2 1B with Q6_K quantization. 6-bit, very high quality. 128k context. (1.02GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 1020000000L, // 1.02 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q6_K_L)",
            description = "Llama 3.2 1B with Q6_K_L quantization. Large 6-bit, highest quality. 128k context. (1.09GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q6_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 1090000000L, // 1.09 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (Q8_0)",
            description = "Llama 3.2 1B with Q8_0 quantization. 8-bit, near-original quality. 128k context. (1.32GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 1320000000L, // 1.32 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 1B (f16)",
            description = "Llama 3.2 1B with f16 (full precision). Maximum quality, largest size. 128k context. (2.48GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-f16.gguf?download=true",
            category = "text",
            sizeBytes = 2480000000L, // 2.48 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // Llama-3.2 3B GGUF Models from bartowski
        LLMModel(
            name = "Llama-3.2 3B (IQ3_M)",
            description = "Llama 3.2 3B with IQ3_M quantization. Smallest size, great for low-memory devices. 128k context. (1.6GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-IQ3_M.gguf?download=true",
            category = "text",
            sizeBytes = 1600000000L, // 1.6 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (IQ4_XS)",
            description = "Llama 3.2 3B with IQ4_XS quantization. Optimized 4-bit. 128k context. (1.83GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-IQ4_XS.gguf?download=true",
            category = "text",
            sizeBytes = 1830000000L, // 1.83 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q3_K_L)",
            description = "Llama 3.2 3B with Q3_K_L quantization. Large 3-bit variant. 128k context. (1.82GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q3_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 1820000000L, // 1.82 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q3_K_XL)",
            description = "Llama 3.2 3B with Q3_K_XL quantization. Extra-large 3-bit variant. 128k context. (1.91GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q3_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 1910000000L, // 1.91 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q4_0)",
            description = "Llama 3.2 3B with Q4_0 quantization. Standard 4-bit, good balance. 128k context. (1.92GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 1920000000L, // 1.92 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q4_0_4_4)",
            description = "Llama 3.2 3B with Q4_0_4_4 quantization. 4-bit ARM-optimized. 128k context. (1.92GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0_4_4.gguf?download=true",
            category = "text",
            sizeBytes = 1920000000L, // 1.92 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q4_0_4_8)",
            description = "Llama 3.2 3B with Q4_0_4_8 quantization. 4-bit ARM-optimized. 128k context. (1.92GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0_4_8.gguf?download=true",
            category = "text",
            sizeBytes = 1920000000L, // 1.92 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q4_0_8_8)",
            description = "Llama 3.2 3B with Q4_0_8_8 quantization. 4-bit ARM-optimized. 128k context. (1.92GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0_8_8.gguf?download=true",
            category = "text",
            sizeBytes = 1920000000L, // 1.92 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q4_K_L)",
            description = "Llama 3.2 3B with Q4_K_L quantization. Large K-quant 4-bit. 128k context. (2.11GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 2110000000L, // 2.11 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q4_K_M)",
            description = "Llama 3.2 3B with Q4_K_M quantization. Medium K-quant 4-bit, recommended. 128k context. (2.02GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 2020000000L, // 2.02 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q4_K_S)",
            description = "Llama 3.2 3B with Q4_K_S quantization. Small K-quant 4-bit. 128k context. (1.93GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 1930000000L, // 1.93 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q5_K_L)",
            description = "Llama 3.2 3B with Q5_K_L quantization. Large K-quant 5-bit. 128k context. (2.42GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q5_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 2420000000L, // 2.42 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q5_K_M)",
            description = "Llama 3.2 3B with Q5_K_M quantization. Medium K-quant 5-bit, high quality. 128k context. (2.32GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 2320000000L, // 2.32 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q5_K_S)",
            description = "Llama 3.2 3B with Q5_K_S quantization. Small K-quant 5-bit. 128k context. (2.27GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q5_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 2270000000L, // 2.27 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q6_K)",
            description = "Llama 3.2 3B with Q6_K quantization. 6-bit, very high quality. 128k context. (2.64GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 2640000000L, // 2.64 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q6_K_L)",
            description = "Llama 3.2 3B with Q6_K_L quantization. Large 6-bit, highest quality. 128k context. (2.74GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q6_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 2740000000L, // 2.74 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (Q8_0)",
            description = "Llama 3.2 3B with Q8_0 quantization. 8-bit, near-original quality. 128k context. (3.42GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 3420000000L, // 3.42 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Llama-3.2 3B (f16)",
            description = "Llama 3.2 3B with f16 (full precision). Maximum quality, largest size. 128k context. (6.43GB)",
            url = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-f16.gguf?download=true",
            category = "text",
            sizeBytes = 6430000000L, // 6.43 GB
            source = "Meta via bartowski",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // Granite 4.0 H-Tiny 7B models (IBM)
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q2_K)",
            description = "IBM Granite 4.0 H-Tiny with Q2_K quantization. Smallest size. 128k context. (2.59GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q2_K.gguf?download=true",
            category = "text",
            sizeBytes = 2590000000L, // 2.59 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q3_K_S)",
            description = "IBM Granite 4.0 H-Tiny with Q3_K_S quantization. Balanced size. 128k context. (3.06GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q3_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 3060000000L, // 3.06 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q3_K_M)",
            description = "IBM Granite 4.0 H-Tiny with Q3_K_M quantization. Good quality. 128k context. (3.35GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q3_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 3350000000L, // 3.35 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q3_K_L)",
            description = "IBM Granite 4.0 H-Tiny with Q3_K_L quantization. Better quality. 128k context. (3.6GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q3_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 3600000000L, // 3.6 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q4_0)",
            description = "IBM Granite 4.0 H-Tiny with Q4_0 quantization. Good balance. 128k context. (3.96GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 3960000000L, // 3.96 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q4_K_S)",
            description = "IBM Granite 4.0 H-Tiny with Q4_K_S quantization. High quality. 128k context. (4GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 4000000000L, // 4 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q4_K_M)",
            description = "IBM Granite 4.0 H-Tiny with Q4_K_M quantization. Very high quality. 128k context. (4.23GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 4230000000L, // 4.23 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q4_1)",
            description = "IBM Granite 4.0 H-Tiny with Q4_1 quantization. Enhanced quality. 128k context. (4.39GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_1.gguf?download=true",
            category = "text",
            sizeBytes = 4390000000L, // 4.39 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q5_K_S)",
            description = "IBM Granite 4.0 H-Tiny with Q5_K_S quantization. Excellent quality. 128k context. (4.81GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 4810000000L, // 4.81 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q5_0)",
            description = "IBM Granite 4.0 H-Tiny with Q5_0 quantization. Near-lossless. 128k context. (4.81GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_0.gguf?download=true",
            category = "text",
            sizeBytes = 4810000000L, // 4.81 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q5_K_M)",
            description = "IBM Granite 4.0 H-Tiny with Q5_K_M quantization. Superior quality. 128k context. (4.95GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 4950000000L, // 4.95 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q5_1)",
            description = "IBM Granite 4.0 H-Tiny with Q5_1 quantization. Premium quality. 128k context. (5.23GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q5_1.gguf?download=true",
            category = "text",
            sizeBytes = 5230000000L, // 5.23 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q6_K)",
            description = "IBM Granite 4.0 H-Tiny with Q6_K quantization. Outstanding quality. 128k context. (5.71GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 5710000000L, // 5.71 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 7, recommendedRamGB = 8),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Tiny (Q8_0)",
            description = "IBM Granite 4.0 H-Tiny with Q8_0 quantization. Ultimate quality. 128k context. (7.39GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 7390000000L, // 7.39 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // Granite 4.0 H-Small 32B models (IBM)
        LLMModel(
            name = "Granite 4.0 H-Small (Q2_K)",
            description = "IBM Granite 4.0 H-Small with Q2_K quantization. Smallest size. 128k context. (11.8GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q2_K.gguf?download=true",
            category = "text",
            sizeBytes = 11800000000L, // 11.8 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 14),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q3_K_S)",
            description = "IBM Granite 4.0 H-Small with Q3_K_S quantization. Balanced size. 128k context. (14.1GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q3_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 14100000000L, // 14.1 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 14, recommendedRamGB = 16),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q3_K_M)",
            description = "IBM Granite 4.0 H-Small with Q3_K_M quantization. Good quality. 128k context. (15.4GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q3_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 15400000000L, // 15.4 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 15, recommendedRamGB = 18),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q3_K_L)",
            description = "IBM Granite 4.0 H-Small with Q3_K_L quantization. Better quality. 128k context. (16.5GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q3_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 16500000000L, // 16.5 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 16, recommendedRamGB = 20),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q4_0)",
            description = "IBM Granite 4.0 H-Small with Q4_0 quantization. Good balance. 128k context. (18.3GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 18300000000L, // 18.3 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 22),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q4_K_S)",
            description = "IBM Granite 4.0 H-Small with Q4_K_S quantization. High quality. 128k context. (18.4GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 18400000000L, // 18.4 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 22),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q4_K_M)",
            description = "IBM Granite 4.0 H-Small with Q4_K_M quantization. Very high quality. 128k context. (19.5GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 19500000000L, // 19.5 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 19, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q4_1)",
            description = "IBM Granite 4.0 H-Small with Q4_1 quantization. Enhanced quality. 128k context. (20.3GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q4_1.gguf?download=true",
            category = "text",
            sizeBytes = 20300000000L, // 20.3 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q5_0)",
            description = "IBM Granite 4.0 H-Small with Q5_0 quantization. Near-lossless. 128k context. (22.2GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_0.gguf?download=true",
            category = "text",
            sizeBytes = 22200000000L, // 22.2 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 22, recommendedRamGB = 26),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q5_K_S)",
            description = "IBM Granite 4.0 H-Small with Q5_K_S quantization. Excellent quality. 128k context. (22.2GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 22200000000L, // 22.2 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 22, recommendedRamGB = 26),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q5_K_M)",
            description = "IBM Granite 4.0 H-Small with Q5_K_M quantization. Superior quality. 128k context. (22.9GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 22900000000L, // 22.9 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 23, recommendedRamGB = 26),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q5_1)",
            description = "IBM Granite 4.0 H-Small with Q5_1 quantization. Premium quality. 128k context. (24.2GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q5_1.gguf?download=true",
            category = "text",
            sizeBytes = 24200000000L, // 24.2 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 24, recommendedRamGB = 28),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q6_K)",
            description = "IBM Granite 4.0 H-Small with Q6_K quantization. Outstanding quality. 128k context. (26.5GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 26500000000L, // 26.5 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 26, recommendedRamGB = 30),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (Q8_0)",
            description = "IBM Granite 4.0 H-Small with Q8_0 quantization. Ultimate quality. 128k context. (34.3GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 34300000000L, // 34.3 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 34, recommendedRamGB = 40),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.0 H-Small (f16)",
            description = "IBM Granite 4.0 H-Small with f16 (full precision). Maximum quality, largest size. 128k context. (64.4GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/resolve/main/granite-4.0-h-small-f16.gguf?download=true",
            category = "text",
            sizeBytes = 64400000000L, // 64.4 GB
            source = "IBM Granite",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 64, recommendedRamGB = 80),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // Granite 4.2 3B Models (IBM)
        LLMModel(
            name = "Granite 4.2 3B (Q4_0)",
            description = "IBM Granite 4.2 3B reasoning model with Q4_0 quantization. Standard 4-bit balance with built-in chain-of-thought thinking. 128k context. (2.13GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 2129118752L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q4_1)",
            description = "IBM Granite 4.2 3B reasoning model with Q4_1 quantization. Enhanced 4-bit quality with built-in chain-of-thought thinking. 128k context. (2.34GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_1.gguf?download=true",
            category = "text",
            sizeBytes = 2341783072L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q4_K_S)",
            description = "IBM Granite 4.2 3B reasoning model with Q4_K_S quantization. High quality compact with built-in chain-of-thought thinking. 128k context. (2.14GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 2142881312L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q4_K_M)",
            description = "IBM Granite 4.2 3B reasoning model with Q4_K_M quantization. Very high quality recommended with built-in chain-of-thought thinking. 128k context. (2.24GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 2244011552L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q5_0)",
            description = "IBM Granite 4.2 3B reasoning model with Q5_0 quantization. Near-lossless with built-in chain-of-thought thinking. 128k context. (2.55GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_0.gguf?download=true",
            category = "text",
            sizeBytes = 2554447392L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q5_1)",
            description = "IBM Granite 4.2 3B reasoning model with Q5_1 quantization. Premium quality with built-in chain-of-thought thinking. 128k context. (2.77GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_1.gguf?download=true",
            category = "text",
            sizeBytes = 2767111712L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q5_K_S)",
            description = "IBM Granite 4.2 3B reasoning model with Q5_K_S quantization. Excellent quality with built-in chain-of-thought thinking. 128k context. (2.55GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 2554447392L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q5_K_M)",
            description = "IBM Granite 4.2 3B reasoning model with Q5_K_M quantization. Superior quality with built-in chain-of-thought thinking. 128k context. (2.61GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 2613634592L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q6_K)",
            description = "IBM Granite 4.2 3B reasoning model with Q6_K quantization. Outstanding quality with built-in chain-of-thought thinking. 128k context. (3.01GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 3006359072L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (Q8_0)",
            description = "IBM Granite 4.2 3B reasoning model with Q8_0 quantization. Ultimate quality with built-in chain-of-thought thinking. 128k context. (3.89GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 3892651552L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 3B (bf16)",
            description = "IBM Granite 4.2 3B reasoning model with bf16 quantization. Full precision unquantized with built-in chain-of-thought thinking. 128k context. (7.32GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/c40945d71cd90f249a56985e8155551a9188dc30/granite-4.2-3b-bf16.gguf?download=true",
            category = "text",
            sizeBytes = 7323461152L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 9, recommendedRamGB = 12),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // Granite 4.2 8B Models (IBM)
        LLMModel(
            name = "Granite 4.2 8B (Q2_K)",
            description = "IBM Granite 4.2 8B reasoning model with Q2_K quantization. Smallest size with built-in chain-of-thought thinking. 128k context. (3.41GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q2_K.gguf?download=true",
            category = "text",
            sizeBytes = 3412312192L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q3_K_S)",
            description = "IBM Granite 4.2 8B reasoning model with Q3_K_S quantization. Balanced size with built-in chain-of-thought thinking. 128k context. (3.94GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q3_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 3942957184L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q3_K_M)",
            description = "IBM Granite 4.2 8B reasoning model with Q3_K_M quantization. Good quality with built-in chain-of-thought thinking. 128k context. (4.35GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q3_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 4347052160L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q3_K_L)",
            description = "IBM Granite 4.2 8B reasoning model with Q3_K_L quantization. Better quality with built-in chain-of-thought thinking. 128k context. (4.70GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q3_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 4699897984L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q4_0)",
            description = "IBM Granite 4.2 8B reasoning model with Q4_0 quantization. Standard 4-bit balance with built-in chain-of-thought thinking. 128k context. (5.06GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 5055955072L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q4_1)",
            description = "IBM Granite 4.2 8B reasoning model with Q4_1 quantization. Enhanced 4-bit quality with built-in chain-of-thought thinking. 128k context. (5.58GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_1.gguf?download=true",
            category = "text",
            sizeBytes = 5579718784L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q4_K_S)",
            description = "IBM Granite 4.2 8B reasoning model with Q4_K_S quantization. High quality compact with built-in chain-of-thought thinking. 128k context. (5.09GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 5090820224L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q4_K_M)",
            description = "IBM Granite 4.2 8B reasoning model with Q4_K_M quantization. Very high quality recommended with built-in chain-of-thought thinking. 128k context. (5.35GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 5347917952L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q5_0)",
            description = "IBM Granite 4.2 8B reasoning model with Q5_0 quantization. Near-lossless with built-in chain-of-thought thinking. 128k context. (6.10GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_0.gguf?download=true",
            category = "text",
            sizeBytes = 6103482496L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q5_1)",
            description = "IBM Granite 4.2 8B reasoning model with Q5_1 quantization. Premium quality with built-in chain-of-thought thinking. 128k context. (6.63GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_1.gguf?download=true",
            category = "text",
            sizeBytes = 6627246208L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q5_K_S)",
            description = "IBM Granite 4.2 8B reasoning model with Q5_K_S quantization. Excellent quality with built-in chain-of-thought thinking. 128k context. (6.10GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 6103482496L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q5_K_M)",
            description = "IBM Granite 4.2 8B reasoning model with Q5_K_M quantization. Superior quality with built-in chain-of-thought thinking. 128k context. (6.25GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 6253887616L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q6_K)",
            description = "IBM Granite 4.2 8B reasoning model with Q6_K quantization. Outstanding quality with built-in chain-of-thought thinking. 128k context. (7.22GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 7216480384L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 9, recommendedRamGB = 12),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (Q8_0)",
            description = "IBM Granite 4.2 8B reasoning model with Q8_0 quantization. Ultimate quality with built-in chain-of-thought thinking. 128k context. (9.35GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 9345613952L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 11, recommendedRamGB = 14),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 8B (bf16)",
            description = "IBM Granite 4.2 8B reasoning model with bf16 quantization. Full precision unquantized with built-in chain-of-thought thinking. 128k context. (17.59GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/93f3f6a8938ee922b784cf4e5b4203cd3428df8f/granite-4.2-8b-bf16.gguf?download=true",
            category = "text",
            sizeBytes = 17587421312L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // Granite 4.2 30B Models (IBM)
        LLMModel(
            name = "Granite 4.2 30B (Q2_K)",
            description = "IBM Granite 4.2 30B reasoning model with Q2_K quantization. Smallest size with built-in chain-of-thought thinking. 128k context. (10.86GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q2_K.gguf?download=true",
            category = "text",
            sizeBytes = 10858656480L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q3_K_S)",
            description = "IBM Granite 4.2 30B reasoning model with Q3_K_S quantization. Balanced size with built-in chain-of-thought thinking. 128k context. (12.75GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q3_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 12745896672L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 15, recommendedRamGB = 18),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q3_K_M)",
            description = "IBM Granite 4.2 30B reasoning model with Q3_K_M quantization. Good quality with built-in chain-of-thought thinking. 128k context. (14.13GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q3_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 14133162720L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 15, recommendedRamGB = 18),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q3_K_L)",
            description = "IBM Granite 4.2 30B reasoning model with Q3_K_L quantization. Better quality with built-in chain-of-thought thinking. 128k context. (15.31GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q3_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 15306519264L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 15, recommendedRamGB = 18),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q4_0)",
            description = "IBM Granite 4.2 30B reasoning model with Q4_0 quantization. Standard 4-bit balance with built-in chain-of-thought thinking. 128k context. (16.58GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 16579556064L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q4_1)",
            description = "IBM Granite 4.2 30B reasoning model with Q4_1 quantization. Enhanced 4-bit quality with built-in chain-of-thought thinking. 128k context. (18.38GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_1.gguf?download=true",
            category = "text",
            sizeBytes = 18383631072L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q4_K_S)",
            description = "IBM Granite 4.2 30B reasoning model with Q4_K_S quantization. High quality compact with built-in chain-of-thought thinking. 128k context. (16.72GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 16715870944L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q4_K_M)",
            description = "IBM Granite 4.2 30B reasoning model with Q4_K_M quantization. Very high quality recommended with built-in chain-of-thought thinking. 128k context. (17.72GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 17721455328L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q5_0)",
            description = "IBM Granite 4.2 30B reasoning model with Q5_0 quantization. Near-lossless with built-in chain-of-thought thinking. 128k context. (20.19GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_0.gguf?download=true",
            category = "text",
            sizeBytes = 20187706080L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 22, recommendedRamGB = 28),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q5_1)",
            description = "IBM Granite 4.2 30B reasoning model with Q5_1 quantization. Premium quality with built-in chain-of-thought thinking. 128k context. (21.99GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_1.gguf?download=true",
            category = "text",
            sizeBytes = 21991781088L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 22, recommendedRamGB = 28),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q5_K_S)",
            description = "IBM Granite 4.2 30B reasoning model with Q5_K_S quantization. Excellent quality with built-in chain-of-thought thinking. 128k context. (20.19GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_K_S.gguf?download=true",
            category = "text",
            sizeBytes = 20187706080L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 22, recommendedRamGB = 28),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q5_K_M)",
            description = "IBM Granite 4.2 30B reasoning model with Q5_K_M quantization. Superior quality with built-in chain-of-thought thinking. 128k context. (20.78GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 20775957216L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 22, recommendedRamGB = 28),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q6_K)",
            description = "IBM Granite 4.2 30B reasoning model with Q6_K quantization. Outstanding quality with built-in chain-of-thought thinking. 128k context. (24.02GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 24021365472L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 26, recommendedRamGB = 32),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (Q8_0)",
            description = "IBM Granite 4.2 30B reasoning model with Q8_0 quantization. Ultimate quality with built-in chain-of-thought thinking. 128k context. (58.56GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 31111705312L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 34, recommendedRamGB = 40),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.2 30B (bf16)",
            description = "IBM Granite 4.2 30B reasoning model in full bfloat16 precision (2 shards). Maximum quality with built-in chain-of-thought thinking. 128k context. (58.56GB)",
            url = "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-bf16-00001-of-00002.gguf?download=true",
            category = "text",
            sizeBytes = 58558182336L,
            source = "IBM Granite",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 62, recommendedRamGB = 72),
            contextWindowSize = 131072,
            modelFormat = "gguf",
            additionalFiles = listOf(
                "https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF/resolve/27b350a791e81d9a4d1ddca1c49282e9ec533768/granite-4.2-30b-bf16-00002-of-00002.gguf?download=true"
            )
        ),

        // Phi-4 Mini updated to user-provided litertlm link
        LLMModel(
            name = "Phi-4 Mini (INT8, 4k)",
            description = "Phi-4 Mini INT8 variant in LiteRT LM format (litertlm).",
            url = "https://huggingface.co/litert-community/Phi-4-mini-instruct/resolve/56afc01737f19f1b3fc9713be1f9cc859e4684b6/Phi-4-mini-instruct_multi-prefill-seq_q8_ekv4096.litertlm?download=true",
            category = "text",
            sizeBytes = 3910090752L, // 3.91 GB as reported on HuggingFace file page
            source = "Microsoft via LiteRT Community",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 4096,
            modelFormat = "litertlm"
        ),

        // LFM-2.5 1.2B Instruct Models (LiquidAI GGUF)
        LLMModel(
            name = "LFM-2.5 1.2B Instruct (Q4_0)",
            description = "LiquidAI's 1.2B instruct model. Q4_0 quantization. 128k context.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 696000000L, // 696 MB (actual HF file size)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 1.2B Instruct (Q4_K_M)",
            description = "LiquidAI's 1.2B instruct model. Q4_K_M quantization. 128k context.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 731000000L, // 731 MB (actual HF file size)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 1.2B Instruct (Q8_0)",
            description = "LiquidAI's 1.2B instruct model. Q8_0 quantization. 128k context.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 1250000000L, // 1.25 GB (actual HF file size)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),

        // LFM-2.5 1.2B Thinking Models (LiquidAI GGUF)
        LLMModel(
            name = "LFM-2.5 1.2B Thinking (Q4_0)",
            description = "LiquidAI's 1.2B thinking model. Q4_0 quantization. 128k context. Supports 'thinking' mode.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/main/LFM2.5-1.2B-Thinking-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 696000000L, // 696 MB (actual HF file size)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 1.2B Thinking (Q4_K_M)",
            description = "LiquidAI's 1.2B thinking model. Q4_K_M quantization. 128k context. Supports 'thinking' mode.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/main/LFM2.5-1.2B-Thinking-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 731000000L, // 731 MB (actual HF file size)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 1.2B Thinking (Q8_0)",
            description = "LiquidAI's 1.2B thinking model. Q8_0 quantization. 128k context. Supports 'thinking' mode.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/main/LFM2.5-1.2B-Thinking-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 1250000000L, // 1.25 GB (actual HF file size)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),

        // LFM-2.5 2.6B Models (LiquidAI GGUF)
        LLMModel(
            name = "LFM-2.5 2.6B (Q4_0)",
            description = "LiquidAI's 2.6B parameter hybrid model. Q4_0 quantization. 128k context. (1.59GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 1593894720L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 2.6B (Q4_K_M)",
            description = "LiquidAI's 2.6B parameter hybrid model. Q4_K_M quantization, recommended. 128k context. (1.67GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 1674454848L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 2.6B (Q5_K_M)",
            description = "LiquidAI's 2.6B parameter hybrid model. Q5_K_M quantization. 128k context. (1.94GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 1939744576L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 2.6B (Q6_K)",
            description = "LiquidAI's 2.6B parameter hybrid model. Q6_K quantization. 128k context. (2.22GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 2221614912L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 2.6B (Q8_0)",
            description = "LiquidAI's 2.6B parameter hybrid model. Q8_0 quantization. 128k context. (2.87GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 2874779456L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 2.6B (BF16)",
            description = "LiquidAI's 2.6B parameter hybrid model. BF16 (bfloat16 precision) variant. 128k context. (5.40GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-BF16.gguf?download=true",
            category = "text",
            sizeBytes = 5403158336L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 7, recommendedRamGB = 9),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 2.6B (F16)",
            description = "LiquidAI's 2.6B parameter hybrid model. F16 (float16 precision) variant. 128k context. (5.40GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/b421ad1d549afeda6a0fb2ad3a697cb5a7879adc/LFM2.5-2.6B-F16.gguf?download=true",
            category = "text",
            sizeBytes = 5403158336L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 7, recommendedRamGB = 9),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),

        // LFM3 1.7B Models (LiquidAI GGUF, lfm3 architecture; thinks in <think> blocks by default, tool calling)
        LLMModel(
            name = "LFM3 1.7B (Q4_0)",
            description = "LiquidAI's LFM3 1.7B hybrid model. Reasons in a thinking block before answering and supports tool calling. Q4_0 quantization-aware distilled (QAD) build, recommended. 256k context. LFM Open License v1.0. (1.05GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-QAD-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 1049615680L,
            source = "LiquidAI",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 1.7B (Q4_K_M)",
            description = "LiquidAI's LFM3 1.7B hybrid model. Reasons in a thinking block before answering and supports tool calling. Q4_K_M quantization. 256k context. LFM Open License v1.0. (1.10GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 1099627808L,
            source = "LiquidAI",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 1.7B (Q5_K_M)",
            description = "LiquidAI's LFM3 1.7B hybrid model. Reasons in a thinking block before answering and supports tool calling. Q5_K_M quantization. 256k context. LFM Open License v1.0. (1.26GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 1258663200L,
            source = "LiquidAI",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 1.7B (Q6_K)",
            description = "LiquidAI's LFM3 1.7B hybrid model. Reasons in a thinking block before answering and supports tool calling. Q6_K quantization. 256k context. LFM Open License v1.0. (1.43GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 1427638304L,
            source = "LiquidAI",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 1.7B (Q8_0)",
            description = "LiquidAI's LFM3 1.7B hybrid model. Reasons in a thinking block before answering and supports tool calling. Q8_0 quantization. 256k context. LFM Open License v1.0. (1.85GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 1846238496L,
            source = "LiquidAI",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 1.7B (BF16)",
            description = "LiquidAI's LFM3 1.7B hybrid model. Reasons in a thinking block before answering and supports tool calling. BF16 (bfloat16 precision) variant. 256k context. LFM Open License v1.0. (3.47GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-BF16.gguf?download=true",
            category = "text",
            sizeBytes = 3466626336L,
            source = "LiquidAI",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 1.7B (F16)",
            description = "LiquidAI's LFM3 1.7B hybrid model. Reasons in a thinking block before answering and supports tool calling. F16 (float16 precision) variant. 256k context. LFM Open License v1.0. (3.47GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-F16.gguf?download=true",
            category = "text",
            sizeBytes = 3466626336L,
            source = "LiquidAI",
            supportsVision = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),

        // LFM-2.5 8B Models (LiquidAI GGUF - MoE, 8.3B total / 1.5B active params)
        LLMModel(
            name = "LFM2.5-8B-A1B (Q4_0)",
            description = "Liquid's 8.3B parameter MoE model (1.5B active). Q4_0 quantization. 131k context. (4.84GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 4844678368L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2.5-8B-A1B (Q4_K_M)",
            description = "Liquid's 8.3B parameter MoE model (1.5B active). Q4_K_M quantization, recommended. 131k context. (5.16GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 5155564768L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 7, recommendedRamGB = 9),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2.5-8B-A1B (Q5_K_M)",
            description = "Liquid's 8.3B parameter MoE model (1.5B active). Q5_K_M quantization. 131k context. (6.03GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 6030339296L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2.5-8B-A1B (Q6_K)",
            description = "Liquid's 8.3B parameter MoE model (1.5B active). Q6_K quantization. 131k context. (6.96GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 6959787232L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 9, recommendedRamGB = 11),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2.5-8B-A1B (Q8_0)",
            description = "Liquid's 8.3B parameter MoE model (1.5B active). Q8_0 quantization. 131k context. (9.01GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 9010195680L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 11, recommendedRamGB = 14),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2.5-8B-A1B (BF16)",
            description = "Liquid's 8.3B parameter MoE model (1.5B active). BF16 (bfloat16 precision) variant. 131k context. (16.95GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-BF16.gguf?download=true",
            category = "text",
            sizeBytes = 16947260640L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2.5-8B-A1B (F16)",
            description = "Liquid's 8.3B parameter MoE model (1.5B active). F16 (float16 precision) variant. 131k context. (16.95GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/dfd5fdcad7a1c0d31473fb4ca443b8befbacddf0/LFM2.5-8B-A1B-F16.gguf?download=true",
            category = "text",
            sizeBytes = 16947260640L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // LFM2.5-24B-A2B Models (LiquidAI GGUF - MoE reasoning, 24B total / 2B active params), pinned to the official repo
        LLMModel(
            name = "LFM2.5-24B-A2B (Q2_K_L)",
            description = "Liquid's 24B parameter MoE reasoning model (2B active). Q2_K_L quantization-aware distilled (QAD) build: most expert weights Q2_K, some layers Q4_K. Smallest variant. Always thinks before answering. 131k context. (9.54GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/resolve/d790f111166905bfb36a81e12a403701ac23a1ca/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf?download=true",
            category = "text",
            sizeBytes = 9535455392L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 11, recommendedRamGB = 14),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2.5-24B-A2B (Q4_0)",
            description = "Liquid's 24B parameter MoE reasoning model (2B active). Q4_0 quantization-aware distilled (QAD) build. Always thinks before answering. 131k context. (13.58GB)",
            url = "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/resolve/d790f111166905bfb36a81e12a403701ac23a1ca/LFM2.5-24B-A2B-QAD-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 13578190880L,
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 16, recommendedRamGB = 18),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // LFM2-24B-A2B Models (LiquidAI GGUF - MoE, 2B active params)
        LLMModel(
            name = "LFM2-24B-A2B (Q4_0)",
            description = "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q4_0 quantization. 32k context. Multilingual (9 languages).",
            url = "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 13500000000L, // 13.5 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 16, recommendedRamGB = 18),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2-24B-A2B (Q4_K_M)",
            description = "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q4_K_M quantization. 32k context. Multilingual (9 languages).",
            url = "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 14400000000L, // 14.4 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 16, recommendedRamGB = 18),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2-24B-A2B (Q5_K_M)",
            description = "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q5_K_M quantization for better quality. 32k context. Multilingual (9 languages).",
            url = "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 16900000000L, // 16.9 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 24),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2-24B-A2B (Q6_K)",
            description = "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q6_K quantization for high quality. 32k context. Multilingual (9 languages).",
            url = "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 19600000000L, // 19.6 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM2-24B-A2B (Q8_0)",
            description = "LiquidAI's MoE model with 24B total parameters but only 2B active per token. Q8_0 quantization - near full quality. 32k context. Multilingual (9 languages).",
            url = "https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF/resolve/main/LFM2-24B-A2B-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 25400000000L, // 25.4 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 28, recommendedRamGB = 32),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),

        // LFM-2.5 1.2B Instruct Models (ONNX) - Q4 and Q8 variants (sizeBytes = sum of all downloaded files from HF)
        LLMModel(
            name = "LFM-2.5 1.2B Instruct (ONNX Q4)",
            description = "LiquidAI's 1.2B instruction model in ONNX format. Q4 quantization for balanced quality and size. 128k context. Requires downloading 2 files.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/onnx/model_q4.onnx?download=true",
            category = "text",
            sizeBytes = 853542627L, // model_q4.onnx + model_q4.onnx_data + tokenizer.json + tokenizer_config.json (HF API)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/onnx/model_q4.onnx_data?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/tokenizer.json?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/tokenizer_config.json?download=true"
            )
        ),
        LLMModel(
            name = "LFM-2.5 1.2B Instruct (ONNX Q8)",
            description = "LiquidAI's 1.2B instruction model in ONNX format. Q8 quantization for higher quality. 128k context. Requires downloading 2 files.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/onnx/model_q8.onnx?download=true",
            category = "text",
            sizeBytes = 1771510908L, // model_q8.onnx + model_q8.onnx_data + tokenizer.json + tokenizer_config.json (HF API)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 128000,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/onnx/model_q8.onnx_data?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/tokenizer.json?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-ONNX/resolve/main/tokenizer_config.json?download=true"
            )
        ),

        // LFM-2.5 1.2B Thinking Models (ONNX) - Q4 and Q8 variants (sizeBytes = sum of all downloaded files from HF)
        LLMModel(
            name = "LFM-2.5 1.2B Thinking (ONNX Q4)",
            description = "LiquidAI's 1.2B reasoning model in ONNX format. Q4 quantization for balanced quality and size. 128k context. Requires downloading 2 files.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/onnx/model_q4.onnx?download=true",
            category = "text",
            sizeBytes = 853542627L, // model_q4.onnx + model_q4.onnx_data + tokenizer.json + tokenizer_config.json (HF API)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/onnx/model_q4.onnx_data?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/tokenizer.json?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/tokenizer_config.json?download=true"
            )
        ),
        LLMModel(
            name = "LFM-2.5 1.2B Thinking (ONNX Q8)",
            description = "LiquidAI's 1.2B reasoning model in ONNX format. Q8 quantization for higher quality. 128k context. Requires downloading 2 files.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/onnx/model_q8.onnx?download=true",
            category = "text",
            sizeBytes = 1771510908L, // model_q8.onnx + model_q8.onnx_data + tokenizer.json + tokenizer_config.json (HF API)
            source = "LiquidAI",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 128000,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/onnx/model_q8.onnx_data?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/tokenizer.json?download=true",
                "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-ONNX/resolve/main/tokenizer_config.json?download=true"
            )
        ),

        // LFM-2.5 VL 1.6B Models (Vision-Language GGUF)
        LLMModel(
            name = "LFM-2.5 VL 1.6B (BF16)",
            description = "LiquidAI's 1.6B vision-language model. BF16 precision. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-BF16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 2340000000L, // 2.34 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 1.6B (F16)",
            description = "LiquidAI's 1.6B vision-language model. F16 precision. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-F16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 2340000000L, // 2.34 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 1.6B (Q4_0)",
            description = "LiquidAI's 1.6B vision-language model. Q4_0 quantization. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-Q4_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 696000000L, // 696 MB from HuggingFace
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 1.6B (Q8_0)",
            description = "LiquidAI's 1.6B vision-language model. Q8_0 quantization. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/LFM2.5-VL-1.6B-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 1250000000L, // 1.25 GB from HuggingFace
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 1.6B (Vision Projector, BF16)",
            description = "Vision Projector for LFM-2.5 VL models. BF16 variant required for image input. Download this to enable vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/mmproj-LFM2.5-VL-1.6b-BF16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 856000000L, // 856 MB from HuggingFace
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 1.6B (Vision Projector, Q8_0)",
            description = "Vision Projector for LFM-2.5 VL models. Q8_0 quantized variant for smaller size. Download this to enable vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/resolve/main/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 583000000L, // 583 MB from HuggingFace
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // LFM-2.5 VL 3B Models (Vision-Language GGUF)
        LLMModel(
            name = "LFM-2.5 VL 3B (Q4_0)",
            description = "LiquidAI's 3B vision-language model. Q4_0 quantization. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q4_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 1593894112L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (Q4_K_M)",
            description = "LiquidAI's 3B vision-language model. Q4_K_M quantization, recommended. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q4_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 1674454240L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (Q5_K_M)",
            description = "LiquidAI's 3B vision-language model. Q5_K_M quantization. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q5_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 1939743968L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (Q6_K)",
            description = "LiquidAI's 3B vision-language model. Q6_K quantization. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q6_K.gguf?download=true",
            category = "multimodal",
            sizeBytes = 2221614304L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (Q8_0)",
            description = "LiquidAI's 3B vision-language model. Q8_0 quantization. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 2874778848L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (BF16)",
            description = "LiquidAI's 3B vision-language model. BF16 precision. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-BF16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 5403157728L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 7, recommendedRamGB = 9),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (F16)",
            description = "LiquidAI's 3B vision-language model. F16 precision. Supports vision + text. Requires mmproj for vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/LFM2.5-VL-3B-F16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 5403157728L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 7, recommendedRamGB = 9),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (Vision Projector, BF16)",
            description = "Vision Projector for LFM-2.5 VL 3B models. BF16 variant required for image input. Download this to enable vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/mmproj-LFM2.5-VL-3B-BF16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 855762560L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (Vision Projector, F16)",
            description = "Vision Projector for LFM-2.5 VL 3B models. F16 variant required for image input. Download this to enable vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/mmproj-LFM2.5-VL-3B-F16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 853993088L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM-2.5 VL 3B (Vision Projector, Q8_0)",
            description = "Vision Projector for LFM-2.5 VL 3B models. Q8_0 quantized variant for smaller size. Download this to enable vision.",
            url = "https://huggingface.co/LiquidAI/LFM2.5-VL-3B-GGUF/resolve/3e0e828198e2abb75a957ad823f5d691c13f0f28/mmproj-LFM2.5-VL-3B-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 583109120L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Aion 1.0 Instruct 2.3B (Microsoft, MIT; `aion` architecture from the local llama.cpp patch, see
        // llama.cpp/LLMHUB_VERSION.md). Converted to Q4_0 from the Hugging Face weights; hosted in a public mirror.
        LLMModel(
            name = "Aion 1.0 Instruct 2.3B (Q4_0)",
            description = "Microsoft's Aion 1.0 Instruct 2.3B, the small model built for on-device use in Windows. Q4_0 quantization, matching the block-32 int4 it was trained for. 32k context. MIT license. (1.40GB)",
            url = "https://huggingface.co/timmyboy26/aion-1.0-instruct-2.3b-q4_0-gguf/resolve/b783c0eec446e1c4f02b60d2ca7a6e60e0533d7f/Aion-1.0-Instruct-2.3B-Q4_0.gguf?download=true",
            category = "text",
            sizeBytes = 1401770144L,
            source = "Microsoft",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        // The same model as LiteRT-LM int8 (litert-torch export, stock LiteRT-LM, no runtime patch). Its embedded chat
        // template also accepts list-of-parts content. The KV cache is fixed at 4,096 tokens and there is no MTP drafter.
        // GPU was killed for memory on 4-6 GB phones in Device Farm, hence 8 GB.
        LLMModel(
            name = "Aion 1.0 Instruct 2.3B (LiteRT-LM)",
            description = "Microsoft's Aion 1.0 Instruct 2.3B, the small model built for on-device use in Windows, in LiteRT-LM format. INT8 quantization, runs on CPU and GPU. 4k context. MIT license. (2.33GB)",
            url = "https://huggingface.co/timmyboy26/aion-1.0-instruct-2.3b-litert-lm/resolve/5fb75bf2a1bb3ec0c8030416252a24f72fc0a15a/Aion-1.0-Instruct-2.3B_q8_ekv4096.litertlm?download=true",
            category = "text",
            sizeBytes = 2333097680L,
            source = "Microsoft",
            supportsVision = false,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 4096,
            modelFormat = "litertlm"
        ),

        // LFM3 VL 2B Models (Vision-Language GGUF, lfm3 architecture + lfm3vl projector; images only, no video in llama.cpp yet)
        LLMModel(
            name = "LFM3 VL 2B (Q4_0)",
            description = "LiquidAI's LFM3 VL 2B vision-language model. Reasons in a thinking block before answering. Q4_0 quantization-aware distilled (QAD) build, recommended. Supports image + text input. Requires mmproj for vision. 128k context. LFM Open License v1.0. (1.05GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-QAD-Q4_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 1049615648L,
            source = "LiquidAI",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 VL 2B (Q8_0)",
            description = "LiquidAI's LFM3 VL 2B vision-language model. Reasons in a thinking block before answering. Q8_0 quantization. Supports image + text input. Requires mmproj for vision. 128k context. LFM Open License v1.0. (1.85GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 1846238496L,
            source = "LiquidAI",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 VL 2B (BF16)",
            description = "LiquidAI's LFM3 VL 2B vision-language model. Reasons in a thinking block before answering. BF16 (bfloat16 precision) variant. Supports image + text input. Requires mmproj for vision. 128k context. LFM Open License v1.0. (3.47GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-BF16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 3466626336L,
            source = "LiquidAI",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 VL 2B (F16)",
            description = "LiquidAI's LFM3 VL 2B vision-language model. Reasons in a thinking block before answering. F16 (float16 precision) variant. Supports image + text input. Requires mmproj for vision. 128k context. LFM Open License v1.0. (3.47GB)",
            url = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-F16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 3466626336L,
            source = "LiquidAI",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 128000,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 VL 2B (Vision Projector, BF16)",
            description = "Vision Projector for LFM3 VL 2B models. BF16 variant, recommended for image input. Download this to enable vision. LFM Open License v1.0. (379MB)",
            url = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/mmproj-LFM3-VL-2B-BF16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 378996032L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "LFM3 VL 2B (Vision Projector, Q8_0)",
            description = "Vision Projector for LFM3 VL 2B models. Q8_0 quantized variant for smaller size. Download this to enable vision. LFM Open License v1.0. (203MB)",
            url = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/mmproj-LFM3-VL-2B-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 203031872L,
            source = "LiquidAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // LFM-2.5 VL 1.6B Models (Vision-Language ONNX)
        // LLMModel(
        //     name = "LFM-2.5 VL 1.6B (ONNX Q4)",
        //     description = "LiquidAI's 1.6B vision-language model in ONNX format. Q4 quantization. Supports vision + text. Requires multiple files.",
        //     url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/decoder_q4.onnx?download=true",
        //     category = "multimodal",
        //     sizeBytes = 1760000000L, // decoder_q4 + embed_images_q4 + embed_tokens_fp16 + tokenizer (~1.76 GB)
        //     source = "LiquidAI",
        //     supportsVision = true,
        //     supportsGpu = false,
        //     requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 5),
        //     contextWindowSize = 128000,
        //     modelFormat = "onnx",
        //     additionalFiles = listOf(
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/decoder_q4.onnx_data?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_images_q4.onnx?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_images_q4.onnx_data?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx_data?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/config.json?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/tokenizer.json?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/tokenizer_config.json?download=true"
        //     )
        // ),
        // LLMModel(
        //     name = "LFM-2.5 VL 1.6B (ONNX Q8)",
        //     description = "LiquidAI's 1.6B vision-language model in ONNX format. Q8 quantization for higher quality. Supports vision + text.",
        //     url = "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/decoder_q8.onnx?download=true",
        //     category = "multimodal",
        //     sizeBytes = 2540000000L, // decoder_q8 + embed_images_q8 + embed_tokens_fp16 + tokenizer (~2.54 GB)
        //     source = "LiquidAI",
        //     supportsVision = true,
        //     supportsGpu = false,
        //     requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
        //     contextWindowSize = 128000,
        //     modelFormat = "onnx",
        //     additionalFiles = listOf(
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/decoder_q8.onnx_data?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_images_q8.onnx?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_images_q8.onnx_data?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx_data?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/config.json?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/tokenizer.json?download=true",
        //         "https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-ONNX/resolve/main/tokenizer_config.json?download=true"
        //     )
        // ),

        // Ministral-3 3B Instruct Models (MistralAI GGUF)
        LLMModel(
            name = "Ministral-3 3B Instruct (Q4_K_M)",
            description = "MistralAI's 3B instruct model. Q4_K_M quantization. 32k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 2150000000L, // 2.15 GB from HuggingFace
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 3B Instruct (Q5_K_M)",
            description = "MistralAI's 3B instruct model. Q5_K_M quantization. 32k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q5_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 2470000000L, // 2.47 GB from HuggingFace
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 7),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 3B Instruct (Q8_0)",
            description = "MistralAI's 3B instruct model. Q8_0 quantization. 32k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 3650000000L, // 3.65 GB from HuggingFace
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 262144,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 3B Instruct (Vision Projector, BF16)",
            description = "Multimodal Vision Projector for Ministral-3 3B models. Specifically the BF16 variant required for image input capabilities. Download this if you want to enable Vision for Ministral models.",
            url = "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf?download=true",
            category = "multimodal",
            sizeBytes = 842000000L, // 842 MB from HuggingFace
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Ministral-3 3B Instruct Models (ONNX) - Q4/Q4F16 (sizeBytes = sum of all downloaded files from HF)
        LLMModel(
            name = "Ministral-3 3B Instruct (ONNX Q4)",
            description = "MistralAI's 3B instruction model in ONNX format. Q4 quantization - recommended for mobile. 32k context. Supports vision. Requires downloading multiple files.",
            url = "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/decoder_model_merged_q4.onnx?download=true",
            category = "multimodal",
            sizeBytes = 3367933870L, // decoder_q4 + decoder_data x2 + embed_fp16 + vision_q4 + config + tokenizer (HF API)
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 32768,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/decoder_model_merged_q4.onnx_data?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/decoder_model_merged_q4.onnx_data_1?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx_data?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/vision_encoder_q4.onnx?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/vision_encoder_q4.onnx_data?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/config.json?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/tokenizer.json?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/tokenizer_config.json?download=true"
            )
        ),
        LLMModel(
            name = "Ministral-3 3B Instruct (ONNX Q4F16)",
            description = "MistralAI's 3B instruction model in ONNX format. Q4F16 mixed precision - best quality/size balance. 32k context. Supports vision.",
            url = "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/decoder_model_merged_q4f16.onnx?download=true",
            category = "multimodal",
            sizeBytes = 3007199181L, // decoder_q4f16 + decoder_data + embed_fp16 + vision_q4 + config + tokenizer (HF API)
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 32768,
            modelFormat = "onnx",
            additionalFiles = listOf(
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/decoder_model_merged_q4f16.onnx_data?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/embed_tokens_fp16.onnx_data?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/vision_encoder_q4.onnx?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/onnx/vision_encoder_q4.onnx_data?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/config.json?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/tokenizer.json?download=true",
                "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/main/tokenizer_config.json?download=true"
            )
        ),

        // GPT-OSS 20B Models (OpenAI GGUF - MoE, Harmony chat format)
        LLMModel(
            name = "GPT-OSS 20B (Q4_K_M)",
            description = "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q4_K_M quantization. 128k context. Uses Harmony chat format. Supports reasoning modes (low/medium/high).",
            url = "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q4_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 11600000000L, // 11.6 GB from HuggingFace
            source = "OpenAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 14, recommendedRamGB = 16),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "GPT-OSS 20B (Q5_K_M)",
            description = "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q5_K_M quantization for better quality. 128k context. Uses Harmony chat format. Supports reasoning modes.",
            url = "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q5_K_M.gguf?download=true",
            category = "text",
            sizeBytes = 11700000000L, // 11.7 GB from HuggingFace
            source = "OpenAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 14, recommendedRamGB = 16),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "GPT-OSS 20B (Q6_K)",
            description = "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q6_K quantization for high quality. 128k context. Uses Harmony chat format. Supports reasoning modes.",
            url = "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q6_K.gguf?download=true",
            category = "text",
            sizeBytes = 12000000000L, // 12 GB from HuggingFace
            source = "OpenAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 14, recommendedRamGB = 16),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "GPT-OSS 20B (Q8_0)",
            description = "OpenAI's open-weight MoE model (21B total params, 3.6B active). Q8_0 quantization - near full quality. 128k context. Uses Harmony chat format. Supports reasoning modes.",
            url = "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q8_0.gguf?download=true",
            category = "text",
            sizeBytes = 12100000000L, // 12.1 GB from HuggingFace
            source = "OpenAI",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 14, recommendedRamGB = 16),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),

        // Gemma-3n Models (Multimodal - Text + Vision + Audio)
        LLMModel(
            name = "Gemma-3n E2B",
            description = "Google Gemma-3n E2B with multimodal capabilities (text, vision, and audio). Effective 2B parameters with selective parameter activation. Supports 4k context window and multimodal input including text, images, and audio. Ready to download from HuggingFace (3.1.15GB)",
            url = "https://huggingface.co/timmyboy26/gemma-3n-E2B-it-litert-lm/resolve/b98eff7c9634fed03195efc4746da23a3f7852a0/gemma-3n-E2B-it-int4.litertlm?download=true",
            category = "multimodal",
            sizeBytes = 3388604416L, // 3.1.15GB (actual downloaded size)
            source = "Google (LiteRT LM)",
            supportsVision = true,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 4096,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = "Gemma-3n E4B",
            description = "Google Gemma-3n E4B with multimodal capabilities (text, vision, and audio). Effective 4B parameters with selective parameter activation. Supports 4k context window and multimodal input including text, images, and audio. Ready to download from HuggingFace (4.33GB)",
            url = "https://huggingface.co/timmyboy26/gemma-3n-E4B-it-litert-lm/resolve/88409d54c2b46028ad66f35deef678709c1e61d9/gemma-3n-E4B-it-int4.litertlm?download=true",
            category = "multimodal",
            sizeBytes = 4652318720L, // 4.33GB (actual downloaded size)
            source = "Google (LiteRT LM)",
            supportsVision = true,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 7),
            contextWindowSize = 4096,
            modelFormat = "litertlm"
        ),

        // Gemma-4 E2B and E4B Models (LiteRT LM - Multimodal: Text + Vision + Audio)
        LLMModel(
            name = "Gemma-4 E2B",
            description = "Google Gemma-4 E2B multimodal model (text, vision, audio). Effective 2B parameters with 32k context. Embedding params are memory-mapped; only ~0.8GB decoder weights stay in RAM. GPU uses ~676MB, CPU uses ~1.7GB (Google benchmarks). Vision and audio loaded on-demand. Ready to download from HuggingFace (2.58GB)",
            url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/a4a831c060880f3733135ad22f10e0e9f758f45d/gemma-4-E2B-it.litertlm?download=true",
            category = "multimodal",
            sizeBytes = 2588147712L, // 2,588,147,712 bytes (2.58 GB actual)
            source = "Google (LiteRT LM)",
            supportsVision = true,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 32768,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = "Gemma-4 E4B",
            description = "Google Gemma-4 E4B multimodal model (text, vision, audio). Effective 4B parameters with 32k context. Embedding params are memory-mapped; ~2.24GB decoder weights stay in RAM. GPU uses ~710MB, CPU uses ~3.2GB (Google benchmarks). Vision and audio loaded on-demand. Ready to download from HuggingFace (3.65GB)",
            url = "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/28299f30ee4d43294517a4ac93abd6163412f07f/gemma-4-E4B-it.litertlm?download=true",
            category = "multimodal",
            sizeBytes = 3659530240L, // 3,659,530,240 bytes (3.65 GB actual)
            source = "Google (LiteRT LM)",
            supportsVision = true,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 32768,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = "Gemma-4 12B",
            description = "Google Gemma-4 12B multimodal model (text, vision, audio) with MTP acceleration on the GPU. 12B parameters with 32k context. GPU acceleration required. Ready to download from HuggingFace (6.88GB)",
            url = "https://huggingface.co/litert-community/gemma-4-12B-it-litert-lm/resolve/689ac189e26fa5ca9b59b9f9e067690c1be3810b/gemma-4-12B-it.litertlm?download=true",
            category = "multimodal",
            sizeBytes = 6883278368L, // 6,883,278,368 bytes (6.88 GB actual)
            source = "Google (LiteRT LM)",
            supportsVision = true,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "litertlm"
        ),

        // Gemma-4 12B GGUF Models (unsloth) — vision requires mmproj download
        LLMModel(
            name = "Gemma-4 12B (UD-IQ2_M, GGUF)",
            description = "Google Gemma-4 12B UD-IQ2_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~3.92 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-UD-IQ2_M.gguf",
            category = "multimodal",
            sizeBytes = 4213351840L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (UD-IQ3_XXS, GGUF)",
            description = "Google Gemma-4 12B UD-IQ3_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~4.32 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-UD-IQ3_XXS.gguf",
            category = "multimodal",
            sizeBytes = 4639714720L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (UD-Q2_K_XL, GGUF)",
            description = "Google Gemma-4 12B UD-Q2_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~4.34 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-UD-Q2_K_XL.gguf",
            category = "multimodal",
            sizeBytes = 4661418400L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q3_K_S, GGUF)",
            description = "Google Gemma-4 12B Q3_K_S GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~4.78 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q3_K_S.gguf",
            category = "multimodal",
            sizeBytes = 5135013280L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q3_K_M, GGUF)",
            description = "Google Gemma-4 12B Q3_K_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~5.30 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q3_K_M.gguf",
            category = "multimodal",
            sizeBytes = 5693871520L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (UD-Q3_K_XL, GGUF)",
            description = "Google Gemma-4 12B UD-Q3_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~5.61 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-UD-Q3_K_XL.gguf",
            category = "multimodal",
            sizeBytes = 6022683040L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (IQ4_XS, GGUF)",
            description = "Google Gemma-4 12B IQ4_XS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~5.94 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-IQ4_XS.gguf",
            category = "multimodal",
            sizeBytes = 6375732640L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (IQ4_NL, GGUF)",
            description = "Google Gemma-4 12B IQ4_NL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~6.25 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-IQ4_NL.gguf",
            category = "multimodal",
            sizeBytes = 6716356000L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q4_0, GGUF)",
            description = "Google Gemma-4 12B Q4_0 GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~6.28 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q4_0.gguf",
            category = "multimodal",
            sizeBytes = 6738474400L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q4_K_S, GGUF)",
            description = "Google Gemma-4 12B Q4_K_S GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~6.30 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q4_K_S.gguf",
            category = "multimodal",
            sizeBytes = 6764524960L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q4_K_M, GGUF)",
            description = "Google Gemma-4 12B Q4_K_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~6.63 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q4_K_M.gguf",
            category = "multimodal",
            sizeBytes = 7121860000L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (UD-Q4_K_XL, GGUF)",
            description = "Google Gemma-4 12B UD-Q4_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~6.86 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-UD-Q4_K_XL.gguf",
            category = "multimodal",
            sizeBytes = 7366421920L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q4_1, GGUF)",
            description = "Google Gemma-4 12B Q4_1 GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~6.89 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q4_1.gguf",
            category = "multimodal",
            sizeBytes = 7397602720L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q5_K_S, GGUF)",
            description = "Google Gemma-4 12B Q5_K_S GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~7.64 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q5_K_S.gguf",
            category = "multimodal",
            sizeBytes = 8204678560L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q5_K_M, GGUF)",
            description = "Google Gemma-4 12B Q5_K_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~7.83 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q5_K_M.gguf",
            category = "multimodal",
            sizeBytes = 8413574560L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (UD-Q5_K_XL, GGUF)",
            description = "Google Gemma-4 12B UD-Q5_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~8.01 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-UD-Q5_K_XL.gguf",
            category = "multimodal",
            sizeBytes = 8606020000L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Q6_K, GGUF)",
            description = "Google Gemma-4 12B Q6_K GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.11 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-Q6_K.gguf",
            category = "multimodal",
            sizeBytes = 9786021280L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (UD-Q6_K_XL, GGUF)",
            description = "Google Gemma-4 12B UD-Q6_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.95 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/gemma-4-12b-it-UD-Q6_K_XL.gguf",
            category = "multimodal",
            sizeBytes = 10685011360L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Vision Projector, BF16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 12B GGUF models. BF16 variant. ~167 MB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/mmproj-BF16.gguf",
            category = "multimodal",
            sizeBytes = 175115840L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Vision Projector, F16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 12B GGUF models. F16 variant. ~167 MB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/mmproj-F16.gguf",
            category = "multimodal",
            sizeBytes = 175115840L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 12B (Vision Projector, F32)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 12B GGUF models. F32 variant. ~200 MB download.",
            url = "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/3249fa54d5efa384afc552cc6700ad091efd5c39/mmproj-F32.gguf",
            category = "multimodal",
            sizeBytes = 209522240L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Gemma-4 26B-A4B GGUF Models (unsloth under 12GB, plus Google's QAT Q4_0)
        LLMModel(
            name = "Gemma-4 26B-A4B (UD-IQ2_XXS, GGUF)",
            description = "Google Gemma-4 26B-A4B UD-IQ2_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.24 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf",
            category = "multimodal",
            sizeBytes = 9922478624L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 26B-A4B (UD-IQ2_M, GGUF)",
            description = "Google Gemma-4 26B-A4B UD-IQ2_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.33 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ2_M.gguf",
            category = "multimodal",
            sizeBytes = 10014753312L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 26B-A4B (UD-Q2_K_XL, GGUF)",
            description = "Google Gemma-4 26B-A4B UD-Q2_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~9.82 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf",
            category = "multimodal",
            sizeBytes = 10546932256L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 26B-A4B (UD-IQ3_S, GGUF)",
            description = "Google Gemma-4 26B-A4B UD-IQ3_S GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.51 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ3_S.gguf",
            category = "multimodal",
            sizeBytes = 11289669152L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 26B-A4B (UD-IQ3_XXS, GGUF)",
            description = "Google Gemma-4 26B-A4B UD-IQ3_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.63 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf",
            category = "multimodal",
            sizeBytes = 11416546848L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        // Google's quantization-aware-trained Q4_0: every expert is Q4_0, which the Snapdragon NPU can multiply,
        // so flash streaming can read the prompt on the NPU (the unsloth IQ2/IQ3 experts above cannot).
        LLMModel(
            name = "Gemma-4 26B-A4B (QAT Q4_0, GGUF)",
            description = "Google's official quantization-aware trained Gemma-4 26B-A4B Q4_0 GGUF, close to full-precision quality. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~14.44 GB download.",
            url = "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
            category = "multimodal",
            sizeBytes = 14439363584L,
            source = "Google",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 26B-A4B (Vision Projector, BF16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 26B-A4B GGUF models. BF16 variant. ~1.11 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/mmproj-BF16.gguf",
            category = "multimodal",
            sizeBytes = 1194828256L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 26B-A4B (Vision Projector, F16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 26B-A4B GGUF models. F16 variant. ~1.11 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/mmproj-F16.gguf",
            category = "multimodal",
            sizeBytes = 1193058784L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 26B-A4B (Vision Projector, F32)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 26B-A4B GGUF models. F32 variant. ~2.13 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/3bb10d594514ef4edb7f3a65d41a7e4eb8c5767a/mmproj-F32.gguf",
            category = "multimodal",
            sizeBytes = 2291200480L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Inkling 2 Mini (Thinking Machines; 26.2B MoE, 3.4B active, middle layers looped 3x), unsloth's mainline-layout
        // GGUFs (Mainline_Support, llama.cpp inkling2_loop). Image input uses ggml-org's Q8_0 vision projector entry
        // below, half the size of unsloth's F16 one.
        LLMModel(
            name = "Inkling-2-Mini (UD-IQ1_S, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-IQ1_S GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~7.76 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf_file",
            category = "multimodal",
            sizeBytes = 7764293056L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-IQ1_M, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-IQ1_M GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~8.02 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ1_M.gguf_file",
            category = "multimodal",
            sizeBytes = 8024442304L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-IQ2_XXS, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-IQ2_XXS GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~8.49 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file",
            category = "multimodal",
            sizeBytes = 8486237632L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-Q2_K_XL, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-Q2_K_XL GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~9.14 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file",
            category = "multimodal",
            sizeBytes = 9138716608L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-IQ3_XXS, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-IQ3_XXS GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~11.66 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file",
            category = "multimodal",
            sizeBytes = 11663310784L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-Q3_K_XL, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-Q3_K_XL GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~13.63 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file",
            category = "multimodal",
            sizeBytes = 13631779296L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-IQ4_XS, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-IQ4_XS GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~15.73 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file",
            category = "multimodal",
            sizeBytes = 15733756512L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-Q4_K_M, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-Q4_K_M GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~16.61 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file",
            category = "multimodal",
            sizeBytes = 16610544608L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (UD-Q4_K_XL, GGUF)",
            description = "Thinking Machines' Inkling 2 Mini UD-Q4_K_XL GGUF: a 26B mixture-of-experts model (3.4B active) that thinks before answering, with text + vision. Download the Vision Projector to enable image input. ~17.63 GB download.",
            url = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file",
            category = "multimodal",
            sizeBytes = 17629760736L,
            source = "Thinking Machines via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Inkling-2-Mini (Vision Projector, Q8_0)",
            description = "Vision Projector (mmproj) required to enable image input for Inkling 2 Mini GGUF models. Q8_0 variant from ggml-org. ~0.35 GB download.",
            url = "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/e8a2cecf0e78914f07cc27b9be711a9b2c7561d9/mmproj-Inkling-2-Mini-Q8_0.gguf",
            category = "multimodal",
            sizeBytes = 345910944L,
            source = "Thinking Machines via ggml-org",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Gemma-4 31B GGUF Models (unsloth) — under 12GB variants only
        LLMModel(
            name = "Gemma-4 31B (UD-IQ2_XXS, GGUF)",
            description = "Google Gemma-4 31B UD-IQ2_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~7.95 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-IQ2_XXS.gguf",
            category = "multimodal",
            sizeBytes = 8534293504L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 31B (UD-IQ2_M, GGUF)",
            description = "Google Gemma-4 31B UD-IQ2_M GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.01 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-IQ2_M.gguf",
            category = "multimodal",
            sizeBytes = 10752818176L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 31B (UD-Q2_K_XL, GGUF)",
            description = "Google Gemma-4 31B UD-Q2_K_XL GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~10.97 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-Q2_K_XL.gguf",
            category = "multimodal",
            sizeBytes = 11774989312L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 31B (UD-IQ3_XXS, GGUF)",
            description = "Google Gemma-4 31B UD-IQ3_XXS GGUF. Supports text + vision — download the Vision Projector (mmproj) to enable image input. ~11.02 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/gemma-4-31B-it-UD-IQ3_XXS.gguf",
            category = "multimodal",
            sizeBytes = 11837780992L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsThinking = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 32768,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 31B (Vision Projector, BF16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 31B GGUF models. BF16 variant. ~1.12 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/mmproj-BF16.gguf",
            category = "multimodal",
            sizeBytes = 1200726496L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 31B (Vision Projector, F16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 31B GGUF models. F16 variant. ~1.12 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/mmproj-F16.gguf",
            category = "multimodal",
            sizeBytes = 1198957024L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-4 31B (Vision Projector, F32)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-4 31B GGUF models. F32 variant. ~2.14 GB download.",
            url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/8906b3db2e669a0b1d6293c315d3f9fbf934a86d/mmproj-F32.gguf",
            category = "multimodal",
            sizeBytes = 2302996960L,
            source = "Google via unsloth",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // --- Added Gemma-3 GGUF multimodal models (4B & 12B) + vision projectors ---
        LLMModel(
            name = "Gemma-3 4B (Q4_0, GGUF)",
            description = "Google Gemma-3 4B quantized GGUF (Q4_0). Supports text + vision — download the Vision Projector (mmproj) to enable image input.",
            url = "https://huggingface.co/timmyboy26/gemma-3-4b-it-qat-q4_0-gguf/resolve/d52bfa6adac820347bb7de4d847b78d8fa3ae990/gemma-3-4b-it-q4_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 3155051328L, // 3,155,051,328 bytes (~3008.89 MB)
            source = "Google",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 4096,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-3 4B (Vision Projector, BF16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-3 4B. BF16 variant for accurate visual encodings.",
            url = "https://huggingface.co/timmyboy26/gemma-3-4b-it-qat-q4_0-gguf/resolve/d52bfa6adac820347bb7de4d847b78d8fa3ae990/mmproj-model-f16-4B.gguf?download=true",
            category = "multimodal",
            sizeBytes = 851251104L, // 851,251,104 bytes (~811.82 MB)
            source = "Google",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-3 12B (Q4_0, GGUF)",
            description = "Google Gemma-3 12B quantized GGUF (Q4_0). Supports text + vision — download the Vision Projector (mmproj) to enable image input.",
            url = "https://huggingface.co/timmyboy26/gemma-3-12b-it-qat-q4_0-gguf/resolve/6fd90c804a3294ad31dcbac66e9f74ada83545e1/gemma-3-12b-it-q4_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 8074473920L, // 8,074,473,920 bytes (~7700.42 MB)
            source = "Google",
            supportsVision = true,
            supportsAudio = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 4096,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Gemma-3 12B (Vision Projector, BF16)",
            description = "Vision Projector (mmproj) required to enable image input for Gemma-3 12B. BF16 variant for accurate visual encodings.",
            url = "https://huggingface.co/timmyboy26/gemma-3-12b-it-qat-q4_0-gguf/resolve/6fd90c804a3294ad31dcbac66e9f74ada83545e1/mmproj-model-f16-12B.gguf?download=true",
            category = "multimodal",
            sizeBytes = 854200224L, // 854,200,224 bytes (~814.63 MB)
            source = "Google",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Gecko Embedding Models - Various dimension sizes for different use cases
        LLMModel(
            name = "Gecko-110M (64D Quantized)",
            description = "Compact Gecko embedding model with 64 dimensions, quantized for minimal storage and fast inference.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_64_quant.tflite?download=true",
            category = "embedding",
            sizeBytes = 112175104L, // 106.98 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 1),
            contextWindowSize = 64,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "Gecko-110M (64D Float32)",
            description = "Gecko embedding model with 64 dimensions in full precision for highest quality with small vectors.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_64_f32.tflite?download=true",
            category = "embedding",
            sizeBytes = 441231836L, // 420.79 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 64,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "Gecko-110M (256D Quantized)",
            description = "Balanced Gecko embedding model with 256 dimensions, quantized for good quality and reasonable size.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_256_quant.tflite?download=true",
            category = "embedding",
            sizeBytes = 114141184L, // 108.85 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 256,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "Gecko-110M (256D Float32)",
            description = "High-quality Gecko embedding model with 256 dimensions in full precision.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_256_f32.tflite?download=true",
            category = "embedding",
            sizeBytes = 443197916L, // 422.67 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 256,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "Gecko-110M (512D Quantized)",
            description = "High-dimensional Gecko embedding model with 512 dimensions, quantized for balanced performance.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_512_quant.tflite?download=true",
            category = "embedding",
            sizeBytes = 120432640L, // 114.85 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 512,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "Gecko-110M (512D Float32)",
            description = "Premium Gecko embedding model with 512 dimensions in full precision for best semantic understanding.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_512_f32.tflite?download=true",
            category = "embedding",
            sizeBytes = 449489372L, // 428.67 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 512,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "Gecko-110M (1024D Quantized)",
            description = "Maximum dimension Gecko embedding model with 1024 dimensions, quantized for comprehensive semantic representation.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_1024_quant.tflite?download=true",
            category = "embedding",
            sizeBytes = 145598464L, // 138.85 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 1024,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "Gecko-110M (1024D Float32)",
            description = "Top-tier Gecko embedding model with 1024 dimensions in full precision for maximum semantic accuracy.",
            url = "https://huggingface.co/litert-community/Gecko-110m-en/resolve/main/Gecko_1024_f32.tflite?download=true",
            category = "embedding",
            sizeBytes = 474655196L, // 452.67 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 1024,
            modelFormat = "tflite"
        ),

        // EmbeddingGemma Models - High-quality text embeddings from Google
        LLMModel(
            name = "EmbeddingGemma 300M (256 seq)",
            description = "Google EmbeddingGemma 300M model with 256 sequence length. High-quality text embeddings for semantic search and similarity tasks. Mixed-precision for optimal performance. Ready to download from HuggingFace (170.84MB)",
            url = "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq256_mixed-precision.tflite?download=true",
            category = "embedding",
            sizeBytes = 179131736L, // 170.84 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 256,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "EmbeddingGemma 300M (512 seq)",
            description = "Google EmbeddingGemma 300M model with 512 sequence length. High-quality text embeddings for semantic search and similarity tasks. Mixed-precision for optimal performance. Ready to download from HuggingFace (170.84MB)",
            url = "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq512_mixed-precision.tflite?download=true",
            category = "embedding",
            sizeBytes = 179132472L, // 170.84 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 512,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "EmbeddingGemma 300M (1024 seq)",
            description = "Google EmbeddingGemma 300M model with 1024 sequence length. High-quality text embeddings for semantic search and similarity tasks. Mixed-precision for optimal performance. Ready to download from HuggingFace (174.84MB)",
            url = "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq1024_mixed-precision.tflite?download=true",
            category = "embedding",
            sizeBytes = 183329528L, // 174.84 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 1024,
            modelFormat = "tflite"
        ),
        LLMModel(
            name = "EmbeddingGemma 300M (2048 seq)",
            description = "Google EmbeddingGemma 300M model with 2048 sequence length. High-quality text embeddings for semantic search and similarity tasks. Mixed-precision for optimal performance. Ready to download from HuggingFace (186.84MB)",
            url = "https://huggingface.co/timmyboy26/embeddinggemma-300m/resolve/81de9eb261c1a6ec401ef817c752187ed1bcb25e/embeddinggemma-300M_seq2048_mixed-precision.tflite?download=true",
            category = "embedding",
            sizeBytes = 195912440L, // 186.84 MB
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 2048,
            modelFormat = "tflite"
        ),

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
        ),


        // Granite 4.1 3B Models (unsloth)
        LLMModel(
            name = "Granite 4.1 3B (Q2_K_XL)",
            description = "IBM Granite 4.1 3B with Q2_K_XL quantization. Ultra-compact 2-bit variant for low-memory devices. 512K context. (1.32GB)",
            url = "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q2_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 1414548800L, // 1.32GB (actual size from HuggingFace)
            source = "IBM via Unsloth",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 524288,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.1 3B (IQ3_XXS)",
            description = "IBM Granite 4.1 3B with IQ3_XXS quantization. Ultra-compact 3-bit variant. 512K context. (1.32GB)",
            url = "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-IQ3_XXS.gguf?download=true",
            category = "text",
            sizeBytes = 1416576320L, // 1.32GB (actual size from HuggingFace)
            source = "IBM via Unsloth",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 524288,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.1 3B (Q3_K_XL)",
            description = "IBM Granite 4.1 3B with Q3_K_XL quantization. Balanced 3-bit variant. 512K context. (1.67GB)",
            url = "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q3_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 1794667840L, // 1.67GB (actual size from HuggingFace)
            source = "IBM via Unsloth",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 524288,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.1 3B (Q4_K_XL)",
            description = "IBM Granite 4.1 3B with Q4_K_XL quantization. Standard 4-bit variant. 512K context. (2.00GB)",
            url = "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q4_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 2152381760L, // 2.00GB (actual size from HuggingFace)
            source = "IBM via Unsloth",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 5),
            contextWindowSize = 524288,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.1 3B (Q5_K_XL)",
            description = "IBM Granite 4.1 3B with Q5_K_XL quantization. High-quality 5-bit variant. 512K context. (2.28GB)",
            url = "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q5_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 2453939520L, // 2.28GB (actual size from HuggingFace)
            source = "IBM via Unsloth",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 524288,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.1 3B (Q6_K_XL)",
            description = "IBM Granite 4.1 3B with Q6_K_XL quantization. High-quality 6-bit variant. 512K context. (2.84GB)",
            url = "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q6_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 3048299840L, // 2.84GB (actual size from HuggingFace)
            source = "IBM via Unsloth",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 5, recommendedRamGB = 7),
            contextWindowSize = 524288,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Granite 4.1 3B (Q8_K_XL)",
            description = "IBM Granite 4.1 3B with Q8_K_XL quantization. Maximum quality 8-bit variant. 512K context. (3.99GB)",
            url = "https://huggingface.co/unsloth/granite-4.1-3b-GGUF/resolve/main/granite-4.1-3b-UD-Q8_K_XL.gguf?download=true",
            category = "text",
            sizeBytes = 4284472640L, // 3.99GB (actual size from HuggingFace)
            source = "IBM via Unsloth",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 524288,
            modelFormat = "gguf"
        ),

        // Ministral-3 8B Instruct GGUF Models (MistralAI GGUF)
        LLMModel(
            name = "Ministral-3 8B Instruct (Q4_K_M)",
            description = "MistralAI's 8B instruct model. Q4_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 5198911904L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 8B Instruct (Q5_K_M)",
            description = "MistralAI's 8B instruct model. Q5_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-Q5_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 6059268512L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 10),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 8B Instruct (Q8_0)",
            description = "MistralAI's 8B instruct model. Q8_0 quantization. 128k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 9029392800L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 10, recommendedRamGB = 12),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 8B Instruct (Vision Projector, BF16)",
            description = "Multimodal Vision Projector for Ministral-3 8B models. Specifically the BF16 variant required for image input capabilities.",
            url = "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/resolve/0102285ad796bd99af90f58de616092e5630e970/Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf?download=true",
            category = "multimodal",
            sizeBytes = 858283168L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Ministral-3 14B Instruct GGUF Models (MistralAI GGUF)
        LLMModel(
            name = "Ministral-3 14B Instruct (Q4_K_M)",
            description = "MistralAI's 14B instruct model. Q4_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 8239593024L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 10, recommendedRamGB = 12),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 14B Instruct (Q5_K_M)",
            description = "MistralAI's 14B instruct model. Q5_K_M quantization. 128k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q5_K_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 9621091904L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 12, recommendedRamGB = 16),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 14B Instruct (Q8_0)",
            description = "MistralAI's 14B instruct model. Q8_0 quantization. 128k context. Supports Vision (Requires mmproj).",
            url = "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 14359836224L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 16, recommendedRamGB = 20),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Ministral-3 14B Instruct (Vision Projector, BF16)",
            description = "Multimodal Vision Projector for Ministral-3 14B models. Specifically the BF16 variant required for image input capabilities.",
            url = "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-BF16-mmproj.gguf?download=true",
            category = "multimodal",
            sizeBytes = 879258784L,
            source = "MistralAI",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Muse Glimmer 30B Models (Meta via Unsloth GGUF)
        // Enabled on Android via GenieX AAR (supports muse-glimmer architecture).
        // KQuant/DFlash sidecars are intentionally excluded because GenieX does not
        // expose DFlash for multimodal GGUFs.
        LLMModel(
            name = "Muse Glimmer 30B (UD-IQ2_XXS)",
            description = "Meta's 30B vision-language agent model. UD-IQ2_XXS quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 10.75 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ2_XXS.gguf?download=true",
            category = "multimodal",
            sizeBytes = 10746373152L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (UD-IQ2_XS)",
            description = "Meta's 30B vision-language agent model. UD-IQ2_XS quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 11.51 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ2_XS.gguf?download=true",
            category = "multimodal",
            sizeBytes = 11513104416L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 18, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (UD-IQ2_M)",
            description = "Meta's 30B vision-language agent model. UD-IQ2_M quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 12.26 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ2_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 12255421472L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (UD-Q2_K_XL)",
            description = "Meta's 30B vision-language agent model. UD-Q2_K_XL quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 12.44 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-Q2_K_XL.gguf?download=true",
            category = "multimodal",
            sizeBytes = 12444212256L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (UD-IQ3_XXS)",
            description = "Meta's 30B vision-language agent model. UD-IQ3_XXS quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 13.13 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ3_XXS.gguf?download=true",
            category = "multimodal",
            sizeBytes = 13130658848L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (UD-Q3_K_XL)",
            description = "Meta's 30B vision-language agent model. UD-Q3_K_XL quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 13.36 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-Q3_K_XL.gguf?download=true",
            category = "multimodal",
            sizeBytes = 13360983072L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (UD-IQ3_M)",
            description = "Meta's 30B vision-language agent model. UD-IQ3_M quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 14.12 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-IQ3_M.gguf?download=true",
            category = "multimodal",
            sizeBytes = 14122705696L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 20, recommendedRamGB = 24),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (UD-Q4_K_XL)",
            description = "Meta's 30B vision-language agent model. UD-Q4_K_XL quantization. 131k context. Requires a separate Muse Glimmer Vision Projector for image input. 15.88 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-Q4_K_XL.gguf?download=true",
            category = "multimodal",
            sizeBytes = 15878222368L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsThinking = true,
            supportsGpu = true,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 24, recommendedRamGB = 32),
            contextWindowSize = 131072,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (Vision Projector, BF16)",
            description = "Vision Projector (mmproj) required to enable image input for Muse Glimmer 30B GGUF models. BF16 variant. 3.85 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/mmproj-Muse-Glimmer-30B-BF16.gguf?download=true",
            category = "multimodal",
            sizeBytes = 3849173728L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),
        LLMModel(
            name = "Muse Glimmer 30B (Vision Projector, Q8_0)",
            description = "Vision Projector (mmproj) required to enable image input for Muse Glimmer 30B GGUF models. Q8_0 variant for a smaller download. 2.05 GB download.",
            url = "https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/resolve/faa5b025c584459c13febfa5c59883516710ae39/mmproj-Muse-Glimmer-30B-Q8_0.gguf?download=true",
            category = "multimodal",
            sizeBytes = 2051685088L,
            source = "Meta via Unsloth",
            supportsVision = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "gguf"
        ),

        // Whisper on whisper.cpp (the engine the Nexa SDK's whisper_cpp plugin wrapped), 8-bit ggml models from
        // ggerganov/whisper.cpp pinned to a commit. One file each; runs on the CPU (see WhisperCppService).
        LLMModel(
            name = "Whisper Tiny (English-only)",
            description = "OpenAI Whisper Tiny for English, quantized to 8 bits. Fast and light. ~44 MB download.",
            url = "${AsrModels.WHISPER_CPP_BASE_URL}/ggml-tiny.en-q8_0.bin",
            category = "asr",
            sizeBytes = 43550795L,
            source = "OpenAI · MIT (whisper.cpp)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = AsrModels.WHISPER_CPP_FORMAT
        ),
        LLMModel(
            name = "Whisper Tiny (Multilingual)",
            description = "OpenAI Whisper Tiny for 99 languages with automatic language detection, quantized to 8 bits. ~44 MB download.",
            url = "${AsrModels.WHISPER_CPP_BASE_URL}/ggml-tiny-q8_0.bin",
            category = "asr",
            sizeBytes = 43537433L,
            source = "OpenAI · MIT (whisper.cpp)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = AsrModels.WHISPER_CPP_FORMAT
        ),
        LLMModel(
            name = "Whisper Base (English-only)",
            description = "OpenAI Whisper Base for English, quantized to 8 bits. More accurate than Tiny. ~82 MB download.",
            url = "${AsrModels.WHISPER_CPP_BASE_URL}/ggml-base.en-q8_0.bin",
            category = "asr",
            sizeBytes = 81781811L,
            source = "OpenAI · MIT (whisper.cpp)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = AsrModels.WHISPER_CPP_FORMAT
        ),
        LLMModel(
            name = "Whisper Base (Multilingual)",
            description = "OpenAI Whisper Base for 99 languages with automatic language detection, quantized to 8 bits. ~82 MB download.",
            url = "${AsrModels.WHISPER_CPP_BASE_URL}/ggml-base-q8_0.bin",
            category = "asr",
            sizeBytes = 81768585L,
            source = "OpenAI · MIT (whisper.cpp)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = AsrModels.WHISPER_CPP_FORMAT
        ),
        LLMModel(
            name = "Whisper Small (English-only)",
            description = "OpenAI Whisper Small for English, quantized to 8 bits. The most accurate Whisper here; slower. ~264 MB download.",
            url = "${AsrModels.WHISPER_CPP_BASE_URL}/ggml-small.en-q8_0.bin",
            category = "asr",
            sizeBytes = 264477561L,
            source = "OpenAI · MIT (whisper.cpp)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = AsrModels.WHISPER_CPP_FORMAT
        ),
        LLMModel(
            name = "Whisper Small (Multilingual)",
            description = "OpenAI Whisper Small for 99 languages with automatic language detection, quantized to 8 bits. Slower. ~264 MB download.",
            url = "${AsrModels.WHISPER_CPP_BASE_URL}/ggml-small-q8_0.bin",
            category = "asr",
            sizeBytes = 264464607L,
            source = "OpenAI · MIT (whisper.cpp)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = AsrModels.WHISPER_CPP_FORMAT
        ),
        LLMModel(
            name = "Whisper Large v3 Turbo (Multilingual)",
            description = "OpenAI Whisper Large v3 Turbo for 99 languages with automatic language detection, quantized to 8 bits. The most accurate Whisper here. Fast on the Snapdragon NPU (choose NPU), very slow on the CPU. ~874 MB download.",
            url = "${AsrModels.WHISPER_CPP_BASE_URL}/ggml-large-v3-turbo-q8_0.bin",
            category = "asr",
            sizeBytes = 874188075L,
            source = "OpenAI · MIT (whisper.cpp)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = AsrModels.WHISPER_CPP_FORMAT
        ),
        LLMModel(
            name = AsrModels.WHISPER_LITERT_NAME,
            description = "OpenAI Whisper Tiny with int8 weights in Google's LiteRT-LM format. Fast, light English speech recognition on CPU or GPU. ~42 MB download.",
            url = AsrModels.WHISPER_LITERT_URL,
            category = "asr",
            sizeBytes = AsrModels.WHISPER_LITERT_SIZE,
            source = "OpenAI · Apache-2.0 (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = AsrModels.MOONSHINE_NAME,
            description = "Moonshine Tiny with int8 weights in Google's LiteRT-LM format. The fastest and lightest English speech recognition here; short recordings are not padded to 30 seconds. Runs on CPU. ~30 MB download.",
            url = AsrModels.MOONSHINE_URL,
            category = "asr",
            sizeBytes = AsrModels.MOONSHINE_SIZE,
            source = "Useful Sensors · MIT (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = AsrModels.ACFT_TINY_NAME,
            description = "OpenAI Whisper Tiny (English) fine-tuned by FUTO to listen in 10-second windows, so short recordings are not padded to 30 seconds. Very fast English speech recognition. ~60 MB download.",
            url = AsrModels.ACFT_TINY_URL,
            category = "asr",
            sizeBytes = AsrModels.ACFT_TINY_SIZE,
            source = "FUTO · Apache-2.0 (LLM Hub build)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 1, recommendedRamGB = 2),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = AsrModels.ACFT_BASE_NAME,
            description = "OpenAI Whisper Base (English) fine-tuned by FUTO to listen in 10-second windows. More accurate than Tiny on hard audio. ~102 MB download.",
            url = AsrModels.ACFT_BASE_URL,
            category = "asr",
            sizeBytes = AsrModels.ACFT_BASE_SIZE,
            source = "FUTO · Apache-2.0 (LLM Hub build)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 2, recommendedRamGB = 3),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = AsrModels.ACFT_SMALL_NAME,
            description = "OpenAI Whisper Small (English) fine-tuned by FUTO to listen in 10-second windows. The most accurate of the three. ~287 MB download.",
            url = AsrModels.ACFT_SMALL_URL,
            category = "asr",
            sizeBytes = AsrModels.ACFT_SMALL_SIZE,
            source = "FUTO · Apache-2.0 (LLM Hub build)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = AsrModels.PARAKEET_NAME,
            description = "NVIDIA Parakeet TDT 0.6B v3 in Google's LiteRT-LM format, as used by AI Edge Gallery. Accurate speech recognition for 25 European languages with automatic language detection. ~615 MB download.",
            url = AsrModels.PARAKEET_URL,
            category = "asr",
            sizeBytes = AsrModels.PARAKEET_SIZE,
            source = "NVIDIA · CC-BY-4.0 (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = ParakeetUltraModel.NAME,
            description = "Parakeet Ultra by Moondream: NVIDIA's Parakeet TDT 0.6B v3 post-trained for higher accuracy. 25 European languages with automatic language detection, on the CPU. ~1.3 GB download.",
            url = ParakeetUltraModel.urls(ParakeetUltraModel.NAME).first(),
            category = "asr",
            sizeBytes = ParakeetUltraModel.totalBytes(ParakeetUltraModel.NAME),
            source = "Moondream / NVIDIA · CC-BY-4.0 (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            // "onnx" selects the multi-file downloader; the files are LiteRT graphs.
            modelFormat = "onnx",
            additionalFiles = ParakeetUltraModel.urls(ParakeetUltraModel.NAME).drop(1)
        ),
        LLMModel(
            name = ParakeetUltraModel.GPU_NAME,
            description = "Parakeet Ultra by Moondream with a float16 encoder for the GPU: the same 25 European languages, faster on phones with a strong GPU. ~1.3 GB download.",
            url = ParakeetUltraModel.urls(ParakeetUltraModel.GPU_NAME).first(),
            category = "asr",
            sizeBytes = ParakeetUltraModel.totalBytes(ParakeetUltraModel.GPU_NAME),
            source = "Moondream / NVIDIA · CC-BY-4.0 (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 0,
            modelFormat = "onnx",
            additionalFiles = ParakeetUltraModel.urls(ParakeetUltraModel.GPU_NAME).drop(1)
        ),
        LLMModel(
            name = AsrModels.GRANITE_SPEECH_NAME,
            description = "IBM Granite Speech 5.0 2B: accurate speech recognition with punctuation for English, French, German, Spanish, Portuguese and Japanese, GPU accelerated. ~2.8 GB download.",
            url = AsrModels.GRANITE_SPEECH_URL,
            category = "asr",
            sizeBytes = AsrModels.GRANITE_SPEECH_SIZE,
            source = "IBM · Apache-2.0 (LiteRT Community)",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 0,
            modelFormat = "litertlm"
        ),
        LLMModel(
            name = AsrModels.MLKIT_BASIC_NAME,
            description = "Google ML Kit on-device speech recognition. The model is installed and kept up to date by the system, so it uses no app storage.",
            url = AsrModels.MLKIT_BASIC_URL,
            category = "asr",
            sizeBytes = 0L,
            source = "Google ML Kit",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = AsrModels.MLKIT_FORMAT
        ),
        LLMModel(
            name = AsrModels.MLKIT_ADVANCED_NAME,
            description = "Google ML Kit high-quality on-device speech recognition for recent flagship devices. The model is installed and kept up to date by the system, so it uses no app storage.",
            url = AsrModels.MLKIT_ADVANCED_URL,
            category = "asr",
            sizeBytes = 0L,
            source = "Google ML Kit",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 0,
            modelFormat = AsrModels.MLKIT_FORMAT
        )
    )

    val musicGenerationModels = listOf(
        LLMModel(
            name = "SoundGen Quick (LiteRT)",
            description = "Fast local sound effects and music generation. Pinned to commit e50bf9d. ~1.1 GB download.",
            url = "https://huggingface.co/jegly/audio/resolve/e50bf9dff759c8622371a9c43ede989ea2d04b32/dit_model.tflite",
            category = "music_generation",
            sizeBytes = 1101795872L,
            source = "jegly/audio via HuggingFace",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 6),
            contextWindowSize = 0,
            modelFormat = "tflite",
            additionalFiles = listOf(
                // The decoder with its two largest dilated convolutions rewritten as undilated ones (same output), which
                // LiteRT 2.3.0 compiles for the GPU; see timmyboy26/soundgen-quick-litert-gpu.
                "https://huggingface.co/timmyboy26/soundgen-quick-litert-gpu/resolve/610d2ad5b7058f53da8465b584d042b6ee8ed6f9/autoencoder_model_undilated_1g.tflite",
                "https://huggingface.co/jegly/audio/resolve/e50bf9dff759c8622371a9c43ede989ea2d04b32/conditioners_float32.tflite",
                "https://huggingface.co/jegly/audio/resolve/e50bf9dff759c8622371a9c43ede989ea2d04b32/spiece.model"
            )
        ),
        LLMModel(
            name = "SoundGen HD (LiteRT)",
            description = "Higher quality local audio generation (L256 model). Pinned to commit 43a3e87. ~2.0 GB download.",
            url = "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/dit_L256_int8.tflite",
            category = "music_generation",
            sizeBytes = 2042553968L,
            source = "jegly/noise via HuggingFace",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 0,
            modelFormat = "tflite",
            additionalFiles = listOf(
                "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/ae_dec_L256_int8.tflite",
                "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/t5gemma_enc_int8.tflite",
                "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/tokenizer.model"
            )
        ),
        LLMModel(
            name = "SoundGen HD Long (AudioGen)",
            description = "Longer high-quality local audio generation (L2048 model). Pinned to commit 43a3e87. ~2.1 GB download.",
            url = "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/dit_L2048_int8.tflite",
            category = "music_generation",
            sizeBytes = 2107289483L,
            source = "jegly/noise via HuggingFace",
            supportsVision = false,
            supportsAudio = true,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
            contextWindowSize = 0,
            modelFormat = "tflite",
            additionalFiles = listOf(
                "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/ae_dec_L2048_int8.tflite",
                "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/t5gemma_enc_int8.tflite",
                "https://huggingface.co/jegly/noise/resolve/43a3e8771f62bfc9257276c7e2adee9c76d601dd/tokenizer.model"
            )
        ),
        // Stable Audio 3, Stability AI's official LiteRT rung builds (see StableAudio3). Each bundle is its
        // int8 DiT, the int8 SAME-S decoder, the fp16 T5Gemma encoder and the SentencePiece tokenizer.
        // sizeBytes = the sum of the four files at this commit.
        stableAudio3Model(
            name = "Stable Audio 3 Small Music",
            description = "Stability AI's Stable Audio 3 small music model. Any length up to 2 minutes, runs on the CPU. Stability AI Community License. Pinned to commit 30cb264. ~1.2 GB download.",
            ditPath = "tflite/sa3-sm-music/dit_w8a8.tflite",
            sizeBytes = 1201501987L,
            minRamGB = 4
        ),
        stableAudio3Model(
            name = "Stable Audio 3 Small SFX",
            description = "Stability AI's Stable Audio 3 small sound effects model. Any length up to 2 minutes, runs on the CPU. Stability AI Community License. Pinned to commit 30cb264. ~1.2 GB download.",
            ditPath = "tflite/sa3-sm-sfx/dit_w8a8.tflite",
            sizeBytes = 1201501987L,
            minRamGB = 4
        ),
        stableAudio3Model(
            name = "Stable Audio 3 Medium",
            description = "Stability AI's Stable Audio 3 medium model for higher quality music and sound. Any length up to 6 minutes, runs on the CPU. Stability AI Community License. Pinned to commit 30cb264. ~2.3 GB download.",
            ditPath = "tflite/sa3-m/dit_w8a8.tflite",
            sizeBytes = 2329860291L,
            minRamGB = 6
        )
    ) + magentaRealtimeModels()

    private const val MAGENTA_RT2_REPO =
        "https://huggingface.co/a8nova/adreno-llms-weights/resolve/7a5f7a1d4fe10589d4b7984b6161591065902707/magenta-realtime-2"

    /**
     * Magenta RealTime 2 Small through the adreno-llms OpenCL engine (see MagentaRealtime), on the Snapdragons where
     * GGUF models run on the GPU (DeviceInfo.isGgufGpuSupported). Live
     * generation is offered where it runs faster than playback; other chips generate first, then play. Weights: Google DeepMind, CC BY 4.0, converted by adreno-llms (public
     * mirror pinned to a commit). sizeBytes = the sum of the files at this commit.
     */
    private fun magentaRealtimeModels(): List<LLMModel> {
        if (!DeviceInfo.isGgufGpuSupported()) return emptyList()
        val live = MagentaRealtime.isLiveSupported()
        return listOf(
            LLMModel(
                name = MagentaRealtime.MODEL_NAME,
                description = if (live) {
                    "Google DeepMind's Magenta RealTime 2 (230M) for live music that keeps playing as it is generated, steered by your prompt, also with the screen locked. Runs on the GPU. Weights CC BY 4.0, engine by adreno-llms. ~0.9 GB download."
                } else {
                    "Google DeepMind's Magenta RealTime 2 (230M) music generation on the GPU. Live generation needs a Snapdragon 8 Elite Gen 5 or newer; on this phone the clip is generated first, then played. Weights CC BY 4.0, engine by adreno-llms. ~0.9 GB download."
                },
                url = "$MAGENTA_RT2_REPO/model.fp16.bin",
                category = "music_generation",
                sizeBytes = 864048877L,
                source = "Google DeepMind (adreno-llms build)",
                supportsVision = false,
                supportsAudio = true,
                supportsGpu = true,
                requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
                contextWindowSize = 0,
                modelFormat = "bin",
                additionalFiles = listOf(
                    "model.fp16.meta.json", "model.codec.f32.bin", "model.codec.f32.idx", "model.codec.f32.meta.json",
                    "musiccoca.fp16.bin", "musiccoca.fp16.meta.json", "musiccoca_spm.bin", "istft_window.bin",
                    "optest_input.bin", "optest_source.bin"
                ).map { "$MAGENTA_RT2_REPO/$it" }
            )
        )
    }

    private const val SA3_REPO =
        "https://huggingface.co/stabilityai/stable-audio-3-optimized/resolve/30cb2644da54bfa63275d1bc7f1fa67fc718680f"

    private fun stableAudio3Model(name: String, description: String, ditPath: String, sizeBytes: Long, minRamGB: Int) = LLMModel(
        name = name,
        description = description,
        url = "$SA3_REPO/$ditPath",
        category = "music_generation",
        sizeBytes = sizeBytes,
        source = "Stability AI via HuggingFace",
        supportsVision = false,
        supportsAudio = true,
        supportsGpu = false,
        requirements = ModelRequirements(minRamGB = minRamGB, recommendedRamGB = minRamGB + 2),
        contextWindowSize = 0,
        modelFormat = "tflite",
        additionalFiles = listOf(
            "$SA3_REPO/tflite/same-s/dec_w8a8.tflite",
            "$SA3_REPO/tflite/t5gemma/encoder_fp16.tflite",
            "$SA3_REPO/tokenizer.model"
        )
    )

    private const val LTXV_GGUF_REPO =
        "https://huggingface.co/calcuis/ltxv-gguf/resolve/0990265881485e3419312141f6a1974ab2f7a4c6"

    // All files of a video model are downloaded into filesDir/models/<sanitized name>/ with their
    // original file names (see VideoGenEngine.modelDir). sizeBytes is the sum of every file.
    val videoGenerationModels = listOf(
        // Per-file sizes (x-linked-size): ltxv-2b-0.9.8-distilled-q4_0.gguf 1263727104,
        // t5xxl_fp16-q4_0.gguf 2896123072, ltxv_0.9.5_vae_fp16.safetensors 2493868876
        LLMModel(
            name = "LTX-Video 2B 0.9.8 Distilled (Q4_0)",
            description = "Lightricks LTX-Video 2B distilled for on-device text-to-video and image-to-video. Generates short clips in ~8 denoising steps. Bundles the Q4_0 transformer (1.3 GB), T5-XXL Q4_0 text encoder (2.9 GB) and VAE (2.5 GB). Pinned to commit 0990265. LTXV Open Weights License. ~6.7 GB download.",
            url = "$LTXV_GGUF_REPO/ltxv-2b-0.9.8-distilled-q4_0.gguf",
            category = "video_generation",
            sizeBytes = 6653719052L,
            source = "Lightricks (GGUF by calcuis)",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 0,
            modelFormat = "ltxv_gguf",
            additionalFiles = listOf(
                "$LTXV_GGUF_REPO/t5xxl_fp16-q4_0.gguf",
                "$LTXV_GGUF_REPO/ltxv_0.9.5_vae_fp16.safetensors"
            )
        ),
        // Per-file sizes (x-linked-size): ltxv-2b-0.9.8-distilled-q8_0.gguf 2173891072,
        // t5xxl_fp16-q4_0.gguf 2896123072, ltxv_0.9.5_vae_fp16.safetensors 2493868876
        LLMModel(
            name = "LTX-Video 2B 0.9.8 Distilled (Q8_0)",
            description = "Higher quality Lightricks LTX-Video 2B distilled for on-device text-to-video and image-to-video. Generates short clips in ~8 denoising steps. Bundles the Q8_0 transformer (2.2 GB), T5-XXL Q4_0 text encoder (2.9 GB) and VAE (2.5 GB). Pinned to commit 0990265. LTXV Open Weights License. ~7.6 GB download.",
            url = "$LTXV_GGUF_REPO/ltxv-2b-0.9.8-distilled-q8_0.gguf",
            category = "video_generation",
            sizeBytes = 7563883020L,
            source = "Lightricks (GGUF by calcuis)",
            supportsVision = false,
            supportsGpu = true,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 0,
            modelFormat = "ltxv_gguf",
            additionalFiles = listOf(
                "$LTXV_GGUF_REPO/t5xxl_fp16-q4_0.gguf",
                "$LTXV_GGUF_REPO/ltxv_0.9.5_vae_fp16.safetensors"
            )
        )
    ) + ltxvNpuModels() + ltxvLiteRtModels() + sanaLiteRtModels()

    // QNN context binaries for the Hexagon NPU, built by android/tools/ltxv_qnn (QAIRT 2.50).
    private const val LTXV_QNN_REPO =
        "https://huggingface.co/timmyboy26/LTX-Video-2B-0.9.8-distilled-QNN/resolve/d18f8e87a7483f6f6fadb203629922c9742b8283"

    private const val LTXV_T5_SIZE = 2896123072L
    private const val LTXV_VAE_GGUF_SIZE = 2493868876L
    private const val LTXV_QNN_STUB_SIZE = 26911008L

    /**
     * One NPU build: Hexagon arch folder, the SoCs (Build.SOC_MODEL) it runs on, and exact file
     * sizes. Context binaries run on any SoC of the same Hexagon arch (QAIRT 2.50 "Supported
     * Snapdragon devices") whose HTP has FP16, which the transformer's activations need.
     * qnn-context-binary-generator reports no FP16 for SM8635 (8s Gen 3), SM7675 (7+ Gen 3),
     * SM6450 (6 Gen 1), SM7475 (7+ Gen 2), SM8735 (8s Gen 4) and SM7750 (7 Gen 4).
     */
    private data class LtxvNpuBuild(
        val chips: String,
        val arch: String,
        val socs: Set<String>,
        val shape: String,
        val files: List<Pair<String, Long>>,
        // Longer clips: their own repo commit and folder, and a catalog name suffix (" 5s").
        val repo: String = LTXV_QNN_REPO,
        val folder: String = arch,
        val label: String = "",
        // Above 8, phones with less RAM don't list the build at all.
        val minRamGB: Int = 8
    )

    // LTX-Video 5 s (512x320, 121 frames): the transformer compiled for 2560 tokens; the 512x320x25 decoder runs over
    // windows of the clip (LTXVideoQnnVAE.decode_windows). Builds are added as they pass on a device.
    private const val LTXV_QNN_LONG_REPO =
        "https://huggingface.co/timmyboy26/LTX-Video-2B-0.9.8-distilled-QNN/resolve/8efe4449f18c0d7b17d47ca8fbefe301d32a9f92"
    private val ltxvNpuLongBuilds: List<LtxvNpuBuild> get() = listOf(
        LtxvNpuBuild("Snapdragon 8 Gen 3", "v75", setOf("SM8650", "SM8650P", "QCS8625"), "512x320x121", listOf(
            "ltxv_chunk0.bin" to 670057312L, "ltxv_chunk1.bin" to 655708064L, "ltxv_chunk2.bin" to 655708064L,
            "ltxv_chunk3.bin" to 664002888L, "ltxv_vae_512x320x25.bin" to 635684920L,
            "ltxv_vae_enc_512x320.bin" to 467333120L
        ), repo = LTXV_QNN_LONG_REPO, folder = "v75/512x320x121", label = " 5s"),
        LtxvNpuBuild("Snapdragon 8 Elite", "v79", setOf("SM8750", "SM8750P"), "512x320x121", listOf(
            "ltxv_chunk0.bin" to 678502400L, "ltxv_chunk1.bin" to 660139936L, "ltxv_chunk2.bin" to 660139936L,
            "ltxv_chunk3.bin" to 668909896L, "ltxv_vae_512x320x25.bin" to 1167245312L,
            "ltxv_vae_enc_512x320.bin" to 467365888L
        ), repo = LTXV_QNN_LONG_REPO, folder = "v79/512x320x121", label = " 5s"),
        // 12 GB only: on 8 GB phones (Galaxy S23 Ultra 256 GB) the app hangs mapping the 617 MB NPU spill-fill buffer.
        LtxvNpuBuild("Snapdragon 8 Gen 2", "v73", setOf("SM8550", "SM8550P", "QCS8550", "QCM8550"), "512x320x121", listOf(
            "ltxv_chunk0.bin" to 670376800L, "ltxv_chunk1.bin" to 658608032L, "ltxv_chunk2.bin" to 658644896L,
            "ltxv_chunk3.bin" to 666136904L, "ltxv_vae_512x320x25.bin" to 635607096L,
            "ltxv_vae_enc_512x320.bin" to 467337216L
        ), repo = LTXV_QNN_LONG_REPO, folder = "v73/512x320x121", label = " 5s", minRamGB = 12),
        LtxvNpuBuild("Snapdragon 8 Gen 1 and 8+ Gen 1", "v69", setOf("SM8450", "SM8475", "SM8475P"), "512x320x121", listOf(
            "ltxv_chunk0.bin" to 562586464L, "ltxv_chunk1.bin" to 526462880L, "ltxv_chunk2.bin" to 523775904L,
            "ltxv_chunk3.bin" to 528478536L, "ltxv_vae_512x320x25.bin" to 634923064L,
            "ltxv_vae_enc_512x320.bin" to 467210240L
        ), repo = LTXV_QNN_LONG_REPO, folder = "v69/512x320x121", label = " 5s"),
        LtxvNpuBuild("Snapdragon 8 Elite Gen 5", "v81", setOf("SM8850", "SM8850P"), "512x320x121", listOf(
            "ltxv_chunk0.bin" to 671199232L, "ltxv_chunk1.bin" to 620453888L, "ltxv_chunk2.bin" to 620453888L,
            "ltxv_chunk3.bin" to 621711360L, "ltxv_vae_512x320x25.bin" to 1165504512L,
            "ltxv_vae_enc_512x320.bin" to 468058112L
        ), repo = LTXV_QNN_LONG_REPO, folder = "v81/512x320x121", label = " 5s"),
        LtxvNpuBuild("Snapdragon 8 Elite Gen 6, 8 Elite Extreme Gen 6", "v85", setOf("SM8950", "SM8975"), "512x320x121", listOf(
            "ltxv_chunk0.bin" to 693465088L, "ltxv_chunk1.bin" to 624644096L, "ltxv_chunk2.bin" to 624644096L,
            "ltxv_chunk3.bin" to 625541120L, "ltxv_vae_512x320x25.bin" to 1168105472L,
            "ltxv_vae_enc_512x320.bin" to 467476480L
        ), repo = LTXV_QNN_LONG_REPO, folder = "v85/512x320x121", label = " 5s")
    )

    // Sizes of the files in tools/ltxv_qnn's hf_upload/ layout (transformer: INT8 weights, VAE: W8A16).
    // A getter, not a stored property: videoGenerationModels (declared above) reads it while the
    // object is still initializing.
    private val ltxvNpuBuilds: List<LtxvNpuBuild> get() = listOf(
        // SM7450 (7 Gen 1) is v69 too but has 2 MB VTCM; these graphs are compiled for 8 MB.
        LtxvNpuBuild("Snapdragon 8 Gen 1 and 8+ Gen 1", "v69", setOf("SM8450", "SM8475", "SM8475P"), "512x320x25", listOf(
            "ltxv_chunk0.bin" to 525525856L, "ltxv_chunk1.bin" to 482893728L, "ltxv_chunk2.bin" to 482860960L,
            "ltxv_chunk3.bin" to 483357000L, "ltxv_vae_512x320x25.bin" to 634923064L,
            "ltxv_vae_enc_512x320.bin" to 234525560L
        )),
        // Integer-only graphs (INT8 weights, INT16 activations) for v73 HTPs without FP16, compiled for
        // 4 MB VTCM (the 8s Gen 4 has 8 MB, the others 4 MB).
        LtxvNpuBuild("Snapdragon 8s Gen 4, 8s Gen 3, 7+ Gen 3 and 7 Gen 4", "v73-int", setOf(
            "SM8735", "SM8735P", "SM8635", "SM8635P", "SM7675", "SM7675P", "SM7750", "SM7750P"
        ), "512x320x25", listOf(
            "ltxv_chunk0.bin" to 548604864L, "ltxv_chunk1.bin" to 490940416L, "ltxv_chunk2.bin" to 491026432L,
            "ltxv_chunk3.bin" to 491534840L, "ltxv_vae_512x320x25.bin" to 656114376L
        )),
        LtxvNpuBuild("Snapdragon 8 Gen 2", "v73", setOf("SM8550", "SM8550P", "QCS8550", "QCM8550"), "512x320x25", listOf(
            "ltxv_chunk0.bin" to 532620128L, "ltxv_chunk1.bin" to 489185184L, "ltxv_chunk2.bin" to 489185184L,
            "ltxv_chunk3.bin" to 490160456L, "ltxv_vae_512x320x25.bin" to 635607096L,
            "ltxv_vae_enc_512x320.bin" to 234779512L
        )),
        LtxvNpuBuild("Snapdragon 8 Gen 3", "v75", setOf("SM8650", "SM8650P", "QCS8625"), "768x512x25", listOf(
            "ltxv_chunk0.bin" to 607126368L, "ltxv_chunk1.bin" to 542375840L, "ltxv_chunk2.bin" to 542400416L,
            "ltxv_chunk3.bin" to 544665928L, "ltxv_vae_768x512x25.bin" to 697722936L, "ltxv_vae_enc_768x512.bin" to 237863800L
        )),
        LtxvNpuBuild("Snapdragon 8 Elite", "v79", setOf("SM8750", "SM8750P"), "768x512x25", listOf(
            "ltxv_chunk0.bin" to 608211808L, "ltxv_chunk1.bin" to 542859168L, "ltxv_chunk2.bin" to 542863264L,
            "ltxv_chunk3.bin" to 545222984L, "ltxv_vae_768x512x25.bin" to 683989048L, "ltxv_vae_enc_768x512.bin" to 236819320L
        )),
        // The 8 Elite Gen 5 (v81) 1 s build is not offered: its 768x512 decoder fails on the NPU and falls back to the
        // CPU (its files stay in the repo's v81/ folder). The 8 Elite Gen 5 gets the 5 s build.
        // Compiled with QAIRT 2.52 (soc_model 103) from the same quantized graphs as the v81 build.
        // SM8950 (8 Elite Gen 6) shares Hexagon v85 with SM8975 (8 Elite Extreme Gen 6), so it runs the same binaries.
        LtxvNpuBuild("Snapdragon 8 Elite Gen 6, 8 Elite Extreme Gen 6", "v85", setOf("SM8950", "SM8975"), "768x512x25", listOf(
            "ltxv_chunk0.bin" to 619474944L, "ltxv_chunk1.bin" to 554983424L, "ltxv_chunk2.bin" to 554983424L,
            "ltxv_chunk3.bin" to 557658112L, "ltxv_vae_768x512x25.bin" to 709554176L, "ltxv_vae_enc_768x512.bin" to 236802048L
        ))
    )

    // Debug builds only: `adb shell setprop debug.llmhub.soc SM8735` offers another SoC's NPU build,
    // so a build for a chip without a test device can be run on a compatible one (same Hexagon arch).
    internal fun socForMatching(): String {
        if (com.llmhub.llmhub.BuildConfig.DEBUG) {
            val forced = runCatching {
                Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
                    .invoke(null, "debug.llmhub.soc") as String
            }.getOrDefault("")
            if (forced.isNotBlank()) return forced.uppercase()
        }
        return DeviceInfo.getDeviceSoc().uppercase()
    }

    private fun ltxvNpuModels(): List<LLMModel> {
        val soc = socForMatching()
        val ram = DeviceInfo.totalRamBytes
        // Android reports less than the marketed size: a 12 GB Tab S9+ shows 10.9 GiB, an 8 GB S22 Ultra 7.1 GiB.
        // 0 means unknown (unit tests), which keeps every build.
        return (ltxvNpuBuilds + ltxvNpuLongBuilds).filter { build ->
            soc in build.socs && (build.minRamGB <= 8 || ram == 0L || ram >= (build.minRamGB - 2L) shl 30)
        }.map { build ->
            val npuBytes = build.files.sumOf { it.second }
            val (w, h, f) = build.shape.split("x")
            LLMModel(
                name = "LTX-Video 2B 0.9.8 Distilled${build.label} (NPU ${build.arch})",
                description = "Lightricks LTX-Video 2B distilled compiled for the Hexagon ${build.arch} NPU (${build.chips}). " +
                    "${w}x$h, $f frames per clip. Bundles the NPU transformer and VAE decoder " +
                    "(${"%.1f".format(npuBytes / 1e9)} GB), the T5-XXL Q4_0 text encoder (2.9 GB) and the VAE used for " +
                    "image-to-video (2.5 GB). Pinned to commit fc8e5ed. LTXV Open Weights License.",
                url = "${build.repo}/${build.folder}/${build.files.first().first}",
                category = "video_generation",
                sizeBytes = npuBytes + LTXV_QNN_STUB_SIZE + LTXV_T5_SIZE + LTXV_VAE_GGUF_SIZE,
                source = "Lightricks (QNN build by LLM Hub)",
                supportsVision = false,
                supportsGpu = false,
                requirements = ModelRequirements(minRamGB = build.minRamGB, recommendedRamGB = maxOf(12, build.minRamGB)),
                contextWindowSize = 0,
                modelFormat = "ltxv_qnn",
                additionalFiles = build.files.drop(1).map { "${build.repo}/${build.folder}/${it.first}" } + listOf(
                    "$LTXV_QNN_REPO/ltxv_qnn_stub.safetensors",
                    "$LTXV_GGUF_REPO/t5xxl_fp16-q4_0.gguf",
                    "$LTXV_GGUF_REPO/ltxv_0.9.5_vae_fp16.safetensors"
                )
            )
        }
    }

    // LiteRT builds of the same transformer, AOT-compiled per MediaTek / Google Tensor NPU by android/tools/ltxv_litert.
    private const val LTXV_LITERT_REPO =
        "https://huggingface.co/timmyboy26/LTX-Video-2B-0.9.8-distilled-LiteRT-NPU/resolve/c38ea32b9c38da3017fa5df5ab7c60403ed0e4c3/512x320x25"

    // The NPU image encoder (start/end/keyframe images), one 512x320 frame per call, next to each chip's decoder.
    private const val LTXV_LITERT_ENC_REPO =
        "https://huggingface.co/timmyboy26/LTX-Video-2B-0.9.8-distilled-LiteRT-NPU/resolve/58628c92edac448db5f528d3294d55eb243ea886/512x320x25"
    // A getter: the LiteRT builds below read it while the object is still initializing (a stored map is still null then).
    private val LTXV_LITERT_ENC_SIZES: Map<String, Long> get() = mapOf(
        "MT6989" to 465734780L, "MT6991" to 465691252L, "MT6993" to 465838004L, "TENSOR_G6" to 466681856L,
        "TENSOR_G5" to 468927168L
    )

    /**
     * One per-SoC LiteRT build: the Build.SOC_MODEL values it runs on, the sizes of ltxv_chunk0..3.tflite and of the
     * NPU decoder ltxv_vae.tflite, or of [cpuVaeSize] ltxv_vae_tile_cpu.tflite, an uncompiled tile decoder run on the
     * CPU through LiteRT (both null: stable-diffusion.cpp decodes on the CPU).
     */
    private data class LtxvLiteRtBuild(
        val chips: String, val folder: String, val socs: Set<String>, val chunkSizes: List<Long>, val vaeSize: Long? = null,
        val cpuVaeSize: Long? = null,
        // Longer clips: the chunks' shape folder and a catalog name suffix; the decoder stays the 25-frame one.
        val chunkRepo: String = LTXV_LITERT_REPO, val label: String = "", val clip: String = "25 frames",
        // Lowest Android API level whose system NPU library opens the build's graphs.
        val minSdk: Int = 0
    )

    // A getter: videoGenerationModels (declared above) reads it while the object is still initializing.
    // Tensor G4 is left out: its chunk 1 build loses too much precision. Tensor G5 needs the system NPU library of
    // Android 17 (on Android 16 the Pixel 10 cannot open the graphs); it runs on a Pixel 10 with Android 17.
    private val ltxvLiteRtBuilds: List<LtxvLiteRtBuild> get() = listOf(
        LtxvLiteRtBuild("MediaTek Dimensity 9300", "MT6989", setOf("MT6989"), listOf(1137239648L, 1051674644L, 1051674644L, 1052254844L), 1106971736L),
        LtxvLiteRtBuild("MediaTek Dimensity 9400", "MT6991", setOf("MT6991"), listOf(1136986508L, 1051415800L, 1051415800L, 1052002544L), 1107167148L),
        LtxvLiteRtBuild("MediaTek Dimensity 9500", "MT6993", setOf("MT6993"), listOf(1027234692L, 941660344L, 941660344L, 942277116L), 1107222620L),
        LtxvLiteRtBuild("Google Tensor G6", "TENSOR_G6", setOf("TENSOR G6"), listOf(1039110624L, 952412736L, 952412736L, 953004208L), cpuVaeSize = 1106805408L),
        LtxvLiteRtBuild("Google Tensor G5", "TENSOR_G5", setOf("TENSOR G5"), listOf(1029889888L, 944264384L, 944264384L, 944833072L), cpuVaeSize = 1106805408L,
            minSdk = 37)
    ) + ltxvLiteRtLongBuilds

    // LTX-Video 5 s (512x320, 121 frames): the transformer compiled for 2560 tokens; the 25-frame decoders run over
    // windows of the clip (LiteRtLtxChunkExecutor.decodeWindows).
    private const val LTXV_LITERT_LONG_REPO =
        "https://huggingface.co/timmyboy26/LTX-Video-2B-0.9.8-distilled-LiteRT-NPU/resolve/585fadff283a0d3a07ba7766783246ca4ef04e4c/512x320x121"
    private val ltxvLiteRtLongBuilds: List<LtxvLiteRtBuild> get() = listOf(
        LtxvLiteRtBuild("MediaTek Dimensity 9300", "MT6989", setOf("MT6989"), listOf(1467576272L, 1382011268L, 1382011268L, 1382560480L), 1106971736L,
            chunkRepo = LTXV_LITERT_LONG_REPO, label = " 5s", clip = "121 frames (5 s)"),
        LtxvLiteRtBuild("MediaTek Dimensity 9400", "MT6991", setOf("MT6991"), listOf(1467325100L, 1381754392L, 1381754392L, 1382307232L), 1107167148L,
            chunkRepo = LTXV_LITERT_LONG_REPO, label = " 5s", clip = "121 frames (5 s)"),
        LtxvLiteRtBuild("MediaTek Dimensity 9500", "MT6993", setOf("MT6993"), listOf(1027300020L, 941725672L, 941725672L, 942282492L), 1107222620L,
            chunkRepo = LTXV_LITERT_LONG_REPO, label = " 5s", clip = "121 frames (5 s)"),
        LtxvLiteRtBuild("Google Tensor G6", "TENSOR_G6", setOf("TENSOR G6"), listOf(1076191344L, 989291664L, 989291664L, 990089520L), cpuVaeSize = 1106805408L,
            chunkRepo = LTXV_LITERT_LONG_REPO, label = " 5s", clip = "121 frames (5 s)")
    )

    private fun ltxvLiteRtModels(): List<LLMModel> {
        val soc = socForMatching()
        return ltxvLiteRtBuilds.filter { build ->
            Build.VERSION.SDK_INT >= build.minSdk && build.socs.any { soc == it || soc.startsWith(it) }
        }.map { build ->
            val npuBytes = build.chunkSizes.sum()
            LLMModel(
                name = "LTX-Video 2B 0.9.8 Distilled${build.label} (NPU ${build.chips})",
                description = "Lightricks LTX-Video 2B distilled with the transformer compiled for the ${build.chips} NPU. " +
                    "512x320, ${build.clip} per clip. Bundles the NPU transformer (${"%.1f".format(npuBytes / 1e9)} GB), " +
                    "the T5-XXL Q4_0 text encoder (2.9 GB) and the VAE (2.5 GB). LTXV Open Weights License.",
                url = "${build.chunkRepo}/${build.folder}/ltxv_chunk0.tflite",
                category = "video_generation",
                sizeBytes = npuBytes + (build.vaeSize ?: build.cpuVaeSize ?: 0L) + (LTXV_LITERT_ENC_SIZES[build.folder] ?: 0L) +
                    LTXV_QNN_STUB_SIZE + LTXV_T5_SIZE + LTXV_VAE_GGUF_SIZE,
                source = "Lightricks (LiteRT build by LLM Hub)",
                supportsVision = false,
                supportsGpu = false,
                requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
                contextWindowSize = 0,
                modelFormat = "ltxv_litert",
                additionalFiles = (1 until build.chunkSizes.size).map { "${build.chunkRepo}/${build.folder}/ltxv_chunk$it.tflite" } +
                    listOfNotNull(
                        build.vaeSize?.let { "$LTXV_LITERT_REPO/${build.folder}/ltxv_vae.tflite" },
                        build.cpuVaeSize?.let { "$LTXV_LITERT_REPO/${build.folder}/ltxv_vae_tile_cpu.tflite" },
                        LTXV_LITERT_ENC_SIZES[build.folder]?.let { "$LTXV_LITERT_ENC_REPO/${build.folder}/ltxv_vae_enc.tflite" }
                    ) + listOf(
                    "$LTXV_QNN_REPO/ltxv_qnn_stub.safetensors",
                    "$LTXV_GGUF_REPO/t5xxl_fp16-q4_0.gguf",
                    "$LTXV_GGUF_REPO/ltxv_0.9.5_vae_fp16.safetensors"
                )
            )
        }
    }

    // SANA-Video 2B, the transformer AOT-compiled per MediaTek / Google Tensor NPU by android/tools/sana_litert, with
    // SANA's own Gemma-2 2B text encoder as a Q8_0 GGUF for llama.cpp.
    private const val SANA_LITERT_REPO = "https://huggingface.co/timmyboy26/SANA-Video-LiteRT-NPU/resolve/2f1c1277c13365350fbe17b29a3fa404618dbe92"
    private const val SANA_LITERT_SHAPE = "$SANA_LITERT_REPO/2b/832x480x17"
    private const val SANA_G5_REV = "1d4f2586af236f9148d33bb296b45222ee374c87"
    private const val SANA_LITERT_LONG_SHAPE =
        "https://huggingface.co/timmyboy26/SANA-Video-LiteRT-NPU/resolve/649bc8e7108f2d6a64941eadc179937b68b5c85a/2b/832x480x81"
    private const val SANA_TEXT_ENCODER_SIZE = 2784495072L
    private const val SANA_TILE_VAE_SIZE = 1057800912L

    /**
     * One per-SoC SANA build: chunk sizes and the decoder (the SoC's NPU build, or null for the tiled CPU decoder).
     * [windowedVae]: the NPU decoder is the 17-frame one, run over overlapping windows of a longer clip.
     */
    private data class SanaLiteRtBuild(
        val chips: String, val folder: String, val socs: Set<String>, val chunkSizes: List<Long>, val vaeSize: Long?,
        val windowedVae: Boolean = false,
        // Repo commit holding this build's chunks when it is newer than the shape's pin (other files stay on the pin).
        val chunkRev: String? = null,
        // Lowest Android API level whose system NPU library opens the build's graphs.
        val minSdk: Int = 0
    )

    /** One clip shape: its folder, how it reads in the catalog, its per-SoC builds and its pipeline files' total size. */
    private data class SanaLiteRtShape(val folder: String, val label: String, val clip: String, val builds: List<SanaLiteRtBuild>, val pipelineSize: Long)

    // A getter: videoGenerationModels (declared above) reads it while the object is still initializing.
    // Snapdragon is left out: its NPU runs these graphs with too little precision (the video comes out as noise).
    // The 5-second shape has only the builds tested end to end so far; the tiled CPU decoder there is the 17-frame
    // one, run over overlapping windows (SanaLiteRtVideoRuntime.decodeWindows).
    private val sanaLiteRtShapes: List<SanaLiteRtShape> get() = listOf(
        SanaLiteRtShape(SANA_LITERT_SHAPE, "", "17 frames (1 s)", listOf(
            SanaLiteRtBuild("MediaTek Dimensity 9300", "MT6989", setOf("MT6989"), listOf(1100264788L, 1007805512L, 1007805512L, 1008403592L), 1057734252L),
            SanaLiteRtBuild("MediaTek Dimensity 9400", "MT6991", setOf("MT6991"), listOf(1100172276L, 1007703808L, 1007703808L, 1008304756L), 1057862092L),
            SanaLiteRtBuild("MediaTek Dimensity 9500", "MT6993", setOf("MT6993"), listOf(1102740612L, 1010272496L, 1010272496L, 1010877808L), 1057986808L),
            SanaLiteRtBuild("Google Tensor G6", "TENSOR_G6", setOf("TENSOR G6"), listOf(1141277056L, 1036183968L, 1036183968L, 1036842304L), null),
            // Tensor G5 needs Android 17's system NPU library (Android 16 cannot open the graphs), as for LTX-Video.
            SanaLiteRtBuild("Google Tensor G5", "TENSOR_G5", setOf("TENSOR G5"), listOf(1113559104L, 1016339488L, 1016339488L, 1017069760L), null,
                chunkRev = SANA_G5_REV, minSdk = 37)
        ), 3114L + 2764800L + 1200L + 1024L + 262080L + 262080L),
        SanaLiteRtShape(SANA_LITERT_LONG_SHAPE, " 5s", "81 frames (5 s)", listOf(
            // The Dimensity 9300 APU fails the one-shot 81-frame decode, so it decodes 17-frame windows on the NPU.
            SanaLiteRtBuild("MediaTek Dimensity 9300", "MT6989", setOf("MT6989"), listOf(1100269220L, 1007809944L, 1007809944L, 1008408024L), 1057734252L, windowedVae = true),
            SanaLiteRtBuild("MediaTek Dimensity 9400", "MT6991", setOf("MT6991"), listOf(1100180796L, 1007712328L, 1007712328L, 1008313276L), 1057862232L),
            SanaLiteRtBuild("MediaTek Dimensity 9500", "MT6993", setOf("MT6993"), listOf(1102750972L, 1010282856L, 1010282856L, 1010888168L), 1057986956L),
            SanaLiteRtBuild("Google Tensor G6", "TENSOR_G6", setOf("TENSOR G6"), listOf(1168622848L, 1063588192L, 1063588192L, 1064568384L), null),
            SanaLiteRtBuild("Google Tensor G5", "TENSOR_G5", setOf("TENSOR G5"), listOf(1143508288L, 1046307104L, 1046307104L, 1047287232L), null,
                chunkRev = SANA_G5_REV, minSdk = 37)
        ), 3069L + 2764800L + 1200L + 1024L + 960960L + 960960L)
    )

    private fun sanaLiteRtModels(): List<LLMModel> {
        val soc = socForMatching()
        return sanaLiteRtShapes.flatMap { shape ->
            shape.builds.filter { build ->
                Build.VERSION.SDK_INT >= build.minSdk && build.socs.any { soc == it || soc.startsWith(it) }
            }.map { build -> sanaLiteRtModel(shape, build) }
        }
    }

    private fun sanaLiteRtModel(shape: SanaLiteRtShape, build: SanaLiteRtBuild): LLMModel {
        val base = shape.folder
        val chunks = build.chunkRev?.let { "https://huggingface.co/timmyboy26/SANA-Video-LiteRT-NPU/resolve/$it/2b/${base.substringAfterLast('/')}" } ?: base
        val npuBytes = build.chunkSizes.sum()
        val vae = when {
            build.vaeSize == null -> "$SANA_LITERT_SHAPE/source/vae_tile.tflite"
            build.windowedVae -> "$base/${build.folder}/vae_window.tflite"
            else -> "$base/${build.folder}/vae.tflite"
        }
        return LLMModel(
            name = "SANA-Video 2B${shape.label} (NPU ${build.chips})",
            description = "NVIDIA SANA-Video 2B text-to-video with the transformer compiled for the ${build.chips} NPU. " +
                "832x480, ${shape.clip} per clip. Bundles the NPU transformer (${"%.1f".format(npuBytes / 1e9)} GB), " +
                "the VAE decoder (1.1 GB) and SANA's Gemma-2 2B text encoder (2.8 GB).",
            url = "$chunks/${build.folder}/chunk0.tflite",
            category = "video_generation",
            sizeBytes = npuBytes + (build.vaeSize ?: SANA_TILE_VAE_SIZE) + SANA_TEXT_ENCODER_SIZE + shape.pipelineSize,
            source = "NVIDIA (LiteRT build by LLM Hub)",
            supportsVision = false,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 8, recommendedRamGB = 12),
            contextWindowSize = 0,
            modelFormat = "sana_litert",
            additionalFiles = (1 until build.chunkSizes.size).map { "$chunks/${build.folder}/chunk$it.tflite" } + listOf(
                vae,
                "$base/pipeline/pipeline.json",
                "$base/pipeline/neg_caption.raw",
                "$base/pipeline/neg_mask.raw",
                "$base/pipeline/vae_norm.raw",
                "$base/inputs/shared/cos.raw",
                "$base/inputs/shared/sin.raw",
                "$SANA_LITERT_REPO/text_encoder/sana-gemma2-2b-q8_0.gguf"
            )
        )
    }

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
        val soc = socForMatching()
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

    /** Parakeet Ultra's NPU build for this device's chip. */
    private fun parakeetUltraNpuModels(): List<LLMModel> {
        val tag = DeviceInfo.getEmbeddingGemma2NpuTag() ?: return emptyList()
        val build = ParakeetUltraModel.npuBuilds.firstOrNull { it.tag == tag } ?: return emptyList()
        return listOf(
            LLMModel(
                name = build.name,
                description = "Parakeet Ultra by Moondream compiled for the ${build.chip} NPU: NVIDIA's Parakeet TDT 0.6B v3 " +
                    "post-trained for higher accuracy, 25 European languages with automatic language detection, fastest on " +
                    "this chip. ~2.5 GB download.",
                url = ParakeetUltraModel.urls(build.name).first(),
                category = "asr",
                sizeBytes = ParakeetUltraModel.totalBytes(build.name),
                source = "Moondream / NVIDIA · CC-BY-4.0 (LiteRT Community)",
                supportsVision = false,
                supportsAudio = true,
                supportsGpu = false,
                requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
                contextWindowSize = 0,
                modelFormat = "onnx",
                additionalFiles = ParakeetUltraModel.urls(build.name).drop(1)
            )
        )
    }

    /** Gemma-3 1B files (Google's, mirrored because litert-community/Gemma3-1B-IT is gated). */
    private const val GEMMA3_1B_REPO =
        "https://huggingface.co/timmyboy26/Gemma3-1B-IT/resolve/21425ee2427135f222bc35ccad91cfff3222211f"

    /** Google's Gemma-3 1B builds compiled for one chip's NPU: NPU tag, file, chip name, size. */
    private val gemma3NpuBuilds = listOf(
        listOf("Qualcomm_SM8550", "Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm", "Snapdragon 8 Gen 2", "690143232"),
        listOf("Qualcomm_SM8650", "Gemma3-1B-IT_q4_ekv1280_sm8650.litertlm", "Snapdragon 8 Gen 3", "690094080"),
        listOf("Qualcomm_SM8750", "Gemma3-1B-IT_q4_ekv1280_sm8750.litertlm", "Snapdragon 8 Elite", "689291264"),
        listOf("Qualcomm_SM8850", "Gemma3-1B-IT_q4_ekv1280_sm8850.litertlm", "Snapdragon 8 Elite Gen 5", "693747712"),
        listOf("MediaTek_MT6989", "Gemma3-1B-IT_q4_ekv1280_mt6989.litertlm", "MediaTek Dimensity 9300", "1032830976"),
        listOf("MediaTek_MT6991", "Gemma3-1B-IT_q4_ekv1280_mt6991.litertlm", "MediaTek Dimensity 9400", "1033814016"),
        listOf("MediaTek_MT6993", "Gemma3-1B-IT_q4_ekv1280_mt6993.litertlm", "MediaTek Dimensity 9500", "1020411904"),
        listOf("Google_Tensor_G5", "Gemma3-1B-IT_q8_ekv1280_Google_Tensor_G5.litertlm", "Google Tensor G5", "2018723808"),
        listOf("Google_Tensor_G6", "Gemma3-1B-IT_q8_ekv1280_Google_Tensor_G6.litertlm", "Google Tensor G6", "2026063840"),
    )

    /** Every Gemma-3 1B NPU entry, whatever this device's chip (tests use it). */
    internal fun allGemma3NpuModels(): List<LLMModel> = gemma3NpuBuilds.map { (tag, file, chip, size) ->
        LLMModel(
            name = "Gemma-3 1B (NPU $chip)",
            description = "Google Gemma-3 1B compiled by Google for the $chip NPU, so replies run on the phone's AI chip. " +
                "1.2k context. Ready to download from HuggingFace (${"%.2f".format(size.toLong() / 1e9)}GB)",
            url = "$GEMMA3_1B_REPO/$file?download=true",
            category = "text",
            sizeBytes = size.toLong(),
            source = "Google via LiteRT Community",
            supportsVision = false,
            supportsGpu = false,
            supportsMtp = false,
            requirements = ModelRequirements(minRamGB = 3, recommendedRamGB = 4),
            contextWindowSize = 1280,
            modelFormat = "litertlm"
        ).also { require(tag.isNotEmpty()) }
    }

    /** The Gemma-3 1B NPU build for this device's chip. */
    private fun gemma3NpuModels(): List<LLMModel> {
        val soc = getDeviceSocTagForGemma3()
        return if (soc == null) emptyList() else allGemma3NpuModels().filter { model ->
            gemma3NpuBuilds.any { it[0] == soc && model.url.contains("/${it[1]}") }
        }
    }

    /** As [DeviceInfo.getEmbeddingGemma2NpuTag], plus Dimensity 9300, which only Gemma-3 1B has a build for. */
    private fun getDeviceSocTagForGemma3(): String? = DeviceInfo.getEmbeddingGemma2NpuTag()
        ?: socForMatching().uppercase().replace(Regex("[^A-Z0-9]"), "").takeIf { it.startsWith("MT6989") }?.let { "MediaTek_MT6989" }

    /** Google's Gemma 4 E2B builds compiled for a phone NPU (the repo's Dragonwing and Intel builds are not for phones). */
    private const val GEMMA4_E2B_NPU_REPO =
        "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/2e12bfd869b2962984f97a1f2a26807316d534cc"
    private val gemma4E2bNpuBuilds = listOf(
        Triple("Google_Tensor_G5", "Google Tensor G5", 3206299658L),
        Triple("Google_Tensor_G6", "Google Tensor G6", 3453960202L),
    )

    /** Every Gemma 4 E2B NPU entry, whatever this device's chip (tests use it). */
    internal fun allGemma4E2bNpuModels(): List<LLMModel> = gemma4E2bNpuBuilds.map { (tag, chip, size) ->
        LLMModel(
            name = "Gemma-4 E2B (NPU $chip)",
            description = "Google Gemma-4 E2B (text, vision, audio) compiled by Google for the $chip NPU, " +
                "so replies run on the phone's AI chip. 32k context. Ready to download from HuggingFace (${"%.2f".format(size / 1e9)}GB)",
            url = "$GEMMA4_E2B_NPU_REPO/gemma-4-E2B-it_$tag.litertlm?download=true",
            category = "multimodal",
            sizeBytes = size,
            source = "Google (LiteRT LM)",
            supportsVision = true,
            supportsAudio = true,
            supportsGpu = false,
            requirements = ModelRequirements(minRamGB = 4, recommendedRamGB = 8),
            contextWindowSize = 32768,
            modelFormat = "litertlm"
        )
    }

    /** The Gemma 4 E2B NPU build for this device's chip. */
    private fun gemma4NpuModels(): List<LLMModel> {
        val tag = DeviceInfo.getEmbeddingGemma2NpuTag() ?: return emptyList()
        return allGemma4E2bNpuModels().filter { it.url.contains("_$tag.litertlm") }
    }

    /** A Gemma 4 build compiled for one chip's NPU: it runs only on the NPU, so the app picks no other backend. */
    fun isGemma4NpuModel(model: LLMModel?): Boolean =
        model?.modelFormat == "litertlm" && model.url.contains("gemma-4-E2B-it_Google_Tensor_")

    /**
     * Default of the per-model MTP switch: off for every model. The user turns it on in the model sheet; it applies only
     * to .litertlm files that carry an MTP drafter.
     */
    @Suppress("UNUSED_PARAMETER")
    fun defaultMtpEnabled(model: LLMModel?): Boolean = false

    /** A chat model compiled for one chip's NPU (Gemma 4 E2B or Gemma-3 1B): it runs only there. */
    fun isLiteRtLmNpuChatModel(model: LLMModel?): Boolean =
        isGemma4NpuModel(model) || (model?.modelFormat == "litertlm" && gemma3NpuBuilds.any { model.url.contains("/${it[1]}") })

    /** The Parakeet NPU build for this device's chip, when one works on it. */
    private fun parakeetNpuModels(): List<LLMModel> {
        val build = AsrModels.parakeetNpuBuild(socForMatching()) ?: return emptyList()
        return listOf(
            LLMModel(
                name = build.name,
                description = "NVIDIA Parakeet TDT 0.6B v3 compiled for the ${build.chip} NPU with LiteRT. " +
                    "Speech recognition for 25 European languages with automatic language detection. " +
                    "Full-precision weights, so the download is larger than the LiteRT-LM build. ~1.3 GB download.",
                url = build.url,
                category = "asr",
                sizeBytes = build.sizeBytes,
                source = "NVIDIA · CC-BY-4.0 (LiteRT Community)",
                supportsVision = false,
                supportsAudio = true,
                supportsGpu = false,
                requirements = ModelRequirements(minRamGB = 6, recommendedRamGB = 8),
                contextWindowSize = 0,
                modelFormat = AsrModels.PARAKEET_NPU_FORMAT
            )
        )
    }

    private const val EMBEDDING_GEMMA_2_REPO =
        "https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/resolve/24d962e906c7d332c6428e71c9676855024569e2"
    private const val EMBEDDING_GEMMA_2_440_REPO =
        "https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm/resolve/e301f74d5551b0c2641bd5cb4652a76239d5c5f8"
    private const val EMBEDDING_GEMMA_2_270_REPO =
        "https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/resolve/9be6e8b90982095dc05c2bd162e4b954ee4dbac7"

    private data class EmbeddingGemma2NpuVariant(
        val tag: String,
        val chipName: String,
        val size740: Long,
        val size440: Long,
        val size270: Long,
    )

    private val embeddingGemma2NpuVariants = listOf(
        EmbeddingGemma2NpuVariant("Google_Tensor_G5", "Google Tensor G5", 657656500L, 559418036L, 166007264L),
        EmbeddingGemma2NpuVariant("Google_Tensor_G6", "Google Tensor G6", 615713460L, 513166004L, 199532256L),
        EmbeddingGemma2NpuVariant("MediaTek_MT6991", "MediaTek Dimensity 9400", 895008768L, 798097408L, 416350208L),
        EmbeddingGemma2NpuVariant("MediaTek_MT6993", "MediaTek Dimensity 9500", 864681984L, 767770624L, 385925120L),
        EmbeddingGemma2NpuVariant("Qualcomm_QCS8275", "Qualcomm QCS8275", 562888704L, 465977344L, 208011264L),
        EmbeddingGemma2NpuVariant("Qualcomm_SM8550", "Snapdragon 8 Gen 2", 562905088L, 465993728L, 207896576L),
        EmbeddingGemma2NpuVariant("Qualcomm_SM8650", "Snapdragon 8 Gen 3", 562659328L, 465747968L, 207798272L),
        EmbeddingGemma2NpuVariant("Qualcomm_SM8750", "Snapdragon 8 Elite", 543522816L, 446611456L, 187596800L),
        EmbeddingGemma2NpuVariant("Qualcomm_SM8850", "Snapdragon 8 Elite Gen 5", 559448064L, 462536704L, 202293248L),
    )

    private fun embeddingGemma2Model(
        name: String,
        description: String,
        url: String,
        sizeBytes: Long,
        supportsVision: Boolean,
        supportsAudio: Boolean,
        supportsGpu: Boolean,
        minRamGB: Int,
    ) = LLMModel(
        name = name,
        description = description,
        url = url,
        category = "embedding",
        sizeBytes = sizeBytes,
        source = "Google via LiteRT Community",
        supportsVision = supportsVision,
        supportsAudio = supportsAudio,
        supportsGpu = supportsGpu,
        requirements = ModelRequirements(minRamGB = minRamGB, recommendedRamGB = minRamGB + 1),
        contextWindowSize = 8192,
        modelFormat = "litertlm"
    )

    val embeddingGemma2Models: List<LLMModel> = buildList {
        add(
            embeddingGemma2Model(
                name = "EmbeddingGemma 2 740M",
                description = "Google EmbeddingGemma 2 multimodal embedding model (LiteRT-LM). Maps text, images and audio into one 768-dimensional space, so memory can store and search recorded or uploaded audio and images alongside text. Runs on CPU/GPU on any device. (485 MB)",
                url = "$EMBEDDING_GEMMA_2_REPO/embeddinggemma-2-740m.litertlm?download=true",
                sizeBytes = 484622336L,
                supportsVision = true,
                supportsAudio = true,
                supportsGpu = true,
                minRamGB = 3,
            )
        )
        add(
            embeddingGemma2Model(
                name = "EmbeddingGemma 2 440M",
                description = "Smaller EmbeddingGemma 2 model for text and images (LiteRT-LM). Maps text and images into one 768-dimensional space. It has no audio encoder. Runs on CPU/GPU on any device. (388 MB)",
                url = "$EMBEDDING_GEMMA_2_440_REPO/embeddinggemma-2-text-vision-440m.litertlm?download=true",
                sizeBytes = 387710976L,
                supportsVision = true,
                supportsAudio = false,
                supportsGpu = true,
                minRamGB = 2,
            )
        )
        add(
            embeddingGemma2Model(
                name = "EmbeddingGemma 2 270M",
                description = "Smallest EmbeddingGemma 2 model (LiteRT-LM). Text only, in a 768-dimensional space, for memory and text search. It does not embed images or audio. Runs on CPU/GPU on any device. (165 MB)",
                url = "$EMBEDDING_GEMMA_2_270_REPO/embeddinggemma-2-text-270m.litertlm?download=true",
                sizeBytes = 164626432L,
                supportsVision = false,
                supportsAudio = false,
                supportsGpu = true,
                minRamGB = 2,
            )
        )
        val deviceTag = DeviceInfo.getEmbeddingGemma2NpuTag()
        val variant = embeddingGemma2NpuVariants.firstOrNull { it.tag == deviceTag } ?: return@buildList
        val tag = variant.tag
        val chipName = variant.chipName
        add(
            embeddingGemma2Model(
                name = "EmbeddingGemma 2 740M (NPU - $chipName)",
                description = "EmbeddingGemma 2 multimodal embedding model compiled for the $chipName NPU. Same text, image and audio memory support as the standard build with lower latency and power use. Only works on $chipName devices. (${variant.size740 / (1024 * 1024)} MB)",
                url = "$EMBEDDING_GEMMA_2_REPO/embeddinggemma-2-740m_$tag.litertlm?download=true",
                sizeBytes = variant.size740,
                supportsVision = true,
                supportsAudio = true,
                supportsGpu = false,
                minRamGB = 3,
            )
        )
        add(
            embeddingGemma2Model(
                name = "EmbeddingGemma 2 440M (NPU - $chipName)",
                description = "EmbeddingGemma 2 text and vision model compiled for the $chipName NPU. No audio encoder. Only works on $chipName devices. (${variant.size440 / (1024 * 1024)} MB)",
                url = "$EMBEDDING_GEMMA_2_440_REPO/embeddinggemma-2-text-vision-440m_$tag.litertlm?download=true",
                sizeBytes = variant.size440,
                supportsVision = true,
                supportsAudio = false,
                supportsGpu = false,
                minRamGB = 2,
            )
        )
        add(
            embeddingGemma2Model(
                name = "EmbeddingGemma 2 270M (NPU - $chipName)",
                description = "EmbeddingGemma 2 text-only model compiled for the $chipName NPU. It does not embed images or audio. Only works on $chipName devices. (${variant.size270 / (1024 * 1024)} MB)",
                url = "$EMBEDDING_GEMMA_2_270_REPO/embeddinggemma-2-text-270m_$tag.litertlm?download=true",
                sizeBytes = variant.size270,
                supportsVision = false,
                supportsAudio = false,
                supportsGpu = false,
                minRamGB = 2,
            )
        )
    }

    /** True for the chip-specific (NPU-compiled) EmbeddingGemma 2 builds. */
    fun isEmbeddingGemma2NpuModel(model: LLMModel): Boolean =
        model.modelFormat == "litertlm" && (
            model.url.contains("embeddinggemma-2-740m_") ||
                model.url.contains("embeddinggemma-2-text-vision-440m_") ||
                model.url.contains("embeddinggemma-2-text-270m_")
            )

    val models: List<LLMModel> = (baseModels + embeddingGemma2Models + upscalerModels + inpaintingModels + ttsModels + musicGenerationModels + videoGenerationModels + sdLiteRtNpuModels() + parakeetNpuModels() + parakeetUltraNpuModels() + gemma4NpuModels() + gemma3NpuModels() + (if (DeviceInfo.getChipsetSuffix() in setOf("8gen3", "8gen4", "8gen5", "8gen6")) sdxlModels else emptyList()))
        // QNN image models and upscalers need a Hexagon NPU: MediaTek, Exynos and Tensor phones would download a
        // Snapdragon package that cannot run.
        .filter { DeviceInfo.isSnapdragon() || it.modelFormat !in setOf("qnn_npu", "upscaler_bin") }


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

    /**
     * Current Status and Next Steps
     */
    fun getStatusMessage(): String {
        return """
        🎯 ON-DEVICE AI MODELS FOR ANDROID

        📱 READY FOR DIRECT DOWNLOAD:

        ✅ MULTIMODAL MODELS (Text + Vision + Audio):

        🔹 GEMMA-3N SERIES (Google):
        • Gemma-3n E2B (Vision+Audio+Text, 4k context) - 3.41GB
        • Gemma-3n E4B (Vision+Audio+Text, 4k context) - 4.58GB

        🔹 MINSTRAL-3 SERIES (MistralAI - Multimodal GGUF):
        • Ministral-3 3B Instruct (Vision enabled, 32k context)
        • Ministral-3 3B Reasoning (Thinking + Vision, 32k context)
        * Note: Vision support modules are now downloaded automatically with these models.

        ✅ TEXT MODELS:

        🔹 LFM-2.5 SERIES (LiquidAI - GGUF):
        • LFM-2.5 1.2B Instruct (128k context)
        • LFM-2.5 1.2B Thinking (128k context, Optimized for reasoning)

        🔹 GEMMA-3 SERIES (Google):
        • Gemma-3 1B (INT4/INT8, 2k-4k context)

        � LLAMA-3.2 SERIES (Meta):
        • Llama-3.2 1B/3B (INT8, 4k context)

        � PHI-4 SERIES (Microsoft):
        • Phi-4 Mini (INT8, 4k context)

        � DOWNLOAD STATUS: Your app is ready for global model downloads via Nexa SDK integration!
        """.trimIndent()
    }
}
