package com.llmhub.llmhub.data

import android.content.Context
import java.io.File

/** The NPU chips every Parakeet-family LiteRT model is compiled for: SoC tag (as [DeviceInfo.getNpuTagWithGen6]) to chip. */
val PARAKEET_NPU_CHIPS = linkedMapOf(
    "Qualcomm_SM8550" to "Snapdragon 8 Gen 2",
    "Qualcomm_SM8650" to "Snapdragon 8 Gen 3",
    "Qualcomm_SM8750" to "Snapdragon 8 Elite",
    "Qualcomm_SM8850" to "Snapdragon 8 Elite Gen 5",
    "Qualcomm_SM8950" to "Snapdragon 8 Elite Gen 6",
    "Qualcomm_SM8975" to "Snapdragon 8 Elite Extreme Gen 6",
    "MediaTek_MT6991" to "MediaTek Dimensity 9400",
    "MediaTek_MT6993" to "MediaTek Dimensity 9500",
    "Google_Tensor_G5" to "Google Tensor G5",
    "Google_Tensor_G6" to "Google Tensor G6",
)

/**
 * A NVIDIA Parakeet TDT 0.6B v3 derivative as plain LiteRT graphs (hf-to-litertlm's parakeet-ultra graphs): log-mel
 * front end, encoder, TDT decoder, tokenizer, run by ParakeetUltraEngine. Three kinds of download: the int8 encoders for
 * the CPU (10 s and 30 s: each holds the whole encoder, the 10 s one only saves the work of padding short audio), the
 * 30 s float16 encoder for the GPU, and the float16 encoders compiled for one chip's NPU
 * (android/tools/parakeet_npu/compile_npu.py).
 *
 * [label] names the catalog entries ("$label (LiteRT)", "$label GPU (LiteRT)", "$label (NPU <chip>)"); [prefix] starts
 * every graph file name. [npuSizes]: SoC tag to the sizes of its 10 s and 30 s encoders. [npuBases]: SoC tag to its
 * own pinned commit, for chips added after [npuBase] was pinned, so earlier chips' pins never change. [gpuEncoder] and
 * [gpuBase]: the GPU encoder's file name and where it comes from, when it is not [base]'s own file (a fixed rebuild gets a
 * new name, so a phone holding the old file downloads it fresh instead of resuming onto the old bytes).
 */
open class ParakeetLiteRtFamily(
    val label: String,
    private val prefix: String,
    private val base: String,
    private val npuBase: String,
    cpu30: Long, cpu10: Long, gpu30: Long, mel30: Long, mel10: Long, decoder: Long, tokenizer: Long,
    npuSizes: Map<String, Pair<Long, Long>>,
    private val npuBases: Map<String, String> = emptyMap(),
    private val gpuEncoder: String = "${prefix}_encoder_30s_f16.tflite",
    private val gpuBase: String = base,
) {
    val NAME = "$label (LiteRT)"
    val GPU_NAME = "$label GPU (LiteRT)"

    private val shared = linkedMapOf(
        "${prefix}_mel_30s.tflite" to mel30,
        "${prefix}_mel_10s.tflite" to mel10,
        "${prefix}_decoder_i8.tflite" to decoder,
        "tokenizer.json" to tokenizer,
    )

    /** File to size; the first is the catalog entry's main file. */
    private val cpuFiles = linkedMapOf(
        "${prefix}_encoder_30s_i8.tflite" to cpu30,
        "${prefix}_encoder_10s_i8.tflite" to cpu10,
    ).apply { putAll(shared) }
    /** Only the 30 s float16 encoder: two of them do not fit in a 12 GB tablet's memory on the GPU. */
    private val gpuFiles = linkedMapOf(
        gpuEncoder to gpu30,
    ).apply { putAll(shared) }

    /** One chip's NPU build: the SoC tag in its file names, the chip, sizes. */
    inner class NpuBuild(val tag: String, val chip: String, val size10: Long, val size30: Long) {
        val name get() = "$label (NPU $chip)"
        fun encoder(seconds: Int) = "${prefix}_encoder_${seconds}s_f16_$tag.tflite"
        val base get() = npuBases[tag] ?: npuBase
    }

    val npuBuilds = npuSizes.map { (tag, sizes) -> NpuBuild(tag, PARAKEET_NPU_CHIPS.getValue(tag), sizes.first, sizes.second) }

    fun npuBuild(name: String?): NpuBuild? = npuBuilds.firstOrNull { it.name == name }

    fun isModel(name: String?) = name == NAME || name == GPU_NAME || npuBuild(name) != null
    fun isGpu(name: String?) = name == GPU_NAME
    fun isNpu(name: String?) = npuBuild(name) != null

    /** Local file name to download URL, the catalog entry's main file first. */
    private fun sources(name: String?): Map<String, String> {
        val npu = npuBuild(name)
        val encoders = when {
            npu != null -> listOf(30, 10).associate { npu.encoder(it) to "${npu.base}/${npu.encoder(it)}" }
            isGpu(name) -> mapOf(gpuEncoder to "$gpuBase/$gpuEncoder")
            else -> cpuFiles.keys.filter { "encoder" in it }.associateWith { "$base/$it" }
        }
        return encoders + shared.keys.associateWith { "$base/$it" }
    }

    fun files(name: String?): Map<String, Long> {
        val npu = npuBuild(name) ?: return if (isGpu(name)) gpuFiles else cpuFiles
        return linkedMapOf(npu.encoder(30) to npu.size30, npu.encoder(10) to npu.size10).apply { putAll(shared) }
    }

    /** Window lengths with their own encoder, shortest first. */
    fun encoderSeconds(name: String?): List<Int> = if (isGpu(name)) listOf(30) else listOf(10, 30)

    /** Encoder file for windows up to 10 s or 30 s. */
    fun encoder(name: String?, seconds: Int): String = npuBuild(name)?.encoder(seconds)
        ?: if (isGpu(name)) gpuEncoder else "${prefix}_encoder_${seconds}s_i8.tflite"

    fun mel(seconds: Int) = "${prefix}_mel_${seconds}s.tflite"
    val decoderFile get() = "${prefix}_decoder_i8.tflite"

    fun urls(name: String): List<String> = sources(name).values.toList()
    fun totalBytes(name: String): Long = files(name).values.sum()
}

/**
 * Parakeet Ultra (moondream's post-trained NVIDIA Parakeet TDT 0.6B v3, 25 European languages): litert-community's
 * graphs, and our NPU builds of its float16 encoders.
 */
object ParakeetUltraModel : ParakeetLiteRtFamily(
    label = "Parakeet Ultra 0.6B",
    prefix = "parakeet_ultra",
    base = "https://huggingface.co/litert-community/parakeet-ultra/resolve/36d0fe9b069a7f205b6f08d4d9639ba67481abea",
    npuBase = "https://huggingface.co/timmyboy26/parakeet-ultra-LiteRT-NPU/resolve/a126af8f248721f367644322e43f44492bcbe4ac",
    // The GPU encoder is our rebuild with the LayerNorm eps floor: litert-community's float16 encoder gives "tamb tamb"
    // on the Adreno 740/750 GPUs (8 Gen 2, 8 Gen 3) once a window is padded.
    cpu30 = 665458528L, cpu10 = 616306528L, gpu30 = ULTRA_GPU_SIZE, mel30 = 2896076L, mel10 = 1608068L,
    decoder = 17866768L, tokenizer = 1159960L,
    npuSizes = linkedMapOf(
        "Qualcomm_SM8550" to (1213415744L to 1246028096L),
        "Qualcomm_SM8650" to (1213374784L to 1246269760L),
        "Qualcomm_SM8750" to (1210507584L to 1246540096L),
        "Qualcomm_SM8850" to (1214112064L to 1243877696L),
        "Qualcomm_SM8950" to (1215260448L to 1250621216L),
        "Qualcomm_SM8975" to (1214248736L to 1252284192L),
        "MediaTek_MT6991" to (1184894796L to 1210382796L),
        "MediaTek_MT6993" to (1186607696L to 1211953168L),
        "Google_Tensor_G5" to (1187793184L to 1212718176L),
        "Google_Tensor_G6" to (1193532384L to 1213787936L),
    ),
    npuBases = gen6Bases("https://huggingface.co/timmyboy26/parakeet-ultra-LiteRT-NPU/resolve/e297ccf356a98f7ef119763840bd001fe297f268"),
    gpuEncoder = "parakeet_ultra_encoder_30s_f16_lnfix.tflite",
    gpuBase = "https://huggingface.co/timmyboy26/parakeet-ultra-LiteRT-NPU/resolve/6ada7fa809645af7099048365fceb92310407664",
)

private const val ULTRA_GPU_SIZE = 1243832880L

/**
 * Conway Research's Underdog Bark 3.0 models: English speech recognition, NVIDIA Parakeet TDT 0.6B v3 post-trained
 * (through moondream's parakeet-ultra). Our LiteRT builds, made with hf-to-litertlm's parakeet-ultra / Phonon-2
 * pipeline from the weights the author's bark_loader.py unpacks (Bark 3.0, Plus) or the bf16 safetensors (Pro), one
 * repository per model holding the CPU, GPU and NPU files. [summary] starts every catalog description.
 */
class BarkModel(
    label: String, prefix: String, repo: String, val summary: String,
    cpu30: Long, cpu10: Long, gpu30: Long, decoder: Long, npuSizes: Map<String, Pair<Long, Long>>,
    npuBases: Map<String, String> = emptyMap(),
) : ParakeetLiteRtFamily(label, prefix, repo, repo, cpu30, cpu10, gpu30, mel30 = 2896076L, mel10 = 1608068L, decoder, tokenizer = 1159960L, npuSizes, npuBases)

/** The 8 Elite Gen 6 chips' NPU builds (QAIRT 2.52) live at [base], the commit that added them. */
private fun gen6Bases(base: String) = mapOf("Qualcomm_SM8950" to base, "Qualcomm_SM8975" to base)

/** NPU encoder sizes, the same for all three Bark models (one graph, different weights). */
private val BARK_NPU_SIZES = linkedMapOf(
    "Qualcomm_SM8550" to (1213415744L to 1246028096L),
    "Qualcomm_SM8650" to (1213374784L to 1246269760L),
    "Qualcomm_SM8750" to (1213395264L to 1246540096L),
    "Qualcomm_SM8850" to (1214112064L to 1243877696L),
    "Qualcomm_SM8950" to (1215260448L to 1250621216L),
    "Qualcomm_SM8975" to (1214248736L to 1252288288L),
    "MediaTek_MT6991" to (1184894796L to 1210382796L),
    "MediaTek_MT6993" to (1186607684L to 1211953156L),
    "Google_Tensor_G5" to (1187793184L to 1212718176L),
    "Google_Tensor_G6" to (1193532384L to 1213787936L),
)

object BarkModels {
    val all: List<BarkModel> = listOf(
        BarkModel(
            label = "Bark 3.0 0.6B", prefix = "bark_3_0",
            repo = "https://huggingface.co/timmyboy26/Underdog-Bark-3.0-LiteRT/resolve/a19fb6b6fd3c0a8e43b62e2ca4d8d361f9959d32",
            summary = "Underdog Bark 3.0 by Conway Research: NVIDIA's Parakeet TDT 0.6B v3 post-trained for English, 4.94% average word error on the Open ASR Leaderboard's English sets.",
            cpu30 = 665458528L, cpu10 = 616306528L, gpu30 = 1243832880L, decoder = 17866768L, npuSizes = BARK_NPU_SIZES,
            npuBases = gen6Bases("https://huggingface.co/timmyboy26/Underdog-Bark-3.0-LiteRT/resolve/1c68d0ca28d70a07a2245ffc133241d8723dc9a9"),
        ),
        BarkModel(
            label = "Bark 3.0 Plus 0.6B", prefix = "bark_3_0_plus",
            repo = "https://huggingface.co/timmyboy26/Underdog-Bark-3.0-Plus-LiteRT/resolve/d9c5ed5d0c39d34780832fc68c8718b9ad2fdfb4",
            summary = "Underdog Bark 3.0 Plus by Conway Research: NVIDIA's Parakeet TDT 0.6B v3 post-trained for English, 4.76% average word error on the Open ASR Leaderboard's English sets.",
            cpu30 = 665458528L, cpu10 = 616306528L, gpu30 = 1243832880L, decoder = 17866768L, npuSizes = BARK_NPU_SIZES,
            npuBases = gen6Bases("https://huggingface.co/timmyboy26/Underdog-Bark-3.0-Plus-LiteRT/resolve/7828d41ee1e5cbb5381d6658a00f38d3f94496e0"),
        ),
        BarkModel(
            label = "Bark 3.0 Pro 0.6B", prefix = "bark_3_0_pro",
            repo = "https://huggingface.co/timmyboy26/Underdog-Bark-3.0-Pro-LiteRT/resolve/99550bcc92e4d38addd9e588441794db1e80cc34",
            summary = "Underdog Bark 3.0 Pro by Conway Research: NVIDIA's Parakeet TDT 0.6B v3 post-trained for English, the most accurate of the Bark models with 4.29% average word error on the Open ASR Leaderboard's English sets.",
            cpu30 = 665458528L, cpu10 = 616306528L, gpu30 = 1243832880L, decoder = 17866768L, npuSizes = BARK_NPU_SIZES,
            npuBases = gen6Bases("https://huggingface.co/timmyboy26/Underdog-Bark-3.0-Pro-LiteRT/resolve/3ab8d2adea8b63b3460bd286a8a56692190a0ea2"),
        ),
    )
}

/** Every Parakeet-family LiteRT model: Parakeet Ultra and the Bark 3.0 models. */
object ParakeetLiteRtFamilies {
    val all: List<ParakeetLiteRtFamily> get() = listOf(ParakeetUltraModel) + BarkModels.all

    fun of(name: String?): ParakeetLiteRtFamily? = all.firstOrNull { it.isModel(name) }
    fun isModel(name: String?) = of(name) != null
}

/**
 * Multi-file models downloaded file by file (the "onnx" multi-file path) whose every file has a pinned size (Parakeet
 * Ultra, Bark 3.0). A bundle counts as downloaded only when every file has exactly its size.
 */
object PinnedBundles {
    fun isPinned(name: String?) = ParakeetLiteRtFamilies.isModel(name)

    /** Local file name to size. */
    fun localFiles(name: String?): Map<String, Long> = ParakeetLiteRtFamilies.of(name)?.files(name) ?: emptyMap()

    /** models/<sanitized name>, where the downloader puts multi-file models. */
    fun directory(context: Context, name: String): File =
        File(File(context.filesDir, "models"), name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), ""))

    fun isComplete(context: Context, name: String?): Boolean {
        if (name == null || !isPinned(name)) return false
        val dir = directory(context, name)
        return localFiles(name).all { (file, size) -> File(dir, file).let { it.isFile && it.length() == size } }
    }
}
