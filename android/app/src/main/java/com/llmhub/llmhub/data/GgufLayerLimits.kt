package com.llmhub.llmhub.data

import android.content.Context
import java.io.File

/** Reads GGUF metadata only; model tensors are never loaded. Layer limits include the output layer. */
object GgufLayerLimits {
    const val UNKNOWN = 999

    /**
     * The most of a GGUF model's file (with its projector) whose layers may go on the Snapdragon NPU (ggml-hexagon) in
     * a normal load: past it the NPU runs out of address space mapping the buffers and the app aborts (4.8.0 crashes in
     * ggml_hexagon_session::mmap_buffers). Measured on a Tab S9+ (8 Gen 2), no cap: Granite 4.0 H-Tiny ran with 2687
     * MiB on the NPU and aborted at 2871, Granite 4.2 8B ran at 2588 and aborted at 3123, Ministral-3 8B with its
     * projector ran at 2518 and aborted at 2924; this budget keeps each below what ran.
     */
    const val NPU_MAP_BUDGET_BYTES = 2_750_000_000L

    /**
     * Layers of [layers] that fit the NPU's budget for a model of [modelBytes] plus [projectorBytes]: all of them up
     * to the budget, else the same share of the layers as the budget is of the total, rounded down. Not for flash streaming,
     * which loads no layers.
     */
    fun npuLayerCap(layers: Int, modelBytes: Long, projectorBytes: Long, budget: Long = npuMapBudgetBytes()): Int {
        val total = modelBytes + projectorBytes
        if (layers <= 0 || layers == UNKNOWN || total <= budget) return layers
        return (layers.toLong() * budget / total).toInt().coerceIn(0, layers)
    }

    /**
     * This phone's NPU budget: none for the chips in [NPU_UNCAPPED_SOCS], the per-chip value in [NPU_MAP_BUDGET_BY_SOC],
     * else the 8 Gen 2's measured [NPU_MAP_BUDGET_BYTES].
     */
    fun npuMapBudgetBytes(): Long {
        val soc = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
            android.os.Build.SOC_MODEL.uppercase()
        } else ""
        if (soc in NPU_UNCAPPED_SOCS) return Long.MAX_VALUE
        return NPU_MAP_BUDGET_BY_SOC[soc] ?: NPU_MAP_BUDGET_BYTES
    }

    // Measured with no cap, loading Granite 4.2 8B Q4_0 at growing layer counts: 8 Elite (S25), 8 Elite Gen 5
    // (S26 Ultra) and 8 Elite Extreme Gen 6 (SM8975 board) mapped every layer (4619 MiB); 8 Gen 3 (S24 Ultra) answered
    // at 3.4 GB and failed fastrpc_mmap at 3.8 GB. 8 Gen 5, 8 Elite Gen 6 and 6 Gen 4 are uncapped on the owner's call.
    private val NPU_UNCAPPED_SOCS = setOf("SM8750", "SM8750P", "SM8845", "SM8850", "SM8850P", "SM8950", "SM8975", "SM6650", "SM6650P")
    // 8s Gen 3 (razr plus 2024): answered at 3.4 GB, failed fastrpc_mmap with every layer (4.6 GB).
    private val NPU_MAP_BUDGET_BY_SOC = mapOf(
        "SM8650" to 3_400_000_000L, "SM8650P" to 3_400_000_000L,
        "SM8635" to 3_400_000_000L, "SM8635P" to 3_400_000_000L,
        // 7s Gen 3 / 7s Gen 4 (Nothing Phone (4a), Gemma-3 4B Q4_0): loaded at 1.6 GB (2091 MiB mapped, Gemma's large
        // vocabulary maps more than its share), failed fastrpc_mmap at 2.0 GB.
        "SM7635" to 1_600_000_000L, "SM7635P" to 1_600_000_000L,
        // Untested, set on the owner's call: 8s Gen 4 like 8s Gen 3, 7+ Gen 3 / 7 Gen 3 / 7 Gen 4 like 7s Gen 3.
        "SM8735" to 3_400_000_000L, "SM8735P" to 3_400_000_000L,
        "SM7675" to 1_600_000_000L, "SM7675P" to 1_600_000_000L,
        "SM7550" to 1_600_000_000L, "SM7550P" to 1_600_000_000L,
        "SM7750" to 1_600_000_000L, "SM7750P" to 1_600_000_000L
    )

    /** [npuLayerCap] for [model]'s files on this device ([withProjector]: its projector loads too). */
    fun npuLayerCap(context: Context, model: LLMModel, layers: Int, withProjector: Boolean): Int {
        val file = modelFile(context, model) ?: return layers
        val projector = if (withProjector) {
            com.llmhub.llmhub.inference.findGgufProjectorFile(context, file.parentFile ?: file, file, model)
        } else null
        return npuLayerCap(layers, file.length(), projector?.length() ?: 0L)
    }

    fun forModel(context: Context, model: LLMModel): Int? {
        val file = modelFile(context, model) ?: return null
        return cached(context, file, "layers") { readLimit(file, "block_count", 1)?.plus(loopedLayers(file)) }
    }

    /**
     * The layer count already read for this model's file, without touching the file's contents (the cache is keyed by
     * path, size and modification time). Lets a model sheet show the slider's real range on its first frame.
     */
    fun cachedForModel(context: Context, model: LLMModel): Int? {
        val file = modelFile(context, model) ?: return null
        return lookup(context, cacheKey(file, "layers"))?.takeIf { it != NONE }
    }

    /** What a model sheet shows from the file: layer count, context length, MoE, experts the NPU cannot stream. */
    data class FileFacts(val layers: Int?, val context: Int?, val moe: Boolean, val npuCannotStreamExperts: Boolean)

    /**
     * [FileFacts] from the cache only, or null when any of them has not been read yet. A non-GGUF model has none.
     * Lets a model sheet apply a newly picked model's values in the same frame, with no switch sliding into place.
     */
    fun cachedFacts(context: Context, model: LLMModel): FileFacts? {
        if (model.modelFormat != "gguf") return FileFacts(null, null, false, false)
        val file = modelFile(context, model) ?: return FileFacts(null, null, false, false)
        fun get(what: String): Int? = lookup(context, cacheKey(file, what))
        val layers = get("layers") ?: return null
        val ctx = get("context") ?: return null
        val experts = get("experts") ?: return null
        val npu = get("npu_experts") ?: return null
        return FileFacts(layers.takeIf { it != NONE }, ctx.takeIf { it != NONE }, experts != NONE && experts > 1, npu == 1)
    }

    /** A cached per-file value for other readers of a model file (the LiteRT-LM MTP drafter check). */
    fun cachedFileValue(context: Context, file: File, what: String, read: () -> Int?): Int? = cached(context, file, what, read)

    /** [cachedFileValue] from the cache only: null when not read yet, [NONE] when the read found nothing. */
    fun peekFileValue(context: Context, file: File, what: String): Int? = lookup(context, cacheKey(file, what))

    // Header values per file, in memory and in preferences so a reopened sheet or a restarted app needs no read.
    const val NONE = -1
    private val memo = java.util.concurrent.ConcurrentHashMap<String, Int>()

    private fun cacheKey(file: File, what: String) = "${file.absolutePath}|${file.length()}|${file.lastModified()}|$what"

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences("gguf_header_cache", Context.MODE_PRIVATE)

    private fun lookup(context: Context, key: String): Int? =
        memo[key] ?: prefs(context).takeIf { it.contains(key) }?.getInt(key, NONE)?.also { memo[key] = it }

    private fun cached(context: Context, file: File, what: String, read: () -> Int?): Int? {
        val key = cacheKey(file, what)
        lookup(context, key)?.let { return it.takeIf { v -> v != NONE } }
        val value = runCatching(read).getOrElse { return null } // a failed read is tried again next time
        memo[key] = value ?: NONE
        prefs(context).edit().putInt(key, value ?: NONE).apply()
        return value
    }

    /**
     * A looped architecture (Inkling 2: <arch>.loop.count passes over layers [loop.start, loop.end)) has llama.cpp
     * layers for every extra pass: Inkling 2 Mini's 24 blocks are 48 layers, and "all" layers as 25 left half the model
     * on the CPU.
     */
    internal fun loopedLayers(file: File): Int {
        val passes = readLimit(file, "loop.count", 0) ?: return 0
        val start = readLimit(file, "loop.start", 0) ?: return 0
        val end = readLimit(file, "loop.end", 0) ?: return 0
        return if (passes > 1 && end > start) (passes - 1) * (end - start) else 0
    }

    fun contextForModel(context: Context, model: LLMModel): Int? {
        if (model.modelFormat == "litertlm") return importedLiteRtLmContext(context, model)
        val file = modelFile(context, model) ?: return null
        return cached(context, file, "context") { readLimit(file, "context_length", 0) }
    }

    /**
     * An imported .litertlm (picked from the phone or downloaded from Hugging Face) gives its context size through
     * LiteRT-LM once the file is in the app: a picked file is copied in on its first load, and LiteRT-LM cannot open
     * the picked document in place. Catalog LiteRT-LM models keep their catalog value.
     */
    private fun importedLiteRtLmContext(context: Context, model: LLMModel): Int? {
        if (model.source != "Custom") return null
        val local = File(File(context.filesDir, "models"), model.localFileName()).takeIf { it.isFile } ?: return null
        return cached(context, local, "context") {
            com.llmhub.llmhub.inference.LiteRtLmInferenceService.fileMaxContextTokens(local.absolutePath)
        }
    }

    /** True for a mixture-of-experts GGUF: its header lists more than one expert per layer. */
    fun isMoe(context: Context, model: LLMModel): Boolean {
        val file = modelFile(context, model) ?: return false
        return (cached(context, file, "experts") { readLimit(file, "expert_count", 0) } ?: 0) > 1
    }

    /**
     * Weight types the Hexagon NPU multiplies by in MUL_MAT_ID, the op flash streaming reads the prompt with
     * (ggml-hexagon htp-kparams.cpp). Values are ggml_type: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K,
     * Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ4_XS, IQ4_NL, BF16, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3 (b13708). Keep in step with that
     * list on a llama.cpp bump.
     */
    private val NPU_EXPERT_TYPES = setOf(0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 20, 23, 30, 39, 40, 41, 42, 43)

    /**
     * True when flash streaming cannot read the prompt with this MoE GGUF on the NPU: an expert weight type
     * (for example Gemma 4's IQ2_XS and IQ3_XXS experts) is one the NPU cannot multiply by, so the engine
     * refuses the NPU and streams on the CPU. Reads only the GGUF header.
     */
    fun npuCannotStreamExperts(context: Context, model: LLMModel): Boolean {
        val file = modelFile(context, model) ?: return false
        return cached(context, file, "npu_experts") { if (npuCannotStreamExperts(file)) 1 else 0 } == 1
    }

    internal fun npuCannotStreamExperts(file: File): Boolean {
        val types = runCatching { readExpertTypes(file) }.getOrNull() ?: return false
        return types.isNotEmpty() && !NPU_EXPERT_TYPES.containsAll(types)
    }

    private fun modelFile(context: Context, model: LLMModel): File? = modelFile(File(context.filesDir, "models"), model)

    /**
     * [model]'s own GGUF under the models folder [root], or null when it is not there. As in LlamaCppInferenceService's
     * resolveModelFile, another GGUF is taken only from the model's own folder: the shared folder holds other models'
     * files, and reading a MoE's header for a model whose file was gone hid that model's NPU option.
     */
    internal fun modelFile(root: File, model: LLMModel): File? {
        if (model.modelFormat != "gguf") return null
        val folderName = model.name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")
        val ownFolder = File(root, folderName).takeIf { it.isDirectory }
        return listOfNotNull(ownFolder, root).map { File(it, model.localFileName()) }.firstOrNull { it.isFile }
            ?: ownFolder?.listFiles()?.firstOrNull {
                it.isFile && it.extension.equals("gguf", true) &&
                    !it.name.contains("mmproj", true) && !it.name.contains("projector", true)
            }
    }

    /** ggml types of the expert weight tensors (`*_exps.weight`), read from the header's tensor list. */
    private fun readExpertTypes(file: File): Set<Int>? = java.io.BufferedInputStream(file.inputStream(), 1 shl 16).use { input ->
        val length = file.length()
        var position = 0L
        fun byte(): Int {
            val value = input.read()
            require(value >= 0) { "GGUF ended early" }
            position++
            return value
        }
        fun u32(): Long = (0 until 4).fold(0L) { acc, i -> acc or (byte().toLong() shl (8 * i)) }
        fun u64(): Long {
            val low = u32()
            val high = u32()
            require(high <= Int.MAX_VALUE) { "GGUF length too large" }
            return low or (high shl 32)
        }
        fun skip(bytes: Long) {
            require(bytes >= 0 && bytes <= length - position) { "Invalid GGUF length" }
            var left = bytes
            while (left > 0) {
                val skipped = input.skip(left)
                if (skipped > 0) left -= skipped else { byte(); left--; position-- }
            }
            position += bytes
        }
        fun string(): String {
            val size = u64()
            require(size <= 1_048_576 && size <= length - position)
            val bytes = ByteArray(size.toInt())
            var read = 0
            while (read < bytes.size) {
                val n = input.read(bytes, read, bytes.size - read)
                require(n > 0) { "GGUF ended early" }
                read += n
            }
            position += size
            return bytes.toString(Charsets.UTF_8)
        }
        fun width(type: Int): Long = when (type) {
            0, 1, 7 -> 1L
            2, 3 -> 2L
            4, 5, 6 -> 4L
            10, 11, 12 -> 8L
            else -> 0L
        }
        fun skipValue(type: Int) {
            when (type) {
                8 -> skip(u64())
                9 -> {
                    val itemType = u32().toInt()
                    val count = u64()
                    val itemWidth = width(itemType)
                    if (itemWidth > 0) {
                        require(count <= (length - position) / itemWidth)
                        skip(count * itemWidth)
                    } else {
                        require(itemType == 8 && count <= 10_000_000)
                        repeat(count.toInt()) { skip(u64()) }
                    }
                }
                else -> width(type).takeIf { it > 0 }?.let { skip(it) } ?: error("Unsupported GGUF metadata type $type")
            }
        }
        val magic = ByteArray(4) { byte().toByte() }
        if (!magic.contentEquals(byteArrayOf(71, 71, 85, 70))) return@use null
        if (u32() !in 2L..3L) return@use null
        val tensorCount = u64()
        val keyCount = u64()
        require(keyCount <= 1_000_000 && tensorCount <= 1_000_000)
        repeat(keyCount.toInt()) {
            skip(u64()) // key
            skipValue(u32().toInt())
        }
        val types = mutableSetOf<Int>()
        repeat(tensorCount.toInt()) {
            val name = string()
            val dims = u32()
            require(dims <= 8)
            skip(dims * 8)
            val type = u32().toInt()
            skip(8) // data offset
            if (name.endsWith("_exps.weight")) types += type
        }
        types
    }

    private fun readLimit(file: File, keySuffix: String, offset: Int): Int? = HeaderReader(file).use { input ->
        fun u32(): Long {
            val a = input.readUnsignedByte().toLong()
            val b = input.readUnsignedByte().toLong()
            val c = input.readUnsignedByte().toLong()
            val d = input.readUnsignedByte().toLong()
            return a or (b shl 8) or (c shl 16) or (d shl 24)
        }
        fun u64(): Long {
            val low = u32()
            val high = u32()
            require(high <= Int.MAX_VALUE) { "GGUF length too large" }
            return low or (high shl 32)
        }
        fun skip(bytes: Long) {
            require(bytes >= 0 && bytes <= input.length() - input.filePointer) { "Invalid GGUF length" }
            input.seek(input.filePointer + bytes)
        }
        fun string(): String {
            val length = u64()
            require(length <= 1_048_576 && length <= input.length() - input.filePointer)
            val bytes = ByteArray(length.toInt())
            input.readFully(bytes)
            return bytes.toString(Charsets.UTF_8)
        }
        fun skipValue(type: Long) {
            when (type.toInt()) {
                0, 1, 7 -> skip(1)
                2, 3 -> skip(2)
                4, 5, 6 -> skip(4)
                8 -> skip(u64())
                10, 11, 12 -> skip(8)
                9 -> {
                    val itemType = u32().toInt()
                    val count = u64()
                    val width = when (itemType) {
                        0, 1, 7 -> 1L
                        2, 3 -> 2L
                        4, 5, 6 -> 4L
                        10, 11, 12 -> 8L
                        else -> 0L
                    }
                    if (width > 0) {
                        require(count <= (input.length() - input.filePointer) / width)
                        skip(count * width)
                    } else {
                        require(itemType == 8 && count <= 1_000_000)
                        repeat(count.toInt()) { skip(u64()) }
                    }
                }
                else -> error("Unsupported GGUF metadata type $type")
            }
        }
        val magic = ByteArray(4)
        input.readFully(magic)
        if (!magic.contentEquals(byteArrayOf(71, 71, 85, 70))) return@use null
        if (u32() !in 2L..3L) return@use null
        u64() // tensor count
        val keyCount = u64()
        require(keyCount <= 1_000_000)
        var architecture: String? = null
        val metadataValues = mutableMapOf<String, Long>()
        repeat(keyCount.toInt()) {
            val key = string()
            val type = u32()
            when {
                key == "general.architecture" && type == 8L -> architecture = string()
                key.endsWith(".$keySuffix") && type in 4L..5L -> metadataValues[key] = u32()
                key.endsWith(".$keySuffix") && type in 10L..11L -> metadataValues[key] = u64()
                else -> skipValue(type)
            }
            val count = architecture?.let { metadataValues["$it.$keySuffix"] }
            if (count != null && count in 1..(Int.MAX_VALUE.toLong() - offset)) {
                // Large tokenizer arrays often follow these model limits. No need to scan them.
                return@use count.toInt() + offset
            }
        }
        val count = architecture?.let { metadataValues["$it.$keySuffix"] }
            ?: metadataValues.values.singleOrNull()
            ?: return@use null
        count.takeIf { it in 1..(Int.MAX_VALUE.toLong() - offset) }?.toInt()?.plus(offset)
    }
}

/**
 * Forward-only buffered reads of a GGUF header. A key the file lacks (a dense model's expert_count) means walking
 * every tokenizer entry; read a byte at a time from a RandomAccessFile that took seconds, and the model sheet showed
 * the 999 placeholder for GPU layers until it finished.
 */
private class HeaderReader(file: File) : java.io.Closeable {
    private val length = file.length()
    private val input = java.io.BufferedInputStream(java.io.FileInputStream(file), 1 shl 16)
    var filePointer = 0L
        private set

    fun length(): Long = length

    fun readUnsignedByte(): Int {
        val b = input.read()
        if (b < 0) throw java.io.EOFException()
        filePointer++
        return b
    }

    fun readFully(bytes: ByteArray) {
        var done = 0
        while (done < bytes.size) {
            val n = input.read(bytes, done, bytes.size - done)
            if (n < 0) throw java.io.EOFException()
            done += n
        }
        filePointer += bytes.size
    }

    /** Moves forward to [target]; the header parser never seeks back. */
    fun seek(target: Long) {
        require(target >= filePointer)
        var left = target - filePointer
        while (left > 0) {
            val n = input.skip(left)
            if (n <= 0) {
                if (input.read() < 0) throw java.io.EOFException()
                left -= 1
            } else {
                left -= n
            }
        }
        filePointer = target
    }

    override fun close() = input.close()
}

/** Use the file header for downloaded GGUFs and imported .litertlm files; keep catalog limits otherwise. */
fun LLMModel.effectiveContextWindow(context: Context): Int =
    GgufLayerLimits.contextForModel(context, this) ?: contextWindowSize.coerceAtLeast(1)
