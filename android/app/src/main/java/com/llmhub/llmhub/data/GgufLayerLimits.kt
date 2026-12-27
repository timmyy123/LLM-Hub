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
     * projector ran at 2518 and aborted at 2924; this budget keeps each below what ran. All chips were measured with a
     * context of [NPU_MEASURED_CONTEXT] tokens; [NpuLoadSize.layerCap] takes off layers for the cache of
     * a longer one.
     */
    const val NPU_MAP_BUDGET_BYTES = 2_750_000_000L
    internal const val NPU_MEASURED_CONTEXT = 512

    /**
     * A chip's NPU budget: [files], the most of a model's files whose share of the layers is loaded, and [mapped], the most
     * those layers (weights and cache, [LayerSizes.onAccelerator]) may take. A model with a large vocabulary (Gemma) puts
     * more on the NPU than its share of the file, since its output layer always goes there.
     */
    internal class NpuBudget(val files: Long, val mapped: Long)

    /**
     * Layers of [layers] that fit the NPU's budget for a model of [modelBytes] plus [projectorBytes], with the context the
     * budget was measured with: all of them up to the budget, else the same share of the layers as the budget is of the
     * total, rounded down. Not for flash streaming, which loads no layers.
     */
    internal fun npuLayerCap(layers: Int, modelBytes: Long, projectorBytes: Long, budget: Long): Int {
        val total = modelBytes + projectorBytes
        if (layers <= 0 || layers == UNKNOWN || total <= budget) return layers
        return (layers.toLong() * budget / total).toInt().coerceIn(0, layers)
    }

    /**
     * This phone's NPU budget: null (no limit) for the chips in [NPU_UNCAPPED_SOCS], the per-chip value in
     * [NPU_BUDGET_BY_SOC], else the 8 Gen 2's.
     */
    internal fun npuBudget(): NpuBudget? {
        val soc = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
            android.os.Build.SOC_MODEL.uppercase()
        } else ""
        if (soc in NPU_UNCAPPED_SOCS) return null
        return NPU_BUDGET_BY_SOC[soc] ?: NPU_BUDGET_8_GEN_2
    }

    internal val NPU_BUDGET_8_GEN_2 = NpuBudget(NPU_MAP_BUDGET_BYTES, NPU_MAP_BUDGET_BYTES)
    // Mapped: the 27 layers of Granite 4.2 8B that answered on the S24 Ultra; 30 layers, 3443 MiB of weights, failed.
    internal val NPU_BUDGET_8_GEN_3 = NpuBudget(3_400_000_000L, 3_310_000_000L)
    // Mapped: the 17 layers of Gemma-3 4B that loaded on the Nothing Phone (4a), 2091 MiB of weights.
    internal val NPU_BUDGET_7S_GEN_3 = NpuBudget(1_600_000_000L, 2_230_000_000L)

    // Measured with no cap, loading Granite 4.2 8B Q4_0 at growing layer counts: 8 Elite (S25), 8 Elite Gen 5
    // (S26 Ultra) and 8 Elite Extreme Gen 6 (SM8975 board) mapped every layer (4619 MiB); 8 Gen 3 (S24 Ultra) answered
    // at 3.4 GB and failed fastrpc_mmap at 3.8 GB. 8 Gen 5, 8 Elite Gen 6 and 6 Gen 4 are uncapped on the owner's call.
    private val NPU_UNCAPPED_SOCS = setOf("SM8750", "SM8750P", "SM8845", "SM8850", "SM8850P", "SM8950", "SM8975", "SM6650", "SM6650P")
    // 8s Gen 3 (razr plus 2024): answered at 3.4 GB, failed fastrpc_mmap with every layer (4.6 GB).
    private val NPU_BUDGET_BY_SOC = mapOf(
        "SM8650" to NPU_BUDGET_8_GEN_3, "SM8650P" to NPU_BUDGET_8_GEN_3,
        "SM8635" to NPU_BUDGET_8_GEN_3, "SM8635P" to NPU_BUDGET_8_GEN_3,
        // 7s Gen 3 / 7s Gen 4 (Nothing Phone (4a), Gemma-3 4B Q4_0): loaded at 1.6 GB (2091 MiB mapped, Gemma's large
        // vocabulary maps more than its share), failed fastrpc_mmap at 2.0 GB.
        "SM7635" to NPU_BUDGET_7S_GEN_3, "SM7635P" to NPU_BUDGET_7S_GEN_3,
        // Untested, set on the owner's call: 8s Gen 4 like 8s Gen 3, 7+ Gen 3 / 7 Gen 3 / 7 Gen 4 like 7s Gen 3.
        "SM8735" to NPU_BUDGET_8_GEN_3, "SM8735P" to NPU_BUDGET_8_GEN_3,
        "SM7675" to NPU_BUDGET_7S_GEN_3, "SM7675P" to NPU_BUDGET_7S_GEN_3,
        "SM7550" to NPU_BUDGET_7S_GEN_3, "SM7550P" to NPU_BUDGET_7S_GEN_3,
        "SM7750" to NPU_BUDGET_7S_GEN_3, "SM7750P" to NPU_BUDGET_7S_GEN_3
    )

    /**
     * Bytes a GGUF puts on the accelerator: its output layer, and for each block its weights and its conversation cache
     * per token of context.
     */
    internal class LayerSizes(val output: Long, val weights: List<Long>, val cachePerToken: List<Long>) {
        /** With [layers] on the accelerator llama.cpp puts the output layer there, then blocks from the last one back. */
        fun onAccelerator(layers: Int, contextTokens: Int): Long {
            if (layers <= 0) return 0L
            val tokens = (contextTokens.toLong() + 255) / 256 * 256 // llama.cpp rounds the context up to this
            return output + (weights.size - (layers - 1).coerceAtMost(weights.size) until weights.size)
                .sumOf { weights[it] + cachePerToken[it] * tokens }
        }

        fun encode(): String = (listOf(output) + weights + cachePerToken).joinToString(",")

        companion object {
            fun decode(text: String): LayerSizes? {
                val values = text.split(",").map { it.toLongOrNull() ?: return null }
                val blocks = (values.size - 1) / 2
                if (blocks < 1 || values.size != 2 * blocks + 1) return null
                return LayerSizes(values[0], values.subList(1, blocks + 1), values.subList(blocks + 1, values.size))
            }
        }
    }

    /** What decides a model's NPU layer cap: its file, its projector (0 without one), and its layers' sizes if known. */
    class NpuLoadSize internal constructor(
        private val modelBytes: Long,
        private val projectorBytes: Long,
        private val sizes: LayerSizes?,
    ) {
        /**
         * The most of [layers] that go on the NPU with a context of [contextTokens]. The cache of a layer sits on the NPU
         * with the layer (Granite 4.2 8B at 27 layers: 52 MiB at 512 tokens, 416 MiB at 4096), and the budgets were measured
         * at [NPU_MEASURED_CONTEXT], so a longer context gives up layers until the load is no larger than one that ran.
         */
        fun layerCap(layers: Int, contextTokens: Int): Int = layerCap(layers, contextTokens, npuBudget())

        internal fun layerCap(layers: Int, contextTokens: Int, budget: NpuBudget?): Int {
            if (budget == null || layers == UNKNOWN) return layers
            val measured = npuLayerCap(layers, modelBytes, projectorBytes, budget.files)
            if (sizes == null) return measured
            // A model under the budget has the rest of it for its cache.
            val spare = if (measured == layers) budget.files - modelBytes - projectorBytes else 0L
            val room = minOf(sizes.onAccelerator(measured, NPU_MEASURED_CONTEXT) + spare, budget.mapped)
            return (measured downTo 1).firstOrNull { sizes.onAccelerator(it, contextTokens) <= room } ?: 0
        }
    }

    /** [NpuLoadSize] of [model]'s files on this device ([withProjector]: its projector loads too), or null without a file. */
    fun npuLoadSize(context: Context, model: LLMModel, withProjector: Boolean): NpuLoadSize? {
        val file = modelFile(context, model) ?: return null
        val projector = if (withProjector) {
            com.llmhub.llmhub.inference.findGgufProjectorFile(context, file.parentFile ?: file, file, model)
        } else null
        return npuLoadSize(context, file, projector)
    }

    fun npuLoadSize(context: Context, file: File, projector: File?): NpuLoadSize =
        NpuLoadSize(file.length(), projector?.length() ?: 0L, cachedLayerSizes(context, file))

    private val layerSizesMemo = java.util.concurrent.ConcurrentHashMap<String, LayerSizes>()

    private fun cachedLayerSizes(context: Context, file: File): LayerSizes? {
        val key = cacheKey(file, "layer_sizes")
        layerSizesMemo[key]?.let { return it }
        val saved = prefs(context).getString(key, null)?.let { LayerSizes.decode(it) }
        val sizes = saved ?: runCatching { layerSizes(file) }.getOrNull() ?: return null
        layerSizesMemo[key] = sizes
        if (saved == null) prefs(context).edit().putString(key, sizes.encode()).apply()
        return sizes
    }

    /** [LayerSizes] from the header: weights from the tensors' offsets, the cache from the attention sizes. Null when it lacks them. */
    internal fun layerSizes(file: File): LayerSizes? = HeaderReader(file).use { input ->
        val keyCount = input.openGguf() ?: return@use null
        val cache = cachePerToken(input.archValues(keyCount, CACHE_KEYS)) ?: return@use null
        val offsets = List(input.tensorCount.toInt()) {
            val name = input.string()
            val dims = input.u32()
            require(dims <= 8)
            repeat(dims.toInt()) { input.u64() }
            input.u32() // type
            name to input.u64()
        }.sortedBy { it.second }
        val dataBytes = input.length() - input.filePointer
        val weights = LongArray(cache.size)
        val others = mutableMapOf<String, Long>()
        offsets.forEachIndexed { i, (name, offset) ->
            val bytes = ((offsets.getOrNull(i + 1)?.second ?: dataBytes) - offset).coerceAtLeast(0L)
            val block = if (name.startsWith("blk.")) name.substring(4).substringBefore('.').toIntOrNull() else null
            if (block == null) others[name] = bytes else if (block in weights.indices) weights[block] += bytes
        }
        // Without an output matrix of its own the model uses its token embeddings, loaded a second time for the output layer.
        val output = others["output.weight"] ?: others["token_embd.weight"] ?: 0L
        LayerSizes(output, weights.toList(), cache).withLoops(file)
    }

    /** A looped model's extra passes are layers of their own (see [loopedLayers]): the same weights again, each its own cache. */
    private fun LayerSizes.withLoops(file: File): LayerSizes {
        val extra = loopedLayers(file)
        val end = if (extra > 0) readLimit(file, "loop.end", 0) ?: 0 else 0
        val start = if (extra > 0) readLimit(file, "loop.start", 0) ?: 0 else 0
        if (extra == 0 || end > weights.size) return this
        val passes = List(extra) { cachePerToken[start + it % (end - start)] }
        return LayerSizes(output, weights.take(end) + List(extra) { 0L } + weights.drop(end),
            cachePerToken.take(end) + passes + cachePerToken.drop(end))
    }

    /**
     * Bytes each block's conversation cache (KV cache) takes per token of context, as llama.cpp's llama_kv_cache sizes it
     * for this app's loads: keys and values in F16, sliding-window layers at the full context (swa_full). Blocks without
     * attention (LFM, Granite 4.0 H) list 0 KV heads, and the last `shared_kv_layers` (Gemma 4) use another block's cache.
     */
    private fun cachePerToken(values: Map<String, List<Long>>): List<Long>? {
        fun one(name: String): Long? = values[name]?.singleOrNull()
        fun List<Long>.at(block: Int): Long = if (size == 1) first() else getOrElse(block) { 0L }
        val blocks = one("block_count")?.takeIf { it in 1..10_000 }?.toInt() ?: return null
        val heads = values["attention.head_count"] ?: return null
        val kvHeads = values["attention.head_count_kv"] ?: heads
        val headSize = heads.max().takeIf { it > 0 }?.let { (one("embedding_length") ?: 0L) / it } ?: 0L
        val key = one("attention.key_length") ?: headSize
        val value = one("attention.value_length") ?: headSize
        val slidingKey = one("attention.key_length_swa") ?: key
        val slidingValue = one("attention.value_length_swa") ?: value
        val sliding = values["attention.sliding_window_pattern"]?.takeIf { it.size > 1 }
        val own = blocks - (one("attention.shared_kv_layers") ?: 0L).coerceIn(0L, blocks.toLong()).toInt()
        return List(blocks) { block ->
            val elements = if (sliding?.at(block) == 1L) slidingKey + slidingValue else key + value
            if (block < own) 2 * kvHeads.at(block) * elements else 0L
        }
    }

    private val CACHE_KEYS = setOf(
        "block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.value_length", "attention.key_length_swa", "attention.value_length_swa",
        "attention.sliding_window_pattern", "attention.shared_kv_layers",
    )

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
        val keyCount = input.openGguf() ?: return@use null
        var architecture: String? = null
        val metadataValues = mutableMapOf<String, Long>()
        repeat(keyCount.toInt()) {
            val key = input.string()
            val type = input.u32()
            when {
                key == "general.architecture" && type == 8L -> architecture = input.string()
                key.endsWith(".$keySuffix") && type in 4L..5L -> metadataValues[key] = input.u32()
                key.endsWith(".$keySuffix") && type in 10L..11L -> metadataValues[key] = input.u64()
                else -> input.skipValue(type)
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

    fun u32(): Long {
        val a = readUnsignedByte().toLong()
        val b = readUnsignedByte().toLong()
        val c = readUnsignedByte().toLong()
        val d = readUnsignedByte().toLong()
        return a or (b shl 8) or (c shl 16) or (d shl 24)
    }

    fun u64(): Long {
        val low = u32()
        val high = u32()
        require(high <= Int.MAX_VALUE) { "GGUF length too large" }
        return low or (high shl 32)
    }

    private fun skip(bytes: Long) {
        require(bytes >= 0 && bytes <= length() - filePointer) { "Invalid GGUF length" }
        seek(filePointer + bytes)
    }

    fun string(): String {
        val length = u64()
        require(length <= 1_048_576 && length <= length() - filePointer)
        val bytes = ByteArray(length.toInt())
        readFully(bytes)
        return bytes.toString(Charsets.UTF_8)
    }

    fun skipValue(type: Long) {
        when (type.toInt()) {
            0, 1, 7 -> skip(1)
            2, 3 -> skip(2)
            4, 5, 6 -> skip(4)
            8 -> skip(u64())
            10, 11, 12 -> skip(8)
            9 -> skipItems(u32(), u64())
            else -> error("Unsupported GGUF metadata type $type")
        }
    }

    private fun skipItems(itemType: Long, count: Long) {
        val width = when (itemType.toInt()) {
            0, 1, 7 -> 1L
            2, 3 -> 2L
            4, 5, 6 -> 4L
            10, 11, 12 -> 8L
            else -> 0L
        }
        if (width > 0) {
            require(count <= (length() - filePointer) / width)
            skip(count * width)
        } else {
            require(itemType == 8L && count <= 1_000_000)
            repeat(count.toInt()) { skip(u64()) }
        }
    }

    var tensorCount = 0L
        private set

    /** Checks the GGUF magic and version and returns the number of metadata keys that follow, or null for another file. */
    fun openGguf(): Long? {
        val magic = ByteArray(4)
        readFully(magic)
        if (!magic.contentEquals(byteArrayOf(71, 71, 85, 70))) return null
        if (u32() !in 2L..3L) return null
        tensorCount = u64()
        return u64().also { require(it <= 1_000_000 && tensorCount <= 1_000_000) }
    }

    /**
     * Reads all [keyCount] metadata keys and returns the file's own-architecture integer values (`<arch>.<name>`) for
     * [names], one value or a per-layer list each; names the header lacks are left out. The tensor list follows.
     */
    fun archValues(keyCount: Long, names: Set<String>): Map<String, List<Long>> {
        var architecture: String? = null
        val found = mutableMapOf<String, List<Long>>()
        repeat(keyCount.toInt()) {
            val key = string()
            val type = u32()
            when {
                key == "general.architecture" && type == 8L -> architecture = string()
                names.any { key.endsWith(".$it") } -> integers(type)?.let { found[key] = it }
                else -> skipValue(type)
            }
        }
        return names.mapNotNull { name -> found["$architecture.$name"]?.let { name to it } }.toMap()
    }

    /** A value of [type] as integers: one, or a whole list of up to 10,000. Anything else is skipped and null. */
    private fun integers(type: Long): List<Long>? {
        fun integer(itemType: Long): Long = when (itemType.toInt()) {
            0, 1, 7 -> readUnsignedByte().toLong()
            2, 3 -> readUnsignedByte().toLong() or (readUnsignedByte().toLong() shl 8)
            4, 5 -> u32()
            else -> u64()
        }
        fun isInteger(itemType: Long) = itemType in 0L..5L || itemType == 7L || itemType in 10L..11L
        if (isInteger(type)) return listOf(integer(type))
        if (type != 9L) { skipValue(type); return null }
        val itemType = u32()
        val count = u64()
        if (!isInteger(itemType) || count > 10_000) { skipItems(itemType, count); return null }
        return List(count.toInt()) { integer(itemType) }
    }

    override fun close() = input.close()
}

/** Use the file header for downloaded GGUFs and imported .litertlm files; keep catalog limits otherwise. */
fun LLMModel.effectiveContextWindow(context: Context): Int =
    GgufLayerLimits.contextForModel(context, this) ?: contextWindowSize.coerceAtLeast(1)
