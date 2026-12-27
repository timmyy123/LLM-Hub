package com.llmhub.llmhub.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** How many layers of a GGUF go on the Snapdragon NPU once the context's cache is counted (values from the real files' headers). */
class GgufNpuLayerCapTest {
    private class Gguf {
        private val out = ByteArrayOutputStream()
        fun u32(v: Long) = apply { out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v.toInt()).array()) }
        fun u64(v: Long) = apply { out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array()) }
        fun u8(v: Int) = apply { out.write(v) }
        fun str(s: String) = apply { val b = s.toByteArray(); u64(b.size.toLong()); out.write(b) }
        fun raw(s: String) = apply { out.write(s.toByteArray()) }
        fun bytes() = out.toByteArray()
    }

    /**
     * A file of [arch] with [values] (an Int is a u32, a List of Int an i32 array, a List of Boolean a bool array) and
     * [tensors] by name and size, their data left as a hole.
     */
    private fun gguf(arch: String, tensors: List<Pair<String, Long>>, vararg values: Pair<String, Any>): File {
        val g = Gguf().apply {
            raw("GGUF"); u32(3); u64(tensors.size.toLong()); u64(values.size + 2L)
            str("general.architecture"); u32(8); str(arch)
            values.forEach { (name, value) ->
                str("$arch.$name")
                if (value is List<*>) {
                    u32(9); u32(if (value.first() is Boolean) 7 else 5); u64(value.size.toLong())
                    value.forEach { if (it is Boolean) u8(if (it) 1 else 0) else u32((it as Int).toLong()) }
                } else { u32(4); u32((value as Int).toLong()) }
            }
            str("tokenizer.ggml.tokens"); u32(9); u32(8); u64(2); str("a"); str("bb")
            var offset = 0L
            tensors.forEach { (name, bytes) -> str(name); u32(2); u64(8); u64(8); u32(2); u64(offset); offset += bytes }
        }
        return File.createTempFile("cap", ".gguf").apply {
            deleteOnExit()
            writeBytes(g.bytes())
            java.io.RandomAccessFile(this, "rw").use { it.setLength(g.bytes().size + tensors.sumOf { t -> t.second }) }
        }
    }

    private fun blocks(count: Int, bytes: Long) = List(count) { "blk.$it.attn_q.weight" to bytes }
    private fun cache(arch: String, vararg values: Pair<String, Any>) =
        GgufLayerLimits.layerSizes(gguf(arch, blocks(1, 1), *values))!!.cachePerToken

    private val mib = 1024L * 1024
    private val gen3 = GgufLayerLimits.NPU_BUDGET_8_GEN_3
    private val perToken = 8 * 128 * 2 * 2L // one Granite 4.2 8B layer

    /** Granite 4.2 8B Q4_0's real sizes: 5,055,955,072 bytes, of them 321 MiB output matrix and 106.9 MiB a block. */
    private val granite8bSizes = GgufLayerLimits.LayerSizes(321 * mib, List(40) { 1069 * mib / 10 }, List(40) { perToken })
    private val granite8b = GgufLayerLimits.NpuLoadSize(5_055_955_072L, 0L, granite8bSizes)

    @Test
    fun cacheIsSizedAsLlamaCppSizesIt() {
        assertEquals(List(40) { perToken }, cache("granite", "block_count" to 40, "embedding_length" to 4096,
            "attention.head_count" to 32, "attention.head_count_kv" to 8))
        // Granite 4.0 H-Tiny: 4 of its 40 layers have attention.
        val attention = setOf(5, 15, 25, 35)
        assertEquals(List(40) { if (it in attention) 2048L else 0L }, cache("granitehybrid", "block_count" to 40,
            "embedding_length" to 1536, "attention.head_count" to 12, "attention.head_count_kv" to List(40) { if (it in attention) 4 else 0 }))
        // Gemma 4 12B: sliding-window layers have their own key size, every sixth layer is a full one.
        assertEquals(List(48) { if (it % 6 == 5) 2048L else 8192L }, cache("gemma4", "block_count" to 48,
            "embedding_length" to 3840, "attention.head_count" to 16, "attention.head_count_kv" to List(48) { if (it % 6 == 5) 1 else 8 },
            "attention.key_length" to 512, "attention.value_length" to 512, "attention.shared_kv_layers" to 0,
            "attention.sliding_window_pattern" to List(48) { it % 6 != 5 },
            "attention.key_length_swa" to 256, "attention.value_length_swa" to 256))
    }

    @Test
    fun layersSharingACacheAddNone() {
        assertEquals(List(10) { if (it < 6) 1024L else 0L }, cache("gemma4", "block_count" to 10, "embedding_length" to 1024,
            "attention.head_count" to 4, "attention.head_count_kv" to 1, "attention.shared_kv_layers" to 4))
    }

    @Test
    fun weightsAreReadPerLayer() {
        val granite = arrayOf<Pair<String, Any>>("block_count" to 2, "embedding_length" to 64, "attention.head_count" to 4)
        val own = GgufLayerLimits.layerSizes(gguf("granite", listOf("token_embd.weight" to 700L, "blk.0.attn_q.weight" to 100L,
            "blk.0.ffn_up.weight" to 200L, "blk.1.attn_q.weight" to 150L, "output.weight" to 900L), *granite))!!
        assertEquals(900L, own.output)
        assertEquals(listOf(300L, 150L), own.weights)
        // No output matrix: the token embeddings are loaded a second time for the output layer.
        val tied = GgufLayerLimits.layerSizes(gguf("granite", listOf("token_embd.weight" to 700L) + blocks(2, 100), *granite))!!
        assertEquals(700L, tied.output)
        assertEquals(0L, tied.onAccelerator(0, 512))
        assertEquals(700L, tied.onAccelerator(1, 512))
        assertEquals(800L + 256 * 512, tied.onAccelerator(2, 512))
    }

    @Test
    fun aLoopedModelsExtraPassesHaveTheirOwnCache() {
        val sizes = GgufLayerLimits.layerSizes(gguf("inkling2_loop", blocks(4, 100), "block_count" to 4, "embedding_length" to 64,
            "attention.head_count" to 4, "loop.count" to 3, "loop.start" to 1, "loop.end" to 3))!!
        assertEquals(listOf(100L, 100L, 100L, 0L, 0L, 0L, 0L, 100L), sizes.weights)
        assertEquals(List(8) { 256L }, sizes.cachePerToken)
    }

    @Test
    fun headerWithoutTheSizesGivesNone() {
        assertNull(GgufLayerLimits.layerSizes(gguf("odd", blocks(10, 100), "block_count" to 10)))
        // Such a file keeps the cap from its size alone.
        assertEquals(27, GgufLayerLimits.NpuLoadSize(5_055_955_072L, 0L, null).layerCap(41, 32768, gen3))
    }

    @Test
    fun savedSizesReadBackTheSame() {
        val back = GgufLayerLimits.LayerSizes.decode(granite8bSizes.encode())!!
        assertEquals(granite8bSizes.output, back.output)
        assertEquals(granite8bSizes.weights, back.weights)
        assertEquals(granite8bSizes.cachePerToken, back.cachePerToken)
        assertNull(GgufLayerLimits.LayerSizes.decode("1,2"))
        assertNull(GgufLayerLimits.LayerSizes.decode("x"))
    }

    /** Granite 4.2 8B on the S24 Ultra, 512 tokens: 27 layers (3123 MiB of weights) answered, 30 (3443 MiB) aborted. */
    @Test
    fun noContextLoadsMoreThanWhatRanOnThe8Gen3() {
        assertEquals(3123.0, granite8bSizes.onAccelerator(27, 0).toDouble() / mib, 25.0)
        assertEquals(3443.0, granite8bSizes.onAccelerator(30, 0).toDouble() / mib, 25.0)
        val ran = granite8bSizes.onAccelerator(27, 512)
        val aborted = granite8bSizes.onAccelerator(30, 512)
        assertEquals(27, granite8b.layerCap(41, 512, gen3))
        var last = 27
        for (context in listOf(1024, 2048, 4096, 8192, 16384, 32768, 131_072)) {
            val layers = granite8b.layerCap(41, context, gen3)
            assertTrue("$layers layers at $context after $last", layers in 1..last)
            assertTrue(granite8bSizes.onAccelerator(layers, context) <= ran)
            assertTrue("a layer more would fit at $context", layers == 27 || granite8bSizes.onAccelerator(layers + 1, context) > ran)
            last = layers
        }
        // The crash this fixes: at AI Chat's 4096 tokens the old 27 layers took more than the load that aborted.
        assertTrue(granite8bSizes.onAccelerator(27, 4096) > aborted)
    }

    @Test
    fun aModelUnderTheBudgetUsesTheRestForItsCache() {
        val sizes = GgufLayerLimits.LayerSizes(100 * mib, List(24) { 40 * mib }, List(24) { 4096L })
        val load = GgufLayerLimits.NpuLoadSize(1_060 * mib, 0L, sizes)
        val budget = GgufLayerLimits.NpuBudget(1_460 * mib, 1_460 * mib) // 400 MiB left: 96 KiB of cache a token, so about 4,700 tokens with every layer
        assertEquals(25, load.layerCap(25, 4096, budget))
        assertTrue(load.layerCap(25, 8192, budget) in 1..24)
    }

    /** Gemma 4 12B Q4_0: the output layer (540 MiB) is always on the NPU, so its layers take more than their share of the file. */
    @Test
    fun aLargeVocabularyStaysBelowWhatRan() {
        val sizes = GgufLayerLimits.LayerSizes(540 * mib, List(48) { 122 * mib }, List(48) { if (it % 6 == 5) 2048L else 8192L })
        val load = GgufLayerLimits.NpuLoadSize(6_738_475_840L, 0L, sizes)
        for (budget in listOf(gen3, GgufLayerLimits.NPU_BUDGET_8_GEN_2, GgufLayerLimits.NPU_BUDGET_7S_GEN_3)) {
            for (context in listOf(512, 4096, 32768)) {
                assertTrue(sizes.onAccelerator(load.layerCap(49, context, budget), context) <= budget.mapped)
            }
        }
    }

    @Test
    fun aChipWithoutALimitKeepsEveryLayer() {
        assertEquals(41, granite8b.layerCap(41, 131_072, null))
    }
}
