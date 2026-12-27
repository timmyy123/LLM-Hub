package com.llmhub.llmhub

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import androidx.lifecycle.SavedStateHandle
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.GgufLayerLimits
import com.llmhub.llmhub.data.LLMModel
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.localFileName
import com.llmhub.llmhub.inference.LlmBackend
import com.llmhub.llmhub.viewmodels.ChatViewModel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicLong

/**
 * AI Chat through the app's own view model and inference service, with the models already downloaded:
 * - sending, starting a new chat and switching chats in the middle of a reply never reload the model, and the switch
 *   does not hold the main thread (the reset no longer runs in runBlocking);
 * - unloading a LiteRT-LM model does not hold the main thread (Engine.close off the main thread);
 * - a normal NPU load of a GGUF model over 3 GB puts at most the layers that fit there, and still answers.
 */
class ChatSwitchAndNpuCapDeviceTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private val app = context.applicationContext as LlmHubApplication
    private val tag = "ChatSwitchNpuCap"

    private fun model(name: String): LLMModel = ModelData.models.first { it.name == name || plain(it.name) == plain(name) }

    /** Device farms only allow [a-zA-Z0-9 ._-@,/] in options, so model names are also matched without brackets. */
    private fun plain(name: String) = name.replace("(", "").replace(")", "").trim()

    private fun shell(command: String): String {
        val fd = instrumentation.uiAutomation.executeShellCommand(command)
        return android.os.ParcelFileDescriptor.AutoCloseInputStream(fd).bufferedReader().readText()
    }

    private fun clearLog() { shell("logcat -c") }

    /** Real model loads logged since the last [clearLog] (llama.cpp and LiteRT-LM). */
    private fun loadLines(): List<String> = shell("logcat -d -v brief -s LlamaCppFallback:I LiteRtLmInference:D")
        .lines().filter { "Loading '" in it || "Initializing engine for" in it }

    private class Heartbeat {
        private val handler = Handler(Looper.getMainLooper())
        private val last = AtomicLong(SystemClock.elapsedRealtime())
        val longestGap = AtomicLong(0)
        @Volatile private var running = true
        private val beat = object : Runnable {
            override fun run() {
                val now = SystemClock.elapsedRealtime()
                longestGap.set(maxOf(longestGap.get(), now - last.get())); last.set(now)
                if (running) handler.postDelayed(this, 16)
            }
        }
        fun start() { last.set(SystemClock.elapsedRealtime()); handler.post(beat) }
        fun stop() { running = false }
    }

    private fun waitFor(what: String, timeoutMs: Long, condition: () -> Boolean) {
        val end = SystemClock.elapsedRealtime() + timeoutMs
        while (!condition()) {
            check(SystemClock.elapsedRealtime() < end) { "Timed out waiting for $what" }
            Thread.sleep(200)
        }
    }

    private fun newViewModel(): ChatViewModel {
        lateinit var vm: ChatViewModel
        instrumentation.runOnMainSync { vm = ChatViewModel(app.inferenceService, app.chatRepository, context, SavedStateHandle()) }
        return vm
    }

    private fun send(vm: ChatViewModel, text: String, waitForEnd: Boolean = true) {
        instrumentation.runOnMainSync { vm.sendMessage(context, text, null) }
        waitFor("reply to start", 60_000) { vm.isLoading.value }
        if (waitForEnd) waitFor("reply to finish", 5 * 60_000) { !vm.isLoading.value }
    }

    private fun scenario(modelName: String, liteRt: Boolean) {
        val model = model(modelName)
        val vm = newViewModel()
        instrumentation.runOnMainSync { vm.initializeChat("new", context) }
        waitFor("first chat", 30_000) { vm.currentChat.value != null }
        val chatA = vm.currentChat.value!!.id
        instrumentation.runOnMainSync { vm.switchModelWithBackend(model, LlmBackend.CPU, true, true) }
        waitFor("$modelName to load", 5 * 60_000) {
            app.inferenceService.getCurrentlyLoadedModel()?.name == model.name && !vm.isLoadingModel.value
        }
        Thread.sleep(1_000)

        clearLog()
        send(vm, "Say hello in one word.")
        val sendLoads = loadLines()
        Log.i(tag, "RESULT $modelName send: loads=${sendLoads.size} $sendLoads")

        clearLog()
        instrumentation.runOnMainSync { vm.initializeChat("new", context) }
        waitFor("new chat", 30_000) { vm.currentChat.value?.id != chatA }
        val chatB = vm.currentChat.value!!.id
        send(vm, "Name one color.")
        val newChatLoads = loadLines()
        Log.i(tag, "RESULT $modelName new chat send: loads=${newChatLoads.size} $newChatLoads")

        // Switch back to chat A while chat B is still replying: the switch must not hold the main thread.
        clearLog()
        send(vm, "Write a long story about a lighthouse keeper, at least 400 words.", waitForEnd = false)
        Thread.sleep(3_000)
        val beat = Heartbeat().also { it.start() }
        var switchMs = 0L
        instrumentation.runOnMainSync {
            val t = SystemClock.elapsedRealtime()
            vm.initializeChat(chatA, context)
            switchMs = SystemClock.elapsedRealtime() - t
        }
        waitFor("switch to chat A", 60_000) { vm.currentChat.value?.id == chatA }
        Thread.sleep(2_000)
        beat.stop()
        Log.i(tag, "RESULT $modelName switch mid-reply: initializeChat ${switchMs} ms, longest main gap ${beat.longestGap.get()} ms")
        waitFor("old reply to stop", 60_000) { !vm.isLoading.value }
        send(vm, "Say goodbye in one word.")
        val switchLoads = loadLines()
        Log.i(tag, "RESULT $modelName send after switch: loads=${switchLoads.size} $switchLoads")

        var unloadGap = -1L
        if (liteRt) {
            val unloadBeat = Heartbeat().also { it.start() }
            instrumentation.runOnMainSync { vm.unloadModel() }
            waitFor("unload", 60_000) { app.inferenceService.getCurrentlyLoadedModel() == null && !vm.isLoadingModel.value }
            Thread.sleep(500)
            unloadBeat.stop()
            unloadGap = unloadBeat.longestGap.get()
            Log.i(tag, "RESULT $modelName unload: longest main gap $unloadGap ms")
        }

        runBlocking { app.chatRepository.deleteChat(chatA); app.chatRepository.deleteChat(chatB) }
        runBlocking { app.inferenceService.unloadModel() }

        assertEquals("$modelName reloaded on send", 0, sendLoads.size)
        assertEquals("$modelName reloaded in a new chat", 0, newChatLoads.size)
        assertEquals("$modelName reloaded after a chat switch", 0, switchLoads.size)
        assertTrue("$modelName chat switch held the main thread ${beat.longestGap.get()} ms", beat.longestGap.get() < 1_000)
        if (liteRt) assertTrue("$modelName unload held the main thread $unloadGap ms", unloadGap < 1_000)
    }

    @Test fun ggufChatNeverReloads() = scenario("LFM-2.5 1.2B Instruct (Q4_0)", liteRt = false)

    @Test fun liteRtLmChatNeverReloads() = scenario("Gemma-3 1B (INT4, 4k)", liteRt = true)

    /** The app's own downloader fetches [model] if its file is not on this phone (never pushed from the host). */
    private suspend fun ensureOnPhone(model: LLMModel, present: () -> Boolean) {
        if (present()) return
        io.ktor.client.HttpClient(io.ktor.client.engine.android.Android).use { client ->
            com.llmhub.llmhub.data.ModelDownloader(client, context).downloadModel(model).collect { }
        }
    }

    /**
     * NPU ceiling probe. `-e npu_model "<catalog name>"` (default Granite 4.0 H-Tiny Q4_0), `-e npu_projector "<name>"`
     * (loaded with vision on), and either `-e npu_layers N` or `-e npu_bytes B` (the layers covering B bytes of the
     * model plus projector files). `-e npu_context N` sets the context (default 4096, AI Chat's): its cache takes NPU
     * memory too. Loads on the NPU without the app's cap and answers one prompt.
     */
    @Test fun npuLayersProbe() {
        val args = InstrumentationRegistry.getArguments()
        probe(args.getString("npu_model") ?: "Granite 4.0 H-Tiny (Q4_0)", args.getString("npu_projector"),
            args.getString("npu_layers")?.toIntOrNull(), args.getString("npu_bytes")?.toLongOrNull())
    }

    /**
     * Size sweep for device farms: `-e npu_sweep "<model>/<projector or empty>/<bytes>,<bytes>,..."`. Step N loads at the
     * N-th size; each step is its own test, so a native NPU crash fails only that step.
     */
    @Test fun npuSweep1() = sweepStep(0)
    @Test fun npuSweep2() = sweepStep(1)
    @Test fun npuSweep3() = sweepStep(2)
    @Test fun npuSweep4() = sweepStep(3)
    @Test fun npuSweep5() = sweepStep(4)
    @Test fun npuSweep6() = sweepStep(5)

    private fun sweepStep(i: Int) {
        val parts = (InstrumentationRegistry.getArguments().getString("npu_sweep") ?: return).split("/")
        val bytes = parts.getOrNull(2)?.split(",")?.getOrNull(i)?.trim()?.toLongOrNull() ?: return
        Log.i(tag, "RESULT sweep step ${i + 1} soc=${android.os.Build.SOC_MODEL} bytes=$bytes")
        probe(parts[0], parts.getOrNull(1)?.takeIf { it.isNotBlank() }, null, bytes)
    }

    private fun probe(modelName: String, projectorName: String?, layersArg: Int?, bytesArg: Long?) = runBlocking {
        val model = model(modelName)
        val projector = projectorName?.let { model(it) }
        fun onPhone(m: LLMModel) = java.io.File(context.filesDir, "models").walkTopDown().any { it.isFile && it.name == m.localFileName() }
        ensureOnPhone(model) { onPhone(model) }
        projector?.let { p -> ensureOnPhone(p) { onPhone(p) } }
        val total = GgufLayerLimits.forModel(context, model) ?: error("${model.name} not on the phone")
        val modelBytes = java.io.File(context.filesDir, "models").walkTopDown().first { it.name == model.localFileName() }.length()
        val projBytes = projector?.let { p -> java.io.File(context.filesDir, "models").walkTopDown().first { it.name == p.localFileName() }.length() } ?: 0L
        val layers = layersArg
            ?: bytesArg?.let { b -> (total.toLong() * b / (modelBytes + projBytes)).toInt().coerceAtMost(total) }
            ?: return@runBlocking
        val contextTokens = InstrumentationRegistry.getArguments().getString("npu_context")?.toIntOrNull() ?: 4096
        Log.i(tag, "RESULT probe ${model.name} layers=$layers/$total context=$contextTokens model=$modelBytes proj=$projBytes")
        val service = app.inferenceService
        clearLog()
        service.setGenerationParameters(256, null, null, null, layers, null, contextTokens)
        assertTrue("NPU load failed", service.loadModel(model, LlmBackend.GPU, projector == null, true, "dev0"))
        val reply = StringBuilder()
        service.generateResponseStreamWithSession("Name the capital of France in one word.", model, "npu-probe", webSearchEnabled = false)
            .collect { reply.append(it) }
        val mapped = shell("logcat -d").lines().mapNotNull { Regex("HTP0 model buffer size = *([0-9.]+) MiB").find(it)?.groupValues?.get(1)?.toDoubleOrNull() }.sum()
        Log.i(tag, "RESULT probe ${model.name} layers=$layers htp0MiB=$mapped reply=${reply.toString().take(60)}")
        service.resetChatSession("npu-probe")
        service.unloadModel()
    }

    @Test fun npuLoadCapsLayersOver3Gb() = runBlocking {
        val model = model("Granite 4.0 H-Tiny (Q4_0)")
        val total = GgufLayerLimits.forModel(context, model)
        assertTrue("Granite is not downloaded", total != null)
        // AI Chat's default context: its cache takes NPU memory too, and without a context size the load uses only 512.
        val contextTokens = 4096
        val cap = GgufLayerLimits.npuLoadSize(context, model, withProjector = false)!!.layerCap(total!!, contextTokens)
        Log.i(tag, "RESULT granite layers=$total cap=$cap")
        clearLog()
        val service = app.inferenceService
        service.setGenerationParameters(256, null, null, null, 999, null, contextTokens)
        assertTrue("NPU load failed", service.loadModel(model, LlmBackend.GPU, true, true, "dev0"))
        val line = shell("logcat -d -v brief -s LlamaCppFallback:I").lines().firstOrNull { "Loading 'Granite" in it }.orEmpty()
        Log.i(tag, "RESULT granite load line: $line")
        val chatId = "npu-cap-test"
        val reply = StringBuilder()
        service.generateResponseStreamWithSession("Name the capital of France in one word.", model, chatId, webSearchEnabled = false)
            .collect { reply.append(it) }
        Log.i(tag, "RESULT granite NPU reply: ${reply.toString().take(120)}")
        service.resetChatSession(chatId)
        service.unloadModel()
        assertTrue("Load did not use the capped layer count: $line", "layers=$cap " in line)
        assertTrue("No reply on the NPU", reply.isNotBlank())
    }
}
