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

    private fun model(name: String): LLMModel = ModelData.models.first { it.name == name }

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

    /** `-e npu_layers N`: load Granite on the NPU with exactly N layers (no cap check) to find what the NPU maps. */
    @Test fun npuLayersProbe() = runBlocking {
        val layers = InstrumentationRegistry.getArguments().getString("npu_layers")?.toIntOrNull() ?: return@runBlocking
        val model = model("Granite 4.0 H-Tiny (Q4_0)")
        val service = app.inferenceService
        service.setGenerationParameters(256, null, null, null, layers, null, null)
        Log.i(tag, "RESULT probe layers=$layers total=${GgufLayerLimits.forModel(context, model)}")
        assertTrue("NPU load failed", service.loadModel(model, LlmBackend.GPU, true, true, "dev0"))
        val reply = StringBuilder()
        service.generateResponseStreamWithSession("Name the capital of France in one word.", model, "npu-probe", webSearchEnabled = false)
            .collect { reply.append(it) }
        Log.i(tag, "RESULT probe layers=$layers reply=${reply.toString().take(60)}")
        service.resetChatSession("npu-probe")
        service.unloadModel()
    }

    @Test fun npuLoadCapsLayersOver3Gb() = runBlocking {
        val model = model("Granite 4.0 H-Tiny (Q4_0)")
        val total = GgufLayerLimits.forModel(context, model)
        assertTrue("Granite is not downloaded", total != null)
        val cap = GgufLayerLimits.npuLayerCap(context, model, total!!, withProjector = false)
        Log.i(tag, "RESULT granite layers=$total cap=$cap")
        clearLog()
        val service = app.inferenceService
        service.setGenerationParameters(256, null, null, null, 999, null, null)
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
