package com.llmhub.llmhub.videogen

import android.app.Application
import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.viewmodels.VideoGeneratorViewModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Unload while the native model is busy (Play vitals 4.7.2: SIGABRT in SdCppNative.nativeFree,
 * GGML_ASSERT(!graph_active_), after an Unload tap during a generation). Uses a video model that is already
 * downloaded in the app (default: the sd.cpp "Q4_0" build; `-e model NAME_PART`) and never downloads or deletes
 * anything. Before the fix the process aborted; now Unload must wait for the native call and free the model.
 */
@RunWith(AndroidJUnit4::class)
class VideoGeneratorUnloadDeviceTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val app = instrumentation.targetContext.applicationContext as Application
    private val pick = InstrumentationRegistry.getArguments().getString("model") ?: "Q4_0"

    @Test
    fun unloadDuringGenerationWaitsAndFrees() = withViewModel { vm ->
        main { vm.prompt = "A red fox trots through fresh snow at sunrise" }
        main { vm.generate() }
        // Unload once the sampler is inside a native denoising call.
        awaitTrue("denoising", 15 * 60_000L) { vm.progress.value is VideoGenProgress.Denoising }
        log("denoising started: ${vm.progress.value}")
        main { vm.unloadModel() }
        main { assertTrue("busy while unloading", vm.isBusy && vm.isUnloading) }
        awaitTrue("unload finished", 10 * 60_000L) { !vm.isBusy }
        assertNull("model freed", vm.loadedModel.value)
        assertNull("no result from the cancelled run", vm.result)
        log("unload during generation: OK")
    }

    @Test
    fun unloadDuringLoadWaitsAndFrees() = withViewModel { vm ->
        main { vm.loadModel() }
        awaitTrue("loading", 60_000L) { vm.isLoading }
        main { vm.unloadModel() }
        awaitTrue("unload finished", 10 * 60_000L) { !vm.isBusy }
        assertNull("model freed", vm.loadedModel.value)
        log("unload during load: OK")
    }

    @Test
    fun unloadIdleModelFrees() = withViewModel { vm ->
        main { vm.loadModel() }
        awaitTrue("loaded", 10 * 60_000L) { !vm.isBusy }
        assertNotNull("model loaded", vm.loadedModel.value)
        main { vm.unloadModel() }
        awaitTrue("unload finished", 60_000L) { !vm.isBusy }
        assertNull("model freed", vm.loadedModel.value)
        // A second tap while nothing is loaded is a no-op.
        main { vm.unloadModel() }
        awaitTrue("second unload finished", 60_000L) { !vm.isBusy }
        log("idle unload: OK")
    }

    private fun withViewModel(block: (VideoGeneratorViewModel) -> Unit) {
        val prefs = app.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val savedLastModel = prefs.getString("last_model", null)
        lateinit var vm: VideoGeneratorViewModel
        main { vm = VideoGeneratorViewModel(app) }
        try {
            val model = vm.availableModels.value.orEmpty().firstOrNull { pick in it.name }
            assertNotNull("no downloaded video model containing '$pick'", model)
            main { vm.selectModel(model) }
            assertEquals(model!!.name, vm.selectedModel?.name)
            log("model ${model.name} backend ${vm.selectedBackend}")
            block(vm)
        } finally {
            main { if (vm.isBusy) vm.cancel() }
            awaitTrue("idle at the end", 10 * 60_000L) { !vm.isBusy }
            vm.engine.unload()
            prefs.edit().putString("last_model", savedLastModel).apply()
        }
    }

    private fun main(action: () -> Unit) = instrumentation.runOnMainSync(action)

    private fun awaitTrue(what: String, timeoutMs: Long, condition: () -> Boolean) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (true) {
            var done = false
            main { done = condition() }
            if (done) return
            assertFalse("timed out waiting for $what", SystemClock.elapsedRealtime() > deadline)
            SystemClock.sleep(200)
        }
    }

    private fun log(message: String) = Log.i(TAG, message)

    private companion object {
        const val TAG = "VideoUnloadTest"
        const val PREFS = "video_generator_prefs"
    }
}
