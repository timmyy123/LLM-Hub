package com.llmhub.llmhub.inference

import android.os.Build
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.localFileName
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The RAM rules on a real phone: the nominal RAM the app derives, the dense families listed only from 16 GB, Mistral 5 Nano from 12 GB,
 * and Phi-4 Mini's GPU (offered from 12 GB; below that a GPU request runs on the CPU). Results in logcat (RamRules).
 */
class RamRulesDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun rules() {
        val nominal = DeviceInfo.nominalRamGB()
        val phi = ModelData.models.first { it.name == "Phi-4 Mini (INT8, 4k)" }
        val dense = ModelData.models.filter { m -> listOf("Gemma-4 12B", "Gemma-4 31B", "Granite 4.2 30B", "Muse Glimmer 30B", "Muse Glimmer 1.5 30B").any { m.name.startsWith(it) } }
        Log.i(TAG, "DEVICE ${Build.MODEL} soc=${Build.SOC_MODEL} reported=${DeviceInfo.totalRamBytes / (1024.0 * 1024 * 1024)} GiB nominal=$nominal GB")
        Log.i(TAG, "RESULT phi4 GPU offered=${DeviceInfo.offersGpu(phi)} dense models listed=${dense.size}")
        assertTrue("nominal RAM unknown", nominal > 0)
        assertEquals(nominal > 8, DeviceInfo.offersGpu(phi))
        assertEquals(nominal >= 16, dense.isNotEmpty())
        assertEquals("Mistral 5 Nano is listed from 12 GB", nominal >= 12, ModelData.models.any { it.name.startsWith("Mistral 5 Nano") })
    }

    /** Phi-4 Mini with a GPU request, as a GPU choice saved earlier would load it. */
    @Test fun phi4GpuRequest() = runBlocking {
        val phi = ModelData.models.first { it.name == "Phi-4 Mini (INT8, 4k)" }
        val file = File(File(context.filesDir, "models").apply { mkdirs() }, phi.localFileName())
        // The phone downloads the catalog file itself into the app's models folder (resuming), checked by size.
        var attempt = 0
        while (file.length() != phi.sizeBytes) {
            try {
                val conn = java.net.URL(phi.url).openConnection() as java.net.HttpURLConnection
                conn.connectTimeout = 30_000; conn.readTimeout = 60_000
                if (file.length() > 0) conn.setRequestProperty("Range", "bytes=${file.length()}-")
                val append = conn.responseCode == 206
                conn.inputStream.use { input -> java.io.FileOutputStream(file, append).use { input.copyTo(it, 1 shl 20) } }
            } catch (e: Exception) {
                if (++attempt >= 5) throw e
            }
        }
        val service = UnifiedInferenceService(context)
        try {
            assertTrue(service.loadModel(phi, LlmBackend.GPU, null))
            val backend = service.getCurrentlyLoadedBackend()
            val reply = service.generateResponse("What is the capital of France? Answer in one word.", phi)
            Log.i(TAG, "RESULT phi4 GPU request loaded on $backend, reply ${reply.take(60).replace("\n", " ")}")
            assertEquals(if (DeviceInfo.nominalRamGB() > 8) LlmBackend.GPU else LlmBackend.CPU, backend)
            assertTrue(reply.contains("Paris", ignoreCase = true))
        } finally {
            service.unloadModel()
        }
    }

    private companion object { const val TAG = "RamRules" }
}
