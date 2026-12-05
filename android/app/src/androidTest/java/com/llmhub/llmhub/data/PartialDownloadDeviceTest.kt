package com.llmhub.llmhub.data

import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import io.ktor.client.HttpClient
import io.ktor.client.engine.android.Android
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Opt-in device check of ModelDownloader's partial files: a download writes <file>.part and takes the model's file
 * name only when complete, so a projector that is still downloading is not "downloaded" (hasDownloadedVisionProjector,
 * the vision toggle's check). Downloads the LFM3 VL 2B Q8_0 projector (203 MB): stops it partway, checks, resumes it,
 * checks again, then deletes it. Logcat tag PartialDownload.
 */
class PartialDownloadDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
    private val projector = ModelData.models.first { it.name == "LFM3 VL 2B (Vision Projector, Q8_0)" }
    private val visionModel = ModelData.models.first { it.name == "LFM3 VL 2B (Q4_0)" }

    @Test fun projectorCountsOnlyWhenComplete() = runBlocking {
        val final = File(modelsDir, projector.localFileName())
        val part = final.partialDownload()
        check(!final.exists()) { "The projector is already on the device; this test would delete it" }
        val downloader = ModelDownloader(HttpClient(Android), context)
        try {
            // Stop after about 30 MB.
            downloader.downloadModel(projector).takeWhile { it.downloadedBytes < 30L shl 20 }.collect()
            Log.i(TAG, "STOPPED part=${part.exists()} ${part.length()} B final=${final.exists()} " +
                "projectorReady=${visionModel.hasDownloadedVisionProjector(context)} listed=${projector.localDownloadState(context).isDownloaded}")
            assertTrue("A stopped download stays in the .part file", part.exists() && part.length() > 0)
            assertFalse("A stopped download has no final file", final.exists())
            assertFalse("A partial projector is not downloaded", visionModel.hasDownloadedVisionProjector(context))
            assertFalse("A partial projector is not listed as downloaded", projector.localDownloadState(context).isDownloaded)

            val resumedFrom = part.length()
            val last = downloader.downloadModel(projector).let { flow -> var s: DownloadStatus? = null; flow.collect { s = it }; s }
            Log.i(TAG, "RESUMED from $resumedFrom B, last=$last part=${part.exists()} final=${final.exists()} ${final.length()} B " +
                "projectorReady=${visionModel.hasDownloadedVisionProjector(context)} listed=${projector.localDownloadState(context).isDownloaded}")
            assertFalse("A finished download leaves no .part file", part.exists())
            assertEquals("The finished file is complete", projector.sizeBytes, final.length())
            assertTrue("A finished projector is downloaded", visionModel.hasDownloadedVisionProjector(context))
            assertTrue("A finished projector is listed as downloaded", projector.localDownloadState(context).isDownloaded)
        } finally {
            final.delete()
            part.delete()
        }
    }

    companion object {
        private const val TAG = "PartialDownload"
    }
}
