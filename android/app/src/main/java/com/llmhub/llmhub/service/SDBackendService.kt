package com.llmhub.llmhub.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import com.llmhub.llmhub.R
import com.google.android.play.core.assetpacks.AssetPackManager
import com.google.android.play.core.assetpacks.AssetPackManagerFactory
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit

/**
 * Background service for the NPU upscalers (Image Upscaler).
 * Based on local-dream's BackendService architecture
 *
 * Runs libstable_diffusion_core.so in upscaler mode as a native process that serves
 * an HTTP API on localhost:8081. Image generation models are not run here.
 */
class SDBackendService : Service() {
    
    private val TAG = "SDBackendService"
    private val CHANNEL_ID = "sd_backend_channel"
    private val NOTIFICATION_ID = 2001
    private val EXECUTABLE_NAME = "libstable_diffusion_core.so"
    private val RUNTIME_DIR = "runtime_libs"
    
    private var backendProcess: Process? = null
    private lateinit var runtimeDir: File
    
    override fun onCreate() {
        super.onCreate()
        Log.i(TAG, "SDBackendService created")
        createNotificationChannel()
        prepareRuntimeDir()
    }
    
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        Log.i(TAG, "SDBackendService started: action=${intent?.action}")

        // Stop arrives through startService, often after the app went to the background, where
        // startForeground throws ForegroundServiceStartNotAllowedException (4.6.5, Android 17).
        if (intent?.action == ACTION_STOP) {
            stopBackend()
            return START_NOT_STICKY
        }

        startForeground(NOTIFICATION_ID, createNotification("Initializing..."))
        
        when (intent?.action) {
            ACTION_START_UPSCALER -> {
                if (startUpscalerBackend()) {
                    updateNotification("Upscaler Ready")
                } else {
                    updateNotification("Upscaler Failed")
                    stopSelf()
                }
            }
        }
        
        return START_NOT_STICKY
    }
    
    override fun onBind(intent: Intent?): IBinder? = null

    // Android 15+ caps dataSync services per day; after onTimeout the service has seconds to stop or the
    // app is killed (ForegroundServiceDidNotStopInTimeException, 4.5.8). onDestroy stops the backend.
    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "Foreground service time limit reached, stopping")
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        Log.i(TAG, "SDBackendService destroyed")
        stopBackend()
        super.onDestroy()
    }
    
    /**
     * Extract QNN runtime libraries from asset pack to filesDir
     * This must be done because assets are read-only and libraries need execute permission
     */
    private fun prepareRuntimeDir() {
        if (com.llmhub.llmhub.data.DeviceInfo.needsQairtForQnn()) {
            // Hexagon v85: the QNN 2.28 pack cannot drive this HTP. The QAIRT 2.52 runtime runs the same
            // context binaries (tested on an 8 Elite Gen 6: SD1.5 8gen2, SDXL and Anima 8gen3, the upscaler 8gen2).
            runtimeDir = com.llmhub.llmhub.data.QairtRuntime.stage(this)
            Log.i(TAG, "Runtime directory (QAIRT ${com.llmhub.llmhub.data.QairtRuntime.VERSION}): ${runtimeDir.absolutePath}")
            return
        }
        try {
            runtimeDir = File(filesDir, RUNTIME_DIR).apply {
                if (!exists()) {
                    mkdirs()
                }
            }
            
            // Get QNN asset pack path (install-time delivery, available immediately)
            val assetPackManager = AssetPackManagerFactory.getInstance(this)
            val packLocations = assetPackManager.packLocations
            val qnnPackPath = packLocations["qnn_pack"]?.assetsPath()
            
            if (qnnPackPath != null) {
                val qnnDir = File(qnnPackPath)
                // Asset pack root contains the assets directly
                val qnnLibsDir = File(qnnDir, "qnnlibs")
                
                if (qnnLibsDir.exists() && qnnLibsDir.isDirectory) {
                    val qnnLibs = qnnLibsDir.listFiles() ?: emptyArray()
                    Log.i(TAG, "Found ${qnnLibs.size} QNN libraries in asset pack")
                    
                    qnnLibs.forEach { sourceFile ->
                        val targetFile = File(runtimeDir, sourceFile.name)
                        
                        // Check if we need to copy (file doesn't exist or size mismatch)
                        val needsCopy = !targetFile.exists() || targetFile.length() != sourceFile.length()
                        
                        if (needsCopy) {
                            sourceFile.inputStream().use { input ->
                                targetFile.outputStream().use { output ->
                                    input.copyTo(output)
                                }
                            }
                            
                            // Set permissions
                            targetFile.setReadable(true, true)
                            targetFile.setExecutable(true, true)
                            
                            Log.d(TAG, "Extracted: ${sourceFile.name}")
                        }
                    }
                } else {
                    Log.w(TAG, "QNN libs directory not found in asset pack, falling back to assets")
                    extractQnnLibsFromAssets()
                }
            } else {
                Log.w(TAG, "QNN asset pack not found, falling back to assets")
                extractQnnLibsFromAssets()
            }
            
            runtimeDir.setReadable(true, true)
            runtimeDir.setExecutable(true, true)
            
            Log.i(TAG, "Runtime directory prepared: ${runtimeDir.absolutePath}")
            
        } catch (e: Exception) {
            Log.e(TAG, "Failed to prepare runtime directory", e)
            throw RuntimeException("Failed to prepare runtime directory", e)
        }
    }
    
    private fun extractQnnLibsFromAssets() {
        // Fallback: Extract QNN libraries from app assets (backward compatibility)
        val qnnLibs = assets.list("qnnlibs") ?: emptyArray()
        Log.i(TAG, "Found ${qnnLibs.size} QNN libraries in app assets (fallback)")
        
        qnnLibs.forEach { fileName ->
            val targetFile = File(runtimeDir, fileName)
            
            // Check if we need to copy (file doesn't exist or size mismatch)
            val needsCopy = !targetFile.exists() || run {
                val assetSize = assets.open("qnnlibs/$fileName").use { it.available().toLong() }
                targetFile.length() != assetSize
            }
            
            if (needsCopy) {
                assets.open("qnnlibs/$fileName").use { input ->
                    targetFile.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }
                
                // Set permissions
                targetFile.setReadable(true, true)
                targetFile.setExecutable(true, true)
                
                Log.d(TAG, "Extracted: $fileName")
            }
        }
    }
    
    /**
     * Build environment variables for the backend process
     */
    private fun buildEnvironment(): MutableMap<String, String> {
        val env = mutableMapOf<String, String>()
        
        val systemLibPaths = listOf(
            runtimeDir.absolutePath,
            "/system/lib64",
            "/vendor/lib64",
            "/vendor/lib64/egl"
        ).joinToString(":")
        
        env["LD_LIBRARY_PATH"] = systemLibPaths
        env["DSP_LIBRARY_PATH"] = runtimeDir.absolutePath
        
        return env
    }
    
    /**
     * Monitor backend process output
     * Logs all stdout/stderr from the native process
     */
    private fun startMonitorThread() {
        Thread {
            try {
                backendProcess?.let { process ->
                    process.inputStream.bufferedReader().use { reader ->
                        var line: String?
                        while (reader.readLine().also { line = it } != null) {
                            Log.i(TAG, "Backend: $line")
                        }
                    }
                    
                    val exitCode = process.waitFor()
                    Log.w(TAG, "Backend process exited with code: $exitCode")
                }
            } catch (e: java.io.InterruptedIOException) {
                Log.i(TAG, "Monitor thread interrupted during backend shutdown")
            } catch (e: Exception) {
                Log.e(TAG, "Monitor thread error", e)
            }
        }.apply {
            isDaemon = true
            name = "SD-Backend-Monitor"
            start()
        }
    }
    
    /**
     * Stop the backend process
     */
    private fun stopBackend() {
        Log.i(TAG, "Stopping backend")
        
        backendProcess?.let { process ->
            try {
                // Try graceful shutdown first
                process.destroy()
                
                // Wait up to 5 seconds for graceful shutdown
                if (!process.waitFor(5, TimeUnit.SECONDS)) {
                    Log.w(TAG, "Force killing backend process")
                    process.destroyForcibly()
                }
                
                Log.i(TAG, "Backend stopped with exit code: ${process.exitValue()}")
                
            } catch (e: Exception) {
                Log.e(TAG, "Error stopping backend", e)
            } finally {
                backendProcess = null
            }
        }
        
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun startUpscalerBackend(): Boolean {
        try {
            val nativeDir = applicationInfo.nativeLibraryDir
            val executable = File(nativeDir, EXECUTABLE_NAME)
            if (!executable.exists()) return false

            val command = listOf(
                executable.absolutePath,
                "--upscaler_mode",
                "--lib_dir", runtimeDir.absolutePath,
                "--port", "8081"
            )
            val env = buildEnvironment()

            Log.d(TAG, "Upscaler command: ${command.joinToString(" ")}")

            val processBuilder = ProcessBuilder(command).apply {
                directory(File(nativeDir))
                redirectErrorStream(true)
                environment().putAll(env)
            }
            backendProcess = processBuilder.start()
            startMonitorThread()
            Log.i(TAG, "Upscaler backend started successfully")
            return true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to start upscaler backend", e)
            return false
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "SD Backend Service",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Stable Diffusion inference backend"
                setShowBadge(false)
            }
            
            val notificationManager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            notificationManager.createNotificationChannel(channel)
        }
    }
    
    private fun createNotification(contentText: String): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Image Generation")
            .setContentText(contentText)
            .setSmallIcon(R.drawable.ic_notification)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setOngoing(true)
            .build()
    }
    
    private fun updateNotification(contentText: String) {
        val notification = createNotification(contentText)
        val notificationManager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        notificationManager.notify(NOTIFICATION_ID, notification)
    }
    
    companion object {
        const val ACTION_STOP = "com.llmhub.llmhub.SD_BACKEND_STOP"
        const val ACTION_START_UPSCALER = "com.llmhub.llmhub.SD_BACKEND_START_UPSCALER"
        
        fun stop(context: Context) {
            val intent = Intent(context, SDBackendService::class.java).apply {
                action = ACTION_STOP
            }
            // In the background Android refuses to start a service that isn't running; then there is nothing to stop.
            try {
                context.startService(intent)
            } catch (e: IllegalStateException) {
                Log.w("SDBackendService", "Backend service not running, nothing to stop: ${e.message}")
            }
        }

        fun startUpscaler(context: Context) {
            val intent = Intent(context, SDBackendService::class.java).apply {
                action = ACTION_START_UPSCALER
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }
    }
}
