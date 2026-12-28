package com.llmhub.llmhub.videogen

/** Loads libllmhub_sdcpp.so (:sdcpp) for imported checkpoints; its functions are declared in SdCppImageNative. */
internal object SdCppNative {
    @Volatile
    private var loaded = false

    @Synchronized
    fun ensureLoaded() {
        if (!loaded) {
            // libllmhub_sdcpp is built for armv8.2-a with dotprod/fp16 (see :sdcpp); older cores would SIGILL.
            val features = runCatching { java.io.File("/proc/cpuinfo").readText() }.getOrDefault("")
            if (!features.contains("asimddp")) {
                throw UnsupportedOperationException("Imported checkpoints need an ARMv8.2 CPU with dot-product support")
            }
            System.loadLibrary("llmhub_sdcpp")
            loaded = true
        }
    }
}
