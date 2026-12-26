import java.util.Properties
import java.io.FileInputStream
import java.io.ByteArrayOutputStream
import java.net.URI
import java.nio.file.FileSystems
import java.nio.file.Files

// Load local.properties at the top-level so it's available everywhere
val localProperties = Properties()
val localPropertiesFile = rootProject.file("local.properties")
if (localPropertiesFile.exists()) {
    localProperties.load(FileInputStream(localPropertiesFile))
}

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.ksp)
}

android {
    namespace = "com.llmhub.llmhub"
    compileSdk = 37
    ndkVersion = "29.0.13113456"

    defaultConfig {
        applicationId = "app.llmhub"
        minSdk = 27
        targetSdk = 37
        versionCode = 207
        versionName = "1.7.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        val debugPremium: Boolean = localProperties.getProperty("DEBUG_PREMIUM", "false").toBoolean()
        buildConfigField("Boolean", "DEBUG_PREMIUM", "$debugPremium")


        // Enable 16KB page size support for Android 15+ compatibility
        // Required for Google Play Store submission starting Nov 1st, 2025
        ndk {
            // Only package arm64-v8a — excludes x86/x86_64/armeabi-v7a slices from all dependency AARs (~150 MB saved).
            abiFilters += setOf("arm64-v8a")
            // This helps with alignment but ultimate fix requires library maintainers
            // to rebuild native libraries with 16KB alignment
            debugSymbolLevel = "FULL"
        }
        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DANDROID_STL=c++_static",
                    "-DPOCKET_ONNX_DIR=${layout.buildDirectory.dir("generated/pocket-onnx").get().asFile.absolutePath}"
                )
            }
        }
    }
    
    // Specify supported locales to ensure proper resource loading
    // Note: Indonesian uses both "id" (modern) and "in" (legacy) for maximum compatibility
    androidResources {
        localeFilters += listOf("en", "es", "pt", "de", "fr", "ru", "it", "tr", "pl", "ar", "ja", "id", "in", "ko", "fa", "he", "iw", "hi", "uk", "zh", "nl", "da", "th", "vi", "b+zh+Hant", "cs", "hu", "ro", "ms", "b+fil", "sv", "kk", "el", "nb", "bg", "ka", "fi", "ur", "sk", "pt-rPT")
    }

    buildTypes {
        release {
            // Enable R8 code shrinking and obfuscation to meet Google Play's 25% threshold
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // Strip native debug symbols for release builds to reduce native library sizes.
            ndk {
                debugSymbolLevel = "NONE"
            }
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    kotlin {
        compilerOptions {
            jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_11
        }
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    sourceSets {
        getByName("main") {
            // QAIRT 2.53 libs extracted by extractLitertQnnLibs. Kept out of jniLibs because
            // packaging excludes libQnn*.so (those names are also shipped, older, via assets).
            assets.srcDir(layout.buildDirectory.dir("generated/qnnlibs_litert_assets").get().asFile)
        }
    }
    composeOptions {
        kotlinCompilerExtensionVersion = "1.5.0"
    }
    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
            // Exclude common duplicate license and metadata files from dependencies (e.g., Flexmark)
            excludes += "META-INF/LICENSE-LGPL-3.txt"
            excludes += "META-INF/LICENSE-LGPL-3.0.txt"
            excludes += "META-INF/LICENSE*"
            excludes += "META-INF/DEPENDENCIES"
            excludes += "META-INF/DEPENDENCIES.txt"
            excludes += "META-INF/NOTICE"
            excludes += "META-INF/NOTICE.txt"
            excludes += "META-INF/LICENSE.txt"
            // Avoid duplicate Kotlin module descriptors
            excludes += "META-INF/*.kotlin_module"
            // Exclude duplicate protobuf .proto files
            excludes += "google/protobuf/*.proto"
        }
        // Configure JNI libraries packaging
        // useLegacyPackaging = true is REQUIRED because SDBackendService uses ProcessBuilder
        // to execute libstable_diffusion_core.so as a standalone process, which needs the
        // library extracted to disk (not compressed in APK)
        jniLibs {
            useLegacyPackaging = true
            // Note: strip native debug symbols via release.ndk.debugSymbolLevel = "NONE"
            // Some AGP APIs around keepDebugSymbols vary by AGP version; avoid using
            // keepDebugSymbols to preserve compatibility across AGP releases.

            // Pick only the architecture we need to reduce size and alignment issues
            pickFirsts += setOf("**/libonnxruntime.so")
            // libLiteRt.so: our build in src/main/jniLibs wins over the one in litert-ynnpack (see that dependency below).
            pickFirsts += setOf("**/libLiteRt.so")
            // localagents-rag ships these with its other classes; the app only uses GeckoEmbeddingModel,
            // whose libgecko_embedding_model_jni.so needs none of them.
            excludes += setOf(
                "**/libgemma_embedding_model_jni.so",
                "**/libtext_chunker_jni.so",
                "**/libsqlite_vector_store_jni.so",
            )
            // Exclude DeepSeek OCR library to avoid 16KB page alignment issues
            excludes += setOf("**/libdeepseek-ocr.so")
            // QNN runtime libraries are delivered separately (assets/qnnlibs_litert); keep any copy a
            // dependency brings out of the APK.
            excludes += setOf(
                "**/libQnnHtp*.so",
                "**/libQnnHtpPrepare.so",
                "**/libQnnDsp*.so",
                "**/libQnnSystem.so",
                "**/libQnnCpu.so",
                "**/libQnnGpu.so",
                "**/libPlatformValidatorShared.so",
                "**/libCalculator_skel.so",
                "**/libcalculator.so",
                "**/libhta_hexagon_runtime_qnn.so",
                "**/libhta_hexagon_runtime_snpe.so",
                "**/libNetRunDirect*.so"
            )
        }
    }
    
    lint {
        lintConfig = file("lint.xml")
    }

    // Prevent Play Store from removing unused language resources when generating app bundles.
    // This ensures all supported languages packaged in `resourceConfigurations` remain
    // available at runtime for per-app locale switching (AppCompat per-app locales).
    bundle {
        language {
            // Keep all languages in the base APK rather than splitting them into configuration-specific
            // APKs. When enabled, Play may remove some language resources from the installed split
            // APK which prevents runtime calls to update the app locale from finding translations.
            enableSplit = false
        }
        // Hexagon NPU libraries go only to the Snapdragons of each Hexagon version (hexagon_pack).
        deviceTargetingConfig = file("device_targeting_config.xml")
        deviceGroup {
            enableSplit = true
            defaultGroup = "other"
        }
    }

    // Per-chip Hexagon libraries (QAIRT skels/stubs, llama.cpp HTP kernels), App Bundles only.
    assetPacks += mutableSetOf(":hexagon_pack")

}

// Patch 4KB-aligned .so files from dependencies to 16KB page alignment.
// Android enforces 16KB alignment on API 35+ devices. We patch the PT_LOAD p_align field in
// the ELF program headers directly — this is safe because p_align is advisory metadata only;
// the actual file/memory layout is unchanged. patchelf does the same thing.
//
// Strategy: hook AFTER each merge task so we patch the exact files Gradle will package into the APK.
// We also patch the gradle transforms cache so incremental builds stay patched.

val elfPatchScript = """
import struct, os, sys

def patch_elf_pt_load_alignment(path, target_align=0x4000):
    with open(path, 'rb') as f:
        data = bytearray(f.read())
    if data[:4] != b'\x7fELF':
        return 0
    ei_class = data[4]
    if ei_class != 2:  # Not ELF64
        return 0
    e_phoff = struct.unpack_from('<Q', data, 32)[0]
    e_phentsize = struct.unpack_from('<H', data, 54)[0]
    e_phnum = struct.unpack_from('<H', data, 56)[0]
    patched = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type = struct.unpack_from('<I', data, off)[0]
        if p_type == 1:  # PT_LOAD
            p_align = struct.unpack_from('<Q', data, off + 48)[0]
            if 0 < p_align < target_align:
                struct.pack_into('<Q', data, off + 48, target_align)
                patched += 1
    if patched > 0:
        with open(path, 'wb') as f:
            f.write(data)
    return patched

total = 0
for search_dir in sys.argv[1:]:
    if not os.path.exists(search_dir):
        continue
    for root, dirs, files in os.walk(search_dir):
        for name in files:
            if name.endswith('.so'):
                path = os.path.join(root, name)
                n = patch_elf_pt_load_alignment(path)
                if n > 0:
                    print(f'Patched {n} PT_LOAD segment(s): {name}')
                    total += n
print(f'Total: {total} segment(s) patched for 16KB alignment')
""".trimIndent()

fun runElfPatch(scriptFile: File, vararg dirs: String, logger: org.gradle.api.logging.Logger) {
    val args = mutableListOf("python3", scriptFile.absolutePath) + dirs.toList()
    val process = ProcessBuilder(args)
        .redirectErrorStream(true)
        .start()
    val output = process.inputStream.bufferedReader().readText()
    val exitCode = process.waitFor()
    if (output.isNotBlank()) logger.lifecycle(output)
    logger.lifecycle("ELF alignment patch complete (exit=$exitCode)")
}

// After each merge task that assembles native libs, patch the output dir in-place
tasks.configureEach {
    if (name.startsWith("merge") && (name.endsWith("JniLibFolders") || name.endsWith("NativeLibs") || name.endsWith("NativeLibs"))) {
        doLast {
            val scriptFile = File(layout.buildDirectory.get().asFile, "patch_elf_align.py")
            scriptFile.parentFile.mkdirs()
            scriptFile.writeText(elfPatchScript)

            // Patch the merged intermediates output dirs (where the APK packager reads from)
            val buildDir = layout.buildDirectory.get().asFile.absolutePath
            val intermediatesDirs = listOf(
                "$buildDir/intermediates/merged_native_libs",
                "$buildDir/intermediates/jniLibs",
                "$buildDir/intermediates/library_jni",
                "$buildDir/intermediates/stripped_native_libs"
            )
            // Also patch gradle transforms cache to keep it warm across incremental builds
            val gradleHome = System.getProperty("user.home")
            val transformsDirs = File("$gradleHome/.gradle/caches").walkTopDown()
                .maxDepth(2)
                .filter { it.isDirectory && it.name == "transforms" }
                .map { it.absolutePath }
                .toList()

            val allDirs = (intermediatesDirs + transformsDirs).toTypedArray()
            runElfPatch(scriptFile, *allDirs, logger = logger)
        }
    }
}

// The Image Generator requires full protobuf-java, not the lite version
configurations.all {
    resolutionStrategy {
        force("com.google.protobuf:protobuf-java:3.25.1")
        // Force Microsoft's ONNX Runtime version to win over any version GenieX SDK pulls in
        force("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    }
    // Exclude protobuf-javalite from all dependencies to prevent duplicate classes
    exclude(group = "com.google.protobuf", module = "protobuf-javalite")
    // litert-ynnpack (below) replaces litert; litert-gpu and tensorflow-lite still ask for litert, which holds the
    // same classes and libLiteRt.so.
    exclude(group = "com.google.ai.edge.litert", module = "litert")
}

dependencies {

    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.activity.compose)
    // Live Camera: the camera preview and the frames sent with each turn
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.ui.tooling.preview)
    implementation(libs.androidx.material3)
    
    // Material Icons Extended
    implementation(libs.androidx.material.icons.extended)
    
    // Navigation
    implementation(libs.androidx.navigation.compose)
    
    // ViewModel
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    
    // Room Database
    implementation(libs.androidx.room.runtime)
    implementation(libs.androidx.room.ktx)
    ksp(libs.androidx.room.compiler)
    
    // Networking
    implementation(libs.okhttp)
    
    // Coroutines
    implementation(libs.kotlinx.coroutines.android)
    
    // LocalBroadcastManager for service communication
    implementation("androidx.localbroadcastmanager:localbroadcastmanager:1.1.0")
    
    // DataStore for settings
    implementation("androidx.datastore:datastore-preferences:1.0.0")

    // Security (EncryptedSharedPreferences)
    // Use 1.1.0-alpha06 for MasterKey API support (replaces deprecated MasterKeys)
    implementation("androidx.security:security-crypto:1.1.0-alpha06")

    // AppCompat for per-app locale APIs
    implementation("androidx.appcompat:appcompat:1.7.0")
    
    // Image Loading
    implementation(libs.coil.compose)
    
    // JSON
    implementation(libs.gson)
    
    // Document and text file parsing
    implementation("org.apache.commons:commons-csv:1.14.1")
    
    // PDF text extraction (iText 7 Community). Only the kernel's text extractor is used; font-asian
    // keeps the predefined CJK CMaps so Chinese, Japanese and Korean PDFs still extract.
    implementation("com.itextpdf:kernel:7.2.5")
    implementation("com.itextpdf:font-asian:7.2.5")
    
    // Ktor for networking (3.x)
    implementation("io.ktor:ktor-client-android:3.6.2")
    implementation("io.ktor:ktor-client-content-negotiation:3.6.2")
    implementation("io.ktor:ktor-serialization-kotlinx-json:3.6.2")
    
    // OkHttp for SD backend communication
    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    // LTX-Video engine (stable-diffusion.cpp + Hexagon NPU runner), libllmhub_sdcpp.so
    implementation(project(":sdcpp"))

    // MediaPipe Tasks: only the audio tasks are used. Every LLM runs on LiteRT-LM or llama.cpp; the MediaPipe LLM
    // Inference API (tasks-genai) and the unused vision/text tasks were removed.
    // AudioTranscriber (Parakeet) and TextToSpeech (Kokoro, PocketTTS) tasks for .litertlm speech models.
    implementation("com.google.mediapipe:tasks-audio:1.2.3")

    // ML Kit GenAI speech recognition: system-managed on-device ASR (AICore).
    implementation("com.google.mlkit:genai-common:1.0.0-beta5")
    implementation("com.google.mlkit:genai-speech-recognition:1.0.0-alpha2")
    // ML Kit GenAI Prompt API: the system's Gemini Nano (AICore) as a chat model on devices that have it.
    implementation("com.google.mlkit:genai-prompt:1.0.0-beta5")

    // LiteRT-LM: native Kotlin API for .litertlm models (Gemma-3n, Gemma-4, etc.)
    // From 0.20.0 it no longer embeds LiteRT: liblitertlm_jni.so links libLiteRt.so from the litert-ynnpack
    // artifact below (its POM asks for litert-ynnpack and litert-gpu 2.5.0), so LiteRT-LM and the CompiledModel
    // features share one runtime and one set of NPU dispatch libraries. Keep litert-ynnpack, litert-gpu and
    // litert-npu-runtime-* on the version this release's POM names, and run EmbeddingNpuLoadDeviceTest
    // and ParakeetNpuProbeDeviceTest whenever this version changes.
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.21.0")

    // LiteRT NPU dispatch libraries for LiteRT-LM (EmbeddingGemma 2 NPU) and the CompiledModel features
    // (Parakeet NPU, LiteRT Stable Diffusion). LiteRT 2.4 looks up LiteRtDispatchQueryInterface, which
    // these export from 2.4.0 on (2.3.x only had LiteRtDispatchGetApi).
    // Qualcomm also needs QAIRT (data/QairtRuntime.kt).
    implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.5.0")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.5.0")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.5.0")

    // LiteRT runtime (libLiteRt.so) for LiteRT-LM and the CompiledModel features (SoundGen, LiteRT
    // Stable Diffusion, Parakeet NPU). Keep it on the version of the litert-npu-runtime dispatch
    // libraries above (other runtimes reject them as an unsupported dispatch version) and on a release
    // tested with SoundGen; 2.1.0 fails while invoking the DiT on Samsung OpenCL.
    // litert-ynnpack is litert with the YNNPACK CPU backend, used in its place from LiteRT-LM 0.21.0 on: the two
    // hold the same classes and the same libLiteRt.so, so only one of them may be on the classpath.
    // The app ships its own build of this version's libLiteRt.so (src/main/jniLibs/arm64-v8a): the 2.5.0 source with one
    // more XNNPACK kernel registered in src/configs/gemm-config.c, the one-row SME2 kernel for int4 weights
    // (xnn_pqs8_qc4w_gemm_minmax_fp32_ukernel_1x64c4__neonsme2). Google's build has only the 32-row kernel, which slows
    // decode on CPUs with SME2. On a version bump, delete that file or rebuild it from the new version.
    implementation("com.google.ai.edge.litert:litert-ynnpack:2.5.0")
    // From 2.3.0 the GPU accelerator (libLiteRtClGlAccelerator.so) is a separate artifact; without it
    // CompiledModel's GPU option silently runs on CPU.
    implementation("com.google.ai.edge.litert:litert-gpu:2.5.0")

    // TensorFlow Lite interpreter used by other legacy TFLite features.
    implementation("org.tensorflow:tensorflow-lite:2.17.0")

    // Protobuf - required for MediaPipe
    implementation("com.google.protobuf:protobuf-java:3.25.1")
    // Provide a no-op SLF4J binder so R8 finds org.slf4j.impl.StaticLoggerBinder
    implementation("org.slf4j:slf4j-nop:2.0.20")
    
    // AI Edge RAG SDK for proper Gecko embedding support
    // Its POM pulls in tasks-genai, but none of its classes or native libraries use it (Gecko only needs its own JNI).
    implementation("com.google.ai.edge.localagents:localagents-rag:0.3.0") {
        exclude(group = "com.google.mediapipe", module = "tasks-genai")
    }
    
    // Markdown parser for extracting code blocks
    implementation("com.vladsch.flexmark:flexmark:0.64.8")

    // ONNX Runtime for Android - supports ONNX model inference
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")

    // IPA Transcribers - pure-Kotlin G2P fallback for Kokoro TTS
    implementation("com.github.medavox:IPA-Transcribers:v0.2")


    // Play Core for asset pack access at runtime
    implementation("com.google.android.play:asset-delivery:2.3.0")
    implementation("com.google.android.play:asset-delivery-ktx:2.3.0")

    // Google Play Billing (IAP) - updated to latest v9.1.0 (Google Play requirement >= 8.0.0)
    implementation("com.android.billingclient:billing-ktx:9.1.0")

    // OpenStreetMap (osmdroid) — in-app map view for Agent feature, no API key required
    implementation(libs.osmdroid)




    testImplementation(libs.junit)
    testImplementation("org.json:json:20260814")
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.espresso.intents)
    androidTestImplementation(libs.androidx.uiautomator)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.ui.test.junit4)
    debugImplementation(libs.androidx.ui.tooling)
    debugImplementation(libs.androidx.ui.test.manifest)
}

// Detect at configuration time whether this is an AAB bundle build or an APK build.
val isBundleBuild = gradle.startParameter.taskNames.any { it.contains("bundle", ignoreCase = true) }

// ── Strip ALL assets/npu/ from base module (AAB builds only) ──────
// npu/ is not shipped in the AAB base; strip it from the base merged output.
// outputs.upToDateWhen { false } forces the doLast to always run even when incremental
// build marks mergeReleaseAssets as UP-TO-DATE, preventing stale cached qnnlibs from
// reaching packageReleaseBundle.
if (isBundleBuild) {
    tasks.configureEach {
        if (name.startsWith("merge") && name.contains("Assets", ignoreCase = true)) {
            outputs.upToDateWhen { false }
            doLast {
                // The Hexagon libraries ship per chip in hexagon_pack, not in the base module.
                outputs.files.forEach { outDir ->
                    outDir.resolve("qnnlibs_litert").deleteRecursively()
                    outDir.resolve("llama_htp").deleteRecursively()
                }
                // Delete everything under npu/ from the base module's merged assets
                outputs.files.asFileTree.matching { include("npu/**") }
                    .filter { it.isFile }
                    .forEach { f ->
                        logger.lifecycle("stripBundleAssets: removed ${f.parentFile.name}/${f.name} from base module")
                        f.delete()
                    }
                // Remove empty npu dirs (deepest first)
                outputs.files.asFileTree.matching { include("npu/**") }
                    .filter { it.isDirectory }
                    .sortedByDescending { it.absolutePath.length }
                    .forEach { it.delete() }
                // Remove root npu/ dir if empty
                outputs.files.asFileTree.matching { include("npu") }
                    .filter { it.isDirectory && (it.listFiles()?.isEmpty() == true) }
                    .forEach { it.delete() }
            }
        }
    }
}

// QAIRT 2.53 (data/QairtRuntime.kt), the one QNN runtime of the app: LiteRT's Qualcomm dispatch (EmbeddingGemma 2,
// Parakeet), LTX-Video on the NPU, and Stable Diffusion and the NPU upscalers on every Snapdragon (V68 to V85).
val litertQnnRuntime: Configuration by configurations.creating {
    isCanBeConsumed = false
    isCanBeResolved = true
    isTransitive = false
}
dependencies {
    add("litertQnnRuntime", "com.qualcomm.qti:qnn-runtime:2.53.0")
}
val extractLitertQnnLibs = tasks.register<Copy>("extractLitertQnnLibs") {
    from({ zipTree(litertQnnRuntime.singleFile) }) {
        include(
            "jni/arm64-v8a/libQnnSystem.so",
            "jni/arm64-v8a/libQnnHtp.so",
            "jni/arm64-v8a/libQnnHtpV68Skel.so",
            "jni/arm64-v8a/libQnnHtpV68Stub.so",
            "jni/arm64-v8a/libQnnHtpV69Skel.so",
            "jni/arm64-v8a/libQnnHtpV69Stub.so",
            "jni/arm64-v8a/libQnnHtpV73Skel.so",
            "jni/arm64-v8a/libQnnHtpV73Stub.so",
            "jni/arm64-v8a/libQnnHtpV75Skel.so",
            "jni/arm64-v8a/libQnnHtpV75Stub.so",
            "jni/arm64-v8a/libQnnHtpV79Skel.so",
            "jni/arm64-v8a/libQnnHtpV79Stub.so",
            "jni/arm64-v8a/libQnnHtpV81Skel.so",
            "jni/arm64-v8a/libQnnHtpV81Stub.so",
            "jni/arm64-v8a/libQnnHtpV85Skel.so",
            "jni/arm64-v8a/libQnnHtpV85Stub.so"
        )
        eachFile {
            path = name
        }
        includeEmptyDirs = false
    }
    into(layout.buildDirectory.dir("generated/qnnlibs_litert_assets/qnnlibs_litert"))
}

// hexagon_pack (App Bundles): one folder per Hexagon version with the common QAIRT libraries, that version's
// skel/stub and its llama.cpp HTP kernel; #group_other holds every version for chips not listed in
// device_targeting_config.xml. APK builds keep every file in the base module's assets instead.
val hexagonVersions = listOf("v68", "v69", "v73", "v75", "v79", "v81", "v85")
val prepareHexagonPack = tasks.register("prepareHexagonPack") {
    dependsOn(extractLitertQnnLibs)
    val qairtDir = layout.buildDirectory.dir("generated/qnnlibs_litert_assets/qnnlibs_litert").get().asFile
    val htpDir = layout.projectDirectory.dir("src/main/assets/llama_htp").asFile
    val outDir = rootProject.layout.projectDirectory.dir("hexagon_pack/src/main/assets").asFile
    val versions = hexagonVersions
    inputs.dir(htpDir)
    outputs.dir(outDir)
    doLast {
        outDir.deleteRecursively()
        val qairt = qairtDir.listFiles().orEmpty().filter { it.isFile }
        val perVersion = Regex("libQnnHtpV(\\d+)(Skel|Stub)\\.so")
        val common = qairt.filter { !perVersion.matches(it.name) }
        // Every targeted folder must cover the same groups (bundletool), so a group with no library for that folder
        // (no llama.cpp kernel below V73, nothing for non-Qualcomm chips) gets a placeholder the loaders ignore.
        fun put(files: List<File>, dir: String) {
            if (files.isEmpty()) {
                File(outDir, "$dir/no-libraries.txt").apply { parentFile.mkdirs() }
                    .writeText("No Hexagon libraries for this chip group.\n")
            }
            files.forEach { it.copyTo(File(outDir, "$dir/${it.name}"), overwrite = true) }
        }
        for (v in versions) {
            val number = v.removePrefix("v")
            put(common + qairt.filter { perVersion.matchEntire(it.name)?.groupValues?.get(1) == number }, "qnnlibs_litert#group_$v")
            put(listOf(File(htpDir, "libggml-htp-$v.so")).filter { it.isFile }, "llama_htp#group_$v")
        }
        put(emptyList(), "qnnlibs_litert#group_none")
        put(emptyList(), "llama_htp#group_none")
        put(qairt, "qnnlibs_litert#group_other")
        put(htpDir.listFiles().orEmpty().filter { it.isFile }, "llama_htp#group_other")
    }
}
// AGP leaves bundletool's install-time asset pack compression unset, and bundletool then stores every file of
// hexagon_pack uncompressed (the v73 split was 32 MB instead of 9.6 MB, all versions 147 MB instead of 44 MB). Set
// BundleConfig.compression.install_time_asset_module_default_compression = COMPRESSED (field 3.2 = 2) in the
// unsigned bundle, before the sign task copies and signs it.
fun compressInstallTimeAssetPacks(bundle: File) {
    val uri = URI.create("jar:" + bundle.toURI())
    FileSystems.newFileSystem(uri, emptyMap<String, Any>()).use { zip ->
        val entry = zip.getPath("BundleConfig.pb")
        val data = Files.readAllBytes(entry)
        fun readVarint(bytes: ByteArray, start: Int): Pair<Long, Int> {
            var result = 0L; var shift = 0; var i = start
            while (true) {
                val b = bytes[i++].toInt() and 0xff
                result = result or ((b and 0x7f).toLong() shl shift); shift += 7
                if (b < 0x80) return result to i
            }
        }
        fun varint(value: Long): ByteArray {
            val out = ByteArrayOutputStream(); var v = value
            while (true) { val c = (v and 0x7f).toInt(); v = v ushr 7; if (v != 0L) out.write(c or 0x80) else { out.write(c); return out.toByteArray() } }
        }
        val out = ByteArrayOutputStream()
        var i = 0
        var sawCompression = false
        while (i < data.size) {
            val start = i
            val (key, afterKey) = readVarint(data, i)
            val field = (key ushr 3).toInt(); val wire = (key and 7).toInt()
            when (wire) {
                0 -> { i = readVarint(data, afterKey).second; out.write(data, start, i - start) }
                2 -> {
                    val (length, bodyStart) = readVarint(data, afterKey)
                    var body = data.copyOfRange(bodyStart, bodyStart + length.toInt())
                    i = bodyStart + length.toInt()
                    if (field == 3) {
                        sawCompression = true
                        // Drop an existing field 2, then add COMPRESSED.
                        val kept = ByteArrayOutputStream(); var j = 0
                        while (j < body.size) {
                            val s = j; val (k, a) = readVarint(body, j)
                            j = if ((k and 7) == 0L) readVarint(body, a).second else readVarint(body, a).let { (l, b) -> b + l.toInt() }
                            if ((k ushr 3) != 2L) kept.write(body, s, j - s)
                        }
                        body = kept.toByteArray() + byteArrayOf(0x10, 0x02)
                    }
                    out.write(varint(key)); out.write(varint(body.size.toLong())); out.write(body)
                }
                else -> throw GradleException("BundleConfig.pb: unexpected wire type $wire")
            }
        }
        if (!sawCompression) out.write(byteArrayOf(0x1a, 0x02, 0x10, 0x02))
        Files.write(entry, out.toByteArray())
    }
}
tasks.configureEach {
    if (name.startsWith("package") && name.endsWith("Bundle")) {
        doLast {
            outputs.files.asFileTree.matching { include("**/*.aab") }.forEach { compressInstallTimeAssetPacks(it) }
        }
    }
}

tasks.configureEach {
    // Lint also reads the generated asset source directory, independently of asset merging.
    if ((name.startsWith("merge") && name.contains("Assets")) || name.contains("lint", ignoreCase = true)) {
        dependsOn(extractLitertQnnLibs)
    }
}

// Reuse precisely the same runtime binary and headers as the Java ONNX dependency.
val pocketOnnx by configurations.creating
dependencies { pocketOnnx("com.microsoft.onnxruntime:onnxruntime-android:1.32.0@aar") }
val extractPocketOnnx = tasks.register<Sync>("extractPocketOnnx") {
    from({ pocketOnnx.map { zipTree(it) } })
    include("headers/**", "jni/arm64-v8a/libonnxruntime.so")
    into(layout.buildDirectory.dir("generated/pocket-onnx"))
}
tasks.configureEach {
    if (name.startsWith("configureCMake") || name.startsWith("buildCMake")) dependsOn(extractPocketOnnx)
}
