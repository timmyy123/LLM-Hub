// LLM Hub Image Gen: Image Generator and Image Upscale as their own app, distributed outside Google Play under the
// application id LLM Hub used before app.llmhub. The Play app (:app) has no image generation.
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.llmhub.llmhub"
    compileSdk = 37
    ndkVersion = "29.0.13113456"

    defaultConfig {
        applicationId = "com.llmhub.llmhub"
        minSdk = 27
        targetSdk = 37
        // Above every LLM Hub release with this application id, so it installs over them.
        versionCode = 300
        versionName = "1.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += setOf("arm64-v8a")
        }
    }

    // Same locales as :app. Indonesian and Hebrew use both the modern and the legacy code.
    androidResources {
        localeFilters += listOf("en", "es", "pt", "de", "fr", "ru", "it", "tr", "pl", "ar", "ja", "id", "in", "ko", "fa", "he", "iw", "hi", "uk", "zh", "nl", "da", "th", "vi", "b+zh+Hant", "cs", "hu", "ro", "ms", "b+fil", "sv", "kk", "el", "nb", "bg", "ka", "fi", "ur", "sk", "pt-rPT")
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            ndk {
                debugSymbolLevel = "NONE"
            }
            signingConfig = signingConfigs.getByName("debug")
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
            // Filled by extractQnnLibs and copyNativeLibs below.
            assets.srcDir(layout.buildDirectory.dir("generated/qnnlibs_assets").get().asFile)
            jniLibs.srcDir(layout.buildDirectory.dir("generated/jniLibs").get().asFile)
        }
    }
    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
            excludes += "META-INF/LICENSE*"
            excludes += "META-INF/DEPENDENCIES"
            excludes += "META-INF/NOTICE*"
            excludes += "META-INF/*.kotlin_module"
        }
        jniLibs {
            // SDBackendService runs libstable_diffusion_core.so as a process of its own, so the libraries must be
            // extracted to disk.
            useLegacyPackaging = true
            // Our build of libLiteRt.so (copyNativeLibs) wins over the one in litert-ynnpack.
            pickFirsts += setOf("**/libLiteRt.so")
            // The QNN runtime ships in assets/qnnlibs_litert (extractQnnLibs).
            excludes += setOf("**/libQnn*.so")
        }
    }
}

// The Stable Diffusion backend and our libLiteRt.so build are kept once, in :app.
val copyNativeLibs = tasks.register<Copy>("copyNativeLibs") {
    from(rootProject.layout.projectDirectory.dir("app/src/main/jniLibs/arm64-v8a")) {
        include("libstable_diffusion_core.so", "libLiteRt.so")
    }
    into(layout.buildDirectory.dir("generated/jniLibs/arm64-v8a"))
}

// QAIRT 2.53, the QNN runtime Stable Diffusion and the NPU upscaler use on every Snapdragon (data/QairtRuntime.kt).
val qnnRuntime: Configuration by configurations.creating {
    isCanBeConsumed = false
    isCanBeResolved = true
    isTransitive = false
}
dependencies {
    add("qnnRuntime", "com.qualcomm.qti:qnn-runtime:2.53.0")
}
val extractQnnLibs = tasks.register<Copy>("extractQnnLibs") {
    from({ zipTree(qnnRuntime.singleFile) }) {
        include("jni/arm64-v8a/libQnnSystem.so", "jni/arm64-v8a/libQnnHtp.so")
        for (version in listOf("V68", "V69", "V73", "V75", "V79", "V81", "V85")) {
            include("jni/arm64-v8a/libQnnHtp${version}Skel.so", "jni/arm64-v8a/libQnnHtp${version}Stub.so")
        }
        eachFile { path = name }
        includeEmptyDirs = false
    }
    into(layout.buildDirectory.dir("generated/qnnlibs_assets/qnnlibs_litert"))
}
tasks.named("preBuild") { dependsOn(copyNativeLibs, extractQnnLibs) }

// Libraries aligned to 4 KB get 16 KB in their ELF program headers, as in :app (Android 15 and newer).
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

tasks.configureEach {
    if (name.startsWith("merge") && name.endsWith("NativeLibs")) {
        doLast {
            val script = File(layout.buildDirectory.get().asFile, "patch_elf_align.py")
            script.parentFile.mkdirs()
            script.writeText(elfPatchScript)
            val merged = layout.buildDirectory.dir("intermediates/merged_native_libs").get().asFile
            val process = ProcessBuilder("python3", script.absolutePath, merged.absolutePath).redirectErrorStream(true).start()
            logger.lifecycle(process.inputStream.bufferedReader().readText())
            check(process.waitFor() == 0) { "16 KB alignment patch failed" }
        }
    }
}

configurations.all {
    // litert-ynnpack replaces litert; litert-gpu still asks for litert, which holds the same classes and libLiteRt.so.
    exclude(group = "com.google.ai.edge.litert", module = "litert")
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.material3)
    implementation(libs.androidx.material.icons.extended)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.okhttp)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.coil.compose)
    implementation(libs.gson)
    implementation("androidx.localbroadcastmanager:localbroadcastmanager:1.1.0")
    implementation("androidx.datastore:datastore-preferences:1.0.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("io.ktor:ktor-client-android:3.6.2")
    implementation("org.slf4j:slf4j-nop:2.0.20")

    // Imported checkpoints (stable-diffusion.cpp), libllmhub_sdcpp.so
    implementation(project(":sdcpp"))

    // LiteRT: the Stable Diffusion NPU builds for MediaTek and Google Tensor, and the GPU/CPU upscaler.
    // Keep these on one version, the one libLiteRt.so in :app was built from.
    implementation("com.google.ai.edge.litert:litert-ynnpack:2.5.0")
    implementation("com.google.ai.edge.litert:litert-gpu:2.5.0")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.5.0")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.5.0")

    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}
