// swift-tools-version:5.9
import PackageDescription

// whisper.cpp v1.9.6 built from source (vendored by update-whisper.sh): whisper, CoreML encoder
// support and its own ggml with the CPU (ARM) and Accelerate BLAS backends, as in the previous
// whisper.spm 1.6.2 build (no Metal).
//
// llama.cpp ships a different ggml in llama.framework and the static LLMHubBmoe library. Two
// things keep them apart:
// - every file is compiled with whisper-symbol-prefix.h, which renames whisper's ggml to
//   llmhub_whisper_*, so nothing in the app can bind to the wrong ggml;
// - whisper and ggml are one target built with hidden visibility, so Xcode's prelinked
//   whisper.o keeps only the whisper_* API (WHISPER_SHARED) global.
// Keep the flags below in sync with update-whisper.sh, which compiles the same sources to
// generate the prefix header.
let flags: [String] = [
    "-fvisibility=hidden", "-fobjc-arc", "-Wno-shorten-64-to-32",
    "-include", "whisper-symbol-prefix.h", "-Wno-macro-redefined",
]

let package = Package(
    name: "whisper.spm",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "whisper", targets: ["whisper"])
    ],
    targets: [
        .target(
            name: "whisper",
            path: "Sources",
            sources: ["whisper/src", "ggml"],
            // Do not export whisper.h/ggml.h as a Clang module to the app:
            // llama.cpp embeds a newer, incompatible ggml API.
            publicHeadersPath: "whisper/public",
            cSettings: [
                .headerSearchPath("whisper/include"),
                .headerSearchPath("whisper/src"),
                .headerSearchPath("ggml"),
                .headerSearchPath("ggml/ggml-cpu"),
                .define("WHISPER_VERSION", to: "\"1.9.6\""),
                .define("WHISPER_SHARED"),
                .define("WHISPER_USE_COREML"),
                .define("WHISPER_COREML_ALLOW_FALLBACK"),
                .define("GGML_USE_CPU"),
                .define("GGML_USE_BLAS"),
                .define("GGML_USE_ACCELERATE"),
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64"),
                .define("GGML_BLAS_USE_ACCELERATE"),
                .define("GGML_USE_CPU_REPACK"),
                .define("GGML_SCHED_MAX_COPIES", to: "4"),
                .define("_XOPEN_SOURCE", to: "600"),
                .define("_DARWIN_C_SOURCE"),
                .unsafeFlags(flags),
            ],
            cxxSettings: [
                .headerSearchPath("whisper/include"),
                .headerSearchPath("whisper/src"),
                .headerSearchPath("ggml"),
                .headerSearchPath("ggml/ggml-cpu"),
                .define("WHISPER_VERSION", to: "\"1.9.6\""),
                .define("WHISPER_SHARED"),
                .define("WHISPER_USE_COREML"),
                .define("WHISPER_COREML_ALLOW_FALLBACK"),
                .define("GGML_USE_CPU"),
                .define("GGML_USE_BLAS"),
                .define("GGML_USE_ACCELERATE"),
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64"),
                .define("GGML_BLAS_USE_ACCELERATE"),
                .define("GGML_USE_CPU_REPACK"),
                .define("GGML_SCHED_MAX_COPIES", to: "4"),
                .define("_XOPEN_SOURCE", to: "600"),
                .define("_DARWIN_C_SOURCE"),
                .unsafeFlags(flags),
            ],
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("CoreML"),
                .linkedFramework("Foundation"),
            ]
        )
    ],
    cxxLanguageStandard: .cxx17
)
