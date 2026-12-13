// swift-tools-version: 5.9
// ONNX Runtime 1.24.2 for the Mac app (Supertonic 3 read aloud). Microsoft took down onnxruntime-swift-package-manager
// and its pod archive in November 2026, so this package is rebuilt from Microsoft's own parts: objectivec/ is the
// Objective-C API from microsoft/onnxruntime at tag v1.24.2 (MIT, see LICENSE), unchanged, and onnxruntime.xcframework
// wraps the official onnxruntime-osx-arm64-1.24.2.tgz release library. fetch-onnxruntime.sh makes the xcframework
// (checksum checked); it is not committed. Same product and module names as the original package.
import PackageDescription

let package = Package(
    name: "onnxruntime",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "onnxruntime", targets: ["OnnxRuntimeBindings"]),
    ],
    targets: [
        .target(
            name: "OnnxRuntimeBindings",
            dependencies: ["onnxruntime"],
            path: "objectivec",
            exclude: ["ReadMe.md"],
            cxxSettings: [
                // Headers come from the framework as <onnxruntime/...>, as with the original package's pod archive.
                .define("SPM_BUILD"),
            ]
        ),
        .binaryTarget(name: "onnxruntime", path: "onnxruntime.xcframework"),
    ],
    cxxLanguageStandard: .cxx17
)
