// swift-tools-version:5.9
// Vendored from https://github.com/liuliu/s4nnc at e2926609354a093395a4c3c30bcb627b9c1787aa
// (nnc, tensorboard and LICENSE only; tests, gym, examples and Bazel files are not vendored).
import PackageDescription

let package = Package(
  name: "s4nnc",
  platforms: [
    .macOS(.v13),
    .iOS(.v16),
    .tvOS(.v16),
    .visionOS(.v1),
  ],
  products: [
    .library(
      name: "NNC",
      targets: ["NNC"]),
    .library(
      name: "NNCCoreMLConversion",
      targets: ["NNCCoreMLConversion"]),
    .library(
      name: "TensorBoard",
      targets: ["TensorBoard"]),
  ],
  dependencies: [
    .package(
      url: "https://github.com/liuliu/ccv.git", revision: "6a611be1aab6470ae279115ae4eaf7e01bc87135"
    ),
    .package(
      url: "https://github.com/weiyanlin117/swift-fpzip-support.git",
      revision: "0ec6d4668c9c83bc3da0f8b2d6dfc46da0b98609"),
    // LLM Hub patch: upstream pins swift-protobuf 1.27.0 (d57a5ae) by revision, which overrides
    // every version requirement in the graph. Vendoring s4nnc lets the app use current releases.
    .package(url: "https://github.com/apple/swift-protobuf.git", from: "1.42.1"),
    .package(
      url: "https://github.com/apple/swift-system.git",
      revision: "fbd61a676d79cbde05cd4fda3cc46e94d6b8f0eb"),
  ],
  targets: [
    // C_zlib - System zlib wrapper
    .systemLibrary(
      name: "C_zlib",
      path: "nnc/C_zlib"
    ),

    // NNC - Main Swift library
    .target(
      name: "NNC",
      dependencies: [
        .product(name: "nnc", package: "ccv"),
        .product(name: "sfmt", package: "ccv"),
        .product(name: "lib_nnc_mps_compat", package: "ccv"),
        .product(name: "C_fpzip", package: "swift-fpzip-support"),
        "C_zlib",
      ],
      path: "nnc",
      exclude: [
        "C_ccv",
        "C_nnc",
        "C_sfmt",
        "C_zlib",
        "C_sqlite3",
        "BUILD.bazel",
        "CoreMLConversion.swift",
        "PythonConversion.swift",
        "MuJoCoConversion.swift",
      ],
      sources: [
        "AnyModel.swift",
        "AutoGrad.swift",
        "DataFrame.swift",
        "DataFrameAddons.swift",
        "DataFrameCore.swift",
        "DynamicGraph.swift",
        "Functional.swift",
        "FunctionalAddons.swift",
        "GradScaler.swift",
        "Group.swift",
        "Hint.swift",
        "Loss.swift",
        "Model.swift",
        "ModelAddons.swift",
        "ModelBuilder.swift",
        "ModelCore.swift",
        "ModelIOAddons.swift",
        "Operators.swift",
        "Optimizer.swift",
        "OptimizerAddons.swift",
        "Store.swift",
        "StreamContext.swift",
        "Tensor.swift",
        "TensorGroup.swift",
        "Wrapped.swift",
      ]
    ),

    // NNCCoreMLConversion - CoreML conversion utilities
    .target(
      name: "NNCCoreMLConversion",
      dependencies: [
        "NNC",
        .product(name: "lib_nnc_mps_compat", package: "ccv"),
        .product(name: "sfmt", package: "ccv"),
      ],
      path: "nnc",
      exclude: [
        "C_ccv",
        "C_nnc",
        "C_sfmt",
        "C_zlib",
        "C_sqlite3",
        "BUILD.bazel",
        "PythonConversion.swift",
        "MuJoCoConversion.swift",
        "AnyModel.swift",
        "AutoGrad.swift",
        "DataFrame.swift",
        "DataFrameAddons.swift",
        "DataFrameCore.swift",
        "DynamicGraph.swift",
        "Functional.swift",
        "FunctionalAddons.swift",
        "GradScaler.swift",
        "Group.swift",
        "Hint.swift",
        "Loss.swift",
        "Model.swift",
        "ModelAddons.swift",
        "ModelBuilder.swift",
        "ModelCore.swift",
        "ModelIOAddons.swift",
        "Operators.swift",
        "Optimizer.swift",
        "OptimizerAddons.swift",
        "Store.swift",
        "StreamContext.swift",
        "Tensor.swift",
        "TensorGroup.swift",
        "Wrapped.swift",
      ],
      sources: ["CoreMLConversion.swift"]
    ),

    // TensorBoard - TensorBoard logging support
    .target(
      name: "TensorBoard",
      dependencies: [
        "NNC",
        .product(name: "SwiftProtobuf", package: "swift-protobuf"),
        .product(name: "SystemPackage", package: "swift-system"),
      ],
      path: "tensorboard",
      exclude: [
        "BUILD.bazel",
        "README.md",
        "compat",
      ]
    ),
  ]
)
