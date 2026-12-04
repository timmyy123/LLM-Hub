// swift-tools-version:5.9
import Foundation
import PackageDescription

let package = Package(
  name: "DrawThings",
  platforms: [.macOS(.v13), .iOS(.v16), .tvOS(.v16), .visionOS(.v1)],
  products: [
    .library(name: "_MediaGenerationKit", targets: ["_MediaGenerationKit"]),
  ],
  dependencies: [
    .package(
      url: "https://github.com/liuliu/ccv.git", revision: "6a611be1aab6470ae279115ae4eaf7e01bc87135"
    ),
    // Vendored s4nnc (same upstream revision e292660) without its swift-protobuf revision pin; see ../s4nnc.
    .package(path: "../s4nnc"),
    // Vendored dflat (same upstream revision 73925e5) on FlatBuffers 25.12.19; see ../dflat.
    .package(path: "../dflat"),
    .package(
      url: "https://github.com/liuliu/swift-fickling.git",
      revision: "5c982bf479c4cdf8c7f72002cd79ec88b553ab34"),
    .package(
      url: "https://github.com/liuliu/swift-sentencepiece",
      revision: "8d17bf2e017c97563e8805545d676be9739b6c0e"),
    .package(url: "https://github.com/apple/swift-log.git", from: "1.4.4"),
    .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.3.1"),
    .package(url: "https://github.com/apple/swift-crypto.git", from: "5.2.0"),
    .package(url: "https://github.com/apple/swift-atomics.git", from: "1.2.0"),

    .package(url: "https://github.com/grpc/grpc-swift.git", from: "1.16.0"),
    .package(url: "https://github.com/apple/swift-collections.git", from: "1.1.3"),
    .package(url: "https://github.com/apple/swift-algorithms.git", from: "1.1.0"),
    .package(url: "https://github.com/apple/swift-numerics.git", from: "1.0.0"),
    .package(url: "https://github.com/weichsel/ZIPFoundation.git", from: "0.9.0"),
    .package(name: "SwiftSoup", path: "Vendors/SwiftSoup"),
  ],
  targets: [
    .target(
      name: "Utils",
      path: "Libraries/Utils/Sources"
    ),
    .target(
      name: "Tokenizer",
      dependencies: [
        .product(name: "SentencePiece", package: "swift-sentencepiece")
      ],
      path: "Libraries/Tokenizer/Sources"
    ),
    .target(
      name: "WeightsCache",
      dependencies: [
        .product(name: "Collections", package: "swift-collections"),
        .product(name: "Numerics", package: "swift-numerics"),
        .product(name: "Atomics", package: "swift-atomics"),
        .product(name: "ccv", package: "ccv"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/WeightsCache/Sources"
    ),
    .target(
      name: "C_Resources",
      path: "Libraries/BinaryResources/GeneratedC",
      publicHeadersPath: "."
    ),
    .target(
      name: "BinaryResources",
      dependencies: ["C_Resources"],
      path: "Libraries/BinaryResources",
      exclude: [
        "BUILD",
        "Resources",
        "GeneratedC",
      ],
      sources: ["Sources/BinaryResources.swift"]
    ),

    .target(
      name: "DiffusionMappings",
      path: "Libraries/SwiftDiffusion/Sources/Mappings"
    ),
    .target(
      name: "LLM",
      dependencies: [
        "Tokenizer",
        .product(name: "ccv", package: "ccv"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/SwiftLLM/Sources"
    ),
    .target(
      name: "PromptJSONExpansion",
      dependencies: [
        "BinaryResources",
        "LLM",
        "Tokenizer",
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/PromptJSONExpansion/Sources"
    ),
    .target(
      name: "Diffusion",
      dependencies: [
        "DiffusionMappings",
        "LLM",
        "Tokenizer",
        "WeightsCache",
        .product(name: "ZIPFoundation", package: "ZIPFoundation"),
        .product(name: "Numerics", package: "swift-numerics"),
        .product(name: "Atomics", package: "swift-atomics"),
        .product(name: "Fickling", package: "swift-fickling"),
        .product(name: "ccv", package: "ccv"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/SwiftDiffusion/Sources",
      exclude: [
        "CoreML",
        "Preprocessors",
        "CoreMLModelManager",
        "UNetWrapper",
        "Mappings",
      ]
    ),
    .target(
      name: "DiffusionPreprocessors",
      dependencies: [
        "Diffusion",
        .product(name: "NNC", package: "s4nnc"),
        .product(name: "NNCCoreMLConversion", package: "s4nnc"),
      ],
      path: "Libraries/SwiftDiffusion/Sources/Preprocessors"
    ),
    .target(
      name: "DiffusionCoreMLModelManager",
      dependencies: [
        "DataModels",
        .product(name: "Algorithms", package: "swift-algorithms"),
        .product(name: "Atomics", package: "swift-atomics"),
      ],
      path: "Libraries/SwiftDiffusion/Sources/CoreMLModelManager"
    ),
    .target(
      name: "DiffusionCoreML",
      dependencies: [
        "Diffusion",
        "DiffusionCoreMLModelManager",
        "WeightsCache",
        .product(name: "ZIPFoundation", package: "ZIPFoundation"),
        .product(name: "Algorithms", package: "swift-algorithms"),
        .product(name: "Atomics", package: "swift-atomics"),
        .product(name: "NNC", package: "s4nnc"),
        .product(name: "NNCCoreMLConversion", package: "s4nnc"),
      ],
      path: "Libraries/SwiftDiffusion/Sources/CoreML"
    ),
    .target(
      name: "DiffusionUNetWrapper",
      dependencies: [
        "Diffusion",
        "DiffusionCoreML",
        "DataModels",
        .product(name: "Algorithms", package: "swift-algorithms"),
        .product(name: "Atomics", package: "swift-atomics"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/SwiftDiffusion/Sources/UNetWrapper"
    ),

    .target(
      name: "DataModels",
      dependencies: [
        "Diffusion",
        "Utils",
        .product(name: "SQLiteDflat", package: "dflat"),
      ],
      path: "Libraries/DataModels",
      exclude: [
        "BUILD",
        "Sources/config.fbs",
        "Sources/estimation.fbs",
        "Sources/mixing.fbs",
        "Sources/lora.fbs",
        "Sources/dataset.fbs",
        "Sources/paint_color.fbs",
        "Sources/peer_connection_id.fbs",
      ],
      sources: ["Sources", "PreGeneratedSPM"]
    ),
    .target(
      name: "ScriptDataModels",
      dependencies: [
        "DataModels",
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/Scripting",
      exclude: [
        "BUILD",
        "Sources/ScriptExecutor.swift",
        "Sources/ScriptZoo.swift",
        "Sources/SharedScript.swift",
      ],
      sources: ["Sources/ScriptModels.swift"]
    ),
    .target(
      name: "Scripting",
      dependencies: [
        "ScriptDataModels",
        "DataModels",
        "Diffusion",
        "ImageSegmentation",
        "Utils",
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/Scripting",
      exclude: [
        "BUILD",
        "Sources/ScriptModels.swift",
      ],
      sources: [
        "Sources/ScriptExecutor.swift",
        "Sources/ScriptZoo.swift",
        "Sources/SharedScript.swift",
      ]
    ),

    .target(
      name: "Upscaler",
      dependencies: [
        .product(name: "NNC", package: "s4nnc")
      ],
      path: "Libraries/Upscaler/Sources"
    ),
    .target(
      name: "ImageSegmentation",
      dependencies: [
        .product(name: "ccv", package: "ccv"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/ImageSegmentation/Sources"
    ),
    .target(
      name: "FaceRestorer",
      dependencies: [
        .product(name: "NNC", package: "s4nnc"),
        .product(name: "ccv", package: "ccv"),
      ],
      path: "Libraries/FaceRestorer/Sources"
    ),

    .target(
      name: "ModelZoo",
      dependencies: [
        "DataModels",
        "Diffusion",
        "LLM",
        "Upscaler",
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/ModelZoo/Sources"
    ),
    .target(
      name: "Downloader",
      dependencies: [
        "ModelZoo"
      ],
      path: "Libraries/Downloader/Sources"
    ),
    .target(
      name: "ModelOp",
      dependencies: [
        "DataModels",
        "Diffusion",
        "ModelZoo",
        "Upscaler",
        "WeightsCache",
        .product(name: "ZIPFoundation", package: "ZIPFoundation"),
        .product(name: "Fickling", package: "swift-fickling"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/ModelOp/Sources"
    ),
    .target(
      name: "ConfigurationZoo",
      dependencies: [
        "DataModels",
        "ModelZoo",
        "ScriptDataModels",
      ],
      path: "Libraries/ConfigurationZoo/Sources"
    ),

    .target(
      name: "AudioConverter",
      dependencies: [
        "Diffusion",
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/AudioConverter/Sources"
    ),
    .target(
      name: "ImageGenerator",
      dependencies: [
        "DataModels",
        "ModelZoo",
        "Diffusion",
        .product(name: "ccv", package: "ccv"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/ImageGenerator/Sources"
    ),
    .target(
      name: "LocalImageGenerator",
      dependencies: [
        "AudioConverter",
        "DataModels",
        "ImageGenerator",
        "ModelZoo",
        "ScriptDataModels",
        "Diffusion",
        "DiffusionCoreMLModelManager",
        "DiffusionPreprocessors",
        "DiffusionUNetWrapper",
        "Upscaler",
        "FaceRestorer",
        .product(name: "Atomics", package: "swift-atomics"),
        .product(name: "Logging", package: "swift-log"),
        .product(name: "ccv", package: "ccv"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/LocalImageGenerator/Sources"
    ),
    .target(
      name: "RemoteImageGenerator",
      dependencies: [
        "DataModels",
        "ImageGenerator",
        "ModelZoo",
        "GRPCImageServiceModels",
        "GRPCServer",
        "Diffusion",
        .product(name: "Crypto", package: "swift-crypto"),
        .product(name: "Logging", package: "swift-log"),
        .product(name: "GRPC", package: "grpc-swift"),
        .product(name: "NNC", package: "s4nnc"),
        .product(name: "Collections", package: "swift-collections"),
      ],
      path: "Libraries/RemoteImageGenerator/Sources"
    ),
    .target(
      name: "GRPCImageServiceModels",
      dependencies: [
        .product(name: "GRPC", package: "grpc-swift")
      ],
      path: "Libraries/GRPC/Models/Sources/imageService",
      exclude: ["imageService.proto"]
    ),
    .target(
      name: "ServerConfigurationRewriter",
      dependencies: [
        "DataModels",
        .product(name: "GRPC", package: "grpc-swift"),
      ],
      path: "Libraries/GRPC/ServerConfigurationRewriter/Sources"
    ),
    .target(
      name: "GRPCServer",
      dependencies: [
        "GRPCImageServiceModels",
        "ServerConfigurationRewriter",
        "BinaryResources",
        "DataModels",
        "ImageGenerator",
        "ModelZoo",
        "ScriptDataModels",
        "Diffusion",
        "Utils",
        .product(name: "ArgumentParser", package: "swift-argument-parser"),
        .product(name: "Crypto", package: "swift-crypto"),
        .product(name: "Logging", package: "swift-log"),
        .product(name: "NNC", package: "s4nnc"),
      ],
      path: "Libraries/GRPC/Server/Sources",
      sources: [
        "GRPCFileUploader.swift",
        "GRPCHostnameUtils.swift",
        "GRPCServerAdvertiser.swift",
        "ImageGenerationClientWrapper.swift",
        "ImageGenerationServiceImpl.swift",
        "ProtectedValue.swift",
        "GRPCServiceBrowser.swift",
      ]
    ),
    .target(
      name: "DeviceAttestation",
      path: "Libraries/DeviceAttestation/Sources"
    ),
    .target(
      name: "Localization",
      path: "Libraries/Localization/Sources"
    ),
    .target(
      name: "TextHistory",
      dependencies: [
        .product(name: "Dflat", package: "dflat"),
        .product(name: "SQLiteDflat", package: "dflat"),
      ],
      path: "Libraries/History",
      exclude: [
        "BUILD",
        "Sources/clip.fbs",
        "Sources/script_session.fbs",
        "Sources/tensor_data.fbs",
        "Sources/tensor_history.fbs",
        "Sources/tensor_moodboard_data.fbs",
        "Sources/text_history.fbs",
        "Sources/text_lineage.fbs",
        "Sources/thumbnail_history.fbs",
        "Sources/thumbnail_history_half.fbs",
        "Tests",
      ],
      sources: ["Sources/TextHistoryManager.swift", "PreGeneratedSPM"]
    ),
    .target(
      name: "WebSearch",
      dependencies: [
        .product(name: "SwiftSoup", package: "SwiftSoup")
      ],
      path: "Libraries/WebSearch/Sources"
    ),
    .target(
      name: "_MediaGenerationKit",
      dependencies: [
        "BinaryResources",
        "ConfigurationZoo",
        "DataModels",
        "Diffusion",
        "Downloader",
        "GRPCImageServiceModels",
        "ImageGenerator",
        "LocalImageGenerator",
        "ModelOp",
        "RemoteImageGenerator",
        "ModelZoo",
        "ScriptDataModels",
        "Tokenizer",
        "GRPCServer",
        .product(name: "Atomics", package: "swift-atomics"),
        .product(name: "Dflat", package: "dflat"),
        .product(name: "GRPC", package: "grpc-swift"),
        .product(name: "Logging", package: "swift-log"),
        .product(name: "NNC", package: "s4nnc"),
        .product(name: "SQLiteDflat", package: "dflat"),
        .product(name: "Crypto", package: "swift-crypto"),
      ],
      path: "Libraries/MediaGenerationKit/Sources"
    ),
  ]
)
