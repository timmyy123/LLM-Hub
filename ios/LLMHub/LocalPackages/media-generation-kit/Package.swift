// swift-tools-version:5.9
import PackageDescription

// LLM Hub links only the MediaGenerationKit library; the upstream media-generation-kit-cli executable (and its
// CLICloudAuth, swift-argument-parser and DocC dependencies) is not part of this vendored copy.
let package = Package(
  name: "media-generation-kit",
  platforms: [.macOS(.v13), .iOS(.v16), .tvOS(.v16), .visionOS(.v1)],
  products: [
    .library(name: "MediaGenerationKit", targets: ["MediaGenerationKit"]),
  ],
  dependencies: [
    .package(path: "../draw-things-community"),
  ],
  targets: [
    .target(
      name: "MediaGenerationKit",
      dependencies: [
        .product(name: "_MediaGenerationKit", package: "draw-things-community")
      ]
    ),
  ]
)
