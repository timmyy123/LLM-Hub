# Draw Things vendored source and upstream provenance

The SDK source trees in `LocalPackages/draw-things-community` and
`LocalPackages/media-generation-kit` are regular files owned and tracked by this
repository. This repository uses zero Git submodules. A normal checkout contains
the complete SDK sources, including all local fixes and upstream licenses.

`versions.json` records the upstream revisions used as the source baselines.
The engine uses the latest published release checked on 8 October 2026. The wrapper
uses its latest main revision; its published release is older than the previously
installed wrapper snapshot.

The patches preserve the app's local model storage, download behavior, SVD model
registrations, iOS generation isolation, ZIPFoundation integration, and local package
wiring. The wrapper patch also wires the upstream CLI's CLICloudAuth dependency.

The patch files document differences from the recorded upstream baselines.
Those changes are already included in the tracked SDK source; no patch application
or additional checkout step is needed to build the app. Future SDK updates must
update these regular source files directly and preserve the local fixes.

The app bundles its selected community model metadata and generation presets in
`Sources/LLMHub/models.json` and `Sources/LLMHub/configs.json`.

The engine retains the app's previously working SentencePiece Swift revision
`8d17bf2e017c97563e8805545d676be9739b6c0e`. Its public Swift API is identical to
the revision requested upstream. The newer revision switches the C++ backend to
SentencePiece 0.2.2, whose package currently omits CoreFoundation linkage when
Xcode builds it as a dynamic product for iOS. Retaining the prior revision avoids
that linker failure and keeps the music and generation runtimes on one shared
SentencePiece dependency. The engine and its compute backends remain upgraded.

## Dependency update of 4 December 2026

The engine's outdated dependencies were moved to current releases (fix forward, no features
removed). These changes are in the tracked source and are not part of the `.patch` files:

- swift-crypto 3.15.1 -> 5.2.0 and swift-protobuf 1.27.0 -> 1.42.1. `Package.swift` now asks for
  `from: "5.2.0"` and `from: "1.42.1"`. Upstream s4nnc pins swift-protobuf by revision (1.27.0),
  and a revision pin overrides every version requirement in the graph, so s4nnc is vendored at the
  same revision in `LocalPackages/s4nnc` (nnc, tensorboard, LICENSE) with `from: "1.42.1"`.
- FlatBuffers v22.9.29 -> 25.12.19. Upstream dflat pins FlatBuffers by revision, so dflat is
  vendored at the same revision in `LocalPackages/dflat`. FlatBuffers 23+ changed the Swift API
  (no generated `getRootAs<Name>(bb:)`, no `ByteBuffer.memory`) and the generator
  (`ConvertCase`), so dflat's generator in `LocalPackages/dflat/src/parser` was patched and every
  generated file was rebuilt with flatc 25.12.19 by `LocalPackages/dflat/regenerate-flatbuffers.sh`:
  `Libraries/DataModels/PreGeneratedSPM`, `Libraries/History/PreGeneratedSPM` and dflat's own
  `src/sqlite/dict`. The generated code only changes the API calls; the stored FlatBuffers format
  is unchanged. Run the script again after any `.fbs` change.
- swift-png: kelvin13/swift-png at a February 2022 commit -> tayloraswift/swift-png 4.5.2 (the
  renamed repository). Only the CLI uses it; it now uses the 4.x names `PNG.Image`,
  `PNG.BytestreamSource` and `PNG.BytestreamDestination`.
- whisper.cpp 1.6.2 (the retired whisper.spm package) -> v1.9.6, built from source in
  `LocalPackages/whisper.spm` (directory name kept for `whisper-wrapper`). `update-whisper.sh` there
  vendors whisper, the CoreML encoder and ggml with the CPU (ARM) and Accelerate BLAS backends (no
  Metal, as before) and generates `whisper-symbol-prefix.h`, which renames whisper's ggml to
  `llmhub_whisper_*`. Hidden visibility alone did not keep the two ggml copies apart: the old build
  defined `ggml_init`, `ggml_nelements` and `ggml_backend_free` inside the app binary, so the static
  LLMHubBmoe library bound to whisper's 1.6.2 ggml instead of llama.framework's. Now every `ggml_*`
  reference in the app binds to llama.framework and whisper's ggml is private. `whisper-compat.m`
  is not compiled: on iOS its MLModel category would replace CoreML's own asynchronous prediction
  methods for the whole app. The `WhisperWrapper` Swift API is unchanged.
