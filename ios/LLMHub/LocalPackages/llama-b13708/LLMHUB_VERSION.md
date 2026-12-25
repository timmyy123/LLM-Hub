# llama.cpp iOS runtime

- Upstream: https://github.com/ggml-org/llama.cpp/releases/tag/b13708
- Version: `b13708`
- Commit: `237d04487aef89b40e1b564bda5843308ac71b48`
- Source archive SHA-256: `c568c851278e064095ad9e53fbd6b3b94582504f9230c792c55f7b3236d9b5a1`
- License: MIT

The local XCFramework provides llama.cpp and mtmd with Metal GPU support. `rebuild-xcframework.sh` builds all
three slices (iOS device, iOS Simulator arm64/x86_64, macOS) from the verified source with upstream
`build-xcframework.sh ios-device ios-sim macos`, after applying `llmhub-aion.patch`. The official binary
xcframework is not used: it formats Aion's chat with Phi-3's template. Run `bash rebuild-xcframework.sh` on a Mac with Xcode and
CMake to reproduce it; build files and dSYMs stay in the temporary directory it prints and are not bundled in
the app. The public llama, ggml and mtmd symbols are the same as the official framework's.

## Flash streaming (LLMHubBmoe.xcframework)

`LLMHubBmoe.xcframework` is a static library for flash streaming of MoE GGUF models: BigMoeOnEdge's engine
(`bigmoeonedge`, see its `LLMHUB_VERSION.md`), llama.cpp's common helpers it needs, and the C bridge in
`bmoe/` (`include/llmhub_bmoe.h`). It is compiled against the same verified, patched llama.cpp source as
`llama.xcframework` and links to that framework's llama, ggml and mtmd, so it carries no second copy of them.
`DirectLlamaCppBackend.load(..., flashStreaming: true)` uses it: the routed experts stay in the file and are read as
tokens need them, so a MoE model larger than the device's memory runs (CPU decode). Rebuild it with
`bash bmoe/rebuild-xcframework.sh` whenever `llama.xcframework` or the vendored engine changes.

## Spoken conversation (LLMHubVoice)

`Sources/LLMHubVoice` (`include/llmhub_voice.h`) holds a conversation with an LFM3 speech model (LFM3 Audio 2B,
LFM3 Omni 2B) on a loaded context: the user's audio and camera frames go in as media, and each reply comes back as
interleaved text and 24 kHz speech through `mtmd_helper_gen_audio` (LiquidCodec decoder in the projector),
the way llama.cpp's realtime server does it (`tools/server/server-realtime.cpp`). It uses only the public llama, mtmd
and mtmd-helper C API, so it needs no change to the xcframework. The Android JNI libraries compile the same source
(`android/app/src/main/cpp/CMakeLists.txt`, `LLMHUB_VOICE_DIR`): keep that path in step when this folder is renamed.

## Local patch

`llmhub-aion.patch` is the same change as in `llama.cpp` (see its `LLMHUB_VERSION.md`): an `aion` built-in chat template for
microsoft/Aion-1.0-Instruct-2.3B. b13708 has the `aion` architecture itself, so the patch no longer adds it; drop the
patch once upstream has the template too. Recreate it as the diff of `src/llama-chat.cpp` and `src/llama-chat.h` between
the release source and the Android tree.

The app-owned Swift adapter is in `Sources/LlamaCppRuntime`; keep it when upgrading.
`llama_decode`, `llama_batch_init` and `llama_batch_free` are deprecated in favour of `llama_batch_ext`;
they still work and the adapter still uses them.

NVFP4 on Metal (upstream ggml-org/llama.cpp#32825, including the MoE `mul_mm_id` kernels) is upstream since b12973,
which multiplies NVFP4 and F8_E4M3 weights only through the scaled
`ggml_mul_mat_ext` / `ggml_mul_mat_id_ext`, so the flash streaming engine builds its matmuls with those (see
`bigmoeonedge/LLMHUB_VERSION.md`). Inkling 2 Mini UD-IQ3_XXS (NVFP4 `ffn_down_exps`) flash-streams on the iPhone
15 Pro Max: loaded in 24.9 s, decode 2.4 tok/s, correct text and image answers.

## Upgrading

Rename this folder to the new version and update, together: the folder name, `LLMHUB_VOICE_DIR` in the Android CMakeLists.txt, this package's `Package.swift`
name, `ios/LLMHub/Package.swift`, the `XCLocalSwiftPackageReference` in
`ios/LLMHub/LLMHub.xcodeproj/project.pbxproj`, the version and checksum in `rebuild-xcframework.sh`, and `llmhub-aion.patch` (re-apply it to the new source).
Check that the result has iOS device, iOS Simulator and macOS libraries.
