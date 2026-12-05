# llama.cpp iOS runtime

- Upstream: https://github.com/ggml-org/llama.cpp/releases/tag/b12973
- Version: `b12973`
- Commit: `59b716523f1ba73be12a9f0f51eb4c072b7fa523`
- Source archive SHA-256: `aa3a3654bae960f9f2fdddb8031ad5f10f688432685bf6046d2f0407ad581442`
- License: MIT

The local XCFramework provides llama.cpp and mtmd with Metal GPU support. `rebuild-xcframework.sh` builds all
three slices (iOS device, iOS Simulator arm64/x86_64, macOS) from the verified source with upstream
`build-xcframework.sh ios-device ios-sim macos`, after applying `llmhub-aion.patch`. The official binary
xcframework is no longer used: it cannot load Aion. Run `bash rebuild-xcframework.sh` on a Mac with Xcode and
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
interleaved text and 24 kHz speech through b12973's `mtmd_helper_gen_audio` (LiquidCodec decoder in the projector),
the way llama.cpp's realtime server does it (`tools/server/server-realtime.cpp`). It uses only the public llama, mtmd
and mtmd-helper C API, so it needs no change to the xcframework. The Android JNI libraries compile the same source
(`android/app/src/main/cpp/CMakeLists.txt`, `LLMHUB_VOICE_DIR`): keep that path in step when this folder is renamed.

## Local patch

`llmhub-aion.patch` is the same change as in `llama.cpp` (see its `LLMHUB_VERSION.md`): the `aion`
architecture for microsoft/Aion-1.0-Instruct-2.3B (from Xylolabs' `aion-llama.cpp.patch`) and an `aion` built-in
chat template. Upstream has no Aion support as of b12973; drop the patch once it does. In b12973 `build_attn`, `build_ffn` and
`build_lora_mm` lost their per-tensor scale arguments, so `src/models/aion.cpp` calls them like upstream `qwen3.cpp`. Recreate it from the Android
tree with `git diff --relative=llama.cpp/` over the Aion commit (without `LLMHUB_VERSION.md`).

The app-owned Swift adapter is in `Sources/LlamaCppRuntime`; keep it when upgrading. In b12973
`llama_decode`, `llama_batch_init` and `llama_batch_free` are deprecated in favour of `llama_batch_ext`;
they still work and the adapter still uses them.

NVFP4 on Metal (upstream ggml-org/llama.cpp#32825, including the MoE `mul_mm_id` kernels) is in b12973, so the
former `llmhub-metal-nvfp4.patch` is gone. b12973 multiplies NVFP4 and F8_E4M3 weights only through the scaled
`ggml_mul_mat_ext` / `ggml_mul_mat_id_ext`, so the flash streaming engine builds its matmuls with those (see
`bigmoeonedge/LLMHUB_VERSION.md`). Inkling 2 Mini UD-IQ3_XXS (NVFP4 `ffn_down_exps`) flash-streams on the iPhone
15 Pro Max: loaded in 24.9 s, decode 2.4 tok/s, correct text and image answers.

## Upgrading

Rename this folder to the new version and update, together: the folder name, `LLMHUB_VOICE_DIR` in the Android CMakeLists.txt, this package's `Package.swift`
name, `ios/LLMHub/Package.swift`, the `XCLocalSwiftPackageReference` in
`ios/LLMHub/LLMHub.xcodeproj/project.pbxproj`, the version and checksum in `rebuild-xcframework.sh`, and `llmhub-aion.patch` (re-apply it to the new source).
Check that the result has iOS device, iOS Simulator and macOS libraries.
