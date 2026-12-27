# Vendored llama.cpp

- Upstream: https://github.com/ggml-org/llama.cpp
- Version: `b13708`
- Commit: `237d04487aef89b40e1b564bda5843308ac71b48`
- Source archive SHA-256: `c568c851278e064095ad9e53fbd6b3b94582504f9230c792c55f7b3236d9b5a1`
- Snapdragon release: `llama-b13708-bin-android-arm64-snapdragon.tar.gz`, SHA-256
  `48e89bcc2e4b2eecbd2b8d58805e8e5332027ec5db32eb5be921d947fb78ce1a`
- License: MIT (see `LICENSE`)

## What is built from where

- This source: `libllmhub_llama_cpu.so` (CPU) and `libllmhub_llama_vulkan.so` (Vulkan) JNI libraries over shared
  `libllmhub_llama.so`, `libllmhub_mtmd.so`, `libllmhub_ggml.so` and `libllmhub_ggml-base.so`, built with
  `GGML_BACKEND_DL` and `GGML_CPU_ALL_VARIANTS`: one `libllmhub_ggml-cpu-android_<arch>.so` per ARM feature level
  (ARMv8.0 up to ARMv9.2 with SVE2/SME), of which the JNI library loads the highest `ggml_backend_score()`, and
  the `libllmhub_ggml-vulkan.so` module (vendored Vulkan-Headers; it compiles its shaders on the device with Shaderc,
  which the build downloads at the versions pinned in `ggml/src/ggml-vulkan/cmake/shaderc/sources.json` and links in),
  loaded only by the Vulkan runtime. Everything is renamed `libllmhub_*` so the Snapdragon runtime's
  `ggml_backend_load_all_from_path()` scan of the native library directory never loads it. Also built from this
  source: `libggml-opencl.so`, and ggml inside `libllmhub_sdcpp.so`.
- The official Snapdragon release: headers in `app/src/main/cpp/llama-prebuilt`, stripped runtime libraries in
  `app/src/main/jniLibs/arm64-v8a`, Hexagon skels (unstripped) in `app/src/main/assets/llama_htp`. They are
  linked into `libllmhub_llama_snapdragon.so`, which is loaded for OpenCL or Hexagon, and into
  `libllmhub_llama_stream_snapdragon.so` (flash streaming with the prompt on the NPU). Four libraries are built from
  this source instead, with the release preset flags: `libggml-opencl.so` (OpenCL patches), `libllama.so` (the Aion
  chat template and the prefetch switch) and `libllama-common.so` (not in the release; flash streaming needs it) by
  `android/tools/llama_opencl/build.sh`, and `libggml-hexagon.so` (the weight-write patch below) by
  `android/tools/llama_hexagon/build.sh`, which needs the Hexagon SDK.

## Local patches (marked `LLMHub:`)

`src/llama-model.cpp`:
- `init_mappings` skips the read-ahead of the whole file when `LLMHUB_NO_MMAP_PREFETCH` is set, which flash
  streaming does for its own loads: the engine reads experts directly and drops the page cache after load, and a
  14 GB Gemma 4 26B read ahead in full on a 12 GB phone got the app killed mid-load. b13708 skips it by itself only
  for loads with GPU layers; flash streaming loads on the CPU.

`ggml/src/ggml-hexagon/ggml-hexagon.cpp` (in libggml-hexagon.so):
- A SET_ROWS whose KV cache sits in the Hexagon host buffer is refused, so it runs on the CPU. Only flash
  streaming keeps the cache there; the NPU's SET_ROWS hung the DSP on Gemma 4 26B (Q8_0 rows of 1024 and 2048
  floats) on the Snapdragon 8 Elite Extreme Gen 6.

`ggml/src/ggml-vulkan/ggml-vulkan.cpp`:
- `vkGetPhysicalDeviceFeatures2` goes through the Vulkan dispatcher (Android API 27).
- A failed pipeline compile releases its claim, so waiting threads fail instead of hanging, and is logged
  with `GGML_LOG_ERROR` (reaches logcat).
- `ggml_vk_device_is_supported` rejects drivers below Vulkan 1.2, also in the first-non-CPU-device fallback
  (Mali-G57 reports 1.1 and its 1.2 entry points such as `vkGetBufferDeviceAddress` are null).
- `ggml_vk_khr_cooperative_matrix_support` refuses ARM (Mali) GPUs. b13708 compiles its shaders on the device and so
  started using VK_KHR_cooperative_matrix there, which is slower: LFM3 1.7B Q4_0 prefill on the Galaxy Tab S12 Plus
  (Mali-G1 Ultra) is about 31 to 37 tok/s with it and 151 to 163 without, on the Galaxy Tab S11 (G925 Immortalis) about
  28 to 31 and 74 to 81; decode is about 10% faster without it on the Tab S11 and varies too much on the Tab S12 Plus.
  The Galaxy Tab S10 Plus (G720 Immortalis) never uses it. Measure again before dropping this on an upgrade.

`ggml/src/ggml-opencl` (`ggml-opencl.cpp`, and `cl-common.cpp`, `cl-common.h`, `ops/flash_attn.cpp`, `ops/mul_mat.cpp`,
`ops/cpy.cpp`, which b13708 split out of it):
- The tiled Q6_K/Q4_K GEMV layout is chosen only when its kernel accepts the 256 work-item groups it is
  dispatched with (Adreno 830 allows 192 and aborted with `CL_INVALID_WORK_GROUP_SIZE`).
- Flash-attention "split" kernels are registered only when their dispatch work-group size fits.
- Flash attention is declined on the Adreno 720 (Snapdragon 7 Gen 3), whose driver segfaults in `clBuildProgram` on
  `flash_attn_f32_f16.cl` (Honor 400, Play vitals of 1.7.0). llama.cpp then turns it off for that load and the
  attention runs unfused on the GPU. Not yet tested on a phone with that GPU.
- A failed kernel launch logs the kernel name and global/local sizes before aborting.
- `kernel_mul_mat_f16_f16`, `_f32_f32` and `_f16_f32` are split into dispatches of at most 2^28
  multiply-adds, and `kernel_cpy_f32_f32_pack` into dispatches of at most 2^20 elements, so long video
  generation kernels do not make Android report the app as not responding (issue #133).
  `kernel_mul_mv_f32_f32_r2` is not split.

`ggml/src/ggml-hexagon/ggml-hexagon.cpp`, `htp-repack.cpp`, `htp-repack.h` (host side only; the skels are the release's):
- From BigMoeOnEdge's llama.cpp fork (github.com/Helldez/llama.cpp, commit 09e3dc4, "tile a weight as it is written,
  and leave the session alone on a weight write"). A weight write no longer flushes the session's op queue, and a
  weight written in whole 2-D slices is tiled by the writer's thread. Flash streaming's prompt-reading loaders write
  expert weights into NPU buffers from their own threads while a graph runs; with the flush they raced the graph's
  thread and an NPU buffer mapping failed (0x200 in the app, 0x1a from a shell), on every Snapdragon tried (8 Gen 2
  to 8 Elite Gen 5).
  b12973 added fp16-packed weights (`htp_pack_tensor_lowered_f16`), which keep their own path, and repacks for
  Q5_0/Q5_1 (ranged, through the grid helper) and NVFP4/F8_E4M3/IQ2_XXS, which only repack a whole tensor
  (`htp_repack_supports_range`), so those are tiled as they are written only when the write covers all of it.

`ggml/src/ggml-hexagon/htp-fusion.cpp` (host side only):
- Upstream's RMS_NORM_MUL_MM fusion (RMSNorm times weight folded into the next matmul) and, new in b13708,
  RMS_NORM_MUL_GLU drop the norm's output after counting its readers in this split only. Granite 4.0 H-Tiny on the NPU
  and any flash-streamed MoE read that output from another split too, which then read memory nothing wrote: replies
  were garbage whenever the prompt ran on the NPU (seen again on the Galaxy Tab S9+ with b13708 without this patch,
  LFM2.5-24B-A2B). Both fusions now run only when the whole graph's use count matches this split's. Drop this once
  upstream counts the whole graph.

`src/llama-chat.cpp`, `src/llama-chat.h`:
- An `aion` built-in chat template, detected from the GGUF's template ("You are Aion Instruct"). Without it the
  template is taken for Phi-3, which puts a newline after every role marker and drops Aion's default system turn
  (identity, knowledge cutoff, current date). Tools are not formatted.

Dropped with b13708, which has its own version of each: the `aion` architecture (same GGUF keys, but it requires
`rope.freq_base_swa`) and the faster `kernels/cpy.cl` row lookup.

## Upgrading

1. Unpack the new source archive over this tree, keeping this file. `diff -ru` the old tree against its own
   release archive to find the local patches and re-apply them; check whether upstream made any unnecessary.
2. Update the version lines above. Both CMake builds (app and `sdcpp`) pass the version to every compile
   command, so a new version recompiles all of llama.cpp/ggml. This is required: upstream archives keep old
   file dates, and Ninja otherwise keeps stale objects.
3. From the matching Snapdragon release (verify its digest with the GitHub releases API): copy the headers,
   `llvm-strip --strip-unneeded` `libggml`, `libggml-base`, `libggml-cpu`, `libggml-rpc` and `libmtmd` into
   `jniLibs` (`libllama`, `libllama-common` and `libggml-hexagon` come from step 4), copy every `libggml-htp-v*.so`, and update the `llama_htp_<version>`
   cache name and skel list in `LlamaCppInferenceService.kt`.
4. Rebuild `libggml-opencl.so`, `libllama.so` and `libllama-common.so` with `bash android/tools/llama_opencl/build.sh`
   (release preset flags with `-DGGML_HEXAGON=OFF -DBUILD_SHARED_LIBS=ON`), and `libggml-hexagon.so` with
   `android/tools/llama_hexagon/build.sh`; exports must match the release libraries' (plus the patch's
   `htp_repack_tensor_tiled_range`).
