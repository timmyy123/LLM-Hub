#!/usr/bin/env bash
set -euo pipefail

# Vendors whisper.cpp (whisper + its ggml, CPU and Accelerate/BLAS backends) into this package
# and regenerates Sources/whisper/include/whisper-symbol-prefix.h.
#
# Why the prefix header: the app also links llama.framework and the static LLMHubBmoe library,
# which both use llama.cpp's ggml. Everything here is compiled into the app binary, and hidden
# visibility does not stop the static linker from binding LLMHubBmoe's ggml_* references to
# whisper's copies inside the same image. The header renames every ggml/gguf identifier and every
# other non-whisper C symbol of this package to llmhub_whisper_<name>, so whisper's ggml is
# private to whisper and llama.cpp's ggml stays the only `ggml_*` in the app.
VERSION=1.9.6
SOURCE_SHA256=7ab15dc88022d2425ad94dcffd8abbf1b6d7018089b4e48d6b40780738e0b445
PREFIX=llmhub_whisper_

PACKAGE_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/llmhub-whisper.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

curl --fail --location --retry 3 \
  "https://github.com/ggml-org/whisper.cpp/archive/refs/tags/v$VERSION.tar.gz" -o "$WORK_DIR/source.tar.gz"
printf '%s  %s\n' "$SOURCE_SHA256" "$WORK_DIR/source.tar.gz" | shasum -a 256 -c -
tar -xzf "$WORK_DIR/source.tar.gz" -C "$WORK_DIR"
SRC="$WORK_DIR/whisper.cpp-$VERSION"

WHISPER="$PACKAGE_DIR/Sources/whisper"
GGML="$PACKAGE_DIR/Sources/ggml"
rm -rf "$WHISPER/include" "$WHISPER/src" "$GGML"
mkdir -p "$WHISPER/include" "$WHISPER/src/coreml" "$WHISPER/src/aneforge" "$WHISPER/public" \
  "$GGML/ggml-cpu/arch" "$GGML/ggml-blas"

# whisper. whisper-compat.m is not vendored: its MLModel category is guarded by macOS
# version macros only, so on iOS it would replace CoreML's own asynchronous prediction methods for
# the whole app. The iOS 17 SDK has those methods, so only the header is needed.
cp "$SRC/include/whisper.h" "$WHISPER/include/"
for header in ggml.h ggml-alloc.h ggml-backend.h ggml-blas.h ggml-cpp.h ggml-cpu.h ggml-opt.h gguf.h; do
  cp "$SRC/ggml/include/$header" "$WHISPER/include/"
done
cp "$SRC/src/whisper.cpp" "$SRC/src/whisper-arch.h" "$SRC/src/whisper-logging.h" "$WHISPER/src/"
cp "$SRC/src/coreml/whisper-compat.h" "$SRC/src/coreml/whisper-encoder.h" "$SRC/src/coreml/whisper-encoder.mm" \
  "$SRC/src/coreml/whisper-encoder-impl.h" "$SRC/src/coreml/whisper-encoder-impl.m" "$WHISPER/src/coreml/"
cp "$SRC/src/aneforge/whisper-aneforge.h" "$SRC/src/aneforge/whisper-aneforge.cpp" "$WHISPER/src/aneforge/"
cp "$SRC/LICENSE" "$PACKAGE_DIR/LICENSE"

# ggml (same target): ggml-base + ggml (backend registry) + CPU backend (ARM) + BLAS backend.
for file in ggml.c ggml.cpp ggml-alloc.c ggml-backend.cpp ggml-backend-meta.cpp ggml-backend-impl.h \
  ggml-backend-reg.cpp ggml-backend-dl.cpp ggml-backend-dl.h ggml-common.h ggml-feats.h ggml-impl.h \
  ggml-opt.cpp ggml-quants.c ggml-quants.h ggml-threading.cpp ggml-threading.h gguf.cpp; do
  cp "$SRC/ggml/src/$file" "$GGML/"
done
find "$SRC/ggml/src/ggml-cpu" -maxdepth 1 -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' \) \
  -exec cp {} "$GGML/ggml-cpu/" \;
cp -R "$SRC/ggml/src/ggml-cpu/amx" "$SRC/ggml/src/ggml-cpu/tiled" "$GGML/ggml-cpu/"
cp -R "$SRC/ggml/src/ggml-cpu/arch/arm" "$GGML/ggml-cpu/arch/"
cp "$SRC/ggml/src/ggml-blas/ggml-blas.cpp" "$GGML/ggml-blas/"
GGML_VERSION="$(grep -E '^set\(GGML_VERSION_(MAJOR|MINOR|PATCH) ' "$SRC/ggml/CMakeLists.txt" | sed -E 's/.* ([0-9]+)\)$/\1/' | paste -sd. -)"
printf '#pragma once\n\n#define GGML_VERSION "%s"\n#define GGML_COMMIT  "%s"\n' "$GGML_VERSION" "whisper.cpp-v$VERSION" \
  > "$GGML/ggml-version.h"

cat > "$WHISPER/public/WhisperModuleShim.h" <<'EOF'
#ifndef LLMHUB_WHISPER_MODULE_SHIM_H
#define LLMHUB_WHISPER_MODULE_SHIM_H

// The C++ WhisperBridge links this target but exposes its own small C API.
// Keeping ggml declarations out of this generated Clang module avoids
// collisions with the independent ggml version bundled in llama.cpp.

#endif
EOF

# Compile every source for iOS arm64 with the package's flags (keep in sync with Package.swift)
# and list the external symbols it defines.
SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
COMMON=(-target arm64-apple-ios17.0 -isysroot "$SDK" -fvisibility=hidden -Wno-everything -c)
FLAGS=(-I"$WHISPER/include" -I"$WHISPER/src" -I"$GGML" -I"$GGML/ggml-cpu"
  -DWHISPER_VERSION=\"$VERSION\" -DWHISPER_SHARED -DWHISPER_USE_COREML -DWHISPER_COREML_ALLOW_FALLBACK
  -DGGML_USE_CPU -DGGML_USE_BLAS -DGGML_USE_ACCELERATE -DACCELERATE_NEW_LAPACK -DACCELERATE_LAPACK_ILP64
  -DGGML_BLAS_USE_ACCELERATE -DGGML_USE_CPU_REPACK -DGGML_SCHED_MAX_COPIES=4 -D_XOPEN_SOURCE=600
  -D_DARWIN_C_SOURCE)

compile_all() { # compile_all <object dir> [extra flags...]
  local objects="$1"; shift
  mkdir -p "$objects"
  local index=0 file
  while IFS= read -r file; do
    index=$((index + 1))
    case "$file" in
      *.c) xcrun clang -std=gnu17 "${COMMON[@]}" "${FLAGS[@]}" "$@" "$file" -o "$objects/$index.o" ;;
      *.cpp) xcrun clang++ -std=c++17 "${COMMON[@]}" "${FLAGS[@]}" "$@" "$file" -o "$objects/$index.o" ;;
    esac
  done < <(find "$GGML" -name '*.c' -o -name '*.cpp')
  while IFS= read -r file; do
    index=$((index + 1))
    case "$file" in
      *.cpp) xcrun clang++ -std=c++17 "${COMMON[@]}" "${FLAGS[@]}" "$@" "$file" -o "$objects/$index.o" ;;
      *.mm) xcrun clang++ -std=c++17 -fobjc-arc "${COMMON[@]}" "${FLAGS[@]}" "$@" "$file" -o "$objects/$index.o" ;;
      *.m) xcrun clang -fobjc-arc "${COMMON[@]}" "${FLAGS[@]}" "$@" "$file" -o "$objects/$index.o" ;;
    esac
  done < <(find "$WHISPER/src" -name '*.cpp' -o -name '*.mm' -o -name '*.m')
}

compile_all "$WORK_DIR/objects"
nm -gUj "$WORK_DIR"/objects/*.o | sed -n 's/^_\([A-Za-z][A-Za-z0-9_]*\)$/\1/p' > "$WORK_DIR/c-symbols"

{
  # Every ggml/gguf identifier (functions, types, enums, globals) so that C++ mangled names and
  # inline functions in ggml headers differ from llama.cpp's as well.
  find "$WHISPER/include" "$WHISPER/src" "$GGML" -type f \
    | xargs perl -nle 'print for /\b((?:ggml|gguf)_\w+)/g; print $1 if /\b(ggml|gguf)::/' 
  # Other external C symbols (quantize_row_*, iq2xs_init_impl, ...), except whisper's own API.
  grep -vE '^whisper_' "$WORK_DIR/c-symbols"
} | sort -u > "$WORK_DIR/identifiers"
# Names the sources also #define (arch-fallback.h maps *_generic names per architecture) stay in
# the list: a later #define in the sources replaces this one (-Wno-macro-redefined), and the name it
# maps to is renamed in turn.
HEADER="$WHISPER/include/whisper-symbol-prefix.h"
{
  echo "// Generated by update-whisper.sh for whisper.cpp v$VERSION. Do not edit."
  echo "// Renames whisper.cpp's private ggml so it cannot bind to or clash with llama.cpp's ggml."
  echo "#ifndef LLMHUB_WHISPER_SYMBOL_PREFIX_H"
  echo "#define LLMHUB_WHISPER_SYMBOL_PREFIX_H"
  echo
  sed "s/.*/#define & $PREFIX&/" "$WORK_DIR/identifiers"
  echo
  echo "#endif"
} > "$HEADER"

# Check: with the prefix header, no external symbol is left outside whisper_* and the prefix.
compile_all "$WORK_DIR/objects-prefixed" -include "$HEADER"
# libc++ template instances, block helpers and Objective-C metadata are identical or private, so
# only report symbols that still name a ggml/gguf entity or are plain C symbols.
leftover="$(nm -gUj "$WORK_DIR"/objects-prefixed/*.o | grep -vE "^_(whisper_|$PREFIX)" | sort -u \
  | sed 's/^_//' | xcrun c++filt | grep -vE '^__?(block_descriptor|copy_helper|destroy_helper|clang_call_terminate|os_log_helper)|^OBJC_|^_OBJC_' \
  | perl -ne 'print if /\S/ && (/\b(ggml|gguf)/ || !/[:<(]|llmhub_whisper_/) && !/^whisper_/' || true)"
if [[ -n "$leftover" ]]; then
  echo "Symbols without the whisper prefix (check they cannot clash with llama.cpp):" >&2
  echo "$leftover" >&2
fi
echo "Vendored whisper.cpp v$VERSION; $(wc -l < "$WORK_DIR/identifiers" | tr -d ' ') identifiers renamed."
