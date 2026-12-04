#!/usr/bin/env bash
set -euo pipefail

# Regenerates every FlatBuffers/dflat Swift file the iOS app compiles, for the FlatBuffers Swift
# runtime pinned in Package.swift (25.12.19):
#   - LocalPackages/dflat/src/sqlite/dict/*_generated.swift
#   - LocalPackages/draw-things-community/Libraries/{DataModels,History}/PreGeneratedSPM/*.swift
#
# Pipeline (upstream dflat runs the same steps through Bazel):
#   dflats  (src/parser/dflats.cpp, libflatbuffers) -> <schema>_generated.json
#   dflatc  (src/parser/dflatc/main.swift)          -> *_data_model/_mutating/_query_generated.swift
#   flatc --swift on a copy of the schema that declares `namespace zzz_DflatGen;`
#                                                    -> <schema>_generated.swift
#   swift-format with draw-things' .swift-format.json (dflat upstream uses the same rules).
#
# Needs flatc and libflatbuffers of exactly this version (Homebrew: `brew install flatbuffers`).
FLATBUFFERS_VERSION=25.12.19

DFLAT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCAL_PACKAGES="$(cd "$DFLAT_DIR/.." && pwd)"
DRAW_THINGS="$LOCAL_PACKAGES/draw-things-community"
FLATBUFFERS_PREFIX="${FLATBUFFERS_PREFIX:-$(brew --prefix flatbuffers 2>/dev/null || echo /opt/homebrew/opt/flatbuffers)}"
FLATC="${FLATC:-$FLATBUFFERS_PREFIX/bin/flatc}"

if [[ "$("$FLATC" --version)" != "flatc version $FLATBUFFERS_VERSION" ]]; then
  echo "error: need flatc $FLATBUFFERS_VERSION, found: $("$FLATC" --version)" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/llmhub-dflat-gen.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

xcrun clang++ -std=c++17 -O1 -I"$FLATBUFFERS_PREFIX/include" \
  "$DFLAT_DIR/src/parser/dflats.cpp" "$FLATBUFFERS_PREFIX/lib/libflatbuffers.a" -o "$WORK_DIR/dflats"
xcrun swiftc -O "$DFLAT_DIR/src/parser/dflatc/main.swift" -o "$WORK_DIR/dflatc"

# generate <schema.fbs> <destination dir>
generate() {
  local schema="$1" destination="$2"
  local base out
  base="$(basename "$schema" .fbs)"
  out="$WORK_DIR/out/$base"
  mkdir -p "$out" "$WORK_DIR/ns"
  "$WORK_DIR/dflats" -o "$out" "$schema"
  "$WORK_DIR/dflatc" -o "$out" "$out/${base}_generated.json"
  {
    printf 'attribute "primary";\nattribute "indexed";\nattribute "unique";\nattribute "codable";\nattribute "v";\n'
    printf 'namespace zzz_DflatGen;\n'
    cat "$schema"
  } > "$WORK_DIR/ns/$base.fbs"
  "$FLATC" --swift -o "$out" "$WORK_DIR/ns/$base.fbs"
  rm "$out/${base}_generated.json"
  xcrun swift-format format --configuration "$DRAW_THINGS/.swift-format.json" -i "$out"/*.swift 2>/dev/null
  cp "$out"/*.swift "$destination/"
}

for schema in config dataset estimation lora mixing paint_color peer_connection_id; do
  generate "$DRAW_THINGS/Libraries/DataModels/Sources/$schema.fbs" "$DRAW_THINGS/Libraries/DataModels/PreGeneratedSPM"
done
for schema in text_history text_lineage; do
  generate "$DRAW_THINGS/Libraries/History/Sources/$schema.fbs" "$DRAW_THINGS/Libraries/History/PreGeneratedSPM"
done

generate "$DFLAT_DIR/src/sqlite/dict/dict.fbs" "$DFLAT_DIR/src/sqlite/dict"
# The dictionary schema is compiled into SQLiteDflat itself.
sed -i '' '/^import SQLiteDflat$/d' "$DFLAT_DIR/src/sqlite/dict/"*_generated.swift

echo "Regenerated dflat and draw-things FlatBuffers code with flatc $FLATBUFFERS_VERSION."
