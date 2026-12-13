#!/bin/zsh
# Makes onnxruntime.xcframework next to this script from Microsoft's official macOS release of ONNX Runtime
# (github.com/microsoft/onnxruntime, onnxruntime-osx-arm64-<version>.tgz): the dylib and its C/C++ headers become a
# macOS framework named onnxruntime, the layout the Objective-C API in objectivec/ includes from (<onnxruntime/...>).
# Run once before building the Mac app; package-macos.sh runs it too. Does nothing when the xcframework is current.
set -euo pipefail

VERSION=1.24.2
SHA256=0af4fa503e8ea285245b47ee42d0a7461b8156a81270857da0c1d4ecf858abde
HERE=${0:A:h}
OUT=$HERE/onnxruntime.xcframework
STAMP=$HERE/.onnxruntime-version

[[ -d $OUT && -f $STAMP && $(<$STAMP) == $VERSION ]] && exit 0

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
NAME=onnxruntime-osx-arm64-$VERSION
curl -fsSL --retry 3 -o "$WORK/$NAME.tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$VERSION/$NAME.tgz"
echo "$SHA256  $WORK/$NAME.tgz" | shasum -a 256 -c --quiet
tar -xzf "$WORK/$NAME.tgz" -C "$WORK"

# A versioned macOS framework: Versions/A holds the library, headers and Info.plist; the top level links to Current.
FW=$WORK/onnxruntime.framework
mkdir -p "$FW/Versions/A/Headers" "$FW/Versions/A/Resources"
cp "$WORK/$NAME/lib/libonnxruntime.$VERSION.dylib" "$FW/Versions/A/onnxruntime"
cp "$WORK/$NAME/include/"*.h "$FW/Versions/A/Headers/"
install_name_tool -id @rpath/onnxruntime.framework/Versions/A/onnxruntime "$FW/Versions/A/onnxruntime"
cat > "$FW/Versions/A/Resources/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>onnxruntime</string>
  <key>CFBundleIdentifier</key><string>com.microsoft.onnxruntime</string>
  <key>CFBundleName</key><string>onnxruntime</string>
  <key>CFBundlePackageType</key><string>FMWK</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
</dict>
</plist>
PLIST
ln -s A "$FW/Versions/Current"
for item in onnxruntime Headers Resources; do ln -s "Versions/Current/$item" "$FW/$item"; done
# install_name_tool invalidates Microsoft's signature; the app build re-signs embedded frameworks with its identity.
codesign --force --sign - "$FW/Versions/A/onnxruntime"

rm -rf "$OUT"
xcodebuild -create-xcframework -framework "$FW" -output "$OUT" >/dev/null
echo "$VERSION" > "$STAMP"
echo "onnxruntime.xcframework: ONNX Runtime $VERSION (macOS arm64)"
