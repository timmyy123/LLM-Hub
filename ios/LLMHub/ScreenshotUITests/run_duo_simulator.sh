#!/bin/bash
# Captures the iPhone Duo simulator screenshots in one pose, in injection mode (media
# results come from real device outputs instead of generating in the simulator).
#
# Usage: run_duo_simulator.sh <xctestrun> <udid> <inner-landscape|outer-portrait> <device-outputs-dir> <outdir> [only-test]
#
#   <xctestrun>          from `xcodebuild build-for-testing -scheme LLMHubScreenshots
#                        -destination id=<udid>` (…/Build/Products/*.xctestrun)
#   <device-outputs-dir> folder with image.png, video.mp4, video_input.png, music.wav,
#                        upscale_input.png, upscale_output.png, vibevoice.json (06),
#                        live_translator.json (07, 07b), chat_mock.json (08), live_camera.json
#                        and live_camera_frame.png (09)
#                        (the "outputs/" attachments of a device run, or
#                        Documents/screenshot_outputs from a device)
#   [only-test]          e.g. test07_translator; default runs every test
#
# Put the simulator in the pose first: a freshly booted iPhone Duo is folded (outer
# display); unfolding needs Device Hub (or the hinge posture of the simulator panel).
# Unfolded, also turn it to landscape first (a quarter turn left): the test's own
# orientation request does not turn the inner display.
set -euo pipefail

if [ $# -lt 5 ]; then
  sed -n '2,17p' "$0" >&2
  exit 64
fi
XCTESTRUN="$1"; UDID="$2"; POSE="$3"; OUTPUTS="$4"; OUTDIR="$5"; ONLY="${6:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"

xcrun simctl status_bar "$UDID" override --time 9:41 --dataNetwork wifi --wifiMode active \
  --wifiBars 3 --batteryState charged --batteryLevel 100

# The app must be installed for its data container to exist.
if ! CONTAINER="$(xcrun simctl get_app_container "$UDID" com.llmhub.llmhub data 2>/dev/null)"; then
  APP="$(dirname "$XCTESTRUN")/Debug-iphonesimulator/LLMHub.app"
  xcrun simctl install "$UDID" "$APP"
  CONTAINER="$(xcrun simctl get_app_container "$UDID" com.llmhub.llmhub data)"
fi
mkdir -p "$CONTAINER/Documents/screenshot_outputs"
# Files only (the folder may hold sub folders, such as sources of the per-language files).
find "$OUTPUTS" -maxdepth 1 -type f -exec cp {} "$CONTAINER/Documents/screenshot_outputs/" \;

RESULT="$OUTDIR/duo-$POSE.xcresult"
rm -rf "$RESULT"
mkdir -p "$OUTDIR"
TEST_FILTER="LLMHubScreenshotUITests/StoreScreenshotTests${ONLY:+/$ONLY}"

# XCUITest cannot capture either display correctly (the inner one is not listed, the outer
# one comes back sideways): the test asks for each shot through $CAPTURE/request and this
# loop takes it with simctl, answering in $CAPTURE/done.
HOST_ENV=()
DISPLAY_ARG=()
# Display numbers change between boots (the inner one has been 0 and 3), so pick the
# display of the pose by its size from simctl's list (shown when it has to choose).
case "$POSE" in
  inner-landscape) SIZE=2007x2853 ;;
  *) SIZE=1398x2034 ;;
esac
PROBE="$(mktemp -t duo-probe).png"
DISPLAY_ID="$(xcrun simctl io "$UDID" screenshot --type=png "$PROBE" 2>&1 | sed -n "s/.*--display=\([0-9]*\).* $SIZE.*/\1/p" | head -1 || true)"
rm -f "$PROBE"
[ -n "$DISPLAY_ID" ] && DISPLAY_ARG=(--display="$DISPLAY_ID")
if true; then
  CAPTURE="$OUTDIR/host-capture"
  rm -rf "$CAPTURE"; mkdir -p "$CAPTURE"
  HOST_ENV=(TEST_RUNNER_SCREENSHOT_HOST_CAPTURE_DIR="$CAPTURE")
  (
    last=""
    while true; do
      if [ -f "$CAPTURE/request" ]; then
        name="$(cat "$CAPTURE/request")"
        if [ -n "$name" ] && [ "$name" != "$last" ]; then
          mkdir -p "$OUTDIR/screenshots/$(dirname "$name")"
          # A failed capture leaves no done file, so the test reports it instead of the loop dying.
          if xcrun simctl io "$UDID" screenshot ${DISPLAY_ARG[@]+"${DISPLAY_ARG[@]}"} --type=png "$OUTDIR/screenshots/$name" >/dev/null 2>&1; then
            printf '%s' "$name" > "$CAPTURE/done"
          else
            echo "simctl could not capture $name" >&2
          fi
          last="$name"
        fi
      fi
      sleep 0.2
    done
  ) &
  CAPTURE_PID=$!
  trap 'kill $CAPTURE_PID 2>/dev/null' EXIT
fi

env ${HOST_ENV[@]+"${HOST_ENV[@]}"} TEST_RUNNER_SCREENSHOT_DUO_INJECT=1 TEST_RUNNER_SCREENSHOT_DUO_POSE="$POSE" \
  xcodebuild test-without-building -xctestrun "$XCTESTRUN" -destination "id=$UDID" \
  -only-testing:"$TEST_FILTER" -resultBundlePath "$RESULT" || echo "Some tests failed; extracting what was captured"

"$HERE/extract_attachments.sh" "$RESULT" "$OUTDIR/screenshots"
