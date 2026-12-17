#!/bin/sh
# The demo to record (30-45 s): original, dialogue only, dialogue +6 dB, then the measured speed.
# Needs the native build (README, "Run it") and a sound output.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/*; rmdir "$tmp"' EXIT
# PipeWire plays on the desktop's selected output (e.g. a Bluetooth speaker); plain ALSA may pick HDMI.
if command -v pw-play >/dev/null; then player="pw-play"; else player="aplay -q"; fi
play() { echo "$1"; sleep 1; $player "$2"; sleep 1; }
run() { echo; echo "\$ $*"; "$@"; }

echo "SpeechLift: dialogue volume control on a Raspberry Pi 5 (simulated soundtrack mix, 16 kHz mono)"
run build/cpp/speechlift_cpp --model models/causal36-int8.onnx --input demo/input.wav --output "$tmp/plus6.wav" --gain-db 6
echo
play "1. Original mix" demo/input.wav
play "2. Dialogue only (model estimate)" demo/dialogue.wav
play "3. Dialogue +6 dB" demo/plus6.wav
play "4. Again: original mix" demo/input.wav
play "5. Again: dialogue +6 dB" demo/plus6.wav
run taskset -c 3 build/cpp/speechlift_cpp --bench --model models/causal36-int8.onnx --input demo/input.wav --output "$tmp/bench.json"
python3 - "$tmp/bench.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"Now:      real-time factor {r['rtf']:.3f} on one core, 99% of 10 ms hops done in {r['p99']:.2f} ms")
PY
echo "Recorded: real-time factor 0.090, 1.13 ms (results/pi.csv). Buffering: 20 ms."
sleep 4
