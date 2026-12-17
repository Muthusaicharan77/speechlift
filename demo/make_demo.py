"""Write the demo WAVs from one held-out clip (needs artifacts/data/test.npz and the native build).

    .venv/bin/python demo/make_demo.py

input.wav is the test mixture. The C++ runner renders it at +6 dB; because the runner computes
y = x + (10^(g/20) - 1) d_hat, the dialogue estimate is (y - x) / (10^(6/20) - 1). The three files are
scaled by one common factor, so they can be compared at the same playback volume.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CLIP = "dnr-tt-67845:64000:dbr+0"
GAIN_DB = 6.0
PEAK = 0.9


def main() -> None:
    with np.load(ROOT / "artifacts/data/test.npz") as pack:
        i = [str(s) for s in pack["ids"]].index(CLIP)
        x = (pack["d"][i] + pack["b"][i]).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(src, x, 16000, subtype="FLOAT")
        subprocess.run([ROOT / "build/cpp/speechlift_cpp", "--model", ROOT / "models/causal36-int8.onnx",
                        "--input", src, "--output", dst, "--gain-db", str(GAIN_DB)], check=True)
        y, _ = sf.read(dst, dtype="float32")
    dialogue = (y - x) / (10 ** (GAIN_DB / 20) - 1)
    scale = min(1.0, PEAK / max(np.abs(a).max() for a in (x, y, dialogue)))
    for name, a in (("input", x), ("dialogue", dialogue), ("plus6", y)):
        sf.write(ROOT / "demo" / f"{name}.wav", a * scale, 16000, subtype="PCM_16")
    print(f"{CLIP}: wrote demo/input.wav, dialogue.wav, plus6.wav at common scale {scale:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()
