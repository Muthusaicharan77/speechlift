"""Compare the C++ and Python runners on 24 development clips at +6 and -6 dB (Pi, needs artifacts/).

    .venv/bin/python scripts/parity_dev.py results/runs/native/parity.csv

Clips are evenly spaced through dev.npz (index linspace(0, N-1, 24)). One CSV row per graph, clip and gain
with the largest absolute sample difference between the two float32 outputs.
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speechlift import search  # noqa: E402

dev = search.load_dev(ROOT / "artifacts/data/dev.npz")
rows = []
with tempfile.TemporaryDirectory() as tmp:
    src, out = Path(tmp) / "in.wav", [Path(tmp) / "cpp.wav", Path(tmp) / "py.wav"]
    runners = [[ROOT / "build/cpp/speechlift_cpp"], [sys.executable, "-m", "speechlift.stream"]]
    for graph in ("causal36-int8", "causal36-fp32"):
        for k in np.linspace(0, len(dev["x"]) - 1, 24).astype(int):
            sf.write(src, np.clip(dev["x"][k], -1, 1).astype("float32"), 16000, subtype="FLOAT")
            for gain in ("6", "-6"):
                for cmd, dst in zip(runners, out):
                    subprocess.run([*cmd, "--model", ROOT / f"models/{graph}.onnx", "--input", src, "--output", dst,
                                    "--gain-db", gain], check=True, capture_output=True, cwd=ROOT)
                a, b = (sf.read(p, dtype="float32")[0].astype("float64") for p in out)
                rows.append([graph, k, str(dev["ids"][k]), gain, f"{np.abs(a - b).max():.3e}"])
        e = np.array([float(r[4]) for r in rows if r[0] == graph])
        print(f"{graph}: {len(e)} renders, median {np.median(e):.1e}, max {e.max():.1e}, {(e > 2e-4).sum()} above 2e-4")
with open(sys.argv[1], "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows([["graph", "dev_index", "clip", "gain_db", "max_abs_diff"], *rows])
