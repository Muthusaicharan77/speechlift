"""ONNX step graph of a second-round model: (z, c0..c4) -> (mask, n0..n4), one 10 ms hop.

    python -m speechlift.export_crn --checkpoint best.pt --out crn64-fp32.onnx

Checks the graph against Torch over 200 random hops and fails above 1e-5.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from speechlift import models

TOLERANCE = 1e-5


class _Step(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, z, *caches):
        mask, new = self.net.step(z, caches)
        return (mask, *new)


def export(net: models.CRN, path) -> float:
    """Write the graph; returns the largest difference from Torch (masks and history)."""
    import onnx
    import onnxruntime as ort
    net = net.to("cpu", torch.float32).eval()
    caches = net.initial_caches()
    names = [f"c{k}" for k in range(len(caches))]
    with torch.no_grad():
        torch.onnx.export(_Step(net), (torch.zeros(1, 1, models.N_BINS, 1), *caches), str(path), opset_version=17,
                          input_names=["z", *names], output_names=["mask", *(f"n{k}" for k in range(len(caches)))],
                          do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng, worst = np.random.default_rng(362), 0.0
    state = [c.numpy() for c in caches]
    with torch.no_grad():
        for _ in range(200):
            z = np.log1p(np.abs(rng.standard_normal((1, 1, models.N_BINS, 1)))).astype(np.float32)
            mask, caches = net.step(torch.from_numpy(z), caches)
            got = session.run(None, {"z": z, **dict(zip(names, state))})
            state = got[1:]
            worst = max(worst, *(float(np.abs(a - b.numpy()).max()) for a, b in zip(got, [mask, *caches])))
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m speechlift.export_crn")
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    sep = models.build(state["model_name"])
    sep.load_state_dict(state["model"])
    worst = export(sep.net, args.out)
    print(f"{args.out}: max difference from Torch {worst:.2e}")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
