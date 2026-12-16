"""Cached causal step to ONNX and the graph contract (spec T6).

    python -m speechlift.export --checkpoints OUT/train --out OUT/export

Exports the best checkpoint of the newest run of each causal width (12/24/36) found under
--checkpoints as `causal{W}-fp32.onnx`, plus the untrained width-12 CI fixture, and writes
`models.json`:

    {"version": 1,
     "models": [{"id", "file", "width", "sha256",
                 "nodes": {"stem": [..], "block1": [..], .., "block4": [..], "head": [..]}}, ..],
     "missing": [{"id": "causal36", "run_steps": null | N}, ..]}

Trained entries also carry "best_step" (step of the exported best.pt) and "run_steps" (latest
next_step of that run); the fixture entry carries "fixture": true. A width is missing when no run
was found (run_steps null) or its newest run reached fewer than --min-step steps. Only checkpoints
whose recorded mode equals --mode (train by default, qat for the QAT export) count. Every graph has inputs z [1,1,161,1] and
c0..c3 [1,C,161,2d] (d = 1,2,4,8), outputs mask [1,1,161,1] and n0..n3 (the new caches), opset 17,
static shapes, legacy (TorchScript) exporter. "nodes" names the six Conv nodes by role for PTQ.
Each graph passes onnx.checker and an ORT-vs-Torch trace of 100 hops within 1e-5, or the command
exits nonzero.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from speechlift import models, train

OPSET = 17
INPUTS = ["z", "c0", "c1", "c2", "c3"]
OUTPUTS = ["mask", "n0", "n1", "n2", "n3"]
ROLES = ("stem", "block1", "block2", "block3", "block4", "head")
WIDTHS = (12, 24, 36)
FIXTURE_ID, FIXTURE_WIDTH, FIXTURE_SEED = "fixture-causal12", 12, 362
TRACE_HOPS, TRACE_SEED = 100, 362
TOLERANCE = 1e-5
STAMP_RE = re.compile(r"-(\d{8}T\d{6}Z)$")


class _StepGraph(nn.Module):
    """(z, c0..c3) -> (mask, n0..n3). The legacy exporter names Conv nodes by MaskNet's module scope:
    /inp/Conv, /blocks.0/conv/Conv .. /blocks.3/conv/Conv, /out/Conv."""

    def __init__(self, net: models.MaskNet):
        super().__init__()
        self.net = net

    def forward(self, z, c0, c1, c2, c3):
        mask, new = self.net.step(z, [c0, c1, c2, c3])
        return (mask, *new)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_step(net: models.MaskNet, path) -> None:
    """Write the cached step graph of a causal MaskNet (CPU, float32, eval) to path."""
    net = net.to("cpu", torch.float32).eval()
    example = (torch.zeros(1, 1, models.N_BINS, 1), *net.initial_caches())
    with torch.no_grad():
        torch.onnx.export(_StepGraph(net), example, str(path), input_names=INPUTS, output_names=OUTPUTS,
                          opset_version=OPSET, do_constant_folding=True, dynamo=False)


def node_roles(model) -> dict[str, list[str]]:
    """Conv node names by role, from the module scope in each name; every Conv gets exactly one role."""
    patterns = {"stem": r"(?:^|/)inp/", "head": r"(?:^|/)out/",
                **{f"block{k + 1}": rf"(?:^|/)blocks\.{k}/" for k in range(4)}}
    roles = {r: [] for r in ROLES}
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        hits = [r for r in ROLES if re.search(patterns[r], node.name)]
        if len(hits) != 1:
            raise ValueError(f"Conv node {node.name!r} matches roles {hits}, expected exactly one")
        roles[hits[0]].append(node.name)
    if any(len(v) != 1 for v in roles.values()):
        raise ValueError(f"expected one Conv per role, got {roles}")
    return roles


def seeded_frames(n=TRACE_HOPS, seed=TRACE_SEED) -> np.ndarray:
    """[n, 161] float32 log1p(|normal|) frames (numpy default_rng(seed))."""
    return np.log1p(np.abs(np.random.default_rng(seed).standard_normal((n, models.N_BINS)))).astype(np.float32)


def torch_trace(net: models.MaskNet, frames: np.ndarray):
    """Torch step over frames [T,161] -> (masks [T,161], final caches [n0..n3]) as float32 numpy."""
    net = net.to("cpu", torch.float32).eval()
    caches = net.initial_caches()
    masks = []
    with torch.no_grad():
        for z in torch.from_numpy(np.asarray(frames, np.float32)):
            mask, caches = net.step(z.reshape(1, 1, models.N_BINS, 1), caches)
            masks.append(mask.reshape(models.N_BINS))
    return torch.stack(masks).numpy(), [c.numpy() for c in caches]


def ort_trace(path, frames: np.ndarray, width: int):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    caches = [np.zeros((1, width, models.N_BINS, 2 * d), np.float32) for d in models.DILATIONS]
    masks = []
    for z in np.asarray(frames, np.float32):
        feed = {"z": z.reshape(1, 1, models.N_BINS, 1), **{f"c{k}": c for k, c in enumerate(caches)}}
        mask, *caches = sess.run(OUTPUTS, feed)
        masks.append(mask.reshape(models.N_BINS))
    return np.stack(masks), caches


def validate(net: models.MaskNet, path) -> float:
    """onnx.checker plus ORT vs Torch over TRACE_HOPS seeded hops; returns the max abs difference."""
    import onnx
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    frames = seeded_frames()
    ref_masks, ref_caches = torch_trace(net, frames)
    masks, caches = ort_trace(path, frames, net.width)
    return float(max(np.abs(a - b).max() for a, b in zip([masks, *caches], [ref_masks, *ref_caches])))


def _entry(model_id: str, path: Path, width: int) -> dict:
    import onnx
    return {"id": model_id, "file": path.name, "width": width, "sha256": sha256(path),
            "nodes": node_roles(onnx.load(str(path)))}


def fixture_net() -> models.MaskNet:
    torch.manual_seed(FIXTURE_SEED)
    return models.MaskNet(FIXTURE_WIDTH, causal=True).eval()


def make_fixture(path) -> str:
    """Export the untrained width-12 causal fixture (seed 362) to path; returns its SHA256."""
    export_step(fixture_net(), path)
    return sha256(path)


def fixture_entry(path) -> dict:
    return {**_entry(FIXTURE_ID, Path(path), FIXTURE_WIDTH), "fixture": True}


def write_fixture_trace(path) -> None:
    """The fixture's Torch reference: z [100,161], mask [100,161], final caches n0..n3, float32."""
    frames = seeded_frames()
    masks, caches = torch_trace(fixture_net(), frames)
    np.savez_compressed(path, z=frames, mask=masks, **{f"n{k}": c for k, c in enumerate(caches)})


def _stamp(state: dict, path: Path) -> tuple:
    m = STAMP_RE.search(state.get("run_id", ""))
    return (m.group(1) if m else "", path.stat().st_mtime)


def run_steps(run_dir: Path, best: dict) -> int:
    """Latest next_step the run reached: latest.pt, else the highest step-N.pt, else best.pt's own."""
    latest = train._load(run_dir / "latest.pt") if (run_dir / "latest.pt").exists() else None
    if latest is not None:
        return int(latest["next_step"])
    steps = [int(m.group(1)) for q in run_dir.glob("step-*.pt") if (m := train.STEP_RE.fullmatch(q.name))]
    return max([int(best["next_step"]), *steps])


def find_best(root: Path, mode: str = "train") -> dict[int, dict]:
    """Width -> best.pt state of the newest run per causal width under root.

    Only checkpoints written by `mode` count (train for FP32, qat for the QAT export); a checkpoint
    that records no mode is accepted. Each state gets "_run_steps" (see run_steps).
    """
    found = {}
    for p in sorted(Path(root).rglob("best.pt")):
        state = train._load(p)
        if state is None:
            print(f"warning: skipping unreadable checkpoint {p}", file=sys.stderr)
            continue
        if state.get("mode", mode) != mode:
            continue
        m = re.fullmatch(r"causal(\d+)", state.get("model_name", ""))
        if not m or int(m.group(1)) not in WIDTHS:
            continue
        width = int(m.group(1))
        key = _stamp(state, p)
        if width not in found or key > found[width][0]:
            found[width] = (key, state)
    for _, state in found.values():
        state["_run_steps"] = run_steps(Path(state["_path"]).parent, state)
    return {w: s for w, (_, s) in sorted(found.items())}


def _net_from(state: dict) -> models.MaskNet:
    sep = models.build(state["model_name"])
    sep.load_state_dict(state["model"])
    return sep.net.eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoints", required=True, type=Path, help="training output (run folders with best.pt)")
    ap.add_argument("--out", required=True, type=Path, help="export folder")
    ap.add_argument("--min-step", type=int, default=0,
                    help="a width whose newest run reached fewer steps is listed as missing (default 0)")
    ap.add_argument("--mode", choices=("train", "qat"), default="train",
                    help="which checkpoints to export: FP32 training (default) or QAT runs")
    args = ap.parse_args(argv)
    if not args.checkpoints.is_dir():
        print(f"error: {args.checkpoints} is not a folder", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    found = find_best(args.checkpoints, args.mode)
    best, short = {}, {}
    for w, s in found.items():
        print(f"causal{w}: run {s.get('run_id')} reached step {s['_run_steps']}, best at step {s['next_step']} "
              f"({s['_path']})", flush=True)
        if s["_run_steps"] < args.min_step:
            print(f"warning: causal{w} reached {s['_run_steps']} < --min-step {args.min_step}; listed as missing",
                  file=sys.stderr)
            short[w] = s["_run_steps"]
        else:
            best[w] = s

    jobs = [(f"causal{w}", args.out / f"causal{w}-fp32.onnx", _net_from(s), s["_path"],
             {"best_step": int(s["next_step"]), "run_steps": int(s["_run_steps"])}) for w, s in best.items()]
    jobs.append((FIXTURE_ID, args.out / f"{FIXTURE_ID}-fp32.onnx", fixture_net(), "untrained, seed 362",
                 {"fixture": True}))
    entries, failed = [], False
    for model_id, path, net, source, extra in jobs:
        export_step(net, path)
        diff = validate(net, path)
        ok = diff <= TOLERANCE
        failed |= not ok
        entry = {**_entry(model_id, path, net.width), **extra}
        entries.append(entry)
        print(f"{'ok' if ok else 'DIVERGED'} {path} from {source}: max |ORT - Torch| {diff:.3g} "
              f"over {TRACE_HOPS} hops, sha256 {entry['sha256']}", flush=True)
    missing = [{"id": f"causal{w}", "run_steps": short.get(w)} for w in WIDTHS if w not in best]
    manifest = {"version": 1, "models": entries, "missing": missing}
    (args.out / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"models.json {args.out / 'models.json'}; missing: "
          f"{', '.join(m['id'] for m in missing) or 'none'}")
    if failed:
        print(f"error: a graph diverged from Torch by more than {TOLERANCE}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
