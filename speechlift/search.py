"""Post-training quantization, mixed-precision search and freeze (spec T9). Pi .venv, no Torch.

    python -m speechlift.search ptq    --models artifacts/export --dev artifacts/data/dev.npz --out artifacts/search
    python -m speechlift.search sweep  --in artifacts/search --dev artifacts/data/dev.npz --out artifacts/search
    python -m speechlift.search qat-cal --in artifacts/search --out artifacts/search/qat-cal.json
    python -m speechlift.search measure --qat artifacts/qat --dev artifacts/data/dev.npz
    python -m speechlift.search freeze --in artifacts/search --qat artifacts/qat --out artifacts/frozen.json
    python -m speechlift.search bench  --model FILE --dev artifacts/data/dev.npz

Dev pack rows (`dev.npz`: d, b [N, 64000], ids `group:start:dbr{+6|+0|-6}`, groups) are in hash-rank
order. The first CAL_GROUPS (16) distinct groups in pack order are the checkpoint-selection groups:
they calibrate PTQ and are never scored. Search scoring uses the next SCORE_GROUPS (32) groups at all
three DBRs (mean SI-SDRi over the scored rows, references below RMS 1e-5 excluded and counted).

Calibration (per width, against its own FP32 graph): one second from the start of each calibration
clip, DBR round-robin -6/0/+6 over the 16 groups in order; the FP32 step graph advances through the
clip from zero history (startup included) and the reader yields the graph inputs {z, c0..c3} of the
first 100 frames per clip, the flush excluded: 1600 dictionaries. quantize_static QDQ, MinMax,
per-tensor, Conv nodes named by models.json roles. Signed (S8S8): QInt8 activations and weights with
ActivationSymmetric/WeightSymmetric, every signed zero point must be 0. Unsigned retry (U8U8):
QUInt8, no symmetry overrides.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from speechlift import dsp, metrics, stream

ROLES = ("stem", "block1", "block2", "block3", "block4", "head")
GROUPS = (("stem", "head"), ("block1",), ("block2",), ("block3",), ("block4",))  # searched units
SR, HOP = stream.SR, stream.HOP
CAL_GROUPS, CAL_SECONDS, CAL_HOPS = 16, 1, 100
CAL_DBRS = ("dbr-6", "dbr+0", "dbr+6")  # round-robin over the calibration groups
SCORE_GROUPS = 32
SCORE_DBRS = ("dbr-6", "dbr+0", "dbr+6")
MAX_LOSS_DB = 1.0
MIN_FREE_BYTES = 1 << 30


class ArtifactHashError(RuntimeError):
    """An artifact is missing or its SHA256 differs from the recorded one."""


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifact(path: Path, sha256_hex: str) -> None:
    """Raise ArtifactHashError unless path exists and hashes to sha256_hex."""
    path = Path(path)
    if not path.is_file():
        raise ArtifactHashError(f"{path}: missing")
    got = sha256(path)
    if got != sha256_hex:
        raise ArtifactHashError(f"{path}: sha256 {got}, recorded {sha256_hex}")


def check_disk(path: Path, need=MIN_FREE_BYTES) -> None:
    path = Path(path)
    probe = path if path.exists() else next(p for p in path.parents if p.exists())
    free = shutil.disk_usage(probe).free
    if free < need:
        raise SystemExit(f"error: {free / 2**30:.2f} GiB free under {probe}, need {need / 2**30:.2f} GiB; stopping")


def _write_json(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- dev pack rows

def load_dev(path) -> dict:
    """dev.npz -> {"x", "d", "ids", "groups", "order", "rows", "path", "sha256"}; x = d + b (float32).

    "order" is the distinct groups in pack order; "rows" maps group -> {"dbr+6": row, ...}.
    """
    with np.load(path) as z:
        d, b = z["d"].astype(np.float32), z["b"].astype(np.float32)
        ids, groups = [str(i) for i in z["ids"]], [str(g) for g in z["groups"]]
    order, rows = [], {}
    for i, (rid, g) in enumerate(zip(ids, groups)):
        if g not in rows:
            order.append(g)
            rows[g] = {}
        rows[g][rid.rsplit(":", 1)[1]] = i
    return {"x": d + b, "d": d, "ids": ids, "groups": groups, "order": order, "rows": rows,
            "path": str(path), "sha256": sha256(path)}


def calibration_rows(dev: dict, n_groups=CAL_GROUPS) -> list[int]:
    """Row per calibration group: the first n_groups groups, DBRs round-robin -6/0/+6."""
    if len(dev["order"]) < n_groups:
        raise ValueError(f"dev pack has {len(dev['order'])} groups; calibration needs {n_groups}")
    out = []
    for k, g in enumerate(dev["order"][:n_groups]):
        dbr = CAL_DBRS[k % len(CAL_DBRS)]
        if dbr not in dev["rows"][g]:
            raise ValueError(f"group {g} has no {dbr} row")
        out.append(dev["rows"][g][dbr])
    return out


def calibration_clips(dev: dict, n_groups=CAL_GROUPS, seconds=CAL_SECONDS) -> list[np.ndarray]:
    return [dev["x"][r][:seconds * SR] for r in calibration_rows(dev, n_groups)]


def search_rows(dev: dict, skip=CAL_GROUPS, n_groups=SCORE_GROUPS) -> list[int]:
    """Scored rows: groups skip .. skip+n_groups-1 in pack order, all three DBRs each."""
    groups = dev["order"][skip:skip + n_groups]
    if len(groups) < n_groups:
        raise ValueError(f"dev pack has {len(dev['order'])} groups; search needs {skip} + {n_groups}")
    out = []
    for g in groups:
        for dbr in SCORE_DBRS:
            if dbr not in dev["rows"][g]:
                raise ValueError(f"group {g} has no {dbr} row")
            out.append(dev["rows"][g][dbr])
    return out


def bench_clip(dev: dict, skip=CAL_GROUPS, seconds=30.0) -> np.ndarray:
    """The timing input: the first 0 dB search clip repeated and truncated to `seconds`."""
    if len(dev["order"]) <= skip:
        raise ValueError(f"dev pack has no search group after the first {skip}")
    x = dev["x"][dev["rows"][dev["order"][skip]]["dbr+0"]]
    n = int(round(seconds * SR))
    return np.tile(x, -(-n // len(x)))[:n].astype(np.float32)


# ---------------------------------------------------------------- calibration

def reference_session(model_path):
    """Plain CPU session (no graph optimizations): the QDQ reference semantics."""
    return stream.make_session(model_path, optimize=False)


try:
    from onnxruntime.quantization import CalibrationDataReader as _ReaderBase
except ImportError:  # onnxruntime absent: the module still imports for pareto/freeze helpers
    _ReaderBase = object


class CalibrationData(_ReaderBase):
    """CalibrationDataReader over {z, c0..c3} captured while the FP32 graph advances through each clip.

    Dictionaries are produced lazily, clip by clip (zero history at each clip start), `hops` frames
    per clip from the first pushed hop; the flush frame is never produced. Iterable; rewind() restarts.
    """

    def __init__(self, model_path, clips, hops=CAL_HOPS):
        self.model_path, self.hops = str(model_path), int(hops)
        self.clips = [np.asarray(c, np.float32) for c in clips]
        for c in self.clips:
            if len(c) < self.hops * HOP:
                raise ValueError(f"calibration clip of {len(c)} samples is shorter than {self.hops} hops")
        self._stream = None
        self.rewind()

    def __len__(self):
        return len(self.clips) * self.hops

    def _gen(self):
        if self._stream is None:
            self._stream = _CaptureStream(self.model_path)
        st = self._stream
        for clip in self.clips:
            st.reset()
            for i in range(self.hops):
                st.push(clip[i * HOP:(i + 1) * HOP])
                yield st.captured

    def get_next(self):
        return next(self._it, None)

    def rewind(self):
        self._it = self._gen()

    def __iter__(self):
        self.rewind()
        return self._it


class _CaptureStream(stream.Stream):
    """Stream that keeps a copy of the graph inputs of its latest step."""

    def step(self, z):
        self.captured = {"z": np.asarray(z, np.float32).reshape(1, 1, stream.N_BINS, 1).copy(),
                         **{f"c{k}": c.copy() for k, c in enumerate(self.caches)}}
        return super().step(z)


# ---------------------------------------------------------------- quantization

def nodes_for(entry: dict, roles) -> list[str]:
    """Conv node names of the given roles from a models.json entry, in role order."""
    bad = set(roles) - set(ROLES)
    if bad:
        raise ValueError(f"unknown roles {sorted(bad)}")
    return [n for r in ROLES if r in roles for n in entry["nodes"][r]]


def entry_path(entry: dict) -> Path:
    return Path(entry["path"]) if "path" in entry else Path(entry["file"])


def quantize_width(model_entry: dict, cal, signed: bool, nodes: list[str], out: Path) -> Path:
    """QDQ MinMax per-tensor static quantization of the given Conv nodes of the entry's FP32 graph.

    signed: QInt8 activations and weights, symmetric (zero points 0); else QUInt8, no overrides.
    No nodes: the FP32 graph is copied unchanged. The entry's graph is "path" if given, else "file".
    """
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    src, out = entry_path(model_entry), Path(out)
    known = {n for names in model_entry["nodes"].values() for n in names}
    nodes = list(nodes)
    if set(nodes) - known:
        raise ValueError(f"nodes {sorted(set(nodes) - known)} are not Conv roles of {model_entry['id']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    if not nodes:
        shutil.copyfile(src, tmp)
        os.replace(tmp, out)
        return out
    qtype = QuantType.QInt8 if signed else QuantType.QUInt8
    extra = {"CalibMaxIntermediateOutputs": 100}
    if signed:
        extra.update({"ActivationSymmetric": True, "WeightSymmetric": True})
    cal.rewind()
    quantize_static(str(src), str(tmp), cal, quant_format=QuantFormat.QDQ, activation_type=qtype,
                    weight_type=qtype, per_channel=False, calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["Conv"], nodes_to_quantize=nodes, extra_options=extra)
    os.replace(tmp, out)
    return out


def _producers(model) -> dict:
    return {o: n for n in model.graph.node for o in n.output}


def _consumers(model) -> dict:
    out = {}
    for n in model.graph.node:
        for i in n.input:
            out.setdefault(i, []).append(n)
    return out


def quantized_convs(model) -> set[str]:
    """Conv nodes whose activation input and weight both come from DequantizeLinear."""
    prod = _producers(model)
    return {n.name for n in model.graph.node if n.op_type == "Conv"
            and all(prod.get(i) is not None and prod[i].op_type == "DequantizeLinear" for i in n.input[:2])}


def weight_quantized_nodes(model) -> set[str]:
    """Nodes fed by a DequantizeLinear of an initializer of rank > 1 (an integer weight)."""
    inits = {i.name: i for i in model.graph.initializer}
    cons = _consumers(model)
    out = set()
    for n in model.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in inits and len(inits[n.input[0]].dims) > 1:
            out.update(c.name for c in cons.get(n.output[0], []))
    return out


_DTYPES = {2: "uint8", 3: "int8", 6: "int32"}


def encodings(model) -> dict:
    """Quantization parameters per float tensor: {"scale", "zero_point", "dtype"} from Q/DQ nodes."""
    from onnx import numpy_helper
    inits = {i.name: i for i in model.graph.initializer}
    out = {}
    for n in model.graph.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        tensor = n.input[0] if n.op_type == "QuantizeLinear" else n.output[0]
        if n.op_type == "DequantizeLinear" and n.input[0] not in inits:
            continue  # activation DQ: its Q already recorded the tensor
        scale = numpy_helper.to_array(inits[n.input[1]])
        zp_init = inits.get(n.input[2]) if len(n.input) > 2 else None
        zp = numpy_helper.to_array(zp_init) if zp_init is not None else np.zeros((), np.uint8)
        dtype = _DTYPES.get(zp_init.data_type, str(zp_init.data_type)) if zp_init is not None else "uint8"
        out[tensor] = {"scale": float(scale.reshape(-1)[0]), "zero_point": int(zp.reshape(-1)[0]),
                       "dtype": dtype}
    return out


def nonzero_signed_zero_points(model) -> list[tuple[str, int]]:
    """(tensor, zero point) for every signed (int8/int32) Q/DQ zero point that is not 0."""
    return [(t, e["zero_point"]) for t, e in encodings(model).items()
            if e["dtype"] in ("int8", "int32") and e["zero_point"] != 0]


def conv_scales(model, entry: dict) -> dict:
    """Per role: the Conv's input, weight and output scales from a QDQ graph (signed calibration)."""
    from onnx import numpy_helper
    inits = {i.name: i for i in model.graph.initializer}
    prod, cons = _producers(model), _consumers(model)
    out = {}
    for role in ROLES:
        (name,) = entry["nodes"][role]
        node = next(n for n in model.graph.node if n.name == name)
        scale = {}
        for key, tensor in (("input_scale", node.input[0]), ("weight_scale", node.input[1])):
            dq = prod.get(tensor)
            if dq is None or dq.op_type != "DequantizeLinear":
                raise ValueError(f"{name}: {key} is not dequantized")
            scale[key] = float(numpy_helper.to_array(inits[dq.input[1]]).reshape(-1)[0])
        qs = [c for c in cons.get(node.output[0], []) if c.op_type == "QuantizeLinear"]
        if len(qs) != 1:
            raise ValueError(f"{name}: output is not quantized")
        scale["output_scale"] = float(numpy_helper.to_array(inits[qs[0].input[1]]).reshape(-1)[0])
        out[role] = {"node": name, **scale}
    return out


def executes(path) -> tuple[bool, str | None]:
    """Whether the deployment session builds and runs one zero hop."""
    try:
        st = stream.Stream(str(path))
        st.push(np.zeros(HOP, np.float32))
        st.push(np.zeros(HOP, np.float32))
        return True, None
    except Exception as e:  # noqa: BLE001 - any ORT failure means "does not execute"
        return False, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- Pareto front

def pareto_front(points: list[dict]) -> list[str]:
    """IDs of the nondominated points (maximize si_sdri, minimize rtf), ordered by rtf then id.

    Identical points tie by model ID: only the smallest ID of a set of identical points is kept.
    """
    best = {}
    for p in sorted(points, key=lambda p: p["id"]):
        best.setdefault((p["si_sdri"], p["rtf"]), p)
    pts = list(best.values())

    def dominated(p):
        return any(q["si_sdri"] >= p["si_sdri"] and q["rtf"] <= p["rtf"]
                   and (q["si_sdri"] > p["si_sdri"] or q["rtf"] < p["rtf"]) for q in pts)
    return [p["id"] for p in sorted((p for p in pts if not dominated(p)), key=lambda p: (p["rtf"], p["id"]))]
