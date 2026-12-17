"""Post-training quantization, mixed-precision search and freeze (spec T9). Pi .venv, no Torch.

    python -m speechlift.search ptq    --models artifacts/export --dev artifacts/data/dev.npz --out artifacts/search
    python -m speechlift.search sweep  --in artifacts/search --dev artifacts/data/dev.npz --out artifacts/search
    python -m speechlift.search qat-cal --in artifacts/search --out artifacts/search/qat-cal.json
    python -m speechlift.search measure --qat artifacts/qat --dev artifacts/data/dev.npz
    python -m speechlift.search freeze --in artifacts/search --qat artifacts/qat --out artifacts/frozen.json
    python -m speechlift.search bench  --model FILE --dev artifacts/data/dev.npz
    python -m speechlift.search bench-cpp --frozen artifacts/frozen.json --dev artifacts/data/dev.npz --out artifacts/bench-cpp.json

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
    # No CalibMaxIntermediateOutputs: ORT 1.26 MinMaxCalibrater drops (does not merge) the outputs
    # collected when that limit is hit. MinMax keeps only per-tensor ReduceMin/ReduceMax per dict.
    extra = {}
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


def _constants(model) -> dict:
    """Initializers and Constant-node values by tensor name (TensorProto)."""
    out = {i.name: i for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    out[n.output[0]] = a.t
    return out


def encodings(model) -> dict:
    """Quantization parameters per float tensor: {"scale", "zero_point", "dtype"} from Q/DQ nodes."""
    from onnx import numpy_helper
    consts = _constants(model)
    prod = _producers(model)
    out = {}
    for n in model.graph.node:
        if n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        if n.op_type == "DequantizeLinear" and n.input[0] not in consts:
            q = prod.get(n.input[0])
            if q is not None and q.op_type == "QuantizeLinear":
                continue  # activation (or float weight) Q -> DQ: the Q records the tensor
            tensor = n.output[0]
        else:
            tensor = n.input[0] if n.op_type == "QuantizeLinear" else n.output[0]
        scale = numpy_helper.to_array(consts[n.input[1]])
        zp_t = consts.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
        zp = numpy_helper.to_array(zp_t) if zp_t is not None else np.zeros((), np.uint8)
        dtype = _DTYPES.get(zp_t.data_type, str(zp_t.data_type)) if zp_t is not None else "uint8"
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
    inits = _constants(model)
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


# ---------------------------------------------------------------- scoring

def _score_chunk(model_path, xs, ds):
    st = stream.Stream(str(model_path))
    out = []
    for x, d in zip(xs, ds):
        st.reset()
        y = stream.process(st, x)  # output n is aligned to input n
        a, b = metrics.si_sdr(d, y), metrics.si_sdr(d, x)
        out.append(None if a is None or b is None else a - b)
    return out


def score(model_path, dev: dict, rows: list[int], workers=3, cache_dir: Path | None = None) -> dict:
    """Mean SI-SDRi of a step graph over dev rows (streamed); cached by graph and row hashes."""
    key = f"{sha256(model_path)}-{hashlib.sha256(json.dumps([dev['sha256'], [dev['ids'][r] for r in rows]]).encode()).hexdigest()[:16]}"
    if cache_dir is not None and (Path(cache_dir) / f"{key}.json").exists():
        return json.loads((Path(cache_dir) / f"{key}.json").read_text())
    xs, ds = dev["x"][rows], dev["d"][rows]
    workers = max(1, min(int(workers), len(rows)))
    if workers == 1:
        vals = _score_chunk(model_path, xs, ds)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        parts = np.array_split(np.arange(len(rows)), workers)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_score_chunk, str(model_path), xs[p], ds[p]) for p in parts]
            vals = [v for f in futs for v in f.result()]
    kept = [v for v in vals if v is not None]
    res = {"si_sdri": float(np.mean(kept)) if kept else None, "n": len(rows), "excluded": len(vals) - len(kept),
           "per_row": {dev["ids"][r]: v for r, v in zip(rows, vals)}, "model_sha256": sha256(model_path)}
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        _write_json(Path(cache_dir) / f"{key}.json", res)
    return res


# ---------------------------------------------------------------- ptq

def _quiet_quantizer():
    import logging
    logging.getLogger().setLevel(logging.ERROR)


def _protocol(cal_groups, cal_hops, score_skip, score_groups) -> dict:
    return {"calibration": {"groups": cal_groups, "seconds": CAL_SECONDS, "hops_per_clip": cal_hops,
                            "dicts": cal_groups * cal_hops, "dbr_round_robin": list(CAL_DBRS),
                            "inputs": ["z", "c0", "c1", "c2", "c3"], "startup_included": True,
                            "flush_excluded": True},
            "quantization": {"format": "QDQ", "method": "MinMax", "per_channel": False, "op_types": ["Conv"],
                             "signed": {"activation_type": "QInt8", "weight_type": "QInt8",
                                        "extra_options": {"ActivationSymmetric": True, "WeightSymmetric": True}},
                             "unsigned": {"activation_type": "QUInt8", "weight_type": "QUInt8"},
                             "unsigned_retry_if_loss_db_above": MAX_LOSS_DB},
            "scoring": {"skip_groups": score_skip, "groups": score_groups, "dbrs": list(SCORE_DBRS),
                        "metric": "mean SI-SDRi, streamed, output n aligned to input n"}}


def _variant(entry, cal, signed, out, dev, rows, fp32_si, workers, cache) -> dict:
    import onnx
    path = quantize_width(entry, cal, signed, nodes_for(entry, ROLES), out)
    model = onnx.load(str(path))
    res = {"file": str(path), "sha256": sha256(path), "quantized_convs": sorted(quantized_convs(model))}
    if signed:
        res["nonzero_signed_zero_points"] = nonzero_signed_zero_points(model)
    _write_json(path.with_suffix(".encodings.json"), encodings(model))
    ok, err = executes(path)
    res.update({"executes": ok, "error": err})
    if ok:
        s = score(path, dev, rows, workers, cache)
        res.update({"si_sdri": s["si_sdri"], "excluded": s["excluded"],
                    "loss_db": None if s["si_sdri"] is None or fp32_si is None else fp32_si - s["si_sdri"]})
    return res


def _viable(v) -> bool:
    return bool(v and v["executes"] and v.get("loss_db") is not None and v["loss_db"] <= MAX_LOSS_DB)


def ptq(models: Path, dev_path: Path, out: Path, *, include_fixture=False, cal_groups=CAL_GROUPS,
        cal_hops=CAL_HOPS, score_skip=None, score_groups=SCORE_GROUPS, workers=3, log=print) -> dict:
    """Full-width S8S8 PTQ per model (U8U8 retry if S8S8 fails or loses > 1 dB); writes OUT/ptq.json."""
    _quiet_quantizer()
    models, out = Path(models), Path(out)
    score_skip = cal_groups if score_skip is None else score_skip
    manifest = json.loads((models / "models.json").read_text())
    dev = load_dev(dev_path)
    clips = calibration_clips(dev, cal_groups)
    rows = search_rows(dev, score_skip, score_groups)
    out.mkdir(parents=True, exist_ok=True)
    report = {"version": 1, "protocol": _protocol(cal_groups, cal_hops, score_skip, score_groups),
              "dev": {"path": str(dev_path), "sha256": dev["sha256"]},
              "models_json": {"path": str(models / "models.json"), "sha256": sha256(models / "models.json")},
              "missing": manifest.get("missing", []), "widths": {}}
    for entry in manifest["models"]:
        if entry.get("fixture") and not include_fixture:
            continue
        check_disk(out)
        entry = {**entry, "path": str(models / entry["file"])}
        verify_artifact(entry["path"], entry["sha256"])
        cal = CalibrationData(entry["path"], clips, cal_hops)
        if len(cal) != cal_groups * cal_hops:
            raise RuntimeError(f"calibration yields {len(cal)} dictionaries, expected {cal_groups * cal_hops}")
        fp32 = score(entry["path"], dev, rows, workers, out / "scores")
        rec = {"entry": entry, "fp32": {"file": entry["path"], "sha256": entry["sha256"], "si_sdri": fp32["si_sdri"],
                                        "excluded": fp32["excluded"]}, "calibration_dicts": len(cal)}
        s8 = _variant(entry, cal, True, out / "ptq" / f"{entry['id']}-s8s8.onnx", dev, rows, fp32["si_sdri"],
                      workers, out / "scores")
        if s8["nonzero_signed_zero_points"]:
            raise RuntimeError(f"{entry['id']}: signed zero points not 0: {s8['nonzero_signed_zero_points'][:5]}")
        rec["s8s8"] = s8
        log(f"{entry['id']}: fp32 {fp32['si_sdri']:.3f} dB, s8s8 "
            + (f"{s8['si_sdri']:.3f} dB (loss {s8['loss_db']:.3f})" if s8["executes"] else f"fails: {s8['error']}"),
            flush=True)
        if not _viable(s8):
            check_disk(out)
            u8 = _variant(entry, cal, False, out / "ptq" / f"{entry['id']}-u8u8.onnx", dev, rows, fp32["si_sdri"],
                          workers, out / "scores")
            rec["u8u8"] = u8
            log(f"{entry['id']}: u8u8 " + (f"{u8['si_sdri']:.3f} dB (loss {u8['loss_db']:.3f})" if u8["executes"]
                                           else f"fails: {u8['error']}"), flush=True)
        rec["int8"] = _choose_int8(rec)
        log(f"{entry['id']}: 8-bit deployment {rec['int8']}", flush=True)
        report["widths"][entry["id"]] = rec
        _write_json(out / "ptq.json", report)
    _write_json(out / "ptq.json", report)
    return report


def _choose_int8(rec) -> str | None:
    """S8S8 if it executes within 1 dB, else U8U8 if that does; else the better executing one; else None."""
    s8, u8 = rec.get("s8s8"), rec.get("u8u8")
    if _viable(s8):
        return "s8s8"
    if _viable(u8):
        return "u8u8"
    runs = [(k, v) for k, v in (("s8s8", s8), ("u8u8", u8)) if v and v["executes"] and v.get("si_sdri") is not None]
    return max(runs, key=lambda kv: kv[1]["si_sdri"])[0] if runs else None


# ---------------------------------------------------------------- sweep

UNITS = ("stem_head", "block1", "block2", "block3", "block4")
UNIT_ROLES = dict(zip(UNITS, GROUPS))
STUDY = "speechlift-t9"
SAMPLER = {"name": "NSGAIIISampler", "population_size": 6, "seed": 362}
DIRECTIONS = ("maximize SI-SDRi", "minimize median RTF")


def config_tag(model_id: str, flags) -> str:
    """causal24-8f8ff: stem/head pair then block1..4, 8 = 8-bit, f = FP32."""
    return f"{model_id}-{''.join('8' if q else 'f' for q in flags)}"


def _bench_protocol(seconds, reps, warmup) -> dict:
    from speechlift import bench as b
    return {"input": f"first 0 dB search clip repeated and truncated to {seconds:g} s", "seconds": seconds,
            "reps": reps, "warmup_hops": warmup, "reset_after_warmup": True, "core": b.CORE,
            "timed": "push and flush incl. DSP and output copies; no WAV I/O, ORT init or profiling",
            "retry_once_if": f"throttling or background load > {b.MAX_BACKGROUND_LOAD:.0%} on the core",
            "rt_pass": f"every repetition RTF < {b.RT_MAX_RTF:g} and pooled hop p99 < {b.RT_MAX_P99_MS:g} ms",
            "session": "CPU EP, 1/1 threads, sequential, ORT_ENABLE_ALL"}


class TrialFailed(RuntimeError):
    pass


class Sweep:
    """Evaluates configurations (tuple-cached, persisted under OUT/trials/<tag>/) for the Optuna study."""

    def __init__(self, ptq_report: dict, dev: dict, out: Path, *, bench_seconds=30.0, reps=3, warmup=100,
                 workers=3, log=print):
        p = ptq_report["protocol"]
        self.report, self.dev, self.out, self.log = ptq_report, dev, Path(out), log
        self.widths = dict(sorted(ptq_report["widths"].items(), key=lambda kv: kv[1]["entry"]["width"]))
        self.clips = calibration_clips(dev, p["calibration"]["groups"])
        self.cal_hops = p["calibration"]["hops_per_clip"]
        self.rows = search_rows(dev, p["scoring"]["skip_groups"], p["scoring"]["groups"])
        self.wav = bench_clip(dev, p["scoring"]["skip_groups"], bench_seconds)
        self.bench_args = {"reps": reps, "warmup": warmup}
        self.workers = workers
        self.cache: dict[tuple, dict] = {}

    def key(self, model_id: str, choices: dict) -> tuple:
        """Exact configuration tuple; 8-bit units collapse to FP32 for a width without 8-bit deployment."""
        has8 = self.widths[model_id]["int8"] is not None
        return (model_id, *(has8 and choices[u] == "int8" for u in UNITS))

    def evaluate(self, key: tuple) -> dict:
        if key in self.cache:
            return self.cache[key]
        model_id, flags = key[0], key[1:]
        tag = config_tag(model_id, flags)
        folder = self.out / "trials" / tag
        done = folder / "result.json"
        if done.exists():
            res = json.loads(done.read_text())
            if res.get("graph_sha256") and (folder / "model.onnx").exists():
                verify_artifact(folder / "model.onnx", res["graph_sha256"])
            self.cache[key] = res
            return res
        check_disk(self.out)
        rec = self.widths[model_id]
        entry, kind = rec["entry"], rec["int8"]
        roles = [r for u, q in zip(UNITS, flags) if q for r in UNIT_ROLES[u]]
        folder.mkdir(parents=True, exist_ok=True)
        res = {"tag": tag, "model": model_id, "width": entry["width"],
               "units": {u: ("int8" if q else "fp32") for u, q in zip(UNITS, flags)},
               "int8_kind": kind if roles else None, "roles_8bit": roles, "full_int8": all(flags),
               "all_fp32": not any(flags)}
        graph = folder / "model.onnx"
        if roles:
            cal = CalibrationData(entry["path"], self.clips, self.cal_hops)
            quantize_width(entry, cal, kind == "s8s8", nodes_for(entry, roles), graph)
        else:
            shutil.copyfile(entry["path"], graph)
        import onnx
        model = onnx.load(str(graph))
        _write_json(folder / "encodings.json", encodings(model))
        res.update({"file": str(graph), "graph_sha256": sha256(graph), "quantized_convs": sorted(quantized_convs(model))})
        ok, err = executes(graph)
        res.update({"executes": ok, "error": err})
        if ok:
            s = score(graph, self.dev, self.rows, self.workers, self.out / "scores")
            from speechlift import bench as b
            m = b.bench(graph, self.wav, **self.bench_args)
            _write_json(folder / "bench.json", m)
            _write_json(folder / "profile.json", m["kernels"])
            res.update({"si_sdri": s["si_sdri"], "n": s["n"], "excluded": s["excluded"], "rtf": m["rtf"],
                        "rtfs": m["rtfs"], "p50": m["p50"], "p95": m["p95"], "p99": m["p99"], "bytes": m["bytes"],
                        "peak_rss": m["peak_rss"], "rt_pass": m["rt_pass"], "conditions_ok": m["conditions_ok"],
                        "retried": m["retried"], "governor": m["governor"], "temp_c": m["temp_c"], "load": m["load"],
                        "conv_kernels": m["kernels"]["conv_kernels"],
                        "conv_kernel_types": m["kernels"]["conv_kernel_types"]})
            self.log(f"{tag}: SI-SDRi {s['si_sdri']:.3f} dB, RTF {m['rtf']:.4f}, p99 {m['p99']:.3f} ms, "
                     f"kernels {','.join(m['kernels']['conv_kernel_types'])}, rt_pass {m['rt_pass']}", flush=True)
        else:
            self.log(f"{tag}: does not execute: {err}", flush=True)
        _write_json(done, res)
        self.cache[key] = res
        return res


def _queued(widths: dict) -> list[dict]:
    out = []
    for mid, rec in widths.items():
        out.append({"model": mid, **{u: "fp32" for u in UNITS}})
        if rec["int8"] is not None:
            out.append({"model": mid, **{u: "int8" for u in UNITS}})
    return out


def sweep(in_dir: Path, dev_path: Path, out: Path, *, trials=24, bench_seconds=30.0, reps=3, warmup=100,
          workers=3, log=print) -> dict:
    """NSGA-III search over width x 8-bit units; resumable (OUT/sweep.db). Writes OUT/sweep.json."""
    import optuna
    from optuna.trial import TrialState
    _quiet_quantizer()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    in_dir, out = Path(in_dir), Path(out)
    report = json.loads((in_dir / "ptq.json").read_text())
    dev = load_dev(dev_path)
    if dev["sha256"] != report["dev"]["sha256"]:
        raise SystemExit(f"error: {dev_path} differs from the dev pack ptq used ({report['dev']['path']})")
    if not report["widths"]:
        raise SystemExit("error: ptq.json has no widths")
    for rec in report["widths"].values():
        verify_artifact(rec["entry"]["path"], rec["entry"]["sha256"])
    out.mkdir(parents=True, exist_ok=True)
    sw = Sweep(report, dev, out, bench_seconds=bench_seconds, reps=reps, warmup=warmup, workers=workers, log=log)
    sampler = optuna.samplers.NSGAIIISampler(population_size=SAMPLER["population_size"], seed=SAMPLER["seed"])
    study = optuna.create_study(study_name=STUDY, storage=f"sqlite:///{out / 'sweep.db'}", load_if_exists=True,
                                directions=["maximize", "minimize"], sampler=sampler)
    proto = {"bench": _bench_protocol(bench_seconds, reps, warmup), "ptq_sha256": sha256(in_dir / "ptq.json")}
    if not study.trials:
        study.set_user_attr("protocol", proto)
        for params in _queued(sw.widths):
            study.enqueue_trial(params)
    elif study.user_attrs.get("protocol") != proto:
        raise SystemExit(f"error: {out / 'sweep.db'} was started with another bench protocol or ptq.json; "
                         "resume with the same arguments or use a new --out")
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):  # left by a crash: redo
        study._storage.set_trial_user_attr(t._trial_id, "stale", True)
        study._storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
        study.enqueue_trial(t.params)
    ids = list(sw.widths)

    def objective(trial):
        mid = trial.suggest_categorical("model", ids)
        choices = {u: trial.suggest_categorical(u, ["fp32", "int8"]) for u in UNITS}
        key = sw.key(mid, choices)
        res = sw.evaluate(key)
        trial.set_user_attr("tag", res["tag"])
        if not res["executes"] or res.get("si_sdri") is None:
            raise TrialFailed(f"{res['tag']}: {res.get('error') or 'no scored rows'}")
        return res["si_sdri"], res["rtf"]

    def counted():
        return [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.FAIL))
                if not t.user_attrs.get("stale")]
    remaining = trials - len(counted())
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, catch=(TrialFailed,))
    return write_sweep_json(study, sw, out, bench_seconds, reps, warmup)


def write_sweep_json(study, sw: Sweep, out: Path, bench_seconds, reps, warmup) -> dict:
    results = {}
    for t in study.trials:
        if t.state.name in ("COMPLETE", "FAIL") and not t.user_attrs.get("stale") and "model" in t.params:
            res = sw.evaluate(sw.key(t.params["model"], t.params))
            results[res["tag"]] = res
    ok = [{"id": r["tag"], "si_sdri": r["si_sdri"], "rtf": r["rtf"]} for r in results.values()
          if r["executes"] and r.get("si_sdri") is not None]
    rep = {"version": 1, "study": STUDY, "sampler": SAMPLER, "directions": list(DIRECTIONS),
           "protocol": {**sw.report["protocol"], "bench": _bench_protocol(bench_seconds, reps, warmup),
                        "search_space": {"model": list(sw.widths), "units": {u: list(UNIT_ROLES[u]) for u in UNITS},
                                         "choices": ["fp32", "int8"],
                                         "int8_kind": {k: v["int8"] for k, v in sw.widths.items()}},
                        "trials_including_queued": len([t for t in study.trials
                                                        if not t.user_attrs.get("stale")]),
                        "queued": _queued(sw.widths)},
           "trials": [{"number": t.number, "state": t.state.name, "params": t.params, "values": t.values,
                       "tag": t.user_attrs.get("tag"), "stale": bool(t.user_attrs.get("stale"))}
                      for t in study.trials],
           "results": results, "pareto": pareto_front(ok)}
    _write_json(Path(out) / "sweep.json", rep)
    return rep


# ---------------------------------------------------------------- QAT preparation and measurement

QAT_QMIN, QAT_QMAX = -128, 127
QAT_FALLBACK = "causal24"


def select_qat_width(sweep_report: dict, ptq_report: dict) -> tuple[str, str]:
    """(model id, reason): lowest median RTF among full-INT8 graphs that pass real time, else among
    those that execute, else causal24 (ties by tag)."""
    full = [r for r in sweep_report["results"].values() if r["full_int8"]]
    for label, pool in (("real-time full-INT8", [r for r in full if r["executes"] and r.get("rt_pass")]),
                        ("executing full-INT8 (none passes real time)", [r for r in full if r["executes"]])):
        if pool:
            best = min(pool, key=lambda r: (r["rtf"], r["tag"]))
            return best["model"], f"lowest median RTF among {label}: {best['tag']} ({best['rtf']:.4f})"
    if QAT_FALLBACK not in ptq_report["widths"]:
        raise SystemExit(f"error: no full-INT8 graph executes and {QAT_FALLBACK} is not available")
    return QAT_FALLBACK, "every full-INT8 graph fails execution: causal24"


def qat_cal(in_dir: Path, out: Path, model_id: str | None = None, log=print) -> dict:
    """qat-cal.json: each Conv's symmetric signed input/weight/output scales from the width's S8S8 graph."""
    import onnx
    in_dir = Path(in_dir)
    ptq_report = json.loads((in_dir / "ptq.json").read_text())
    if model_id is None:
        model_id, reason = select_qat_width(json.loads((in_dir / "sweep.json").read_text()), ptq_report)
    else:
        reason = "chosen with --model"
    rec = ptq_report["widths"][model_id]
    s8 = rec["s8s8"]
    verify_artifact(s8["file"], s8["sha256"])
    model = onnx.load(s8["file"])
    if nonzero_signed_zero_points(model):
        raise SystemExit(f"error: {s8['file']} has nonzero signed zero points")
    cal = {"version": 1, "model": model_id, "width": rec["entry"]["width"], "reason": reason,
           "source": {"file": s8["file"], "sha256": s8["sha256"], "kind": "s8s8"},
           "fp32": {"file": rec["entry"]["path"], "sha256": rec["entry"]["sha256"],
                    "best_step": rec["entry"].get("best_step")},
           "qmin": QAT_QMIN, "qmax": QAT_QMAX, "zero_point": 0, "convs": conv_scales(model, rec["entry"])}
    _write_json(out, cal)
    log(f"qat-cal {out}: {model_id} ({reason})")
    return cal


def _qat_manifest(qat_dir: Path) -> Path | None:
    for p in (Path(qat_dir) / "export" / "models.json", Path(qat_dir) / "models.json"):
        if p.exists():
            return p
    return None


def measure(qat_dir: Path, dev_path: Path, in_dir: Path | None = None, *, bench_seconds=30.0, reps=3, warmup=100,
            workers=3, log=print) -> dict:
    """Score and bench the exported QAT graphs (ids ending -qat) like a sweep trial: QAT_DIR/measured.json."""
    from speechlift import bench as b
    import onnx
    qat_dir = Path(qat_dir)
    man = _qat_manifest(qat_dir)
    if man is None:
        raise SystemExit(f"error: no models.json under {qat_dir} (export, models.json)")
    p = (json.loads((Path(in_dir) / "ptq.json").read_text())["protocol"] if in_dir
         else _protocol(CAL_GROUPS, CAL_HOPS, CAL_GROUPS, SCORE_GROUPS))
    dev = load_dev(dev_path)
    rows = search_rows(dev, p["scoring"]["skip_groups"], p["scoring"]["groups"])
    wav = bench_clip(dev, p["scoring"]["skip_groups"], bench_seconds)
    out = []
    for e in json.loads(man.read_text())["models"]:
        if e.get("fixture"):
            continue
        path = man.parent / e["file"]
        verify_artifact(path, e["sha256"])
        model = onnx.load(str(path))
        res = {"tag": e["id"], "model": e["id"], "width": e["width"], "file": str(path), "graph_sha256": e["sha256"],
               "qat": True, "full_int8": True, "all_fp32": False, "quantized_convs": sorted(quantized_convs(model))}
        ok, err = executes(path)
        res.update({"executes": ok, "error": err})
        if ok:
            s = score(path, dev, rows, workers, qat_dir / "scores")
            m = b.bench(path, wav, reps, warmup=warmup)
            _write_json(qat_dir / f"{e['id']}.bench.json", m)
            res.update({"si_sdri": s["si_sdri"], "n": s["n"], "excluded": s["excluded"], "rtf": m["rtf"],
                        "rtfs": m["rtfs"], "p50": m["p50"], "p95": m["p95"], "p99": m["p99"], "bytes": m["bytes"],
                        "peak_rss": m["peak_rss"], "rt_pass": m["rt_pass"], "conditions_ok": m["conditions_ok"],
                        "conv_kernels": m["kernels"]["conv_kernels"],
                        "conv_kernel_types": m["kernels"]["conv_kernel_types"]})
            log(f"{e['id']}: SI-SDRi {s['si_sdri']:.3f} dB, RTF {m['rtf']:.4f}, p99 {m['p99']:.3f} ms, kernels "
                f"{','.join(m['kernels']['conv_kernel_types'])}", flush=True)
        else:
            log(f"{e['id']}: does not execute: {err}", flush=True)
        out.append(res)
    rep = {"version": 1, "models_json": {"path": str(man), "sha256": sha256(man)},
           "protocol": {**p, "bench": _bench_protocol(bench_seconds, reps, warmup)}, "results": out}
    _write_json(qat_dir / "measured.json", rep)
    return rep


# ---------------------------------------------------------------- freeze

REFERENCE = "causal24"
TEST_SEEDS = {"data_sort_seed": 362, "bootstrap_seed_pcg64": 363, "bootstrap_draws": 2000,
              "language_and_singing_sort_seed": 362, "listening_random_seed": 362, "training_seed": 362}


def select_default(cands: list[dict], reference_si: float) -> tuple[dict, str]:
    """Spec T9 rule over measured candidates (dicts with tag, si_sdri, rtf, rt_pass, all_fp32)."""
    ok = [c for c in cands if c.get("executes") and c.get("si_sdri") is not None]
    good = [c for c in ok if c["rt_pass"] and c["si_sdri"] >= reference_si - MAX_LOSS_DB]
    if good:
        return (min(good, key=lambda c: (-c["si_sdri"], c["rtf"], c["tag"])),
                f"real-time pass and within {MAX_LOSS_DB} dB of the reference: highest SI-SDRi, then lowest "
                "median RTF, then ID")
    rt_fp32 = [c for c in ok if c["rt_pass"] and c["all_fp32"]]
    if rt_fp32:
        return (min(rt_fp32, key=lambda c: (-c["si_sdri"], c["rtf"], c["tag"])),
                "no candidate within 1 dB passes real time: best real-time FP32 (quality loss reported)")
    fp32 = [c for c in ok if c["all_fp32"]]
    if not fp32:
        raise SystemExit("error: no FP32 graph executes")
    return (min(fp32, key=lambda c: (c["rtf"], c["tag"])),
            "no graph passes real time: fastest valid FP32 (measured limits disclosed)")


def _brief(r: dict | None) -> dict | None:
    if r is None:
        return None
    keys = ("tag", "model", "width", "units", "int8_kind", "qat", "file", "graph_sha256", "si_sdri", "n", "excluded",
            "rtf", "rtfs", "p50", "p95", "p99", "bytes", "peak_rss", "rt_pass", "conditions_ok", "conv_kernel_types",
            "conv_kernels", "executes", "error")
    return {k: r[k] for k in keys if k in r}


def freeze(in_dir: Path, qat_dir: Path | None, out: Path, qat_note: str | None = None, log=print) -> dict:
    """Select and freeze the deployment (artifacts/frozen.json); every referenced artifact is hashed."""
    import datetime as dt
    in_dir, out = Path(in_dir), Path(out)
    ptq_report = json.loads((in_dir / "ptq.json").read_text())
    sw = json.loads((in_dir / "sweep.json").read_text())
    results = dict(sw["results"])
    for r in results.values():
        if r.get("graph_sha256"):
            verify_artifact(r["file"], r["graph_sha256"])
    ref = results.get(config_tag(REFERENCE, (False,) * 5))
    ref_note = f"{REFERENCE} all-FP32"
    if ref is None or ref.get("si_sdri") is None:
        fp32 = [r for r in results.values() if r["all_fp32"] and r.get("si_sdri") is not None]
        if not fp32:
            raise SystemExit("error: no scored FP32 configuration in sweep.json")
        ref = max(fp32, key=lambda r: (r["width"], r["tag"]))
        ref_note = f"{REFERENCE} FP32 not measured; reference is the widest measured FP32 {ref['tag']}"
    cands = [r for r in results.values()]
    qat = {"status": "missing", "note": qat_note}
    measured = Path(qat_dir) / "measured.json" if qat_dir else None
    if measured is not None and measured.exists():
        mrep = json.loads(measured.read_text())
        for r in mrep["results"]:
            if r.get("graph_sha256"):
                verify_artifact(r["file"], r["graph_sha256"])
        cands += mrep["results"]
        qat = {"status": "measured", "note": qat_note, "results": [_brief(r) for r in mrep["results"]],
               "measured_json": str(measured)}
    elif qat_dir and _qat_manifest(qat_dir):
        qat = {"status": "exported, not measured", "note": qat_note, "models_json": str(_qat_manifest(qat_dir))}
    default, rule = select_default(cands, ref["si_sdri"])
    w = default["model"].removesuffix("-qat")
    full = results.get(config_tag(w, (True,) * 5))
    pair = results.get(config_tag(w, (False,) * 5))
    files = {}

    def add(path):
        if path and Path(path).exists():
            files[os.path.relpath(Path(path).resolve(), out.resolve().parent)] = sha256(path)
    for rec in ptq_report["widths"].values():
        add(rec["entry"]["path"])
        for k in ("s8s8", "u8u8"):
            if k in rec:
                add(rec[k]["file"])
    for r in cands:
        add(r.get("file"))
    for p in (in_dir / "ptq.json", in_dir / "sweep.json", in_dir / "qat-cal.json", ptq_report["models_json"]["path"],
              measured, qat_dir and _qat_manifest(qat_dir)):
        add(p)
    frozen = {"version": 1, "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "selection": {"rule": rule, "reference": ref_note, "reference_si_sdri": ref["si_sdri"],
                            "quality_vs_reference_db": default["si_sdri"] - ref["si_sdri"],
                            "candidates": len(cands), "pareto": sw.get("pareto", [])},
              "default": _brief(default), "full_int8": _brief(full), "fp32_pair": _brief(pair), "qat": qat,
              "dev": ptq_report["dev"], "search_protocol": {**sw["protocol"], "sampler": sw["sampler"],
                                                            "directions": sw["directions"]},
              "test_seeds": TEST_SEEDS, "artifacts": files}
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out, frozen)
    log(f"frozen {out}: default {default['tag']} ({rule}); SI-SDRi {default['si_sdri']:.3f} dB vs reference "
        f"{ref['si_sdri']:.3f}; RTF {default['rtf']:.4f}, p99 {default['p99']:.3f} ms; {len(files)} artifacts hashed")
    return frozen


def verify_frozen(path: Path) -> int:
    """Check every artifact hash recorded in frozen.json; returns the number checked."""
    path = Path(path)
    frozen = json.loads(path.read_text())
    for rel, h in frozen["artifacts"].items():
        verify_artifact(path.resolve().parent / rel, h)
    return len(frozen["artifacts"])


def frozen_graph(frozen_path: Path, frozen: dict, sha: str) -> Path:
    """The frozen ONNX file with this SHA256."""
    for rel, h in frozen["artifacts"].items():
        if h == sha and rel.endswith(".onnx"):
            return Path(frozen_path).resolve().parent / rel
    raise ArtifactHashError(f"graph {sha} is not among the frozen artifacts")


def bench_cpp(frozen_path: Path, dev_path: Path, binary: Path, out: Path, log=print) -> list[dict]:
    """Native timing of the frozen deployment and its FP32 pair (spec T10) with the input and protocol of
    the sweep. Writes a list of bench.bench results plus engine, graph_id and graph_sha256."""
    from speechlift import bench as b
    verify_frozen(frozen_path)
    frozen = json.loads(Path(frozen_path).read_text())
    verify_artifact(dev_path, frozen["dev"]["sha256"])
    proto = frozen["search_protocol"]
    wav = bench_clip(load_dev(dev_path), proto["scoring"]["skip_groups"], proto["bench"]["seconds"])
    picks = {r["tag"]: r["graph_sha256"] for r in (frozen["default"], frozen["fp32_pair"]) if r}
    results = []
    for tag, sha in picks.items():
        m = b.bench(frozen_graph(frozen_path, frozen, sha), wav, proto["bench"]["reps"],
                    warmup=proto["bench"]["warmup_hops"], native=binary)
        results.append({"engine": "C++", "graph_id": tag, "graph_sha256": sha, **m})
        log(f"{tag}: C++ RTF {m['rtf']:.4f}, p99 {m['p99']:.3f} ms, rt_pass {m['rt_pass']}, "
            f"conditions_ok {m['conditions_ok']}", flush=True)
    _write_json(out, results)
    return results


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m speechlift.search", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, scoring=True):
        p.add_argument("--workers", type=int, default=3, help="scoring processes (default 3)")
        if scoring:
            p.add_argument("--bench-seconds", type=float, default=30.0, help="timing input length (default 30)")
            p.add_argument("--reps", type=int, default=3)
            p.add_argument("--warmup", type=int, default=100, help="warm-up hops per repetition (default 100)")

    p = sub.add_parser("ptq", help="full-width S8S8 PTQ per model, U8U8 retry")
    p.add_argument("--models", required=True, type=Path, help="export folder with models.json")
    p.add_argument("--dev", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--include-fixture", action="store_true", help="also quantize the untrained CI fixture")
    p.add_argument("--cal-groups", type=int, default=CAL_GROUPS)
    p.add_argument("--cal-hops", type=int, default=CAL_HOPS)
    p.add_argument("--score-groups", type=int, default=SCORE_GROUPS)
    common(p, scoring=False)
    p = sub.add_parser("sweep", help="NSGA-III mixed-precision search")
    p.add_argument("--in", dest="inp", required=True, type=Path)
    p.add_argument("--dev", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--trials", type=int, default=24, help="total trials including the queued ones (default 24)")
    common(p)
    p = sub.add_parser("qat-cal", help="write qat-cal.json for the QAT width")
    p.add_argument("--in", dest="inp", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", help="override the selected model id (default: spec rule from sweep.json)")
    p = sub.add_parser("measure", help="score and bench the exported QAT graphs")
    p.add_argument("--qat", required=True, type=Path)
    p.add_argument("--dev", required=True, type=Path)
    p.add_argument("--in", dest="inp", type=Path, help="search folder (scoring protocol from ptq.json)")
    common(p)
    p = sub.add_parser("freeze", help="select and freeze the deployment")
    p.add_argument("--in", dest="inp", required=True, type=Path)
    p.add_argument("--qat", type=Path)
    p.add_argument("--qat-note", help="QAT status note, e.g. why export or timing is missing")
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("verify", help="check every artifact hash in frozen.json")
    p.add_argument("--frozen", required=True, type=Path)
    p = sub.add_parser("bench-cpp", help="native timing of the frozen deployment and its FP32 pair")
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--dev", required=True, type=Path)
    p.add_argument("--binary", type=Path, default=Path("build/cpp/speechlift_cpp"))
    p.add_argument("--out", required=True, type=Path, help="bench-cpp.json next to frozen.json")
    p = sub.add_parser("bench", help="bench one graph (pinned fresh process)")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--dev", required=True, type=Path)
    p.add_argument("--skip-groups", type=int, default=CAL_GROUPS)
    p.add_argument("--out", type=Path)
    common(p)
    args = ap.parse_args(argv)
    try:
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
    except ImportError:
        pass
    try:
        if args.cmd == "ptq":
            ptq(args.models, args.dev, args.out, include_fixture=args.include_fixture, cal_groups=args.cal_groups,
                cal_hops=args.cal_hops, score_groups=args.score_groups, workers=args.workers)
        elif args.cmd == "sweep":
            rep = sweep(args.inp, args.dev, args.out, trials=args.trials, bench_seconds=args.bench_seconds,
                        reps=args.reps, warmup=args.warmup, workers=args.workers)
            print(f"sweep.json {args.out / 'sweep.json'}: {len(rep['results'])} configurations, "
                  f"pareto {', '.join(rep['pareto'])}")
        elif args.cmd == "qat-cal":
            qat_cal(args.inp, args.out, args.model)
        elif args.cmd == "measure":
            measure(args.qat, args.dev, args.inp, bench_seconds=args.bench_seconds, reps=args.reps,
                    warmup=args.warmup, workers=args.workers)
        elif args.cmd == "freeze":
            freeze(args.inp, args.qat, args.out, args.qat_note)
        elif args.cmd == "verify":
            print(f"{verify_frozen(args.frozen)} artifacts match {args.frozen}")
        elif args.cmd == "bench-cpp":
            if not args.binary.is_file():
                print(f"error: {args.binary} not built", file=sys.stderr)
                return 2
            bench_cpp(args.frozen, args.dev, args.binary, args.out)
        elif args.cmd == "bench":
            from speechlift import bench as b
            res = b.bench(args.model, bench_clip(load_dev(args.dev), args.skip_groups, args.bench_seconds),
                          args.reps, warmup=args.warmup)
            if args.out:
                _write_json(args.out, res)
            print(json.dumps({k: res[k] for k in ("rtf", "rtfs", "p50", "p95", "p99", "bytes", "peak_rss",
                                                  "governor", "temp_c", "load", "rt_pass", "pinning")}))
            print(f"conv kernels: {json.dumps(res['kernels']['conv_kernels'])}")
    except ArtifactHashError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def bench(model: Path, wav: np.ndarray, reps=3, **kw) -> dict:
    """search.bench: see speechlift.bench.bench (fresh process pinned with taskset -c 3)."""
    from speechlift import bench as b
    return b.bench(model, wav, reps, **kw)


if __name__ == "__main__":
    sys.exit(main())
