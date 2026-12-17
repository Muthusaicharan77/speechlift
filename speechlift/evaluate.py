"""Held-out evaluation and result tables (spec T11, "Evaluation protocol").

    python -m speechlift.evaluate torch  --data DATA --checkpoints CKPTS --frozen FROZEN --out OUT/eval
    python -m speechlift.evaluate report --data artifacts/data --torch-results artifacts/torch-eval
                                         --frozen artifacts/frozen.json --bench artifacts/search --out results

`torch` (Kaggle) scores the unprocessed input, the oracle mask, Conv-TasNet and offline24 on the test
and challenge packs, plus the QAT checkpoint if frozen.json has no QAT graph that ran on the Pi. It
writes test.csv, language.csv, singing.csv (one row per variant and clip) and meta.json, then
torch-eval.zip (those files) and edge-test.zip (the held-out packs), each with SHA256SUMS.

`report` (Pi, no Torch) checks every frozen hash before it opens a held-out pack or result, scores the
frozen ONNX graphs through `stream.process` (10 ms hops, output n aligned to input n) and writes:

- quality.csv: main rows; mean SI-SDRi and background SDR with 95 % intervals, overall and by DBR
- deltas.csv, quiet_loud.csv, quiet_loud_deltas.csv: 8-bit minus width-matched FP32 (paired), and
  one-second dialogue windows split at the median 0 dB dev window RMS (windows without dialogue are
  in neither half; silent_windows counts them)
- language.csv, singing.csv, singing_listening.csv: challenge tables and clips to listen to
- pi.csv, pareto.svg: timing of every measured graph, and dev SI-SDRi against median RTF
- clips/*.csv, hashes.json, README.md: per-clip rows, input/output hashes, model IDs and settings

A row that could not be measured keeps its place with the reason in `status`. Nothing written depends on
the time or on absolute paths, so a rerun on the same artifacts gives identical files.

Native timing is optional: bench-cpp.json next to frozen.json, a list of `bench.bench` results that
also carry "engine", "graph_id" and "graph_sha256".
"""

import argparse
import csv
import io
import json
import os
import re
import sys
import zipfile
from html import escape
from pathlib import Path

import numpy as np

from speechlift import dsp, metrics, search, stream
from speechlift.search import ArtifactHashError, sha256, verify_artifact

SR = stream.SR
DBRS = ("-6", "+0", "+6")
LANGUAGES = ("english", "german", "spanish")
BACKGROUND_ONLY, SINGING = "background only", "singing"
PACKS = ("test", "challenge")
TABLES = ("test", "language", "singing")
DATA_FILES = ("test.npz", "challenge.npz", "manifest.jsonl")
TORCH_ROWS = {"input": "input", "oracle": "oracle", "tasnet": "Conv-TasNet", "offline24": "offline24"}
TEXT_COLUMNS = ("variant", "id", "dbr", "group", "condition", "pair")
LEVELS = ("quiet", "loud")
LISTEN = 4
BUFFERING_MS = 1000 * dsp.N_FFT / SR  # the first output hop needs 320 input samples
REPO = Path(__file__).resolve().parents[1]
# Directories in an error text: those before a .onnx file, and any absolute or ~ path except the graph's
# own node names (/inp/Conv, /blocks.0/conv/Conv, /out/Conv). A bare home folder goes completely.
_DIRS = re.compile(r"""[^\s'":]*/(?=[^\s/'":]+\.onnx)"""
                   r"""|(?<![\w./])(?:~|\.\.?)?/(?!/|(?:inp|blocks\.\d+|out)/)"""
                   r"""(?:home/[^\s/'":]+(?=[\s'":]|$)|(?:[^\s/'":]+/)*)""")


# ---------------------------------------------------------------- files

def _csv_text(rows: list[dict], decimals: int | None = None) -> str:
    """CSV with the union of the rows' columns; None and absent cells are empty. Floats have nine
    significant digits, after rounding to `decimals` if given."""
    def cell(v):
        if not isinstance(v, float):
            return v
        return format((v if decimals is None else round(v, decimals)) + 0.0, ".9g")
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(dict.fromkeys(c for r in rows for c in r)), lineterminator="\n")
    w.writeheader()
    w.writerows({c: cell(v) for c, v in r.items()} for r in rows)
    return out.getvalue()


def read_rows(path) -> list[dict]:
    """Per-clip rows back from CSV: numbers as float, empty cells as None."""
    with open(path, newline="") as f:
        return [{c: v if c in TEXT_COLUMNS else float(v) if v else None for c, v in r.items()}
                for r in csv.DictReader(f)]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _write_zip(path: Path, files: list[Path]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
        z.writestr("SHA256SUMS", "".join(f"{sha256(f)}  {f.name}\n" for f in files))
    os.replace(tmp, path)


def no_dirs(text: str) -> str:
    """An error text without the directories of the paths in it, fit to be published."""
    return _DIRS.sub("", text)


# ---------------------------------------------------------------- joins

def join_rows(left: list[dict], right: list[dict], keys=("id", "dbr")) -> list[dict]:
    """One merged row per key in left order. A key on one side only raises KeyError, a repeated key
    ValueError. Other columns present on both sides become NAME_left and NAME_right."""
    def index(rows):
        out = {}
        for r in rows:
            k = tuple(r[c] for c in keys)
            if k in out:
                raise ValueError(f"duplicate row {k}")
            out[k] = r
        return out
    a, b = index(left), index(right)
    unmatched = sorted(a.keys() ^ b.keys())
    if unmatched:
        raise KeyError(f"{len(unmatched)} rows without a partner, first {unmatched[0]}")
    out = []
    for k, ra in a.items():
        rb = b[k]
        both = (ra.keys() & rb.keys()) - set(keys)
        out.append({**{(f"{c}_left" if c in both else c): v for c, v in ra.items()},
                    **{(f"{c}_right" if c in both else c): v for c, v in rb.items()}})
    return out


# ---------------------------------------------------------------- per-clip scores

def load_pack(data_dir, name: str) -> dict:
    with np.load(Path(data_dir) / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def row_key(pack: dict, i: int) -> dict:
    """Identity of a pack row: id, dbr, group; challenge rows add condition, singing rows also pair."""
    rid = str(pack["ids"][i])
    key = {"id": rid, "dbr": "", "group": str(pack["groups"][i])}
    if "condition" not in pack:
        return {**key, "dbr": rid.rsplit(":dbr", 1)[1]}
    cond = str(pack["condition"][i])
    if cond in LANGUAGES:
        return {**key, "dbr": "+0", "condition": cond}
    return {**key, "condition": cond, "pair": rid.split(":", 2)[2]}


def unprocessed(x, d, b):
    """The input as its own dialogue and background estimate."""
    return x, x


def oracle(x, d, b):
    D, B = np.abs(dsp.stft(d)), np.abs(dsp.stft(b))
    d_hat = dsp.istft(D / (D + B + 1e-8) * dsp.stft(x), len(x))
    return d_hat, x - d_hat


def _minus(a, b):
    return None if a is None or b is None else a - b


def _quality(x, d, b, d_hat, b_hat) -> dict:
    si, si_in = metrics.si_sdr(d, d_hat), metrics.si_sdr(d, x)
    return {"si_sdr": si, "input_si_sdr": si_in, "si_sdri": _minus(si, si_in),
            "bg_sdr": metrics.sdr(b, b_hat), "input_bg_sdr": metrics.sdr(b, x)}


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


def score_row(pack: dict, i: int, estimate) -> dict:
    """Scores of one clip; estimate(x, d, b) -> (d_hat, b_hat), both aligned to x."""
    d, b = pack["d"][i], pack["b"][i]
    x = d + b
    d_hat, b_hat = estimate(x, d, b)
    row = row_key(pack, i)
    if d_hat.shape != x.shape or not np.isfinite(d_hat).all():
        raise ValueError(f"{row['id']}: prediction has shape {d_hat.shape} or nonfinite samples")
    if row.get("condition") in (BACKGROUND_ONLY, SINGING):
        row.update({"output_ratio_db": metrics.output_ratio_db(d_hat, x),
                    "leakage_db": metrics.projected_leakage_db(d_hat, pack["v"][i])})
    else:
        row.update(_quality(x, d, b, d_hat, b_hat))
    if "condition" not in row:
        for k in range(len(x) // SR):  # one-second nonoverlapping windows
            w = slice(k * SR, (k + 1) * SR)
            q = _quality(x[w], d[w], b[w], d_hat[w], b_hat[w])
            row.update({f"w{k}_rms": _rms(d[w]), f"w{k}_si_sdri": q["si_sdri"], f"w{k}_bg_sdr": q["bg_sdr"]})
    # nine digits, as stored in the clip CSVs, so tables never depend on a round trip
    return {c: float(format(v, ".9g")) if isinstance(v, float) else v for c, v in row.items()}


def table_of(row: dict) -> str:
    cond = row.get("condition")
    return "test" if cond is None else "language" if cond in LANGUAGES else "singing"


def _ort_chunk(graph, data_dir, name, rows) -> list[dict]:
    pack, st = load_pack(data_dir, name), stream.Stream(graph)

    def estimate(x, d, b):
        st.reset()
        d_hat = stream.process(st, x)
        return d_hat, x - d_hat
    return [score_row(pack, int(i), estimate) for i in rows]


def score_graph(graph: Path, data_dir: Path, sizes: dict[str, int], workers: int) -> list[dict]:
    """All held-out rows of one step graph, streamed, in pack order."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futures = [ex.submit(_ort_chunk, str(graph), str(data_dir), name, part)
                   for name, n in sizes.items() for part in np.array_split(np.arange(n), min(workers, n))]
        return [r for f in futures for r in f.result()]


def check_rows(rows: list[dict], expected: list[dict]) -> list[dict]:
    """rows, after an exact join with the pack's own IDs, ratios and groups."""
    for r in join_rows(expected, rows):
        if r["group_left"] != r["group_right"]:
            raise ValueError(f"{r['id']}: group {r['group_right']}, pack says {r['group_left']}")
    return rows


# ---------------------------------------------------------------- torch (Kaggle)

def _load_frozen(path: Path) -> dict:
    frozen = json.loads(Path(path).read_text())
    if frozen["test_seeds"] != search.TEST_SEEDS:
        raise SystemExit(f"error: {path} froze other test seeds: {frozen['test_seeds']}")
    return frozen


def _runs(r: dict | None) -> bool:
    return bool(r and r.get("executes") and r.get("si_sdri") is not None)


def torch_estimators(checkpoints: Path, manifest_sha: str, frozen: dict, device: str) -> tuple[dict, dict]:
    """({variant: (estimate, info)}, {variant: reason}) for tasnet, offline24 and, if the Pi has no QAT
    result, the newest QAT checkpoint."""
    import torch
    from speechlift import export, models, train
    train._setup_torch()
    dev = train._device(device)
    states, missing = {}, {}
    for name in ("tasnet", "offline24"):
        state = train.load_best([checkpoints], name)
        if state is None:
            missing[name] = f"no {name} best.pt among the checkpoints"
        else:
            states[name] = state
    if not any(_runs(r) for r in frozen["qat"].get("results", [])):
        found = [s for m in models.MODELS if m.startswith("causal")
                 if (s := train.load_best([checkpoints], m, mode="qat")) is not None]
        if found:
            state = max(found, key=lambda s: s["run_id"].rsplit("-", 1)[-1])
            states[f"{state['model_name']}-qat"] = state
        else:
            missing["qat"] = "no QAT best.pt among the checkpoints"
    out = {}
    for name, state in states.items():
        if state["manifest_sha256"] != manifest_sha:
            raise SystemExit(f"error: {name} was trained on manifest {state['manifest_sha256']}, "
                             f"the data has {manifest_sha}")
        sep = models.build(state["model_name"])
        if state.get("mode") == "qat":
            models.fake_quantize(sep.net, state["qat_cal"])
        sep.load_state_dict(state["model"])
        sep = sep.to(dev).eval()

        def estimate(x, d, b, sep=sep):
            with torch.inference_mode():
                d_hat = sep(torch.from_numpy(x)[None].to(dev))[0][0].cpu().numpy()
            return d_hat, x - d_hat
        path = Path(state["_path"])
        out[name] = (estimate, {"model": state["model_name"], "run_id": state["run_id"],
                                "best_step": int(state["next_step"]), "run_steps": export.run_steps(path.parent, state),
                                "checkpoint_sha256": sha256(path), "torch": str(torch.__version__), "device": str(dev)})
    return out, missing


def write_torch_results(data_dir: Path, frozen_path: Path, out: Path, estimators: dict, missing: dict) -> None:
    """Score every estimator on both packs; write the clip CSVs, meta.json and the two bundles."""
    data_dir, out = Path(data_dir), Path(out)
    packs = {name: load_pack(data_dir, name) for name in PACKS}
    tables = {t: [] for t in TABLES}
    for variant, (estimate, _info) in estimators.items():
        for pack in packs.values():
            for i in range(len(pack["ids"])):
                row = score_row(pack, i, estimate)
                tables[table_of(row)].append({"variant": variant, **row})
        print(f"scored {variant}", flush=True)
    for t, rows in tables.items():
        _write(out / f"{t}.csv", _csv_text(rows))
    meta = {"version": 1, "frozen_sha256": sha256(frozen_path),
            "data": {f: sha256(data_dir / f) for f in DATA_FILES},
            "files": {f"{t}.csv": sha256(out / f"{t}.csv") for t in TABLES},
            "variants": {v: info for v, (_e, info) in estimators.items()}, "missing": missing}
    _write(out / "meta.json", json.dumps(meta, indent=2) + "\n")
    _write_zip(out / "torch-eval.zip", [out / f"{t}.csv" for t in TABLES] + [out / "meta.json"])
    _write_zip(out / "edge-test.zip", [p for f in (*DATA_FILES, "report.json") if (p := data_dir / f).exists()])


def run_torch(data_dir: Path, checkpoints: Path, frozen_path: Path, out: Path, device: str) -> None:
    """The frozen graphs normally stay on the Pi: those that are present next to frozen.json are checked,
    and meta.json ties the results to this exact frozen.json, which `report` requires."""
    frozen = _load_frozen(frozen_path)
    present = {f: h for f, h in frozen["artifacts"].items() if (Path(frozen_path).parent / f).exists()}
    for f, h in present.items():
        verify_artifact(Path(frozen_path).parent / f, h)
    print(f"frozen.json: {len(present)} of {len(frozen['artifacts'])} artifacts present here, all match")
    if (Path(data_dir) / "dev.npz").exists():
        verify_artifact(Path(data_dir) / "dev.npz", frozen["dev"]["sha256"])
    models, missing = torch_estimators(checkpoints, sha256(Path(data_dir) / "manifest.jsonl"), frozen, device)
    for name, why in missing.items():
        print(f"warning: {name} not evaluated: {why}", file=sys.stderr)
    write_torch_results(data_dir, frozen_path, out,
                        {"input": (unprocessed, {}), "oracle": (oracle, {}), **models}, missing)
    print(f"torch-eval.zip and edge-test.zip in {out}")


# ---------------------------------------------------------------- report: rows to evaluate

def deployment_rows(frozen: dict, sweep: dict, torch_qat: str | None) -> list[dict]:
    """Planned ONNX rows: causal24 FP32, width-matched FP32 if different, full PTQ, QAT, and the frozen
    deployment if different. `result` is the measured dev/timing record, `reason` says why a row has none.
    torch_qat is the variant ID of a QAT checkpoint scored in Torch instead."""
    results, default = sweep["results"], frozen["default"]
    qats = frozen["qat"].get("results", [])
    out = []

    def base(r):
        return r["model"].removesuffix("-qat")

    def add(row, vid, model, r, reason):
        out.append({"row": row, "id": vid, "base": model, "result": r if _runs(r) else None,
                    "int8": bool(r and (r.get("qat") or "int8" in r["units"].values())),
                    "reason": None if _runs(r) else no_dirs((r or {}).get("error") or reason)})

    models = [base(default), *map(base, qats), *([torch_qat.removesuffix("-qat")] if torch_qat else [])]
    for m in dict.fromkeys([search.REFERENCE, *models]):
        tag = search.config_tag(m, (False,) * 5)
        name = f"{m} FP32" if m == search.REFERENCE else f"width-matched FP32 ({m})"
        add(name, tag, m, results.get(tag), "not measured in the dev sweep")
    m = base(default)
    add("full PTQ", search.config_tag(m, (True,) * 5), m, frozen["full_int8"], f"no full 8-bit {m} in the dev sweep")
    for r in qats:
        add("QAT", r["tag"], base(r), r, "no measured result")
    if not qats:
        note = frozen["qat"].get("note")
        add("QAT", torch_qat or "qat", models[-1], None,
            f"QAT {frozen['qat']['status']}" + (f": {note}" if note else ""))
    if default["tag"] not in {r["id"] for r in out}:
        add("frozen deployment", default["tag"], m, default, None)
    for r in out:
        r["int8"] = r["int8"] or r["id"] == torch_qat
    return out


def _graph_path(frozen_path: Path, frozen: dict, sha: str) -> Path:
    for rel, h in frozen["artifacts"].items():
        if h == sha and rel.endswith(".onnx"):
            return Path(frozen_path).resolve().parent / rel
    raise ArtifactHashError(f"graph {sha} is not among the frozen artifacts")


# ---------------------------------------------------------------- report: statistics

def _grouped(rows, col) -> dict[str, list[float]]:
    out = {}
    for r in rows:
        if r[col] is not None:
            out.setdefault(r["group"], []).append(r[col])
    return out


def _interval(name: str, stats) -> dict:
    return dict(zip((name, f"{name}_lo", f"{name}_hi"), stats or (None,) * 3))


def mean_ci(name: str, rows: list[dict], col: str) -> dict:
    groups = _grouped(rows, col)
    return _interval(name, metrics.bootstrap_mean(groups) if groups else None)


def delta_ci(name: str, joined: list[dict], col: str) -> dict:
    """Paired left - right of a joined column; rows missing on a side are dropped."""
    both = [{**r, "group": r["group_left"]} for r in joined
            if r[f"{col}_left"] is not None and r[f"{col}_right"] is not None]
    a, b = _grouped(both, f"{col}_left"), _grouped(both, f"{col}_right")
    return _interval(name, metrics.bootstrap_paired(a, b) if a else None)


def _counts(rows) -> dict:
    return {"n": len(rows), "groups": len({r["group"] for r in rows}),
            "excluded_si_sdr": sum(r["si_sdri"] is None for r in rows),
            "excluded_bg_sdr": sum(r["bg_sdr"] is None for r in rows)}


def _quality_cells(rows) -> dict:
    return {**_counts(rows), **mean_ci("si_sdri", rows, "si_sdri"), **mean_ci("bg_sdr", rows, "bg_sdr")}


def _delta_cells(a, b, keys=("id", "dbr")) -> dict:
    joined = join_rows(a, b, keys)
    return {**_counts(a), **delta_ci("si_sdri_delta", joined, "si_sdri"), **delta_ci("bg_sdr_delta", joined, "bg_sdr")}


def _by_dbr(rows):
    yield "all", rows
    for dbr in DBRS:
        yield dbr, [r for r in rows if r["dbr"] == dbr]


def quality_cells(rows: list[dict]) -> dict:
    out = {**_quality_cells(rows), "bg_sdr_unprocessed": mean_ci("m", rows, "input_bg_sdr")["m"]}
    for dbr, part in list(_by_dbr(rows))[1:]:
        for col in ("si_sdri", "bg_sdr"):
            out.update(mean_ci(f"{col}_dbr{dbr}", part, col))
    return out


def quiet_cut(dev: dict) -> float:
    """Median dialogue RMS of the non-silent one-second windows of the 0 dB dev rows."""
    rows = [i for i, rid in enumerate(dev["ids"]) if str(rid).endswith(":dbr+0")]
    levels = [_rms(w) for i in rows for w in np.asarray(dev["d"][i]).reshape(-1, SR)]
    return float(np.median([v for v in levels if v >= metrics.MIN_REF_RMS]))


def window_rows(rows: list[dict], cut: float) -> list[dict]:
    """One row per one-second window: quiet if its own dialogue reference is below the cut, else loud;
    silent (in neither half) if it holds no dialogue by the rule quiet_cut uses."""
    def level(rms):
        return "silent" if rms < metrics.MIN_REF_RMS else "quiet" if rms < cut else "loud"
    return [{"id": r["id"], "dbr": r["dbr"], "window": k, "group": r["group"],
             "level": level(r[f"w{k}_rms"]),
             "si_sdri": r[f"w{k}_si_sdri"], "bg_sdr": r[f"w{k}_bg_sdr"]}
            for r in rows for k in range(sum(c.endswith("_rms") for c in r))]


def _silent(windows: list[dict]) -> int:
    return sum(r["level"] == "silent" for r in windows)


def singing_cells(rows: list[dict]) -> dict:
    sing = [r for r in rows if r["condition"] == SINGING]
    clean = [r for r in rows if r["condition"] == BACKGROUND_ONLY]
    pairs = join_rows(sing, clean, keys=("pair",))
    return {"n_pairs": len(pairs), "groups": len({r["group"] for r in sing}),
            "excluded_leakage": sum(r["leakage_db"] is None for r in sing),
            **mean_ci("output_ratio_background_only_db", clean, "output_ratio_db"),
            **mean_ci("output_ratio_singing_db", sing, "output_ratio_db"),
            **delta_ci("output_ratio_change_db", pairs, "output_ratio_db"),
            **mean_ci("leakage_db", sing, "leakage_db")}


def listening_rows(variant: str, rows: list[dict]) -> list[dict]:
    """The highest-leakage singing clips and a random draw (PCG64 seed 362) from all singing clips."""
    sing = sorted((r for r in rows if r["condition"] == SINGING and r["leakage_db"] is not None),
                  key=lambda r: r["id"])
    top = sorted(sing, key=lambda r: (-r["leakage_db"], r["id"]))[:LISTEN]
    rng = np.random.Generator(np.random.PCG64(search.TEST_SEEDS["listening_random_seed"]))
    drawn = [sing[i] for i in rng.choice(len(sing), min(LISTEN, len(sing)), replace=False)]
    return [{"variant": variant, "pick": pick, "id": r["id"], "group": r["group"], "leakage_db": r["leakage_db"],
             "output_ratio_db": r["output_ratio_db"]}
            for pick, picked in (("highest leakage", top), ("random", drawn)) for r in picked]


# ---------------------------------------------------------------- report: timing and Pareto plot

def _timing_cells(r: dict, kernels) -> dict:
    return {"conv_kernel_types": ";".join(kernels) if kernels else "not recorded", "model_bytes": r["bytes"],
            "rtf": r["rtf"], "p99_ms": r["p99"], "peak_rss_bytes": r["peak_rss"], "buffering_ms": BUFFERING_MS,
            "real_time_pass": "yes" if r["rt_pass"] else "no"}


def native_rows(path: Path, entries: list[dict]) -> list[dict]:
    """C++ rows for the given entries (the frozen selection and its FP32 pair)."""
    path = Path(path)
    by_id = {r["graph_id"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    shas = {e["id"]: e["result"]["graph_sha256"] for e in entries if e["result"]}
    for gid, r in by_id.items():
        if shas.get(gid) != r["graph_sha256"]:
            raise ArtifactHashError(f"{path}: {gid} was timed with graph {r['graph_sha256']}, frozen {shas.get(gid)}")
    out = []
    for e in entries:
        r = by_id.get(e["id"])
        row = {"engine": r["engine"] if r else "C++", "graph_id": e["id"], "row": e["row"]}
        if r:
            row.update({"status": "measured", **_timing_cells(r, r.get("kernels", {}).get("conv_kernel_types"))})
        else:
            row["status"] = f"not in {path.name}" if path.exists() else f"no native bench ({path.name} not found)"
        out.append(row)
    return out


def _ticks(lo: float, hi: float, n=5) -> list[float]:
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw * 0.999)
    return [float(round(k * step, 10)) for k in range(int(np.floor(lo / step)), int(np.ceil(hi / step)) + 1)]


def pareto_svg(points: list[dict], front: list[str], default: str) -> str:
    """Dev SI-SDRi against median RTF; nondominated points in colour, named in the right margin."""
    ink, muted, grid, accent, rest = "#191919", "#666666", "#e4e4e4", "#257de0", "#a6a6a6"
    left, top, right, bottom = 70, 76, 500, 390
    ys = [p["si_sdri"] for p in points]
    pad = max(0.1, 0.05 * (max(ys) - min(ys)))
    xt, yt = _ticks(0, max(p["rtf"] for p in points) * 1.02), _ticks(min(ys) - pad, max(ys) + pad)

    def px(v):
        return round(left + v / xt[-1] * (right - left), 2)

    def py(v):
        return round(bottom - (v - yt[0]) / (yt[-1] - yt[0]) * (bottom - top), 2)

    def text(x, y, s, fill=muted, anchor="start", size=12, extra=""):
        return f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" text-anchor="{anchor}"{extra}>{escape(s)}</text>'
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 450" width="760" height="450" '
           'font-family="system-ui, sans-serif">', '<rect width="760" height="450" fill="#ffffff"/>',
           text(left, 26, "Validation quality against Raspberry Pi 5 speed", ink, size=16),
           text(left, 46, "Upper left is better. IDs: stem/head, then blocks 1-4; 8 = 8-bit, f = FP32.")]
    for v in xt:
        out += [f'<line x1="{px(v)}" y1="{top}" x2="{px(v)}" y2="{bottom}" stroke="{grid}"/>',
                text(px(v), bottom + 18, f"{v:g}", anchor="middle")]
    for v in yt:
        out += [f'<line x1="{left}" y1="{py(v)}" x2="{right}" y2="{py(v)}" stroke="{grid}"/>',
                text(left - 8, py(v) + 4, f"{v:g}", anchor="end")]
    out += [text((left + right) / 2, bottom + 42, "Median real-time factor (Python streaming, one core)", anchor="middle"),
            text(20, (top + bottom) / 2, "Mean validation SI-SDRi (dB)", anchor="middle",
                 extra=f' transform="rotate(-90 20 {(top + bottom) / 2})"')]
    best = [p for i in front for p in points if p["id"] == i]
    path = " ".join(f"{px(p['rtf'])},{py(p['si_sdri'])}" for p in best)
    out.append(f'<polyline points="{path}" fill="none" stroke="{accent}" stroke-width="2"/>')
    named = sorted([*best, *(p for p in points if p["id"] == default and default not in front)],
                   key=lambda p: (-p["si_sdri"], p["id"]))
    y, labels = top, []
    for k, p in enumerate(named):  # labels at least 17 px apart, leaving room for those below
        y = min(max(y, py(p["si_sdri"])), bottom - 17 * (len(named) - 1 - k))
        labels.append((p, y))
        y += 17
    for p, y in labels:
        out.append(f'<line x1="{px(p["rtf"])}" y1="{py(p["si_sdri"])}" x2="{right + 14}" y2="{round(y, 2)}" '
                   f'stroke="{rest}" stroke-width="0.75" stroke-dasharray="2 3"/>')
    for p in sorted(points, key=lambda p: (p["id"] in front, p["id"])):
        on = p["id"] in front
        out.append(f'<circle class="{"front" if on else "dominated"}" cx="{px(p["rtf"])}" cy="{py(p["si_sdri"])}" '
                   f'r="{6 if on else 5}" fill="{accent if on else rest}" '
                   f'stroke="{ink if p["id"] == default else "#ffffff"}" stroke-width="2"><title>{escape(p["id"])}: '
                   f'{p["si_sdri"]:.2f} dB, RTF {p["rtf"]:.3f}</title></circle>')
    for p, y in labels:
        out.append(text(right + 18, round(y + 4, 2), p["id"] + (" (frozen)" if p["id"] == default else ""), ink))
    for x, label, fill, edge in ((left, "nondominated", accent, "#ffffff"), (left + 110, "dominated", rest, "#ffffff"),
                                 (left + 200, "dark outline: frozen deployment", "#ffffff", ink)):
        out += [f'<circle cx="{x + 5}" cy="60" r="5" fill="{fill}" stroke="{edge}" stroke-width="2"/>',
                text(x + 15, 64, label)]
    return "\n".join([*out, "</svg>"]) + "\n"


# ---------------------------------------------------------------- report

def _readme(entries, meta, sweep, frozen, data_report, cut, silent, tables) -> str:
    bench, pi = sweep["protocol"]["bench"], json.loads((REPO / "env" / "platforms.json").read_text())["pi"]
    governors = sorted({r.get("governor") or "not recorded" for r in sweep["results"].values() if _runs(r)})
    main = tables["quality.csv"]
    n = main[0]
    singing = tables["singing.csv"][0]
    shas = {e["id"]: f"graph `{e['result']['graph_sha256'][:12]}`" for e in entries if e["result"]}
    lines = ["# Results", "",
             "Written by `python -m speechlift.evaluate report`; do not edit. Input and output hashes are in "
             "`hashes.json`, per-clip rows in `clips/`.", "",
             "A personal research project on simulated soundtrack mixes (data source: "
             f"{data_report['source']}), with measured Raspberry Pi 5 results.", "",
             "## Model IDs", "", "| Row | ID | Engine | Status | Source |", "|---|---|---|---|---|"]
    for r in main:
        info = meta["variants"].get(r["id"], {})
        source = shas.get(r["id"]) or (f"run {info['run_id']}, best step {info.get('best_step')} of "
                                       f"{info.get('run_steps')}" if "run_id" in info else "")
        mark = " (frozen deployment)" if r["frozen_deployment"] else ""
        status = " ".join(r["status"].split()).replace("|", "/")
        lines.append(f"| {r['row']}{mark} | {r['id']} | {r['engine']} | {status} | {source} |")
    seeds = frozen["test_seeds"]
    lines += ["", f"Selection rule: {frozen['selection']['rule']}. Development SI-SDRi against "
              f"{frozen['selection']['reference']}: {frozen['selection']['quality_vs_reference_db']:+.3f} dB.", "",
              "## Device and timing", "",
              f"- Raspberry Pi 5, Debian {pi['debian']}, {pi['machine']}, Python {pi['python'].split()[0]}; "
              f"CPU governor: {', '.join(governors)}.",
              f"- {bench['reps']} repetitions of a {bench['seconds']:g} s input on core {bench['core']}, one thread, after "
              f"{bench['warmup_hops']} warm-up hops. DSP and output copies are timed; WAV I/O and ORT start-up are not.",
              f"- Buffering is {BUFFERING_MS:g} ms (320 samples); the network looks at no future frame.",
              "- `conv_kernel_types` lists the kernels ORT ran. An 8-bit graph that shows only float kernels there is a "
              "QDQ graph executed in float.", "",
              "## Scoring", "",
              f"- Main set: {n['n']} mixtures from {n['groups']} groups. Excluded rows (reference RMS below 1e-5): "
              f"{n['excluded_si_sdr']} for SI-SDR, {n['excluded_bg_sdr']} for background SDR.",
              f"- Intervals: percentile 95 %, {seeds['bootstrap_draws']} group bootstrap draws, PCG64 seed "
              f"{seeds['bootstrap_seed_pcg64']}. Deltas are paired.",
              f"- Quiet windows have a dialogue RMS below {cut:.6g}, the median of the non-silent 0 dB development "
              f"windows. {silent} windows of the main set have no dialogue (RMS below 1e-5) and count as neither "
              "quiet nor loud.",
              "- `oracle` applies the magnitude-ratio mask of the true stems with the mixture phase. "
              "`bg_sdr_unprocessed` takes the mixture itself as the background estimate.", "",
              "## Limits", "",
              "- All mixtures are simulated, mono, 16 kHz, 4 s long. There was no listening or intelligibility study.",
              "- In the language test, language, read-speech corpus (LibriSpeech for English, MLS for German and "
              "Spanish) and recording conditions change together, so differences are not due to language alone.",
              f"- The singing test adds solo singing artificially to music and effects ({singing['n_pairs']} pairs, "
              f"{singing['groups']} singers) and has no spoken dialogue.",
              *(f"- Data note: {note}" for note in data_report.get("notes", []))]
    return "\n".join(lines) + "\n"


def _heads(entries: list[dict], meta: dict, clips: dict, default: str) -> list[dict]:
    """The leading cells of every main row, in table order."""
    planned = [{"row": name, "id": v, "reason": meta["missing"].get(v, "not in the Torch results")}
               for v, name in TORCH_ROWS.items()] + entries
    heads = []
    for e in planned:
        engine = "ORT on the Pi" if e.get("result") else "NumPy" if e["id"] in ("input", "oracle") else "Torch"
        done = e["id"] in clips
        heads.append({"row": e["row"], "id": e["id"], "engine": engine if done else "",
                      "frozen_deployment": "yes" if e["id"] == default else "",
                      "status": "measured" if done else e["reason"]})
    return heads


def _quality_tables(heads: list[dict], clips: dict, windows: dict) -> dict:
    out = {"quality.csv": [], "quiet_loud.csv": [], "language.csv": [], "singing.csv": []}
    for h in heads:
        short = {c: h[c] for c in ("row", "id", "status")}
        if h["id"] not in clips:
            out["quality.csv"].append(h)
            for t in ("quiet_loud.csv", "language.csv", "singing.csv"):
                out[t].append(short)
            continue
        rows = clips[h["id"]]
        out["quality.csv"].append({**h, **quality_cells(rows["test"])})
        out["quiet_loud.csv"] += [{**short, "dbr": dbr, "level": lv, "silent_windows": _silent(part),
                                   **_quality_cells([r for r in part if r["level"] == lv])}
                                  for dbr, part in _by_dbr(windows[h["id"]]) for lv in LEVELS]
        out["language.csv"] += [{**short, "condition": c,
                                 **_quality_cells([r for r in rows["language"] if r["condition"] == c])}
                                for c in LANGUAGES]
        out["singing.csv"].append({**short, **singing_cells(rows["singing"])})
    return out


def _delta_tables(entries: list[dict], clips: dict, windows: dict) -> dict:
    """8-bit minus the FP32 graph of the same width, on identical clips and windows."""
    out = {"deltas.csv": [], "quiet_loud_deltas.csv": []}
    for e in entries:
        if not (e["int8"] or e["row"] in ("full PTQ", "QAT")):
            continue
        pair = search.config_tag(e["base"], (False,) * 5)
        ids = {"row": e["row"], "id": e["id"], "fp32_id": pair}
        if e["id"] not in clips or pair not in clips:
            why = e["reason"] if e["id"] not in clips else f"{pair} not evaluated"
            for rows in out.values():
                rows.append({**ids, "status": why})
            continue
        ids["status"] = "measured"
        for (dbr, a), (_, b) in zip(_by_dbr(clips[e["id"]]["test"]), _by_dbr(clips[pair]["test"])):
            out["deltas.csv"].append({**ids, "dbr": dbr, **_delta_cells(a, b)})
        for (dbr, a), (_, b) in zip(_by_dbr(windows[e["id"]]), _by_dbr(windows[pair])):
            for lv in LEVELS:
                sides = ([r for r in rows if r["level"] == lv] for rows in (a, b))
                out["quiet_loud_deltas.csv"].append(
                    {**ids, "dbr": dbr, "level": lv, "silent_windows": _silent(a),
                     **_delta_cells(*sides, ("id", "dbr", "window"))})
    return out


def _pi_table(entries: list[dict], timed: dict, front: list[str], default: str, cpp: Path) -> list[dict]:
    """Every measured graph in Python (main rows first), then C++ for the deployment and its FP32 pair."""
    names = {e["id"]: e for e in entries}
    out = []
    for tag in [*names, *sorted(timed.keys() - names.keys())]:
        r, e = timed.get(tag), names.get(tag)
        row = {"engine": "Python", "graph_id": tag, "row": e["row"] if e else ""}
        if _runs(r):
            row.update({"status": "measured", **_timing_cells(r, r["conv_kernel_types"]),
                        "conditions_ok": "yes" if r["conditions_ok"] else "no", "dev_si_sdri": r["si_sdri"],
                        "pareto": "yes" if tag in front else "no"})
        else:
            row["status"] = e["reason"] if e else no_dirs(r.get("error") or "no measured result")
        out.append(row)
    pair = search.config_tag(names[default]["base"], (False,) * 5)
    out += native_rows(cpp, [e for e in entries if e["id"] in (default, pair)])
    return [{**r, "frozen_deployment": "yes" if r["graph_id"] == default else ""} for r in out]


def report(data_dir: Path, torch_dir: Path, frozen_path: Path, bench_dir: Path, out: Path, workers: int) -> None:
    data_dir, torch_dir, frozen_path, out = map(Path, (data_dir, torch_dir, frozen_path, out))
    # everything frozen, before any held-out file is opened
    print(f"{search.verify_frozen(frozen_path)} frozen artifacts match")
    frozen = _load_frozen(frozen_path)
    sweep_path = Path(bench_dir) / "sweep.json"
    if sha256(sweep_path) not in frozen["artifacts"].values():
        raise ArtifactHashError(f"{sweep_path} is not the frozen sweep.json")
    sweep = json.loads(sweep_path.read_text())
    verify_artifact(data_dir / "dev.npz", frozen["dev"]["sha256"])
    # the Torch results must belong to this freeze and to the packs used here
    meta = json.loads((torch_dir / "meta.json").read_text())
    if meta["frozen_sha256"] != sha256(frozen_path):
        raise ArtifactHashError(f"{torch_dir / 'meta.json'}: made with another frozen.json ({meta['frozen_sha256']})")
    for folder, hashes in ((torch_dir, meta["files"]), (data_dir, meta["data"])):
        for name, h in hashes.items():
            verify_artifact(folder / name, h)

    expected, sizes = {t: [] for t in TABLES}, {}
    for name in PACKS:
        pack = load_pack(data_dir, name)
        sizes[name] = len(pack["ids"])
        for i in range(sizes[name]):
            key = row_key(pack, i)
            expected[table_of(key)].append(key)
    del pack  # the workers load their own

    clips = {v: {t: [] for t in TABLES} for v in meta["variants"]}  # variant -> table -> rows
    for t in TABLES:
        for r in read_rows(torch_dir / f"{t}.csv"):
            clips[r.pop("variant")][t].append(r)
    entries = deployment_rows(frozen, sweep, next((v for v in clips if v.endswith("-qat")), None))
    for e in entries:
        if e["result"]:
            graph = _graph_path(frozen_path, frozen, e["result"]["graph_sha256"])
            rows = score_graph(graph, data_dir, sizes, workers)
            clips[e["id"]] = {t: [r for r in rows if table_of(r) == t] for t in TABLES}
            print(f"scored {e['id']}", flush=True)
    for by_table in clips.values():
        for t in TABLES:
            check_rows(by_table[t], expected[t])

    default = frozen["default"]["tag"]
    heads = _heads(entries, meta, clips, default)
    dev = search.load_dev(data_dir / "dev.npz")
    cut = quiet_cut(dev)
    windows = {v: window_rows(by_table["test"], cut) for v, by_table in clips.items()}
    timed = {r["tag"]: r for r in [*sweep["results"].values(), *frozen["qat"].get("results", [])]}
    points = [{"id": t, "si_sdri": r["si_sdri"], "rtf": r["rtf"]} for t, r in timed.items() if _runs(r)]
    front = search.pareto_front(points)
    cpp = frozen_path.parent / "bench-cpp.json"
    tables = {**_quality_tables(heads, clips, windows), **_delta_tables(entries, clips, windows),
              "singing_listening.csv": listening_rows(default, clips[default]["singing"]),
              "pi.csv": _pi_table(entries, timed, front, default, cpp)}

    files = {name: _csv_text(rows, 4) for name, rows in tables.items()}
    files.update({f"clips/{t}.csv": _csv_text([{"variant": h["id"], **r} for h in heads if h["id"] in clips
                                               for r in clips[h["id"]][t]]) for t in TABLES})
    files["pareto.svg"] = pareto_svg(points, front, default)
    files["README.md"] = _readme(entries, meta, sweep, frozen, json.loads((data_dir / "report.json").read_text()),
                                 cut, _silent(windows["input"]), tables)
    for name, text in files.items():
        _write(out / name, text)
    inputs = {"frozen.json": sha256(frozen_path), "dev.npz": dev["sha256"], **meta["data"],
              **{f"torch-eval/{f}": h for f, h in meta["files"].items()},
              "torch-eval/meta.json": sha256(torch_dir / "meta.json"),
              **({cpp.name: sha256(cpp)} if cpp.exists() else {})}
    _write(out / "hashes.json", json.dumps({"inputs": inputs, "frozen_artifacts": frozen["artifacts"],
                                            "outputs": {f: sha256(out / f) for f in files}}, indent=2) + "\n")
    print(f"wrote {len(files) + 1} files to {out}")


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m speechlift.evaluate", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("torch", help="input, oracle and Torch models on the held-out packs (Kaggle)")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--checkpoints", required=True, type=Path, help="training output (run folders with best.pt)")
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p = sub.add_parser("report", help="frozen ONNX graphs on the held-out packs, tables and plot (Pi)")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--torch-results", required=True, type=Path, help="unpacked torch-eval.zip")
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--bench", required=True, type=Path, help="search folder with sweep.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=3, help="scoring processes (default 3)")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "torch":
            run_torch(args.data, args.checkpoints, args.frozen, args.out, args.device)
        else:
            report(args.data, args.torch_results, args.frozen, args.bench, args.out, args.workers)
    except ArtifactHashError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
