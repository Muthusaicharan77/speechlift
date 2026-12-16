"""Timing, training and checkpoints (spec T5).

CLI:
  python -m speechlift.train --mode timing --data DATA --out OUT/train
  python -m speechlift.train --mode train --model M [--steps S] [--resume PATH] --data DATA --out OUT/train
  python -m speechlift.train --mode qat --model causalC --steps 2000 --data DATA --resume FP32 --cal QAT_CAL --out OUT/qat

Training: seed 362, 2 s hop-aligned crops of the 4 s train clips, batch drawn from
`batch_rng(step)` (clip, start and DBR, with replacement). The drawn DBR is applied to the whole
4 s clip with `data.mix` before cropping, so a crop that happens to be silent never breaks mixing.
Loss is mean |d_hat - d| + mean |b_hat - b|, AdamW, grad norm clip, no LR schedule, FP32 with TF32
off. Validation at step 0 and every `val_every` steps on the 0 dB rows of the first `val_clips`
dev groups; best = highest mean SI-SDRi, ties to the earlier step.

Run folder `OUT/<run_id>/` (run_id = `<model>-s362-<UTC timestamp>`) holds `step-NNNNNN.pt`
(each validation step, the final step and a controlled exit), `latest.pt`, `best.pt` and
`val.csv`. A checkpoint's number is its next step (updates done). `--resume PATH` (file or
directory, may be read-only) loads the newest complete checkpoint for the model, copies that run's
checkpoints into `OUT/<run_id>/` and continues there; nothing is written under PATH.
The run stops cleanly after `--time-limit-s` (default 8 h 30 min) of process time or at the session
deadline `--deadline-unix` / env SPEECHLIFT_DEADLINE_UNIX (set once per Kaggle session so several
runs in one session share the cap), whichever comes first, saving where to resume.
`--device {auto,cpu,cuda}` (auto = cuda if available).

QAT (spec T9): every Conv of the causal net gets fixed-scale symmetric int8 fake quantization of
its input, weight and output (scales from `search qat-cal`, zero point 0, -128..127), the weights
start from the best FP32 checkpoint under --resume, the optimizer is new (lr = config qat.lr,
1e-4), steps default to config qat.steps (2000); loss, batches, seed and validation are those of
training. Checkpoints record mode "qat", the calibration and its hash, and the FP32 source. Rerunning
the command (or --resume on an earlier QAT folder) continues the newest QAT checkpoint.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from speechlift import data, dsp, metrics, models

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiment.json"
SEED = 362
STEP_RE = re.compile(r"step-(\d+)\.pt")
FORMAT = 1


def batch_rng(step: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, step])))


# ---------------------------------------------------------------- data

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validation_rows(ids, groups, n: int) -> list[int]:
    """Row indices of the `:dbr+0` rows of the first n distinct groups in pack order."""
    order, zero = [], {}
    for i, (rid, g) in enumerate(zip(ids, groups)):
        if g not in zero and g not in order:
            order.append(g)
        if str(rid).endswith(":dbr+0") and g not in zero:
            zero[g] = i
    picked = [g for g in order[:n] if g in zero]
    if len(order) < n or len(picked) < n:
        raise ValueError(f"dev pack has {len(picked)} groups with a 0 dB row; need {n}")
    return [zero[g] for g in picked]


def load_packs(data_dir: Path, val_clips: int) -> dict:
    data_dir = Path(data_dir)
    with np.load(data_dir / "train.npz") as tr:
        train = {"d": tr["d"].astype(np.float32, copy=False), "b": tr["b"].astype(np.float32, copy=False)}
    with np.load(data_dir / "dev.npz") as dv:
        rows = validation_rows(dv["ids"], dv["groups"], val_clips)
        d, b = dv["d"][rows].astype(np.float32), dv["b"][rows].astype(np.float32)
        val = {"x": d + b, "d": d, "ids": [str(dv["ids"][i]) for i in rows]}
    if len(train["d"]) == 0 or train["d"].shape != train["b"].shape:
        raise ValueError(f"bad train pack shapes {train['d'].shape} / {train['b'].shape}")
    return {"train": train, "val": val, "manifest_sha256": _sha256(data_dir / "manifest.jsonl")}


def make_batch(train: dict, step: int, *, batch: int, crop: int, return_info=False):
    """(x, d, b) float32 [batch, crop] for one step, fully determined by the step index."""
    n, clip = train["d"].shape
    if crop % dsp.HOP or crop > clip:
        raise ValueError(f"crop {crop} must be a multiple of {dsp.HOP} and <= {clip}")
    rng = batch_rng(step)
    clips = rng.integers(0, n, size=batch)
    starts = rng.integers(0, (clip - crop) // dsp.HOP + 1, size=batch) * dsp.HOP
    dbrs = [data.DBRS[i] for i in rng.integers(0, len(data.DBRS), size=batch)]
    xs, ds, bs = [], [], []
    for c, s, r in zip(clips, starts, dbrs):
        x, d, b = data.mix(train["d"][c], train["b"][c], r)
        xs.append(x[s:s + crop]), ds.append(d[s:s + crop]), bs.append(b[s:s + crop])
    out = (np.stack(xs), np.stack(ds), np.stack(bs))
    if return_info:
        return (*out, {"clips": clips.tolist(), "starts": starts.tolist(), "dbrs": dbrs})
    return out


# ---------------------------------------------------------------- checkpoints

def save_checkpoint(path: Path, state: dict) -> None:
    """Write path.tmp, fsync, then os.replace: a reader sees the old file or the complete new one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _load(path: Path) -> dict | None:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    if not isinstance(state, dict) or state.get("format") != FORMAT or "next_step" not in state:
        return None
    state["_path"] = str(path)
    return state


def load_latest(dirs: list[Path], model: str | None = None, mode: str | None = None) -> dict | None:
    """Newest complete numbered checkpoint (highest step) found under any of dirs, or None.

    Torn or unreadable files are skipped. With `model`, only that model's checkpoints count; with
    `mode`, only checkpoints of that mode (a checkpoint without a recorded mode counts as "train").
    The returned dict carries its source file in "_path".
    """
    found = []
    for d in dirs:
        d = Path(d)
        if d.is_file():  # an explicitly named checkpoint file counts whatever its name
            state = _load(d)
            if state is not None:
                found.append((state["next_step"], d.stat().st_mtime, str(d), d))
            continue
        for p in sorted(d.rglob("step-*.pt")):
            m = STEP_RE.fullmatch(p.name)
            if m:
                found.append((int(m.group(1)), p.stat().st_mtime, str(p), p))
    for _step, _mtime, _s, p in sorted(found, reverse=True):
        state = _load(p)
        if state is not None and (model is None or state["model_name"] == model) \
                and (mode is None or state.get("mode", "train") == mode):
            return state
    return None


def load_best(paths: list[Path], model: str, mode: str = "train") -> dict | None:
    """The best checkpoint to start QAT from: a named file as is, else under the given folders the
    best.pt of the newest run (run_id timestamp, then mtime) of `model` written in `mode`."""
    found = []
    for d in paths:
        d = Path(d)
        files = [d] if d.is_file() else sorted(d.rglob("best.pt")) if d.is_dir() else []
        for p in files:
            state = _load(p)
            if state is None or state.get("model_name") != model or state.get("mode", "train") != mode:
                continue
            found.append((state.get("run_id", "").rsplit("-", 1)[-1], p.stat().st_mtime, str(p), state))
    return max(found, key=lambda t: t[:3])[3] if found else None


def load_qat_cal(path: Path, model: str) -> dict:
    """qat-cal.json from `search qat-cal`, checked against the model and the six Conv roles."""
    cal = json.loads(Path(path).read_text())
    width = int(re.fullmatch(r"causal(\d+)", model).group(1)) if re.fullmatch(r"causal(\d+)", model) else None
    if width is None:
        raise ValueError(f"QAT needs a causal model, got {model}")
    if int(cal["width"]) != width:
        raise ValueError(f"{path} is for width {cal['width']}, --model {model} has width {width}")
    if sorted(cal["convs"]) != sorted(models.QAT_ROLES):
        raise ValueError(f"{path} lists roles {sorted(cal['convs'])}, expected {sorted(models.QAT_ROLES)}")
    cal["_sha256"] = _sha256(Path(path))
    return cal


# ---------------------------------------------------------------- training pieces

def _device(choice: str = "auto") -> torch.device:
    """auto = cuda if available else cpu; tests pin cpu (spec: CPU tensors in the GPU venv)."""
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("error: --device cuda but CUDA is not available")
    return torch.device(choice)


def _setup_torch():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _optimizer(sep, cfg, lr=None):
    o = cfg["optimizer"]
    return torch.optim.AdamW(sep.parameters(), lr=lr if lr is not None else o["lr"], betas=tuple(o["betas"]),
                             eps=o["eps"], weight_decay=o["weight_decay"])


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _is_oom(exc) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def update(sep, opt, batch, *, microbatch: int, clip_norm: float, device) -> float:
    """One AdamW update on the whole batch, accumulated over equal microbatches. Returns mean loss."""
    x, d, b = (torch.from_numpy(a).to(device) for a in batch)
    n = x.shape[0]
    if n % microbatch:
        raise ValueError(f"batch {n} is not a multiple of microbatch {microbatch}")
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, n, microbatch):
        sl = slice(i, i + microbatch)
        d_hat, b_hat = sep(x[sl])
        loss = (d_hat - d[sl]).abs().mean() + (b_hat - b[sl]).abs().mean()
        (loss * (microbatch / n)).backward()
        total += loss.item() * (microbatch / n)
    torch.nn.utils.clip_grad_norm_(sep.parameters(), clip_norm)
    opt.step()
    return total


def update_with_fallback(sep, opt, batch, state, cfg, device, log=print) -> float:
    """update(); on CUDA OOM switch to the next microbatch size (4x2, then 2x4) and redo the step."""
    while True:
        try:
            return update(sep, opt, batch, microbatch=state["microbatch"], clip_norm=cfg["grad_clip_norm"],
                          device=device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            smaller = [m for m in cfg["microbatch_fallback"] if m < state["microbatch"]]
            if not smaller:
                raise
            state["microbatch"] = smaller[0]
            log(json.dumps({"event": "oom_fallback", "microbatch": smaller[0],
                            "accumulation": cfg["batch"] // smaller[0]}), flush=True)


@torch.no_grad()
def validate(sep, val: dict, *, chunk: int, device) -> tuple[float | None, int]:
    """Mean SI-SDRi over the validation clips (None if all excluded) and the exclusion count."""
    was_training = sep.training
    sep.eval()
    scores, excluded = [], 0
    try:
        for i in range(0, len(val["x"]), chunk):
            x = torch.from_numpy(val["x"][i:i + chunk]).to(device)
            d_hat = sep(x)[0].cpu().numpy()
            for ref, mix, est in zip(val["d"][i:i + chunk], val["x"][i:i + chunk], d_hat):
                a, b = metrics.si_sdr(ref, est), metrics.si_sdr(ref, mix)
                if a is None or b is None:
                    excluded += 1
                else:
                    scores.append(a - b)
    finally:
        sep.train(was_training)
    return (float(np.mean(scores)) if scores else None), excluded


def _time_up(t0: float, limit_s: float, deadline_unix: float | None = None) -> bool:
    """True once this process has run limit_s, or the session deadline (Unix time) has passed."""
    if deadline_unix is not None and time.time() >= deadline_unix:
        return True
    return time.monotonic() - t0 >= limit_s


def _write_val_csv(path: Path, history: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "dev_si_sdri", "excluded", "elapsed_s"])
        w.writeheader()
        for row in history:
            w.writerow({k: ("" if row[k] is None else row[k]) for k in w.fieldnames})
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_config(path) -> dict:
    return json.loads(Path(path).read_text())


def _copy_run(src_dir: Path, dst_dir: Path) -> None:
    """Bring an earlier run's complete checkpoints into the writable run folder (never touches src)."""
    if src_dir.resolve() == dst_dir.resolve():
        return
    for p in sorted(src_dir.iterdir()):
        if (STEP_RE.fullmatch(p.name) or p.name == "best.pt") and not (dst_dir / p.name).exists():
            tmp = dst_dir / (p.name + ".tmp")
            shutil.copyfile(p, tmp)
            os.replace(tmp, dst_dir / p.name)


def run_train(args, cfg) -> int:
    """--mode train, and --mode qat (spec T9): the same loop, loss, batches, validation and
    checkpoints. QAT wraps every Conv in fixed-scale fake quantization from --cal, starts from the
    best FP32 checkpoint under --resume with a fresh optimizer at the QAT learning rate (step 0,
    new run_id), and resumes its own newest QAT checkpoint under --resume or --out if one exists."""
    t0 = time.monotonic()
    qat = args.mode == "qat"
    device = _device(args.device)
    crop = round(cfg["crop_s"] * data.SR)
    packs = load_packs(args.data, cfg["val_clips"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    sep = models.build(args.model)
    cal, init = None, None
    if qat:
        cal = load_qat_cal(args.cal, args.model)
        models.fake_quantize(sep.net, cal)
    sep = sep.to(device)
    lr = cfg["qat"]["lr"] if qat else None
    opt = _optimizer(sep, cfg, lr)
    resume = [Path(p) for p in (args.resume or [])]
    ck = None
    if qat:
        ck = load_latest([*resume, out], model=args.model, mode="qat")
        if ck is None:
            init = load_best(resume, args.model, mode="train")
            if init is None:
                print(f"error: no FP32 {args.model} best checkpoint under {', '.join(map(str, resume))}",
                      file=sys.stderr)
                return 2
            if init["manifest_sha256"] != packs["manifest_sha256"]:
                print(f"error: checkpoint manifest {init['manifest_sha256']} differs from {args.data}",
                      file=sys.stderr)
                return 2
    if ck is not None or (resume and not qat):
        ck = ck if ck is not None else load_latest(resume, model=args.model, mode="train")
        if ck is None:
            print(f"error: no complete {args.model} checkpoint under {args.resume}", file=sys.stderr)
            return 2
        if ck["manifest_sha256"] != packs["manifest_sha256"]:
            print(f"error: checkpoint manifest {ck['manifest_sha256']} differs from {args.data}", file=sys.stderr)
            return 2
        if qat and ck.get("qat_cal_sha256") != cal["_sha256"]:
            print(f"error: QAT checkpoint {ck['_path']} used another calibration than {args.cal}", file=sys.stderr)
            return 2
        sep.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        run_id, step = ck["run_id"], ck["next_step"]
        history, best = list(ck["val_history"]), ck["best"]
        state = {"microbatch": ck["microbatch"]}
        run_dir = out / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        _copy_run(Path(ck["_path"]).parent, run_dir)
        init = ck.get("init_from")
        print(f"resumed {run_id} at step {step} from {ck['_path']}")
    else:
        if qat:  # FP32 -> QAT: weights only; optimizer, step and history start fresh
            sep.load_state_dict(init["model"])
            init = {"path": init["_path"], "run_id": init.get("run_id"), "next_step": init["next_step"],
                    "best": init.get("best")}
            torch.manual_seed(cfg["seed"])
            print(f"QAT from FP32 {init['path']} (step {init['next_step']}), fresh optimizer at lr {lr}")
        run_id = f"{args.model}{'-qat' if qat else ''}-s{cfg['seed']}-{_utc_stamp()}"
        run_dir = out / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        step, history, best = 0, [], None
        state = {"microbatch": cfg["batch"]}
    print(f"run_id {run_id}")
    print(f"run_dir {run_dir}")
    print(f"device {device}")
    sys.stdout.flush()

    def checkpoint(at: int, *, numbered=True, as_best=False):
        ck = {"format": FORMAT, "mode": args.mode, "model_name": args.model, "run_id": run_id, "next_step": at,
              "model": sep.state_dict(), "optimizer": opt.state_dict(), "torch_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
              "config": cfg, "manifest_sha256": packs["manifest_sha256"], "val_history": history,
              "best": best, "microbatch": state["microbatch"], "batch": cfg["batch"], "crop": crop,
              "torch_version": str(torch.__version__)}
        if qat:
            ck.update({"qat_cal": {k: v for k, v in cal.items() if not k.startswith("_")},
                       "qat_cal_sha256": cal["_sha256"], "init_from": init, "lr": lr})
        paths = []
        if numbered:
            paths.append(run_dir / f"step-{at:06d}.pt")
        if as_best:
            paths.append(run_dir / "best.pt")
        paths.append(run_dir / "latest.pt")
        for p in paths:
            save_checkpoint(p, ck)
            print(f"checkpoint {p}")
        sys.stdout.flush()
        return at

    validated = {row["step"] for row in history}
    saved = step if ck is not None else None
    while True:
        if step % cfg["val_every"] == 0 and step not in validated:
            score, excluded = validate(sep, packs["val"], chunk=cfg["batch"], device=device)
            row = {"step": step, "dev_si_sdri": score, "excluded": excluded,
                   "elapsed_s": round(time.monotonic() - t0, 3)}
            history.append(row)
            validated.add(step)
            print(json.dumps(row), flush=True)
            _write_val_csv(run_dir / "val.csv", history)
            improved = score is not None and (best is None or score > best["dev_si_sdri"])
            if improved:
                best = {"step": step, "dev_si_sdri": score}
            saved = checkpoint(step, as_best=improved)
        if step >= args.steps:
            break
        if _time_up(t0, args.time_limit_s, args.deadline_unix):
            if saved != step:
                checkpoint(step)
            print(f"time limit or session deadline reached after {time.monotonic() - t0:.0f} s at step {step} "
                  f"(limit {args.time_limit_s:.0f} s, deadline {args.deadline_unix}); resume with: "
                  f"python -m speechlift.train --mode {args.mode} --model {args.model} --steps {args.steps} "
                  f"--resume {run_dir} --data {args.data} --out {args.out}"
                  + (f" --cal {args.cal}" if qat else ""), flush=True)
            return 0
        loss = update_with_fallback(sep, opt, make_batch(packs["train"], step, batch=cfg["batch"], crop=crop),
                                    state, cfg, device)
        step += 1
        if not math.isfinite(loss):
            print(f"error: nonfinite loss {loss} at step {step}", file=sys.stderr)
            return 1
        if step % cfg["log_every"] == 0:
            print(json.dumps({"train_step": step, "loss": round(loss, 6),
                              "elapsed_s": round(time.monotonic() - t0, 3)}), flush=True)
    if saved != step:
        checkpoint(step)
    if not (run_dir / "val.csv").exists():
        _write_val_csv(run_dir / "val.csv", history)
    print(f"done: {run_id} step {step}, best {json.dumps(best)}")
    print(f"val.csv {run_dir / 'val.csv'}")
    return 0


def run_timing(args, cfg) -> int:
    device = _device(args.device)
    crop = round(cfg["crop_s"] * data.SR)
    packs = load_packs(args.data, cfg["val_clips"])
    run_id = f"timing-s{cfg['seed']}-{_utc_stamp()}"
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "timing.csv"
    print(f"run_id {run_id}")
    print(f"device {device}", flush=True)
    warm, timed = cfg["timing"]["warmup"], cfg["timing"]["steps"]
    rows = []
    for name in cfg["models"]:
        state = {"microbatch": cfg["batch"]}
        while True:
            mb = state["microbatch"]
            torch.manual_seed(cfg["seed"])
            sep = models.build(name).to(device)
            opt = _optimizer(sep, cfg)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            times = []
            for s in range(warm + timed):
                _sync(device)
                t = time.perf_counter()
                loss = update_with_fallback(sep, opt, make_batch(packs["train"], s, batch=cfg["batch"], crop=crop),
                                            state, cfg, device)
                _sync(device)
                if state["microbatch"] != mb:
                    break  # fell back mid-run: restart this model's timing at the new microbatch
                times.append(time.perf_counter() - t)
            else:
                break
        _sync(device)
        t = time.perf_counter()
        score, excluded = validate(sep, packs["val"], chunk=cfg["batch"], device=device)
        _sync(device)
        val_s = time.perf_counter() - t
        times = np.array(times[warm:])
        row = {"model": name, "device": str(device), "batch": cfg["batch"], "microbatch": state["microbatch"],
               "accumulation": cfg["batch"] // state["microbatch"], "crop": crop, "warmup_steps": warm,
               "timed_steps": len(times), "median_s": round(float(np.median(times)), 6),
               "p95_s": round(float(np.percentile(times, 95)), 6),
               "peak_mem_mib": (round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                                if device.type == "cuda" else ""),
               "val_s": round(val_s, 6), "val_clips": len(packs["val"]["x"]), "last_loss": round(loss, 6),
               "torch": str(torch.__version__)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
        del sep, opt
    print(f"timing.csv {path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m speechlift.train", description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=["timing", "train", "qat"])
    ap.add_argument("--model", choices=models.MODELS)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--resume", type=Path, action="append",
                    help="checkpoint file or folder (repeatable); qat: FP32 best.pt source, and earlier QAT runs")
    ap.add_argument("--cal", type=Path, help="QAT calibration JSON (qat mode, spec T9)")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--time-limit-s", type=float, default=None,
                    help="controlled exit after this process wall time (default: config time_limit_s, 30600)")
    ap.add_argument("--deadline-unix", type=float, default=None,
                    help="session deadline as Unix time; overrides env SPEECHLIFT_DEADLINE_UNIX. "
                         "Training stops at the earlier of this and --time-limit-s")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto = cuda if available else cpu")
    args = ap.parse_args(argv)
    cfg = _load_config(args.config)
    if args.time_limit_s is None:
        args.time_limit_s = cfg["time_limit_s"]
    if args.deadline_unix is None and os.environ.get("SPEECHLIFT_DEADLINE_UNIX"):
        args.deadline_unix = float(os.environ["SPEECHLIFT_DEADLINE_UNIX"])
    _setup_torch()
    if args.mode == "timing":
        return run_timing(args, cfg)
    if not args.model:
        ap.error(f"--mode {args.mode} needs --model")
    if args.mode == "qat":
        if args.cal is None or not args.resume:
            ap.error("--mode qat needs --cal QAT_CAL and --resume FP32")
        if args.steps is None:
            args.steps = cfg["qat"]["steps"]
    if args.steps is None:
        args.steps = cfg["steps"]
    return run_train(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
