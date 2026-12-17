"""Training of the second-round models (crn48, crn64) on the large pack.

    python -m speechlift.train_crn --model crn64 --big BIG --dev dev.npz --out OUT [--steps 40000] [--resume DIR]

Batches depend on the step only. Each example pairs a dialogue crop with a background crop (the crop's own
or, half of the time, one from any other track), at a dialogue-to-background ratio drawn uniformly from
-9..9 dB, with an overall gain of -12..6 dB; 5 % of the examples have no dialogue and 3 % no background.

Loss: compressed spectra (|X|^0.3, magnitude and complex) of dialogue and background at three window sizes,
plus the negative signal-to-noise ratio of the waveform with a soft limit at 30 dB. AdamW with warm-up and
cosine decay; an exponential moving average of the weights is what gets validated and exported.

Validation: the dev groups that the deployment search never uses (groups 48-95 in pack order, all three
ratios, 144 clips). best.pt = highest mean SI-SDRi. Every validation also writes latest.pt for --resume.
The run ends early, with latest.pt written, at SPEECHLIFT_DEADLINE_UNIX.
"""

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from speechlift import bigpack, models
from speechlift.train import batch_rng, save_checkpoint, validate

CROP = 3 * 16000
VAL_GROUPS = slice(48, 96)
WINDOWS = (320, 512, 1024)
EMA = 0.999


def validation_set(dev: Path, groups: slice = VAL_GROUPS) -> dict:
    with np.load(dev) as z:
        order = list(dict.fromkeys(str(g) for g in z["groups"]))[groups]
        keep = [i for i, g in enumerate(z["groups"]) if str(g) in set(order)]
        if not keep:
            raise ValueError(f"{dev} has no groups {groups}")
        d, b = z["d"][keep].astype(np.float32), z["b"][keep].astype(np.float32)
        return {"x": d + b, "d": d, "ids": [str(z["ids"][i]) for i in keep]}


def draw(rows: dict, step: int, batch: int, crop: int = CROP) -> dict:
    """Everything random about one step, as arrays; the waveforms themselves are mixed on the device."""
    rng = batch_rng(step)
    n, clip = len(rows["start"]), rows["d"].shape[1]
    i = rng.integers(0, n, size=batch)
    j = np.where(rng.random(batch) < 0.5, i, rng.integers(0, n, size=batch))
    s, t = rng.integers(0, clip - crop + 1, size=(2, batch))
    t = np.where(j == i, s, t)
    silent = rng.random(batch)
    return {"d": np.stack([rows["d"][k, a:a + crop] for k, a in zip(i, s)]),
            "b": np.stack([rows["b"][k, a:a + crop] for k, a in zip(j, t)]),
            "d_scale": rows["d_scale"][i], "b_scale": rows["b_scale"][j],
            "dbr": rng.uniform(-9, 9, size=batch).astype(np.float32),
            "gain": rng.uniform(-12, 6, size=batch).astype(np.float32),
            "no_d": silent < 0.05, "no_b": silent > 0.97}


def mix(item: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(d, b) float32 [B, crop] on the device. The ratio uses the crop's RMS; a near-silent crop keeps
    its natural level. The mixture peak is limited to 0.95."""
    g = {k: torch.from_numpy(np.asarray(v)).to(device) for k, v in item.items()}
    d, b = (g[k].float() * g[f"{k}_scale"][:, None] for k in "db")
    rd, rb = (v.square().mean(1, keepdim=True).sqrt() for v in (d, b))
    ratio = rd / rb.clamp_min(1e-8) * 10 ** (-g["dbr"][:, None] / 20)
    b = torch.where((rd > 1e-3) & (rb > 1e-4), b * ratio, b)
    d = d * ~g["no_d"][:, None]
    b = b * ~g["no_b"][:, None]
    gain = 10 ** (g["gain"][:, None] / 20)
    peak = ((d + b).abs().amax(1, keepdim=True) * gain).clamp_min(1e-8)
    gain = gain * (0.95 / peak).clamp_max(1.0)
    return d * gain, b * gain


def _spectral(est, ref):
    total = 0.0
    for n in WINDOWS:
        w = torch.hann_window(n, device=est.device)
        E, R = (torch.stft(v, n, n // 2, window=w, return_complex=True) for v in (est, ref))
        me, mr = ((v.real.square() + v.imag.square() + 1e-8).sqrt() for v in (E, R))
        ce, cr = me ** 0.3, mr ** 0.3
        total = total + 0.7 * (ce - cr).square().mean() + 0.3 * (E * (ce / me) - R * (cr / mr)).abs().square().mean()
    return total / len(WINDOWS)


def loss_fn(d_hat, d, b):
    x = d + b
    noise = (d_hat - d).square().sum(1)
    soft = 1e-3 * x.square().sum(1) + 1e-6
    snr = 10 * torch.log10((d.square().sum(1) + soft) / (noise + soft))
    return 5 * (_spectral(d_hat, d) + _spectral(x - d_hat, b)) - 0.1 * snr.mean()


def rate(step: int, steps: int, peak=1e-3, floor=1e-5, warmup=1000) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def run(args) -> int:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rows, val = bigpack.load(args.big), validation_set(args.dev)
    torch.manual_seed(362)
    sep = models.build(args.model).to(device)
    ema = copy.deepcopy(sep).eval()
    opt = torch.optim.AdamW(sep.parameters(), lr=1e-3, weight_decay=1e-4)
    step, history = 0, []
    if args.resume:
        state = torch.load(args.resume / args.model / "latest.pt", map_location="cpu", weights_only=True)
        if state["steps"] != args.steps or state["batch"] != args.batch:
            raise SystemExit(f"error: checkpoint was made with steps {state['steps']}, batch {state['batch']}")
        sep.load_state_dict(state["model"]), ema.load_state_dict(state["ema"]), opt.load_state_dict(state["opt"])
        step, history = state["next_step"], state["history"]
    out = args.out / args.model
    out.mkdir(parents=True, exist_ok=True)
    best = max((h["si_sdri"] for h in history), default=-math.inf)
    if args.resume and (args.resume / args.model / "best.pt").exists():
        (out / "best.pt").write_bytes((args.resume / args.model / "best.pt").read_bytes())
    deadline = float(os.environ.get("SPEECHLIFT_DEADLINE_UNIX") or math.inf)
    meta = {"model_name": args.model, "steps": args.steps, "batch": args.batch}
    t0, total = time.monotonic(), 0.0

    def check(step):
        nonlocal best
        score, excluded = validate(ema, val, chunk=8, device=device)
        history.append({"step": step, "si_sdri": score, "excluded": excluded, "elapsed_s": round(time.monotonic() - t0, 1)})
        print(json.dumps({"model": args.model, **history[-1]}), flush=True)
        if score > best:
            best = score
            save_checkpoint(out / "best.pt", {**meta, "best_step": step, "si_sdri": score, "model": ema.state_dict()})
        save_checkpoint(out / "latest.pt", {**meta, "next_step": step, "history": history, "model": sep.state_dict(),
                                            "ema": ema.state_dict(), "opt": opt.state_dict()})
        with open(out / "val.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
            w.writeheader(), w.writerows(history)

    while step < args.steps and time.time() < deadline:
        for group in opt.param_groups:
            group["lr"] = rate(step, args.steps)
        d, b = mix(draw(rows, step, args.batch), device)
        loss = loss_fn(sep(d + b)[0], d, b)
        if not torch.isfinite(loss):
            print(f"error: nonfinite loss at step {step}", file=sys.stderr)
            return 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sep.parameters(), 3.0)
        opt.step()
        step += 1
        keep = min(EMA, step / (step + 10))
        with torch.no_grad():
            for p, q in zip(ema.parameters(), sep.parameters()):
                p.lerp_(q, 1 - keep)
        total += loss.item()
        if step % 200 == 0:
            print(json.dumps({"model": args.model, "step": step, "loss": round(total / 200, 4),
                              "elapsed_s": round(time.monotonic() - t0, 1)}), flush=True)
            total = 0.0
        if step % args.val_every == 0 or step == args.steps:
            check(step)
    if not history or history[-1]["step"] != step:
        check(step)
    print(json.dumps({"model": args.model, "finished": step == args.steps, "best": best}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m speechlift.train_crn")
    ap.add_argument("--model", required=True, choices=sorted(models.CRN.SIZES))
    ap.add_argument("--big", required=True, type=Path, help="folder written by speechlift.bigpack")
    ap.add_argument("--dev", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--resume", type=Path, help="an earlier --out folder")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--device")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
