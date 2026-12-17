"""Pi timing of one step graph through the streaming path (spec T9), split out of search.py.

`bench(model, wav)` runs the measurement in a fresh Python process pinned to CPU 3
(`taskset -c 3`, else `os.sched_setaffinity` in the child; the method is recorded):

- the Stream session is built first (ORT initialization is not timed);
- per repetition: reset, 100 warm-up hops, reset, then every `push` and the flush of the whole
  input is timed (FFT/DSP, graph run and output copies included, no WAV I/O);
- RTF = wall time of a repetition / input duration; hop times pooled over all repetitions give
  p50/p95/p99 in ms; peak RSS of that process (VmHWM, see peak_rss_bytes); model bytes;
- CPU governor and temperature are read before and after, core load from /proc/stat over the
  timed repetitions minus this process's own CPU time (background load on the pinned core),
  throttling from `vcgencmd get_throttled` (current-state bits) or, without vcgencmd, temp >= 80 C.

A run that saw throttling or background load > 10 % is repeated once; both attempts are kept.
The kernel profile is a separate fresh pinned process with ORT profiling on (never timed): it
records the op type ORT actually ran for every node, so QDQ graphs that execute float Convs are
reported as such. Real-time pass: every repetition RTF < 1 and pooled hop p99 < 10 ms.

`bench(model, wav, native=BINARY)` runs the same protocol with the C++ runner as the worker
(`speechlift_cpp --bench`, which writes the same fields) instead of this module.

    python -m speechlift.bench --model FILE --input x.npy --out result.json [--reps 3] [--warmup 100]
    python -m speechlift.bench --model FILE --input x.npy --out profile.json --profile-hops 200
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from speechlift import stream

CORE = 3
WARMUP_HOPS = 100
REPS = 3
PROFILE_HOPS = 200
MAX_BACKGROUND_LOAD = 0.10
THROTTLE_TEMP_C = 80.0
RT_MAX_RTF, RT_MAX_P99_MS = 1.0, 10.0
GOVERNOR = Path(f"/sys/devices/system/cpu/cpu{CORE}/cpufreq/scaling_governor")
THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")
REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- system probes

def governor(core=CORE) -> str | None:
    try:
        return Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return None


def temp_c() -> float | None:
    try:
        return int(THERMAL.read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def throttled() -> int | None:
    """Current-state bits (0..3) of `vcgencmd get_throttled`, or None without vcgencmd."""
    exe = shutil.which("vcgencmd")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "get_throttled"], capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().split("=")[1], 16) & 0xF
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def core_ticks(core: int) -> tuple[int, int] | None:
    """(busy, total) jiffies of one CPU from /proc/stat."""
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith(f"cpu{core} "):
                v = [int(t) for t in line.split()[1:9]]
                return sum(v) - v[3] - v[4], sum(v)
    except OSError:
        pass
    return None


def _self_cpu_s() -> float:
    t = os.times()
    return t.user + t.system


def peak_rss_bytes(status=Path("/proc/self/status")) -> int | None:
    """Peak resident memory of this program, None if the kernel does not report it. Not getrusage: its
    ru_maxrss survives exec, so in a pinned child it would report the parent's memory (a loaded dev pack)
    when that is larger; VmHWM starts at exec."""
    try:
        for line in Path(status).read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def rt_pass(rtfs, p99_ms) -> bool:
    return bool(rtfs) and all(r < RT_MAX_RTF for r in rtfs) and p99_ms < RT_MAX_P99_MS


# ---------------------------------------------------------------- worker (runs pinned)

def _hops(x: np.ndarray) -> np.ndarray:
    n = -(-len(x) // stream.HOP)
    padded = np.zeros(n * stream.HOP, np.float32)
    padded[:len(x)] = x
    return padded.reshape(n, stream.HOP)


def run_timing(model, x: np.ndarray, reps=REPS, warmup=WARMUP_HOPS) -> dict:
    core = sorted(os.sched_getaffinity(0))
    st = stream.Stream(str(model))  # ORT initialization, not timed
    hops = _hops(x)
    gov, t_before, thr_before = governor(core[0]), temp_c(), throttled()
    clk = os.sysconf("SC_CLK_TCK")
    times, rtfs, busy, total, own = [], [], 0, 0, 0.0
    for _ in range(reps):
        st.reset()
        for i in range(warmup):
            st.push(hops[i % len(hops)])
        st.reset()
        a, c0 = core_ticks(core[0]), _self_cpu_s()
        rep = np.empty(len(hops) + 1, np.int64)
        start = time.perf_counter_ns()
        for i, h in enumerate(hops):
            t = time.perf_counter_ns()
            st.push(h)
            rep[i] = time.perf_counter_ns() - t
        t = time.perf_counter_ns()
        st.finish()
        end = time.perf_counter_ns()
        rep[-1] = end - t
        b, c1 = core_ticks(core[0]), _self_cpu_s()
        rtfs.append((end - start) / 1e9 / (len(x) / stream.SR))
        times.append(rep)
        if a and b:
            busy, total, own = busy + b[0] - a[0], total + b[1] - a[1], own + c1 - c0
    t_after, thr_after = temp_c(), throttled()
    ms = np.concatenate(times) / 1e6
    load = max(0.0, (busy / clk - own) / (total / clk)) if total else None
    temps = [t for t in (t_before, t_after) if t is not None]
    thr = [t for t in (thr_before, thr_after) if t is not None]
    p99 = float(np.percentile(ms, 99))
    return {"rtfs": [float(r) for r in rtfs], "rtf": float(np.median(rtfs)),
            "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)), "p99": p99,
            "hops_per_rep": int(len(hops) + 1), "input_s": len(x) / stream.SR, "reps": reps, "warmup_hops": warmup,
            "bytes": Path(model).stat().st_size,
            "peak_rss": peak_rss_bytes(),
            "governor": gov, "temp_c": max(temps) if temps else None, "temp_c_before": t_before,
            "temp_c_after": t_after, "throttled_bits": max(thr) if thr else None,
            "throttle_source": "vcgencmd" if thr else "temperature",
            "load": load, "cores": core, "rt_pass": rt_pass(rtfs, p99)}


def parse_profile(path) -> dict:
    """Op types ORT ran per graph node, from an ORT profile JSON (cat "Node" events)."""
    events = json.loads(Path(path).read_text())
    nodes = {}
    for e in events:
        if e.get("cat") != "Node":
            continue
        args = e.get("args", {})
        name = e.get("name", "")
        for suffix in ("_kernel_time", "_fence_before", "_fence_after"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        if "op_name" in args:
            nodes[name] = {"op": args["op_name"], "provider": args.get("provider")}
    ops = {}
    for v in nodes.values():
        ops[v["op"]] = ops.get(v["op"], 0) + 1
    conv = {k: v["op"] for k, v in sorted(nodes.items()) if "conv" in v["op"].lower()}
    qdq = sum(n for op, n in ops.items() if op in ("QuantizeLinear", "DequantizeLinear"))
    kinds = sorted(set(conv.values()))
    int8 = sum(1 for op in conv.values() if op in ("QLinearConv", "ConvInteger"))
    return {"conv_kernels": conv, "conv_kernel_types": kinds, "op_counts": dict(sorted(ops.items())),
            "int8_conv_kernels": int8, "float_conv_kernels": len(conv) - int8, "qdq_nodes_run": qdq,
            "providers": sorted({v["provider"] for v in nodes.values() if v["provider"]})}


def run_profile(model, x: np.ndarray, hops=PROFILE_HOPS) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        st = stream.Stream(str(model))
        st.session = stream.make_session(model, profile_prefix=Path(tmp) / "ort")
        for h in _hops(x)[:hops]:
            st.push(h)
        prof = st.session.end_profiling()
        out = parse_profile(prof)
    out["profiled_hops"] = int(min(hops, len(_hops(x))))
    return out


# ---------------------------------------------------------------- parent side

def _pin_cmd(core=CORE):
    """(argv prefix, preexec_fn, description) to pin a child process to one CPU."""
    exe = shutil.which("taskset")
    if exe:
        return [exe, "-c", str(core)], None, f"taskset -c {core}"
    return [], (lambda: os.sched_setaffinity(0, {core})), f"os.sched_setaffinity({{{core}}})"


def _child(worker: list[str], core=CORE, read=lambda path: json.loads(path.read_text())) -> dict:
    """Run a pinned worker that writes a file (its path is appended to the command); read(file) as a dict."""
    prefix, preexec, how = _pin_cmd(core)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}
        proc = subprocess.run([*prefix, *worker, str(out)], capture_output=True, text=True, env=env, preexec_fn=preexec)
        if proc.returncode != 0:
            raise RuntimeError(f"bench worker failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
        res = read(out)
    res["pinning"] = how
    return res


def bad_conditions(res: dict) -> list[str]:
    why = []
    if res.get("throttled_bits"):
        why.append(f"throttled bits {res['throttled_bits']:#x}")
    elif res.get("throttled_bits") is None and res.get("temp_c") is not None and res["temp_c"] >= THROTTLE_TEMP_C:
        why.append(f"temperature {res['temp_c']:.1f} C")
    if res.get("load") is not None and res["load"] > MAX_BACKGROUND_LOAD:
        why.append(f"background load {res['load']:.1%} on the pinned core")
    return why


def bench(model: Path, wav: np.ndarray, reps=REPS, *, warmup=WARMUP_HOPS, core=CORE, profile_hops=PROFILE_HOPS,
          native: Path | None = None) -> dict:
    """Timing in a fresh pinned process (retried once on throttling or background load) plus a
    separate kernel profile. Keys: rtf (median), rtfs, p50, p95, p99 (ms), bytes, peak_rss (bytes or None),
    kernels, governor, temp_c, load, rt_pass, attempts, pinning.
    native: path of the C++ runner, which then does the timing and the profiled run."""
    wav = np.asarray(wav, np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        if native is None:
            inp, worker, out_flag = Path(tmp) / "x.npy", [sys.executable, "-m", "speechlift.bench"], "--out"
            np.save(inp, wav)
        else:
            import soundfile as sf
            inp, worker, out_flag = Path(tmp) / "x.wav", [str(native), "--bench"], "--output"
            sf.write(str(inp), wav, stream.SR, subtype="FLOAT", format="WAV")
        base = [*worker, "--model", str(model), "--input", str(inp)]
        timing = [*base, "--reps", str(reps), "--warmup", str(warmup), out_flag]
        attempts = [_child(timing, core)]
        attempts[0]["conditions"] = bad_conditions(attempts[0])
        if attempts[0]["conditions"]:
            attempts.append(_child(timing, core))
            attempts[1]["conditions"] = bad_conditions(attempts[1])
        profile = [*base, "--profile-hops", str(profile_hops), out_flag]
        if native is None:
            kernels = _child(profile, core)
        else:  # the runner leaves ORT's own profile file
            kernels = _child(profile, core, parse_profile)
            kernels["profiled_hops"] = int(min(profile_hops, len(_hops(wav))))
    res = dict(attempts[-1])
    res.update({"kernels": kernels, "attempts": attempts, "retried": len(attempts) > 1,
                "conditions_ok": not attempts[-1]["conditions"], "model": str(model)})
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="bench worker (run by speechlift.bench.bench in a pinned process)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True, help=".npy float32 mono 16 kHz signal")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--warmup", type=int, default=WARMUP_HOPS)
    ap.add_argument("--profile-hops", type=int, default=None, help="kernel profile instead of timing")
    args = ap.parse_args(argv)
    x = np.load(args.input).astype(np.float32)
    if args.profile_hops is not None:
        res = run_profile(args.model, x, args.profile_hops)
    else:
        res = run_timing(args.model, x, args.reps, args.warmup)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
