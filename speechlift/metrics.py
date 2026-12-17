"""Per-clip metrics from the spec's evaluation protocol.

All energies get eps = 1e-12, dB values are clipped to [-60, 60]. A reference with RMS below 1e-5
(after centering, for SI-SDR) is missing for that metric and returns None, so callers can count
exclusions.
"""

import numpy as np

EPS = 1e-12
CLIP_DB = 60.0
MIN_REF_RMS = 1e-5


def _f64(a):
    return np.asarray(a, dtype=np.float64).reshape(-1)


def _rms(a):
    return float(np.sqrt(np.mean(a * a))) if a.size else 0.0


def _clip(db):
    return float(np.clip(db, -CLIP_DB, CLIP_DB))


def si_sdr(ref, est):
    """Scale-invariant SDR, projection definition, sample means removed."""
    r = _f64(ref)
    e = _f64(est)
    if r.shape != e.shape:
        raise ValueError(f"shape mismatch {r.shape} vs {e.shape}")
    r = r - r.mean()
    e = e - e.mean()
    if _rms(r) < MIN_REF_RMS:
        return None
    proj = (e @ r) / (r @ r) * r
    res = e - proj
    return _clip(10 * np.log10((proj @ proj + EPS) / (res @ res + EPS)))


def sdr(ref, est):
    """Scale-dependent SDR: 10 log10((sum(b^2)+eps) / (sum((b-b_hat)^2)+eps))."""
    r = _f64(ref)
    e = _f64(est)
    if r.shape != e.shape:
        raise ValueError(f"shape mismatch {r.shape} vs {e.shape}")
    if _rms(r) < MIN_REF_RMS:
        return None
    err = r - e
    return _clip(10 * np.log10((r @ r + EPS) / (err @ err + EPS)))


def output_ratio_db(d_hat, x):
    """Singing challenge: 10 log10((sum(d_hat^2)+eps) / (sum(x^2)+eps)), not clipped."""
    d = _f64(d_hat)
    m = _f64(x)
    return float(10 * np.log10((d @ d + EPS) / (m @ m + EPS)))


def projected_leakage_db(d_hat, v):
    """Singer leakage 10 log10((||proj_v(d_hat)||^2+eps) / (||v||^2+eps)); None if v is silent."""
    d = _f64(d_hat)
    s = _f64(v)
    if _rms(s) < MIN_REF_RMS:
        return None
    proj = (d @ s) / (s @ s) * s
    return float(10 * np.log10((proj @ proj + EPS) / (s @ s + EPS)))


def bootstrap_paired(a: dict[str, list[float]], b: dict[str, list[float]], draws=2000, seed=363):
    """(mean of a - b, 2.5th, 97.5th percentile) from a group bootstrap of paired per-clip scores.

    a and b map group ID -> scores of the same clips in the same order. Whole groups are resampled
    with replacement (PCG64, groups in sorted order, so equal group sets get identical draws) and every
    clip of a draw weighs the same.
    """
    if not a or a.keys() != b.keys() or any(len(a[g]) != len(b[g]) or not a[g] for g in a):
        raise ValueError("bootstrap_paired needs the same nonempty groups and clips on both sides")
    diffs = [_f64(a[g]) - _f64(b[g]) for g in sorted(a)]
    sums, sizes = np.array([d.sum() for d in diffs]), np.array([len(d) for d in diffs])
    idx = np.random.Generator(np.random.PCG64(seed)).integers(0, len(diffs), size=(draws, len(diffs)))
    lo, hi = np.percentile(sums[idx].sum(1) / sizes[idx].sum(1), [2.5, 97.5])
    return float(sums.sum() / sizes.sum()), float(lo), float(hi)


def bootstrap_mean(a: dict[str, list[float]], draws=2000, seed=363):
    """Mean score and its group-bootstrap 95% interval, with the draws of bootstrap_paired."""
    return bootstrap_paired(a, {g: [0.0] * len(v) for g, v in a.items()}, draws, seed)
