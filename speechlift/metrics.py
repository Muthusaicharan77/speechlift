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
