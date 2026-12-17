"""Large training pack for the second model round: every usable crop of every DnR v2 training track.

    python -m speechlift.bigpack --out OUT/big

Streams the same verified archive parts as `speechlift.data prepare`, keeps the official training split only
(dev and test tracks are skipped, never decoded) and writes each 4 s crop that passes the RMS gates:

- d.i16, b.i16: raw little-endian int16 [N, 64000], every row scaled to its own peak
- rows.npz: d_scale, b_scale (float32, int16 value * scale = sample), track ids, start samples
- report.json: counts, transport, part hashes and SHA256 of the files
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np

from speechlift import data, sources
from speechlift.data import CLIP, log


def to_int16(x: np.ndarray) -> tuple[np.ndarray, float]:
    """(int16 row, scale) with int16 * scale close to x; the largest sample uses the full range."""
    scale = float(np.abs(x).max()) / 32767 or 1.0
    return np.round(np.asarray(x, np.float64) / scale).astype("<i2"), scale


def write(tracks, out: Path, *, report: dict | None = None) -> dict:
    """Append every valid crop of the training tracks to the pack in `out`. Returns the report."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scales, ids, starts_all, seen = [], [], [], set()
    with open(out / "d.i16", "wb") as fd, open(out / "b.i16", "wb") as fb:
        for track in tracks(lambda split, _tid: split == "train"):
            if track.split != "train":
                continue
            if track.id in seen:
                raise data.IngestError(f"duplicate track {track.id}")
            seen.add(track.id)
            stems = {k: data.resample_to_16k(v, track.sr) for k, v in track.load().items()}
            track.stems = None
            d = stems.pop("speech")
            b = np.sum([stems[k] for k in sorted(stems)], axis=0).astype(np.float32)
            for s in data.valid_crop_starts(d, b):
                (di, ds), (bi, bs) = to_int16(d[s:s + CLIP]), to_int16(b[s:s + CLIP])
                fd.write(di.tobytes()), fb.write(bi.tobytes())
                scales.append((ds, bs)), ids.append(track.id), starts_all.append(s)
            if len(seen) % 100 == 0:
                log(f"{len(seen)} tracks, {len(ids)} crops")
    if not ids:
        raise data.IngestError("no usable training crops")
    scales = np.asarray(scales, np.float32)
    np.savez(out / "rows.npz", d_scale=scales[:, 0], b_scale=scales[:, 1], track=np.asarray(ids),
             start=np.asarray(starts_all, np.int64))
    sha = {}
    for name in ("d.i16", "b.i16", "rows.npz"):
        h = hashlib.sha256()
        with open(out / name, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        sha[name] = h.hexdigest()
    full = {"split": "train", "tracks": len(seen), "crops": len(ids), "sha256": sha, **(report or {})}
    (out / "report.json").write_text(json.dumps(full, indent=1, sort_keys=True))
    log(f"wrote {out}: {len(seen)} tracks, {len(ids)} crops")
    return full


def load(path: Path) -> dict:
    """Scales and rows in memory, d and b int16 [N, 64000] memory-mapped (processes share one copy)."""
    path = Path(path)
    with np.load(path / "rows.npz") as z:
        rows = {k: z[k] for k in z.files}
    for k in ("d", "b"):
        rows[k] = np.memmap(path / f"{k}.i16", dtype="<i2", mode="r").reshape(-1, CLIP)
        if len(rows[k]) != len(rows["start"]):
            raise ValueError(f"{path / k}.i16 has {len(rows[k])} rows, rows.npz {len(rows['start'])}")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m speechlift.bigpack")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)
    scratch, _ = sources._scratch(None)

    def attempt(base, budget):
        source = sources.dnr_track_source(
            [base.format(p) for p in sources.DNR_PARTS], sources.DNR_MD5, sizes=sources.DNR_SIZES,
            monitor=sources.ThroughputMonitor(sum(sources.DNR_SIZES), budget), spool_dir=scratch / "spool")
        return write(source, args.out, report={"transport": base.format(""),
                                               "part_md5": dict(zip(sources.DNR_PARTS, sources.DNR_MD5))})

    try:
        sources.with_mirror_retry(attempt, [sources.DNR_ZENODO, sources.DNR_MIRROR], sources.BUDGET_S)
    except data.IngestError as exc:
        log(f"FAILED ({type(exc).__name__}): {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
