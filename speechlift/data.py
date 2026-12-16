"""Data preparation core (spec T3): mixing, crop selection, tar streaming, packs and manifests.

`prepare` takes an iterable of `Track` records (or a callable that receives a `want(split, id)`
predicate and returns one) and does selection, cropping, mixing and packing. The `dnr-v2` and
`stem-mix` adapters in `speechlift.sources` yield those records from the streamed archives.

CLI: python -m speechlift.data prepare --source {dnr-v2,stem-mix} --out OUT/data [--scratch DIR]
"""

import argparse
import bisect
import ctypes
import errno
import gzip
import hashlib
import io
import json
import logging
import math
import os
import shutil
import sys
import tarfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
CLIP = 4 * SR                     # 64,000 samples per 4 s crop
N_CANDIDATES = 15                 # nonoverlapping 4 s candidates per track
D_RMS_MIN = 0.003                 # dialogue crop RMS gate, before normalization
B_RMS_MIN = 0.001                 # background crop RMS gate, before normalization
PEAK = 0.95
DBRS = (-6.0, 0.0, 6.0)
SEED = 362
TRACK_COUNTS = {"train": 768, "dev": 96, "test": 192}
CLIPS_PER_TRACK = {"train": 2, "dev": 1, "test": 1}
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")
MAX_PACK_BYTES = int(1.5 * 2**30)  # peak output pack size


class IngestError(RuntimeError):
    """Archive, audio, licence or count problem. Prep stops and the previous output stays intact."""


class TransportError(IngestError):
    """Transport problem (network, MD5, throughput, spool cap): the one mirror retry applies."""


LOGGER = logging.getLogger("speechlift.prep")


def log(*parts):
    """Progress log; the CLI shows it on stderr, library and test use stays quiet."""
    LOGGER.info(" ".join(str(p) for p in parts))


@dataclass
class Track:
    """One source track. `stems` has 'speech' plus background stems (summed into b), at rate `sr`."""

    id: str
    split: str
    sr: int
    provenance: dict = field(default_factory=dict)
    stems: dict | None = None
    loader: Callable[[], dict] | None = None

    def load(self) -> dict:
        if self.stems is None:
            if self.loader is None:
                raise IngestError(f"track {self.split}/{self.id} has no audio")
            self.stems = self.loader()
        return self.stems


# ---------------------------------------------------------------- signal helpers

def rms(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def mix(d: np.ndarray, b: np.ndarray, dbr_db: float):
    """Scale b to the requested dialogue-to-background ratio; jointly scale only if peak > 0.95.

    Returns float32 (x, d, b) with x == d + b exactly.
    """
    d64 = np.asarray(d, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if d64.shape != b64.shape or d64.ndim != 1:
        raise ValueError(f"mix expects equal mono arrays, got {d64.shape} and {b64.shape}")
    pd, pb = np.mean(d64 * d64), np.mean(b64 * b64)
    if pd <= 0 or pb <= 0:
        raise ValueError("mix needs nonsilent dialogue and background")
    b64 = b64 * math.sqrt(pd / pb / 10 ** (dbr_db / 10))
    peak = np.abs(d64 + b64).max()
    scale = PEAK / peak if peak > PEAK else 1.0
    while True:
        d32 = (d64 * scale).astype(np.float32)
        b32 = (b64 * scale).astype(np.float32)
        x32 = d32 + b32
        if np.abs(x32).max() <= PEAK:
            return x32, d32, b32
        scale *= 1 - 1e-6


def crop_rank_key(split: str, track_id: str, start: int | None) -> str:
    return hashlib.sha256(f"{SEED}|{split}|{track_id}|{'' if start is None else start}".encode()).hexdigest()


def resample_factors(sr: int) -> tuple[int, int]:
    g = math.gcd(SR, int(sr))
    return SR // g, int(sr) // g


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    up, down = resample_factors(sr)
    x = np.asarray(x, dtype=np.float32)
    if up == down:
        return x
    return resample_poly(x, up, down).astype(np.float32)


def valid_crop_starts(d: np.ndarray, b: np.ndarray, n_candidates: int = N_CANDIDATES) -> list[int]:
    """Starts of the nonoverlapping 4 s candidates that pass both RMS gates, in time order."""
    n = min(len(d), len(b)) // CLIP
    starts = []
    for k in range(min(n, n_candidates)):
        s = k * CLIP
        if rms(d[s:s + CLIP]) >= D_RMS_MIN and rms(b[s:s + CLIP]) >= B_RMS_MIN:
            starts.append(s)
    return starts


class BestN:
    """Keeps the n smallest (key, id) entries: the bounded per-split selection."""

    def __init__(self, n: int):
        self.n = n
        self.items: list[tuple] = []

    def would_accept(self, key: str, tid: str) -> bool:
        return self.n > 0 and (len(self.items) < self.n or (key, tid) < self.items[-1][:2])

    def push(self, key: str, tid: str, payload) -> None:
        if not self.would_accept(key, tid):
            return
        bisect.insort(self.items, (key, tid, payload), key=lambda t: t[:2])
        if len(self.items) > self.n:
            self.items.pop()


# ---------------------------------------------------------------- archive streaming

def check_audio_bytes(name: str, payload: bytes) -> None:
    """Cheap validity check: strict RIFF chunk walk for WAV, a libsndfile header read for the rest."""
    if name.lower().endswith(".wav"):
        if len(payload) < 12 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
            raise IngestError(f"{name}: not a RIFF/WAVE file")
        if int.from_bytes(payload[4:8], "little") + 8 > len(payload):
            raise IngestError(f"{name}: truncated (RIFF size exceeds member size)")
        pos, chunks = 12, set()
        while pos + 8 <= len(payload):
            size = int.from_bytes(payload[pos + 4:pos + 8], "little")
            if pos + 8 + size > len(payload):
                raise IngestError(f"{name}: truncated {payload[pos:pos + 4]!r} chunk")
            chunks.add(payload[pos:pos + 4])
            pos += 8 + size + (size & 1)
        if not {b"fmt ", b"data"} <= chunks:
            raise IngestError(f"{name}: missing fmt or data chunk")
    try:
        info = sf.info(io.BytesIO(payload))
    except Exception as exc:  # libsndfile raises RuntimeError/LibsndfileError
        raise IngestError(f"{name}: undecodable audio ({exc})") from exc
    if info.frames <= 0 or info.samplerate <= 0:
        raise IngestError(f"{name}: empty audio")


def open_url(url: str):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "speechlift-prep"})
    return urllib.request.urlopen(req, timeout=120)


class _PartChain(io.RawIOBase):
    """Concatenates numbered parts in order, verifying each part's MD5 (and size) at its end."""

    def __init__(self, urls, md5s, opener, monitor=None, sizes=None):
        if len(urls) != len(md5s):
            raise ValueError("one MD5 (or None) per part")
        self.urls, self.md5s, self.sizes = list(urls), list(md5s), sizes
        self.opener, self.monitor = opener or open_url, monitor
        self.i, self.resp, self.hash, self.count = 0, None, None, 0

    def readable(self):
        return True

    def _finish_part(self):
        url, want = self.urls[self.i], self.md5s[self.i]
        self.resp.close()
        self.resp = None
        got = self.hash.hexdigest()
        if self.sizes is not None and self.sizes[self.i] is not None and self.count != self.sizes[self.i]:
            raise TransportError(f"{url}: {self.count} bytes, expected {self.sizes[self.i]}")
        if want is not None and got != want:
            raise TransportError(f"{url}: MD5 {got} != published {want}")
        log(f"part {self.i + 1}/{len(self.urls)} ok: {self.count} bytes, md5 {got}")
        self.i += 1

    def readinto(self, buf):
        while True:
            if self.resp is None:
                if self.i >= len(self.urls):
                    return 0
                try:
                    self.resp = self.opener(self.urls[self.i])
                except OSError as exc:
                    raise TransportError(f"{self.urls[self.i]}: {exc}") from exc
                self.hash, self.count = hashlib.md5(), 0
            try:
                chunk = self.resp.read(len(buf))
            except (OSError, EOFError) as exc:
                raise TransportError(f"{self.urls[self.i]}: read failed after {self.count} bytes: {exc}") from exc
            except Exception as exc:  # http.client.IncompleteRead and friends
                raise TransportError(f"{self.urls[self.i]}: {exc!r}") from exc
            if not chunk:
                self._finish_part()
                continue
            n = len(chunk)
            buf[:n] = chunk
            self.hash.update(chunk)
            self.count += n
            if self.monitor is not None:
                self.monitor.update(n)
            return n

    def close(self):
        if self.resp is not None:
            self.resp.close()
            self.resp = None
        super().close()


def _member_name(name: str) -> str:
    while name.startswith("./"):
        name = name[2:]
    return name.lstrip("/")


def stream_tar_parts(urls: list[str], md5s: list[str | None], *, want=None, opener=None,
                     monitor=None, sizes=None) -> Iterator[tuple[str, bytes]]:
    """Yield (name, bytes) of regular members of a gzip tar split into numbered parts.

    Parts are read in order into one gzip reader and `tarfile.open(mode="r|")`; nothing is
    extracted to disk. Directories are skipped; any other non-regular member, a duplicate member
    name, an MD5 mismatch or invalid audio raises IngestError. `want(name)` selects which regular
    members are read and yielded (all names are still checked for duplicates).
    """
    chain = _PartChain(urls, md5s, opener, monitor, sizes)
    buffered = io.BufferedReader(chain, 1 << 20)
    magic = buffered.peek(2)[:2]
    if magic != b"\x1f\x8b":
        chain.close()
        raise TransportError(f"{urls[0]}: not gzip data (starts with {magic!r}); an error page served as the part?")
    gz = gzip.GzipFile(fileobj=buffered, mode="rb")
    seen = set()
    try:
        with tarfile.open(fileobj=gz, mode="r|") as tf:
            for member in tf:
                name = _member_name(member.name)
                if name in seen:
                    raise IngestError(f"duplicate tar member {name}")
                seen.add(name)
                if member.isdir():
                    continue
                if not member.isreg():
                    raise IngestError(f"non-regular tar member {name} (type {member.type!r})")
                if want is not None and not want(name):
                    continue
                payload = tf.extractfile(member).read()
                if len(payload) != member.size:
                    raise IngestError(f"{name}: short member ({len(payload)} of {member.size} bytes)")
                if name.lower().endswith(AUDIO_EXT):
                    check_audio_bytes(name, payload)
                yield name, payload
        while gz.read(1 << 20):    # gzip trailer and CRC
            pass
        while buffered.read(1 << 20):  # reach the end of the last part: its MD5 is checked there
            pass
    except (tarfile.TarError, EOFError, gzip.BadGzipFile, zlib.error) as exc:
        if chain.i < len(chain.urls):
            # the part being read has not passed its MD5 check yet: treat as a transport fault
            raise TransportError(f"corrupt stream in unverified part {chain.urls[chain.i]}: {exc}") from exc
        raise IngestError(f"corrupt archive stream: {exc}") from exc
    finally:
        chain.close()


# ---------------------------------------------------------------- atomic output

def _save_npz(path: Path, arrays: dict) -> None:
    with open(path, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())


def _exchange(a: Path, b: Path) -> bool:
    """Atomically swap two paths with renameat2(RENAME_EXCHANGE); False if unsupported."""
    try:
        fn = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return False
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    at_fdcwd, rename_exchange = -100, 2
    if fn(at_fdcwd, os.fsencode(a), at_fdcwd, os.fsencode(b), rename_exchange) == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.EXDEV):
        return False
    raise OSError(err, os.strerror(err), str(b))


def write_packs_atomic(out: Path, packs: dict[str, dict[str, np.ndarray]], manifest: list[dict],
                       report: dict | None = None) -> None:
    """Write packs + manifest.jsonl into a temp sibling, then replace `out` in one rename."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f"{out.name}.tmp-{os.getpid()}"
    for stale in [*out.parent.glob(f"{out.name}.tmp-*"), *out.parent.glob(f"{out.name}.old-*")]:
        log(f"removing stale {stale}")
        shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    tmp.mkdir()
    try:
        for name, arrays in packs.items():
            _save_npz(tmp / f"{name}.npz", arrays)
        with open(tmp / "manifest.jsonl", "w") as f:
            for row in manifest:
                f.write(json.dumps(row, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if report is not None:
            (tmp / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        if not out.exists():
            os.rename(tmp, out)
        elif _exchange(tmp, out):
            shutil.rmtree(tmp)  # tmp now holds the previous output
        else:
            old = out.parent / f"{out.name}.old-{os.getpid()}"
            os.rename(out, old)
            try:
                os.rename(tmp, out)
            except BaseException:
                os.rename(old, out)
                raise
            shutil.rmtree(old)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


# ---------------------------------------------------------------- packs

def _pack(d_rows, b_rows, ids, groups, **extra) -> dict:
    def mat(rows):
        return np.stack(rows).astype(np.float32) if rows else np.zeros((0, CLIP), np.float32)

    def text(values):
        return np.array(values, dtype=str) if values else np.zeros(0, dtype="<U1")

    pack = {"d": mat(d_rows), "b": mat(b_rows), "ids": text(ids), "groups": text(groups)}
    for name, values in extra.items():
        pack[name] = mat(values) if name == "v" else text(values)
    return pack


def _row_sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()


def _extra_provenance(prov: dict) -> dict:
    return {k: v for k, v in prov.items() if k not in ("group", "paths", "licence", "crops")}


def _build_split(split, selected, source_name, rng):
    d_rows, b_rows, ids, groups, rows = [], [], [], [], []
    for _key, tid, (prov, crops) in selected:
        group = prov["group"]
        for start, d, b in crops:
            crop_prov = prov.get("crops", {}).get(start, {})
            paths = sorted(set(crop_prov.get("paths", prov.get("paths", []))))
            dbrs = [DBRS[int(rng.integers(len(DBRS)))]] if split == "train" else list(DBRS)
            for dbr in dbrs:
                x, dm, bm = mix(d, b, dbr)
                rid = f"{group}:{start}" if split == "train" else f"{group}:{start}:dbr{dbr:+.0f}"
                d_rows.append(dm)
                b_rows.append(bm)
                ids.append(rid)
                groups.append(group)
                row = {"id": rid, "group": group, "split": split, "source": source_name,
                       "source_paths": paths, "start_samples": int(start), "sha256": _row_sha(dm, bm),
                       "licence": crop_prov.get("licence", prov.get("licence", "")), "track_id": tid,
                       "dbr_db": dbr}
                row.update(_extra_provenance(prov))
                row.update({k: v for k, v in crop_prov.items() if k not in ("paths", "licence")})
                rows.append(row)
    return _pack(d_rows, b_rows, ids, groups), rows


def prepare(tracks, out: Path, *, counts: dict | None = None, clips_per_track: dict | None = None,
            source_name: str, challenge=None, report: dict | None = None) -> dict:
    """Select, crop, mix and pack tracks; write all packs atomically. Returns the report."""
    counts = dict(TRACK_COUNTS if counts is None else counts)
    clips_per_track = dict(CLIPS_PER_TRACK if clips_per_track is None else clips_per_track)
    selectors = {s: BestN(n) for s, n in counts.items()}

    def want(split, tid):
        sel = selectors.get(split)
        return sel is not None and sel.would_accept(crop_rank_key(split, tid, None), tid)

    stats = {s: {"seen": 0, "decoded": 0, "ineligible": 0} for s in counts}
    seen_ids, group_split = set(), {}
    t0 = time.monotonic()
    for track in (tracks(want) if callable(tracks) else tracks):
        if track.split not in selectors:
            raise IngestError(f"track {track.id}: unknown split {track.split!r}")
        if (track.split, track.id) in seen_ids:
            raise IngestError(f"duplicate track {track.split}/{track.id}")
        seen_ids.add((track.split, track.id))
        group = track.provenance.setdefault("group", f"{source_name}-{track.split}-{track.id}")
        if group_split.setdefault(group, track.split) != track.split:
            raise IngestError(f"group {group} appears in {group_split[group]} and {track.split}")
        st = stats[track.split]
        st["seen"] += 1
        if sum(s["seen"] for s in stats.values()) % 100 == 0:
            log(f"{sum(s['seen'] for s in stats.values())} tracks seen, {time.monotonic() - t0:.0f} s")
        key = crop_rank_key(track.split, track.id, None)
        if not selectors[track.split].would_accept(key, track.id):
            continue
        st["decoded"] += 1
        raw = track.load()
        lengths = {k: len(v) for k, v in raw.items()}
        if len(set(lengths.values())) > 1:
            raise IngestError(f"track {track.split}/{track.id}: stem lengths differ {lengths}")
        stems = {k: resample_to_16k(v, track.sr) for k, v in raw.items()}
        track.stems = None  # free the full-rate audio
        if "speech" not in stems or len(stems) < 2:
            raise IngestError(f"track {track.id}: needs speech and at least one background stem")
        d = stems.pop("speech")
        b = np.sum([stems[k] for k in sorted(stems)], axis=0).astype(np.float32)
        starts = sorted(valid_crop_starts(d, b),
                        key=lambda s: (crop_rank_key(track.split, track.id, s), str(s)))
        need = clips_per_track[track.split]
        if len(starts) < need:
            st["ineligible"] += 1
            continue
        crops = [(s, d[s:s + CLIP].copy(), b[s:s + CLIP].copy()) for s in starts[:need]]
        selectors[track.split].push(key, track.id, (track.provenance, crops))
    short = {s: (len(sel.items), sel.n) for s, sel in selectors.items() if len(sel.items) < sel.n}
    if short:
        detail = ", ".join(f"{s}: {have} of {n} eligible tracks" for s, (have, n) in short.items())
        raise IngestError(f"count shortfall ({detail}); stats {stats}")
    log(f"selection done: {stats}")

    rng = np.random.default_rng(SEED)
    packs, manifest, backgrounds = {}, [], []
    for split in counts:
        packs[split], rows = _build_split(split, selectors[split].items, source_name, rng)
        manifest += rows
    for _key, _tid, (prov, crops) in selectors.get("test", BestN(0)).items:
        start, _d, b = crops[0]
        crop_prov = prov.get("crops", {}).get(start, {})
        backgrounds.append({"group": prov["group"], "b": b,
                            "paths": sorted(set(crop_prov.get("paths", prov.get("paths", [])))),
                            "licence": crop_prov.get("licence", prov.get("licence", ""))})
    notes = []
    if challenge is not None:
        packs["challenge"], rows, notes = challenge(backgrounds)
        manifest += rows
    for name, pack in packs.items():
        size = sum(a.nbytes for a in pack.values())
        if size > MAX_PACK_BYTES:
            raise IngestError(f"{name}.npz would be {size / 2**30:.2f} GiB (limit 1.5 GiB)")
    full_report = {"source": source_name, "counts": counts, "clips_per_track": clips_per_track,
                   "stats": stats, "rows": {k: int(len(v["ids"])) for k, v in packs.items()},
                   "notes": notes, **(report or {})}
    write_packs_atomic(Path(out), packs, manifest, full_report)
    log(f"wrote {out}: {full_report['rows']}")
    return full_report


# ---------------------------------------------------------------- challenge packs

def _audio(a):
    return a() if callable(a) else a


def _collect_speakers(condition, utterances, per_speaker):
    best: dict[str, BestN] = {}
    for speaker, utt_id, audio, info in utterances:
        sel = best.setdefault(speaker, BestN(per_speaker))
        key = crop_rank_key(condition, utt_id, 0)
        if not sel.would_accept(key, utt_id):
            continue
        x = _audio(audio)
        if len(x) < CLIP or rms(x[:CLIP]) < D_RMS_MIN:
            continue
        sel.push(key, utt_id, (np.asarray(x[:CLIP], np.float32).copy(), info))
    ranked = sorted((crop_rank_key(condition, s, None), s) for s, sel in best.items()
                    if len(sel.items) >= per_speaker)
    return [(s, best[s].items) for _k, s in ranked]


def _collect_singers(singing, per_singer):
    best: dict[str, BestN] = {}
    for singer, path, audio, info in singing:
        sel = best.setdefault(singer, BestN(per_singer))
        x = _audio(audio)
        for k in range(len(x) // CLIP):
            s = k * CLIP
            crop = x[s:s + CLIP]
            if rms(crop) >= D_RMS_MIN:
                sel.push(crop_rank_key("singing", path, s), f"{path}@{s}",
                         (np.asarray(crop, np.float32).copy(), {**info, "path": path, "start": s}))
    ranked = sorted((crop_rank_key("singing", s, None), s) for s, sel in best.items()
                    if len(sel.items) >= per_singer)
    return [(s, best[s].items) for _k, s in ranked]


def collect_challenge_inputs(languages: dict, singing: Iterable, *, crops_per_speaker=4, crops_per_singer=2):
    """Rank speakers/singers and keep their best crops (small; can run before the main stream).

    languages: {condition: iterable of (speaker, utt_id, audio16k | loader, info)}
    singing: iterable of (singer, path, audio16k | loader, info)
    """
    speakers = {}
    for c, utts in languages.items():
        speakers[c] = _collect_speakers(c, utts, crops_per_speaker)
        log(f"challenge {c}: {len(speakers[c])} speakers with {crops_per_speaker} usable crops")
    singers = _collect_singers(singing, crops_per_singer)
    log(f"challenge singing: {len(singers)} singers with {crops_per_singer} usable crops")
    return {"speakers": speakers, "singers": singers, "crops_per_speaker": crops_per_speaker,
            "crops_per_singer": crops_per_singer}


def build_challenge(backgrounds, *, languages: dict | None = None, singing: Iterable | None = None,
                    collected: dict | None = None, n_speakers=12, crops_per_speaker=4, min_speakers=8,
                    n_singers=16, crops_per_singer=2):
    """Language and singing challenge rows on held-out test backgrounds (evaluation protocol).

    Pass raw `languages` and `singing` iterables (see collect_challenge_inputs) or `collected`.
    Returns (pack, manifest rows, notes).
    """
    if collected is None:
        collected = collect_challenge_inputs(languages, singing, crops_per_speaker=crops_per_speaker,
                                             crops_per_singer=crops_per_singer)
    crops_per_speaker = collected["crops_per_speaker"]
    crops_per_singer = collected["crops_per_singer"]
    n_lang_bg, n_sing_bg = n_speakers * crops_per_speaker, n_singers * crops_per_singer
    ranked = sorted(backgrounds, key=lambda g: (crop_rank_key("test", g["group"], None), g["group"]))
    if len(ranked) < n_lang_bg + n_sing_bg:
        raise IngestError(f"challenge shortfall: {len(ranked)} test backgrounds, need {n_lang_bg + n_sing_bg}")
    lang_bg, sing_bg = ranked[:n_lang_bg], ranked[n_lang_bg:n_lang_bg + n_sing_bg]

    speakers = collected["speakers"]
    have = {c: len(v) for c, v in speakers.items()}
    n = min([n_speakers, *have.values()])
    notes = []
    if n < n_speakers:
        short = ", ".join(f"{c} has {k}" for c, k in have.items() if k < n_speakers)
        if n < min_speakers:
            raise IngestError(f"language challenge shortfall: {short} speakers with {crops_per_speaker} "
                              f"usable crops (minimum {min_speakers})")
        notes.append(f"language speakers reduced to {n} in all conditions: {short} speakers with "
                     f"{crops_per_speaker} usable 4 s crops")
    means = {c: float(np.mean([rms(item[2][0]) for _s, items in speakers[c][:n] for item in items]))
             for c in speakers}
    target = float(np.mean(list(means.values())))

    d_rows, b_rows, v_rows, ids, groups, conds, rows = [], [], [], [], [], [], []
    zero = np.zeros(CLIP, np.float32)

    def add(rid, group, cond, d, b, v, paths, licence, bg_group, extra):
        d_rows.append(d)
        b_rows.append(b)
        v_rows.append(v)
        ids.append(rid)
        groups.append(group)
        conds.append(cond)
        rows.append({"id": rid, "group": group, "split": "challenge", "condition": cond,
                     "source": "challenge", "source_paths": paths, "start_samples": extra.pop("start", 0),
                     "sha256": _row_sha(d, b, v), "licence": licence, "background_group": bg_group,
                     **extra})

    for cond, ranked_speakers in speakers.items():
        gain = target / means[cond]
        for k, (speaker, items) in enumerate(ranked_speakers[:n]):
            for j, (_key, utt_id, (crop, info)) in enumerate(items):
                bg = lang_bg[k * crops_per_speaker + j]
                _x, d, b = mix(crop * gain, bg["b"], 0.0)
                add(f"challenge:{cond}:{k:02d}:{j}", f"lang-{k:02d}", cond, d, b, zero,
                    [info.get("path", utt_id), *bg["paths"]],
                    f"{info.get('licence', '')} (speech); {bg['licence']} (background)", bg["group"],
                    {"speaker": speaker, "utterance": utt_id, "dbr_db": 0.0, "dialogue_gain": gain})

    singers = collected["singers"]
    if len(singers) < n_singers:
        raise IngestError(f"singing challenge shortfall: {len(singers)} singers with {crops_per_singer} "
                          f"usable 4 s crops, need {n_singers}")
    for k, (singer, items) in enumerate(singers[:n_singers]):
        for j, (_key, _cid, (crop, info)) in enumerate(items):
            bg = sing_bg[k * crops_per_singer + j]
            b64 = np.asarray(bg["b"], np.float64)
            v64 = np.asarray(crop, np.float64)
            v64 *= math.sqrt(np.mean(b64 * b64) / np.mean(v64 * v64))
            scale = min(1.0, PEAK / max(np.abs(b64).max(), np.abs(b64 + v64).max()))
            b_only = (b64 * scale).astype(np.float32)
            v = (v64 * scale).astype(np.float32)
            paths = [info["path"], *bg["paths"]]
            licence = f"{info.get('licence', '')} (singing); {bg['licence']} (background)"
            extra = {"singer": singer, "start": info["start"], "peak_scale": scale}
            add(f"challenge:background-only:{k:02d}:{j}", f"vocalset-{singer}", "background only",
                zero, b_only, zero, paths, licence, bg["group"], dict(extra))
            add(f"challenge:singing:{k:02d}:{j}", f"vocalset-{singer}", "singing",
                zero, b_only + v, v, paths, licence, bg["group"], dict(extra))
    pack = _pack(d_rows, b_rows, ids, groups, v=v_rows, condition=conds)
    return pack, rows, notes


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m speechlift.data")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="build train/dev/test/challenge packs and manifest.jsonl")
    p.add_argument("--source", choices=("dnr-v2", "stem-mix"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path, default=None,
                   help="scratch directory for spooled members and downloads (default: a temp dir)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stderr)
    from speechlift import sources
    try:
        if args.source == "dnr-v2":
            sources.run_dnr(args.out, args.scratch)
        else:
            sources.run_stem_mix(args.out, args.scratch)
    except IngestError as exc:
        log(f"PREP FAILED ({type(exc).__name__}): {exc}")
        log(f"previous output at {args.out} (if any) is unchanged")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
