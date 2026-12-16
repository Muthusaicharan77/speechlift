"""Source adapters for `speechlift.data.prepare` (spec T3 bullets 2, 4 and 5).

Real archives are only read in the Kaggle CPU prep session (Task 4). Every pure helper here is
unit-tested on synthetic bytes; the network paths are thin wrappers around them and log progress,
throughput and hashes so that a failure is loud and the cause is visible in the notebook log.
"""

import csv
import hashlib
import io
import os
import re
import shutil
import tempfile
import time
import zipfile
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf

from speechlift import data
from speechlift.data import (CLIP, B_RMS_MIN, D_RMS_MIN, IngestError, Track, TransportError,
                             crop_rank_key, log, open_url, resample_to_16k, rms, stream_tar_parts)

GiB = 2**30
SPOOL_CAP = 10 * GiB
BUDGET_S = 8 * 3600
CHECK_AT = 2 * GiB

# DnR v2: 11 gzip parts of one tar. Names, sizes and original MD5s as listed by the pinned mirror.
DNR_ZENODO = "https://zenodo.org/records/6949108/files/{}"
DNR_MIRROR_REV = "243c36f82ab9433b2f351ac43fe9ef94ef0c1b77"
DNR_MIRROR = f"https://huggingface.co/datasets/Den4ikAI/DnR-v2/resolve/{DNR_MIRROR_REV}/{{}}"
DNR_PARTS = [f"dnr_v2.tar.gz.{i:02d}" for i in range(11)]
DNR_SIZES = [10737418240] * 10 + [9046014144]
DNR_MD5 = ["c4d200e054e2b80b82bdaf70bd9927a2", "f5ad60624a69c1760de6289a0e4f391a",
           "41cd14f12b90a6347afac1e3fad8506a", "cf5ec720d68f90ef461fe1713118913b",
           "8f56a37b39ce65df6aca66fc07159d77", "b6d4bc7a2592bf09e5985beb2492cbd9",
           "23e9ce5861fa33b1667ba303cf759e0e", "8e8c115fcd083bc4215e51e36709e6a1",
           "8c3d65ebf197abb5054edfc8e6f77eb8", "eabe1367b91c12c3ccb9d160ddcf2aff",
           "e06ae1858761341365579de3a1228dc1"]
DNR_SPLITS = {"tr": "train", "cv": "dev", "tt": "test"}
DNR_STEMS = ("speech.wav", "music.wav", "sfx.wav")
DNR_OPTIONAL = ("annots.csv",)
DNR_LICENCE = "CC BY 4.0"
DNR_REVISION = "Zenodo 10.5281/zenodo.6949108 (DnR v2), parts dnr_v2.tar.gz.00-10"

OPENSLR = "https://openslr.trmal.net/resources/12/{}.tar.gz"
LIBRISPEECH_SPLITS = {"train": "train-clean-100", "dev": "dev-clean", "test": "test-clean"}
MLS_REV = "2e83e61823b4c47dcbcb1980bb88601274127609"
MLS_URL = f"https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/{MLS_REV}/{{}}/test-00000-of-00001.parquet"
VOCALSET_URL = "https://zenodo.org/records/1203819/files/VocalSet11.zip"
VOCALSET_MD5 = "0c09396242f946e7111ad7d8fc649b81"
FMA_METADATA_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
FMA_METADATA_SHA1 = "f0df49ffe5f2a6008d7dc83c6915b31835dfe733"
FMA_SMALL_URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
FMA_SMALL_SHA1 = "ade154f733639d52e35e32f5593efe5be76c6d70"
ESC_REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC_URL = f"https://github.com/karolpiczak/ESC-50/archive/{ESC_REV}.zip"

STEM_MIX_TRACKS = {"train": 192, "dev": 48, "test": 96}
STEM_MIX_CLIPS = {"train": 4, "dev": 4, "test": 4}


class ThroughputAbort(TransportError):
    """The first 2 GiB project to more than the remaining budget end to end."""


class SpoolCapExceeded(TransportError):
    """Interleaved stems needed more than the spool ceiling."""


# ---------------------------------------------------------------- transport

class ThroughputMonitor:
    def __init__(self, total_bytes, budget_s, check_at=CHECK_AT, log_every=GiB, clock=time.monotonic, log=log):
        self.total, self.budget, self.check_at, self.log_every = total_bytes, budget_s, check_at, log_every
        self.clock, self.log = clock, log
        self.t0 = clock()
        self.read, self.checked, self.next_log = 0, False, log_every

    def update(self, n):
        self.read += n
        if self.read < self.next_log and (self.checked or self.read < self.check_at):
            return
        elapsed = max(self.clock() - self.t0, 1e-9)
        projected = elapsed * self.total / self.read
        if self.read >= self.next_log:
            self.next_log += self.log_every
            self.log(f"read {self.read / GiB:.1f} of {self.total / GiB:.1f} GiB, "
                     f"{self.read / elapsed / 2**20:.1f} MiB/s, projected {projected / 3600:.2f} h end to end")
        if not self.checked and self.read >= self.check_at:
            self.checked = True
            self.log(f"throughput check after {self.read / GiB:.1f} GiB: projected {projected / 3600:.2f} h, "
                     f"budget {self.budget / 3600:.2f} h")
            if projected > self.budget:
                raise ThroughputAbort(f"projected {projected / 3600:.2f} h > budget {self.budget / 3600:.2f} h")


def with_mirror_retry(attempt, bases, budget_s, clock=time.monotonic):
    """Run attempt(base, remaining_budget) on the primary, then once on the mirror after a TransportError."""
    start = clock()
    for i, base in enumerate(bases):
        remaining = budget_s - (clock() - start)
        if remaining <= 0:
            raise TransportError(f"transport budget exhausted before trying {base}")
        try:
            return attempt(base, remaining)
        except TransportError as exc:
            if i == len(bases) - 1:
                raise
            log(f"transport failed on {base}: {exc}")
            log(f"retrying once with {bases[i + 1]}, {(budget_s - (clock() - start)) / 3600:.2f} h budget left")


def download(url, dest: Path, hash_name: str, expected: str | None, opener=None, monitor=None) -> str:
    """Stream url to dest (via a .part file), hashing on the way; returns the hex digest."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.new(hash_name)
    t0, count, next_log = time.monotonic(), 0, GiB // 4
    log(f"downloading {url}")
    try:
        resp = (opener or open_url)(url)
        with resp, open(part, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
                count += len(chunk)
                if monitor is not None:
                    monitor.update(len(chunk))
                if count >= next_log:
                    next_log += GiB // 4
                    log(f"  {count / GiB:.2f} GiB, {count / max(time.monotonic() - t0, 1e-9) / 2**20:.1f} MiB/s")
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise TransportError(f"{url}: {exc}") from exc
    digest = h.hexdigest()
    if expected is not None and digest != expected:
        part.unlink(missing_ok=True)
        raise TransportError(f"{url}: {hash_name} {digest} != published {expected}")
    os.replace(part, dest)
    log(f"  done: {count} bytes, {hash_name} {digest}" + (" (verified)" if expected else ""))
    return digest


def decode_audio(name: str, payload: bytes) -> tuple[np.ndarray, int]:
    """Decode with SoundFile to mono float32 (channel mean); invalid or nonfinite audio raises."""
    data.check_audio_bytes(name, payload)
    try:
        x, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    except Exception as exc:
        raise IngestError(f"{name}: decode failed ({exc})") from exc
    if x.shape[0] == 0:
        raise IngestError(f"{name}: no samples")
    x = x.mean(axis=1, dtype=np.float32) if x.shape[1] > 1 else x[:, 0]
    if not np.isfinite(x).all():
        raise IngestError(f"{name}: nonfinite samples")
    return np.ascontiguousarray(x), int(sr)


def decode_16k(name, payload):
    x, sr = decode_audio(name, payload)
    return resample_to_16k(x, sr)


def zip_member_16k(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    """Read and decode one zip member; any read or decode failure becomes IngestError."""
    try:
        payload = zf.read(name)
    except (zipfile.BadZipFile, zlib.error, KeyError, OSError, EOFError, NotImplementedError) as exc:
        raise IngestError(f"{name}: unreadable zip member ({exc!r})") from exc
    return decode_16k(name, payload)


# ---------------------------------------------------------------- DnR v2

def parse_dnr_member(name: str):
    """'dnr_v2/tr/1002/speech.wav' -> ('tr', '1002', 'speech.wav'); None for members we do not use."""
    parts = data._member_name(name).split("/")
    if len(parts) < 3:
        return None
    split, tid, fname = parts[-3:]
    if split not in DNR_SPLITS or fname not in DNR_STEMS + DNR_OPTIONAL or not tid:
        return None
    return split, tid, fname


class StemGrouper:
    """Groups stem members by (split, id). Up to `mem_tracks` open tracks stay in memory; older
    open tracks (interleaved archives) are spooled to disk under a byte ceiling."""

    def __init__(self, spool_dir: Path, cap_bytes=SPOOL_CAP, mem_tracks=2, want=None,
                 required=DNR_STEMS, optional=DNR_OPTIONAL):
        self.spool_dir, self.cap, self.mem_tracks, self.want = Path(spool_dir), cap_bytes, mem_tracks, want
        self.required, self.optional = required, optional
        self.pending: OrderedDict = OrderedDict()
        self.released: set = set()
        self.spooled_bytes = self.spooled_peak = 0

    def _spool_path(self, key, fname):
        return self.spool_dir / hashlib.sha1(f"{key}|{fname}".encode()).hexdigest()

    def _spool(self, key, entry):
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        for fname, payload in list(entry["files"].items()):
            if isinstance(payload, bytes):
                entry["files"][fname] = self._write(key, fname, payload)
        entry["spooled"] = True

    def _write(self, key, fname, payload):
        self.spooled_bytes += len(payload)
        self.spooled_peak = max(self.spooled_peak, self.spooled_bytes)
        if self.spooled_bytes > self.cap:
            raise SpoolCapExceeded(f"spool needs {self.spooled_bytes} bytes > cap {self.cap} (interleaved stems)")
        path = self._spool_path(key, fname)
        path.write_bytes(payload)
        return path

    def _release(self, key):
        entry = self.pending.pop(key)
        self.released.add(key)
        files = {}
        for fname, payload in entry["files"].items():
            if isinstance(payload, Path):
                files[fname] = payload.read_bytes()
                self.spooled_bytes -= len(files[fname])
                payload.unlink()
            else:
                files[fname] = payload
        return files

    def _ready(self, key):
        return all(f in self.pending[key]["files"] for f in self.required)

    def add(self, key, fname, payload: bytes):
        """Returns finished tracks. A track is released when all its stems and optional files are
        in, or when it has its required stems and a member of another track arrives (optional
        files are attached only if they came before that)."""
        if key in self.released:
            if fname in self.optional:
                return []  # late optional file of a released track
            raise IngestError(f"stem {fname} for track {key} arrived after the track was complete")
        if self.want is not None and not self.want(*key):
            if key in self.pending:
                self._release(key)
            return []
        done = [(k, self._release(k)) for k in list(self.pending) if k != key and self._ready(k)]
        entry = self.pending.get(key)
        if entry is None:
            entry = self.pending[key] = {"files": {}, "spooled": False}
        if fname in entry["files"]:
            raise IngestError(f"duplicate stem {fname} for track {key}")
        entry["files"][fname] = self._write(key, fname, payload) if entry["spooled"] else payload
        if all(f in entry["files"] for f in self.required + self.optional):
            return done + [(key, self._release(key))]
        in_memory = [k for k, e in self.pending.items() if not e["spooled"]]
        for k in in_memory[:max(0, len(in_memory) - self.mem_tracks)]:
            self._spool(k, self.pending[k])
        return done

    def is_open(self, key):
        return key in self.pending

    def finish(self):
        done = []
        for key in list(self.pending):
            if self.want is not None and not self.want(*key):
                self._release(key)
                continue
            missing = [f for f in self.required if f not in self.pending[key]["files"]]
            if missing:
                raise IngestError(f"track {key} missing {missing} at end of archive")
            done.append((key, self._release(key)))
        self.close()
        return done

    def close(self):
        if self.spool_dir.exists():
            shutil.rmtree(self.spool_dir)


def _dnr_track(key, files, names):
    osplit, tid = key
    sr = sf.info(io.BytesIO(files["speech.wav"])).samplerate
    annotations = []
    if "annots.csv" in files:
        try:
            annotations = list(csv.DictReader(io.StringIO(files["annots.csv"].decode("utf-8", "replace"))))
        except csv.Error as exc:
            log(f"track {key}: unreadable annots.csv ({exc}); provenance without annotations")

    def loader():
        stems = {}
        for fname in DNR_STEMS:
            x, rate = decode_audio(names[fname], files[fname])
            if rate != sr:
                raise IngestError(f"track {key}: {fname} at {rate} Hz, speech at {sr} Hz")
            stems[fname[:-4]] = x
        return stems

    prov = {"group": f"dnr-{osplit}-{tid}", "paths": [names[f] for f in DNR_STEMS], "licence": DNR_LICENCE,
            "revision": DNR_REVISION, "official_split": osplit, "annotations": annotations}
    return Track(id=tid, split=DNR_SPLITS[osplit], sr=sr, provenance=prov, loader=loader)


def dnr_track_source(urls, md5s, *, opener=None, spool_dir: Path, cap_bytes=SPOOL_CAP, monitor=None,
                     sizes=None):
    """Returns source(want) -> Iterator[Track] over the streamed DnR v2 parts."""

    def source(want):
        grouper = StemGrouper(spool_dir, cap_bytes, want=lambda s, t: want(DNR_SPLITS[s], t))
        names = {}

        def member_want(name):
            p = parse_dnr_member(name)
            return p is not None and (want(DNR_SPLITS[p[0]], p[1]) or grouper.is_open(p[:2]))

        try:
            for name, payload in stream_tar_parts(urls, md5s, want=member_want, opener=opener,
                                                  monitor=monitor, sizes=sizes):
                split, tid, fname = parse_dnr_member(name)
                names.setdefault((split, tid), {})[fname] = name
                for key, files in grouper.add((split, tid), fname, payload):
                    yield _dnr_track(key, files, names.pop(key))
            for key, files in grouper.finish():
                yield _dnr_track(key, files, names.pop(key))
        finally:
            grouper.close()

    return source


def _scratch(scratch):
    """(path, created_here): a default scratch dir is removed when the run ends."""
    if scratch:
        return Path(scratch), False
    return Path(tempfile.mkdtemp(prefix="speechlift-prep-")), True


def run_dnr(out, scratch=None, budget_s=BUDGET_S):
    scratch, owned = _scratch(scratch)
    try:
        return _run_dnr(out, scratch, budget_s)
    finally:
        if owned:
            shutil.rmtree(scratch, ignore_errors=True)


def _run_dnr(out, scratch, budget_s):
    collected = collect_challenge(scratch)

    def attempt(base, budget):
        log(f"DnR v2 stream from {base.format('')} with {budget / 3600:.2f} h budget")
        monitor = ThroughputMonitor(sum(DNR_SIZES), budget)
        source = dnr_track_source([base.format(p) for p in DNR_PARTS], DNR_MD5, monitor=monitor,
                                  sizes=DNR_SIZES, spool_dir=scratch / "spool")
        return data.prepare(source, out, source_name="dnr-v2",
                            challenge=lambda bgs: data.build_challenge(bgs, collected=collected),
                            report={"transport": base.format(""), "mirror_revision": DNR_MIRROR_REV,
                                    "part_md5": dict(zip(DNR_PARTS, DNR_MD5)),
                                    "challenge_sources": collected["sources"]})

    return with_mirror_retry(attempt, [DNR_ZENODO, DNR_MIRROR], budget_s)


# ---------------------------------------------------------------- LibriSpeech, MLS, VocalSet

def librispeech_utterances(subset, *, opener=None):
    """(speaker, utt_id, loader, info) for every FLAC in an OpenSLR LibriSpeech subset (streamed)."""
    url = OPENSLR.format(subset)
    log(f"streaming {url}")
    for name, payload in stream_tar_parts([url], [None], want=lambda n: n.endswith(".flac"), opener=opener):
        utt_id = name.rsplit("/", 1)[-1][:-5]
        yield (utt_id.split("-")[0], utt_id, (lambda n=name, p=payload: decode_16k(n, p)),
               {"path": name, "licence": "CC BY 4.0", "source": f"LibriSpeech {subset} (OpenSLR 12)"})


def mls_utterances(lang, scratch: Path, opener=None, digests=None):
    """(speaker, utt_id, loader, info) from the pinned MLS test parquet (PyArrow, imported lazily)."""
    import pyarrow.parquet as pq

    path = Path(scratch) / f"mls-{lang}-test.parquet"
    digest = download(MLS_URL.format(lang), path, "sha256", None, opener=opener)
    if digests is not None:
        digests[f"mls/{lang}/test-00000-of-00001.parquet"] = digest
    try:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=["audio", "speaker_id", "id"], batch_size=64):
            for rec in batch.to_pylist():
                uid = str(rec["id"])
                payload = rec["audio"]["bytes"]
                yield (str(rec["speaker_id"]), uid, (lambda u=uid, p=payload: decode_16k(f"mls-{lang}-{u}", p)),
                       {"path": f"{lang}/test/{uid}", "licence": "CC BY 4.0",
                        "source": f"MLS {lang} test, HF revision {MLS_REV}"})
    finally:
        path.unlink(missing_ok=True)


def singer_from_path(path: str):
    for comp in path.split("/")[:-1]:
        if re.fullmatch(r"(male|female)\d+", comp):
            return comp
    return None


def vocalset_members(zf: zipfile.ZipFile):
    """Sorted (singer, member) for WAV files under an `excerpts` directory."""
    out = []
    for name in sorted(zf.namelist()):
        comps = name.split("/")
        if name.endswith("/") or "__MACOSX" in comps or comps[-1].startswith("._"):
            continue
        if not name.lower().endswith(".wav") or "excerpts" not in comps[:-1]:
            continue
        singer = singer_from_path(name)
        if singer is not None:
            out.append((singer, name))
    return out


def vocalset_singing(scratch: Path, opener=None):
    path = Path(scratch) / "VocalSet11.zip"
    download(VOCALSET_URL, path, "md5", VOCALSET_MD5, opener=opener)
    try:
        with zipfile.ZipFile(path) as zf:
            members = vocalset_members(zf)
            log(f"VocalSet: {len(members)} excerpt files from {len({s for s, _ in members})} singers")
            for singer, name in members:
                yield singer, name, zip_member_16k(zf, name), {"licence": "CC BY 4.0",
                                                                      "source": "VocalSet 1.1"}
    finally:
        path.unlink(missing_ok=True)


def collect_challenge(scratch: Path, opener=None):
    """Language and singing inputs for the challenge pack (run before the main stream)."""
    Path(scratch).mkdir(parents=True, exist_ok=True)
    digests = {}
    languages = {"english": librispeech_utterances("test-other", opener=opener),
                 "german": mls_utterances("german", scratch, opener, digests),
                 "spanish": mls_utterances("spanish", scratch, opener, digests)}
    collected = data.collect_challenge_inputs(languages, vocalset_singing(scratch, opener))
    collected["sources"] = {"english": OPENSLR.format("test-other"), "mls_revision": MLS_REV,
                            "mls_sha256": digests, "vocalset": VOCALSET_URL, "vocalset_md5": VOCALSET_MD5}
    return collected


# ---------------------------------------------------------------- FMA and ESC-10 (stem-mix fallback)

def parse_fma_tracks(text: str) -> list[dict]:
    """tracks.csv with its two header rows (plus the 'track_id' index row): keys are (top, sub)."""
    reader = csv.reader(io.StringIO(text))
    top, sub = next(reader), next(reader)
    columns = list(zip(top, sub))[1:]
    rows = []
    for rec in reader:
        if not rec or (rec[0] == "track_id" and not any(rec[1:])):
            continue
        row = {"track_id": rec[0]}
        row.update(zip(columns, rec[1:]))
        rows.append(row)
    return rows


_RESTRICTED = ("noncommercial", "non-commercial", "non commercial", "noderiv", "no deriv", "no-deriv",
               "sharealike", "share alike", "share-alike")


def fma_licence_ok(text: str) -> bool:
    """CC BY with an explicit version, or CC0."""
    t = (text or "").strip().lower()
    if not t:
        return False
    if re.search(r"\bcc0\b", t):
        return True
    if any(r in t for r in _RESTRICTED):
        return False
    is_by = re.search(r"\battribution\b", t) or re.search(r"\bcc[- ]by\b", t)
    return bool(is_by and re.search(r"\d\.\d", t))


FMA_SPLITS = {"training": "train", "validation": "dev", "test": "test"}
_SPLIT_ORDER = {"test": 0, "dev": 1, "train": 2}


def fma_eligible(rows) -> dict[str, tuple[str, str]]:
    """Small-subset CC BY/CC0 tracks -> (split, artist), each artist kept only in its first split
    in test/dev/train order."""
    cand = [r for r in rows if r.get(("set", "subset")) == "small" and r.get(("set", "split")) in FMA_SPLITS
            and fma_licence_ok(r.get(("track", "license"), ""))]
    artist_split = {}
    for r in cand:
        a, s = r[("artist", "id")], FMA_SPLITS[r[("set", "split")]]
        if a not in artist_split or _SPLIT_ORDER[s] < _SPLIT_ORDER[artist_split[a]]:
            artist_split[a] = s
    return {r["track_id"]: (FMA_SPLITS[r[("set", "split")]], r[("artist", "id")]) for r in cand
            if FMA_SPLITS[r[("set", "split")]] == artist_split[r[("artist", "id")]]}


def fma_member(track_id: str) -> str:
    tid = f"{int(track_id):06d}"
    return f"fma_small/{tid[:3]}/{tid}.mp3"


ESC_FOLDS = {1: "train", 2: "train", 3: "train", 4: "dev", 5: "test"}
_ESC_LINE = re.compile(r"^- \[([^\]]+)\.ogg\]:\s*(.*?)\s*\[([^\]]+)\]\s*$")


def parse_esc_credits(text: str) -> dict:
    credits = {}
    for line in text.splitlines():
        m = _ESC_LINE.match(line.strip())
        if m:
            credits[m.group(1)] = {"credit": m.group(2), "licence": m.group(3).strip().upper().replace(" ", "-")}
    return credits


def _esc_licence_ok(lic: str) -> bool:
    return lic == "CC0" or re.fullmatch(r"CC-BY(-\d\.\d)?", lic) is not None


def esc_eligible(csv_text: str, credits: dict) -> list[dict]:
    """ESC-10 clips with a CC BY or CC0 credit, split by fold (1-3/4/5), src_file groups kept whole."""
    clips, group_split = [], {}
    for row in csv.DictReader(io.StringIO(csv_text)):
        if row["esc10"] != "True":
            continue
        stem = row["filename"].rsplit("-", 1)[0]
        credit = credits.get(stem)
        if credit is None or not _esc_licence_ok(credit["licence"]):
            continue
        split, group = ESC_FOLDS[int(row["fold"])], f"esc-{row['src_file']}"
        if group_split.setdefault(group, split) != split:
            raise IngestError(f"ESC-10 source {group} spans {group_split[group]} and {split}")
        clips.append({"filename": row["filename"], "split": split, "group": group, "id": stem,
                      "licence": credit["licence"], "credit": credit["credit"]})
    return clips


def _music_crop(split, m, audio):
    starts = [k * CLIP for k in range(len(audio) // CLIP) if rms(audio[k * CLIP:(k + 1) * CLIP]) >= B_RMS_MIN]
    if not starts:
        return None
    s = min(starts, key=lambda s: (crop_rank_key(split, m["id"], s), str(s)))
    return s, audio[s:s + CLIP]


def stem_mix_tracks(split, music, utts, fx, n_tracks) -> list[Track]:
    """Build n_tracks four-clip tracks: one fixed music crop, four successive hash-ordered
    utterances, hash-ordered effects cycled within the split at equal RMS to the music."""
    def order(items):
        return sorted(items, key=lambda it: (crop_rank_key(split, it["id"], None), it["id"]))

    speech = [u for u in order(utts) if len(data._audio(u["audio"])) >= CLIP
              and rms(data._audio(u["audio"])[:CLIP]) >= D_RMS_MIN]
    effects = [f for f in order(fx) if rms(data._audio(f["audio"])[:CLIP]) >= B_RMS_MIN
               and len(data._audio(f["audio"])) >= CLIP]
    if not effects:
        raise IngestError(f"stem-mix {split}: no eligible effects clips")
    tracks, ui, mi = [], 0, 0
    for m in order(music):
        if len(tracks) == n_tracks:
            break
        try:
            audio = data._audio(m["audio"])
        except IngestError as exc:
            log(f"stem-mix {split}: dropping broken music {m['id']}: {exc}")
            continue
        picked = _music_crop(split, m, audio)
        if picked is None:
            continue
        if ui + 4 > len(speech):
            raise IngestError(f"stem-mix {split} shortfall: {len(speech)} eligible utterances for "
                              f"{n_tracks} music tracks x 4")
        ms, mc = picked
        sp, sx, crops = [], [], {}
        for j in range(4):
            u, f = speech[ui + j], effects[mi % len(effects)]
            mi += 1
            e = np.asarray(data._audio(f["audio"])[:CLIP], np.float64)
            e *= rms(mc) / rms(e)
            sp.append(np.asarray(data._audio(u["audio"])[:CLIP], np.float32))
            sx.append(e.astype(np.float32))
            crops[j * CLIP] = {"paths": [m["path"], u["path"], f["path"]], "speech": u["id"], "sfx": f["id"],
                               "speaker": u.get("speaker"), "music_start_samples": int(ms),
                               "licence": f"{m['licence']} (music); CC BY 4.0 (LibriSpeech); "
                                          f"{f['licence']} (ESC-10)",
                               "credits": {"effects": f.get("credit", "")}}
        ui += 4
        stems = {"speech": np.concatenate(sp), "music": np.tile(mc, 4).astype(np.float32),
                 "sfx": np.concatenate(sx)}
        prov = {"group": m["group"], "paths": [m["path"]], "licence": m["licence"],
                "artist_id": m.get("artist"), "crops": crops}
        tracks.append(Track(id=m["id"], split=split, sr=data.SR, stems=stems, provenance=prov))
    if len(tracks) < n_tracks:
        raise IngestError(f"stem-mix {split} shortfall: {len(tracks)} of {n_tracks} eligible music tracks")
    return tracks


def _best_utterances(subset, split, n, opener=None):
    """The n hash-best LibriSpeech utterances of at least 4 s with dialogue RMS >= 0.003 (first 4 s)."""
    best = data.BestN(n)
    for speaker, uid, loader, info in librispeech_utterances(subset, opener=opener):
        key = crop_rank_key(split, uid, None)
        if not best.would_accept(key, uid):
            continue
        x = loader()
        if len(x) >= CLIP and rms(x[:CLIP]) >= D_RMS_MIN:
            best.push(key, uid, {"id": uid, "audio": x[:CLIP].copy(), "path": info["path"], "speaker": speaker})
    if len(best.items) < n:
        raise IngestError(f"LibriSpeech {subset} shortfall: {len(best.items)} of {n} eligible utterances")
    return [p for _k, _i, p in best.items]


def _zip_find(zf, suffix):
    hits = [n for n in zf.namelist() if n.endswith(suffix)]
    if len(hits) != 1:
        raise IngestError(f"expected one member ending {suffix}, found {len(hits)}")
    return hits[0]


def run_stem_mix(out, scratch=None):
    if "MP3" not in sf.available_formats():
        raise IngestError(f"libsndfile {sf.__libsndfile_version__} cannot decode MP3")
    scratch, owned = _scratch(scratch)
    try:
        return _run_stem_mix(out, scratch)
    finally:
        if owned:
            shutil.rmtree(scratch, ignore_errors=True)


def _run_stem_mix(out, scratch):
    collected = collect_challenge(scratch)
    meta_zip, small_zip, esc_zip = scratch / "fma_metadata.zip", scratch / "fma_small.zip", scratch / "esc50.zip"
    download(FMA_METADATA_URL, meta_zip, "sha1", FMA_METADATA_SHA1)
    with zipfile.ZipFile(meta_zip) as zf:
        rows = parse_fma_tracks(zf.read(_zip_find(zf, "tracks.csv")).decode("utf-8"))
    meta_zip.unlink()
    eligible = fma_eligible(rows)
    lic_counts = {}
    for r in rows:
        if r.get(("set", "subset")) == "small":
            lic = r.get(("track", "license"), "")
            lic_counts[lic] = lic_counts.get(lic, 0) + 1
    log(f"FMA small licences: {lic_counts}")
    per_split = {s: sum(1 for v in eligible.values() if v[0] == s) for s in STEM_MIX_TRACKS}
    log(f"FMA eligible (CC BY/CC0, artist-disjoint) per split: {per_split}")
    for s, n in STEM_MIX_TRACKS.items():
        if per_split[s] < n:
            raise IngestError(f"FMA licence/split audit: {per_split[s]} eligible {s} tracks, need {n}")
    esc_sha = download(ESC_URL, esc_zip, "sha256", None)
    with zipfile.ZipFile(esc_zip) as ez:
        credits = parse_esc_credits(ez.read(_zip_find(ez, "/LICENSE")).decode("utf-8"))
        clips = esc_eligible(ez.read(_zip_find(ez, "/meta/esc50.csv")).decode("utf-8"), credits)
        audio_dir = _zip_find(ez, "/meta/esc50.csv").rsplit("/meta/", 1)[0] + "/audio/"
        for c in clips:
            name = audio_dir + c["filename"]
            c["audio"] = zip_member_16k(ez, name)
            c["path"] = f"ESC-50@{ESC_REV}/audio/{c['filename']}"
    esc_zip.unlink()
    download(FMA_SMALL_URL, small_zip, "sha1", FMA_SMALL_SHA1)
    licence_of = {r["track_id"]: r[("track", "license")] for r in rows if r["track_id"] in eligible}
    tracks, reuse = [], {}
    with zipfile.ZipFile(small_zip) as zf:
        for split, n in STEM_MIX_TRACKS.items():
            music = [{"id": tid, "group": f"fma-{tid}", "artist": artist, "path": fma_member(tid),
                      "licence": licence_of[tid],
                      "audio": (lambda name=fma_member(tid): zip_member_16k(zf, name))}
                     for tid, (s, artist) in eligible.items() if s == split]
            utts = _best_utterances(LIBRISPEECH_SPLITS[split], split, 4 * n)
            fx = [c for c in clips if c["split"] == split]
            tracks += stem_mix_tracks(split, music, utts, fx, n)
            reuse[split] = {"mixtures": 4 * n, "distinct_effects": min(4 * n, len(fx))}
            log(f"stem-mix {split}: {n} music tracks, effects reuse {reuse[split]}")
    small_zip.unlink()
    return data.prepare(tracks, out, counts=STEM_MIX_TRACKS, clips_per_track=STEM_MIX_CLIPS,
                        source_name="stem-mix",
                        challenge=lambda bgs: data.build_challenge(bgs, collected=collected),
                        report={"effects_reuse": reuse, "esc_zip_sha256": esc_sha, "esc_revision": ESC_REV,
                                "fma_sha1": {"fma_metadata.zip": FMA_METADATA_SHA1, "fma_small.zip": FMA_SMALL_SHA1},
                                "librispeech": {s: OPENSLR.format(v) for s, v in LIBRISPEECH_SPLITS.items()},
                                "challenge_sources": collected["sources"]})
