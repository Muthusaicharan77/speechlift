"""Mixing, ingestion, packing, DSP and scoring contracts (spec T3).

Synthetic in-memory data only: no network and no real archives.
"""

import gzip
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from speechlift import data, dsp, metrics

CLIP = 64000


def wav_bytes(x, sr=16000, subtype="FLOAT"):
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def make_tar_gz(members):
    """members: list of (name, bytes | None for a directory | ('symlink', target))."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tf:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            if payload is None:
                info.type = tarfile.DIRTYPE
                tf.addfile(info)
            elif isinstance(payload, tuple):
                info.type = tarfile.SYMTYPE
                info.linkname = payload[1]
                tf.addfile(info)
            else:
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
    return gzip.compress(raw.getvalue())


def split_parts(blob, n):
    step = max(1, len(blob) // n + 1)
    parts = [blob[i:i + step] for i in range(0, len(blob), step)]
    urls = [f"mem://part.{i:02d}" for i in range(len(parts))]
    md5s = [hashlib.md5(p).hexdigest() for p in parts]
    store = dict(zip(urls, parts))
    return urls, md5s, (lambda url: io.BytesIO(store[url]))


def noise(n, scale, seed):
    return (np.random.default_rng(seed).standard_normal(n) * scale).astype(np.float32)


def synthetic_track(tid, split, seed, sr=16000, seconds=20, silent_speech=False):
    n = sr * seconds
    speech = np.zeros(n, np.float32) if silent_speech else noise(n, 0.05, seed)
    stems = {"speech": speech, "music": noise(n, 0.02, seed + 1), "sfx": noise(n, 0.01, seed + 2)}
    return data.Track(id=tid, split=split, sr=sr, stems=stems,
                      provenance={"group": f"syn-{split}-{tid}", "paths": [f"{split}/{tid}"],
                                  "licence": "synthetic"})


def synthetic_tracks():
    tracks = []
    for split, n in (("train", 6), ("dev", 4), ("test", 4)):
        for i in range(n):
            seed = hash((split, i)) % 10000
            tracks.append(synthetic_track(f"{i:03d}", split, seed, silent_speech=(i == 0)))
    return tracks


SMALL_COUNTS = {"train": 3, "dev": 2, "test": 2}


class MixTests(unittest.TestCase):
    def test_mix_requested_ratio(self):
        d = noise(CLIP, 0.1, 1)
        b = noise(CLIP, 0.3, 2)
        x, d2, b2 = data.mix(d, b, 0.0)
        ratio = 10 * np.log10(np.mean(d2.astype(np.float64) ** 2) / np.mean(b2.astype(np.float64) ** 2))
        self.assertLess(abs(ratio), 1e-5)
        for dbr in (-6.0, 6.0):
            x, d2, b2 = data.mix(d, b, dbr)
            ratio = 10 * np.log10(np.mean(d2.astype(np.float64) ** 2) / np.mean(b2.astype(np.float64) ** 2))
            self.assertLess(abs(ratio - dbr), 1e-5)
        loud_d = noise(CLIP, 2.0, 3)
        loud_b = noise(CLIP, 5.0, 4)
        x, d2, b2 = data.mix(loud_d, loud_b, 0.0)
        self.assertLessEqual(float(np.abs(x).max()), 0.95)
        self.assertEqual(x.dtype, np.float32)
        quiet = data.mix(noise(CLIP, 0.001, 5), noise(CLIP, 0.001, 6), 0.0)
        self.assertGreater(float(np.abs(quiet[0]).max()), 0.0)

    def test_exact_stem_sum(self):
        for seed in range(5):
            x, d, b = data.mix(noise(CLIP, 0.5 + seed, seed), noise(CLIP, 1.0, seed + 10), 6.0 - 3 * seed)
            self.assertLessEqual(float(np.abs(x - (d + b)).max()), 1e-7)
            for arr in (x, d, b):
                self.assertEqual(arr.dtype, np.float32)

    def test_mix_rejects_silent_stem(self):
        with self.assertRaises(ValueError):
            data.mix(np.zeros(CLIP, np.float32), noise(CLIP, 0.1, 1), 0.0)


class KeyAndResampleTests(unittest.TestCase):
    def test_crop_rank_key(self):
        self.assertEqual(data.crop_rank_key("train", "12", 64000),
                         hashlib.sha256(b"362|train|12|64000").hexdigest())
        self.assertEqual(data.crop_rank_key("test", "12", None),
                         hashlib.sha256(b"362|test|12|").hexdigest())

    def test_resample_ratio(self):
        self.assertEqual(data.resample_factors(44100), (160, 441))
        self.assertEqual(data.resample_factors(16000), (1, 1))
        y = data.resample_to_16k(np.ones(44100 * 2, np.float32), 44100)
        self.assertEqual(len(y), 32000)
        self.assertEqual(y.dtype, np.float32)

    def test_valid_crop_starts(self):
        sr = 16000
        d = np.concatenate([np.zeros(CLIP, np.float32), noise(CLIP * 2, 0.01, 1)])
        b = noise(CLIP * 3, 0.01, 2)
        b[2 * CLIP:] *= 0.01  # background RMS 1e-4 in the third window
        starts = data.valid_crop_starts(d, b)
        self.assertEqual(starts, [CLIP])
        long = noise(sr * 70, 0.01, 3)
        self.assertEqual(len(data.valid_crop_starts(long, long)), 15)


def _write_previous(out):
    out.mkdir(parents=True)
    (out / "manifest.jsonl").write_bytes(b'{"id": "previous"}\n')
    (out / "train.npz").write_bytes(b"previous-train")
    return {p.name: p.read_bytes() for p in out.iterdir()}


def _snapshot(out):
    return {p.name: p.read_bytes() for p in out.iterdir()}


def _dnr_member_list(tracks_spec):
    members = []
    for split, tid, seed in tracks_spec:
        members.append((f"dnr_v2/{split}/{tid}", None))
        for k, stem in enumerate(("speech", "music", "sfx")):
            members.append((f"dnr_v2/{split}/{tid}/{stem}.wav", wav_bytes(noise(16000 * 9, 0.05, seed + k))))
        members.append((f"dnr_v2/{split}/{tid}/annots.csv", b"file,start\n"))
    return members


class TarTests(unittest.TestCase):
    def test_stream_tar_parts_filters_and_verifies(self):
        members = [("root", None), ("root/a.wav", wav_bytes(noise(1600, 0.1, 1))),
                   ("root/b.txt", b"hello"), ("root/mix.wav", wav_bytes(noise(1600, 0.1, 2)))]
        urls, md5s, opener = split_parts(make_tar_gz(members), 3)
        self.assertGreater(len(urls), 1)
        got = list(data.stream_tar_parts(urls, md5s, opener=opener,
                                         want=lambda n: not n.endswith("mix.wav")))
        self.assertEqual([n for n, _ in got], ["root/a.wav", "root/b.txt"])
        self.assertEqual(got[1][1], b"hello")

    def test_md5_mismatch(self):
        urls, md5s, opener = split_parts(make_tar_gz([("a.txt", b"x" * 5000)]), 2)
        md5s[-1] = "0" * 32
        with self.assertRaises(data.IngestError):
            list(data.stream_tar_parts(urls, md5s, opener=opener))

    def test_non_regular_member(self):
        urls, md5s, opener = split_parts(make_tar_gz([("a.txt", b"x"), ("link", ("sym", "a.txt"))]), 1)
        with self.assertRaises(data.IngestError):
            list(data.stream_tar_parts(urls, md5s, opener=opener))

    def test_duplicate_or_corrupt_tar(self):
        good = _dnr_member_list([("tr", "1", 10)])
        duplicated = good + [good[1]]
        truncated = list(good)
        truncated[2] = (truncated[2][0], truncated[2][1][:-1000])
        for members, reason in ((duplicated, "duplicate tar member"), (truncated, "truncated")):
            urls, md5s, opener = split_parts(make_tar_gz(members), 2)
            with self.assertRaisesRegex(data.IngestError, reason):
                list(data.stream_tar_parts(urls, md5s, opener=opener))
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "data"
                before = _write_previous(out)
                from speechlift import sources
                source = sources.dnr_track_source(urls, md5s, opener=opener, spool_dir=Path(tmp) / "spool")
                with self.assertRaisesRegex(data.IngestError, reason):
                    data.prepare(source, out, counts={"train": 1, "dev": 0, "test": 0},
                                 source_name="dnr-v2", challenge=None)
                self.assertEqual(_snapshot(out), before)
                self.assertEqual(sorted(os.listdir(tmp)), ["data"])


class PrepareTests(unittest.TestCase):
    def _prepare(self, out, **kw):
        data.prepare(synthetic_tracks(), out, counts=SMALL_COUNTS, source_name="synthetic",
                     challenge=None, **kw)

    def test_split_source_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            self._prepare(out)
            rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
            by_split = {}
            for row in rows:
                for field in ("id", "group", "split", "source", "source_paths", "start_samples",
                              "sha256", "licence"):
                    self.assertIn(field, row)
                by_split.setdefault(row["split"], {"id": set(), "group": set()})
                by_split[row["split"]]["id"].add(row["id"])
                by_split[row["split"]]["group"].add(row["group"])
            self.assertEqual(set(by_split), {"train", "dev", "test"})
            names = sorted(by_split)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    self.assertFalse(by_split[a]["id"] & by_split[b]["id"])
                    self.assertFalse(by_split[a]["group"] & by_split[b]["group"])
            with np.load(out / "train.npz") as z:
                self.assertEqual(sorted(z.files), ["b", "d", "groups", "ids"])
                self.assertEqual(z["d"].shape, (6, CLIP))  # 3 tracks x 2 clips
                self.assertEqual(z["d"].dtype, np.float32)
                self.assertEqual(z["ids"].dtype.kind, "U")
                self.assertEqual(len(set(z["groups"])), 3)
                self.assertLessEqual(float(np.abs(z["d"] + z["b"]).max()), 0.95)
            with np.load(out / "test.npz") as z:
                self.assertEqual(z["d"].shape, (6, CLIP))  # 2 tracks x 1 clip x 3 ratios
                self.assertEqual(z["groups"].dtype.kind, "U")
            self.assertTrue(all("syn-train-000" != r["group"] for r in rows))  # silent speech excluded
            first = (out / "manifest.jsonl").read_bytes()
            self._prepare(out)
            self.assertEqual((out / "manifest.jsonl").read_bytes(), first)  # deterministic
            row = next(r for r in rows if r["split"] == "test")
            with np.load(out / "test.npz") as z:
                i = list(z["ids"]).index(row["id"])
                digest = hashlib.sha256(z["d"][i].tobytes() + z["b"][i].tobytes()).hexdigest()
            self.assertEqual(digest, row["sha256"])

    def test_count_shortfall(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(data.IngestError, "shortfall"):
                data.prepare(synthetic_tracks(), Path(tmp) / "data",
                             counts={"train": 6, "dev": 1, "test": 1}, source_name="s", challenge=None)
            self.assertEqual(os.listdir(tmp), [])

    def test_prepare_interrupted_keeps_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            self._prepare(out)
            before = _snapshot(out)
            real = data._save_npz
            calls = []

            def failing(path, arrays):
                calls.append(path)
                if len(calls) > 2:
                    raise OSError("disk full")
                real(path, arrays)

            with mock.patch.object(data, "_save_npz", failing):
                with self.assertRaises(OSError):
                    self._prepare(out)
            self.assertEqual(len(calls), 3)
            self.assertEqual(_snapshot(out), before)
            self.assertEqual(sorted(os.listdir(tmp)), ["data"])

    def test_unequal_stem_lengths(self):
        track = synthetic_track("009", "train", 5)
        track.stems["music"] = track.stems["music"][:-160]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(data.IngestError, "009.*length"):
                data.prepare([track], Path(tmp) / "data", counts={"train": 1}, source_name="s")

    def test_stale_temp_siblings_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            (Path(tmp) / "data.tmp-999999").mkdir()
            (Path(tmp) / "data.tmp-999999" / "train.npz").write_bytes(b"partial")
            (Path(tmp) / "data.old-999998").mkdir()
            (Path(tmp) / "other.tmp-1").mkdir()
            data.write_packs_atomic(out, {}, [])
            self.assertEqual(sorted(os.listdir(tmp)), ["data", "other.tmp-1"])

    def test_write_packs_atomic_replaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data"
            _write_previous(out)
            packs = {"dev": {"d": np.zeros((1, 4), np.float32), "b": np.zeros((1, 4), np.float32),
                             "ids": np.array(["a"]), "groups": np.array(["g"])}}
            data.write_packs_atomic(out, packs, [{"id": "a"}])
            self.assertEqual(sorted(os.listdir(out)), ["dev.npz", "manifest.jsonl"])
            self.assertEqual(sorted(os.listdir(tmp)), ["data"])


def _backgrounds(n):
    return [{"group": f"bg-{i:03d}", "b": noise(CLIP, 0.05, 500 + i), "paths": [f"bg/{i}"],
             "licence": "synthetic"} for i in range(n)]


def _utterances(prefix, speakers, per_speaker, scale, short_for=()):
    out = []
    for s in range(speakers):
        for u in range(per_speaker):
            n = 16000 * 3 if (s in short_for and u > 0) else 16000 * 5
            out.append((f"{prefix}{s}", f"{prefix}{s}-{u}", noise(n, scale, hash((prefix, s, u)) % 9999),
                        {"path": f"{prefix}/{s}/{u}", "licence": "synthetic"}))
    return out


def _singing(singers):
    return [(f"female{i}", f"FULL/female{i}/excerpts/x{j}.wav", noise(16000 * 9, 0.1, 900 + 10 * i + j),
             {"licence": "synthetic"}) for i in range(singers) for j in range(2)]


class ChallengeTests(unittest.TestCase):
    def _build(self, languages, singers=3, **kw):
        params = dict(n_speakers=3, crops_per_speaker=2, min_speakers=2, n_singers=2, crops_per_singer=2)
        params.update(kw)
        return data.build_challenge(_backgrounds(20), languages=languages, singing=_singing(singers), **params)

    def test_language_and_singing_rows(self):
        langs = {"english": _utterances("en", 4, 3, 0.05), "german": _utterances("de", 4, 3, 0.2),
                 "spanish": _utterances("es", 4, 3, 0.1)}
        pack, rows, notes = self._build(langs)
        self.assertEqual(sorted(pack), ["b", "condition", "d", "groups", "ids", "v"])
        cond = list(pack["condition"])
        for c in ("english", "german", "spanish"):
            self.assertEqual(cond.count(c), 6)
        self.assertEqual(cond.count("background only"), 4)
        self.assertEqual(cond.count("singing"), 4)
        x = pack["d"] + pack["b"]
        self.assertLessEqual(float(np.abs(x).max()), 0.95)
        lang = np.isin(pack["condition"], ["english", "german", "spanish"])
        self.assertEqual(float(np.abs(pack["v"][lang]).max()), 0.0)
        # matched mean dialogue RMS across languages
        means = [np.mean(np.sqrt(np.mean(pack["d"][pack["condition"] == c].astype(np.float64) ** 2, axis=1)))
                 for c in ("english", "german", "spanish")]
        self.assertLess(max(means) / min(means) - 1, 1e-3)
        # same backgrounds (ranks 1..6) in each language, distinct within a language
        bgs = {c: [r["background_group"] for r in rows if r["condition"] == c] for c in ("english", "german")}
        self.assertEqual(bgs["english"], bgs["german"])
        self.assertEqual(len(set(bgs["english"])), 6)
        sing_bgs = {r["background_group"] for r in rows if r["condition"] == "singing"}
        self.assertFalse(sing_bgs & set(bgs["english"]))
        ranked = sorted((g["group"] for g in _backgrounds(20)), key=lambda g: data.crop_rank_key("test", g, None))
        self.assertEqual(sorted(set(bgs["english"])), sorted(ranked[:6]))
        self.assertEqual(sorted(sing_bgs), sorted(ranked[6:10]))
        # singing rows: no dialogue, 0 dB singer/background, same peak factor for the pair
        sing = pack["condition"] == "singing"
        only = pack["condition"] == "background only"
        self.assertEqual(float(np.abs(pack["d"][sing | only]).max()), 0.0)
        for i, j in zip(np.flatnonzero(only), np.flatnonzero(sing)):
            bg = pack["b"][j] - pack["v"][j]
            np.testing.assert_allclose(bg, pack["b"][i], atol=1e-6)
            ratio = 10 * np.log10(np.mean(pack["v"][j].astype(np.float64) ** 2) / np.mean(bg.astype(np.float64) ** 2))
            self.assertLess(abs(ratio), 1e-3)
        self.assertEqual(len(rows), len(pack["ids"]))
        self.assertEqual(notes, [])

    def test_language_reduction(self):
        langs = {"english": _utterances("en", 4, 3, 0.05),
                 "german": _utterances("de", 4, 3, 0.2, short_for=(0, 1)),  # only 2 usable speakers
                 "spanish": _utterances("es", 4, 3, 0.1)}
        pack, rows, notes = self._build(langs)
        cond = list(pack["condition"])
        self.assertEqual(cond.count("english"), 4)
        self.assertEqual(cond.count("german"), 4)
        self.assertTrue(any("german" in n for n in notes))
        langs["german"] = _utterances("de", 4, 3, 0.2, short_for=(0, 1, 2))
        with self.assertRaisesRegex(data.IngestError, "german"):
            self._build(langs)

    def test_singer_shortfall(self):
        langs = {c: _utterances(c[:2], 4, 3, 0.1) for c in ("english", "german", "spanish")}
        with self.assertRaisesRegex(data.IngestError, "singer"):
            self._build(langs, singers=1)


class StftTests(unittest.TestCase):
    def test_window_overlap_adds_to_one(self):
        w2 = dsp.WINDOW.astype(np.float64) ** 2
        self.assertEqual(dsp.WINDOW.shape, (320,))
        self.assertLess(np.abs(w2[:160] + w2[160:] - 1.0).max(), 1e-7)

    def test_stft_roundtrip(self):
        for n in (1, 159, 160, 161, 32001):
            x = noise(n, 0.3, n)
            X = dsp.stft(x)
            self.assertEqual(X.dtype, np.complex64)
            self.assertEqual(X.shape, (161, -(-n // 160) + 1))
            y = dsp.istft(X, n)
            self.assertEqual(y.dtype, np.float32)
            self.assertEqual(y.shape, (n,))
            self.assertLess(float(np.abs(y - x).max()), 2e-6)

    def test_frame_convention(self):
        x = np.zeros(480, np.float32)
        x[0] = 1.0
        X = dsp.stft(x)
        # frame 0 starts at -160: sample 0 sits at frame offset 160
        expected = np.fft.rfft(np.eye(320)[160] * dsp.WINDOW)
        np.testing.assert_allclose(X[:, 0], expected, atol=1e-6)
        expected1 = np.fft.rfft(np.eye(320)[0] * dsp.WINDOW)
        np.testing.assert_allclose(X[:, 1], expected1, atol=1e-6)


class MetricTests(unittest.TestCase):
    def test_si_sdr_silence(self):
        r = noise(CLIP, 0.1, 1)
        self.assertIsNone(metrics.si_sdr(np.zeros(CLIP, np.float32), r))
        self.assertIsNone(metrics.si_sdr(np.full(CLIP, 0.5, np.float32), r))  # constant: zero after centering
        self.assertEqual(metrics.si_sdr(r, r), 60.0)
        self.assertEqual(metrics.si_sdr(r, -r), 60.0)
        self.assertIsNone(metrics.sdr(np.zeros(CLIP, np.float32), r))
        self.assertEqual(metrics.sdr(r, r), 60.0)

    def test_metric_values(self):
        r = noise(CLIP, 0.1, 1)
        n = noise(CLIP, 0.1, 2)
        n -= n.mean()
        n -= (n @ (r - r.mean())) / ((r - r.mean()) @ (r - r.mean())) * (r - r.mean())
        si = metrics.si_sdr(r, r + n)
        rc = r - r.mean()
        expected = 10 * np.log10((rc @ rc + 1e-12) / (n.astype(np.float64) @ n + 1e-12))
        self.assertAlmostEqual(si, expected, places=3)
        self.assertAlmostEqual(metrics.sdr(r, 2 * r), 10 * np.log10((r @ r + 1e-12) / (r @ r + 1e-12)), places=4)
        self.assertEqual(metrics.sdr(r, r + 1e6 * n), -60.0)
        self.assertEqual(metrics.si_sdr(r, 1e6 * n), -60.0)

    def test_singing_leakage_without_dialogue(self):
        # failure mode 2: silent dialogue crop is excluded from SI-SDR, leakage is still recorded
        v = noise(CLIP, 0.1, 3)
        bg = noise(CLIP, 0.1, 4)
        d_hat = 0.5 * v + 0.01 * bg
        self.assertIsNone(metrics.si_sdr(np.zeros(CLIP, np.float32), d_hat))
        leak = metrics.projected_leakage_db(d_hat, v)
        self.assertIsNotNone(leak)
        self.assertAlmostEqual(leak, 10 * np.log10(0.25), delta=0.05)
        ratio = metrics.output_ratio_db(d_hat, bg + v)
        self.assertLess(ratio, 0.0)
        self.assertIsNone(metrics.projected_leakage_db(d_hat, np.zeros(CLIP, np.float32)))


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_paired(self):
        a = {f"g{k}": [float(k), 2.0 * k] for k in range(12)}
        self.assertEqual(metrics.bootstrap_paired(a, a), (0.0, 0.0, 0.0))  # paired delta and CI both 0
        shifted = {g: [v - 1.5 for v in vals] for g, vals in a.items()}
        for got in metrics.bootstrap_paired(a, shifted):  # a constant paired gain has no spread
            self.assertAlmostEqual(got, 1.5, places=12)

    def test_bootstrap_resamples_groups_with_pcg64_363(self):
        a = {"b": [1.0, 2.0, 6.0], "a": [4.0], "c": [-3.0, 0.5]}
        zero = {g: [0.0] * len(v) for g, v in a.items()}
        mean, lo, hi = metrics.bootstrap_paired(a, zero)
        rng = np.random.Generator(np.random.PCG64(363))
        groups = [a[g] for g in sorted(a)]
        stats = [np.mean(np.concatenate([groups[i] for i in draw])) for draw in rng.integers(0, 3, size=(2000, 3))]
        self.assertAlmostEqual(mean, 10.5 / 6, places=12)  # every clip weighs the same
        self.assertAlmostEqual(lo, np.percentile(stats, 2.5), places=12)
        self.assertAlmostEqual(hi, np.percentile(stats, 97.5), places=12)
        self.assertEqual(metrics.bootstrap_mean(a), (mean, lo, hi))
        self.assertEqual(metrics.bootstrap_paired(dict(reversed(a.items())), zero), (mean, lo, hi))

    def test_bootstrap_rejects_unpaired_scores(self):
        with self.assertRaises(ValueError):
            metrics.bootstrap_paired({"a": [1.0]}, {"b": [1.0]})
        with self.assertRaises(ValueError):
            metrics.bootstrap_paired({"a": [1.0, 2.0]}, {"a": [1.0]})
        with self.assertRaises(ValueError):
            metrics.bootstrap_paired({}, {})


if __name__ == "__main__":
    unittest.main()
