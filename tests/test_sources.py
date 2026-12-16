"""Source adapters (spec T3 bullets 2, 4 and 5) on synthetic bytes only."""

import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from speechlift import data, sources

CLIP = 64000


def noise(n, scale, seed):
    return (np.random.default_rng(seed).standard_normal(n) * scale).astype(np.float32)


def wav_bytes(x, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


class DecodeTests(unittest.TestCase):
    def test_decode_downmix_and_errors(self):
        stereo = np.stack([noise(1000, 0.1, 1), noise(1000, 0.1, 2)], axis=1)
        x, sr = sources.decode_audio("a.wav", wav_bytes(stereo, 44100))
        self.assertEqual(sr, 44100)
        np.testing.assert_allclose(x, stereo.mean(axis=1), atol=1e-7)
        with self.assertRaises(data.IngestError):
            sources.decode_audio("bad.wav", b"RIFF0000WAVEjunk")
        bad = noise(1000, 0.1, 3)
        bad[5] = np.nan
        with self.assertRaises(data.IngestError):
            sources.decode_audio("nan.wav", wav_bytes(bad))


class DnrGroupingTests(unittest.TestCase):
    def test_parse_member(self):
        self.assertEqual(sources.parse_dnr_member("dnr_v2/tr/1002/speech.wav"), ("tr", "1002", "speech.wav"))
        self.assertEqual(sources.parse_dnr_member("./dnr_v2/tt/7/annots.csv"), ("tt", "7", "annots.csv"))
        self.assertIsNone(sources.parse_dnr_member("dnr_v2/tr/1002/mix.wav"))
        self.assertIsNone(sources.parse_dnr_member("dnr_v2/README"))

    def _grouper(self, tmp, cap=10**9, want=None):
        return sources.StemGrouper(spool_dir=Path(tmp) / "spool", cap_bytes=cap, mem_tracks=1, want=want)

    def test_contiguous_and_interleaved(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = self._grouper(tmp)
            done = []
            for tid in ("1", "2"):
                for f in ("speech.wav", "music.wav", "sfx.wav", "annots.csv"):
                    done += g.add(("tr", tid), f, f"{tid}{f}".encode())
            self.assertEqual([k for k, _ in done], [("tr", "1"), ("tr", "2")])
            self.assertEqual(g.spooled_peak, 0)
            # interleaved: three tracks open at once forces spooling of the oldest
            done = []
            for f in ("speech.wav", "music.wav", "sfx.wav", "annots.csv"):
                for tid in ("3", "4", "5"):
                    done += g.add(("cv", tid), f, f"{tid}{f}".encode())
            done += g.finish()
            self.assertEqual(sorted(k for k, _ in done), [("cv", "3"), ("cv", "4"), ("cv", "5")])
            self.assertEqual(dict(done)[("cv", "3")]["music.wav"], b"3music.wav")
            self.assertGreater(g.spooled_peak, 0)
            self.assertFalse((Path(tmp) / "spool").exists())

    def test_spool_cap_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = self._grouper(tmp, cap=20)
            with self.assertRaises(sources.SpoolCapExceeded):
                for f in ("speech.wav", "music.wav"):
                    for tid in ("3", "4", "5"):
                        g.add(("cv", tid), f, b"x" * 15)
            g.close()
            g = self._grouper(tmp)
            g.add(("tr", "1"), "speech.wav", b"a")
            with self.assertRaises(data.IngestError):
                g.add(("tr", "1"), "speech.wav", b"b")
            g = self._grouper(tmp)
            g.add(("tr", "1"), "speech.wav", b"a")
            with self.assertRaisesRegex(data.IngestError, "missing"):
                g.finish()

    def test_unwanted_tracks_not_buffered(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = self._grouper(tmp, want=lambda split, tid: tid != "2")
            done = []
            for tid in ("1", "2"):
                for f in ("speech.wav", "music.wav", "sfx.wav", "annots.csv"):
                    done += g.add(("tr", tid), f, b"x")
            done += g.finish()
            self.assertEqual([k for k, _ in done], [("tr", "1")])

    def test_dnr_source_yields_tracks(self):
        import gzip
        import hashlib
        import tarfile
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as tf:
            for tid in ("1", "2"):
                for k, stem in enumerate(("speech", "music", "sfx", "mix")):
                    payload = wav_bytes(noise(44100, 0.1, k), 44100)
                    info = tarfile.TarInfo(f"dnr_v2/tt/{tid}/{stem}.wav")
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
                payload = b"file,start\na.flac,0\n"
                info = tarfile.TarInfo(f"dnr_v2/tt/{tid}/annots.csv")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
        blob = gzip.compress(raw.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            source = sources.dnr_track_source(["mem://0"], [hashlib.md5(blob).hexdigest()],
                                              opener=lambda url: io.BytesIO(blob), spool_dir=Path(tmp) / "s")
            tracks = list(source(lambda split, tid: True))
            self.assertEqual([(t.split, t.id) for t in tracks], [("test", "1"), ("test", "2")])
            stems = tracks[0].load()
            self.assertEqual(sorted(stems), ["music", "sfx", "speech"])
            self.assertEqual(tracks[0].sr, 44100)
            self.assertEqual(tracks[0].provenance["group"], "dnr-tt-1")
            self.assertEqual(tracks[0].provenance["annotations"], [{"file": "a.flac", "start": "0"}])


    def test_dnr_archive_to_packs(self):
        import gzip
        import hashlib
        import json
        import tarfile
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as tf:
            for split, tid in (("tr", "1"), ("tr", "2"), ("cv", "1"), ("tt", "1"), ("tt", "2"), ("tt", "3")):
                for k, stem in enumerate(("speech", "music", "sfx")):
                    payload = wav_bytes(noise(44100 * 9, 0.05, k + int(tid)), 44100)
                    info = tarfile.TarInfo(f"dnr_v2/{split}/{tid}/{stem}.wav")
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
        blob = gzip.compress(raw.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            source = sources.dnr_track_source(["mem://0"], [hashlib.md5(blob).hexdigest()],
                                              opener=lambda url: io.BytesIO(blob), spool_dir=Path(tmp) / "s")
            out = Path(tmp) / "data"
            report = data.prepare(source, out, counts={"train": 2, "dev": 1, "test": 2}, source_name="dnr-v2")
            self.assertEqual(report["rows"], {"train": 4, "dev": 3, "test": 6})
            rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
            best = sorted(("1", "2", "3"), key=lambda t: data.crop_rank_key("test", t, None))[:2]
            self.assertEqual({r["group"] for r in rows if r["split"] == "test"}, {f"dnr-tt-{t}" for t in best})
            self.assertEqual({r["group"] for r in rows if r["split"] == "dev"}, {"dnr-cv-1"})
            self.assertTrue(all(r["licence"] == "CC BY 4.0" for r in rows))
            self.assertEqual(sorted(os.listdir(tmp)), ["data"])


class TransportTests(unittest.TestCase):
    def test_throughput_projection(self):
        now = [0.0]
        mon = sources.ThroughputMonitor(total_bytes=100 * 2**30, budget_s=8 * 3600, check_at=2 * 2**30,
                                        clock=lambda: now[0], log=lambda *a: None)
        now[0] = 100.0
        mon.update(2**30)  # before the check point nothing happens
        now[0] = 1000.0
        with self.assertRaises(sources.ThroughputAbort):
            mon.update(2**30)  # 2 GiB in 1000 s -> 100 GiB in 50000 s > 8 h
        now[0] = 0.0
        ok = sources.ThroughputMonitor(total_bytes=100 * 2**30, budget_s=8 * 3600, check_at=2 * 2**30,
                                       clock=lambda: now[0], log=lambda *a: None)
        now[0] = 500.0
        ok.update(2 * 2**30)  # projects 25000 s < 28800 s

    def test_mirror_retry_once_in_same_budget(self):
        calls = []
        now = [0.0]

        def attempt(base, budget_s):
            calls.append((base, budget_s))
            now[0] += 1000
            if base == "primary":
                raise sources.TransportError("slow")
            return "ok"

        self.assertEqual(sources.with_mirror_retry(attempt, ["primary", "mirror"], 8 * 3600,
                                                   clock=lambda: now[0]), "ok")
        self.assertEqual(calls, [("primary", 8 * 3600), ("mirror", 8 * 3600 - 1000)])

        def broken(base, budget_s):
            raise data.IngestError("duplicate member")

        with self.assertRaises(data.IngestError):
            sources.with_mirror_retry(broken, ["primary", "mirror"], 100, clock=lambda: 0.0)

        def always(base, budget_s):
            raise sources.TransportError("down")

        with self.assertRaises(sources.TransportError):
            sources.with_mirror_retry(always, ["primary", "mirror"], 100, clock=lambda: 0.0)

    def test_hashed_download(self):
        import hashlib
        payload = b"abc" * 1000
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "f.zip"
            sources.download("mem://f", dest, "sha1", hashlib.sha1(payload).hexdigest(),
                             opener=lambda url: io.BytesIO(payload))
            self.assertEqual(dest.read_bytes(), payload)
            with self.assertRaises(data.IngestError):
                sources.download("mem://f", Path(tmp) / "g.zip", "md5", "0" * 32,
                                 opener=lambda url: io.BytesIO(payload))
            self.assertFalse((Path(tmp) / "g.zip").exists())


TRACKS_CSV = """\
,album,artist,set,set,track,track
,title,id,split,subset,license,title
track_id,,,,,,
2,A,10,training,small,Attribution-NonCommercial-ShareAlike 3.0 International,"multi
line"
3,A,10,test,small,Attribution 3.0 International,x
5,B,11,training,small,Attribution 4.0 International,y
6,B,11,validation,small,CC0 1.0 Universal,z
7,C,12,training,medium,Attribution 4.0 International,w
8,C,13,training,small,Attribution,v
9,D,14,training,small,Creative Commons Attribution-NoDerivatives 4.0,u
10,D,15,validation,small,Attribution-ShareAlike 4.0 International,t
11,E,16,training,small,Creative Commons Attribution 3.0 United States,s
"""


class FmaTests(unittest.TestCase):
    def test_tracks_csv_and_licence(self):
        rows = sources.parse_fma_tracks(TRACKS_CSV)
        self.assertEqual(rows[0]["track_id"], "2")
        self.assertEqual(rows[0][("track", "license")], "Attribution-NonCommercial-ShareAlike 3.0 International")
        self.assertEqual(rows[0][("track", "title")], "multi\nline")
        ok = {r["track_id"] for r in rows if sources.fma_licence_ok(r[("track", "license")])}
        self.assertEqual(ok, {"3", "5", "6", "7", "11"})
        self.assertFalse(sources.fma_licence_ok("Attribution"))  # no explicit version
        self.assertFalse(sources.fma_licence_ok(""))

    def test_eligible_split_and_artist_overlap(self):
        chosen = sources.fma_eligible(sources.parse_fma_tracks(TRACKS_CSV))
        # artist 11 appears in validation and training -> assigned to dev only
        self.assertEqual(chosen, {"3": ("test", "10"), "6": ("dev", "11"), "11": ("train", "16")})

    def test_audio_path(self):
        self.assertEqual(sources.fma_member("2"), "fma_small/000/000002.mp3")
        self.assertEqual(sources.fma_member("140316"), "fma_small/140/140316.mp3")


ESC_CSV = """\
filename,fold,target,category,esc10,src_file,take
1-100032-A-0.wav,1,0,dog,True,100032,A
1-100038-A-14.wav,1,14,chirping_birds,False,100038,A
4-1111-A-0.wav,4,0,dog,True,1111,A
4-1111-B-0.wav,4,0,dog,True,1111,B
5-2222-A-0.wav,5,0,dog,True,2222,A
3-3333-A-0.wav,3,0,dog,True,3333,A
"""

ESC_LICENSE = """\
## Licensing/attribution details for individual clips:

101 - Dog:
- [1-100032-A.ogg]: clip derived from rose_bark.wav (http://www.freesound.org/people/nfrae/sounds/100032/) by nfrae [CC0]
- [4-1111-A.ogg]: clip derived from x.wav (http://www.freesound.org/x) by someone [CC-BY]
- [4-1111-B.ogg]: clip derived from x.wav (http://www.freesound.org/x) by someone [CC-BY]
- [5-2222-A.ogg]: clip derived from y.wav (http://www.freesound.org/y) by other [CC-BY-NC]
"""


class EscTests(unittest.TestCase):
    def test_credits_and_split(self):
        credits = sources.parse_esc_credits(ESC_LICENSE)
        self.assertEqual(credits["1-100032-A"]["licence"], "CC0")
        self.assertIn("nfrae", credits["1-100032-A"]["credit"])
        clips = sources.esc_eligible(ESC_CSV, credits)
        self.assertEqual({c["filename"]: c["split"] for c in clips},
                         {"1-100032-A-0.wav": "train", "4-1111-A-0.wav": "dev", "4-1111-B-0.wav": "dev"})
        self.assertEqual({c["group"] for c in clips}, {"esc-100032", "esc-1111"})

    def test_src_file_across_splits_fails(self):
        bad = ESC_CSV + "5-1111-C-0.wav,5,0,dog,True,1111,C\n"
        credits = sources.parse_esc_credits(ESC_LICENSE + "- [5-1111-C.ogg]: clip by z [CC0]\n")
        with self.assertRaises(data.IngestError):
            sources.esc_eligible(bad, credits)


class VocalSetTests(unittest.TestCase):
    def test_singer_members(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name in ("FULL/male2/excerpts/straight/m2_caro_straight.wav",
                         "FULL/female1/excerpts/vibrato/f1_dona_vibrato.wav",
                         "FULL/female1/arpeggios/belt/f1_arpeggios_belt_a.wav",
                         "FULL/female1/excerpts/", "__MACOSX/FULL/female1/excerpts/._x.wav"):
                zf.writestr(name, b"" if name.endswith("/") else b"x")
        with zipfile.ZipFile(buf) as zf:
            got = sources.vocalset_members(zf)
        self.assertEqual(got, [("female1", "FULL/female1/excerpts/vibrato/f1_dona_vibrato.wav"),
                               ("male2", "FULL/male2/excerpts/straight/m2_caro_straight.wav")])
        self.assertIsNone(sources.singer_from_path("FULL/excerpts/x.wav"))


class StemMixTests(unittest.TestCase):
    def test_tracks_from_components(self):
        music = [{"id": f"{i}", "group": f"fma-{i}", "audio": noise(16000 * 30, 0.1, i), "sr": 16000,
                  "artist": f"a{i}", "licence": "CC BY 4.0", "path": f"m/{i}"} for i in range(3)]
        utts = [{"id": f"u{i}", "audio": noise(16000 * 5, 0.05, 50 + i), "path": f"ls/u{i}",
                 "speaker": "s"} for i in range(12)]
        fx = [{"id": f"e{i}", "audio": noise(16000 * 5, 0.3 * (i + 1), 80 + i), "group": f"esc-{i}",
               "path": f"esc/{i}", "licence": "CC0", "credit": "c"} for i in range(3)]
        tracks = sources.stem_mix_tracks("test", music, utts, fx, n_tracks=2)
        self.assertEqual(len(tracks), 2)
        ranked = sorted(music, key=lambda m: data.crop_rank_key("test", m["id"], None))
        self.assertEqual([t.id for t in tracks], [m["id"] for m in ranked[:2]])
        st = tracks[0].load()
        self.assertEqual(len(st["speech"]), 4 * CLIP)
        used = [p["speech"] for p in tracks[0].provenance["crops"].values()]
        self.assertEqual(len(set(used)), 4)
        for j in range(4):
            m = st["music"][j * CLIP:(j + 1) * CLIP]
            e = st["sfx"][j * CLIP:(j + 1) * CLIP]
            self.assertAlmostEqual(float(np.sqrt(np.mean(e.astype(np.float64) ** 2))),
                                   float(np.sqrt(np.mean(m.astype(np.float64) ** 2))), places=5)
            np.testing.assert_array_equal(m, st["music"][:CLIP])  # the same music crop
        fx_ids = [p["sfx"] for t in tracks for p in t.provenance["crops"].values()]
        self.assertEqual(len(fx_ids), 8)
        self.assertEqual(fx_ids[:3], fx_ids[3:6])  # effects cycle within the split
        with self.assertRaisesRegex(data.IngestError, "shortfall"):
            sources.stem_mix_tracks("test", music, utts[:7], fx, n_tracks=2)


if __name__ == "__main__":
    unittest.main()


class RobustnessTests(unittest.TestCase):
    """Review fixes before the real Kaggle run."""

    def test_html_error_page_is_transport_error(self):
        page = b"<html><body>503 Service Unavailable</body></html>" * 20
        with self.assertRaises(sources.TransportError):
            list(data.stream_tar_parts(["mem://0"], [None], opener=lambda url: io.BytesIO(page)))

    def test_corrupt_gzip_in_unverified_part_is_transport_error(self):
        import gzip
        import hashlib
        blob = gzip.compress(b"\0" * 4096 + b"x" * 100000)
        good, bad = blob[:200], b"garbage" * 1_000_000  # second part: an error page served with HTTP 200
        store = {"mem://0": good, "mem://1": bad}
        md5s = [hashlib.md5(good).hexdigest(), hashlib.md5(blob[200:]).hexdigest()]
        with self.assertRaises(sources.TransportError):
            list(data.stream_tar_parts(list(store), md5s, opener=lambda url: io.BytesIO(store[url])))

    def test_grouper_releases_without_optional_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = sources.StemGrouper(spool_dir=Path(tmp) / "spool", mem_tracks=1)
            done = []
            for tid in ("1", "2", "3", "4"):
                for f in ("speech.wav", "music.wav", "sfx.wav"):
                    done += g.add(("tr", tid), f, b"x" * 10)
            self.assertEqual([k for k, _ in done], [("tr", "1"), ("tr", "2"), ("tr", "3")])
            done += g.finish()
            self.assertEqual([k for k, _ in done][-1], ("tr", "4"))
            self.assertEqual(g.spooled_peak, 0)
            # late annots.csv for a released track is ignored; a late stem is a duplicate
            g = sources.StemGrouper(spool_dir=Path(tmp) / "spool", mem_tracks=1)
            for f in ("speech.wav", "music.wav", "sfx.wav"):
                g.add(("tr", "1"), f, b"x")
            self.assertEqual(len(g.add(("tr", "2"), "speech.wav", b"x")), 1)
            self.assertEqual(g.add(("tr", "1"), "annots.csv", b"a"), [])
            with self.assertRaises(data.IngestError):
                g.add(("tr", "1"), "music.wav", b"x")

    def test_zip_member_errors_become_ingest_errors(self):
        buf = io.BytesIO()
        payload = wav_bytes(noise(16000, 0.1, 1))
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("fma_small/000/000002.mp3", payload)
        raw = bytearray(buf.getvalue())
        i = raw.find(payload[100:120])
        raw[i:i + 20] = b"\xff" * 20  # corrupt the stored data: CRC check fails on read
        with zipfile.ZipFile(io.BytesIO(bytes(raw))) as zf:
            with self.assertRaises(data.IngestError):
                sources.zip_member_16k(zf, "fma_small/000/000002.mp3")
            with self.assertRaises(data.IngestError):
                sources.zip_member_16k(zf, "missing.mp3")
            music = [{"id": "2", "group": "fma-2", "path": "p", "licence": "CC0",
                      "audio": lambda: sources.zip_member_16k(zf, "fma_small/000/000002.mp3")},
                     {"id": "3", "group": "fma-3", "path": "q", "licence": "CC0",
                      "audio": noise(16000 * 30, 0.1, 3)}]
            utts = [{"id": f"u{i}", "audio": noise(CLIP, 0.05, i), "path": "u"} for i in range(4)]
            fx = [{"id": "e", "audio": noise(CLIP, 0.1, 9), "path": "e", "licence": "CC0"}]
            tracks = sources.stem_mix_tracks("train", music, utts, fx, n_tracks=1)
            self.assertEqual([t.id for t in tracks], ["3"])
