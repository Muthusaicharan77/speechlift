"""Held-out evaluation (spec T11): row joins, per-clip scoring, the Torch and report CLIs.

Everything runs on small synthetic packs and the untrained width-12 fixture graph; the timing numbers
in the sweep.json built here are made up for the test and never leave its temporary folder.
"""

import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from speechlift import data, evaluate, metrics, search, stream
from tests.test_search import FIXTURE, fixture_entry, make_dev

try:
    import onnx
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

F, Q = (False,) * 5, (True,) * 5


def noise(rng, rms):
    x = rng.standard_normal(data.CLIP)
    return (x * rms / np.sqrt(np.mean(x * x))).astype(np.float32)


def make_challenge(path: Path) -> None:
    """2 speaker triples x 2 crops and 5 singers x 1 crop, built by the real pack builder."""
    rng = np.random.default_rng(5)
    speakers = {c: [(f"{c}-s{s}", [(str(j), f"{c}-{s}-{j}", (noise(rng, 0.05), {})) for j in range(2)])
                    for s in range(2)] for c in evaluate.LANGUAGES}
    singers = [(f"female{s}", [("0", f"x{s}", (noise(rng, 0.05), {"path": f"x{s}.wav", "start": 0}))])
               for s in range(5)]
    backgrounds = [{"group": f"bg{k}", "b": noise(rng, 0.04), "paths": [], "licence": ""} for k in range(9)]
    pack, _rows, _notes = data.build_challenge(
        backgrounds, collected={"crops_per_speaker": 2, "crops_per_singer": 1, "speakers": speakers,
                                "singers": singers, "sources": {}},
        n_speakers=2, min_speakers=2, n_singers=5)
    np.savez(path, **pack)


def make_data(folder: Path) -> Path:
    folder.mkdir(parents=True)
    make_dev(folder / "dev.npz", 2, seed=1)
    make_dev(folder / "test.npz", 3, seed=2)
    with np.load(folder / "test.npz") as z:
        pack = {k: z[k] for k in z.files}
    pack["d"][:3, data.SR:2 * data.SR] = 0.0  # the first track's second window has no dialogue, at every DBR
    np.savez(folder / "test.npz", **pack)
    make_challenge(folder / "challenge.npz")
    (folder / "manifest.jsonl").write_text('{"id": "synthetic"}\n')
    (folder / "report.json").write_text(json.dumps({"source": "synthetic", "notes": ["made-up data"]}))
    return folder


def result(tag, model, width, graph, flags, si, rtf, **extra):
    return {"tag": tag, "model": model, "width": width, "file": str(graph), "graph_sha256": search.sha256(graph),
            "units": {u: "int8" if q else "fp32" for u, q in zip(search.UNITS, flags)}, "full_int8": all(flags),
            "all_fp32": not any(flags), "executes": True, "error": None, "si_sdri": si, "n": 6, "excluded": 0,
            "rtf": rtf, "rtfs": [rtf] * 3, "p50": 1.0, "p95": 2.0, "p99": 3.0, "bytes": Path(graph).stat().st_size,
            "peak_rss": 5 << 20, "rt_pass": True, "conditions_ok": True, "governor": "ondemand",
            "conv_kernels": {}, "conv_kernel_types": ["QLinearConv"] if any(flags) else ["FusedConv"], **extra}


def make_frozen(root: Path, data_dir: Path, *, qat=False) -> Path:
    """artifacts/search with causal24 FP32, causal12 FP32 and causal12 full PTQ, then a real freeze."""
    s = root / "search"
    s.mkdir()
    g12, g24, q12 = s / "causal12.onnx", s / "causal24.onnx", s / "causal12-s8s8.onnx"
    shutil.copyfile(FIXTURE, g12)
    model = onnx.load(str(FIXTURE))
    model.doc_string = "stands in for causal24"  # same network, another hash
    onnx.save(model, str(g24))
    dev = search.load_dev(data_dir / "dev.npz")
    cal = search.CalibrationData(FIXTURE, search.calibration_clips(dev, n_groups=2), hops=10)
    entry = fixture_entry()
    search.quantize_width(entry, cal, True, search.nodes_for(entry, search.ROLES), q12)
    models = s / "models.json"
    models.write_text("{}")
    widths = {"causal12": {"entry": {"path": str(g12)}, "s8s8": {"file": str(q12)}},
              "causal24": {"entry": {"path": str(g24)}}}
    (s / "ptq.json").write_text(json.dumps({"widths": widths, "models_json": {"path": str(models)},
                                            "dev": {"path": "dev.npz", "sha256": dev["sha256"]}}))
    results = [result("causal24-fffff", "causal24", 24, g24, F, 8.0, 0.4),
               result("causal12-fffff", "causal12", 12, g12, F, 7.0, 0.2),
               result("causal12-88888", "causal12", 12, q12, Q, 8.1, 0.1),
               result("causal36-fffff", "causal36", 36, g24, F, None, None, executes=False,
                      error=f"Fail: Load model from {g24} failed: node '/blocks.0/conv/Conv'")]
    (s / "sweep.json").write_text(json.dumps(
        {"results": {r["tag"]: r for r in results}, "pareto": ["causal12-88888"],
         "protocol": {"bench": {"seconds": 30.0, "reps": 3, "warmup_hops": 100, "core": 3}},
         "sampler": search.SAMPLER, "directions": list(search.DIRECTIONS)}))
    qat_dir = None
    if qat:
        qat_dir = root / "qat"
        qat_dir.mkdir()
        m = onnx.load(str(q12))
        m.doc_string = "stands in for QAT"
        onnx.save(m, str(qat_dir / "q.onnx"))
        r = result("causal12-qat", "causal12-qat", 12, qat_dir / "q.onnx", Q, 7.5, 0.1, qat=True)
        del r["units"]
        (qat_dir / "measured.json").write_text(json.dumps({"results": [r]}))
    search.freeze(s, qat_dir, root / "frozen.json", "no QAT run yet", log=lambda *a, **k: None)
    return root / "frozen.json"


def table(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def quiet_main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = evaluate.main([str(a) for a in argv])
    return code, out.getvalue() + err.getvalue()


class JoinTest(unittest.TestCase):
    def test_report_row_join(self):
        left = [{"id": "a", "dbr": "+6", "x": 1}, {"id": "a", "dbr": "+0", "x": 2}]
        right = [{"id": "a", "dbr": "+0", "y": 4, "x": 5}, {"id": "a", "dbr": "+6", "y": 3, "x": 6}]
        self.assertEqual(evaluate.join_rows(left, right),
                         [{"id": "a", "dbr": "+6", "x_left": 1, "x_right": 6, "y": 3},
                          {"id": "a", "dbr": "+0", "x_left": 2, "x_right": 5, "y": 4}])
        with self.assertRaises(KeyError):
            evaluate.join_rows(left, right[:1])
        with self.assertRaises(KeyError):
            evaluate.join_rows(left[:1], right)
        with self.assertRaises(KeyError):  # same ID at another ratio is another row
            evaluate.join_rows(left[:1], right[:1])
        with self.assertRaises(ValueError):
            evaluate.join_rows(left + left[:1], right)


class ScoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.data = make_data(Path(cls._tmp.name) / "data")
        cls.test = evaluate.load_pack(cls.data, "test")
        cls.challenge = evaluate.load_pack(cls.data, "challenge")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_input_and_oracle_rows(self):
        d, b = self.test["d"][0], self.test["b"][0]
        x = d + b
        row = evaluate.score_row(self.test, 0, evaluate.unprocessed)
        self.assertEqual((row["id"], row["dbr"], row["group"]), ("cv00:0:dbr+6", "+6", "cv00"))
        self.assertEqual(row["si_sdri"], 0.0)
        self.assertAlmostEqual(row["bg_sdr"], metrics.sdr(b, x), places=6)  # x is the background estimate
        self.assertEqual(row["bg_sdr"], row["input_bg_sdr"])
        D, B, X = (evaluate.dsp.stft(s) for s in (d, b, x))
        want = evaluate.dsp.istft(np.abs(D) / (np.abs(D) + np.abs(B) + 1e-8) * X, len(x))
        oracle = evaluate.score_row(self.test, 0, evaluate.oracle)
        self.assertAlmostEqual(oracle["si_sdr"], metrics.si_sdr(d, want), places=4)
        self.assertAlmostEqual(oracle["bg_sdr"], metrics.sdr(b, x - want), places=4)
        self.assertGreater(oracle["si_sdri"], 3.0)
        w = slice(2 * data.SR, 3 * data.SR)  # windows use the aligned slice of prediction and references
        self.assertAlmostEqual(oracle["w2_si_sdri"],
                               metrics.si_sdr(d[w], want[w]) - metrics.si_sdr(d[w], x[w]), places=4)
        self.assertAlmostEqual(oracle["w2_rms"], np.sqrt(np.mean(d[w].astype(np.float64) ** 2)), places=7)

    def test_silent_window_is_excluded_not_scored(self):
        pack = {k: v.copy() for k, v in self.test.items()}
        pack["d"][0, :data.SR] = 0.0
        row = evaluate.score_row(pack, 0, evaluate.unprocessed)
        self.assertIsNone(row["w0_si_sdri"])
        self.assertIsNotNone(row["w0_bg_sdr"])
        self.assertIsNotNone(row["si_sdri"])
        pack["d"][0] = 0.0
        self.assertIsNone(evaluate.score_row(pack, 0, evaluate.unprocessed)["si_sdri"])

    def test_nonfinite_prediction_fails(self):
        with self.assertRaises(ValueError):
            evaluate.score_row(self.test, 0, lambda x, d, b: (x * np.nan, x))

    def test_singing_rows_and_pairs(self):
        rows = [evaluate.score_row(self.challenge, i, evaluate.unprocessed) for i in range(len(self.challenge["ids"]))]
        sing = [r for r in rows if r["condition"] == "singing"]
        clean = [r for r in rows if r["condition"] == "background only"]
        self.assertEqual((len(sing), len(clean)), (5, 5))
        self.assertEqual(sorted(r["pair"] for r in sing), sorted(r["pair"] for r in clean))
        self.assertTrue(all(abs(r["output_ratio_db"]) < 1e-6 for r in sing + clean))
        self.assertTrue(all(r["leakage_db"] is None for r in clean))
        self.assertTrue(all(abs(r["leakage_db"]) < 1.0 for r in sing))
        self.assertTrue(all("si_sdri" not in r for r in sing + clean))
        lang = [r for r in rows if r["condition"] in evaluate.LANGUAGES]
        self.assertEqual({(r["dbr"], r["group"]) for r in lang}, {("+0", "lang-00"), ("+0", "lang-01")})

    def test_quiet_cut_uses_non_silent_0db_dev_windows(self):
        d = np.zeros((3, data.CLIP), np.float32)
        for row, scale in ((0, 0.1), (1, 0.9), (2, 0.9)):
            for w in range(3):  # the fourth window stays silent
                d[row, w * data.SR:(w + 1) * data.SR] = scale * (w + 1)
        pack = {"d": d, "ids": ["g:0:dbr+0", "g:0:dbr+6", "g:0:dbr-6"]}
        self.assertAlmostEqual(evaluate.quiet_cut(pack), 0.2, places=6)


@unittest.skipUnless(HAVE_ORT, "onnx/onnxruntime not installed")
class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.data = make_data(cls.root / "data")
        cls.frozen = make_frozen(cls.root, cls.data)
        cls.torch_eval = cls.root / "torch-eval"
        evaluate.write_torch_results(
            cls.data, cls.frozen, cls.torch_eval,
            {"input": (evaluate.unprocessed, {}), "oracle": (evaluate.oracle, {}),
             "tasnet": (lambda x, d, b: (0.5 * x, 0.5 * x),
                       {"run_id": "synthetic", "best_step": 3, "run_steps": 3})},
            {"offline24": "no checkpoint in this test"})
        cls.out = cls.root / "results"
        cls.code, cls.log = cls.report(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def report(cls, out, **over):
        args = {"data": cls.data, "torch-results": cls.torch_eval, "frozen": cls.frozen,
                "bench": cls.root / "search", "out": out, "workers": 2, **over}
        return quiet_main("report", *(a for k, v in args.items() for a in (f"--{k}", v)))

    def test_quality_table(self):
        self.assertEqual(self.code, 0, self.log)
        rows = {r["row"]: r for r in table(self.out / "quality.csv")}
        self.assertEqual(list(rows), ["input", "oracle", "Conv-TasNet", "offline24", "causal24 FP32",
                                      "width-matched FP32 (causal12)", "full PTQ", "QAT"])
        self.assertEqual(rows["full PTQ"]["id"], "causal12-88888")
        self.assertEqual([k for k, r in rows.items() if r["frozen_deployment"] == "yes"], ["full PTQ"])
        self.assertEqual(rows["offline24"]["status"], "no checkpoint in this test")
        self.assertIn("no QAT run yet", rows["QAT"]["status"])
        self.assertEqual(rows["QAT"]["n"], "")
        inp = rows["input"]
        self.assertEqual((inp["n"], inp["groups"], inp["excluded_si_sdr"], inp["excluded_bg_sdr"]), ("9", "3", "0", "0"))
        self.assertEqual((inp["si_sdri"], inp["si_sdri_lo"], inp["si_sdri_hi"]), ("0", "0", "0"))
        self.assertEqual(inp["bg_sdr"], inp["bg_sdr_unprocessed"])
        ptq = rows["full PTQ"]
        self.assertEqual(ptq["bg_sdr_unprocessed"], inp["bg_sdr"])
        for col in ("si_sdri", "bg_sdr"):
            by_dbr = [float(ptq[f"{col}_dbr{r}"]) for r in ("-6", "+0", "+6")]
            self.assertAlmostEqual(np.mean(by_dbr), float(ptq[col]), places=3)
            self.assertLessEqual(float(ptq[f"{col}_lo"]), float(ptq[col]))
            self.assertLessEqual(float(ptq[col]), float(ptq[f"{col}_hi"]))

    def test_pi_rows_match_the_streaming_path(self):
        rows = [r for r in table(self.out / "clips" / "test.csv") if r["variant"] == "causal12-fffff"]
        pack = evaluate.load_pack(self.data, "test")
        self.assertEqual([r["id"] for r in rows], [str(i) for i in pack["ids"]])
        x = pack["d"][4] + pack["b"][4]
        y = stream.process(stream.Stream(str(FIXTURE)), x)
        self.assertAlmostEqual(float(rows[4]["si_sdr"]), metrics.si_sdr(pack["d"][4], y), places=5)
        self.assertAlmostEqual(float(rows[4]["bg_sdr"]), metrics.sdr(pack["b"][4], x - y), places=5)

    def test_int8_minus_matched_fp32_deltas(self):
        clips = table(self.out / "clips" / "test.csv")
        pick = {v: [float(r["si_sdri"]) for r in clips if r["variant"] == v]
                for v in ("causal12-88888", "causal12-fffff")}
        rows = table(self.out / "deltas.csv")
        self.assertEqual([(r["id"], r["fp32_id"], r["dbr"]) for r in rows],
                         [("causal12-88888", "causal12-fffff", d) for d in ("all", "-6", "+0", "+6")]
                         + [("qat", "causal12-fffff", "")])
        self.assertIn("no QAT run yet", rows[-1]["status"])
        self.assertAlmostEqual(float(rows[0]["si_sdri_delta"]),
                               np.mean(pick["causal12-88888"]) - np.mean(pick["causal12-fffff"]), places=4)
        windows = table(self.out / "quiet_loud_deltas.csv")
        self.assertEqual(len(windows), 8 + 1)
        self.assertEqual(sum(int(r["n"]) for r in windows if r["dbr"] == "all"), 9 * 4 - 3)
        self.assertEqual([r["silent_windows"] for r in windows[:-1]], ["3"] * 2 + ["1"] * 6)
        int8, fp32 = self.window_means("causal12-88888"), self.window_means("causal12-fffff")
        for row in windows[:2]:
            self.assertAlmostEqual(float(row["bg_sdr_delta"]), int8[row["level"]] - fp32[row["level"]], places=3)

    def test_quiet_loud_table(self):
        rows = [r for r in table(self.out / "quiet_loud.csv") if r["row"] == "input"]
        self.assertEqual([(r["dbr"], r["level"]) for r in rows],
                         [(d, lv) for d in ("all", "-6", "+0", "+6") for lv in ("quiet", "loud")])
        self.assertEqual(sum(int(r["n"]) for r in rows[2:]), 9 * 4 - 3)

    def window_means(self, variant):
        """Mean background SDR per level over the windows that contain dialogue, from the clip rows."""
        cut = evaluate.quiet_cut(evaluate.load_pack(self.data, "dev"))
        got = {"quiet": [], "loud": []}
        for r in table(self.out / "clips" / "test.csv"):
            for k in range(4):
                level = float(r[f"w{k}_rms"])
                if r["variant"] == variant and level >= metrics.MIN_REF_RMS:
                    got["quiet" if level < cut else "loud"].append(float(r[f"w{k}_bg_sdr"]))
        return {lv: np.mean(v) for lv, v in got.items()}

    def test_silent_windows_are_neither_quiet_nor_loud(self):
        rows = [r for r in table(self.out / "quiet_loud.csv") if r["row"] == "oracle"]
        self.assertEqual([r["silent_windows"] for r in rows], ["3"] * 2 + ["1"] * 6)
        self.assertEqual({r["excluded_si_sdr"] for r in rows}, {"0"})  # both metrics average the same windows
        want = self.window_means("oracle")
        for row in rows[:2]:
            self.assertAlmostEqual(float(row["bg_sdr"]), want[row["level"]], places=3)
        self.assertIn("3 windows of the main set have no dialogue", (self.out / "README.md").read_text())
        # run_steps may only reflect the copied best.pt: the table states the best step alone
        self.assertIn("run synthetic, best step 3 |", (self.out / "README.md").read_text())

    def test_published_errors_have_no_directories(self):
        want = "Fail: Load model from causal24.onnx failed: node '/blocks.0/conv/Conv'"
        pi = {r["graph_id"]: r for r in table(self.out / "pi.csv")}
        self.assertEqual(pi["causal36-fffff"]["status"], want)
        frozen = json.loads(self.frozen.read_text())
        sweep = json.loads((self.root / "search" / "sweep.json").read_text())
        frozen["full_int8"].update(executes=False, error=sweep["results"]["causal36-fffff"]["error"])
        ptq = next(r for r in evaluate.deployment_rows(frozen, sweep, None) if r["row"] == "full PTQ")
        self.assertEqual(ptq["reason"], want)
        for text, clean in (("no file at /home/someone", "no file at "),
                            ("/a/b/conv.cc:43 in artifacts/search/m.onnx", "conv.cc:43 in m.onnx"),
                            ("error:/home/someone/x/y.json and/or ~/z/w", "error:y.json and/or w"),
                            ("see https://onnxruntime.ai/docs", "see https://onnxruntime.ai/docs")):
            self.assertEqual(evaluate.no_dirs(text), clean)

    def test_challenge_tables(self):
        lang = [r for r in table(self.out / "language.csv") if r["row"] == "full PTQ"]
        self.assertEqual([(r["condition"], r["n"], r["groups"]) for r in lang],
                         [(c, "4", "2") for c in ("english", "german", "spanish")])
        sing = {r["row"]: r for r in table(self.out / "singing.csv")}
        ptq = sing["full PTQ"]
        self.assertEqual((ptq["n_pairs"], ptq["groups"], ptq["excluded_leakage"]), ("5", "5", "0"))
        self.assertAlmostEqual(float(ptq["output_ratio_change_db"]), float(ptq["output_ratio_singing_db"])
                               - float(ptq["output_ratio_background_only_db"]), places=3)
        self.assertAlmostEqual(float(sing["input"]["output_ratio_singing_db"]), 0.0, places=5)
        picks = table(self.out / "singing_listening.csv")
        self.assertEqual([r["pick"] for r in picks], ["highest leakage"] * 4 + ["random"] * 4)
        self.assertEqual({r["variant"] for r in picks}, {"causal12-88888"})
        leaks = sorted((float(r["leakage_db"]) for r in table(self.out / "clips" / "singing.csv")
                        if r["variant"] == "causal12-88888" and r["condition"] == "singing"), reverse=True)
        np.testing.assert_allclose([float(r["leakage_db"]) for r in picks[:4]], leaks[:4], atol=1e-4)
        self.assertEqual(len({r["id"] for r in picks[4:]}), 4)

    def test_pi_table_and_pareto(self):
        rows = {(r["engine"], r["graph_id"]): r for r in table(self.out / "pi.csv")}
        r = rows[("Python", "causal12-88888")]
        self.assertEqual((r["conv_kernel_types"], r["rtf"], r["p99_ms"], r["buffering_ms"], r["pareto"]),
                         ("QLinearConv", "0.1", "3", "20", "yes"))
        self.assertEqual(rows[("Python", "causal24-fffff")]["pareto"], "no")  # slower and worse on dev
        self.assertIn("no native bench", rows[("C++", "causal12-88888")]["status"])
        self.assertIn("no native bench", rows[("C++", "causal12-fffff")]["status"])
        svg = ET.parse(self.out / "pareto.svg").getroot()
        marks = [c for c in svg.iter("{http://www.w3.org/2000/svg}circle") if c.get("class")]
        self.assertEqual(sorted(c.get("class") for c in marks), ["dominated", "dominated", "front"])

    def test_native_bench_is_used_when_present(self):
        cpp = self.root / "bench-cpp.json"
        sha = {t: search.sha256(self.root / "search" / f) for t, f in
               (("causal12-88888", "causal12-s8s8.onnx"), ("causal12-fffff", "causal12.onnx"))}
        item = {"engine": "C++", "graph_id": "causal12-88888", "graph_sha256": sha["causal12-88888"], "rtf": 0.05,
                "rtfs": [0.05] * 3, "p99": 1.5, "bytes": 10, "peak_rss": 99, "rt_pass": True}
        entries = evaluate.deployment_rows(json.loads(self.frozen.read_text()),
                                           json.loads((self.root / "search" / "sweep.json").read_text()), None)
        entries = [e for e in entries if e["id"] in sha]
        try:
            cpp.write_text(json.dumps([item]))
            rows = evaluate.native_rows(cpp, entries)
            self.assertEqual([(r["graph_id"], r["status"], r.get("rtf")) for r in rows],
                             [("causal12-fffff", "not in bench-cpp.json", None), ("causal12-88888", "measured", 0.05)])
            cpp.write_text(json.dumps([{**item, "peak_rss": None}]))  # not known on that machine: an empty cell
            text = evaluate._csv_text(evaluate.native_rows(cpp, entries), 4)
            row = list(csv.DictReader(io.StringIO(text)))[1]
            self.assertEqual((row["status"], row["peak_rss_bytes"], row["rtf"]), ("measured", "", "0.05"))
            cpp.write_text(json.dumps([{**item, "graph_sha256": sha["causal12-fffff"]}]))
            with self.assertRaises(search.ArtifactHashError):
                evaluate.native_rows(cpp, entries)
        finally:
            cpp.unlink()

    def test_rerun_is_identical(self):
        again = self.root / "again"
        code, log = self.report(again, workers=1)
        self.assertEqual(code, 0, log)
        files = sorted(p.relative_to(self.out) for p in self.out.rglob("*") if p.is_file())
        self.assertEqual(files, sorted(p.relative_to(again) for p in again.rglob("*") if p.is_file()))
        for f in files:
            self.assertEqual((self.out / f).read_bytes(), (again / f).read_bytes(), str(f))
        hashes = json.loads((self.out / "hashes.json").read_text())
        self.assertEqual(hashes["inputs"]["frozen.json"], search.sha256(self.frozen))
        self.assertEqual(hashes["outputs"]["quality.csv"], search.sha256(self.out / "quality.csv"))
        self.assertNotIn(str(self.root), "".join(p.read_text() for p in self.out.rglob("*") if p.is_file()))

    def test_frozen_hash_checked_before_heldout_data(self):
        graph = self.root / "search" / "causal12.onnx"
        raw = graph.read_bytes()
        graph.write_bytes(raw + b"\0")
        out = self.root / "never"
        try:
            with mock.patch.object(evaluate, "load_pack") as load, mock.patch.object(evaluate, "read_rows") as read:
                code, log = self.report(out, data=self.root / "absent", **{"torch-results": self.root / "absent"})
            self.assertEqual(code, 1)
            self.assertIn("causal12.onnx: sha256", log)  # not a complaint about the absent folders
            load.assert_not_called(), read.assert_not_called()
            self.assertFalse(out.exists())
        finally:
            graph.write_bytes(raw)

    def test_changed_pack_or_torch_results_are_rejected(self):
        for path in (self.data / "test.npz", self.data / "dev.npz", self.torch_eval / "test.csv"):
            raw = path.read_bytes()
            path.write_bytes(raw + b"\0")
            try:
                code, log = self.report(self.root / "never")
                self.assertEqual(code, 1)
                self.assertIn(path.name, log)
            finally:
                path.write_bytes(raw)

    def test_missing_torch_row_fails(self):
        rows = evaluate.read_rows(self.torch_eval / "test.csv")
        pack = evaluate.load_pack(self.data, "test")
        one = [r for r in rows if r["variant"] == "oracle"]
        want = [evaluate.row_key(pack, i) for i in range(9)]
        self.assertEqual(evaluate.check_rows(one, want), one)
        with self.assertRaises(KeyError):
            evaluate.check_rows(one[1:], want)

    def test_measured_qat_row(self):
        root = self.root / "with-qat"
        root.mkdir()
        frozen = json.loads(make_frozen(root, self.data, qat=True).read_text())
        sweep = json.loads((root / "search" / "sweep.json").read_text())
        rows = evaluate.deployment_rows(frozen, sweep, None)
        self.assertEqual([(r["row"], r["id"], r["base"], r["int8"]) for r in rows][-1],
                         ("QAT", "causal12-qat", "causal12", True))
        self.assertIsNone(rows[-1]["reason"])

    def test_torch_bundles(self):
        with zipfile.ZipFile(self.torch_eval / "torch-eval.zip") as z:
            self.assertEqual(sorted(z.namelist()),
                             ["SHA256SUMS", "language.csv", "meta.json", "singing.csv", "test.csv"])
        with zipfile.ZipFile(self.torch_eval / "edge-test.zip") as z:
            self.assertEqual(sorted(z.namelist()),
                             ["SHA256SUMS", "challenge.npz", "manifest.jsonl", "report.json", "test.npz"])
            self.assertIsNone(z.testzip())
            self.assertIn(search.sha256(self.data / "test.npz") + "  test.npz", z.read("SHA256SUMS").decode())


@unittest.skipUnless(HAVE_TORCH and HAVE_ORT, "torch or onnx/onnxruntime not installed")
class TorchTest(unittest.TestCase):
    def checkpoint(self, folder: Path, name: str, manifest_sha: str, **extra):
        from speechlift import models, train
        torch.manual_seed(1)
        sep = models.build(name)
        if "qat_cal" in extra:
            models.fake_quantize(sep.net, extra["qat_cal"])
        folder.mkdir(parents=True)
        train.save_checkpoint(folder / "best.pt", {
            "format": train.FORMAT, "mode": "train", "model_name": name, "run_id": f"{name}-s362-20260101T000000Z",
            "next_step": 3000, "model": sep.state_dict(), "manifest_sha256": manifest_sha, **extra})
        return sep.eval()

    def test_torch_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data_dir = make_data(tmp / "data")
            frozen = make_frozen(tmp, data_dir)
            sha = search.sha256(data_dir / "manifest.jsonl")
            sep = self.checkpoint(tmp / "ck" / "offline", "offline24", sha)
            scale = {"input_scale": 0.05, "weight_scale": 0.01, "output_scale": 0.05}
            self.checkpoint(tmp / "ck" / "qat", "causal12", sha, mode="qat",
                            qat_cal={"width": 12, "convs": {r: scale for r in search.ROLES}})
            args = ("torch", "--data", data_dir, "--checkpoints", tmp / "ck", "--frozen", frozen, "--device", "cpu")
            code, log = quiet_main(*args, "--out", tmp / "eval")
            self.assertEqual(code, 0, log)
            meta = json.loads((tmp / "eval" / "meta.json").read_text())
            self.assertEqual(list(meta["variants"]), ["input", "oracle", "offline24", "causal12-qat"])
            self.assertEqual(meta["variants"]["offline24"]["best_step"], 3000)
            self.assertIn("tasnet", meta["missing"])
            rows = [r for r in evaluate.read_rows(tmp / "eval" / "test.csv") if r["variant"] == "offline24"]
            pack = evaluate.load_pack(data_dir, "test")
            x = pack["d"][0] + pack["b"][0]
            with torch.no_grad():
                d_hat = sep(torch.from_numpy(x)[None])[0][0].numpy()
            self.assertAlmostEqual(rows[0]["si_sdr"], metrics.si_sdr(pack["d"][0], d_hat), places=3)

            # QAT was never measured on the Pi: the report takes the Torch row and keeps the Pi reason
            code, log = quiet_main("report", "--data", data_dir, "--torch-results", tmp / "eval", "--frozen", frozen,
                                   "--bench", tmp / "search", "--out", tmp / "results", "--workers", 2)
            self.assertEqual(code, 0, log)
            qat = [r for r in table(tmp / "results" / "quality.csv") if r["row"] == "QAT"]
            self.assertEqual([(r["id"], r["engine"], r["status"]) for r in qat], [("causal12-qat", "Torch", "measured")])
            pi = [r for r in table(tmp / "results" / "pi.csv") if r["graph_id"] == "causal12-qat"]
            self.assertIn("no QAT run yet", pi[0]["status"])
            self.assertIn("causal12-qat", {r["id"] for r in table(tmp / "results" / "deltas.csv")})

            # a checkpoint trained on another data version is refused before any scoring
            (tmp / "ck" / "offline" / "best.pt").unlink()
            (tmp / "ck" / "offline").rmdir()
            self.checkpoint(tmp / "ck" / "offline", "offline24", "0" * 64)
            with self.assertRaises(SystemExit):
                quiet_main(*args, "--out", tmp / "eval2")
            self.assertFalse((tmp / "eval2").exists())


if __name__ == "__main__":
    unittest.main()
