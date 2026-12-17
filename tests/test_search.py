"""PTQ, search, bench and freeze (spec T9).

Pi .venv (onnx, onnxruntime, optuna, no Torch): the committed width-12 fixture graph and small
synthetic dev packs in the T3 layout. QAT tests need Torch and skip explicitly without it.
"""

import contextlib
import io
import json
import platform
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from speechlift import data

try:
    import onnx
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False

try:
    import optuna  # noqa: F401
    HAVE_OPTUNA = True
except ImportError:
    HAVE_OPTUNA = False

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_ORT:
    from speechlift import search

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"
FIXTURE = FIXTURES / "causal12-fp32.onnx"
ROLES = ("stem", "block1", "block2", "block3", "block4", "head")
SIX = ["/inp/Conv", "/blocks.0/conv/Conv", "/blocks.1/conv/Conv", "/blocks.2/conv/Conv",
       "/blocks.3/conv/Conv", "/out/Conv"]


def _wave(rng, n=data.CLIP):
    t = np.arange(n) / data.SR
    tone = 0.3 * np.sin(2 * np.pi * rng.uniform(100, 400) * t)
    return (tone + 0.05 * rng.standard_normal(n)).astype(np.float32)


def make_dev(path: Path, n_groups: int, seed=11) -> Path:
    """Dev pack in the T3 layout: 3 rows per group, ids group:start:dbr{+6|+0|-6}."""
    rng = np.random.default_rng(seed)
    d_rows, b_rows, ids, groups = [], [], [], []
    for g in range(n_groups):
        dd, bb = _wave(rng), _wave(rng)
        for dbr in (6.0, -6.0, 0.0):  # pack order is hash rank, not DBR order
            _, d, b = data.mix(dd, bb, dbr)
            d_rows.append(d), b_rows.append(b)
            ids.append(f"cv{g:02d}:0:dbr{dbr:+.0f}"), groups.append(f"cv{g:02d}")
    np.savez(path, d=np.stack(d_rows), b=np.stack(b_rows), ids=np.array(ids), groups=np.array(groups))
    return path


def fixture_entry(folder: Path | None = None) -> dict:
    entry = json.loads((FIXTURES / "causal12-fp32.json").read_text())
    entry["path"] = str(FIXTURE)
    return entry


def models_dir(root: Path) -> Path:
    """An export folder holding the fixture as the only model (models.json, "fixture": true)."""
    root.mkdir(parents=True, exist_ok=True)
    entry = json.loads((FIXTURES / "causal12-fp32.json").read_text())
    shutil.copyfile(FIXTURE, root / entry["file"])
    (root / "models.json").write_text(json.dumps(
        {"version": 1, "models": [entry], "missing": [{"id": "causal24", "run_steps": None}]}))
    return root


def node_scale(model, name: str) -> float:
    inits = {i.name: i for i in model.graph.initializer}
    return float(onnx.numpy_helper.to_array(inits[name]))


def check_six_convs_ran(case, conv_kernels: dict, machine=None) -> None:
    """Every Conv of the fixture ran as exactly one kernel. On the Pi ORT keeps the Conv names; on x64 its
    NCHWc transformer replaces each Conv by one named after its output (after the fused activation, if
    any) plus "_nchwc", so elsewhere either name counts, once per Conv."""
    if (machine or platform.machine()) == "aarch64":
        case.assertEqual(sorted(conv_kernels), sorted(SIX))
        return
    nodes = onnx.load(str(FIXTURE)).graph.node
    owner = {}
    for conv in (n for n in nodes if n.op_type == "Conv"):
        fused = [n.output[0] for n in nodes if n.op_type in ("Relu", "Sigmoid") and n.input[0] == conv.output[0]]
        owner.update({name: conv.name for name in (conv.name, *(f"{o}_nchwc" for o in [conv.output[0], *fused]))})
    case.assertEqual(sorted(owner.get(k, f"unknown {k}") for k in conv_kernels), sorted(SIX))


@unittest.skipUnless(HAVE_ORT, "onnx/onnxruntime not installed")
class QuantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.dev = search.load_dev(make_dev(cls.tmp / "dev.npz", 4))
        clips = search.calibration_clips(cls.dev, n_groups=4)
        cls.cal = search.CalibrationData(FIXTURE, clips, hops=10)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_quant_nodes_by_policy(self):
        entry = fixture_entry()
        cases = {"full": (search.nodes_for(entry, ROLES), set(SIX)),
                 "stem/head": (search.nodes_for(entry, ("stem", "head")), {"/inp/Conv", "/out/Conv"}),
                 "block2": (search.nodes_for(entry, ("block2",)), {"/blocks.1/conv/Conv"}),
                 "none": (search.nodes_for(entry, ()), set())}
        for name, (nodes, want) in cases.items():
            with self.subTest(name):
                out = search.quantize_width(entry, self.cal, True, nodes, self.tmp / f"{name.replace('/', '-')}.onnx")
                model = onnx.load(str(out))
                self.assertEqual(search.quantized_convs(model), want)
                # every int8 weight feeds one of the wanted Convs and nothing else is quantized
                self.assertEqual(search.weight_quantized_nodes(model), want)
                self.assertEqual(sorted(n.name for n in model.graph.node if n.op_type == "Conv"), sorted(SIX))

    def test_signed_zero_points_and_unsigned_retry(self):
        entry = fixture_entry()
        s8 = onnx.load(str(search.quantize_width(entry, self.cal, True, SIX, self.tmp / "s8.onnx")))
        self.assertEqual(search.nonzero_signed_zero_points(s8), [])
        enc = search.encodings(s8)
        self.assertTrue(enc)
        self.assertEqual({e["dtype"] for e in enc.values()} - {"int32"}, {"int8"})
        u8 = onnx.load(str(search.quantize_width(entry, self.cal, False, SIX, self.tmp / "u8.onnx")))
        self.assertIn("uint8", {e["dtype"] for e in search.encodings(u8).values()})
        self.assertEqual(search.quantized_convs(u8), set(SIX))
        self.assertTrue(search.executes(self.tmp / "s8.onnx")[0])

    def test_calibration_uses_every_dict(self):
        # the loudest clip comes last: MinMax ranges must cover all 200 dictionaries
        clips = [c.copy() for c in search.calibration_clips(self.dev, n_groups=4)]
        clips[-1] = clips[-1] * 3.0
        cal = search.CalibrationData(FIXTURE, clips, hops=50)
        zmax = max(float(np.abs(d["z"]).max()) for d in cal)
        model = onnx.load(str(search.quantize_width(fixture_entry(), cal, True, SIX, self.tmp / "all.onnx")))
        self.assertAlmostEqual(search.encodings(model)["z"]["scale"] * 127, zmax, places=5)

    def test_calibration_dicts_count_and_order(self):
        dev = search.load_dev(make_dev(self.tmp / "dev16.npz", 17))
        rows = search.calibration_rows(dev)
        self.assertEqual(len(rows), search.CAL_GROUPS)
        self.assertEqual([dev["ids"][r].split(":")[0] for r in rows], [f"cv{g:02d}" for g in range(16)])
        self.assertEqual([dev["ids"][r].rsplit(":", 1)[1] for r in rows],
                         ["dbr-6", "dbr+0", "dbr+6"] * 5 + ["dbr-6"])
        clips = search.calibration_clips(dev)
        self.assertEqual([len(c) for c in clips], [data.SR] * 16)
        dicts = list(search.CalibrationData(FIXTURE, clips))
        self.assertEqual(len(dicts), 1600)
        self.assertEqual(search.CAL_HOPS * search.CAL_GROUPS, 1600)
        self.assertEqual(sorted(dicts[0]), ["c0", "c1", "c2", "c3", "z"])
        sess = search.reference_session(FIXTURE)
        for clip in range(16):
            first = dicts[clip * 100]
            for k in range(4):  # startup included: every clip starts from zero history
                self.assertFalse(first[f"c{k}"].any())
            # frame 0 is the left zero hop followed by the clip's first hop
            frame = np.concatenate([np.zeros(160), clips[clip][:160]]).astype(np.float32)
            X = np.fft.rfft(frame.astype(np.float64) * search.dsp.WINDOW).astype(np.complex64)
            np.testing.assert_allclose(first["z"].reshape(161), np.log1p(np.abs(X)), atol=1e-6)
        # caches advance with the FP32 model: dict t+1's caches are the outputs of dict t. The reader steps
        # the deployment session, so that session reproduces them exactly on any machine. The reference
        # session (no graph optimizations) does too on the Pi; on x64 the optimized graph runs NCHWc Conv
        # kernels that round differently, by one float32 ulp in CI, so a few ulp are allowed there.
        names = ["n0", "n1", "n2", "n3"]
        deployed = search.stream.make_session(FIXTURE)
        for t in (0, 57, 98):
            for k, (same, ref) in enumerate(zip(deployed.run(names, dicts[t]), sess.run(names, dicts[t]))):
                got = dicts[t + 1][f"c{k}"]
                np.testing.assert_array_equal(same, got)
                ulp = 0 if platform.machine() == "aarch64" else float(np.spacing(np.abs(got).max()))
                np.testing.assert_allclose(ref, got, rtol=0, atol=4 * ulp)
                # far below one hop's change, so another dictionary could not pass
                self.assertGreater(float(np.abs(dicts[t][f"c{k}"] - got).max()), 1e4 * 4 * ulp)
        reader = search.CalibrationData(FIXTURE, clips[:2], hops=3)
        self.assertEqual(len(list(reader)), 6)
        reader.rewind()
        self.assertIsNotNone(reader.get_next())

    def test_search_rows_skip_checkpoint_groups(self):
        dev = search.load_dev(make_dev(self.tmp / "dev20.npz", 20))
        rows = search.search_rows(dev, skip=16, n_groups=3)
        ids = [dev["ids"][r] for r in rows]
        self.assertEqual(len(ids), 9)
        self.assertEqual({i.split(":")[0] for i in ids}, {"cv16", "cv17", "cv18"})
        self.assertEqual({i.rsplit(":", 1)[1] for i in ids}, {"dbr-6", "dbr+0", "dbr+6"})
        with self.assertRaises(ValueError):
            search.search_rows(dev, skip=16, n_groups=32)


class ParetoTest(unittest.TestCase):
    def setUp(self):
        if not HAVE_ORT:
            self.skipTest("onnx/onnxruntime not installed")

    def test_pareto_ties(self):
        pts = [{"id": "b", "si_sdri": 5.0, "rtf": 0.2}, {"id": "a", "si_sdri": 5.0, "rtf": 0.2},
               {"id": "c", "si_sdri": 4.0, "rtf": 0.3}]
        self.assertEqual(search.pareto_front(pts), ["a"])
        self.assertEqual(search.pareto_front(list(reversed(pts))), ["a"])

    def test_pareto_dominance(self):
        pts = [{"id": "fast", "si_sdri": 3.0, "rtf": 0.1}, {"id": "good", "si_sdri": 6.0, "rtf": 0.4},
               {"id": "mid", "si_sdri": 4.0, "rtf": 0.2}, {"id": "bad", "si_sdri": 3.5, "rtf": 0.5},
               {"id": "same-rtf", "si_sdri": 2.0, "rtf": 0.1}]
        self.assertEqual(search.pareto_front(pts), ["fast", "mid", "good"])


@unittest.skipUnless(HAVE_ORT, "onnx/onnxruntime not installed")
class ArtifactTest(unittest.TestCase):
    def test_frozen_artifact_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.onnx"
            shutil.copyfile(FIXTURE, path)
            sha = fixture_entry()["sha256"]
            search.verify_artifact(path, sha)
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 1
            path.write_bytes(bytes(raw))
            with self.assertRaises(search.ArtifactHashError):
                search.verify_artifact(path, sha)
            with self.assertRaises(search.ArtifactHashError):
                search.verify_artifact(Path(tmp) / "missing.onnx", sha)


@unittest.skipUnless(HAVE_ORT, "onnx/onnxruntime not installed")
class BenchTest(unittest.TestCase):
    def test_bench_fixture_pinned(self):
        x = (0.1 * np.random.default_rng(3).standard_normal(8000)).astype(np.float32)
        res = search.bench(FIXTURE, x, reps=2, warmup=5, profile_hops=20)
        for k in ("rtf", "rtfs", "p50", "p95", "p99", "bytes", "peak_rss", "kernels", "governor", "temp_c", "load",
                  "rt_pass", "pinning", "attempts"):
            self.assertIn(k, res)
        self.assertEqual(len(res["rtfs"]), 2)
        self.assertEqual(res["hops_per_rep"], 51)  # 50 pushes + flush
        self.assertEqual(res["bytes"], FIXTURE.stat().st_size)
        self.assertEqual(res["cores"], [3])
        self.assertIn("3", res["pinning"])
        self.assertGreater(res["peak_rss"], 1 << 20)
        self.assertLessEqual(res["p50"], res["p95"])
        self.assertLessEqual(res["p95"], res["p99"])
        check_six_convs_ran(self, res["kernels"]["conv_kernels"])
        self.assertEqual((res["kernels"]["int8_conv_kernels"], res["kernels"]["float_conv_kernels"]), (0, 6))
        self.assertEqual(res["rt_pass"], all(r < 1 for r in res["rtfs"]) and res["p99"] < 10)

    def test_peak_rss_excludes_the_parent(self):
        ballast = np.ones(50_000_000)  # 400 MB resident in this process, as with a loaded dev pack
        res = search.bench(FIXTURE, np.zeros(1600, np.float32), reps=1, warmup=1, profile_hops=1)
        self.assertGreater(res["peak_rss"], 10 << 20)
        self.assertLess(res["peak_rss"], ballast.nbytes)

    def test_six_convs_check(self):
        x64 = ["/inp/Conv_output_0_nchwc", *(f"/blocks.{k}/Relu_output_0_nchwc" for k in range(4)), "mask_nchwc"]
        check_six_convs_ran(self, dict.fromkeys(x64, "Conv"), "x86_64")  # as profiled in CI
        check_six_convs_ran(self, dict.fromkeys(SIX, "FusedConv"), "x86_64")
        check_six_convs_ran(self, dict.fromkeys(SIX, "FusedConv"), "aarch64")
        for names, machine in ((x64, "aarch64"), (x64[:5], "x86_64"), ([*x64, SIX[0]], "x86_64"),
                               ([*x64[:5], "other_nchwc"], "x86_64")):
            with self.subTest(names=names, machine=machine), self.assertRaises(AssertionError):
                check_six_convs_ran(self, dict.fromkeys(names, "Conv"), machine)

    def test_peak_rss_unknown_is_none(self):
        from speechlift import bench
        with tempfile.TemporaryDirectory() as tmp:
            status = Path(tmp) / "status"
            self.assertIsNone(bench.peak_rss_bytes(status))
            status.write_text("Name:\tpython\nVmRSS:\t 10 kB\n")
            self.assertIsNone(bench.peak_rss_bytes(status))
            status.write_text("Name:\tpython\nVmHWM:\t 2048 kB\n")
            self.assertEqual(bench.peak_rss_bytes(status), 2 << 20)

    def test_rt_pass_and_conditions(self):
        from speechlift import bench
        self.assertTrue(bench.rt_pass([0.2, 0.3, 0.9], 9.9))
        self.assertFalse(bench.rt_pass([0.2, 1.0, 0.3], 1.0))
        self.assertFalse(bench.rt_pass([0.2, 0.2, 0.2], 10.0))
        self.assertEqual(bench.bad_conditions({"throttled_bits": 0, "temp_c": 85.0, "load": 0.05}), [])
        self.assertTrue(bench.bad_conditions({"throttled_bits": None, "temp_c": 80.0, "load": 0.0}))
        self.assertTrue(bench.bad_conditions({"throttled_bits": 4, "temp_c": 50.0, "load": 0.0}))
        self.assertTrue(bench.bad_conditions({"throttled_bits": 0, "temp_c": 50.0, "load": 0.11}))

    def test_parse_profile(self):
        from speechlift import bench
        events = [{"cat": "Session", "name": "model_run"},
                  {"cat": "Node", "name": "/inp/Conv_token_1_kernel_time", "args": {"op_name": "QLinearConv",
                                                                                     "provider": "CPUExecutionProvider"}},
                  {"cat": "Node", "name": "/out/Conv_kernel_time", "args": {"op_name": "FusedConv",
                                                                             "provider": "CPUExecutionProvider"}},
                  {"cat": "Node", "name": "q_kernel_time", "args": {"op_name": "QuantizeLinear",
                                                                     "provider": "CPUExecutionProvider"}}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            path.write_text(json.dumps(events))
            prof = bench.parse_profile(path)
        self.assertEqual(prof["conv_kernels"], {"/inp/Conv_token_1": "QLinearConv", "/out/Conv": "FusedConv"})
        self.assertEqual((prof["int8_conv_kernels"], prof["float_conv_kernels"], prof["qdq_nodes_run"]), (1, 1, 1))


def _cand(tag, si, rtf, rt=True, fp32=False):
    return {"tag": tag, "model": tag.split("-")[0], "si_sdri": si, "rtf": rtf, "rt_pass": rt, "all_fp32": fp32,
            "executes": True}


class FreezeRuleTest(unittest.TestCase):
    def setUp(self):
        if not HAVE_ORT:
            self.skipTest("onnx/onnxruntime not installed")

    def test_select_within_1db_highest_then_rtf_then_id(self):
        c = [_cand("causal24-fffff", 8.0, 0.5, fp32=True), _cand("causal24-88888", 7.5, 0.2),
             _cand("causal12-88888", 7.5, 0.2), _cand("causal36-fffff", 9.5, 0.9, rt=False, fp32=True),
             _cand("causal12-fffff", 6.9, 0.1, fp32=True)]
        sel, rule = search.select_default(c, 8.0)
        self.assertEqual(sel["tag"], "causal24-fffff")
        c[0]["rt_pass"] = False
        sel, _ = search.select_default(c, 8.0)
        self.assertEqual(sel["tag"], "causal12-88888")  # tie on SI-SDRi and RTF: lowest ID

    def test_fallbacks(self):
        c = [_cand("causal24-fffff", 8.0, 1.2, rt=False, fp32=True), _cand("causal12-88888", 5.0, 0.2),
             _cand("causal12-fffff", 6.0, 0.3, fp32=True)]
        sel, rule = search.select_default(c, 8.0)
        self.assertEqual(sel["tag"], "causal12-fffff")
        self.assertIn("real-time FP32", rule)
        for x in c:
            x["rt_pass"] = False
        sel, rule = search.select_default(c, 8.0)
        self.assertEqual(sel["tag"], "causal12-fffff")
        self.assertIn("fastest valid FP32", rule)


@unittest.skipUnless(HAVE_ORT and HAVE_OPTUNA, "onnxruntime or optuna not installed")
class PipelineTest(unittest.TestCase):
    """ptq -> sweep (resumed) -> qat-cal -> freeze on the fixture with a 4-group synthetic dev pack."""

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = search.main([str(a) for a in argv])
        return code, out.getvalue() + err.getvalue()

    def test_ptq_sweep_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            models = models_dir(tmp / "export")
            dev = make_dev(tmp / "dev.npz", 4)
            out = tmp / "search"
            small = ["--workers", "2"]
            code, log = self.run_cli("ptq", "--models", models, "--dev", dev, "--out", out, "--cal-groups", 2,
                                     "--cal-hops", 10, "--score-groups", 1, "--include-fixture", *small)
            self.assertEqual(code, 0, log)
            ptq = json.loads((out / "ptq.json").read_text())
            rec = ptq["widths"]["fixture-causal12"]
            self.assertEqual(rec["calibration_dicts"], 20)
            self.assertEqual(rec["s8s8"]["quantized_convs"], sorted(SIX))
            self.assertEqual(rec["s8s8"]["nonzero_signed_zero_points"], [])
            self.assertTrue(rec["s8s8"]["executes"])
            self.assertIn(rec["int8"], ("s8s8", "u8u8"))
            self.assertEqual(("u8u8" in rec), rec["s8s8"]["loss_db"] > 1.0)
            self.assertEqual(ptq["protocol"]["scoring"]["skip_groups"], 2)

            bench = ["--bench-seconds", 0.5, "--reps", 2, "--warmup", 5, *small]
            code, log = self.run_cli("sweep", "--in", out, "--dev", dev, "--out", out, "--trials", 3, *bench)
            self.assertEqual(code, 0, log)
            sw = json.loads((out / "sweep.json").read_text())
            self.assertEqual(len(sw["trials"]), 3)
            self.assertEqual(sw["trials"][0]["params"], {"model": "fixture-causal12", **{u: "fp32" for u in search.UNITS}})
            self.assertEqual(sw["trials"][1]["params"], {"model": "fixture-causal12", **{u: "int8" for u in search.UNITS}})
            self.assertEqual(sw["sampler"], {"name": "NSGAIIISampler", "population_size": 6, "seed": 362})
            for tag, r in sw["results"].items():
                folder = out / "trials" / tag
                for f in ("model.onnx", "encodings.json", "bench.json", "profile.json", "result.json"):
                    self.assertTrue((folder / f).exists(), f"{tag}/{f}")
                self.assertEqual(len(r["rtfs"]), 2)
            full = sw["results"]["fixture-causal12-88888"]
            self.assertEqual(full["quantized_convs"], sorted(SIX))
            self.assertTrue(full["conv_kernel_types"])
            self.assertTrue(set(sw["pareto"]) <= set(sw["results"]))

            # resume: one more trial, earlier ones untouched and cached configurations reused
            code, log = self.run_cli("sweep", "--in", out, "--dev", dev, "--out", out, "--trials", 4, *bench)
            self.assertEqual(code, 0, log)
            sw2 = json.loads((out / "sweep.json").read_text())
            self.assertEqual(len(sw2["trials"]), 4)
            self.assertEqual(sw2["trials"][:3], sw["trials"])
            with self.assertRaises(SystemExit):  # resuming with another bench protocol is refused
                self.run_cli("sweep", "--in", out, "--dev", dev, "--out", out, "--trials", 5, "--bench-seconds", 1,
                             "--reps", 2, "--warmup", 5, *small)

            code, log = self.run_cli("qat-cal", "--in", out, "--out", out / "qat-cal.json")
            self.assertEqual(code, 0, log)
            cal = json.loads((out / "qat-cal.json").read_text())
            self.assertEqual(cal["model"], "fixture-causal12")
            self.assertEqual(sorted(cal["convs"]), sorted(ROLES))
            self.assertEqual((cal["qmin"], cal["qmax"], cal["zero_point"]), (-128, 127, 0))
            self.assertTrue(all(v["input_scale"] > 0 and v["weight_scale"] > 0 and v["output_scale"] > 0
                                for v in cal["convs"].values()))

            frozen = tmp / "frozen.json"
            code, log = self.run_cli("freeze", "--in", out, "--qat", tmp / "qat", "--out", frozen,
                                     "--qat-note", "QAT runs on Kaggle later")
            self.assertEqual(code, 0, log)
            fz = json.loads(frozen.read_text())
            self.assertIn("widest measured FP32", fz["selection"]["reference"])  # no causal24 in the fixture run
            self.assertEqual(fz["qat"]["status"], "missing")
            self.assertEqual(fz["fp32_pair"]["tag"], "fixture-causal12-fffff")
            self.assertEqual(fz["full_int8"]["tag"], "fixture-causal12-88888")
            self.assertEqual(fz["test_seeds"]["bootstrap_seed_pcg64"], 363)
            self.assertIn("search/trials/fixture-causal12-88888/model.onnx", fz["artifacts"])
            self.assertEqual(search.verify_frozen(frozen), len(fz["artifacts"]))
            code, log = self.run_cli("verify", "--frozen", frozen)
            self.assertEqual(code, 0, log)
            target = out / "trials" / "fixture-causal12-88888" / "model.onnx"
            target.write_bytes(target.read_bytes() + b"\0")
            with self.assertRaises(search.ArtifactHashError):
                search.verify_frozen(frozen)
            code, log = self.run_cli("verify", "--frozen", frozen)
            self.assertEqual(code, 1)


def fixture_cal(tmp: Path) -> dict:
    """qat-cal content for width 12 from an S8S8 PTQ of the committed fixture (4-group synthetic pack)."""
    dev = search.load_dev(make_dev(tmp / "cal-dev.npz", 4))
    cal = search.CalibrationData(FIXTURE, search.calibration_clips(dev, n_groups=4), hops=20)
    entry = fixture_entry()
    q = search.quantize_width(entry, cal, True, SIX, tmp / "cal-s8.onnx")
    return {"version": 1, "model": "causal12", "width": 12, "qmin": -128, "qmax": 127, "zero_point": 0,
            "convs": search.conv_scales(onnx.load(str(q)), entry)}


@unittest.skipUnless(HAVE_TORCH and HAVE_ORT, "torch or onnx/onnxruntime not installed")
class QATTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_qat_fake_quant_parity_with_qdq(self):
        from speechlift import export, models
        cal = fixture_cal(self.tmp)
        net = models.fake_quantize(export.fixture_net(), cal)
        fq = [m for m in net.modules() if isinstance(m, models.FakeQuantConv2d)]
        self.assertEqual(len(fq), 6)
        self.assertEqual(net.blocks[1].conv.input_scale, cal["convs"]["block2"]["input_scale"])
        # one quantizer per Conv serves both forms: full sequence equals the cached step
        frames = export.seeded_frames(40)
        with torch.no_grad():
            full = net(torch.from_numpy(frames.T.copy()).reshape(1, 1, 161, 40)).reshape(161, 40).numpy().T
        step, _ = export.torch_trace(net, frames)
        self.assertLessEqual(np.abs(full - step).max(), 1e-6)
        path = self.tmp / "qat.onnx"
        export.export_step(net, path)
        model = onnx.load(str(path))
        self.assertEqual(search.quantized_convs(model), set(SIX))
        self.assertEqual(search.nonzero_signed_zero_points(model), [])
        parity = export.validate_qat(net, path)
        print(f"\n[T9] QAT parity: waveform {parity['waveform_max_abs_reference']:.3g} (reference), flip fraction "
              f"{parity['mask_flip_fraction']:.2g}, deployment mask {parity['mask_max_abs_deployment']:.3g}")
        self.assertEqual(parity["qdq_convs"], 6)
        self.assertTrue(parity["ok"])
        self.assertLessEqual(parity["mask_flip_fraction"], 1e-3)
        # strict 2e-5 waveform parity whenever no value sits on a rounding boundary: most seeded signals
        from speechlift import dsp
        strict = 0
        for seed in range(8):
            x = export.parity_signal(seed=seed)
            X = dsp.stft(x)
            frames = np.log1p(np.abs(X)).T.astype(np.float32)
            ref, _ = export.torch_trace(net, frames)
            got, _ = export.ort_trace(path, frames, 12, optimize=False)
            wave = np.abs(dsp.istft(X * got.T, len(x)) - dsp.istft(X * ref.T, len(x))).max()
            strict += wave <= 2e-5
            self.assertLessEqual(float((np.abs(got - ref) > 1e-6).mean()), 1e-3, f"seed {seed}")
        self.assertGreaterEqual(strict, 6)
        self.assertTrue(search.executes(path)[0])

    def test_qat_parity_decision(self):
        from speechlift import export
        cap, flips = export.QAT_FALLBACK_MAX_WAVE, export.QAT_MAX_FLIP_FRACTION
        self.assertEqual((export.QAT_TOLERANCE, flips, cap), (2e-5, 1e-3, 2e-3))
        passing = {"strict": (6, 2e-5, 0.5), "fallback": (6, 1e-4, 1e-4), "fallback at both limits": (6, cap, flips)}
        for name, case in passing.items():
            with self.subTest(name):
                self.assertEqual(export.qat_parity_failures(*case), [])
        failing = {"few flips, error over the cap": ((6, 2.1e-3, 1e-5), ["waveform"]),
                   "many flips, error under the cap": ((6, 1e-4, 1.1e-3), ["flip fraction"]),
                   "both": ((6, 1e-2, 1e-2), ["waveform", "flip fraction"]),
                   "a Conv without QDQ": ((5, 0.0, 0.0), ["5/6 Convs"]),
                   "nonfinite error": ((6, float("nan"), 0.0), ["waveform"])}
        for name, (case, words) in failing.items():
            with self.subTest(name):
                why = export.qat_parity_failures(*case)
                self.assertEqual(len(why), len(words), why)
                for reason, word in zip(why, words):
                    self.assertIn(word, reason)

    def test_qat_export_names_failed_condition(self):
        from speechlift import export, models
        net = models.fake_quantize(export.fixture_net(), fixture_cal(self.tmp))
        state = {"run_id": "r", "next_step": 1, "_run_steps": 1, "_path": "p", "qat_cal_sha256": "0"}
        err = io.StringIO()
        with (mock.patch.object(export, "find_best", return_value={12: state}),
              mock.patch.object(export, "_net_from", return_value=net),
              mock.patch.object(export, "QAT_TOLERANCE", -1.0),
              mock.patch.object(export, "QAT_FALLBACK_MAX_WAVE", -1.0),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err)):
            code = export.main(["--checkpoints", str(self.tmp), "--out", str(self.tmp / "x"), "--mode", "qat"])
        self.assertEqual(code, 1)
        self.assertIn("causal12-qat: waveform error", err.getvalue())
        self.assertNotIn("flip fraction", err.getvalue())

    def test_train_qat_mode_and_export(self):
        from speechlift import export, train
        from tests.test_models import make_packs, run_cli, tiny_config
        data_dir = make_packs(self.tmp / "data")
        cfg = tiny_config(self.tmp / "cfg.json", qat={"steps": 3, "lr": 1e-4})
        cal_path = self.tmp / "qat-cal.json"
        cal_path.write_text(json.dumps(fixture_cal(self.tmp)))
        fp32 = self.tmp / "train"
        code, log = run_cli(["--mode", "train", "--model", "causal12", "--steps", 2, "--data", data_dir,
                             "--out", fp32, "--config", cfg])
        self.assertEqual(code, 0, log)
        qat = self.tmp / "qat"
        argv = ["--mode", "qat", "--model", "causal12", "--data", data_dir, "--resume", fp32, "--cal", cal_path,
                "--out", qat, "--config", cfg]
        code, log = run_cli(argv)
        self.assertEqual(code, 0, log)
        self.assertIn("fresh optimizer at lr 0.0001", log)
        (run,) = [p for p in qat.iterdir() if p.is_dir()]
        self.assertRegex(run.name, r"^causal12-qat-s362-")
        ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
        self.assertEqual((ck["mode"], ck["next_step"], ck["lr"]), ("qat", 3, 1e-4))
        self.assertEqual(ck["optimizer"]["param_groups"][0]["lr"], 1e-4)
        steps = {int(v["step"]) for v in ck["optimizer"]["state"].values()}
        self.assertEqual(steps, {3})  # optimizer reset at FP32 -> QAT: 3 updates, not 2 + 3
        self.assertTrue(ck["init_from"]["path"].endswith("best.pt"))
        self.assertEqual(sorted(ck["qat_cal"]["convs"]), sorted(ROLES))
        self.assertEqual([r["step"] for r in ck["val_history"]], [0, 2])  # val_every 2, as in training
        fp = train.load_best([fp32], "causal12")
        self.assertEqual(fp["_path"], ck["init_from"]["path"])
        # rerunning with more steps continues the QAT run instead of restarting from FP32
        code, log = run_cli([*argv, "--steps", 4])
        self.assertEqual(code, 0, log)
        self.assertIn(f"resumed {run.name} at step 3", log)
        # export --mode qat: QDQ graph, parity recorded
        out = self.tmp / "export"
        with contextlib.redirect_stdout(io.StringIO()) as elog:
            code = export.main(["--checkpoints", str(qat), "--out", str(out), "--mode", "qat"])
        self.assertEqual(code, 0, elog.getvalue())
        man = json.loads((out / "models.json").read_text())
        by_id = {m["id"]: m for m in man["models"]}
        self.assertEqual(by_id["causal12-qat"]["file"], "causal12-qat.onnx")
        self.assertTrue(by_id["causal12-qat"]["parity"]["ok"])
        self.assertLessEqual(by_id["causal12-qat"]["parity"]["mask_flip_fraction"], 1e-3)
        self.assertEqual(search.quantized_convs(onnx.load(str(out / "causal12-qat.onnx"))), set(SIX))

    def test_qat_rejects_wrong_width_cal(self):
        from speechlift import train
        cal = fixture_cal(self.tmp)
        cal["width"] = 24
        path = self.tmp / "bad.json"
        path.write_text(json.dumps(cal))
        with self.assertRaises(ValueError):
            train.load_qat_cal(path, "causal12")


if __name__ == "__main__":
    unittest.main()
