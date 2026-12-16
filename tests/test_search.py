"""PTQ, search, bench and freeze (spec T9).

Pi .venv (onnx, onnxruntime, optuna, no Torch): the committed width-12 fixture graph and small
synthetic dev packs in the T3 layout. QAT tests need Torch and skip explicitly without it.
"""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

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
        # caches advance with the FP32 model: dict t+1's caches are the outputs of dict t
        for t in (0, 57, 98):
            out = sess.run(["n0", "n1", "n2", "n3"], dicts[t])
            for k in range(4):
                np.testing.assert_array_equal(out[k], dicts[t + 1][f"c{k}"])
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


if __name__ == "__main__":
    unittest.main()
