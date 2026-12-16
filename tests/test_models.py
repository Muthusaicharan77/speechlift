"""Torch models, STFT twin, training determinism and checkpoints (spec T5).

Synthetic seeded in-memory data and tiny temp packs only. Skipped explicitly when Torch is absent
(the Pi lock has no Torch); the Kaggle GPU venv runs these without skips, on CPU tensors.
"""

import contextlib
import csv
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from speechlift import data, dsp

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    import onnx
    import onnxruntime as ort
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False

if HAVE_TORCH:
    from speechlift import models, train
if HAVE_TORCH and HAVE_ORT:
    from speechlift import export

REPO = Path(__file__).resolve().parents[1]
CLIP = data.CLIP


def _wave(rng, n=CLIP):
    t = np.arange(n) / data.SR
    tone = 0.3 * np.sin(2 * np.pi * rng.uniform(100, 400) * t)
    return (tone + 0.05 * rng.standard_normal(n)).astype(np.float32)


def make_packs(root: Path, n_train=4, n_dev_groups=3) -> Path:
    """Tiny packs in the T3 layout: train ids group:start, dev ids group:start:dbr{+6|+0|-6}."""
    rng = np.random.default_rng(7)
    root.mkdir(parents=True, exist_ok=True)
    d_rows, b_rows, ids, groups = [], [], [], []
    for i in range(n_train):
        x, d, b = data.mix(_wave(rng), _wave(rng), 0.0)
        d_rows.append(d), b_rows.append(b), ids.append(f"tr{i}:0"), groups.append(f"tr{i}")
    np.savez(root / "train.npz", d=np.stack(d_rows), b=np.stack(b_rows), ids=np.array(ids),
             groups=np.array(groups))
    d_rows, b_rows, ids, groups = [], [], [], []
    for g in range(n_dev_groups):
        dd, bb = _wave(rng), _wave(rng)
        for dbr in data.DBRS:
            x, d, b = data.mix(dd, bb, dbr)
            d_rows.append(d), b_rows.append(b)
            ids.append(f"cv{g}:0:dbr{dbr:+.0f}"), groups.append(f"cv{g}")
    np.savez(root / "dev.npz", d=np.stack(d_rows), b=np.stack(b_rows), ids=np.array(ids),
             groups=np.array(groups))
    (root / "manifest.jsonl").write_text('{"id": "synthetic"}\n')
    return root


def tiny_config(path: Path, **over) -> Path:
    cfg = json.loads((REPO / "configs" / "experiment.json").read_text())
    cfg.update({"batch": 2, "val_every": 2, "val_clips": 2})
    cfg["timing"].update({"warmup": 1, "steps": 2})
    cfg.update(over)
    path.write_text(json.dumps(cfg))
    return path


def run_cli(argv, device="cpu") -> tuple[int, str]:
    """Spec: cloud tests run with CPU tensors inside the GPU venv, so the CLI is pinned to CPU."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = train.main([str(a) for a in argv] + ["--device", device])
    return code, out.getvalue()


def assert_states_close(case, a: dict, b: dict, tol=1e-6):
    case.assertEqual(sorted(a), sorted(b))
    for k in a:
        case.assertTrue(torch.allclose(a[k].float(), b[k].float(), atol=tol, rtol=0), k)


def flat_opt(state: dict) -> list:
    out = []
    for _, s in sorted(state["state"].items()):
        out.extend(s[k] for k in sorted(s))
    return out


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class StftTwinTest(unittest.TestCase):
    def test_stft_istft_match_dsp(self):
        rng = np.random.default_rng(1)
        for n in (1, 159, 32000, 32001):
            x = (0.5 * rng.uniform(-1, 1, n)).astype(np.float32)
            X = models.stft(torch.from_numpy(x)[None])[0].numpy()
            ref = dsp.stft(x)
            self.assertEqual(X.shape, ref.shape)
            np.testing.assert_allclose(X, ref, atol=1e-5, rtol=0)
            y = models.istft(torch.from_numpy(ref)[None], n)[0].numpy()
            np.testing.assert_allclose(y, dsp.istft(ref, n), atol=1e-5, rtol=0)
            self.assertEqual(y.shape, (n,))


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_mask_shape(self):
        z = torch.rand(2, 1, 161, 37)
        for causal in (False, True):
            m = models.MaskNet(12, causal)(z)
            self.assertEqual(m.shape, z.shape)
            self.assertTrue(bool(((m > 0) & (m < 1)).all()))

    def test_tasnet_nonmultiple_length(self):
        x = torch.randn(1, 1, 32001) * 0.1
        y = models.TasNet()(x)
        self.assertEqual(tuple(y.shape), (1, 32001))

    def test_causal_forward_future_invariance(self):
        z = torch.rand(1, 1, 161, 60)
        t = 30
        z2 = z.clone()
        z2[..., t + 1:] += torch.rand_like(z2[..., t + 1:])
        net = models.MaskNet(12, causal=True).eval()
        with torch.no_grad():
            a, b = net(z), net(z2)
        torch.testing.assert_close(a[..., :t + 1], b[..., :t + 1], atol=1e-6, rtol=0)
        self.assertFalse(torch.allclose(a[..., t + 1:], b[..., t + 1:]))
        off = models.MaskNet(12, causal=False).eval()
        with torch.no_grad():
            self.assertFalse(torch.allclose(off(z)[..., :t + 1], off(z2)[..., :t + 1]))

    def test_build_and_separator(self):
        x = torch.randn(2, 4000) * 0.1
        for name in models.MODELS:
            sep = models.build(name)
            d_hat, b_hat = sep(x)
            self.assertEqual(d_hat.shape, x.shape, name)
            torch.testing.assert_close(b_hat, x - d_hat, atol=0, rtol=0)
        self.assertEqual(models.build("causal36").net.width, 36)
        self.assertFalse(models.build("offline24").net.causal)
        with self.assertRaises(ValueError):
            models.build("causal7")


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class BatchTest(unittest.TestCase):
    def test_batch_rng_is_step_indexed_pcg64(self):
        a = train.batch_rng(5).integers(0, 1 << 30, 4)
        b = np.random.Generator(np.random.PCG64(np.random.SeedSequence([362, 5]))).integers(0, 1 << 30, 4)
        np.testing.assert_array_equal(a, b)

    def test_make_batch_deterministic_and_hop_aligned(self):
        with tempfile.TemporaryDirectory() as tmp:
            packs = train.load_packs(make_packs(Path(tmp)), val_clips=2)
        x1, d1, b1, info = train.make_batch(packs["train"], 3, batch=4, crop=32000, return_info=True)
        x2, d2, b2 = train.make_batch(packs["train"], 3, batch=4, crop=32000)
        np.testing.assert_array_equal(x1, x2)
        self.assertEqual(x1.shape, (4, 32000))
        np.testing.assert_array_equal(x1, d1 + b1)
        self.assertTrue(all(s % dsp.HOP == 0 and 0 <= s <= CLIP - 32000 for s in info["starts"]))
        self.assertTrue(set(info["dbrs"]) <= set(data.DBRS))
        x3, _, _ = train.make_batch(packs["train"], 4, batch=4, crop=32000)
        self.assertFalse(np.array_equal(x1, x3))

    def test_validation_rows_first_groups_at_0db(self):
        ids = np.array(["g1:0:dbr+6", "g1:0:dbr+0", "g1:0:dbr-6", "g0:5:dbr+6", "g0:5:dbr+0",
                        "g0:5:dbr-6", "g2:0:dbr+6", "g2:0:dbr+0", "g2:0:dbr-6"])
        groups = np.array([i.split(":")[0] for i in ids])
        self.assertEqual(train.validation_rows(ids, groups, 2), [1, 4])
        with self.assertRaises(ValueError):
            train.validation_rows(ids, groups, 4)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.data = make_packs(self.tmp / "data")
        self.cfg = tiny_config(self.tmp / "cfg.json")

    def tearDown(self):
        for p in self.tmp.rglob("*"):
            if p.is_dir():
                p.chmod(0o755)
        self.tmp.chmod(0o755)
        self._tmp.cleanup()

    def train_args(self, out, steps, *extra):
        return ["--mode", "train", "--model", "causal12", "--steps", steps, "--data", self.data,
                "--out", out, "--config", self.cfg, *extra]

    @staticmethod
    def run_dir(out: Path) -> Path:
        (d,) = [p for p in out.iterdir() if p.is_dir()]
        return d

    def load(self, path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def test_checkpoint_resume(self):
        code, log = run_cli(self.train_args(self.tmp / "a", 4))
        self.assertEqual(code, 0, log)
        full = self.run_dir(self.tmp / "a")
        self.assertTrue(full.name.startswith("causal12-s362-"))
        for name in ("step-000000.pt", "step-000002.pt", "step-000004.pt", "latest.pt", "best.pt"):
            self.assertTrue((full / name).exists(), name)
        rows = [json.loads(l) for l in log.splitlines() if l.startswith('{"step"')]
        self.assertEqual([r["step"] for r in rows], [0, 2, 4])
        with open(full / "val.csv") as f:
            self.assertEqual([int(r["step"]) for r in csv.DictReader(f)], [0, 2, 4])

        # interrupt after k=1 update via the controlled-exit path
        calls = {"n": 0}

        def time_up(*_args):
            calls["n"] += 1
            return calls["n"] > 1

        with mock.patch.object(train, "_time_up", time_up):
            code, log = run_cli(self.train_args(self.tmp / "b", 4))
        self.assertEqual(code, 0, log)
        self.assertIn("--resume", log)
        part = self.run_dir(self.tmp / "b")
        ck = self.load(part / "latest.pt")
        self.assertEqual(ck["next_step"], 1)
        self.assertTrue((part / "step-000001.pt").exists())
        self.assertEqual(train.load_latest([part])["next_step"], 1)

        code, log = run_cli(self.train_args(self.tmp / "b", 4, "--resume", part))
        self.assertEqual(code, 0, log)
        self.assertEqual([json.loads(l)["step"] for l in log.splitlines() if l.startswith('{"step"')], [2, 4])
        for step in (2, 4):
            a = self.load(full / f"step-{step:06d}.pt")
            b = self.load(part / f"step-{step:06d}.pt")
            self.assertEqual(a["next_step"], b["next_step"])
            assert_states_close(self, a["model"], b["model"])
            for x, y in zip(flat_opt(a["optimizer"]), flat_opt(b["optimizer"]), strict=True):
                self.assertTrue(torch.allclose(x.float(), y.float(), atol=1e-6, rtol=0))
            strip = lambda h: [{k: v for k, v in r.items() if k != "elapsed_s"} for r in h]  # noqa: E731
            self.assertEqual(strip(a["val_history"]), strip(b["val_history"]))
        self.assertEqual(self.load(full / "best.pt")["next_step"], self.load(part / "best.pt")["next_step"])

    def test_crash_during_checkpoint_write(self):
        out = self.tmp / "c"
        code, log = run_cli(self.train_args(out, 2))
        self.assertEqual(code, 0, log)
        rd = self.run_dir(out)
        before = train.load_latest([rd])
        self.assertEqual(before["next_step"], 2)
        sep = models.build("causal12")
        state = dict(before, next_step=3)
        with mock.patch.object(train.os, "replace", side_effect=RuntimeError("crash")):
            with self.assertRaises(RuntimeError):
                train.save_checkpoint(rd / "step-000003.pt", state)
        (rd / "step-000004.pt.tmp").write_bytes(b"partial")  # a crash that left a torn temp file
        self.assertFalse((rd / "step-000003.pt").exists())
        after = train.load_latest([rd])
        self.assertEqual(after["next_step"], 2)
        assert_states_close(self, after["model"], before["model"], tol=0)
        sep.load_state_dict(after["model"])
        packs = train.load_packs(self.data, val_clips=2)
        a = train.make_batch(packs["train"], after["next_step"], batch=2, crop=32000)
        b = train.make_batch(packs["train"], 2, batch=2, crop=32000)
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)

    def test_load_latest_skips_corrupt_and_picks_newest_across_dirs(self):
        code, log = run_cli(self.train_args(self.tmp / "d", 2))
        self.assertEqual(code, 0, log)
        rd = self.run_dir(self.tmp / "d")
        other = self.tmp / "other"
        other.mkdir()
        (other / "step-000009.pt").write_bytes(b"torn")
        self.assertEqual(train.load_latest([other, rd])["next_step"], 2)
        self.assertIsNone(train.load_latest([other]))
        self.assertIsNone(train.load_latest([rd], model="tasnet"))

    def test_resume_from_readonly_dir(self):
        code, log = run_cli(self.train_args(self.tmp / "ro", 2))
        self.assertEqual(code, 0, log)
        ro = self.tmp / "ro"
        rd = self.run_dir(ro)
        listing = sorted(p.relative_to(ro) for p in ro.rglob("*"))
        for p in [rd, ro]:
            p.chmod(0o555)
        try:
            code, log = run_cli(self.train_args(self.tmp / "new", 4, "--resume", ro))
        finally:
            for p in [ro, rd]:
                p.chmod(0o755)
        self.assertEqual(code, 0, log)
        self.assertEqual(sorted(p.relative_to(ro) for p in ro.rglob("*")), listing)
        nd = self.run_dir(self.tmp / "new")
        self.assertEqual(nd.name, rd.name)
        for name in ("step-000000.pt", "step-000002.pt", "step-000004.pt", "latest.pt", "best.pt", "val.csv"):
            self.assertTrue((nd / name).exists(), name)
        self.assertEqual(self.load(nd / "latest.pt")["next_step"], 4)

    def test_time_limit_saves_and_prints_resume(self):
        out = self.tmp / "t"
        code, log = run_cli(self.train_args(out, 4, "--time-limit-s", 0))
        self.assertEqual(code, 0, log)
        rd = self.run_dir(out)
        self.assertEqual(self.load(rd / "latest.pt")["next_step"], 0)
        self.assertIn(f"--resume {rd}", log)

    def test_device_flag_pins_cpu(self):
        code, log = run_cli(self.train_args(self.tmp / "dev", 0))
        self.assertEqual(code, 0, log)
        self.assertIn("device cpu\n", log)
        self.assertEqual(train._device("cpu").type, "cpu")
        self.assertEqual(train._device("auto").type, "cuda" if torch.cuda.is_available() else "cpu")

    def test_past_deadline_exits_with_checkpoint(self):
        past = time.time() - 10
        code, log = run_cli(self.train_args(self.tmp / "dl", 4, "--deadline-unix", past))
        self.assertEqual(code, 0, log)
        rd = self.run_dir(self.tmp / "dl")
        self.assertEqual(self.load(rd / "latest.pt")["next_step"], 0)
        self.assertTrue((rd / "step-000000.pt").exists())
        self.assertIn(f"--resume {rd}", log)
        self.assertIn("deadline", log)

    def test_deadline_env_var_and_flag_override(self):
        past, future = time.time() - 10, time.time() + 3600
        with mock.patch.dict(os.environ, {"SPEECHLIFT_DEADLINE_UNIX": str(past)}):
            code, log = run_cli(self.train_args(self.tmp / "env", 4))
            self.assertEqual(code, 0, log)
            self.assertEqual(self.load(self.run_dir(self.tmp / "env") / "latest.pt")["next_step"], 0)
            code, log = run_cli(self.train_args(self.tmp / "flag", 2, "--deadline-unix", future))
            self.assertEqual(code, 0, log)
            self.assertEqual(self.load(self.run_dir(self.tmp / "flag") / "latest.pt")["next_step"], 2)

    def test_time_up_takes_earlier_limit(self):
        now = time.monotonic()
        self.assertFalse(train._time_up(now, 3600, None))
        self.assertTrue(train._time_up(now, 3600, time.time() - 1))
        self.assertFalse(train._time_up(now, 3600, time.time() + 3600))
        self.assertTrue(train._time_up(now - 10, 5, time.time() + 3600))

    def test_timing_mode_writes_csv(self):
        out = self.tmp / "timing"
        code, log = run_cli(["--mode", "timing", "--data", self.data, "--out", out, "--config", self.cfg])
        self.assertEqual(code, 0, log)
        (path,) = list(out.rglob("timing.csv"))
        self.assertIn(str(path), log)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["model"] for r in rows], list(models.MODELS))
        for r in rows:
            self.assertEqual(int(r["timed_steps"]), 2)
            self.assertGreater(float(r["p95_s"]), 0)
            self.assertGreaterEqual(float(r["p95_s"]), float(r["median_s"]))
            self.assertGreater(float(r["val_s"]), 0)
            self.assertEqual(int(r["microbatch"]) * int(r["accumulation"]), 2)


# ---------------------------------------------------------------- T6: cached step and ONNX export

FIXTURES = REPO / "tests" / "fixtures"
ROLES = ("stem", "block1", "block2", "block3", "block4", "head")


def seeded_frames(n=100, seed=362) -> np.ndarray:
    """[n, 161] float32 log1p(|normal|) frames, the fixture trace input."""
    return np.log1p(np.abs(np.random.default_rng(seed).standard_normal((n, 161)))).astype(np.float32)


def ort_trace(path, frames, width):
    """Run a step graph over frames [T,161]; returns masks [T,161] and final caches."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    caches = [np.zeros((1, width, 161, 2 * d), np.float32) for d in (1, 2, 4, 8)]
    masks = []
    for z in frames:
        feed = {"z": z.reshape(1, 1, 161, 1), **{f"c{k}": c for k, c in enumerate(caches)}}
        mask, *caches = sess.run(["mask", "n0", "n1", "n2", "n3"], feed)
        masks.append(mask.reshape(161))
    return np.stack(masks), caches


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class CachedStepTest(unittest.TestCase):
    def test_cached_vs_full(self):
        frames = torch.from_numpy(seeded_frames())
        for width in (12, 24, 36):
            torch.manual_seed(362)
            net = models.MaskNet(width, causal=True).eval()
            with torch.no_grad():
                for m in net.modules():  # make sure every bias is on and nonzero
                    if isinstance(m, torch.nn.Conv2d):
                        self.assertIsNotNone(m.bias)
                        m.bias.add_(0.1)
                full = net(frames.T[None, None])[0, 0]  # [161, T]
                caches = net.initial_caches()
                self.assertEqual([tuple(c.shape) for c in caches],
                                 [(1, width, 161, 2 * d) for d in (1, 2, 4, 8)])
                self.assertTrue(all(bool((c == 0).all()) for c in caches))
                steps = []
                for t in range(frames.shape[0]):
                    mask, caches = net.step(frames[t].reshape(1, 1, 161, 1), caches)
                    self.assertEqual(tuple(mask.shape), (1, 1, 161, 1))
                    steps.append(mask.reshape(161))
            diff = (torch.stack(steps, dim=1) - full).abs().max().item()
            self.assertLessEqual(diff, 1e-5, f"width {width}")

    def test_offline_has_no_step(self):
        with self.assertRaises(ValueError):
            models.MaskNet(12, causal=False).initial_caches()


@unittest.skipUnless(HAVE_TORCH and HAVE_ORT, "torch or onnx/onnxruntime not installed")
class ExportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_export_trace(self):
        torch.manual_seed(5)
        net = models.MaskNet(24, causal=True).eval()
        path = self.tmp / "g.onnx"
        export.export_step(net, path)
        model = onnx.load(str(path))
        onnx.checker.check_model(model, full_check=True)
        self.assertEqual([i.name for i in model.graph.input], ["z", "c0", "c1", "c2", "c3"])
        self.assertEqual([o.name for o in model.graph.output], ["mask", "n0", "n1", "n2", "n3"])
        self.assertEqual({o.domain or "ai.onnx": o.version for o in model.opset_import}["ai.onnx"], 17)
        dims = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
                for v in list(model.graph.input) + list(model.graph.output)}
        self.assertEqual(dims["z"], [1, 1, 161, 1])
        self.assertEqual(dims["mask"], [1, 1, 161, 1])
        for k, d in enumerate((1, 2, 4, 8)):
            self.assertEqual(dims[f"c{k}"], [1, 24, 161, 2 * d])
            self.assertEqual(dims[f"n{k}"], [1, 24, 161, 2 * d])
        frames = seeded_frames()
        ref_masks, ref_caches = export.torch_trace(net, frames)
        masks, caches = ort_trace(path, frames, 24)
        self.assertLessEqual(np.abs(masks - ref_masks).max(), 1e-5)
        for a, b in zip(caches, ref_caches):
            self.assertLessEqual(np.abs(a - b).max(), 1e-5)

    def test_node_roles_cover_six_convs(self):
        torch.manual_seed(5)
        path = self.tmp / "g.onnx"
        export.export_step(models.MaskNet(12, causal=True).eval(), path)
        roles = export.node_roles(onnx.load(str(path)))
        self.assertEqual(tuple(roles), ROLES)
        names = [n for r in ROLES for n in roles[r]]
        convs = [n.name for n in onnx.load(str(path)).graph.node if n.op_type == "Conv"]
        self.assertEqual(len(convs), 6)
        self.assertEqual(sorted(names), sorted(convs))
        self.assertEqual(len(set(names)), 6)

    def test_make_fixture_is_deterministic(self):
        a, b = self.tmp / "a.onnx", self.tmp / "b.onnx"
        ha, hb = export.make_fixture(a), export.make_fixture(b)
        self.assertEqual(ha, hb)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        committed = json.loads((FIXTURES / "causal12-fp32.json").read_text())
        self.assertEqual(ha, committed["sha256"], "committed fixture differs from make_fixture output")

    def _fake_run(self, root, name, stamp, seed=0, best_step=1000, latest_step=None, mode="train"):
        """A run folder with best.pt at best_step and, if latest_step is given, latest.pt there."""
        torch.manual_seed(seed)
        sep = models.build(name)
        run_id = f"{name}-s362-{stamp}"
        run = root / run_id
        run.mkdir(parents=True)

        extra = {}
        if mode == "qat":  # T9 QAT checkpoints carry their calibration; plausible fixed scales here
            extra["qat_cal"] = {"width": sep.net.width, "qmin": -128, "qmax": 127, "zero_point": 0, "convs": {
                role: {"input_scale": 0.05, "output_scale": 0.05,
                       "weight_scale": float(sep.net.get_submodule(m).weight.abs().max()) / 127}
                for role, m in models.QAT_ROLES.items()}}

        def ck(step):
            return {"format": train.FORMAT, "mode": mode, "model_name": name, "run_id": run_id,
                    "next_step": step, "model": sep.state_dict(), **extra}
        train.save_checkpoint(run / "best.pt", ck(best_step))
        if latest_step is not None:
            train.save_checkpoint(run / "latest.pt", ck(latest_step))
        return sep.net

    def _export(self, ck, *extra):
        out = self.tmp / "export"
        with contextlib.redirect_stdout(io.StringIO()) as log, contextlib.redirect_stderr(io.StringIO()):
            code = export.main(["--checkpoints", str(ck), "--out", str(out), *extra])
        self.assertEqual(code, 0)
        return json.loads((out / "models.json").read_text()), out, log.getvalue()

    def test_export_cli(self):
        ck = self.tmp / "train"
        self._fake_run(ck, "causal12", "20261216T100000Z", seed=1)
        newest = self._fake_run(ck, "causal12", "20261216T120000Z", seed=2, best_step=4000, latest_step=6000)
        self._fake_run(ck, "offline24", "20261216T120000Z", seed=3)
        self._fake_run(ck, "causal24", "20261216T120000Z", seed=4)
        self._fake_run(ck, "causal36", "20261216T130000Z", seed=5, mode="qat")  # not a train checkpoint
        manifest, out, log = self._export(ck)
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["missing"], [{"id": "causal36", "run_steps": None}])
        by_id = {m["id"]: m for m in manifest["models"]}
        self.assertEqual(set(by_id), {"causal12", "causal24", "fixture-causal12"})
        self.assertTrue(by_id["fixture-causal12"]["fixture"])
        for m in manifest["models"]:
            self.assertEqual(export.sha256(out / m["file"]), m["sha256"])
            self.assertEqual(tuple(m["nodes"]), ROLES)
        self.assertEqual(by_id["causal12"]["file"], "causal12-fp32.onnx")
        self.assertEqual(by_id["causal24"]["width"], 24)
        self.assertEqual((by_id["causal12"]["best_step"], by_id["causal12"]["run_steps"]), (4000, 6000))
        self.assertEqual((by_id["causal24"]["best_step"], by_id["causal24"]["run_steps"]), (1000, 1000))
        self.assertIn("causal12: run causal12-s362-20261216T120000Z reached step 6000, best at step 4000", log)
        frames = seeded_frames(20)
        ref, _ = export.torch_trace(newest.eval(), frames)  # newest causal12 run was exported
        got, _ = ort_trace(out / "causal12-fp32.onnx", frames, 12)
        self.assertLessEqual(np.abs(got - ref).max(), 1e-5)

    def test_export_cli_min_step(self):
        ck = self.tmp / "train"
        self._fake_run(ck, "causal12", "20261216T100000Z", best_step=6000, latest_step=6000)
        self._fake_run(ck, "causal24", "20261216T100000Z", best_step=2000, latest_step=3000)
        manifest, _, _ = self._export(ck, "--min-step", "6000")
        self.assertEqual([m["id"] for m in manifest["models"]], ["causal12", "fixture-causal12"])
        self.assertEqual(manifest["missing"], [{"id": "causal24", "run_steps": 3000},
                                               {"id": "causal36", "run_steps": None}])

    def test_export_cli_qat_mode(self):
        ck = self.tmp / "qat"
        self._fake_run(ck, "causal24", "20261216T100000Z", mode="train")
        self._fake_run(ck, "causal24", "20261216T090000Z", seed=6, mode="qat")
        manifest, out, log = self._export(ck, "--mode", "qat")
        self.assertEqual([m["id"] for m in manifest["models"]], ["causal24-qat", "fixture-causal12"])
        self.assertEqual(manifest["models"][0]["file"], "causal24-qat.onnx")
        self.assertTrue(manifest["models"][0]["parity"]["ok"])
        self.assertIn("causal24-s362-20261216T090000Z", log)

    def test_export_cli_fails_on_divergence(self):
        ck = self.tmp / "train"
        self._fake_run(ck, "causal12", "20261216T100000Z")
        with mock.patch.object(export, "TOLERANCE", -1.0):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = export.main(["--checkpoints", str(ck), "--out", str(self.tmp / "x")])
            self.assertNotEqual(code, 0)


@unittest.skipUnless(HAVE_ORT, "onnx/onnxruntime not installed")
class FixtureTest(unittest.TestCase):
    """Runs without Torch: the committed fixture, its models.json entry and Torch trace."""

    def setUp(self):
        self.entry = json.loads((FIXTURES / "causal12-fp32.json").read_text())
        self.path = FIXTURES / self.entry["file"]

    def test_fixture_entry_and_hash(self):
        import hashlib
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), self.entry["sha256"])
        self.assertEqual(self.entry["width"], 12)
        self.assertIs(self.entry["fixture"], True)
        onnx.checker.check_model(onnx.load(str(self.path)), full_check=True)

    def test_fixture_node_roles(self):
        convs = [n.name for n in onnx.load(str(self.path)).graph.node if n.op_type == "Conv"]
        self.assertEqual(tuple(self.entry["nodes"]), ROLES)
        names = [n for r in ROLES for n in self.entry["nodes"][r]]
        self.assertEqual(len(convs), 6)
        self.assertEqual(sorted(names), sorted(convs))
        self.assertEqual(len(set(names)), 6)

    def test_fixture_matches_torch_trace(self):
        trace = np.load(FIXTURES / "causal12-trace.npz")
        np.testing.assert_array_equal(trace["z"], seeded_frames())
        masks, caches = ort_trace(self.path, trace["z"], 12)
        self.assertLessEqual(np.abs(masks - trace["mask"]).max(), 1e-5)
        for k, c in enumerate(caches):
            self.assertEqual(trace[f"n{k}"].dtype, np.float32)
            self.assertLessEqual(np.abs(c - trace[f"n{k}"]).max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
