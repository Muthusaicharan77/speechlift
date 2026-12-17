"""Second-round model: causality, streaming equality, large pack, batches, training and export."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from speechlift import bigpack, data

try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from speechlift import export_crn, models, train_crn


def track(tid, split="train", seconds=13, silent=()):
    rng = np.random.default_rng(int(tid))
    stems = {k: (0.1 * rng.standard_normal(seconds * 16000)).astype(np.float32) for k in ("speech", "music", "sfx")}
    for k in silent:
        stems["speech"][k * data.CLIP:(k + 1) * data.CLIP] = 0
    return data.Track(id=str(tid), split=split, sr=16000, stems=stems)


def pack(folder, n=4):
    bigpack.write(lambda want: iter([track(i) for i in range(1, n + 1)]), folder)
    return bigpack.load(folder)


class BigPackTest(unittest.TestCase):
    def test_keeps_valid_training_crops_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracks = [track(1), track(2, silent=(1,)), track(3, "test"), track(4, "dev")]
            asked = []
            report = bigpack.write(lambda want: (asked.extend(want(s, "9") for s in ("train", "dev", "test")),
                                                 iter(tracks))[1], Path(tmp))
            rows = bigpack.load(tmp)
        self.assertEqual(asked, [True, False, False])
        self.assertEqual((report["tracks"], report["crops"]), (2, 5))
        self.assertEqual(list(zip(rows["track"], rows["start"])),
                         [("1", 0), ("1", 64000), ("1", 128000), ("2", 0), ("2", 128000)])
        got = rows["d"][1] * rows["d_scale"][1]
        np.testing.assert_allclose(got, track(1).stems["speech"][64000:128000], atol=1e-5)


@unittest.skipIf(torch is None, "torch not installed")
class CrnTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_streaming_equals_whole_sequence_and_is_causal(self):
        for size in models.CRN.SIZES:
            net = models.CRN(size).eval()
            z = torch.log1p(torch.randn(2, 1, 161, 30).abs())
            with torch.no_grad():
                whole = net(z)
                caches, parts = net.initial_caches(2), []
                for t in range(30):
                    m, caches = net.step(z[..., t:t + 1], caches)
                    parts.append(m)
                changed = z.clone()
                changed[..., 20:] = 3.0
                other = net(changed)
            self.assertLess((torch.cat(parts, -1) - whole).abs().max().item(), 1e-5)
            torch.testing.assert_close(other[..., :20], whole[..., :20])
            self.assertGreater((other[..., 20:] - whole[..., 20:]).abs().max().item(), 1e-4)

    def test_every_band_sees_the_whole_spectrum(self):
        net = models.CRN("crn48").eval()
        z = torch.log1p(torch.randn(1, 1, 161, 3).abs()).requires_grad_()
        net(z)[0, 0, 150, 2].backward()
        self.assertGreater(z.grad[0, 0, :10, 2].abs().max().item(), 0)

    def test_batches_are_reproducible_and_mixed_as_drawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = pack(Path(tmp))
        a, b = train_crn.draw(rows, 7, 64), train_crn.draw(rows, 7, 64)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        d, bg = train_crn.mix(a, torch.device("cpu"))
        self.assertLessEqual((d + bg).abs().max().item(), 0.9501)
        both = ~(a["no_d"] | a["no_b"])
        got = 10 * torch.log10(d.square().mean(1) / bg.square().mean(1)).numpy()
        np.testing.assert_allclose(got[both], a["dbr"][both], atol=1e-2)
        self.assertTrue((d[torch.from_numpy(a["no_d"])] == 0).all())

    def test_loss_prefers_the_truth_and_survives_silence(self):
        d, b = 0.1 * torch.randn(2, 2, 16000)
        d[0] = 0
        est = (d + 0.05 * torch.randn_like(d)).requires_grad_()
        worse = train_crn.loss_fn(est, d, b)
        worse.backward()
        self.assertTrue(torch.isfinite(est.grad).all())
        self.assertLess(train_crn.loss_fn(d, d, b).item(), worse.item())

    def test_train_resume_export_and_stream(self):
        from speechlift import stream
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pack(tmp / "big")
            rng = np.random.default_rng(1)
            groups = np.repeat([f"g{i}" for i in range(50)], 1)
            np.savez(tmp / "dev.npz", d=0.1 * rng.standard_normal((50, 16000)), b=0.1 * rng.standard_normal((50, 16000)),
                     groups=groups, ids=groups)
            base = ["--model", "crn48", "--big", str(tmp / "big"), "--dev", str(tmp / "dev.npz"), "--steps", "2",
                    "--batch", "2", "--val-every", "1", "--device", "cpu"]
            self.assertEqual(train_crn.main([*base, "--out", str(tmp / "a")]), 0)
            full = torch.load(tmp / "a/crn48/latest.pt", weights_only=True)
            self.assertEqual([h["step"] for h in full["history"]], [1, 2])
            self.assertEqual(train_crn.main([*base, "--out", str(tmp / "b"), "--resume", str(tmp / "a")]), 0)
            path = tmp / "g.onnx"
            self.assertEqual(export_crn.main(["--checkpoint", str(tmp / "a/crn48/best.pt"), "--out", str(path)]), 0)
            sep = models.build("crn48").eval()
            sep.load_state_dict(torch.load(tmp / "a/crn48/best.pt", weights_only=True)["model"])
            x = (0.1 * rng.standard_normal(16000)).astype(np.float32)
            with torch.no_grad():
                want = sep(torch.from_numpy(x)[None])[0][0].numpy()
            got = stream.process(stream.Stream(str(path)), x)
        self.assertLess(np.abs(got - want).max(), 2e-5)


if __name__ == "__main__":
    unittest.main()
