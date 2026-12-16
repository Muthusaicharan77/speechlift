"""Streaming reference and CLI (spec T8). Pi .venv only: NumPy, soundfile, onnxruntime, no Torch.

Synthetic seeded signals and the committed width-12 fixture only.
"""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from speechlift import dsp

try:
    import onnxruntime  # noqa: F401
    import soundfile as sf
    from speechlift import stream
    HAVE_RUNTIME = True
except ImportError as e:  # stream itself missing is a failure, not a skip
    if "speechlift" in str(e) or "stream" in str(e):
        raise
    HAVE_RUNTIME = False

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"
MODEL = FIXTURES / "causal12-fp32.onnx"
SR = 16000


def _signals(length: int):
    rng = np.random.default_rng(800 + length)
    sigs = {"constant": np.full(length, 0.5, np.float32),
            "silence": np.zeros(length, np.float32),
            "noise": (0.3 * rng.standard_normal(length)).astype(np.float32)}
    for p in (159, 160):
        if p < length:
            x = np.zeros(length, np.float32)
            x[p] = 1.0
            sigs[f"impulse{p}"] = x
    return sigs


def _write(path, x, sr=SR, subtype="FLOAT"):
    sf.write(str(path), x, sr, subtype=subtype, format="WAV")


def _full_causal(x):
    """Direct full causal reference: dsp.istft(dsp.stft(x) * masks), masks from the step graph over all frames."""
    st = stream.Stream(str(MODEL))
    X = dsp.stft(x)
    z = np.log1p(np.abs(X)).astype(np.float32)
    masks = np.stack([st.step(z[:, t]) for t in range(X.shape[1])], axis=1)
    return dsp.istft(X * masks, len(x))


@unittest.skipUnless(HAVE_RUNTIME, "soundfile/onnxruntime not installed")
class StreamTest(unittest.TestCase):
    def test_wola_identity(self):
        worst = 0.0
        for length in (1, 159, 160, 161, 32001):
            for name, x in _signals(length).items():
                st = stream.Stream(None)  # unit mask: WOLA analysis/synthesis only
                y = stream.process(st, x)
                self.assertEqual(y.dtype, np.float32)
                self.assertEqual(y.shape, x.shape, f"{name} {length}")
                err = float(np.abs(y - x).max())
                worst = max(worst, err)
                self.assertLessEqual(err, 2e-6, f"{name} length {length}")
        print(f"\n[T8] WOLA identity max error {worst:.3g}")

    def test_hop_contract(self):
        st = stream.Stream(None)
        with self.assertRaises(ValueError):
            st.push(np.zeros(159, np.float32))
        self.assertEqual(st.push(np.zeros(160, np.float32)).shape, (0,))
        self.assertEqual(st.push(np.zeros(160, np.float32)).shape, (160,))
        self.assertEqual(st.finish().shape, (160,))

    def test_reset_no_history(self):
        rng = np.random.default_rng(4)
        a = (0.3 * rng.standard_normal(3 * SR // 2 + 37)).astype(np.float32)
        b = (0.3 * rng.standard_normal(SR + 91)).astype(np.float32)
        fresh_a = stream.process(stream.Stream(str(MODEL)), a)
        fresh_b = stream.process(stream.Stream(str(MODEL)), b)
        st = stream.Stream(str(MODEL))
        got_a = stream.process(st, a)
        st.reset()
        got_b = stream.process(st, b)
        np.testing.assert_array_equal(got_a, fresh_a)
        np.testing.assert_array_equal(got_b, fresh_b)
        # History is real: without reset, clip b comes out different.
        st2 = stream.Stream(str(MODEL))
        stream.process(st2, a)
        self.assertGreater(float(np.abs(stream.process(st2, b) - fresh_b).max()), 1e-4)
        # Reset also zeroes the caches the graph carries.
        self.assertTrue(any(c.any() for c in st.caches))
        st.reset()
        self.assertTrue(all(not c.any() for c in st.caches))

    def test_fp32_fixture_trace(self):
        trace = np.load(FIXTURES / "causal12-trace.npz")
        st = stream.Stream(str(MODEL))
        masks = np.stack([st.step(z) for z in trace["z"]])
        self.assertEqual(len(masks), 100)
        err = float(np.abs(masks - trace["mask"]).max())
        cache_err = max(float(np.abs(c.reshape(trace[f"n{k}"].shape) - trace[f"n{k}"]).max())
                        for k, c in enumerate(st.caches))
        print(f"\n[T8] fixture trace: mask {err:.3g}, cache {cache_err:.3g}")
        self.assertLessEqual(err, 1e-5)
        self.assertLessEqual(cache_err, 1e-5)

    def test_full_causal_vs_streamed(self):
        x = (0.3 * np.random.default_rng(9).standard_normal(4 * SR)).astype(np.float32)
        ref = _full_causal(x)
        got = stream.process(stream.Stream(str(MODEL)), x)
        self.assertEqual(got.shape, ref.shape)
        err = float(np.abs(got - ref).max())
        print(f"\n[T8] 4 s full causal vs streamed max error {err:.3g}")
        self.assertLessEqual(err, 2e-5)
        self.assertGreater(float(np.abs(got - x).max()), 1e-3)  # the mask does something

    def test_latency_320(self):
        base = np.zeros(4 * 160, np.float32)

        def first_block(x):
            st = stream.Stream(str(MODEL))
            fed = 0
            for h in range(4):
                out = st.push(x[160 * h:160 * (h + 1)])
                fed += 160
                if out.size:
                    return fed, out
            raise AssertionError("no output")

        avail, ref = first_block(base)
        self.assertEqual(avail, 320)
        # A future impulse (sample 320 onwards) never changes the first block ...
        for p in (320, 400, 639):
            x = base.copy()
            x[p] = 1.0
            n, out = first_block(x)
            self.assertEqual(n, 320)
            np.testing.assert_array_equal(out, ref)
        # ... while sample 319, inside the 20 ms buffer, does (through the mask).
        x = base.copy()
        x[319] = 1.0
        self.assertGreater(float(np.abs(first_block(x)[1] - ref).max()), 0.0)
        print("\n[T8] latency probe: first 160 samples available after 320 input samples")


@unittest.skipUnless(HAVE_RUNTIME, "soundfile/onnxruntime not installed")
class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rng = np.random.default_rng(21)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, inp, out, gain="6"):
        return stream.main(["--model", str(MODEL), "--input", str(inp), "--output", str(out), "--gain-db", str(gain)])

    def noise(self, n=SR + 123, scale=0.3):
        return (scale * self.rng.standard_normal(n)).astype(np.float32)

    def assert_no_output(self, out):
        self.assertFalse(Path(out).exists())
        leftovers = [p.name for p in Path(out).parent.iterdir() if p.name.startswith(".") or "tmp" in p.name]
        self.assertEqual(leftovers, [])

    def test_cli_ok(self):
        x = self.noise()
        inp, out = self.dir / "in.wav", self.dir / "out.wav"
        _write(inp, x)
        self.assertEqual(self.run_cli(inp, out, "6"), 0)
        info = sf.info(str(out))
        self.assertEqual((info.samplerate, info.channels, info.frames, info.subtype), (SR, 1, len(x), "FLOAT"))
        y, _ = sf.read(str(out), dtype="float32")
        d = stream.process(stream.Stream(str(MODEL)), x)
        expect = x + np.float32(10 ** (6 / 20) - 1) * d
        self.assertLessEqual(float(np.abs(y - expect).max()), 1e-6)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["in.wav", "out.wav"])

    def test_cli_errors(self):
        cases = {
            "stereo": lambda p: _write(p, np.zeros((SR, 2), np.float32)),
            "rate44k": lambda p: _write(p, self.noise(), sr=44100),
            "nan": lambda p: _write(p, np.where(np.arange(SR) == 5000, np.nan, 0.1).astype(np.float32)),
            "inf": lambda p: _write(p, np.where(np.arange(2 * SR + 7) == 17000, -np.inf, 0.1).astype(np.float32)),
            "empty": lambda p: _write(p, np.zeros(0, np.float32)),
            "corrupt": lambda p: p.write_bytes(b"RIFF\x10\x00\x00\x00WAVEjunkjunkjunk"),
        }
        for name, make in cases.items():
            with self.subTest(name):
                inp, out = self.dir / f"{name}.wav", self.dir / "out" / f"{name}-out.wav"
                out.parent.mkdir(exist_ok=True)
                make(inp)
                self.assertEqual(self.run_cli(inp, out, "6"), 2)
                self.assert_no_output(out)
                with self.assertRaises(stream.WavContractError):
                    stream.read_wav_checked(inp)
        inp, out = self.dir / "ok.wav", self.dir / "out" / "gain-out.wav"
        _write(inp, self.noise())
        for g in ("13", "-12.5", "nan"):
            with self.subTest(gain=g):
                self.assertEqual(self.run_cli(inp, out, g), 2)
                self.assert_no_output(out)
        self.assertEqual(self.run_cli(self.dir / "missing.wav", out, "6"), 2)
        self.assert_no_output(out)

    def test_read_wav_checked(self):
        x = self.noise()
        inp = self.dir / "in.wav"
        _write(inp, x)
        got = stream.read_wav_checked(inp)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, x)

    def test_zero_gain_bitexact(self):
        x = self.noise(scale=0.5)
        inp, out = self.dir / "in.wav", self.dir / "out.wav"
        _write(inp, x)
        self.assertEqual(self.run_cli(inp, out, "0"), 0)
        y, sr = sf.read(str(out), dtype="float32")
        self.assertEqual(sr, SR)
        np.testing.assert_array_equal(y, x)
        self.assertEqual(sf.info(str(out)).subtype, "FLOAT")

    def test_pcm16_input(self):
        x = self.noise(scale=0.4)
        for subtype in ("PCM_16", "PCM_24"):
            with self.subTest(subtype):
                inp, out = self.dir / f"in-{subtype}.wav", self.dir / f"out-{subtype}.wav"
                _write(inp, x, subtype=subtype)
                decoded, _ = sf.read(str(inp), dtype="float32")
                self.assertEqual(self.run_cli(inp, out, "0"), 0)
                y, _ = sf.read(str(out), dtype="float32")
                np.testing.assert_array_equal(y, decoded)
                self.assertEqual(sf.info(str(out)).subtype, "FLOAT")
                out6 = self.dir / f"out6-{subtype}.wav"
                self.assertEqual(self.run_cli(inp, out6, "6"), 0)
                self.assertEqual(sf.info(str(out6)).frames, len(x))

    def test_output_missing_dir_or_same_as_input(self):
        x = self.noise()
        inp = self.dir / "in.wav"
        _write(inp, x)
        before = inp.read_bytes()
        out = self.dir / "nope" / "out.wav"
        self.assertEqual(self.run_cli(inp, out, "6"), 2)
        self.assertFalse(out.parent.exists())
        for same in (inp, self.dir / "." / "in.wav"):
            self.assertEqual(self.run_cli(inp, same, "6"), 2)
            self.assertEqual(inp.read_bytes(), before)
        link = self.dir / "link.wav"
        os.symlink(inp, link)
        self.assertEqual(self.run_cli(inp, link, "6"), 2)
        self.assertEqual(inp.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["in.wav", "link.wav"])

    def test_large_gain_no_clip(self):
        t = np.arange(2 * SR) / SR
        x = (0.95 * np.sin(2 * np.pi * 220 * t) + 0.04 * self.rng.standard_normal(len(t))).astype(np.float32)
        inp, out = self.dir / "loud.wav", self.dir / "out.wav"
        _write(inp, x)
        self.assertEqual(self.run_cli(inp, out, "12"), 0)
        y, _ = sf.read(str(out), dtype="float32")
        d = stream.process(stream.Stream(str(MODEL)), x)
        expect = x + np.float32(10 ** (12 / 20) - 1) * d
        self.assertGreater(float(np.abs(expect).max()), 1.0)
        self.assertGreater(float(np.abs(y).max()), 1.0)
        self.assertLessEqual(float(np.abs(y - expect).max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
