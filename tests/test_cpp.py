"""Native runner against the Python reference (spec T10): same graph, same WAV contract, same exit codes.

Needs build/cpp/speechlift_cpp (or SPEECHLIFT_CPP=path); without it every test here skips with the build
command as the reason. With SPEECHLIFT_REQUIRE_CPP=1 (CI) a missing binary is a failure instead.

The 8-bit limit (2e-4) holds for the signals used here, not for every signal: the runner's FFT differs from
NumPy's in the last bits, and now and then a value on a rounding boundary lands one quantization step apart
and stays in the caches. The Python path does the same when its features change by one float32 ulp.

Synthetic signals, the committed width-12 fixture and PTQ graphs calibrated on synthetic packs only.
"""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from speechlift import data

try:
    import onnx
    import onnxruntime  # noqa: F401
    import soundfile as sf
    HAVE_RUNTIME = True
except ImportError:
    HAVE_RUNTIME = False

if HAVE_RUNTIME:
    from speechlift import bench, evaluate, search, stream
    from tests.test_search import FIXTURE, SIX, fixture_entry, make_dev

REPO = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("SPEECHLIFT_CPP", REPO / "build" / "cpp" / "speechlift_cpp"))
REQUIRED = os.environ.get("SPEECHLIFT_REQUIRE_CPP") == "1"
BUILD = ('cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release -DORT_ROOT="$PWD/vendor/ort" && '
         "cmake --build build/cpp --parallel 2")
SR = 16000
FP32_TOL, INT8_TOL = 2e-5, 2e-4


def setUpModule():
    missing = None if BINARY.is_file() else f"{BINARY} not built; run: {BUILD}"
    if not HAVE_RUNTIME:
        missing = "soundfile/onnx/onnxruntime not installed"
    if missing and REQUIRED:
        raise RuntimeError(f"SPEECHLIFT_REQUIRE_CPP=1 but {missing}")
    if missing:
        raise unittest.SkipTest(missing)


def mix(n: int, seed=5) -> np.ndarray:
    """Synthetic "dialogue" (gated harmonic tone) plus noise and a hum, 0 dB, peak at most 0.95."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    d = sum(np.sin(2 * np.pi * 140 * k * t + k) / k for k in range(1, 9)) * (np.sin(2 * np.pi * 1.5 * t) > -0.3)
    b = 0.3 * rng.standard_normal(n) + 0.5 * np.sin(2 * np.pi * 60 * t)
    return data.mix(d.astype(np.float32) + 1e-3, b.astype(np.float32), 0.0)[0]


def write(path, x, sr=SR, subtype="FLOAT", fmt="WAV"):
    sf.write(str(path), x, sr, subtype=subtype, format=fmt)


def read(path) -> np.ndarray:
    return sf.read(str(path), dtype="float32")[0]


def run(*args) -> subprocess.CompletedProcess:
    return subprocess.run([str(BINARY), *map(str, args)], capture_output=True, text=True, timeout=120)


def cpp(model, inp, out, gain=6) -> subprocess.CompletedProcess:
    return run("--model", model, "--input", inp, "--output", out, "--gain-db", gain)


def python(model, inp, out, gain=6) -> int:
    with contextlib.redirect_stderr(io.StringIO()):
        return stream.main(["--model", str(model), "--input", str(inp), "--output", str(out), "--gain-db", str(gain)])


class CppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._shared = tempfile.TemporaryDirectory()
        shared = Path(cls._shared.name)
        dev = search.load_dev(make_dev(shared / "dev.npz", 4))
        cal = search.CalibrationData(FIXTURE, search.calibration_clips(dev, n_groups=4), hops=50)
        cls.s8 = search.quantize_width(fixture_entry(), cal, True, SIX, shared / "s8.onnx")
        cls.u8 = search.quantize_width(fixture_entry(), cal, False, SIX, shared / "u8.onnx")

    @classmethod
    def tearDownClass(cls):
        cls._shared.cleanup()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def files(self, folder=None):
        return sorted(p.name for p in (folder or self.dir).iterdir())

    def test_cpp_python_parity(self):
        worst = {}
        graphs = {"fp32": (FIXTURE, FP32_TOL), "s8s8": (self.s8, INT8_TOL), "u8u8": (self.u8, INT8_TOL)}
        for n in (1, 159, 160, 161, 32001, 4 * SR):
            x = mix(n, seed=n)
            inp, a, b = (self.dir / f for f in ("in.wav", "cpp.wav", "py.wav"))
            write(inp, x)
            for name, (model, tol) in graphs.items():
                for gain in (0, 6, -6):
                    with self.subTest(graph=name, samples=n, gain=gain):
                        done = cpp(model, inp, a, gain)
                        self.assertEqual((done.returncode, done.stderr), (0, ""))
                        self.assertEqual(python(model, inp, b, gain), 0)
                        info = sf.info(str(a))
                        self.assertEqual((info.frames, info.samplerate, info.channels, info.format, info.subtype),
                                         (n, SR, 1, "WAV", "FLOAT"))
                        got, ref = read(a), read(b)
                        if gain == 0:
                            np.testing.assert_array_equal(got, x)
                            continue
                        err = float(np.abs(got - ref).max())
                        worst[name] = max(worst.get(name, 0.0), err)
                        self.assertLessEqual(err, tol)
                        if n > 161:  # the model changes the signal, so equality is not trivial
                            self.assertGreater(float(np.abs(got - x).max()), 1e-2)
        print("\n[T10] C++ vs Python waveform max error: " + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))

    def test_cpp_pcm16_input(self):
        x = mix(SR + 123)
        for subtype, fmt in (("PCM_16", "WAV"), ("PCM_24", "WAV"), ("PCM_16", "WAVEX"), ("FLOAT", "WAVEX")):
            with self.subTest(subtype=subtype, container=fmt):
                inp, out, ref = (self.dir / f for f in ("in.wav", "out.wav", "ref.wav"))
                write(inp, x, subtype=subtype, fmt=fmt)
                self.assertEqual(cpp(FIXTURE, inp, out, 0).returncode, 0)
                np.testing.assert_array_equal(read(out), read(inp))
                self.assertEqual(sf.info(str(out)).subtype, "FLOAT")
                self.assertEqual(cpp(FIXTURE, inp, out, 6).returncode, 0)
                self.assertEqual(python(FIXTURE, inp, ref, 6), 0)
                self.assertLessEqual(float(np.abs(read(out) - read(ref)).max()), FP32_TOL)

    def test_cpp_errors(self):
        x = mix(SR)

        def at(n, i, v):
            y = mix(n)
            y[i] = v
            return y
        cases = {
            "corrupt": lambda p: p.write_bytes(b"RIFF\x10\x00\x00\x00WAVEjunkjunkjunk"),
            "not audio": lambda p: p.write_text("hello"),
            "stereo": lambda p: write(p, np.stack([x, x], 1)),
            "rate44k": lambda p: write(p, x, sr=44100),
            "nan": lambda p: write(p, at(SR, 5000, np.nan)),
            "late inf": lambda p: write(p, at(2 * SR + 7, 2 * SR + 6, -np.inf)),
            "empty": lambda p: write(p, np.zeros(0, np.float32)),
            "pcm32": lambda p: write(p, x, subtype="PCM_32"),
            "flac": lambda p: write(p, x, subtype="PCM_16", fmt="FLAC"),
            "missing": lambda p: None,
        }
        folder = self.dir / "out"
        folder.mkdir()
        out = folder / "out.wav"
        for name, make in cases.items():
            with self.subTest(name):
                inp = self.dir / f"{name}.wav"
                make(inp)
                for gain in (6, 0):
                    done = cpp(FIXTURE, inp, out, gain)
                    self.assertEqual(done.returncode, 2, done.stderr)
                    self.assertTrue(done.stderr.startswith("error: "), done.stderr)
                    self.assertEqual(self.files(folder), [])
                self.assertEqual(python(FIXTURE, inp, out), 2)
        inp = self.dir / "ok.wav"
        write(inp, x)
        for gain in ("13", "-12.5", "nan", "inf", "", "6dB"):
            with self.subTest(gain=gain):
                self.assertEqual(cpp(FIXTURE, inp, out, gain).returncode, 2)
        self.assertEqual(cpp(self.dir / "none.onnx", inp, out).returncode, 2)
        for args in ((), ("--model", FIXTURE), ("--bogus", "1"), ("--model",)):
            with self.subTest(args=args):
                self.assertEqual(run(*args).returncode, 2)
        self.assertEqual(self.files(folder), [])
        # an existing output survives a rejected input
        out.write_bytes(b"keep")
        self.assertEqual(cpp(FIXTURE, self.dir / "nan.wav", out).returncode, 2)
        self.assertEqual(out.read_bytes(), b"keep")

    def test_cpp_truncated_file_matches_python(self):
        inp, out = self.dir / "in.wav", self.dir / "out.wav"
        write(inp, mix(SR))
        raw = inp.read_bytes()
        for cut in (2, 4001, 40000):
            with self.subTest(cut=cut):
                inp.write_bytes(raw[:-cut])
                code = python(FIXTURE, inp, self.dir / "ref.wav")
                self.assertEqual(cpp(FIXTURE, inp, out).returncode, code)
                if code == 0:
                    self.assertEqual(sf.info(str(out)).frames, sf.info(str(self.dir / "ref.wav")).frames)

    def test_cpp_bad_graph_leaves_nothing(self):
        inp, out = self.dir / "in.wav", self.dir / "out.wav"
        write(inp, mix(SR))
        bad = self.dir / "bad.onnx"
        bad.write_bytes(b"not a graph")
        out.write_bytes(b"keep")
        done = cpp(bad, inp, out)
        self.assertEqual(done.returncode, 1)
        self.assertIn("error: ", done.stderr)
        self.assertEqual(out.read_bytes(), b"keep")
        self.assertEqual(self.files(), ["bad.onnx", "in.wav", "out.wav"])

    def test_cpp_output_paths(self):
        inp = self.dir / "in.wav"
        write(inp, mix(SR))
        before = inp.read_bytes()
        os.symlink(inp, self.dir / "link.wav")
        (self.dir / "folder").mkdir()
        for out in (inp, self.dir / "folder" / ".." / "in.wav", self.dir / "link.wav", self.dir / "folder",
                    self.dir / "nope" / "out.wav"):
            with self.subTest(out=out.name):
                self.assertEqual(cpp(FIXTURE, inp, out).returncode, 2)
                self.assertEqual(inp.read_bytes(), before)
        self.assertEqual(self.files(), ["folder", "in.wav", "link.wav"])
        done = subprocess.run([str(BINARY), "--model", str(FIXTURE), "--input", "in.wav", "--output", "out.wav",
                               "--gain-db=-6"], cwd=self.dir, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.files(), ["folder", "in.wav", "link.wav", "out.wav"])

    def test_cpp_large_gain_no_clip(self):
        t = np.arange(2 * SR) / SR
        inp, out, ref = (self.dir / f for f in ("in.wav", "out.wav", "ref.wav"))
        write(inp, (0.95 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
        self.assertEqual(cpp(FIXTURE, inp, out, 12).returncode, 0)
        self.assertEqual(python(FIXTURE, inp, ref, 12), 0)
        self.assertGreater(float(np.abs(read(out)).max()), 1.0)
        self.assertLessEqual(float(np.abs(read(out) - read(ref)).max()), FP32_TOL)

    def test_cpp_help(self):
        done = run("--help")
        self.assertEqual(done.returncode, 0)
        for flag in ("--model", "--input", "--output", "--gain-db", "--bench"):
            self.assertIn(flag, done.stdout)

    def test_cpp_reset_and_hop_contract(self):
        """stream_check: after reset() a clip renders exactly as in a fresh session, and not without it."""
        done = subprocess.run([str(BINARY.with_name("stream_check")), str(FIXTURE)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    # ------------------------------------------------------------ bench

    def test_cpp_bench_format(self):
        """Native results carry the same keys as the Python bench, with consistent values."""
        x = mix(8000)
        res = bench.bench(self.s8, x, reps=2, warmup=5, profile_hops=20, native=BINARY)
        ref = bench.bench(self.s8, x, reps=2, warmup=5, profile_hops=20)
        self.assertEqual(sorted(res), sorted(ref))
        self.assertEqual(sorted(res["attempts"][0]), sorted(ref["attempts"][0]))
        self.assertEqual(sorted(res["kernels"]), sorted(ref["kernels"]))
        self.assertEqual(res["kernels"]["conv_kernels"], ref["kernels"]["conv_kernels"])  # same graph, same ORT
        for k in ("hops_per_rep", "input_s", "reps", "warmup_hops", "bytes", "cores", "governor", "pinning"):
            self.assertEqual(res[k], ref[k], k)
        self.assertEqual(len(res["rtfs"]), 2)
        self.assertEqual(res["rtf"], float(np.median(res["rtfs"])))
        self.assertTrue(0 < res["p50"] <= res["p95"] <= res["p99"])
        self.assertLess(res["p50"] * res["hops_per_rep"] / 1e3 / res["input_s"], 2 * max(res["rtfs"]))
        self.assertGreater(res["peak_rss"], 1 << 20)
        self.assertEqual(res["rt_pass"], bench.rt_pass(res["rtfs"], res["p99"]))

    def test_cpp_bench_contract(self):
        inp, out = self.dir / "in.wav", self.dir / "bench.json"
        write(inp, mix(1600), sr=44100)
        base = ("--bench", "--model", FIXTURE, "--input", inp, "--output", out)
        self.assertEqual(run(*base).returncode, 2)
        write(inp, mix(1600))
        for extra in (("--reps", "0"), ("--warmup", "-1"), ("--reps", "x"), ("--profile-hops", "0")):
            with self.subTest(extra):
                self.assertEqual(run(*base, *extra).returncode, 2)
        self.assertEqual(run(*base[1:], "--gain-db", 6, "--reps", 2).returncode, 2)  # bench option without --bench
        self.assertEqual(self.files(), ["in.wav"])

    def test_cpp_failed_bench_leaves_nothing(self):
        """Also when ORT has already opened its profile: a graph that does not load, and one that loads but
        is no step graph."""
        inp, out = self.dir / "in.wav", self.dir / "o.json"
        write(inp, mix(1600))
        (self.dir / "bad.onnx").write_bytes(b"not a graph")
        c0 = onnx.helper.make_tensor_value_info("c0", onnx.TensorProto.FLOAT, [1, 12, 161, 2])
        n0 = onnx.helper.make_tensor_value_info("n0", onnx.TensorProto.FLOAT, [1, 12, 161, 2])
        graph = onnx.helper.make_graph([onnx.helper.make_node("Relu", ["c0"], ["n0"])], "g", [c0], [n0])
        onnx.save(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=8),
                  str(self.dir / "other.onnx"))
        for model in ("bad.onnx", "other.onnx"):
            for extra in (("--profile-hops", 5), ("--reps", 1)):
                with self.subTest(model=model, extra=extra):
                    done = run("--bench", "--model", self.dir / model, "--input", inp, "--output", out, *extra)
                    self.assertEqual(done.returncode, 1, done.stderr)
                    self.assertEqual(self.files(), ["bad.onnx", "in.wav", "other.onnx"])
        done = run("--bench", "--model", FIXTURE, "--input", inp, "--output", out, "--profile-hops", 5)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.files(), ["bad.onnx", "in.wav", "o.json", "other.onnx"])

    def test_bench_cpp_command(self):
        """search bench-cpp times the frozen deployment and its FP32 pair; evaluate reads the file."""
        dev = make_dev(self.dir / "dev.npz", 2)
        graphs = {"causal12-88888": self.s8, "causal12-fffff": FIXTURE}
        for tag, src in graphs.items():
            (self.dir / f"{tag}.onnx").write_bytes(Path(src).read_bytes())
        sha = {tag: search.sha256(p) for tag, p in graphs.items()}
        frozen = self.dir / "frozen.json"
        frozen.write_text(json.dumps({
            "default": {"tag": "causal12-88888", "graph_sha256": sha["causal12-88888"]},
            "fp32_pair": {"tag": "causal12-fffff", "graph_sha256": sha["causal12-fffff"]},
            "dev": {"sha256": search.sha256(dev)}, "artifacts": {f"{t}.onnx": h for t, h in sha.items()},
            "search_protocol": {"scoring": {"skip_groups": 1},
                                "bench": {"seconds": 0.5, "reps": 2, "warmup_hops": 5}}}))
        out = self.dir / "bench-cpp.json"
        argv = ["bench-cpp", "--frozen", str(frozen), "--dev", str(dev), "--binary", str(BINARY), "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(search.main(argv), 0)
        res = json.loads(out.read_text())
        self.assertEqual([(r["engine"], r["graph_id"], r["graph_sha256"]) for r in res],
                         [("C++", t, sha[t]) for t in graphs])
        self.assertEqual({(len(r["rtfs"]), r["input_s"], r["warmup_hops"]) for r in res}, {(2, 0.5, 5)})
        entries = [{"id": t, "row": t, "result": {"graph_sha256": h}} for t, h in sha.items()]
        rows = evaluate.native_rows(out, entries)
        self.assertEqual([r["status"] for r in rows], ["measured", "measured"])
        self.assertEqual(rows[1]["conv_kernel_types"], ";".join(res[1]["kernels"]["conv_kernel_types"]))
        # a changed graph is refused before anything is timed
        out.unlink()
        (self.dir / "causal12-fffff.onnx").write_bytes(b"changed")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(search.main(argv), 1)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
