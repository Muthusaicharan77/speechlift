"""Streaming reference and CLI (spec T8): the deployment path on the Pi and the numerical
reference the C++ runner must match.

    python -m speechlift.stream --model FILE --input in.wav --output out.wav --gain-db G

Streaming WOLA, the online form of `dsp.stft`/`dsp.istft` (320-point real FFT, hop 160, sqrt
periodic Hann both ways, frame starts -160, 0, 160, ..., one zero hop each side):

- `Stream.push(hop)` takes exactly 160 float32 samples. Frame t is the previous hop followed by
  this one (the first frame starts with the left zero hop). The frame is analysis-windowed, sent
  through a NumPy real FFT, the feature z = log1p(|X|) goes through the step graph, the mask
  multiplies X, and the normalized inverse FFT times the synthesis window is added into the
  previous frame's tail. Output block k (input samples 160k .. 160k+159) is complete once frame
  k+1 is in, so push returns shape (0,) for the first hop (that frame's first half is the
  discarded virtual hop) and 160 samples for every later one: the first 160 real samples are
  available after 320 input samples, then every 10 ms. Output sample n corresponds to input n.
- `finish()` pushes the right zero hop and returns the last 160 samples. `reset()` zeroes the
  input history, the overlap tail and all graph caches.
- `process(stream, x)` runs a whole signal: zero-pads the last partial hop, trims to len(x).

Precision mirrors dsp.stft/istft: framing and FFTs in float64, X and the mask product in
complex64, output float32. The overlap is divided by the summed squared window like istft.
`Stream(None)` uses a unit mask (WOLA only), for the identity check.

CLI and WAV contract: input is a WAV (WAV/WAVEX container) with subtype PCM_16, PCM_24 or FLOAT,
mono, 16000 Hz, at least one sample, every sample finite; it is decoded to float32. --gain-db must
be finite and in [-12, 12]. The output path must not resolve to the input and its folder must
exist. Any breach exits 2 with nothing created at the output path. Two bounded-memory passes:
pass 1 validates the whole file in blocks, pass 2 renders in blocks into a sibling temporary file
that is renamed over the output only on success (removed on failure). The remix is
y = x + (10**(g/20) - 1) * d_hat in float32, written as a float32 WAV of the same length and
rate, never clipped. At g == 0 the decoded input is copied unchanged (the model is not run), so
the output equals the decoded input bit for bit.
"""

import argparse
import math
import os
import sys
import tempfile
from collections import deque
from pathlib import Path

import numpy as np

from speechlift import dsp

SR = 16000
HOP, N_FFT, N_BINS = dsp.HOP, dsp.N_FFT, dsp.N_BINS
DILATIONS = (1, 2, 4, 8)
INPUTS = ["z", "c0", "c1", "c2", "c3"]
OUTPUTS = ["mask", "n0", "n1", "n2", "n3"]
GAIN_LIMIT = 12.0
SUBTYPES = ("PCM_16", "PCM_24", "FLOAT")
FORMATS = ("WAV", "WAVEX")
BLOCK = 100 * HOP  # samples per read block (1 s); a multiple of HOP

_W64 = dsp.WINDOW.astype(np.float64)
_NORM = _W64[:HOP] ** 2 + _W64[HOP:] ** 2  # summed squared window over one hop (== 1 up to round-off)


class WavContractError(ValueError):
    """Input or arguments outside the CLI contract (exit code 2)."""


def make_session(model_path, *, optimize=True, profile_prefix=None):
    """Deployment session: CPU EP, 1/1 threads, sequential, all graph optimizations.

    optimize=False disables graph optimizations (QDQ reference semantics, no fused int8 kernels);
    profile_prefix enables ORT profiling into files with that prefix (spec T9 kernel profile).
    """
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize
                                     else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if profile_prefix is not None:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile_prefix)
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


class Stream:
    """One streaming session; see the module docstring for the hop and alignment contract."""

    def __init__(self, model_path):
        self.session = None if model_path is None else make_session(model_path)
        if self.session is not None:
            shape = {i.name: i.shape for i in self.session.get_inputs()}
            width = int(shape["c0"][1])
            self._cache_shapes = [(1, width, N_BINS, 2 * d) for d in DILATIONS]
        else:
            self._cache_shapes = []
        self._z = np.zeros((1, 1, N_BINS, 1), np.float32)
        self._frame = np.zeros(N_FFT, np.float64)
        self._tail = np.zeros(HOP, np.float64)
        self._feed = {"z": self._z}
        self.reset()

    def reset(self) -> None:
        """Forget all history: input hop, overlap tail, graph caches, hop count."""
        self._frame[:] = 0.0
        self._tail[:] = 0.0
        self._hops = 0
        self.caches = [np.zeros(s, np.float32) for s in self._cache_shapes]

    def step(self, z) -> np.ndarray:
        """One graph step: feature z [161] -> mask [161] float32; advances the caches."""
        if self.session is None:
            return np.ones(N_BINS, np.float32)
        self._z[0, 0, :, 0] = z
        for k, c in enumerate(self.caches):
            self._feed[f"c{k}"] = c
        mask, *self.caches = self.session.run(OUTPUTS, self._feed)
        return mask.reshape(N_BINS)

    def push(self, hop) -> np.ndarray:
        """Exactly 160 float32 samples in; (0,) for the first hop after reset, else 160 samples out."""
        hop = np.asarray(hop)
        if hop.shape != (HOP,):
            raise ValueError(f"push expects exactly {HOP} samples, got shape {hop.shape}")
        f = self._frame
        f[:HOP] = f[HOP:]
        f[HOP:] = hop.astype(np.float32)
        X = np.fft.rfft(f * _W64).astype(np.complex64)
        mask = self.step(np.log1p(np.abs(X)))
        y = np.fft.irfft((X * mask).astype(np.complex128), n=N_FFT) * _W64
        out = (self._tail + y[:HOP]) / _NORM
        self._tail[:] = y[HOP:]
        self._hops += 1
        if self._hops == 1:  # first half of frame 0 is the discarded virtual hop
            return np.zeros(0, np.float32)
        return out.astype(np.float32)

    def finish(self) -> np.ndarray:
        """Flush the right zero hop: the last 160 samples (none if nothing was pushed)."""
        if self._hops == 0:
            return np.zeros(0, np.float32)
        return self.push(np.zeros(HOP, np.float32))


def process(stream: Stream, x) -> np.ndarray:
    """Whole signal through a stream: pad the last partial hop, flush, trim; output n <-> input n."""
    x = np.asarray(x, np.float32)
    n_hops = -(-len(x) // HOP)
    padded = np.zeros(n_hops * HOP, np.float32)
    padded[:len(x)] = x
    out = [stream.push(padded[i * HOP:(i + 1) * HOP]) for i in range(n_hops)]
    out.append(stream.finish())
    return np.concatenate(out)[:len(x)] if out else np.zeros(0, np.float32)


# ------------------------------------------------------------------ WAV contract and CLI

def validate_wav(path) -> int:
    """Pass 1: check the WAV contract over the whole file in blocks; returns the sample count."""
    import soundfile as sf
    try:
        info = sf.info(str(path))
    except Exception as e:  # missing, unreadable or corrupt header
        raise WavContractError(f"{path}: cannot read WAV: {e}") from None
    if info.format not in FORMATS:
        raise WavContractError(f"{path}: container {info.format}, expected WAV")
    if info.subtype not in SUBTYPES:
        raise WavContractError(f"{path}: subtype {info.subtype}, expected one of {', '.join(SUBTYPES)}")
    if info.channels != 1:
        raise WavContractError(f"{path}: {info.channels} channels, expected mono")
    if info.samplerate != SR:
        raise WavContractError(f"{path}: {info.samplerate} Hz, expected {SR}")
    count = 0
    try:
        for block in sf.blocks(str(path), blocksize=BLOCK, dtype="float32", always_2d=True):
            if block.shape[1] != 1:
                raise WavContractError(f"{path}: {block.shape[1]} channels, expected mono")
            if not np.isfinite(block).all():
                bad = count + int(np.flatnonzero(~np.isfinite(block[:, 0]))[0])
                raise WavContractError(f"{path}: nonfinite sample at index {bad}")
            count += len(block)
    except WavContractError:
        raise
    except Exception as e:
        raise WavContractError(f"{path}: cannot decode WAV: {e}") from None
    if count == 0:
        raise WavContractError(f"{path}: no samples")
    if info.frames != count:
        raise WavContractError(f"{path}: header says {info.frames} samples, decoded {count}")
    return count


def read_wav_checked(path) -> np.ndarray:
    """Whole contract-checked WAV as float32 [L]; raises WavContractError."""
    import soundfile as sf
    validate_wav(path)
    x, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return x[:, 0]


def check_gain(gain_db) -> float:
    g = float(gain_db)
    if not math.isfinite(g) or not -GAIN_LIMIT <= g <= GAIN_LIMIT:
        raise WavContractError(f"gain {gain_db} dB outside [-{GAIN_LIMIT:g}, {GAIN_LIMIT:g}]")
    return g


def check_output(inp, out) -> None:
    inp, out = Path(inp), Path(out)
    if out.resolve() == inp.resolve():
        raise WavContractError(f"output {out} is the input file")
    if not out.parent.is_dir():
        raise WavContractError(f"output folder {out.parent} does not exist")
    if out.is_dir():
        raise WavContractError(f"output {out} is a folder")


def _render_blocks(model, inp, dst, gain_db: float, total: int) -> None:
    """Pass 2: stream the input through the model into the open SoundFile dst."""
    import soundfile as sf
    blocks = sf.blocks(str(inp), blocksize=BLOCK, dtype="float32", always_2d=True)
    if gain_db == 0.0:  # y = x exactly: copy the decoded samples
        for block in blocks:
            dst.write(block[:, 0])
        return
    a = np.float32(10.0 ** (gain_db / 20.0) - 1.0)
    st = Stream(model)
    pending = deque()  # input hops waiting for their d_hat (one hop of delay)
    written = 0

    def emit(d):
        nonlocal written
        y = pending.popleft() + a * d
        n = min(HOP, total - written)
        dst.write(y[:n])
        written += n

    hop = np.zeros(HOP, np.float32)
    for block in blocks:
        x = block[:, 0]
        for i in range(0, len(x), HOP):
            part = x[i:i + HOP]
            hop[:len(part)] = part
            hop[len(part):] = 0.0
            d = st.push(hop)
            pending.append(hop.copy())
            if d.size:
                emit(d)
    emit(st.finish())
    if written != total:
        raise RuntimeError(f"rendered {written} samples, expected {total}")


def render(model, inp, out, gain_db: float) -> int:
    """Validate, render and atomically write out; returns 0, or 2 on a contract error."""
    import soundfile as sf
    out = Path(out)
    try:
        g = check_gain(gain_db)
        check_output(inp, out)
        if not Path(model).is_file():
            raise WavContractError(f"model {model} not found")
        total = validate_wav(inp)
    except WavContractError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    os.close(fd)
    try:
        with sf.SoundFile(tmp, "w", samplerate=SR, channels=1, subtype="FLOAT", format="WAV") as dst:
            _render_blocks(model, inp, dst, g, total)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="step graph (.onnx)")
    ap.add_argument("--input", required=True, help="mono 16 kHz WAV (PCM_16, PCM_24 or FLOAT)")
    ap.add_argument("--output", required=True, help="float32 WAV to write")
    ap.add_argument("--gain-db", required=True, type=float, help="dialogue gain in dB, -12 to 12")
    args = ap.parse_args(argv)
    return render(args.model, args.input, args.output, args.gain_db)


if __name__ == "__main__":
    sys.exit(main())
