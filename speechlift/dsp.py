"""WOLA framing shared by every later stage (Torch twin, streaming, C++).

Frame convention: 320-point real FFT, hop 160, sqrt periodic Hann for analysis and synthesis.
The signal gets one zero hop (160 samples) of padding on the left, so frame t starts at sample
160 * t - 160 (starts -160, 0, 160, ...). The right side gets one zero hop plus whatever completes
the last hop, giving ceil(L / 160) + 1 frames for a length-L signal. Every sample is covered by
exactly two frames, and the squared window sums to one over each overlapping pair.
"""

import numpy as np

N_FFT = 320
HOP = 160
N_BINS = N_FFT // 2 + 1

WINDOW = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def n_frames(length: int) -> int:
    return -(-length // HOP) + 1


def _padded_length(length: int) -> int:
    return (n_frames(length) - 1) * HOP + N_FFT


def stft(x: np.ndarray) -> np.ndarray:
    """Mono signal [L] -> complex64 spectrogram [161, ceil(L/160) + 1]."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("stft expects a mono 1-D signal")
    length = len(x)
    padded = np.zeros(_padded_length(length), np.float64)
    padded[HOP:HOP + length] = x
    t = n_frames(length)
    idx = np.arange(t)[:, None] * HOP + np.arange(N_FFT)[None, :]
    frames = padded[idx] * WINDOW.astype(np.float64)
    return np.fft.rfft(frames, axis=1).T.astype(np.complex64)


def istft(X: np.ndarray, length: int) -> np.ndarray:
    """Inverse of stft: overlap-add with the synthesis window, normalized by the summed squared window."""
    X = np.asarray(X)
    t = X.shape[1]
    if X.shape[0] != N_BINS or t != n_frames(length):
        raise ValueError(f"expected [{N_BINS}, {n_frames(length)}] for length {length}, got {X.shape}")
    w = WINDOW.astype(np.float64)
    frames = np.fft.irfft(X.T.astype(np.complex128), n=N_FFT, axis=1) * w
    total = _padded_length(length)
    out = np.zeros(total, np.float64)
    norm = np.zeros(total, np.float64)
    for i in range(t):
        out[i * HOP:i * HOP + N_FFT] += frames[i]
        norm[i * HOP:i * HOP + N_FFT] += w * w
    seg = slice(HOP, HOP + length)
    return (out[seg] / np.maximum(norm[seg], 1e-12)).astype(np.float32)
