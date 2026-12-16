"""Torch models (spec T5): STFT mask nets, the Conv-TasNet baseline and the shared separator.

`stft`/`istft` are Torch twins of `speechlift.dsp` with the same framing: 320-point real FFT,
hop 160, sqrt periodic Hann both ways, frame starts -160, 0, 160, ..., one zero hop each side.
Every model estimates dialogue; the background estimate is always `x - d_hat`.
"""

import re

import torch
import torch.nn.functional as F
from torch import nn

from speechlift import dsp

N_FFT, HOP, N_BINS = dsp.N_FFT, dsp.HOP, dsp.N_BINS
DILATIONS = (1, 2, 4, 8)
MODELS = ("offline24", "causal12", "causal24", "causal36", "tasnet")
TASNET_ARGS = dict(num_sources=2, enc_kernel_size=32, enc_num_feats=128, msk_kernel_size=3,
                   msk_num_feats=64, msk_num_hidden_feats=128, msk_num_layers=6, msk_num_stacks=2,
                   msk_activate="sigmoid")


def _window(ref: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(dsp.WINDOW).to(device=ref.device, dtype=ref.real.dtype)


def stft(x: torch.Tensor) -> torch.Tensor:
    """Real [B, L] -> complex [B, 161, ceil(L/160) + 1], same framing as dsp.stft."""
    length = x.shape[-1]
    t = dsp.n_frames(length)
    total = (t - 1) * HOP + N_FFT
    padded = F.pad(x, (HOP, total - HOP - length))
    frames = padded.unfold(-1, N_FFT, HOP) * _window(x)  # [B, T, 320]
    return torch.fft.rfft(frames, dim=-1).transpose(-1, -2)


def istft(X: torch.Tensor, length: int) -> torch.Tensor:
    """Complex [B, 161, T] -> real [B, length]: weighted overlap-add, normalized by summed window^2."""
    t = X.shape[-1]
    if X.shape[-2] != N_BINS or t != dsp.n_frames(length):
        raise ValueError(f"expected [B, {N_BINS}, {dsp.n_frames(length)}] for length {length}, got {tuple(X.shape)}")
    w = _window(X)
    frames = torch.fft.irfft(X.transpose(-1, -2), n=N_FFT, dim=-1) * w  # [B, T, 320]
    total = (t - 1) * HOP + N_FFT

    def ola(f):  # [B, T, 320] -> [B, total]
        return F.fold(f.transpose(1, 2), (1, total), (1, N_FFT), stride=(1, HOP)).reshape(f.shape[0], total)

    out = ola(frames)
    norm = ola((w * w).expand(1, t, N_FFT))
    return out[:, HOP:HOP + length] / norm[:, HOP:HOP + length].clamp_min(1e-12)


class _Block(nn.Module):
    """x + ReLU(conv3x3(x)), frequency padding 1, time dilation d; causal pads 2d on the left only.

    The frequency padding lives in the Conv itself (padding=(1, 0)) so the cached step graph is
    Concat -> Conv with no Pad node; the state-dict keys are unchanged.
    """

    def __init__(self, width: int, dilation: int, causal: bool):
        super().__init__()
        self.dilation = dilation
        self.pad = (2 * dilation, 0) if causal else (dilation, dilation)
        self.conv = nn.Conv2d(width, width, 3, dilation=(1, dilation), padding=(1, 0))

    def forward(self, x, cache=None):
        """Whole sequence, or with `cache` one cached step (see step); called as a module either way so
        the exported Conv keeps its scope name /blocks.k/conv/Conv."""
        if cache is None:
            return x + torch.relu(self.conv(F.pad(x, self.pad)))
        window = torch.cat([cache, x], dim=-1)  # [1,C,161,2d+1]: valid dilated conv gives one frame
        return x + torch.relu(self.conv(window)), window[..., 1:]

    def step(self, x, cache):
        """x [1,C,161,1], cache [1,C,161,2d] (the previous 2d inputs) -> (out [1,C,161,1], new cache)."""
        return self(x, cache)


class MaskNet(nn.Module):
    """Log-magnitude [B,1,161,T] -> sigmoid mask [B,1,161,T].

    Submodules inp (stem, 1x1), blocks.0..3 (3x3) and out (head, 1x1) name the exported Conv nodes.
    """

    def __init__(self, width: int, causal: bool):
        super().__init__()
        self.width, self.causal = width, causal
        self.inp = nn.Conv2d(1, width, 1)
        self.blocks = nn.ModuleList(_Block(width, d, causal) for d in DILATIONS)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, z):
        h = self.inp(z)
        for block in self.blocks:
            h = block(h)
        return torch.sigmoid(self.out(h))

    def initial_caches(self) -> list[torch.Tensor]:
        """Zero history c0..c3 [1,C,161,2d], d = 1,2,4,8 (causal only)."""
        if not self.causal:
            raise ValueError("only a causal MaskNet has a cached step")
        p = self.inp.weight
        return [torch.zeros(1, self.width, N_BINS, 2 * d, dtype=p.dtype, device=p.device) for d in DILATIONS]

    def step(self, z, caches):
        """One hop: z [1,1,161,1], caches c0..c3 -> (mask [1,1,161,1], new caches n0..n3).

        Equal to the matching frame of forward() on the whole sequence, startup included.
        """
        if not self.causal:
            raise ValueError("only a causal MaskNet has a cached step")
        h = self.inp(z)
        new = []
        for block, cache in zip(self.blocks, caches):
            h, n = block(h, cache)
            new.append(n)
        return torch.sigmoid(self.out(h)), new


class TasNet(nn.Module):
    """torchaudio ConvTasNet with the spec overrides; [B,1,N] -> dialogue [B,N] (source 0)."""

    def __init__(self):
        super().__init__()
        from torchaudio.models import ConvTasNet
        self.net = ConvTasNet(**TASNET_ARGS)

    def forward(self, x):
        return self.net(x)[:, 0]


class Separator(nn.Module):
    """Mixture [B,N] -> (d_hat, b_hat), b_hat = x - d_hat."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        if isinstance(self.net, TasNet):
            d_hat = self.net(x.unsqueeze(1))
        else:
            X = stft(x)
            mask = self.net(torch.log1p(X.abs()).unsqueeze(1)).squeeze(1)
            d_hat = istft(mask * X, x.shape[-1])
        return d_hat, x - d_hat


def build(name: str) -> nn.Module:
    """Separator for one of offline24, causal12, causal24, causal36, tasnet."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; expected one of {', '.join(MODELS)}")
    if name == "tasnet":
        return Separator(TasNet())
    kind, width = re.fullmatch(r"(offline|causal)(\d+)", name).groups()
    return Separator(MaskNet(int(width), causal=kind == "causal"))


# ---------------------------------------------------------------- QAT (spec T9)

QAT_ROLES = {"stem": "inp", "block1": "blocks.0.conv", "block2": "blocks.1.conv", "block3": "blocks.2.conv",
             "block4": "blocks.3.conv", "head": "out"}


class FakeQuantConv2d(nn.Conv2d):
    """Conv2d whose input, weight and output pass through fixed per-tensor symmetric int8 fake
    quantization (scale from calibration, zero point 0, range -128..127). The same module serves the
    full and the cached step forms, so both share one quantizer per tensor. Parameters and state-dict
    keys are those of nn.Conv2d; the scales are plain floats (exported as QDQ constants)."""

    QMIN, QMAX = -128, 127

    def __init__(self, conv: nn.Conv2d, input_scale: float, weight_scale: float, output_scale: float):
        super().__init__(conv.in_channels, conv.out_channels, conv.kernel_size, stride=conv.stride,
                         padding=conv.padding, dilation=conv.dilation, groups=conv.groups,
                         bias=conv.bias is not None, padding_mode=conv.padding_mode,
                         device=conv.weight.device, dtype=conv.weight.dtype)
        self.load_state_dict(conv.state_dict())
        self.input_scale, self.weight_scale, self.output_scale = (float(input_scale), float(weight_scale),
                                                                  float(output_scale))

    def _fq(self, t, scale):
        return torch.fake_quantize_per_tensor_affine(t, scale, 0, self.QMIN, self.QMAX)

    def forward(self, x):
        y = self._conv_forward(self._fq(x, self.input_scale), self._fq(self.weight, self.weight_scale), self.bias)
        return self._fq(y, self.output_scale)


def fake_quantize(net: MaskNet, cal: dict) -> MaskNet:
    """Replace the Convs named in cal["convs"] (roles stem, block1..4, head) by FakeQuantConv2d, in place."""
    if int(cal.get("width", net.width)) != net.width:
        raise ValueError(f"calibration is for width {cal['width']}, model width is {net.width}")
    if cal.get("qmin", -128) != -128 or cal.get("qmax", 127) != 127 or cal.get("zero_point", 0) != 0:
        raise ValueError("QAT expects signed symmetric int8 calibration (-128..127, zero point 0)")
    for role, scales in cal["convs"].items():
        path = QAT_ROLES[role].split(".")
        parent = net
        for p in path[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        setattr(parent, path[-1], FakeQuantConv2d(getattr(parent, path[-1]), scales["input_scale"],
                                                  scales["weight_scale"], scales["output_scale"]))
    return net
