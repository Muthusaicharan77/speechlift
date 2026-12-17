# Native (C++) timing and the repeat measurement on the Pi (Task 10, spec T10)

- 2026-12-17, 14:35–14:37, code at b38c2d3, graphs of `results/frozen.json`, same protocol as the sweep
  (core 3, 3 × 30 s, DSP included, WAV I/O excluded). No undervoltage logged, system 98 % idle afterwards.

| graph | engine | median RTF | p99 per hop (ms) |
|---|---|---|---|
| causal36 INT8 (selected) | C++ | 0.0901 | 1.13 |
| causal36 INT8 (selected) | Python, control run | 0.1215 | 1.59 |
| causal36 FP32 | C++ | 0.1837 | 2.23 |
| causal36 FP32 | Python, control run | 0.2062 | 2.53 |

- **Discarded first attempt (13:24–13:36):** another program (a Chromium tab on a different core) slowed
  every graph (C++ FP32 +19 %, C++ INT8 +31 %, QAT graph +38 %; `discarded-*.json`), although the benchmark core itself
  stayed idle and at 2.4 GHz. The likely cause is shared memory bandwidth (not isolated further). The
  benchmark's load check only watches its own core, so it cannot detect this. The sweep (12:57–13:10) ran
  before that; the control runs at 14:36 reproduce its RTF within 3 % (p99 within about 5 %). The control runs are recorded only
  in the table above.
- C++ against Python output on 24 dev clips at ±6 dB (48 renders per graph): FP32 max difference 2.4e-7; INT8
  median 6e-8, max 4.8e-4, 2 of 48 above 2e-4 (quantization rounding flips, see `docs/decisions.md`). Repeated
  on the same clips with `scripts/parity_dev.py`, same numbers; per clip in `parity.csv`.
- `bench-cpp.json` here is the measured file with the local folder removed from two `model` paths, so its hash
  differs from the one in `results/hashes.json`.
