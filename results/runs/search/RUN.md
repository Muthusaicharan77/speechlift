# PTQ and deployment sweep on the Pi (Task 9, spec T9)

- Raspberry Pi 5, 2026-12-17: `search ptq` (12:54–12:57), then `search sweep` (12:57:44–13:10:39), code at
  fec8ea6, models from the training run (`../train/models.json`).
- Sweep: 24 NSGA-III trials, 19 distinct configurations. Timing: one core (`taskset -c 3`), 3 × 30 s,
  DSP included, WAV I/O excluded.
- Conditions: governor `ondemand`, at most 58.4 °C, background load on the core at most 0.4 %, no retries.
  The kernel logged no undervoltage in the sweep window (it logged four short dips earlier that day).
- All 19 configurations met the real-time criteria (each RTF < 1, p99 < 10 ms per hop).

| configuration | dev SI-SDRi (dB) | median RTF | p99 per hop (ms) |
|---|---|---|---|
| causal12 FP32 | 4.851 | 0.0622 | 0.891 |
| causal12 INT8 | 4.845 | 0.0467 | 0.672 |
| causal24 FP32 | 5.068 | 0.1403 | 1.890 |
| causal24 INT8 | 5.028 | 0.0753 | 1.098 |
| causal36 FP32 | 5.645 | 0.2121 | 2.642 |
| causal36 INT8 | 5.679 | 0.1204 | 1.659 |

Pareto set: causal12-88888, causal12-fff88, causal24-88888, causal36-88888 (units: stem/head, block1–4;
8 = INT8, f = FP32). These are development-set scores, used for selection; they are not held-out results.
QAT trial: causal12, the fastest real-time full-INT8 graph (`qat-cal.json`).
