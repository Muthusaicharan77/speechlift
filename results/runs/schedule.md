# GPU schedule (Task 5 Step 5, spec T5)

Budget (decisions.md): at most 20 GPU hours in total, at most 9 h per run, controlled exit at 8 h 30 min.

Estimate per model = 12,000 × p95 + 12 validations × validation time (from `timing/timing.csv`):

| model | 12,000 updates | QAT 2,000 updates |
|---|---|---|
| offline24 | 8.3 min | (FP32 only) |
| causal12 | 6.3 min | 1.1 min |
| causal24 | 8.5 min | 1.4 min |
| causal36 | 15.1 min | 2.5 min |
| tasnet | 12.8 min | (FP32 only) |
| **all five** | **51.1 min** | |

Plan (each session adds 30 min for setup, install and I/O):

| session | content | estimate |
|---|---|---|
| timing (done, V3) | tests + timing | 0.07 h measured |
| train | all five models, 12,000 updates each, sequential, checkpoints every 1,000; FP32 export | ≈ 1.4 h |
| QAT | 2,000 QAT updates for the selected causal model(s) | ≈ 0.6 h |
| eval | Torch evaluation on test and challenge packs | ≈ 1 h (not timed yet) |
| **planned total** | | **≈ 3.1 h of 20 h** |

**Cut order: none applied.** The full spec schedule (12,000 updates for all five architectures) fits a
single training session with > 7 h margin under the 9 h cap, so no reduction to 6,000 or 3,000 updates and
no deferral of causal36. The timing excludes checkpoint writes and data copy; the 30 min per session covers them.

## Executed (running GPU total)

| session | version | GPU time |
|---|---|---|
| timing | V3 | 265 s |
| train, failed on inputs | V4 | 19.4 s |
| train, five models | V5 | 3,209.5 s |
| QAT causal12 | V6 | 286.1 s |
| evaluation | V7 | 258.5 s |
| **total** | | **4,038.5 s = 1.12 h of 20 h** |
