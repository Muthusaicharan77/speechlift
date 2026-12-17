# Held-out evaluation (Task 11, spec T11)

- **Torch rows:** notebook speechlift-run **Version 7** ("eval frozen @dc4006a"), 2026-12-17, GPU T4 x2 (one
  used), succeeded in 258.5 s. Inputs: `speechlift-src` v5 = code at dc4006a with `results/frozen.json`
  (SHA256 `777d9bb0a06e74114cca52d64fa972bd26cbdbb0bda8efada1aaa9e3a50812e5`), `speechlift-data`, and the FP32
  checkpoints carried by Version 6. It scored the input, the oracle mask, Conv-TasNet and offline24.
- `run_steps` in that run's `meta.json` says 11,000 for offline24. That is wrong: only `best.pt` was carried
  over, so the total was read from it. The model ran 12,000 steps (`../train/offline24-val.csv`).
- **ONNX rows:** scored on the Pi with `python -m speechlift.evaluate report` (about 19 min). The test packs
  were first opened on the Pi after the freeze, and all four files match the hashes in `../prep/RUN.md`.
- The test set was scored for this frozen selection only. Nothing was tuned or selected afterwards.
