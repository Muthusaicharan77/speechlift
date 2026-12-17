# FP32 training run (Task 7, spec T7)

- Notebook: https://www.kaggle.com/code/arrydauror/speechlift-run (private), **Version 5**
  ("train 5x12000 nb@af2dd33 src@6102798"), scriptVersionId 384105205, 2026-12-17, accelerator GPU T4 x2
  (training uses one T4). Succeeded in 3,209.5 s.
- Version 4 (2026-12-17) failed after 19.4 s before any training: the saved run mounted the newest notebook
  output, not the one with the packs. The packs now come from the private dataset `arrydauror/speechlift-data`.
- Inputs: `speechlift-src` v3 = code at 6102798; `speechlift-data` (hashes in `../prep/RUN.md`). Training saw
  only train.npz, dev.npz and manifest.jsonl (copied to /tmp/sl-data).
- Image: gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf
- Environment: `env.lock` = `requirements/gpu.lock` plus onnxruntime 1.26.0 and its dependencies flatbuffers
  and packaging. `pip check`: no broken requirements.
- All five models ran the full 12,000 steps, seed 362, batch 8. Validation every 1,000 steps on 16 dev clips
  at 0 dB; the best checkpoint is the one with the highest validation SI-SDRi.

| model | run id | best step | best validation SI-SDRi (dB) | SI-SDRi at step 12,000 (dB) | training time (s) |
|---|---|---|---|---|---|
| offline24 | offline24-s362-20261217T105515Z | 11,000 | 5.17 | 5.12 | 506 |
| causal12 | causal12-s362-20261217T110344Z | 11,000 | 4.02 | 3.82 | 372 |
| causal24 | causal24-s362-20261217T110959Z | 11,000 | 4.18 | 4.15 | 500 |
| causal36 | causal36-s362-20261217T111822Z | 12,000 | 4.89 | 4.89 | 863 |
| tasnet | tasnet-s362-20261217T113249Z | 12,000 | 7.03 | 7.03 | 783 |

These are checkpoint-selection scores on 16 clips, not results: they move by more than 1 dB between
validations, and the best step was chosen on the same clips. Held-out results come from the evaluation run.

Files: `*-val.csv` (full curves), `models.json` (export index with ONNX SHA256), `SHA256SUMS` (the downloaded
`edge-dev.zip` contents, all verified on the Pi; ZIP SHA256
`4469cedaac5ee3662cde4826ea964192cefd2895b183cde50f5219c8430bbddb`). The ONNX graphs stay outside Git until
the freeze. Checkpoints (`best.pt`, `last.pt`) stay in the Version 5 output.
