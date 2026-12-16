# GPU timing run (Task 5, spec T5)

- Notebook: https://www.kaggle.com/code/arrydauror/speechlift-run, **Version 3** ("timing @361b9e0"), saved run,
  accelerator GPU T4 x2 (training uses one T4), internet on. Succeeded in 265.1 s.
- Inputs: private dataset `arrydauror/speechlift-src` v2 = code at 26a464f (Python code identical to 361b9e0;
  only the notebook differs); notebook output speechlift-run Version 2 (prep, dnr-v2). Training saw only
  train.npz, dev.npz and manifest.jsonl (copied to /tmp/sl-data).
- Image: gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf
  (the GPU image; the CPU prep image differs, see results/runs/prep/RUN.md).
- Environment lock: `requirements/gpu.lock` (torch 2.8.0+cu126, torchaudio 2.8.0+cu126). `pip check`: no broken requirements.
- Unit tests in the GPU venv on CPU tensors: 106 run, OK, 40 skipped, all for onnxruntime/optuna/soundfile-CLI
  tests (those packages are Pi-side; they pass in the Pi venvs). No Torch test skipped. Log: `unittest.log`.
- Run id timing-s362-20261216T211725Z. 30 warm-up + 100 timed updates per model, batch 8, crop 2 s, no
  micro-batch fallback needed. Validation = 16 dev clips at 0 dB. `timing.csv`:

| model | median s/update | p95 s/update | peak MiB | validation s |
|---|---|---|---|---|
| offline24 | 0.0400 | 0.0415 | 251 | 0.060 |
| causal12 | 0.0301 | 0.0316 | 164 | 0.043 |
| causal24 | 0.0408 | 0.0426 | 251 | 0.059 |
| causal36 | 0.0718 | 0.0752 | 373 | 0.098 |
| tasnet | 0.0622 | 0.0641 | 719 | 0.097 |
