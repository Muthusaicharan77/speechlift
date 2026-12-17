# Build decisions (approved 2026-12-16)

Approved by the owner before any code was written. Anything outside this list is a new question.

## Repo
- Name `speechlift`, public on GitHub, MIT licence for original code.
- Description: "Dialogue separation from a TV-style mix with listener-controlled gain, streaming in
  real time on a Raspberry Pi 5 (Python + C++/ONNX Runtime)."
- Push to `main` after each finished task. Never force-push or rewrite history.
- Data, checkpoints, archives, tokens and `.env` stay out of Git. DnR v2 (CC BY 4.0) and all other
  sources are credited in `docs/data.md`.

## Kaggle
- Claude drives Kaggle in its own Chrome tab on the owner's account: private notebooks, the
  source ZIP as a private input, saved (committed) runs, attaching earlier outputs.
- GPU budget: at most **20 GPU hours** for the whole project, **9 h per run** (8 h 30 min controlled
  exit). Quota checked before each run; stop and ask before exceeding 20 h. Weekly quota at start:
  0:58 of 30 h used.
- Accelerator: one T4. Internet on for data prep. Data prep on CPU.
- Checkpoints: chained as saved notebook outputs mounted into the next stage.
- Data packs: changed 2026-12-17 (approved): one private dataset `arrydauror/speechlift-data`, made from the
  prep output (notebook Version 2), because a saved run did not find the older output version.
- Only result files come to the Pi: metrics, logs, ONNX graphs, hashes, dev/test packs.
- If the budget runs short, the spec's cut order applies: 6000 updates for all five models, then
  defer causal36, then 3000 updates for the rest.
- Terms, verification, secrets and account settings: the owner only.

## Pi
- Disk: only 2.4 GB free at start. The owner frees space before T1; keep local data within the
  spec's 2 GiB cap and raw archives off the Pi.
- The owner installs `cmake libfftw3-dev libsndfile1-dev` with sudo.

## Claims
- Described as "a personal research project on simulated soundtrack mixes (DnR v2), with measured
  Raspberry Pi 5 results". Never as broadcast, production or company work.
- Real-time operation is claimed only if a configuration passes the T9 criteria.

## Done
- The spec's definition of done: unit tests, C++ parity test, local Docker smoke test, held-out
  tables and Pareto plot from real runs, 30-45 s demo.
- v1.0 is published even if results are weaker than hoped, reported honestly.
- Demo audio: a credited DnR v2 test clip (CC BY 4.0); if its source chain cannot be verified,
  LibriSpeech test-other speech over generated music/noise.

## Changes on 2026-12-17 (numerical checks)

- **QAT export parity (approved by the owner):** the spec's 2e-5 waveform limit stays the strict check. An
  export also passes if at most 0.1 % of mask values differ by more than 1e-6 (rounding-boundary flips) and
  the waveform error is at most 2e-3. Both numbers are recorded for every export.
- **INT8 C++/Python parity (build decision):** the 2e-4 limit is asserted on the test signals and is not
  loosened. It is not a general bound: in an unrecorded stress check 8 of 400 synthetic renders exceeded it (max 1.0e-3), because
  last-bit feature differences flip quantization rounding. The README must state this.
- **Peak RSS (build decision):** read from `VmHWM` of the worker process instead of `getrusage`, because
  `ru_maxrss` carries the parent's peak across `exec`.

## Second model round (approved by the owner on 2026-12-17)

- Reason: on listening to the demo, the owner found that the separated voice is distorted and the background
  barely reduced. Measured on that clip: 5.0 dB voice loss below 300 Hz, only 2.6 dB background reduction above
  3 kHz. The spec's network sees 4 frequency bins to each side and 0.3 s of past audio.
- The model design may differ from the spec: a streaming network with full-band view and longer memory. It must
  meet the T9 real-time criteria on the Pi 5. The first model stays in the README as the earlier version.
- At most 8 further GPU hours (inside the 20 h total).
- Selection uses development data only. The owner listens to development clips first; freezing and the held-out
  evaluation follow only if the owner finds them clearly better. The README states that the test set was used twice.
