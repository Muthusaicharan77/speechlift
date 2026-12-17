# Build decisions (approved 2026-12-16)

Approved by the candidate before any code was written. Anything outside this list is a new question.

## Repo
- Name `speechlift`, public on GitHub, MIT licence for original code.
- Description: "Dialogue separation from a TV-style mix with listener-controlled gain, streaming in
  real time on a Raspberry Pi 5 (Python + C++/ONNX Runtime)."
- Push to `main` after each finished task. Never force-push or rewrite history.
- Data, checkpoints, archives, tokens and `.env` stay out of Git. DnR v2 (CC BY 4.0) and all other
  sources are credited in `docs/data.md`.

## Kaggle
- Claude drives Kaggle in its own Chrome tab on the candidate's account: private notebooks, the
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
- Terms, verification, secrets and account settings: the candidate only.

## Pi
- Disk: only 2.4 GB free at start. The candidate frees space before T1; keep local data within the
  spec's 2 GiB cap and raw archives off the Pi.
- The candidate installs `cmake libfftw3-dev libsndfile1-dev` with sudo.

## Claims
- Described as "a personal research project on simulated soundtrack mixes (DnR v2), with measured
  Raspberry Pi 5 results". Never as broadcast, production or Fraunhofer work.
- Real-time operation is claimed only if a configuration passes the T9 criteria.

## Done
- The spec's definition of done: unit tests, C++ parity test, local Docker smoke test, held-out
  tables and Pareto plot from real runs, 30-45 s demo.
- v1.0 is published even if results are weaker than hoped, reported honestly.
- Demo audio: a credited DnR v2 test clip (CC BY 4.0); if its source chain cannot be verified,
  LibriSpeech test-other speech over generated music/noise.
