# SpeechLift Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A mono 16 kHz dialogue separator with listener gain, trained on DnR v2 mixes on Kaggle, streamed in Python and C++/ONNX Runtime on a Raspberry Pi 5, with honest held-out quality and Pi timing results.

**Architecture:** One Python package `speechlift` (data prep, DSP, metrics, Torch models/training/export, ORT streaming, PTQ search, evaluation) plus a C++17 runner in `cpp/`. Heavy work (prep, training, QAT, Torch eval) runs as saved Kaggle notebook versions that chain outputs; the Pi does tests, PTQ, search, streaming, benchmarks and the report.

**Tech Stack:** Python 3.13, NumPy 2.2.6, SciPy 1.15.3, ONNX 1.20.1, ONNX Runtime 1.26.0, Optuna 4.5.0, SoundFile 0.13.1, PyArrow 21.0.0, Torch/torchaudio 2.8.0+cu126 (Kaggle only), C++17, CMake, FFTW3f, libsndfile, Docker, GitHub Actions.

**Spec:** `docs/spec.md` (every value not repeated here is taken from it verbatim). **Decisions:** `docs/decisions.md`.

## Global Constraints

- Test entry point: `.venv/bin/python -m unittest discover -s tests -v` (stdlib `unittest`, no pytest).
- Mono 16,000 Hz float32 throughout; STFT 320-point real FFT, hop 160, sqrt periodic Hann both ways, 161 bins.
- Pi: Python 3.13 CPU, pins from spec "Environment", installed with `--only-binary=:all:`; Kaggle: single T4, FP32, TF32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`).
- Seeds: 362 everywhere except bootstrap (PCG64 seed 363, 2000 draws).
- GPU: ≤20 GPU h total, ≤9 h per saved run, controlled exit at 8 h 30 min (decisions.md). Check quota before each run.
- Pi disk: local generated data ≤2 GiB; raw archives never on the Pi; stop if free space < 1 GB.
- Data, checkpoints, archives, secrets out of Git. Every result in `results/` comes from a logged run.
- Test clips stay unseen until `artifacts/frozen.json` exists (T9 freeze).
- Claims: "a personal research project on simulated soundtrack mixes (DnR v2), with measured Raspberry Pi 5 results"; real-time only if T9 criteria pass.
- Commit after each passing step; push `main` after each finished task; never force-push.

## Review Focus

1. **16-bit PCM WAV input** (the common format): both CLIs accept mono 16 kHz PCM_16/PCM_24 and float WAV, decode to float32, and zero gain reproduces the decoded samples exactly. Test added to Task 8 and Task 10.
2. **Output into a missing directory or onto the input path:** exit 2, input untouched, no partial file. Test added to Task 8.
3. **Large positive gain on loud input:** +12 dB writes float32 samples above 1.0 unchanged (no clipping, no wraparound), and the README says so. Test added to Task 8.
4. **Resume from a read-only mounted checkpoint dir** (Kaggle `/kaggle/input`): resume copies state and writes new checkpoints only to `--out`. Test added to Task 5.
5. **Interrupted prep run on Kaggle:** a crash after some packs are written leaves the previous `manifest.jsonl` and packs intact (writes go to `OUT/data.tmp-<pid>` then one rename). Test added to Task 3.

## Stops (wait for the candidate)

- **Before Task 1:** he frees ≥5 GB on the Pi and installs `cmake libfftw3-dev libsndfile1-dev`.
- **Kaggle steps (Tasks 2, 4, 7):** Claude drives them in Chrome (decisions.md); stop for him only on terms, verification, secrets or a budget overrun.
- **Task 12:** he records the demo.
- Any spec stop condition (both data recipes fail, licence unresolved, count shortfall), a deviation from the spec or decisions, or a fallback that also fails: stop and ask.

---

### Task 1: Environment, Pi lock and ORT smoke (spec T1, Pi)

**Files:** Create `speechlift/__init__.py`, `requirements/pi.lock`, `env/platforms.json`, `env/dpkg.txt`, `cpp/CMakeLists.txt`, `cpp/ort_smoke.cpp`, `notebooks/run.ipynb`, `LICENSE` (MIT), `tests/__init__.py`.

**Interfaces:** Produces `.venv`, `vendor/ort` (SDK, gitignored), CMake option `ORT_ROOT`, target `ort_smoke`; `notebooks/run.ipynb` with parameter cell `STAGE`, `SRC_ZIP`, `INPUTS` (dict of mount paths) and one command cell per stage (`prep`, `timing`, `train`, `qat`, `eval`) that only calls `python -m speechlift.*`.

- [ ] **Step 1:** `cpp/ort_smoke.cpp` prints `OrtGetApiBase()->GetVersionString()` and includes `<fftw3.h>` and `<sndfile.h>`; `CMakeLists.txt` fails configuration with a clear message when `ORT_ROOT/include/onnxruntime_cxx_api.h` is missing. Run `cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release` → expect failure.
- [ ] **Step 2:** Spec "Environment" Pi commands; fetch SDK exactly as spec T1, `sha256sum vendor/ort.tgz` must equal `34ff1c2d…be01a`; extract with `--strip-components=1`, then delete `vendor/ort.tgz` (disk). Build; `build/cpp/ort_smoke` prints `1.26.0`.
- [ ] **Step 3:** `pip freeze` → `requirements/pi.lock`; recreate `.venv` from the lock with `--only-binary=:all:`, rerun the import check. Write `env/platforms.json` (`{"pi": {"python": "3.13.x", "machine": "aarch64", "ort_sdk": "1.26.0", "ort_sdk_sha256": …}}`) and `dpkg-query -W` output for the five apt packages to `env/dpkg.txt`.
- [ ] **Step 4:** Commit, push.

### Task 2: Kaggle account and accelerator record (spec T2, Kaggle, Claude via Chrome)

**Files:** Modify `env/platforms.json` (`kaggle` key).

- [ ] **Step 1:** Settings page: record GPU quota used/total. Create private notebook `speechlift-run` (CPU), run `python -VV`, `df -h /kaggle/working`, `nvidia-smi || true`, `cat /etc/os-release`; record image name/digest from the notebook's environment panel; set environment to "Original" (pin).
- [ ] **Step 2:** Confirm T4 appears in the accelerator list (do not start it). Write values to `env/platforms.json`; commit, push. If Kaggle asks for terms or verification: stop for him.

### Task 3: Data, DSP and metric contracts (spec T3, Pi + Kaggle CPU)

**Files:** Create `speechlift/data.py`, `speechlift/dsp.py`, `speechlift/metrics.py`, `tests/test_data_metrics.py`, `docs/data.md`, `requirements/prep.lock`.

**Interfaces:**
- `data.mix(d: ndarray, b: ndarray, dbr_db: float) -> tuple[ndarray, ndarray, ndarray]` → `(x, d, b)` float32, `x == d + b` exactly, joint scale only if peak > 0.95.
- `data.stream_tar_parts(urls: list[str], md5s: list[str]) -> Iterator[tuple[str, bytes]]` regular files only; raises `data.IngestError` on MD5 mismatch, duplicate member, non-regular member, bad audio.
- `data.crop_rank_key(split: str, track_id: str, start: int | None) -> str` = SHA256 hex of `f"362|{split}|{id}|{'' if start is None else start}"`.
- `data.write_packs_atomic(out: Path, packs: dict[str, dict[str, ndarray]], manifest: list[dict]) -> None` writes to `out.parent / f"{out.name}.tmp-{pid}"`, then replaces `out` in one rename.
- `python -m speechlift.data prepare --source {dnr-v2,stem-mix} --out OUT/data` → `train.npz dev.npz test.npz challenge.npz manifest.jsonl` with the spec's array names, shapes and manifest fields.
- `dsp.stft(x: ndarray) -> ndarray complex64 [161, T]` and `dsp.istft(X, length: int) -> ndarray float32` with the spec's frame convention (frame starts −160, 0, 160, …, one zero hop each side); `dsp.WINDOW` sqrt periodic Hann(320).
- `metrics.si_sdr(ref, est) -> float | None`, `metrics.sdr(ref, est) -> float | None`: spec "Evaluation protocol" formulas, eps 1e-12, clip [−60, 60], `None` when reference RMS < 1e-5 (after centering for SI-SDR).

- [ ] **Step 1: Failing tests** in `tests/test_data_metrics.py`:
  - `test_mix_requested_ratio`: for dbr 0 → `10*log10(mean(d²)/mean(b²))` within 1e-5 dB of 0; `abs(x).max() <= 0.95` on a loud input.
  - `test_exact_stem_sum`: `abs(x - (d + b)).max() <= 1e-7`.
  - `test_duplicate_or_corrupt_tar`: in-memory tar with a duplicated member and a second with a truncated WAV → `IngestError`; a pre-existing manifest in `out` is byte-identical afterwards.
  - `test_split_source_disjoint`: manifest rows from a synthetic prepare share no `id`/source group across splits.
  - `test_si_sdr_silence`: zero reference → `None`; `si_sdr(r, r)` → `60.0`.
  - `test_stft_roundtrip`: `istft(stft(x), len(x))` equals `x` within 2e-6 for lengths 1, 159, 160, 161, 32001.
  - Review Focus 5 `test_prepare_interrupted_keeps_previous`: patch the npz writer to raise after the second pack; previous `out/manifest.jsonl` and `train.npz` unchanged, no `out` partials.
- [ ] **Step 2:** Run → FAIL (import errors).
- [ ] **Step 3:** Implement `mix`, metrics, `dsp`, `stream_tar_parts` (gzip over concatenated parts, `tarfile.open(mode="r|")`, MD5 per part while streaming), `write_packs_atomic`. Run → PASS. Commit.
- [ ] **Step 4:** Implement `prepare` for `dnr-v2` per spec T3 bullets 2–3 (resample_poly 160/441, 15 candidates of 4 s, RMS gates 0.003/0.001, 768/96/192 tracks, 2/1/1 clips, DBR draws, 10 GiB spool cap, 8 h projection abort after 2 GiB, one mirror retry) and `stem-mix` per bullet 4, and challenge packs per bullet 5 and "Evaluation protocol" (48 language backgrounds ranks 1–48, 32 singing ranks 49–80). Unit-test the selection helpers on synthetic data only; real archives run in Task 4.
- [ ] **Step 5:** `docs/data.md` (sources, revisions, MD5s, licences, split rules, fallback rule). Build the prep venv lock in Task 4's first session and commit `requirements/prep.lock`. Commit, push.

### Task 4: Run data prep on Kaggle (spec T4, Claude via Chrome)

- [ ] **Step 1:** `git archive --format=zip --output=speechlift-src.zip HEAD`; upload as private dataset `speechlift-src` (new version per stage). Notebook `speechlift-run`, `STAGE=prep`, accelerator None, internet On; Save & Run All.
- [ ] **Step 2:** Check log every 20–30 min. On primary failure the notebook runs `--source stem-mix` (spec rule); if both fail or a licence/count audit fails: **stop for him** with the exact shortfall.
- [ ] **Step 3:** Record version number, manifest SHA256, counts, pack sizes, data mode, fallback reason in `results/runs/prep/RUN.md`. Download `requirements/prep.lock` output and only `dev.npz` + `manifest.jsonl` to `artifacts/data/` (test/challenge stay on Kaggle until the freeze). Commit, push.

### Task 5: Models, training and timing (spec T5, Pi tests + Kaggle T4)

**Files:** Create `speechlift/models.py`, `speechlift/train.py`, `configs/experiment.json`, `tests/test_models.py`, `requirements/gpu.lock`.

**Interfaces:**
- `models.MaskNet(width: int, causal: bool)`, `.forward(z: Tensor[B,1,161,T]) -> Tensor[B,1,161,T]` (sigmoid), architecture per spec T5 bullet 2.
- `models.TasNet()`, `.forward(x: Tensor[B,1,N]) -> Tensor[B,N]` (torchaudio ConvTasNet with spec overrides, source 0).
- `models.Separator(net)`, `.forward(x: Tensor[B,N]) -> tuple[d_hat, b_hat]`, `b_hat = x - d_hat`; mask nets use `models.stft/istft` (Torch twins of `dsp`, same window/framing).
- `models.build(name: str) -> nn.Module` for `offline24, causal12, causal24, causal36, tasnet`.
- `train.batch_rng(step: int) -> np.random.Generator` = `Generator(PCG64(SeedSequence([362, step])))`.
- `train.save_checkpoint(path: Path, state: dict) -> None` (write `path.tmp`, fsync, `os.replace`); `train.load_latest(dirs: list[Path]) -> dict | None` (newest complete numbered checkpoint across dirs).
- CLI: `python -m speechlift.train --mode {timing,train,qat} [--model M] [--steps S] [--resume PATH] [--cal QAT_CAL] --data DATA --out OUT` printing run ID, `timing.csv` and checkpoint paths.
- `configs/experiment.json`: seed, widths, batch 8, AdamW (lr 1e-3, betas, eps 1e-8, wd 1e-4), clip 5, crop 2 s, val every 1000 on first 16 dev clips at 0 dB, steps 12000, qat steps 2000 lr 1e-4.

- [ ] **Step 1: Failing tests** (`unittest.skipUnless(torch available)`): `test_mask_shape`, `test_tasnet_nonmultiple_length` (32001 samples → output length 32001), `test_causal_forward_future_invariance` (perturb frames > t, mask[..., :t+1] unchanged), `test_checkpoint_resume` (interrupt after step k, resume, next batch and FP32 update equal to uninterrupted run within 1e-6), `test_crash_during_checkpoint_write` (raise inside `save_checkpoint` before replace → previous checkpoint loads, same next batch), Review Focus 4 `test_resume_from_readonly_dir` (resume dir chmod 0o555; new checkpoints appear only in `--out`).
- [ ] **Step 2:** Run on Pi — tests skip (no Torch on Pi, explicit skip message). Implement. Verification runs on Kaggle in Step 4.
- [ ] **Step 3:** Implement training per spec T5 bullet 3 (loss L1 dialogue + L1 background, best by mean SI-SDRi with earlier-step ties, latest/best/numbered checkpoints with model, optimizer, RNG, config, manifest hash, next step; 8 h 30 min controlled exit saves and stops) and `--mode timing` (30 warm-up + 100 timed synchronized steps per model incl. data; median, p95, peak memory to `timing.csv`). OOM fallback: microbatch 4×2 then 2×4, report it.
- [ ] **Step 4 (Kaggle):** quota check; new source version; `STAGE=timing` on T4: create GPU venv (spec commands), `pip freeze` → `gpu.lock`, run unit tests in GPU venv (must pass, no skips), then timing. Download `timing.csv`, `gpu.lock`; write `results/runs/timing/RUN.md`.
- [ ] **Step 5:** Compute the schedule from measured p95 + validation + 30 min/session against the remaining budget (≤20 h total, ≤9 h/run), applying the spec's cut order. Write it to `results/runs/schedule.md`. If even 3000 steps don't fit: **stop and ask**. Commit, push.

### Task 6: Cached causal step and ONNX export (spec T6)

**Files:** Modify `speechlift/models.py`; create `speechlift/export.py`, `tests/fixtures/causal12-fp32.onnx`; extend `tests/test_models.py`.

**Interfaces:**
- `MaskNet.step(z: Tensor[1,1,161,1], caches: list[Tensor]) -> tuple[Tensor, list[Tensor]]`, caches `c0..c3` `[1,C,161,2d]`, d = 1, 2, 4, 8, zero initial.
- ONNX graph I/O names: inputs `z, c0, c1, c2, c3`; outputs `mask, n0, n1, n2, n3`; opset 17, `dynamo=False`.
- `python -m speechlift.export --checkpoints DIR --out OUT/export` → `causal{12,24,36}-fp32.onnx` (completed widths) and `models.json`: `{"version": 1, "models": [{"id", "file", "width", "sha256", "nodes": {"stem": [..], "block1".."block4": [..], "head": [..]}}]}` (Conv node names by role).
- `export.make_fixture(path) -> str` deterministic untrained width-12 graph (seed 362), returns SHA256.

- [ ] **Step 1:** Failing `test_cached_vs_full` (100 seeded frames, widths 12/24/36, max diff 1e-5 incl. startup) and `test_export_trace` (ORT run of exported graph vs Torch step trace for 100 hops within 1e-5, `onnx.checker.check_model` passes).
- [ ] **Step 2:** Implement. Torch is not on the Pi, so both tests and `make_fixture` run in Task 7's Kaggle session; download `tests/fixtures/causal12-fp32.onnx` with its SHA256 and commit them.

### Task 7: Saved training/export runs (spec T7 part 1, Claude via Chrome)

- [ ] **Step 1:** Quota check vs schedule. Source version; attach prep output (train/dev only mounted for training). `STAGE=train` saved run(s), resuming from the previous version at 1000-step marks; export at end. Monitor every 20–30 min; stop runs that hang or exceed cap.
- [ ] **Step 2:** Download `edge-dev.zip` (FP32 graphs, fixture, dev pack, timing, hashes) to `artifacts/`; `results/runs/train-*/RUN.md` with version URLs, steps, selected checkpoints, env digest. Commit, push. Running GPU-hour total in `results/runs/schedule.md`.

### Task 8: Streaming Python reference and CLI (spec T8, Pi)

**Files:** Create `speechlift/stream.py`, `tests/test_stream.py`.

**Interfaces:**
- `stream.Stream(model_path: str)`: `.push(hop: ndarray[160] float32) -> ndarray` (shape `(0,)` or `(160,)`), `.finish() -> ndarray`, `.reset() -> None`. ORT CPU EP, 1 intra/1 inter thread, sequential, `ORT_ENABLE_ALL`.
- `stream.read_wav_checked(path) -> ndarray float32` raises `stream.WavContractError` (stereo, rate ≠ 16000, nonfinite, empty, unreadable).
- `stream.render(model, inp, out, gain_db: float) -> int` (0 or 2); `y = x + (10**(g/20) - 1) * d_hat`, g ∈ [−12, 12], float32 WAV, temp sibling + rename. CLI `python -m speechlift.stream --model FILE --input in.wav --output out.wav --gain-db G`.

- [ ] **Step 1: Failing tests:** `test_wola_identity` (spec signals and lengths, 2e-6), `test_reset_no_history` (two clips through one session with reset == fresh sessions), `test_fp32_fixture_trace` (100 hops vs T6 trace, 1e-5), `test_latency_320` (future impulse: first output after 320 input samples), `test_cli_errors` (stereo, 44.1 kHz, NaN, empty, gain 13 → exit 2, no output file), `test_zero_gain_bitexact`; Review Focus 1 `test_pcm16_input` (PCM_16 and PCM_24 accepted; zero gain equals `soundfile.read(..., dtype="float32")`); Review Focus 2 `test_output_missing_dir_or_same_as_input` (exit 2, input unchanged); Review Focus 3 `test_large_gain_no_clip` (+12 dB on loud input → samples > 1.0 written unchanged).
- [ ] **Step 2:** Run → FAIL. Implement. Run → PASS, plus 4 s clip full-causal vs streamed within 2e-5 after alignment. Commit, push.

### Task 9: PTQ, search, QAT and freeze (spec T9, Pi + Kaggle T4)

**Files:** Create `speechlift/search.py`, `tests/test_search.py`; extend `train.py` (`--mode qat`) and `export.py`.

**Interfaces:**
- `python -m speechlift.search ptq|sweep|freeze` with the spec's arguments.
- `search.quantize_width(model_entry: dict, cal: CalibrationDataReader, signed: bool, nodes: list[str], out: Path) -> Path`.
- `search.pareto_front(points: list[dict]) -> list[str]` (keys `id`, `si_sdri`, `rtf`; maximize/minimize; ties by `id`).
- `search.verify_artifact(path: Path, sha256: str) -> None` raises `search.ArtifactHashError`.
- `search.bench(model: Path, wav: ndarray, reps=3) -> dict` (`rtf`, `p50`, `p95`, `p99`, `bytes`, `peak_rss`, `kernels`, `governor`, `temp_c`, `load`), run in a fresh process under `taskset -c 3`.
- `artifacts/frozen.json`: default deployment, full-INT8, width-matched FP32, QAT status, all hashes, test seeds.

- [ ] **Step 1:** Failing `test_quant_nodes_by_policy` (full PTQ quantizes exactly the six Conv sites), `test_pareto_ties`, `test_frozen_artifact_hash`. Implement → PASS. Commit.
- [ ] **Step 2:** `ptq` per spec (16 groups, 1 s, round-robin DBR, 1600 dictionaries, S8S8 symmetric, zero points 0; U8U8 retry when S8S8 fails or loses > 1.0 dB). `sweep` (NSGAIIISampler pop 6 seed 362, queued all-FP32/all-INT8, 24 trials, scoring on the next 32 groups × 3 DBR). Bench per spec (pass = every RTF < 1 and pooled p99 < 10 ms). Stop if free disk < 1 GB.
- [ ] **Step 3:** `qat-cal.json` and QAT on Kaggle (Task 7 procedure, 2000 steps); download `qat.zip`; export + parity 2e-5; bench on Pi.
- [ ] **Step 4:** `freeze` per spec selection rule. Commit `artifacts/frozen.json` copy as `results/frozen.json`, push.

### Task 10: Native runner, Docker and CI (spec T10, Pi)

**Files:** Create `cpp/stream.hpp`, `cpp/stream.cpp`, `cpp/main.cpp`, `tests/test_cpp.py`, `Dockerfile`, `.github/workflows/ci.yml`; extend `cpp/CMakeLists.txt`.

**Interfaces:** `build/cpp/speechlift_cpp --model FILE --input in.wav --output out.wav --gain-db G [--bench]`, same contract and exit codes as Task 8; C read from `c0` metadata; FFTW plans and ORT buffers reused.

- [ ] **Step 1:** Failing `test_cpp_python_parity` (gains 0/+6/−6, odd lengths, FP32 ≤ 2e-5, INT8 ≤ 2e-4, zero gain exact), `test_cpp_errors` (corrupt header, stereo, 44.1 kHz, NaN, gain 13 → exit 2, no output), Review Focus 1 `test_cpp_pcm16_input`. Implement → PASS. Commit.
- [ ] **Step 2:** `--bench` with T9 format for frozen + FP32 pair → `artifacts/bench-cpp.json`.
- [ ] **Step 3:** Dockerfile on pinned `python:3.13.5-slim-bookworm@sha256:4c2cf991…7419`, entry `python -m speechlift.stream`, fixture SHA256 check; `docker build -t speechlift:spec .` and `docker run --rm speechlift:spec --help`; then `docker image rm speechlift:spec` (disk). CI per spec (checkout v4.2.2, setup-python v5.5.0, 3.13.5, x64 SDK SHA256, synthetic fixtures). Commit, push; check `gh run list` result.

### Task 11: Held-out evaluation and results (spec T11, Kaggle + Pi)

**Files:** Create `speechlift/evaluate.py`, `results/*`, `README.md`; extend tests.

**Interfaces:** `metrics.bootstrap_paired(a: dict[str, list[float]], b: dict[str, list[float]], draws=2000, seed=363) -> tuple[float, float, float]`; `evaluate.join_rows(left: list[dict], right: list[dict], keys=("id", "dbr")) -> list[dict]` raises `KeyError` on a missing row; CLIs `evaluate torch` and `evaluate report` per spec.

- [ ] **Step 1:** Failing `test_bootstrap_paired` (identical scores → (0, 0, 0)), `test_report_row_join`. Implement → PASS. Commit.
- [ ] **Step 2:** Only after `frozen.json` is committed: Kaggle `STAGE=eval` (Torch offline, TasNet, input, oracle rows), download `torch-eval.zip` and `edge-test.zip`; verify frozen hashes; Pi `evaluate report` → `results/quality.csv`, `results/pi.csv`, `results/pareto.svg`, language/singing/quiet-loud tables, `results/README.md`.
- [ ] **Step 3:** README per spec outline with the approved claim wording, data credits, limits; rerun `report` and confirm identical CSV/SVG hashes. Commit, push.

### Task 12: Demo (spec T12, him)

- [ ] **Step 1:** Claude prepares the credited DnR test clip (or the synthetic fallback), the three WAVs at shared playback gain, and the exact commands with measured C++ RTF. **Stop:** he records 30–45 s `demo.mp4` and reports its path.
- [ ] **Step 2:** Commit it if < 10 MB (else link), tag `v1.0`, push; check definition of done item by item; draft the `me.md` entry for his approval.
