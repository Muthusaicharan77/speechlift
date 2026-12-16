# Build spec: SpeechLift
For Fraunhofer-Gesellschaft Zentrale München, Research Associate - Deep Learning for Dialogue Enhancement (posting #362). Written 2026-12-16.

> **For the coding session:** save this spec as `docs/spec.md`. Use `superpowers:writing-plans` to turn it into the implementation plan, then `superpowers:executing-plans` or `superpowers:subagent-driven-development` to build it. At each task marked “who: him,” ask him and wait.

## Goal and definition of done

Build `speechlift`, a mono dialogue separator with a listener-controlled gain on the recovered dialogue. Train an offline STFT mask model, a causal counterpart, and a compact Conv-TasNet on the same simulated soundtrack mixes. Ship a file-streaming Python CLI and C++ runner, test their parity, and measure quality and speed on the Pi 5. Finish with `.venv/bin/python -m unittest discover -s tests -v`, the C++ parity test, a local Docker smoke test, the held-out tables and Pareto plot, and a 30–45 s screen recording. To claim real-time operation, a Pi configuration must clear the timing criteria in T9. Publish its measured quality even if it is the FP32 configuration.

## What changed from the plan

- Keep the official DnR v2 partitions and stream the archives on Kaggle CPU. Retain a repeatable, bounded subset at 16 kHz. DnR v3 ships ready-made evaluation audio, and generating its training audio requires collecting the source corpora. Run a matched-background language challenge with English LibriSpeech and German/Spanish MLS, and an injected-singing challenge with VocalSet. Label these as separate tests.
- Train a compact Conv-TasNet from scratch as the open architecture baseline. Bandit v2's published recipe uses eight A100s for 200 epochs, so the baseline uses the same clips and update budget as SpeechLift. Published Bandit numbers use a different protocol.
- Search channel width and which Conv layers use INT8 or FP32. ORT's documented INT4 path covers selected MatMul/Gather operators. Use static QDQ PTQ and one fake-quant fine-tune, and measure which graphs the Pi actually accelerates.
- Use CSV and JSON logs and save recoverable notebook outputs. Keep Docker and a GitHub Actions workflow for headless smoke tests.

## Checked facts

| Fact | Value | Source | Checked on |
|---|---|---|---|
| DnR v2 audio | 60 s mono 44.1 kHz WAV, 32-bit. Each ID has mix, speech, music, SFX and annotations. Official `tr/cv/tt` counts 3406/487/973. | [Zenodo](https://zenodo.org/records/6949108) | 2026-12-16 |
| DnR v2 bytes and licence | 11 gzip parts totaling 116.4 GB, around 200 GB unpacked. CC BY 4.0. Byte mirror revision `243c36f82ab9433b2f351ac43fe9ef94ef0c1b77` lists all 11 part names and original MD5s. | [DataCite](https://api.datacite.org/dois/10.5281/zenodo.6949108), [HF mirror](https://huggingface.co/datasets/Den4ikAI/DnR-v2/tree/243c36f82ab9433b2f351ac43fe9ef94ef0c1b77) | 2026-12-16 |
| DnR v3 release | CC BY-SA 4.0. 32 languages in multi. Recipe per variant is 6000/600/1200 60 s scenes. English/multi ready-made records supply validation and test. Vocals were removed from background stems. | [Recipe](https://github.com/kwatcharasupat/divide-and-remaster-v3/blob/main/dnr-v3/README.md), [English release](https://zenodo.org/records/12702476), [multi release](https://zenodo.org/records/12658755) | 2026-12-16 |
| Language data | LibriSpeech `test-other.tar.gz` 328 MB, CC BY 4.0. MLS CC BY 4.0. HF revision `2e83e61823b4c47dcbcb1980bb88601274127609` has German and Spanish `test-00000-of-00001.parquet`, with audio, speaker_id and id. | [LibriSpeech](https://www.openslr.org/12/), [MLS](https://www.openslr.org/94/), [HF](https://huggingface.co/datasets/facebook/multilingual_librispeech/tree/2e83e61823b4c47dcbcb1980bb88601274127609) | 2026-12-16 |
| Singing data | VocalSet 1.1 contains solo singing from 20 singers. `VocalSet11.zip` 2.1 GB, MD5 `0c09396242f946e7111ad7d8fc649b81`. CC BY 4.0. | [Zenodo](https://zenodo.org/records/1203819), [DataCite](https://api.datacite.org/dois/10.5281/zenodo.1203819) | 2026-12-16 |
| Backup speech | LibriSpeech train-clean-100/dev-clean/test-clean are 6.3 GB/337 MB/346 MB, CC BY 4.0. | [OpenSLR](https://www.openslr.org/12/) | 2026-12-16 |
| Backup music and effects | FMA small 7.2 GiB and metadata 342 MiB, licences by track. ESC-10 is a CC BY subset of ESC-50, with folds, source IDs and clip credits. | [FMA](https://github.com/mdeff/fma), [ESC](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) | 2026-12-16 |
| Kaggle CPU/GPU sessions | 12 h per saved CPU/GPU run, 20 GB saved under `/kaggle/working`. Previous notebook outputs can be inputs. Docs list two T4s as one accelerator option. The current notebook docs give 20 min interactive idle time. | [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) | 2026-12-16 |
| Bandit v2 defaults | 200 epochs, 2048 updates per epoch per GPU, batch 8 per GPU, 8 s crops, 8 A100s, 48 kHz. Paper Table IV reports median track SNR. | [DnR v3 paper §IV–V](https://arxiv.org/html/2407.07275v1) | 2026-12-16 |
| Conv-TasNet API | PyTorch Audio 2.8.0 provides noncausal `ConvTasNet`. Default encoder 16/512, mask kernel 3, features 128, hidden 512, layers 8, stacks 3, sigmoid. Override below. | [Tagged implementation](https://github.com/pytorch/audio/blob/v2.8.0/src/torchaudio/models/conv_tasnet.py) | 2026-12-16 |
| CUDA packages | Torch and torchaudio 2.8.0+cu126 have Linux x86_64 cp312 and cp313 wheels. | [Torch index](https://download.pytorch.org/whl/cu126/torch/), [Audio index](https://download.pytorch.org/whl/cu126/torchaudio/), [install docs](https://pytorch.org/get-started/previous-versions/) | 2026-12-16 |
| Pi numerical packages | NumPy 2.2.6 and SciPy 1.15.3 require Python ≥3.10 and have cp313 manylinux arm64 wheels. | [NumPy files](https://pypi.org/pypi/numpy/2.2.6/json), [SciPy files](https://pypi.org/pypi/scipy/1.15.3/json) | 2026-12-16 |
| Pi model packages | ONNX 1.20.1 uses cp312-abi3 on arm64 (Python ≥3.10 package metadata). ORT 1.26.0 has regular cp313 arm64 wheels (Python ≥3.11). Optuna 4.5.0 and pip 25.2 are pure-wheel packages. | [ONNX](https://pypi.org/pypi/onnx/1.20.1/json), [ORT](https://pypi.org/pypi/onnxruntime/1.26.0/json), [Optuna](https://pypi.org/pypi/optuna/4.5.0/json), [pip](https://pypi.org/pypi/pip/25.2/json) | 2026-12-16 |
| Prep packages | SoundFile 0.13.1 platform wheels bundle libsndfile. PyArrow 21.0.0 (Python ≥3.9) has cp312/cp313 manylinux x86_64 wheels. | [SoundFile](https://pypi.org/pypi/soundfile/0.13.1/json), [PyArrow](https://pypi.org/pypi/pyarrow/21.0.0/json) | 2026-12-16 |
| Export | Torch 2.8 legacy `torch.onnx.export(..., dynamo=False, opset_version=17)`. Its fake-quant symbolic emits QDQ for signed range −128 to 127. | [Export](https://docs.pytorch.org/docs/2.8/onnx.html), [symbolic](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/onnx/symbolic_opset13.py) | 2026-12-16 |
| ORT native SDK | Release v1.26.0 has `onnxruntime-linux-aarch64-1.26.0.tgz`, SHA256 `34ff1c2d0f12e2cf3d33a0c5f82e39792e1d581fbd6968fd7c30d173654be01a`. CI uses `onnxruntime-linux-x64-1.26.0.tgz`, SHA256 `1254da24fb389cf39dc0ff3451ab48301740ffbfcbaf646849df92f80ee92c57`. | [Release](https://github.com/microsoft/onnxruntime/releases/tag/v1.26.0), [C++ header](https://github.com/microsoft/onnxruntime/blob/v1.26.0/include/onnxruntime/core/session/onnxruntime_cxx_api.h) | 2026-12-16 |
| Quantization and search APIs | `quantize_static` supports QDQ, MinMax, selected nodes and QInt8 types. ORT's documented 4-bit workflow focuses on MatMul/Gather. Optuna's `NSGAIIISampler` accepts seed and population size (default 50). | [Tagged quantizer](https://github.com/microsoft/onnxruntime/blob/v1.26.0/onnxruntime/python/tools/quantization/quantize.py), [ORT guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), [Optuna](https://optuna.readthedocs.io/en/v4.5.0/reference/samplers/generated/optuna.samplers.NSGAIIISampler.html) | 2026-12-16 |
| Recipes and references | Dialog+ motivates dialogue extraction and remixing. ConcateNet motivates an out-of-domain check. Use the projection definition of SI-SDR. | [Dialog+](https://arxiv.org/abs/2112.09494), [ConcateNet](https://arxiv.org/abs/2408.08729), [SI-SDR](https://arxiv.org/abs/1811.02508) | 2026-12-16 |
| Container and CI | `python:3.13.5-slim-bookworm` manifest `sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419`. Actions checkout v4.2.2 and setup-python v5.5.0 are released. | [Docker Hub](https://hub.docker.com/_/python/tags?name=3.13.5-slim-bookworm), [checkout](https://github.com/actions/checkout/releases/tag/v4.2.2), [setup](https://github.com/actions/setup-python/releases/tag/v5.5.0) | 2026-12-16 |
| Kaggle allocation and driver | **unchecked.** T2 records actual quota, T4 availability, interpreter and image digest. T5 proves CUDA compatibility. | [Kaggle](https://www.kaggle.com/docs/notebooks) | Pending |
| End-to-end install and native linker | **unchecked.** T1 tests the Pi lock and C++ SDK. T3/T5 test cloud locks and codecs. | Release sources above | Pending |
| Archive transport, layout and usable sample counts | **unchecked.** T3 verifies gzip/tar, Parquet, singer paths, and licences and counts before freezing the manifests. | Dataset records above | Pending |
| Training speed | **unchecked.** Planning estimate 0.10–0.80 s/update. T5 measures each architecture on T4 including I/O. | Project estimate | Pending |
| Pi kernel fusion, numerical parity and speed | **unchecked.** T8–T10 test graph execution, CPU profiling, signal parity and deadlines. | [ORT quantization guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | Pending |

## Where things run

Pi 5 (Debian 13, aarch64, 8 GB) hosts coding, tests, PTQ, search, Python/C++ deployment and benchmarks. Kaggle CPU prepares the audio. One Kaggle T4 handles training, QAT and Torch evaluation. Use a private Kaggle notebook and private source ZIP input. Mount the prior saved version as input for each stage. Put checkpoints in `/kaggle/working/out` and extract mounted artifacts into writable storage for resume. The Pi needs only the export bundle, validation/test packs, logs and one demo clip. Cap local generated data at 2 GiB. Keep raw archives off the Pi.

## Steps only he can do

1. T2. Log into Kaggle, confirm available quota, upload the source ZIP privately when asked and create the notebook. Use its web UI. The public data reads require no API token. Store any account secret in Kaggle Secrets or the local environment.
2. T4 and T7. Start the designated saved CPU/GPU sessions and stop any duplicate or stalled run. Attach the exact saved output version when asked. Download requested artifact ZIPs to the Pi and report their paths. Repeat T7 for the QAT and final evaluation stages.
3. T12. Record the WAV gain demo with screen and audio capture. Report its local filename and the selected hardware result.

## Environment

Use Python 3.13 on the Pi (record the installed Debian patch level). CI uses 3.13.5. Kaggle uses the recorded original Python image, with CPython 3.12 or 3.13 depending on T2. Lock the observed minor and patch in `env/platforms.json`. T1, T3 and T5 generate separate exact transitive locks by freezing clean environments and commit them after recreating each venue from binary wheels. Keep Docker/shipping requirements to `requirements/pi.lock`. Record `dpkg-query` output for the Pi system packages.

```sh
sudo apt-get install g++ cmake libfftw3-dev libsndfile1-dev python3-venv
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: pip==25.2
.venv/bin/python -m pip install --only-binary=:all: numpy==2.2.6 scipy==1.15.3 onnx==1.20.1 onnxruntime==1.26.0 optuna==4.5.0
.venv/bin/python -m pip check
.venv/bin/python -c 'import numpy, scipy, onnx, onnxruntime, optuna; assert "CPUExecutionProvider" in onnxruntime.get_available_providers()'
```

On Kaggle, extract `speechlift-src.zip` from the attached source input to `/kaggle/working/speechlift` and run each shell command from that folder in a subprocess or shell cell. Keep a clean venv. The prep notebook stops after the first four commands. Subsequent runs install from the corresponding frozen lock instead of resolving again. CUDA index is an extra source in the GPU lock, and the Torch pins encode the CUDA build.

```sh
python -m venv /kaggle/working/sl-venv
/kaggle/working/sl-venv/bin/python -m pip install --only-binary=:all: pip==25.2
/kaggle/working/sl-venv/bin/python -m pip install --only-binary=:all: numpy==2.2.6 scipy==1.15.3 soundfile==0.13.1 pyarrow==21.0.0
/kaggle/working/sl-venv/bin/python -m pip check
/kaggle/working/sl-venv/bin/python -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 torchaudio==2.8.0+cu126 onnx==1.20.1
CUDA_VISIBLE_DEVICES=0 /kaggle/working/sl-venv/bin/python -c 'import torch, torchaudio; assert torch.cuda.is_available(); assert "T4" in torch.cuda.get_device_name(0); print(torch.zeros(1, device="cuda"))'
```

Use C++17 and release builds. T1 fetches the checked SDK release into `vendor/ort`, top-level SDK directory stripped, and configures `cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release -DORT_ROOT="$PWD/vendor/ort"`. Link to the SDK shared library with build RPATH and Debian's single-precision FFTW and libsndfile. New to him are stateful WOLA audio, SI-SDR and the CMake/ORT runner. Use the C++ header and the SI-SDR paper above for the relevant APIs, and start with the streaming identity test below. [CMake tutorial](https://cmake.org/cmake/help/latest/guide/tutorial/index.html)

## Global constraints

- Headless Linux. Pi Python 3.13 CPU. Single Kaggle T4 and full FP32 training with TF32 disabled.
- Mono 16,000 Hz throughout the experiment. Use local WAV files, headless processes and free compute.
- Limit saved work to 9 h per planned session, 20 GB output ceiling. Store data, checkpoints and secrets outside Git.
- Keep source credits, source and clip IDs, exact source revision and hashes, licence and edits in the manifest. Publish figures and code. Use generated tones/noise for the public demo if original material lacks a verified redistribution chain.
- Reserve test clips until model and deployment choices are frozen. Report the task as simulated soundtrack separation and disclose fallback data, sample rate and measured limits.

## Failure modes to test

1. Duplicate or corrupt tar member. Prep fails without replacing the prior manifest. T3.
2. A silent dialogue crop. SI-SDR records an exclusion, and the singing-only case still records leakage. T3.
3. A crash during checkpoint replacement. A previous complete checkpoint loads and replays the same next batch. T5.
4. Two clips streamed through the same session. Reset zeros DSP and all neural history. T8.
5. Stereo, wrong-rate or nonfinite WAV. Both CLIs exit 2 before creating output. T10.

## Repo layout

```text
README.md                          Reproduction and findings
LICENSE                            Licence of original code
.gitignore                         Local build, data and run artifacts
Dockerfile                         Headless Python runtime image
.github/workflows/ci.yml            Host tests, C++ parity and Docker smoke
docs/spec.md                       This spec
docs/data.md                       Acquisition, source credits and split decisions
env/platforms.json                 Resolved runtime and native versions
requirements/pi.lock               Pi/CI runtime and search package lock
requirements/prep.lock             Kaggle CPU prep lock
requirements/gpu.lock              Kaggle GPU training lock
configs/experiment.json            Seeds, widths and shared training settings
notebooks/run.ipynb                Stage and input paths, environment and command cells
speechlift/__init__.py             Package marker
speechlift/data.py                 Prep CLI, manifests, resampling, mixing
speechlift/dsp.py                  WOLA framing and overlap
speechlift/metrics.py              Per-clip metrics and paired intervals
speechlift/models.py               Offline and cached causal mask nets, baseline adapter
speechlift/train.py                Timing, training, QAT, checkpoints
speechlift/export.py               Torch export and graph contract
speechlift/stream.py               Streaming ORT, WAV renderer CLI
speechlift/search.py               PTQ, validation, runtime sweep and freeze
speechlift/evaluate.py             Paired evaluation, reports and plots
cpp/CMakeLists.txt                 Native targets and dependencies
cpp/stream.hpp                     Streaming separator interface
cpp/stream.cpp                     FFTW, WOLA and ORT C++ session
cpp/main.cpp                       WAV CLI
cpp/ort_smoke.cpp                  SDK link and version smoke
tests/test_data_metrics.py          Mixing, ingestion and scoring
tests/test_models.py                Torch architecture, cache and training resume
tests/test_stream.py                DSP, FP32/QDQ parity and CLI error cases
tests/test_search.py                Selection and artifact integrity
tests/test_cpp.py                   C++/Python integration
tests/fixtures/causal12-fp32.onnx    Untrained deterministic test graph
results/README.md                  Model IDs, device, timing settings and limitations
results/quality.csv                Held-out metrics and intervals
results/pi.csv                     Runtime and kernel measurements
results/pareto.svg                 Validation quality versus Pi real-time factor
```

## Tasks

Run every shell command from the repo root. Below, `P` denotes `.venv/bin/python` on Pi and `/kaggle/working/sl-venv/bin/python` on Kaggle. `OUT` denotes `/kaggle/working/out` on Kaggle and `artifacts` on Pi. The run notebook passes full mount paths as arguments. Build `speechlift-src.zip` from the tracked source with `git archive --format=zip --output=speechlift-src.zip HEAD`; the notebook takes explicit input paths for the source ZIP and saved outputs.

### T1 Environment and test entry points (who: agent, estimate 2 h, runs on Pi)
Create the initial repo, Pi lock, `env/platforms.json`, `notebooks/run.ipynb` and the `ort_smoke` target in `cpp/CMakeLists.txt` backed by `cpp/ort_smoke.cpp`.
- [ ] Create a smoke target that prints `OrtGetApiBase()->GetVersionString()` and checks FFTW/libsndfile headers. Run CMake without the SDK and expect configuration failure.
- [ ] Run Pi setup. Acquire the SDK with `curl -fL https://github.com/microsoft/onnxruntime/releases/download/v1.26.0/onnxruntime-linux-aarch64-1.26.0.tgz -o vendor/ort.tgz` after creating `vendor/ort`. Verify with `sha256sum vendor/ort.tgz` against Checked facts. Run `tar -xzf vendor/ort.tgz -C vendor/ort --strip-components=1`. Build with `cmake --build build/cpp --parallel 2` and run `build/cpp/ort_smoke`.
- [ ] Freeze and recreate the environment with `--only-binary=:all:`. Commit the lock and setup artifacts.
- Check. Imports pass. The native target prints `1.26.0`. Keep the shell environment isolated. On failure verify `uname -m`, Python ABI, `ldd` and SDK checksum before changing a pin.

### T2 Account and accelerator (who: him, estimate 0.5 h, runs on Kaggle)
- [ ] Open a private notebook and record the actual quota and available accelerator. Set the environment to Original after the first image is recorded.
- Check. Report the T4 availability, image URL/digest, `python -VV`, free scratch disk, and remaining GPU quota. Use CPU for the initial notebook.

### T3 Data, DSP and metric contracts (who: agent, estimate 6 h, runs on Pi and Kaggle CPU)
Create `data.py`, `metrics.py`, `dsp.py`, `tests/test_data_metrics.py`, `docs/data.md`. `mix(d, b, dbr_db)` consumes mono float32 arrays and returns `(x,d,b)` after scaling. `si_sdr(ref, estimate)` and `sdr(ref, estimate)` return a float or `None` for silence. `python -m speechlift.data prepare --source dnr-v2 --out OUT/data` writes `train.npz`, `dev.npz`, `test.npz`, `challenge.npz` and `manifest.jsonl`. NPZ stores float32 `d,b` matrices [N,64000] and Unicode `ids,groups` arrays. Challenge adds `condition` and `v` for the injected singer, with zero vocal reference for clean rows. Manifest rows include `id,group,split,source,source_paths,start_samples,sha256,licence`.

- [ ] Write and run failing tests `test_mix_requested_ratio` (0 dB equal powers within 1e-5 dB, peak <=0.95), `test_exact_stem_sum` (max error <=1e-7), `test_duplicate_or_corrupt_tar`, `test_split_source_disjoint` and `test_si_sdr_silence` (zero reference is `None`, perfect nonzero copy +60 dB after clipping). Implement, run, commit.
- [ ] Stream numbered parts in order into one gzip reader and `tarfile.open(mode="r|")`. Use the original `https://zenodo.org/records/6949108/files/dnr_v2.tar.gz.NN` or the pinned mirror `https://huggingface.co/datasets/Den4ikAI/DnR-v2/resolve/REV/dnr_v2.tar.gz.NN`. Verify every published part MD5 while streaming. Accept regular files only and read matching member bytes without extracting archive paths. Group by official split and track ID, fail on a duplicate stem or invalid audio. If stems are interleaved, spool only eligible files to scratch, with a 10 GiB ceiling. Log measured throughput and abort the primary attempt if the first 2 GiB project to more than 8 h end to end, or if the cap is breached. Retry transport once using the mirror in the same budget.
- [ ] Read three stems using SoundFile, resample each with `scipy.signal.resample_poly` reduced by GCD (160/441 for DnR), then partition each track into 15 nonoverlapping 4 s candidates. A valid crop has dialogue RMS ≥0.003 and background RMS ≥0.001 before normalization. Rank track IDs and crop starts by SHA256 of `362|split|id|start` (empty start for tracks), with lexical tie-breaks. Keep 768/96/192 eligible tracks for tr/cv/tt, two clips per train track and one per validation/test track. A bounded heap per split retains the best IDs. Store `b=music+sfx`; mix training with target DBR `-6,0,+6` dB chosen uniformly and jointly scale only peaks above 0.95. At eval build all three ratios for each fixed clip. Fail on count shortfalls. Record archive-level licence and keep component provenance from annotations where available.
- [ ] On primary failure run `P -m speechlift.data prepare --source stem-mix --out OUT/data`. Use `https://openslr.trmal.net/resources/12/{train-clean-100,dev-clean,test-clean}.tar.gz` mapped to train/dev/test. Use FMA small and metadata from the linked FMA README, verify its published hashes, read `tracks.csv` with its two header rows, and take only small-subset tracks with CC BY (any explicit version) or CC0 in the `(track, license)` field and the official `training/validation/test` split. Drop broken audio and reject training overlap in artist IDs by assigning each artist to their first split in test/dev/train order. Verify libsndfile decodes MP3. Use CC BY/CC0 clips in ESC-10 with folds 1–3/4/5, preserving `src_file` groups and clip credits. For each of 192/48/96 distinct eligible music tracks, take a fixed 4 s crop from each of four successive distinct LibriSpeech utterances (one crop per utterance, ≥4 s, hash ordering), reuse the music crop and cycle hash-ordered eligible ESC-10 clips within split (first 4 s). Add effects at equal RMS to music before assigning mixture DBR. Group by music track for main intervals and disclose reuse of effects. Reserve one background per test music group for challenge pairing. Keep 768/192/384 clips and report the new source and counts. Stop for him if either split or licence audit fails.
- [ ] Build matched language and singing challenge packs from held-out backgrounds in this spec's evaluation protocol. Use the pinned MLS paths `german/test-00000-of-00001.parquet` and `spanish/test-00000-of-00001.parquet`, read `audio.bytes`, `speaker_id`, `id` with PyArrow, and decode bytes with SoundFile. Get English test-other via the same OpenSLR mirror. Get `https://zenodo.org/records/1203819/files/VocalSet11.zip`, MD5 `0c09396242f946e7111ad7d8fc649b81` as shown on the record. Select `excerpts` and require RMS ≥0.003. Check sorted member paths and derive singer from the `maleN` or `femaleN` directory. Freeze manifests before training.
- Check. Tests pass and all expected splits and groups are populated. Peak output pack size <1.5 GiB, archived data never lands on Pi. Save prep requirements and package hashes. If no bounded ingest meets the stated counts, stop at the manifest and report the exact shortfall.

### T4 Save data prep outputs (who: him, estimate 0.5 h, runs on Kaggle)
- [ ] Upload the T3 source ZIP privately and run the prep notebook with Internet enabled and accelerator off. Confirm the chosen data mode reported at the end and attach its saved notebook output to the training notebook.
- Check. Report notebook version, manifest hash, exact counts, pack sizes, and fallback reason if applicable. Retain the output version through evaluation. Keep test and challenge packs unmounted in training/search processes by copying or passing only train/dev paths.

### T5 Train model and measure budget (who: agent, estimate 6 h, runs on Pi and Kaggle)
Create `models.py`, `train.py`, `configs/experiment.json`, `tests/test_models.py`. `MaskNet(width, causal).forward(z)` maps log-magnitude [B,1,161,T] to a sigmoid mask of the same shape. `TasNet.forward(x)` accepts [B,1,N] and returns one dialogue waveform [B,N], output index 0 from ConvTasNet. Use `num_sources=2, enc_kernel_size=32, enc_num_feats=128, msk_kernel_size=3, msk_num_feats=64, msk_num_hidden_feats=128, msk_num_layers=6, msk_num_stacks=2, msk_activate="sigmoid"`. Set background estimates by subtraction from the input for every model.

- [ ] Write failing `test_mask_shape`, `test_tasnet_nonmultiple_length` (32001 samples), `test_causal_forward_future_invariance`, and `test_checkpoint_resume` (next synthetic batch and FP32 update match uninterrupted CPU within 1e-6). Implement and rerun. Use test input from seeded in-memory waves. Run cloud tests with CPU tensors inside the GPU venv before timing. Use the same binary locks on resumed sessions and verify `pip check`.
- [ ] Use 320-point real FFT, hop 160, square-root periodic Hann both ways. Feature `log1p(abs(X))` on unnormalized forward FFT. Input Conv2D 1×1 to C channels. Four residual blocks with Conv2D kernel 3×3 and frequency padding one, temporal dilations 1,2,4,8. Block is `x+ReLU(conv(x))`. Time padding offline is d each side. Causal has 2d zeros on the left. Output Conv2D 1×1 to one channel, sigmoid. Multiply by complex mixture and use weighted overlap-add.
- [ ] Train from seed 362 using 2 s crops of prepared 4 s clips, uniformly drawn hop-aligned starts. Use step-indexed PCG64 seeded by `SeedSequence([362, step])` for clip, start and ratio, with replacement. Batch 8, AdamW lr 0.001, betas 0.9/0.999, eps 1e-8, decay 0.0001, grad norm clip 5. Minimize L1 waveform error of dialogue plus L1 error of background, averaged over samples. No LR schedule. Validate at step 0 and every 1000 steps using the first 16 dev clips in calibration ordering at 0 dB. Pick highest mean SI-SDRi, tie to earlier step. Save latest and best atomically with model, optimizer and RNG states, architecture/config, source manifest hash and next step. Retain each numbered complete checkpoint as well as latest and best. Save final step even if it misses the validation interval.
- [ ] Expose `P -m speechlift.train --mode timing --data DATA --out OUT/train`. For offline24, causal12/24/36 and tasnet, warm up 30 steps and time 100 synchronized steps including data. Record median, p95 and peak allocated GPU memory. Expose `--mode train --model MODEL --steps STEPS [--resume PATH]` with the same data/out flags. Print run ID, `timing.csv` and checkpoint paths. Commit tests and config.
- Check. Finite loss and named checkpoints, finite dev metrics and GPU fit. Calculate session allocations per Training budget. If OOM at batch 8, test microbatch 4 with accumulation 2, then 2 with accumulation 4. Keep effective batch size and report the change.

### T6 Export with cached state (who: agent, estimate 4 h, runs on Pi and Kaggle)
Create `export.py`, extend `models.py`, add tests in `test_models.py`. `MaskNet.step(z, caches)` consumes `z` [1,1,161,1], caches `c0..c3` float32 [1,C,161,2d] with d=1,2,4,8. Concatenate each block's cache with its current input, apply valid temporal convolution, and return `mask` and new caches `n0..n3` containing the final 2d inputs. Initial history is zero per block.
- [ ] Run failing `test_cached_vs_full` on 100 seeded frames for each width with max difference 1e-5. Include biases and startup. Implement and rerun.
- [ ] Export `P -m speechlift.export --checkpoints OUT/train --out OUT/export`. Torch uses fixed input/output names above, opset 17, legacy exporter. Export causal FP32 for 12/24/36 and a deterministic untrained width-12 fixture for CI. Save `models.json` with model filenames, width, node-role map (stem, block1–4, head), version and SHA256. Use `onnx.checker.check_model` and compare against a serialized Torch mask/cache trace for 100 hops.
- Check. A trained graph per completed causal width and one fixture, each named and hashed. Missing widths are omitted from T9 and listed with their budget decision. Fix shape, input ordering or export flags on divergence before using PTQ.

### T7 Save training, QAT and Torch evaluation runs (who: him, estimate 1 h total, runs on Kaggle)
- [ ] Attach the T4 data output and upload the private source ZIP from T6. Start a saved T4 timing run, then saved training/export runs using the limits in Training budget. Report timings first and download `edge-dev.zip` (FP32 graphs, fixture, dev pack, timing, hashes) when training/export completes.
- [ ] After T9 supplies the calibration report, attach the training outputs and that private report, run the QAT job and return `qat.zip`. After the T9 freeze, start Torch evaluation using the same test/manifest version. Return `torch-eval.zip` and `edge-test.zip` (test and challenge packs plus hashes).
- Check. Report saved version IDs, steps, selected checkpoints, environment digest and local ZIP paths. Cancel duplicates and preserve the last successful version after each stage.

### T8 Streaming Python reference (who: agent, estimate 4 h, runs on Pi)
Create `stream.py` and `tests/test_stream.py`. `Stream(model_path).push(hop)` takes one float32 hop with exactly 160 samples and returns zero or 160 aligned dialogue samples. `finish()` flushes one zero hop. `reset()` clears history. At the file boundary, zero-pad the last partial hop and trim output to the original length. NumPy real FFT plus normalized inverse, with frame starts −160,0,160,… and one left/right zero hop. For each frame, add its synthesis-windowed signal into the previous tail. Discard the first virtual hop. The first 160 real samples become available after 320 input samples (20 ms maximum buffering, 0 ms network lookahead); later blocks advance by 10 ms. Use a float32 data contract with tolerance for FFT backend round-off.
- [ ] Run failing `test_wola_identity` for constant, impulse at sample 159/160, silence and seeded noise at lengths 1,159,160,161,32001 (max error 2e-6). Run `test_reset_no_history` and `test_fp32_fixture_trace` for 100 hops against T6 (mask/cache error 1e-5). Implement, rerun and commit.
- [ ] Implement `P -m speechlift.stream --model FILE --input in.wav --output out.wav --gain-db 6`. Use ORT CPU EP, one intra/inter thread, sequential execution, all graph optimizations. Remix with `y=x+(10**(g/20)-1)*d_hat`, allow gain −12 through +12 dB, and write float32 WAV. Zero gain returns the input samples bit-for-bit after decoding. Reject an empty file or data outside the WAV contract before writing output. Do two bounded-memory passes to validate input and render. Write to a sibling temporary file and rename after success.
- Check. WAV sample count and rate match. The direct full causal waveform and the streamed FP32 result agree within 2e-5 for a 4 s clip after alignment. Probe a future impulse and record emission availability as 320 samples. Run parity before benchmarking any graph.

### T9 Optimize and freeze deployment (who: agent, estimate 6 h, runs on Pi and Kaggle T4)
Create `search.py`, extend quant-aware training/export, add `test_search.py`. `P -m speechlift.search ptq --models artifacts/export --dev artifacts/data/dev.npz --out artifacts/search` uses the 16 hash-first dev groups for calibration, one second from the beginning of each clip at ratios in round-robin −6/0/+6. Capture frame plus four FP32 history inputs while advancing the model, including startup, and feed exactly the first 100 frame dictionaries per clip, excluding the flush, for 1600 dictionaries total through `CalibrationDataReader`. Use MinMax QDQ S8S8, per-tensor, CPU EP and stable Conv node selection from `models.json`. Set `extra_options={"ActivationSymmetric": True, "WeightSymmetric": True}` for signed calibration and verify all signed zero points equal zero before QAT. For the unsigned retry omit the symmetry overrides. Calibrate every width against its own cached inputs. Keep the 16 groups used for checkpointing out of search scoring. Score the next 32 groups (hash rank after calibration) at all three DBRs.

- [ ] Write failing `test_quant_nodes_by_policy` (all six Conv sites covered for full PTQ and no others), `test_pareto_ties` (identical points tie by model ID), and `test_frozen_artifact_hash` (modified ONNX triggers rejection). Fit all-width full S8S8 PTQ. If full S8S8 fails to execute or loses >1.0 mean dev SI-SDRi from its FP32 pair, also run U8U8 for that width.
- [ ] Run `P -m speechlift.search sweep --in artifacts/search --dev artifacts/data/dev.npz --out artifacts/search`. Use `NSGAIIISampler(population_size=6,seed=362)`, maximize SI-SDRi and minimize median RTF. Width choices are the completed widths from 12/24/36. Stem/head pair and each of block1–4 independently choose 8-bit deployment as fixed by the preceding full-width check (prefer S8S8 if viable), or FP32. Enqueue all-FP32 and all-INT8 per available width first, then request 24 trials including the queued points. Cache duplicate configurations by exact tuple. Keep QDQ encodings and actual ORT kernel profiles with trial stats.
- [ ] Per candidate run three timed repetitions of the same 30 s input formed by repeating and truncating the first 0 dB search clip. Warm up 100 hops before resetting for each repetition. Time `push`/flush including DSP and output copying, excluding WAV I/O, ORT initialization and profiling. Save wall time divided by input duration, per-hop p50/p95/p99, model bytes, and per-process peak RSS from `getrusage` in a fresh process. Record kernel profile separately, CPU governor, temperature and host load. Benchmark one model at a time pinned to one CPU with `taskset -c 3`; retry once if throttling or background CPU load exceeds 10% on that core during the run. A real-time pass requires each RTF <1 and pooled hop p99 <10 ms. Treat quantized graphs with float execution as QDQ graphs and report actual kernel types.
- [ ] Prepare QAT for the lowest median RTF among full-INT8 graphs that pass the real-time criteria (or among full-INT8 graphs that execute if none pass). Use causal24 for the QAT trial if every full-INT8 graph fails execution. Write `qat-cal.json` listing each selected Conv's calibrated symmetric signed input, weight and output scales. Get these from a signed QDQ calibration of that width even if the sweep selected U8U8. Initialize from its best FP32 checkpoint. Wrap each Conv input, weight and output with `torch.fake_quantize_per_tensor_affine`, fixed scale, zero point 0, range −128..127. Share each quantizer between full and step forms. Train 2000 steps with the same loss and batch at lr 0.0001, use seed 362 and the same dev rule. Command `P -m speechlift.train --mode qat --model causalC --steps 2000 --data DATA --resume FP32 --cal QAT_CAL --out OUT/qat`, where `causalC` uses the chosen numerical width. Reset optimizer on FP32-to-QAT transition. Export `P -m speechlift.export --checkpoints OUT/qat --out OUT/qat/export`. Verify QDQ nodes and parity with fake-quant Torch output to 2e-5 after inverse transform. Repeat T7 for the cloud run. If QDQ exports and executes with float kernels, report measured Pi timing with those kernels labeled. If export or execution fails, report Torch QAT accuracy and the reason the Pi timing is missing.
- [ ] Run `P -m speechlift.search freeze --in artifacts/search --qat artifacts/qat --out artifacts/frozen.json`. Consider measured candidates with real-time pass and dev SI-SDRi within 1.0 dB of causal24 FP32; pick highest mean dev SI-SDRi, tie to lowest median RTF then model ID. If this set is empty, prefer real-time FP32 and report its quality loss. If no graph passes, use fastest valid FP32 in the demo and disclose measured limits. Freeze model IDs, search protocol, all artifact hashes and common test seeds before returning any test data to Pi.
- Check. Pareto data uses validation only. A reproducible freeze includes default deployment, full-INT8 build, FP32 width-matched pair and QAT status. Tests pass and the benchmark records what ORT actually ran.

### T10 Native runner and reproducible package (who: agent, estimate 6 h, runs on Pi)
Create the native runner, `tests/test_cpp.py`, `Dockerfile` and CI. `build/cpp/speechlift_cpp --model FILE --input in.wav --output out.wav --gain-db 6` uses the same WAV and gain contract as Python. Obtain C from the c0 input metadata. Reuse FFTW plans and ORT buffer storage across hops. Use libsndfile block reads and float32 WAVE output. Output alignment, check-then-write, gain limits and state reset match T8.
- [ ] Run failing `test_cpp_python_parity` for [0,+6,−6] dB, odd lengths and both FP32 and full PTQ. Zero gain must match decoded input samples exactly. Require <=2e-5 FP32 and <=2e-4 INT8 waveform max error using the same graph. Test corrupt header, stereo, 44.1 kHz, NaN and gain 13 (exit 2, no partial output). Use fixtures with bounded amplitudes and a 4 s validation mix.
- [ ] Build with the T1 CMake command and `cmake --build build/cpp --parallel 2`. Implement block ingest and compare counts, gains, hashes and output errors. Add C++ benchmark mode with the same timing format and input as T9 for the frozen selection and its FP32 pair.
- [ ] Pin the Docker base manifest from Checked facts. Set its entry point to `python -m speechlift.stream` and copy only the runtime package and lock. Use `tests/fixtures/causal12-fp32.onnx` from T6 and verify its recorded SHA256. Run `docker build -t speechlift:spec .` then `docker run --rm speechlift:spec --help`. On `ubuntu-24.04` CI use checkout v4.2.2, setup-python v5.5.0, Python 3.13.5, the x64 ORT asset and the same CMake commands. Use the untrained checked-in ONNX fixture plus a PTQ graph calibrated on synthetic fixtures. Install from the Pi lock using manylinux x64 wheels and run deployment unit tests, native parity and Docker smoke. Make `test_models.py` skip explicitly if Torch is absent, and run it without skips in the Kaggle GPU environment. Use synthetic fixtures for all CI data. Validate the workflow commands locally and leave any GitHub run to the repo owner.
- Check. Tests and local arm64 Docker smoke pass. The measured native timing is stored with engine and graph ID. If numerical parity misses, compare FFT, mask and cache traces to locate the first divergent hop.

### T11 Evaluate frozen models and write results (who: agent, estimate 5 h, runs on Pi and Kaggle)
Create `evaluate.py` and `results/`. Reuse T7 for the Kaggle command `P -m speechlift.evaluate torch --data DATA --checkpoints CHECKPOINTS --frozen FROZEN --out OUT/eval`. Pi command `P -m speechlift.evaluate report --data artifacts/data --torch-results artifacts/torch-eval --frozen artifacts/frozen.json --bench artifacts/search --out results`. Keep exact IDs and ratios for row joins. Torch evaluates the offline network and Conv-TasNet and computes the oracle/input rows. Pi evaluates the frozen ORT variants. Use WAV chunks and startup alignment exactly as used for timing.
- [ ] Run failing `test_bootstrap_paired` on identical per-group scores (paired delta and CI both 0) and `test_report_row_join` (missing ID fails). Implement, rerun and commit.
- [ ] Render CSV tables and the validation Pareto SVG defined below. Keep per-clip rows and hashes with results. Write `README.md`, `LICENSE` (MIT for code), and data credits. Render input, extracted dialogue and +6 dB excerpts with the same attenuation across all variants if needed for audio playback.
- Check. Every planned table has measured values or an explicit failed-run reason. Rerunning from the same artifacts recreates the metric rows and SVG. Credits identify any public input, clip and edits.

### T12 Record demo (who: him, estimate 0.5 h, runs on Pi)
- [ ] Record 30–45 s with the Pi terminal and system audio. Play 4 s of the original, dialogue only, then dialogue +6 dB, at a shared playback gain. Show the CLI command and measured C++ RTF and buffering. Save `demo.mp4` locally and return the path.
- Check. The clip has audible before/after, readable command and a measured result. If no configuration meets the real-time criteria, use the fastest valid build and report the numbers as measured.

## Training budget

Train offline24, causal12, causal24, causal36 and TasNet for 12,000 updates each, effective batch 8, then QAT for 2,000. Estimated 0.10–0.80 s/update gives about 1.7–13.8 h for 62,000 updates, before validation and I/O. T5 extrapolates from p95 including validation overhead measured on the 16 clips and adds 30 min per session. Plan one timing session, one or two saved training/export sessions, one QAT session and one Torch evaluation session. Cap each at 9 h and use 8 h 30 min as the controlled exit timer. Resume across saved output versions. If quota is short, use 6000 updates for all five models before treating their budgets as comparable. Split runs at 1000-step marks and load the most recent complete checkpoint. If 6000 across five will not fit the actual remaining quota, defer causal36 first, then use 3000 steps uniformly across the remaining models. Reassess after the measured quota resets if 3000 is still infeasible. If a cap forces a lower common budget, select the best checkpoint at or before that budget from saved validation checkpoints for each comparison. Retain the five architectures' distinct step checkpoints up to the cap. Report the executed schedule and completed architecture runs.

## Evaluation protocol

Main set is 192 DnR v2 test tracks, one 4 s crop each, ×3 ratios (576 mixtures). Backup has 96 music groups ×4 clips ×3 ratios (1152 mixtures). Score predictions after latency alignment across all 64,000 samples. Remove sample means for SI-SDR, project estimate onto reference, and take 10 log10 of projection energy over residual energy, with 1e-12 added to both energies and clip the result to [−60,60] dB. SI-SDRi subtracts the input's SI-SDR on the same row. Scale-dependent background SDR is 10 log10((sum(b²)+1e-12)/(sum((b−b_hat)²)+1e-12)), same clipping. A reference with RMS below 1e-5 (after centering for SI-SDR) is missing for the corresponding metric. Publish exclusion counts. For unprocessed dialogue use x, and use x as the unprocessed background reference estimate in its own baseline column. Oracle mask is `abs(D)/(abs(D)+abs(B)+1e-8)` on the same frames, with mix phase and background from the residual. Treat it as an oracle reference point.

For the language challenge take 12 eligible speakers per English/German/Spanish and four distinct 4 s utterance crops per speaker, sorted by SHA256 with seed 362. Pair speakers in rank order to form 12 bootstrap groups. Use the same 48 distinct held-out backgrounds and fixed 0 dB DBR in all three language conditions. Sort eligible test background group IDs by SHA256 with seed 362 and reserve ranks 1–48 for languages and 49–80 for singing (one crop per group). Match mean dialogue RMS across languages before applying DBR. English uses LibriSpeech test-other. Report that language, read-speech corpus and recording conditions travel together. If one condition has fewer than 12 speakers with four usable crops, use the same reduced number in all three conditions, minimum eight, and record the reason.

For singing, use 16 VocalSet singers with two 4 s crops each. Pair to the 32 reserved singing backgrounds. For each pair evaluate `background only` and the same background plus singing, no spoken dialogue. Adjust singer/background power to 0 dB and peak-scale both conditions by the same factor. Report `10 log10((sum(d_hat²)+1e-12)/(sum(x²)+1e-12))` and the paired change after adding singing, plus projected singer leakage `10 log10((||proj_v(d_hat)||²+1e-12)/(||v||²+1e-12))`. Record the four highest-leakage examples and a random four with seed 362 for a local listening check. Score singing in music/effects mixtures and describe the artificial injection in the README.

Report mean metrics with percentile 95% CIs from 2000 group bootstrap draws using PCG64 seed 363. Resample group IDs with replacement and apply identical draws to model pairs. Use test track (or backup music group), matched speaker triple or singer as group, respectively. Break main results down by DBR and by quiet/loud one-second nonoverlapping dialogue windows. Use the median non-silent validation-window dialogue RMS at 0 dB as the cut. For each DBR use the window's aligned prediction and reference. Report INT8-minus-width-matched-FP32 quality deltas with paired CIs.

README main rows are input, oracle, Conv-TasNet, offline24, causal24 FP32, width-matched FP32 if different, full PTQ, QAT and frozen deployment if different. Columns contain n, exclusions, mean SI-SDRi [95% CI], background SDR [95% CI] and these two metrics by DBR. Put language and singing results in adjacent tables. Pi table has engine, graph ID, actual Conv kernel types, model bytes, RTF, p99 hop time, peak RSS and buffering ms. Pareto SVG uses median RTF on x, mean validation SI-SDRi on y, and highlights nondominated measured points. Include a separate quiet/loud delta table.

## README and demo

Use sections for the problem, data and licence, offline and streaming models, quality and Pi measurements, reproduction, and limitations. Cite DnR, Conv-TasNet and the SI-SDR paper. Link the local demo and describe it as a 16 kHz WAV file stream. Say which execution path met the deadline and how much quality it gained or lost. Use the verified-attribution clip from T11. Where the source chain is incomplete, record the demo on a synthetic test signal with one dialogue stem from LibriSpeech test-other, plus original generated music and effects. List data limitations, mixture reconstruction, and missing listening or intelligibility studies.

## Risks and stop conditions

- T3 caps the data prep attempt and tests the replacement dataset before training. Stop if both data recipes fail or licences cannot be resolved.
- T5 checks actual quota, dependency and timing gates. Keep results and resume from a complete checkpoint when compute returns.
- T8 catches alignment and history bugs before quantization. T9 saves optimized graph profiles and tests timing independently of accuracy. Use the measured fallback in T9 if Pi deadlines or INT8 kernel use fail.
- T11 checks the frozen hashes before accessing the held-out results. If a data issue requires changing the test set, version the replacement and rerun every row on the same version.

## Sources

- [DnR v2 record](https://zenodo.org/records/6949108), [DnR v3 recipe and release](https://github.com/kwatcharasupat/divide-and-remaster-v3), [Bandit v2 training protocol](https://arxiv.org/html/2407.07275v1).
- [Dialog+ field tests](https://arxiv.org/abs/2112.09494), [ConcateNet](https://arxiv.org/abs/2408.08729), [SI-SDR definition](https://arxiv.org/abs/1811.02508).
- [MLS](https://www.openslr.org/94/), [LibriSpeech](https://www.openslr.org/12/), [VocalSet 1.1](https://zenodo.org/records/1203819), [FMA](https://github.com/mdeff/fma), [ESC](https://github.com/karolpiczak/ESC-50).
- [PyTorch 2.8 export](https://docs.pytorch.org/docs/2.8/onnx.html), [Conv-TasNet source](https://github.com/pytorch/audio/blob/v2.8.0/src/torchaudio/models/conv_tasnet.py), [SciPy 1.15.3 resampling](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.signal.resample_poly.html).
- [ORT 1.26 release](https://github.com/microsoft/onnxruntime/releases/tag/v1.26.0), [quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), [Optuna sampler](https://optuna.readthedocs.io/en/v4.5.0/reference/samplers/generated/optuna.samplers.NSGAIIISampler.html), [Kaggle notebook limits](https://www.kaggle.com/docs/notebooks).