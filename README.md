# SpeechLift

A dialogue volume control for soundtracks. SpeechLift separates the dialogue from a finished mono mix and lets
the listener turn it up or down by up to 12 dB, while music and effects stay as they are. The selected model
runs as a stream on one core of a Raspberry Pi 5.

This is a personal research project on simulated soundtrack mixes (DnR v2), with measured Raspberry Pi 5
results.

**Result:** the selected 8-bit causal model improves SI-SDR by 5.18 dB on held-out mixes and needs 9 % of one
Pi 5 core in C++ (real-time factor 0.090). Converting it to 8 bits halved its C++ run time with no measured
quality loss. An offline Conv-TasNet baseline trained on the same data separates better (7.65 dB); it uses
future audio and was not run on the Pi.

## Problem

Dialogue in films and TV is often hard to follow over music and effects, and the separate tracks are not
available to the listener. SpeechLift estimates the dialogue `d̂` from the mix `x` and outputs

    y = x + (10^(g/20) − 1) · d̂

for a gain `g` between −12 and +12 dB. At 0 dB the output is exactly the input.

## Data and licence

- **Training, development and test mixes:** [Divide and Remaster v2](https://zenodo.org/records/6949108)
  (CC BY 4.0), official splits, 768/96/192 tracks, cut to 4 s and resampled to 16 kHz mono. Dialogue is mixed
  with music and effects at −6, 0 and +6 dB; the test set has 576 mixes.
- **Language test:** LibriSpeech (English) and Multilingual LibriSpeech (German, Spanish), CC BY 4.0.
- **Singing test:** VocalSet 1.1, CC BY 4.0.
- Sources, hashes, selection rules and mixture reconstruction: [docs/data.md](docs/data.md). No dataset is
  included here, apart from one credited 4 s demo clip ([demo/CREDITS.md](demo/CREDITS.md)).
- The code and the two model files in `models/` are under the [MIT licence](LICENSE). The models were trained on
  DnR v2 mixes, which contain LibriSpeech, Free Music Archive and FSD50K audio; some of those source recordings
  have non-commercial licences.

## Models

All mask models work on a 20 ms STFT with a 10 ms hop and predict one gain per frequency bin. They are small
convolutional networks with four residual blocks (dilations 1, 2, 4, 8).

| Model | Looks ahead | Parameters |
|---|---|---|
| offline24 | yes, about 0.16 s | 20.9 k |
| causal12 / causal24 / causal36 | no | 5.3 k / 20.9 k / 46.9 k |
| Conv-TasNet (compact, trained from scratch) | yes | 335 k |

Each model was trained for 12,000 steps with the same data and seed on one Kaggle T4. The causal models are
exported as a single-hop ONNX graph that carries its own history, so files are processed hop by hop with 20 ms
of buffering. An Optuna search on the Pi then compared 19 mixes of 8-bit and float layers on development data.
The choice was frozen with the hashes of every artifact before any test result was computed
([results/frozen.json](results/frozen.json)).

## Quality on held-out mixes

| Model | SI-SDRi, dB [95 % CI] | Background SDR, dB [95 % CI] | SI-SDRi at −6 / 0 / +6 dB |
|---|---|---|---|
| Unprocessed input | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 / 0.00 |
| Oracle mask (uses the true stems) | 12.92 [12.31, 13.62] | 12.98 [12.40, 13.67] | 15.27 / 12.85 / 10.64 |
| Conv-TasNet baseline, offline | 7.65 [7.16, 8.13] | 8.60 [8.22, 9.00] | 8.93 / 8.01 / 6.00 |
| offline24, offline | 5.80 [5.41, 6.19] | 6.98 [6.67, 7.29] | 6.96 / 6.26 / 4.17 |
| causal24 FP32 | 4.63 [4.24, 5.02] | 6.12 [5.84, 6.42] | 5.74 / 5.17 / 2.97 |
| causal36 FP32 | 5.15 [4.76, 5.55] | 6.54 [6.24, 6.85] | 6.38 / 5.58 / 3.50 |
| causal12 FP32 | 4.36 [4.00, 4.75] | 5.88 [5.61, 6.17] | 5.29 / 4.91 / 2.90 |
| **causal36 INT8 (selected)** | 5.18 [4.79, 5.57] | 6.55 [6.25, 6.86] | 6.39 / 5.60 / 3.53 |
| causal12 INT8, QAT | 4.37 [4.00, 4.75] | 5.88 [5.61, 6.17] | 5.27 / 4.91 / 2.93 |

n = 576 mixes per row, none excluded. SI-SDRi is the improvement over the unprocessed mix; higher is better. Intervals come from a bootstrap over the
192 test tracks.

- **8-bit against float, same model:** +0.02 dB, 95 % CI [0.01, 0.04]. The difference is too small to matter.
- **Causal against offline, same size:** 4.63 against 5.80 dB, the price of not seeing future audio here.
- **Quantization-aware training did not help.** Validation got worse during fine-tuning, so the best checkpoint
  was the one before the first update.

### Quiet and loud dialogue

SI-SDR improvement in one-second windows, split at the median dialogue level of the development set:

| Model | Quiet windows | Loud windows |
|---|---|---|
| Conv-TasNet baseline, offline | 2.54 [1.08, 3.95] | 4.54 [3.70, 5.30] |
| offline24, offline | 0.43 [-1.21, 2.01] | 3.22 [2.33, 4.02] |
| causal36 FP32 | -0.27 [-1.91, 1.33] | 2.66 [1.79, 3.43] |
| **causal36 INT8 (selected)** | -0.31 [-1.93, 1.31] | 2.68 [1.80, 3.46] |
| causal24 FP32 | -1.10 [-2.75, 0.52] | 2.17 [1.21, 2.97] |
| causal12 FP32 | -1.33 [-2.97, 0.23] | 2.03 [1.07, 2.82] |
| causal12 INT8, QAT | -1.23 [-2.86, 0.33] | 2.04 [1.08, 2.83] |

**The mask models help with loud dialogue and not with quiet dialogue.** For offline24
and all causal models the interval in quiet windows includes zero, and every causal mean is negative. When the dialogue is mixed 6 dB above the
background, the two smaller causal models make quiet dialogue measurably worse (causal24:
-2.04 dB [-3.92, -0.25]). Only Conv-TasNet improves quiet windows. This is the most important
weakness for a real listener.

### Languages and singing

SI-SDR improvement by language at 0 dB (48 clips each), and how much of a mix without any dialogue still comes
out as "dialogue" (32 pairs; lower is better):

| Model | English | German | Spanish | Output level, background only, dB | Output level with singing added, dB | Singer leakage, dB |
|---|---|---|---|---|---|---|
| Conv-TasNet baseline, offline | 6.65 [5.23, 7.80] | 7.25 [5.78, 8.44] | 6.38 [4.90, 7.81] | -24.0 | -15.3 | -22.1 |
| offline24, offline | 5.08 [4.28, 5.86] | 5.53 [4.60, 6.27] | 5.02 [3.84, 5.96] | -16.0 | -12.8 | -18.7 |
| causal36 FP32 | 4.68 [3.86, 5.45] | 5.16 [4.22, 5.99] | 4.19 [3.09, 5.12] | -14.3 | -11.9 | -18.7 |
| **causal36 INT8 (selected)** | 4.72 [3.90, 5.49] | 5.19 [4.28, 6.01] | 4.22 [3.12, 5.15] | -14.3 | -11.8 | -18.3 |

The training speech is English. The intervals for German and Spanish overlap with English, but the corpora and
recording conditions differ as well, so this does not isolate the effect of language.

## Speed on the Raspberry Pi 5

| Graph | Engine | Conv kernels | Size, kB | RTF | p99 per 10 ms hop, ms | Peak RSS, MB |
|---|---|---|---|---|---|---|
| **causal36 INT8** | C++ | INT8 | 65 | **0.090** | 1.13 | 36 |
| causal36 INT8 | Python | INT8 | 65 | 0.120 | 1.66 | 65 |
| causal36 FP32 | C++ | float | 193 | 0.184 | 2.23 | 36 |
| causal36 FP32 | Python | float | 193 | 0.212 | 2.64 | 65 |
| causal24 FP32 | Python | float | 89 | 0.140 | 1.89 | 63 |
| causal24 INT8 | Python | INT8 | 38 | 0.075 | 1.10 | 63 |
| causal12 FP32 | Python | float | 26 | 0.062 | 0.89 | 62 |
| causal12 INT8 | Python | INT8 | 23 | 0.047 | 0.67 | 62 |
| causal12 INT8, QAT | Python | INT8 | 37 | 0.045 | 0.61 | 62 |

One thread on one core, 3 × 30 s, including the STFT. A real-time factor (RTF) of 0.090 means 1 s of audio takes
90 ms. All 19 searched configurations were real-time (RTF below 1 and 99 % of hops under 10 ms).

![Development SI-SDR improvement against real-time factor](results/pareto.svg)

All tables: [results/](results/README.md). Run records with versions, inputs and conditions:
[results/runs/](results/runs).

## Run it

On a Raspberry Pi 5 with 64-bit Debian 13:

```sh
sudo apt-get install g++ cmake libfftw3-dev libsndfile1-dev pkg-config python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements/pi.lock

# Python
.venv/bin/python -m speechlift.stream --model models/causal36-int8.onnx \
    --input demo/input.wav --output out.wav --gain-db 6

# C++
mkdir -p vendor/ort
curl -fL https://github.com/microsoft/onnxruntime/releases/download/v1.26.0/onnxruntime-linux-aarch64-1.26.0.tgz -o vendor/ort.tgz
echo "34ff1c2d0f12e2cf3d33a0c5f82e39792e1d581fbd6968fd7c30d173654be01a  vendor/ort.tgz" | sha256sum -c
tar -xzf vendor/ort.tgz -C vendor/ort --strip-components=1
cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release -DORT_ROOT="$PWD/vendor/ort"
cmake --build build/cpp --parallel 2
build/cpp/speechlift_cpp --model models/causal36-int8.onnx --input demo/input.wav --output out.wav --gain-db 6
```

Input is a mono 16 kHz WAV file. Output is a 32-bit float WAV and is not limited: a large positive gain can
exceed full scale. `demo/play.sh` plays the original, the separated dialogue and the +6 dB version.

Tests: `.venv/bin/python -m unittest discover -s tests -v`. Docker (Python runner):

```sh
docker build -t speechlift:spec .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/audio" speechlift:spec \
    --model /audio/models/causal36-int8.onnx --input /audio/demo/input.wav --output /audio/out.wav --gain-db 6
```

## Reproduce

[docs/reproduce.md](docs/reproduce.md) lists every step with its full command, inputs and run record. Data
preparation, training and the Torch evaluation run on Kaggle; quantization, search, timing and the final tables
run on the Pi. The intermediate files are not public, so a full repeat needs your own Kaggle account.

All GPU sessions together took 1.12 hours. Decisions made along the way: [docs/decisions.md](docs/decisions.md).

## Limitations

- All mixes are simulated, mono, 16 kHz and 4 s long. Nothing was tested on real programmes.
- There was no listening or intelligibility study. SI-SDR does not say whether people understand more.
- The selected model does not improve quiet dialogue on average (see above), and some music and effects come through as dialogue.
- The models were trained once, with one seed. Differences of a few tenths of a dB between models may not repeat.
- Timings hold for a quiet Pi. A busy browser tab on another core made the models 19–38 % slower, which the
  benchmark's own load check did not notice; those runs were discarded and repeated
  ([details](results/runs/native/RUN.md)).
- The C++ and Python outputs of the float model agree to 2.4e-7 on 24 development clips at ±6 dB. The 8-bit
  outputs usually agree as closely, but rounding can flip: 2 of 48 renders differed by more than 2e-4, at most
  by 4.8e-4 ([clip list](results/runs/native/parity.csv)). This is not a guaranteed bound.

## References

- D. Petermann, G. Wichern, Z.-Q. Wang, J. Le Roux, [The Cocktail Fork Problem](https://arxiv.org/abs/2110.09958)
  (Divide and Remaster), ICASSP 2022.
- Y. Luo, N. Mesgarani, [Conv-TasNet](https://arxiv.org/abs/1809.07454), IEEE/ACM TASLP 2019.
- J. Le Roux, S. Wisdom, H. Erdogan, J. R. Hershey, [SDR – half-baked or well done?](https://arxiv.org/abs/1811.02508),
  ICASSP 2019.
