# Results

Written by `python -m speechlift.evaluate report`; do not edit. Input and output hashes are in `hashes.json`, per-clip rows in `clips/`.

A personal research project on simulated soundtrack mixes (data source: dnr-v2), with measured Raspberry Pi 5 results.

## Model IDs

| Row | ID | Engine | Status | Source |
|---|---|---|---|---|
| input | input | NumPy | measured |  |
| oracle | oracle | NumPy | measured |  |
| Conv-TasNet | tasnet | Torch | measured | run tasnet-s362-20261217T113249Z, best step 12000 |
| offline24 | offline24 | Torch | measured | run offline24-s362-20261217T105515Z, best step 11000 |
| causal24 FP32 | causal24-fffff | ORT on the Pi | measured | graph `e5d8de55b714` |
| width-matched FP32 (causal36) | causal36-fffff | ORT on the Pi | measured | graph `5d1752d5fea4` |
| width-matched FP32 (causal12) | causal12-fffff | ORT on the Pi | measured | graph `a1c852d44c6e` |
| full PTQ (frozen deployment) | causal36-88888 | ORT on the Pi | measured | graph `b4bb0e1ca58c` |
| QAT | causal12-qat | ORT on the Pi | measured | graph `43d62d2a4072` |

Selection rule: real-time pass and within 1.0 dB of the reference: highest SI-SDRi, then lowest median RTF, then ID. Development SI-SDRi against causal24 all-FP32: +0.611 dB.

## Device and timing

- Raspberry Pi 5, Debian 13.8, aarch64, Python 3.13.5; CPU governor: ondemand.
- 3 repetitions of a 30 s input on core 3, one thread, after 100 warm-up hops. DSP and output copies are timed; WAV I/O and ORT start-up are not.
- Buffering is 20 ms (320 samples); the network looks at no future frame.
- `conv_kernel_types` lists the kernels ORT ran. An 8-bit graph that shows only float kernels there is a QDQ graph executed in float.

## Scoring

- Main set: 576 mixtures from 192 groups. Excluded rows (reference RMS below 1e-5): 0 for SI-SDR, 0 for background SDR.
- Intervals: percentile 95 %, 2000 group bootstrap draws, PCG64 seed 363. Deltas are paired.
- Quiet windows have a dialogue RMS below 0.0334314, the median of the non-silent 0 dB development windows. 327 windows of the main set have no dialogue (RMS below 1e-5) and count as neither quiet nor loud.
- `oracle` applies the magnitude-ratio mask of the true stems with the mixture phase. `bg_sdr_unprocessed` takes the mixture itself as the background estimate.

## Limits

- All mixtures are simulated, mono, 16 kHz, 4 s long. There was no listening or intelligibility study.
- In the language test, language, read-speech corpus (LibriSpeech for English, MLS for German and Spanish) and recording conditions change together, so differences are not due to language alone.
- The singing test adds solo singing artificially to music and effects (32 pairs, 16 singers) and has no spoken dialogue.
