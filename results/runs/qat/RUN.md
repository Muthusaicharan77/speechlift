# QAT run (Task 9, spec T9)

- Notebook speechlift-run **Version 6** ("qat causal12 2000 @b38c2d3"), 2026-12-17, GPU T4 x2 (one used),
  succeeded in 286.1 s. Inputs: `speechlift-src` v4 = code at b38c2d3, `speechlift-data`, and the output of
  Version 5 (FP32 checkpoints). Run id causal12-qat-s362-20261217T121915Z.
- Width causal12: the fastest real-time full-INT8 graph of the Pi sweep (`../search/qat-cal.json`).
- 2,000 updates at lr 1e-4. Validation SI-SDRi (16 clips): step 0 **4.04 dB**, step 1,000 3.45 dB, step 2,000
  3.59 dB. **QAT did not help:** the best checkpoint is step 0, i.e. fake quantization with the calibrated
  scales and no QAT update.
- Export check: 6/6 Convs QDQ, waveform error 1.5e-8 against fake-quant Torch (strict limit 2e-5), no flips.
- On the Pi (`measured.json`, 14:35 on a quiet machine): dev SI-SDRi 4.845 dB, RTF 0.0449, p99 0.61 ms, all six
  Convs run as QLinearConv. Plain PTQ causal12: 4.845 dB, RTF 0.046–0.047.
