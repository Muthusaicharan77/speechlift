# Reproduce the results

The trained models and all result tables are in this repository. The intermediate files (`artifacts/`, ignored
by Git) and the Kaggle notebooks and datasets are not public, so repeating the whole pipeline means running the
Kaggle stages in your own account. Kaggle stages are `notebooks/run.ipynb` with the named `STAGE`; attach the
listed inputs, plus a ZIP of this repository named `speechlift-src.zip` as a dataset. Pi commands run from the repository root.

| # | Where | Step | Inputs | Record |
|---|---|---|---|---|
| 1 | Kaggle CPU, internet on | `STAGE = "prep"` (2 h 19 min, streams 108 GiB) | none | [prep](../results/runs/prep/RUN.md) |
| 2 | Kaggle T4 | `STAGE = "train"` (54 min) | the `data` folder of 1 as a dataset | [train](../results/runs/train/RUN.md) |
| 3 | Pi 5 | quantize and search | `edge-dev.zip` of 2, `dev.npz` of 1 | [search](../results/runs/search/RUN.md) |
| 4 | Kaggle T4 | `STAGE = "qat"` (5 min) | data, output of 2, `qat-cal.json` of 3 in `results/runs/search/` | [qat](../results/runs/qat/RUN.md) |
| 5 | Pi 5 | measure QAT, freeze, time C++ | `qat.zip` of 4 | [native](../results/runs/native/RUN.md) |
| 6 | Kaggle T4 | `STAGE = "eval"` (4 min) | data, output of 4, `frozen.json` of 5 in `results/` | [eval](../results/runs/eval/RUN.md) |
| 7 | Pi 5 | held-out tables | `torch-eval.zip` of 6, the other files of `data` of 1 | [eval](../results/runs/eval/RUN.md) |

## Pi commands

Step 3 (about 16 min; keep the Pi otherwise idle, a browser tab can slow the timing noticeably):

```sh
unzip edge-dev.zip "export/*" -d artifacts
mkdir -p artifacts/data && cp dev.npz artifacts/data/
.venv/bin/python -m speechlift.search ptq   --models artifacts/export --dev artifacts/data/dev.npz --out artifacts/search
.venv/bin/python -m speechlift.search sweep --in artifacts/search --dev artifacts/data/dev.npz --out artifacts/search
.venv/bin/python -m speechlift.search qat-cal --in artifacts/search --out artifacts/search/qat-cal.json
```

Step 5 (needs the native build from the README):

```sh
unzip qat.zip -d artifacts/qat
.venv/bin/python -m speechlift.search measure --qat artifacts/qat --dev artifacts/data/dev.npz
.venv/bin/python -m speechlift.search freeze --in artifacts/search --qat artifacts/qat --out artifacts/frozen.json
.venv/bin/python -m speechlift.search bench-cpp --frozen artifacts/frozen.json --dev artifacts/data/dev.npz --out artifacts/bench-cpp.json
.venv/bin/python scripts/parity_dev.py artifacts/parity.csv   # C++ against Python, uses models/
```

Step 7 (about 19 min; opens the test set, so only after the freeze):

```sh
unzip torch-eval.zip -d artifacts/torch-eval
cp test.npz challenge.npz manifest.jsonl report.json artifacts/data/
.venv/bin/python -m speechlift.evaluate report --data artifacts/data --torch-results artifacts/torch-eval \
    --frozen artifacts/frozen.json --bench artifacts/search --out results
```

Repeating step 7 on the same files gives identical tables. Timings and retrained models will differ slightly.
