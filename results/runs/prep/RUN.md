# Data prep run (Task 4)

- Notebook: https://www.kaggle.com/code/arrydauror/speechlift-run, **Version 2** ("prep dnr-v2 @dab635a"),
  saved run, CPU (no accelerator), internet on. Succeeded in 8361.7 s (2 h 19 min). Version 1 failed in
  24 s before any data work (Kaggle's Python has no ensurepip; fixed in dab635a).
- Source: private dataset `arrydauror/speechlift-src` v1 = code at commit 2e5f168 (prep code unchanged
  through dab635a; only the notebook changed).
- Image: gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66
- Environment lock: `requirements/prep.lock` (pip freeze of the prep venv).
- **Data mode: dnr-v2** (primary). No fallback. Transport: Zenodo record 6949108, 11 parts,
  108.4 GiB streamed at ~14.3 MiB/s; every part MD5-verified (listed in `report.json`).
- Selection: train 1895 tracks seen (1 ineligible), dev 257 (0), test 494 (1).
- Rows written: train 1536 (768 tracks × 2 clips), dev 288 (96 × 3 DBR), test 576 (192 × 3 DBR),
  challenge 208 (language 48 backgrounds × 3 conditions = 144; singing 32 × 2 conditions = 64).
- Challenge sources: English 33 speakers, German 30, Spanish 20 with ≥4 usable crops (12 needed each);
  VocalSet 20 singers with 2 usable crops (16 needed), 139 excerpts; VocalSet MD5 verified.
- Pack sizes: dev.npz 147,499,596 bytes; manifest.jsonl 19.54 MB.
- dev.npz SHA256 `028d5f3a995767bcbe211f8049498a1833bb5f0bb294853d5262d459b70af8bd` (downloaded to the
  Pi as `artifacts/data/dev.npz`, not in Git). Test and challenge packs stay on Kaggle until the freeze.
- The packs were copied unchanged from Version 2 into a clean output by the private notebook
  `speechlift-packs` Version 4 (`notebooks/data_copy.ipynb`, 2026-12-17), because a saved run mounts only
  the newest output of an attached notebook. SHA256 and bytes of every file:

| file | bytes | SHA256 |
|---|---|---|
| train.npz | 786,623,436 | `4444441a7388ecadd600afea7968817a1d4d3fb3299d4588fd079da3e7c666b1` |
| dev.npz | 147,499,596 | `028d5f3a995767bcbe211f8049498a1833bb5f0bb294853d5262d459b70af8bd` |
| test.npz | 294,998,220 | `36c7baffcf041bb36be810e49c0d9e5f1da83e2bb29e9d2104cdd1a09bcd693a` |
| challenge.npz | 159,796,208 | `f42cdec4298a9e065f24a7a9b44fce11b24600c7ee727424deaa336c091696f9` |
| manifest.jsonl | 19,544,217 | `ccf484ae82c81325db1cf206a15902a620a8879375143884f779b7977be6462c` |
| report.json | 1,904 | `c4a4a45bae6497f10109a7e0b558ff0f287525658e998d5477e04daed1cc0f5b` |
