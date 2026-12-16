# Data: sources, splits and preparation

SpeechLift trains and evaluates on simulated soundtrack mixes at mono 16 kHz. This file lists
every source, its revision, hashes and licence, and the rules `python -m speechlift.data prepare`
follows. Preparation runs in a Kaggle CPU session; raw archives never land on the Pi. The archive
layout and usable counts below are checked during that session (Task 4) and recorded in each
output's `report.json`.

## Sources

### Primary: Divide and Remaster (DnR) v2

- Record: <https://zenodo.org/records/6949108> (DOI 10.5281/zenodo.6949108), by Darius Petermann,
  Gordon Wichern, Zhong-Qiu Wang and Jonathan Le Roux. Licence: CC BY 4.0. The mixtures are built
  from LibriSpeech, the Free Music Archive and FSD50K.
- Content: 60 s mono 44.1 kHz 32-bit WAV. Each mixture directory holds `mix.wav`, `speech.wav`,
  `music.wav`, `sfx.wav` and `annots.csv`. Official splits `tr`/`cv`/`tt` hold 3406/487/973 mixtures.
- Transport: 11 gzip parts of one tar, 116.4 GB in total (about 200 GB unpacked), streamed and
  never extracted to disk.
  - Primary: `https://zenodo.org/records/6949108/files/dnr_v2.tar.gz.NN`
  - Mirror (byte-identical copy, used for the single retry):
    `https://huggingface.co/datasets/Den4ikAI/DnR-v2/resolve/243c36f82ab9433b2f351ac43fe9ef94ef0c1b77/dnr_v2.tar.gz.NN`

| Part | Bytes | MD5 |
|---|---|---|
| dnr_v2.tar.gz.00 | 10737418240 | c4d200e054e2b80b82bdaf70bd9927a2 |
| dnr_v2.tar.gz.01 | 10737418240 | f5ad60624a69c1760de6289a0e4f391a |
| dnr_v2.tar.gz.02 | 10737418240 | 41cd14f12b90a6347afac1e3fad8506a |
| dnr_v2.tar.gz.03 | 10737418240 | cf5ec720d68f90ef461fe1713118913b |
| dnr_v2.tar.gz.04 | 10737418240 | 8f56a37b39ce65df6aca66fc07159d77 |
| dnr_v2.tar.gz.05 | 10737418240 | b6d4bc7a2592bf09e5985beb2492cbd9 |
| dnr_v2.tar.gz.06 | 10737418240 | 23e9ce5861fa33b1667ba303cf759e0e |
| dnr_v2.tar.gz.07 | 10737418240 | 8e8c115fcd083bc4215e51e36709e6a1 |
| dnr_v2.tar.gz.08 | 10737418240 | 8c3d65ebf197abb5054edfc8e6f77eb8 |
| dnr_v2.tar.gz.09 | 10737418240 | eabe1367b91c12c3ccb9d160ddcf2aff |
| dnr_v2.tar.gz.10 | 9046014144 | e06ae1858761341365579de3a1228dc1 |

Names, sizes and MD5s are taken from the mirror's README at revision
`243c36f82ab9433b2f351ac43fe9ef94ef0c1b77`, which states they match the Zenodo files.

### Language challenge

- English: LibriSpeech `test-other`, <https://www.openslr.org/12/>, fetched from
  `https://openslr.trmal.net/resources/12/test-other.tar.gz` (328 MB). CC BY 4.0.
- German and Spanish: Multilingual LibriSpeech (MLS), <https://www.openslr.org/94/>, CC BY 4.0.
  Read from the Hugging Face copy `facebook/multilingual_librispeech` at revision
  `2e83e61823b4c47dcbcb1980bb88601274127609`, files `german/test-00000-of-00001.parquet` and
  `spanish/test-00000-of-00001.parquet`, columns `audio.bytes`, `speaker_id` and `id`. The SHA256 of
  each downloaded parquet is recorded in `report.json`.

### Singing challenge

- VocalSet 1.1, <https://zenodo.org/records/1203819>: solo singing from 20 singers.
  `https://zenodo.org/records/1203819/files/VocalSet11.zip`, 2.1 GB, MD5
  `0c09396242f946e7111ad7d8fc649b81`. CC BY 4.0. Only WAV files under an `excerpts` directory are
  used; the singer is the `maleN` or `femaleN` directory in the member path.

### Fallback (`--source stem-mix`)

- Speech: LibriSpeech `train-clean-100` / `dev-clean` / `test-clean` (6.3 GB / 337 MB / 346 MB)
  from `https://openslr.trmal.net/resources/12/{subset}.tar.gz`, mapped to train/dev/test. CC BY 4.0.
- Music: FMA small and metadata, <https://github.com/mdeff/fma>.
  `https://os.unil.cloud.switch.ch/fma/fma_metadata.zip` (342 MiB, SHA1
  `f0df49ffe5f2a6008d7dc83c6915b31835dfe733`) and `https://os.unil.cloud.switch.ch/fma/fma_small.zip`
  (7.2 GiB, SHA1 `ade154f733639d52e35e32f5593efe5be76c6d70`). Licences are per track.
- Effects: ESC-10, the CC BY subset of ESC-50, at revision
  `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6` (<https://github.com/karolpiczak/ESC-50>), fetched as
  `https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip`.
  ESC-50 as a whole is CC BY-NC 3.0; the ESC-10 subset is CC BY 3.0. Per-clip credits come from the
  repository's `LICENSE` file. The archive has no published hash, so its SHA256 is recorded in
  `report.json`.

## Fallback rule

`dnr-v2` is the primary source. If it fails (transport, archive integrity or count shortfall after
the one mirror retry), prep stops with the exact reason and the previous output stays in place. The
`stem-mix` source is then run by hand in a new session. Results from it are reported as fallback
data, with the new source and counts. If its split or licence audit fails, prep stops and waits for
a decision.

## Preparation rules (both sources)

- Decoding uses SoundFile. Multichannel audio is averaged to mono; nonfinite, truncated or
  undecodable audio fails the run (FMA MP3s that do not decode are dropped and logged instead).
- Each stem is resampled to 16 kHz with `scipy.signal.resample_poly`, factors reduced by the GCD
  (160/441 for 44.1 kHz).
- Each track is cut into nonoverlapping 4 s candidates (64,000 samples), at most 15 per track.
  A crop is valid when dialogue RMS ≥ 0.003 and background RMS ≥ 0.001, measured before any
  normalization. The background is `b = music + sfx`.
- Ranking key: SHA256 hex of `362|split|id|start`, with an empty start for whole tracks. `split`
  is the pack split name (`train`, `dev`, `test`). Ties break lexically on the id or start.
- DnR v2 keeps the 768/96/192 best-ranked eligible tracks from `tr`/`cv`/`tt`: two clips per training
  track, one per validation and test track (the best-ranked valid crops). A track is eligible when it
  has that many valid crops. A bounded best-N list per split holds only the selected crops, so tracks
  that cannot enter the selection are not decoded.
- Mixing: `b` is scaled to the target dialogue-to-background ratio (DBR). Training rows draw one
  DBR from {−6, 0, +6} dB uniformly (NumPy generator seeded 362, in rank order). Dev and test rows are
  built at all three ratios for each fixed clip. If the mixture peak exceeds 0.95, dialogue and
  background are scaled jointly so the peak is 0.95. `x = d + b` exactly.
- Count shortfalls fail the run with the exact counts.
- Split integrity: a source group appearing in two splits fails the run.

### Streaming and limits (DnR v2)

- Parts are read in order into one gzip reader and `tarfile.open(mode="r|")`; each part's MD5 (and
  size) is verified when its last byte has been read.
- Only regular files are accepted (directory entries are skipped; links and devices fail the run).
  A duplicate member name, a duplicate stem for a track, a track missing a stem or invalid audio
  fails the run.
- Members are grouped by official split and track ID. A track is passed on once its three stems
  are in and a member of another track arrives; `annots.csv` is attached only if it came first. If
  stems of different tracks interleave, the older open tracks are spooled to scratch disk, with a
  10 GiB ceiling.
- Data that is not gzip, or that fails to decode inside a part whose MD5 has not been verified yet
  (for example an error page served with HTTP 200), counts as a transport fault, so the mirror retry
  applies.
- Throughput is logged every GiB. After the first 2 GiB the run projects the full transfer; if that
  exceeds 8 h, or if the spool ceiling is reached, the primary attempt stops and the transport is
  retried once from the mirror within what is left of the same 8 h budget.
- Challenge inputs (LibriSpeech test-other, MLS, VocalSet) are fetched before the DnR stream, so a
  failure there never uses up the DnR retry.

### Stem-mix construction

- FMA: `tracks.csv` is read with its two header rows. Only `small`-subset tracks whose
  `(track, license)` is CC BY (any explicit version, no NC/ND/SA terms) or CC0 are used, with the
  official `training`/`validation`/`test` split. Each artist is kept only in their first split in
  test, dev, train order.
- ESC-10: clips credited CC BY or CC0 in `LICENSE`, folds 1–3 train, 4 dev, 5 test, each `src_file`
  group kept in one split; the first 4 s of each clip.
- For each of 192/48/96 eligible music tracks (hash order), one fixed 4 s music crop (the
  best-ranked crop with RMS ≥ 0.001) is paired with four successive hash-ordered LibriSpeech
  utterances of at least 4 s (first 4 s, RMS ≥ 0.003). Effects clips are hash-ordered within the
  split and cycled, scaled to the music crop's RMS before the mixture DBR is applied. This gives
  768/192/384 clips (dev and test at three ratios: 576 and 1152 rows).
- Groups are music tracks. Effects clips are reused across mixtures; `report.json` records the
  number of mixtures and distinct effects per split.

## Challenge packs

Built from held-out test backgrounds: for each selected test group, the background of its
best-ranked clip. Test groups are sorted by SHA256 of `362|test|group|`; ranks 1–48 are reserved for
the language conditions and ranks 49–80 for singing (one crop per group).

- Language: per English, German and Spanish, 12 speakers with four distinct 4 s utterance crops
  each (first 4 s of utterances of at least 4 s, RMS ≥ 0.003). Speakers are ordered by SHA256 of
  `362|condition|speaker|` and utterances by `362|condition|utterance|0`. Speakers are paired in rank order into
  12 bootstrap groups (`lang-00` … `lang-11`), so speaker k crop j of every language uses the same
  background. Mean dialogue RMS is matched across languages before mixing at a fixed 0 dB DBR. If a
  language has fewer than 12 speakers with four usable crops, all three conditions use that reduced
  number (minimum 8) and the reason is recorded in `report.json`; below 8 prep stops.
- Singing: 16 VocalSet singers with two 4 s crops each (nonoverlapping windows of excerpt files,
  RMS ≥ 0.003, best two by SHA256 of `362|singing|path|start`; singers ordered by
  `362|singing|singer|`), paired to the 32 singing backgrounds. Each pair yields a
  `background only` row and a `singing` row (the same background plus singing, no spoken dialogue).
  The singer is scaled to 0 dB against the background, and both rows share one peak scale factor.
  The singing is an artificial injection into music/effects backgrounds.

## Output format

`OUT/data/` contains `train.npz`, `dev.npz`, `test.npz`, `challenge.npz`, `manifest.jsonl` and
`report.json`.

- Every NPZ stores float32 `d` and `b` matrices of shape [N, 64000] and Unicode `ids` and `groups`.
  The mixture is `x = d + b`.
- `challenge.npz` adds float32 `v` (the injected singer; zeros for every other row) and Unicode
  `condition` (`english`, `german`, `spanish`, `background only`, `singing`).
- Each manifest row has `id`, `group`, `split`, `source`, `source_paths`, `start_samples`
  (16 kHz samples), `sha256` (of the row's float32 `d`, `b` and, for challenge rows, `v` bytes) and
  `licence`, plus `dbr_db`, revisions, annotations or credits where the source provides them.
- The output is written to a sibling `OUT/data.tmp-<pid>` and replaces `OUT/data` in one rename;
  a failed or interrupted run leaves the previous output unchanged. Each pack must stay under
  1.5 GiB.

## Exclusion policy

- Crops failing the RMS gates are not candidates; tracks without enough valid crops are not
  selected. Counts of seen, decoded and ineligible tracks per split are in `report.json`.
- Licences other than those listed above are excluded before selection.
- At scoring time a reference with RMS below 1e-5 (after centering for SI-SDR) is missing for that
  metric; exclusion counts are published with the results. Singing rows have no dialogue
  reference, so they are scored by output level and projected singer leakage instead of SI-SDR.
