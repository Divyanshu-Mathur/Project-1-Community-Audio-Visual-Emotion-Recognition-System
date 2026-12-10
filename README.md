# CAVERS

CAVERS is a community audio-visual emotion recognition project. Phase 1 builds the clip manifest for feature extraction and evaluation. The original notebooks and academic reports describe the earlier experiments.

## Prepare MELD

Use Python 3.9 or newer. The preparation command uses the standard library. FFmpeg is needed later for audio extraction. Phase 1 checks filenames and file sizes without decoding media.

Download the raw archive from the [official MELD dataset page](https://affective-meld.github.io/). From the repository root, extract the outer archive and then each of the three inner archives. Set the first path to your downloaded file.

```sh
MELD_ARCHIVE=/path/to/MELD.Raw.tar.gz
mkdir -p data
tar -xzf "$MELD_ARCHIVE" -C data
for split in train dev test; do
  tar -xzf "data/MELD.Raw/$split.tar.gz" -C data/MELD.Raw
done
```

The expected layout is shown below. If you have the annotations in a separate folder, pass it with `--metadata-dir`. The CSV files are also available from the [upstream annotation directory](https://github.com/declare-lab/MELD/tree/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD).

```text
data/MELD.Raw/
  train_sent_emo.csv       train_splits/
  dev_sent_emo.csv         dev_splits_complete/
  test_sent_emo.csv        output_repeated_splits_test/
```

```sh
python3 -m cavers.prepare --data-root data/MELD.Raw \
  --output artifacts/meld-manifest.json --per-emotion 10 --seed 42
python3 -m unittest discover -s tests -v
```

## Read the manifest

- `clips` lists the official split, numeric dialogue and utterance IDs, emotion, clip ID, and MP4 path relative to the data root. For example, `train/dia0_utt0` and `test/dia0_utt0` identify different clips. Join audio, video, and labels on the full clip ID.
- `exclusions` records each annotated clip whose expected MP4 is missing or empty, with the reason and expected path. `summary` gives included and excluded counts by split and emotion. Review these counts before training, especially on a partial download.
- `train_subset.clip_ids` selects up to ten available training clips per emotion by default. Candidates are ranked by SHA-256 of the UTF-8 string `{seed}/{clip_id}`. The selected IDs and settings are saved with the full manifest. The official development and test membership is preserved.
- Duplicate clip IDs (including conflicting labels), invalid numeric IDs, unknown emotions, missing required columns, missing split directories, and empty annotation files stop preparation. A failed validation preserves an existing manifest.

Manifest ordering and subset selection are independent of CSV row order and absolute installation path. Repeating the command with the same annotations, available clips, and arguments produces byte-identical JSON.
