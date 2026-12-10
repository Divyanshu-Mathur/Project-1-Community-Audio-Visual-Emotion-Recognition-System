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

## Development roadmap

Phase 1 delivers the MELD manifest and training subset described above. The remaining phases build on that manifest in order.

| Planned phase | Development | Completion check |
| --- | --- | --- |
| 2. Feature extraction | Generate 13 MFCC values per audio clip and 16 × 2,048 ResNet50 features per video. Save numeric arrays keyed by clip ID and record decode failures. | Reordering input clips preserves their features and labels. Interrupted extraction can resume. |
| 3. Audio baseline | Train a Random Forest on the new MFCC features and save its preprocessing settings and emotion order. | A fresh process predicts from an MP4 and reproduces the scores obtained from its cached features. |
| 4. Video baseline | Compare a classifier using averaged frame embeddings with the BiLSTM on the same development clips. | Both models have comparable development metrics, and the selected model reloads and predicts from video. |
| 5. Audio-video fusion | Join predictions by clip ID and emotion order. Compare probability averaging with a classifier trained on independent base-model predictions. | Shuffling either input preserves fusion scores. Evaluate all candidates on the same development clips. |
| 6. Single-clip prediction | Package the selected models, preprocessing, class labels, and versions behind one prediction command. Define behavior for missing audio or unreadable video. | A fresh checkout with the released bundle predicts from one MP4 and reports the mode, label, and class scores. |
| 7. Final evaluation | Freeze model choices, evaluate once on the official test split, and update the project results. | Publish accuracy, macro-F1, per-emotion scores, coverage, and the configuration needed to reproduce the comparison. |
