# CAVERS

CAVERS is a community audio-visual emotion recognition project. The released predictor uses speech when audio decodes and falls back to video when it cannot. The original notebooks and academic reports describe the earlier experiments.

## Predict one MP4

From a checkout of this repository, use Python 3.11 or 3.12. The two fitted classifiers and the Phase 5 policy are included.

```sh
python3 -m pip install -r requirements-predict.txt
python3 -m cavers.predict path/to/clip.mp4
```

The command writes JSON with the inference `mode`, routing `reason`, predicted `emotion`, seven named class `scores`, and the classifier's SHA-256. Audio is the default because it achieved the highest development macro-F1. It uses up to the first five seconds of the first audio track, even when the video is absent or unreadable. Decodable silence follows the audio path. After resampling to 16 kHz, the predictor keeps at most 80,000 samples, including when FFmpeg emits a few extra samples at the cutoff.

If audio is missing or fails to decode, the command tries the Phase 4 full-frame model on 16 sampled video frames and reports `mode=video` and `reason=audio_unavailable`. If neither track decodes, it exits with a nonzero status and writes an error to stderr. Classifier and checkpoint failures also surface as errors.

On first use the audio path downloads and verifies the pinned Microsoft WavLM Base checkpoint (about 360 MiB). For offline use, pass `--checkpoint /path/to/checkpoint` containing the pinned `config.json` and `pytorch_model.bin`, or use the populated Hugging Face cache with `HF_HUB_OFFLINE=1`. The video fallback uses Keras ImageNet ResNet50 weights and requires a populated Keras cache for offline use. The predictor verifies the selected classifier against the [released policy](benchmarks/phase-5-policy.json) before loading it.

## Final MELD test results

The [frozen Phase 6 policy](https://github.com/Divyanshu-Mathur/Project-1-Community-Audio-Visual-Emotion-Recognition-System/commit/4695141c537bc98b04409c7267b44fb0dc60b893) scored **2,598 of 2,610 official test MP4s** (99.54% coverage). All model choices and the audio-to-video fallback rule were fixed before this run. The audio path scored 2,598 clips and the video fallback scored 0.

The frozen encoder rejected 12 clips where FFmpeg returned more than 80,000 samples for the five-second audio window. The published evaluation reproduces that release’s handling of oversized decoder output. These failures are recorded in the prediction CSV. With every failed prediction counted as incorrect, accuracy across all 2,610 annotations was **44.25%**. An initial run stopped at the first such error. The completed run counted failures using the same weights, input capacity, and routing policy.

| Method | Scored-clip accuracy | Scored-clip macro-F1 |
| --- | ---: | ---: |
| Released policy | 44.46% | 0.2153 |
| Always predict neutral (training majority) | 48.19% | 0.0929 |

| Emotion | Scored clips | Recall | F1 |
| --- | ---: | ---: | ---: |
| Anger | 343 | 28.28% | 0.3374 |
| Disgust | 67 | 1.49% | 0.0174 |
| Fear | 50 | 0.00% | 0.0000 |
| Joy | 400 | 16.50% | 0.1910 |
| Neutral | 1,252 | 73.56% | 0.6352 |
| Sadness | 208 | 8.17% | 0.1118 |
| Surprise | 278 | 19.06% | 0.2146 |

The support-weighted F1 was 0.4124. Evaluation took 293.7 seconds on an Apple M1 CPU, with median prediction time of 0.103 seconds after the first clip. The timer includes model initialization, input hashing and prediction for the split. Download and extraction took place beforehand.

The [machine-readable report](benchmarks/phase-7-test.json) includes the confusion matrix, precision, coverage, software versions and artifact hashes. The [per-clip results](benchmarks/phase-7-predictions.csv) record the source MP4 hash, expected label, prediction, mode and seven scores. Coverage uses every annotated utterance as its denominator. The accuracy, macro-F1, and per-emotion table above use the clips that received predictions. This split has now been used for final evaluation.

To reproduce the published result, use the [pinned MELD media](https://huggingface.co/datasets/declare-lab/MELD/blob/9abc51ee7903424ffb971297608aa6d3d0de3bfa/MELD.Raw.tar.gz) and [test annotations](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD/test_sent_emo.csv). Extract `test.tar.gz` under the data root so that it contains `output_repeated_splits_test/`. The verified SHA-256 of the inner test archive is `aad5bb0514e5d514b920a4ce31f21e148796e5368b760cebcf0d389224600543`.

```sh
python3 -m pip install -r requirements-predict.txt
python3 -m cavers.evaluate --data-root data/MELD.Raw \
  --metadata-dir data/meld-annotations --output artifacts/final-test
```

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

## Extract features

Use Python 3.11 or 3.12 for the feature dependencies. The FFmpeg wheel supplies a local decoder on supported platforms. Video extraction downloads Keras ImageNet weights on the first run.

```sh
python3 -m pip install -r requirements-features.txt
python3 -m cavers.features --data-root data/MELD.Raw --train-subset
```

Omit `--train-subset` to process all included clips in the manifest. Use `--modality audio` or `--modality video` to run a single extractor. Each output is a pickle-free NPZ file under `artifacts/features/<modality>/<split>/`. The loader checks clip ID, settings, shape, dtype, and finite values. Repeating the command reuses valid files when their source content and extraction settings match. Each file is committed to disk atomically, so a stopped run can resume.

Audio uses 16 kHz mono, truncated or zero-padded to five seconds, with 13 MFCC values averaged over time. An audio track containing silence is valid. A missing audio track is recorded as a failure. Video uses 16 evenly spaced RGB frames and ImageNet ResNet50 pooled embeddings. Short clips reuse sampled frames when needed. Inspect `extraction-report.json` for counts and failed clips after each run.

## Train and run the audio baseline

```sh
python3 -m pip install -r requirements-audio.txt
python3 -m cavers.features --data-root data/MELD.Raw --modality audio
python3 -m cavers.audio_model train
python3 -m cavers.audio_model predict path/to/clip.mp4
```

For a small training run, add `--train-subset` to the training command. Extract all available audio first if you also want development metrics. The trainer checks that training features cover all seven classes. It reports feature coverage and compares the Random Forest with the training majority class on available official development clips. Use the complete development split for a representative comparison. Test clips are excluded from training and scoring.

The bundle at `artifacts/audio.skops` stores the fitted forest, extractor settings, class order, and training report. The prediction command checks compatibility before using the same MFCC extractor on the input clip. Use locally generated bundles or bundles from a trusted source.

## Reproduce the Phase 3.1 audio benchmark

The Random Forest trained on 9,988 of 9,989 annotated training clips. The development evaluation covered 1,108 of 1,109 clips. The mirror was missing one clip per split.

| Model | Development accuracy | Macro-F1 |
| --- | ---: | ---: |
| 13-MFCC Random Forest | 42.33% | 0.0873 |
| Always predict neutral | 42.33% | 0.0850 |

The forest predicted neutral on 1,092 of 1,108 clips. It recognized one joy clip and had zero recall for the other five non-neutral classes. The test split is reserved for final evaluation. The mirror has a different audio downmix gain from direct MP4 decoding, so these metrics apply to the pinned FLAC source. See the [benchmark report](benchmarks/phase-3.1-audio.json) for the excluded clip IDs, archive hashes, settings, and measurements.

Use the [official MELD annotation CSVs](https://github.com/declare-lab/MELD/tree/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD) and the [pinned MELD audio mirror](https://huggingface.co/datasets/ajyy/MELD_audio/tree/04d12620645c045d6bcae5f04094d29f586ea6aa/archive). Extract `train.tar.gz` and `dev.tar.gz` from the mirror into one directory so it contains `train/dia*_utt*.flac` and `dev/dia*_utt*.flac`. Use a separate feature cache for this source.

```sh
python3 -m pip install -r requirements-audio.txt
python3 -m cavers.prepare --audio-flac --data-root data/MELD-audio \
  --metadata-dir data/meld-annotations --output artifacts/audio-benchmark/manifest.json
python3 -m cavers.features --manifest artifacts/audio-benchmark/manifest.json \
  --data-root data/MELD-audio --modality audio --output artifacts/audio-benchmark/features
python3 -m cavers.audio_model train --manifest artifacts/audio-benchmark/manifest.json \
  --features artifacts/audio-benchmark/features --bundle artifacts/audio-benchmark/audio.skops
```

The report gives accuracy, macro-F1, per-emotion recall, and confusion matrices. Matrix rows are true labels and columns are predictions, both in the reported class order. For an equivalent split selection from the original MP4 archive, use the standard media manifest and pass `--split train --split dev` to feature extraction.

## Compare and run the Phase 3 speech models

The speech benchmark uses the same pinned MELD audio source, manifest, and five-second input limit as Phase 3.1. It compares the MFCC forest, MFCC logistic regression, and frozen WavLM Base using mean pooling or learned attention over eight temporal segments. Class weighting is evaluated with the same training examples. Selection uses development macro-F1.

All candidates used 9,988 training clips and 1,108 development clips, with complete feature coverage across the Phase 3.1 manifest.

| Audio architecture | Development accuracy | Macro-F1 |
| --- | ---: | ---: |
| MFCC Random Forest | 42.33% | 0.0873 |
| MFCC logistic regression | 42.87% | 0.1095 |
| WavLM mean pooling | 40.61% | **0.2509** |
| WavLM attention pooling | 41.97% | 0.2065 |
| WavLM mean pooling with class weighting | 23.38% | 0.1983 |
| WavLM attention pooling with class weighting | 26.53% | 0.2195 |

Mean-pooled WavLM was selected for its macro-F1. It improved recall for all six non-neutral emotions while reducing overall accuracy by 1.71 percentage points relative to the MFCC forest. Both WavLM pooling methods were evaluated with class weighting, which yielded a lower macro-F1 than the selected configuration. The [full benchmark report](benchmarks/phase-3-audio-models.json) records per-emotion scores, coverage, and timing.

The [Vesper repository](https://github.com/HappyColor/Vesper) supplies training code. This benchmark uses the first four layers of the [pinned Microsoft WavLM Base checkpoint](https://huggingface.co/microsoft/wavlm-base/tree/efa81aae7ff777e464159e0f877d54eac5b84f81) since a public Vesper-4 weight file could not be verified. Microsoft documents LibriSpeech-960 pretraining and links the [MIT license](https://github.com/microsoft/unilm/blob/master/LICENSE). The extractor verifies the configuration and weight file hashes before loading them.

```sh
python3 -m pip install -r requirements-speech.txt
RUN=artifacts/audio-benchmark
python3 -m cavers.speech_features --manifest "$RUN/manifest.json" \
  --data-root data/MELD-audio --output "$RUN/embeddings" --batch-size 256
python3 -m cavers.speech_model compare --manifest "$RUN/manifest.json" \
  --mfcc-features "$RUN/features" --speech-features "$RUN/embeddings" \
  --mfcc-bundle "$RUN/audio.skops" --bundle "$RUN/selected.skops" --report "$RUN/comparison.json"
python3 -m cavers.speech_model predict path/to/clip.mp4 --bundle "$RUN/selected.skops"
python3 -m cavers.speech_model export-dev --manifest "$RUN/manifest.json" \
  --mfcc-features "$RUN/features" --speech-features "$RUN/embeddings" \
  --bundle "$RUN/selected.skops" --output "$RUN/dev-predictions.jsonl"
```

Set `--device mps` on Apple Silicon or `--device cuda` on a supported GPU for feature extraction. Rerunning extraction reuses valid embeddings based on clip ID, source hash, and encoder settings. The development export includes each clip ID, named emotion scores, and the bundle hash. Development clips are held out of classifier fitting and used for model selection. Fitting a learned fusion model will still require out-of-fold audio and video predictions within the training split.

## Train and run the video baseline

Each candidate reads the same 16 sampled frames per clip. The pooled classifier averages the ResNet50 embeddings and fits a seven-class softmax layer. The BiLSTM preserves frame order and uses the notebook's three bidirectional layers (512, 256, and 128 units), pooling, and dense head. Both train for ten epochs with seed 42. Selection uses development macro-F1 with equal weight for each emotion.

The second view detects frontal faces on a copy of each sampled frame scaled to at most 320 pixels wide, then crops the original frame. When several faces are visible, it selects the face with the most lower-face motion relative to upper-face motion over two frames. It uses face area to break ties and the full frame when detection fails. This heuristic can select a listener, particularly during scene cuts or when the speaker is offscreen. The benchmark measures emotion classification. Speaker localization accuracy would require separate annotations.

The benchmark trained on 700 clips (100 per emotion) and evaluated 1,108 of 1,109 annotated development clips. The archive was missing `dev/dia110_utt7`. The test split is reserved for Phase 7.

| View and classifier | Dev accuracy | Dev macro-F1 |
| --- | ---: | ---: |
| Always neutral | 42.33% | 0.0850 |
| Full frame, pooled | 16.25% | 0.1296 |
| Full frame, BiLSTM | 14.71% | 0.0971 |
| Face heuristic, pooled | 14.35% | 0.1066 |
| Face heuristic, BiLSTM | 12.18% | 0.1005 |

**Full frame, pooled** had the highest development macro-F1. See the [video benchmark](benchmarks/phase-4-video.json) for per-emotion recall, confusion matrices, input hashes, fit times, and the fresh MP4 prediction check.

To run the benchmark winner on one MP4, install `requirements-audio.txt` and use the included classifier weights.

```sh
python3 -m cavers.video_model predict path/to/clip.mp4 --bundle benchmarks/phase-4-video.npz
```

The following commands select up to 100 training clips per emotion and evaluate all available development clips. Use the same feature directory for both extraction commands.

```sh
python3 -m pip install -r requirements-audio.txt
RUN=artifacts/phase4
DATA=data/MELD.Raw
python3 -m cavers.prepare --data-root "$DATA" --per-emotion 100 --seed 42 --output "$RUN/manifest.json"
for view in video face; do
  python3 -m cavers.features --manifest "$RUN/manifest.json" --data-root "$DATA" \
    --output "$RUN/features" --modality "$view" --split train --train-subset
  python3 -m cavers.features --manifest "$RUN/manifest.json" --data-root "$DATA" \
    --output "$RUN/features" --modality "$view" --split dev
done
python3 -m cavers.video_model compare --manifest "$RUN/manifest.json" --data-root "$DATA" \
  --features "$RUN/features" --train-subset --bundle "$RUN/video.npz" --report "$RUN/results.json"
python3 -m cavers.video_model predict path/to/clip.mp4 --bundle "$RUN/video.npz"
```

The comparison verifies source MP4 hashes for each cached view. The selected bundle contains numeric classifier weights, the view, extractor settings, and class order. Prediction also uses the Keras ImageNet ResNet50 weights downloaded at first use.

## Compare audio-video fusion

Phase 5 evaluated the Phase 3 mean-pooled WavLM audio model and Phase 4 full-frame pooled video model on the same 1,108 official development clips. Each score is paired by split-qualified clip ID and emotion name. The comparison rejects missing, duplicate, or incompatible predictions and checks that independently shuffling the input rows preserves the paired scores.

| Method | Development accuracy | Macro-F1 |
| --- | ---: | ---: |
| Audio only | **40.61%** | **0.2509** |
| Video only | 16.25% | 0.1296 |
| Equal probability average | 37.82% | 0.2295 |
| Learned logistic fusion | 27.89% | 0.2170 |

Audio alone remains the selected policy by development macro-F1. Averaging improved anger and sadness recall, while lower recall on other emotions reduced its overall score. The learned classifier improved joy recall from 16.6% to 29.4%, with neutral recall falling from 66.7% to 30.9%. The test split is reserved for Phase 7.

The logistic fusion classifier trained on 700 paired training clips (100 per emotion) from 452 dialogues. Five stratified folds grouped clips by dialogue. Each audio head, including its feature scaler, was refit on the Phase 3 training clips outside the held-out dialogues. Each video head was refit on the Phase 4 training subset outside the same dialogues. The fusion classifier received only these held-out predictions. Development scoring used the original Phase 3 and 4 bundles. All five fold-specific audio fits reached the Phase 3 solver limit of 500 iterations.

To reproduce the comparison, prepare the Phase 3 speech embeddings and the Phase 4 full-frame video cache using the commands above. The Phase 4 report supplies the paired clip IDs and expected video hashes.

```sh
python3 -m pip install -r requirements-speech.txt
AUDIO=artifacts/audio-benchmark
VIDEO=artifacts/phase4
python3 -m cavers.fusion --audio-bundle "$AUDIO/selected.skops" \
  --video-bundle benchmarks/phase-4-video.npz --video-report benchmarks/phase-4-video.json \
  --audio-manifest "$AUDIO/manifest.json" --video-manifest "$VIDEO/manifest.json" \
  --audio-root data/MELD-audio --speech-features "$AUDIO/embeddings" \
  --video-features "$VIDEO/features" --report artifacts/phase5/results.json \
  --policy artifacts/phase5/policy.json
```

The [fusion report](benchmarks/phase-5-fusion.json) includes per-emotion recall, confusion matrices, and the dialogue assignments for each fold. The [saved policy](benchmarks/phase-5-policy.json) records the selected method, the class order, the two base bundle hashes, and the fitted logistic coefficients for reproducing the learned candidate.
