"""Train and run the CAVERS audio-only Random Forest baseline."""

import argparse
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import skops.io
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from cavers.features import (
    audio_features,
    feature_path,
    load_features,
    read_manifest,
    settings,
    validate_features,
    write_atomic,
)
from cavers.prepare import EMOTIONS


def examples(clip_ids, clips, directory, config):
    values = []
    labels = []
    missing = []
    for clip_id in sorted(clip_ids):
        path = feature_path(directory, "audio", clip_id)
        try:
            values.append(load_features(path, "audio", clip_id, config))
        except FileNotFoundError:
            missing.append(clip_id)
        else:
            labels.append(clips[clip_id]["emotion"])
    return np.asarray(values), np.asarray(labels), missing


def scores(expected, predicted):
    return {"accuracy": accuracy_score(expected, predicted),
            "macro_f1": f1_score(expected, predicted, labels=EMOTIONS, average="macro", zero_division=0),
            "recall": dict(zip(EMOTIONS, recall_score(expected, predicted, labels=EMOTIONS,
                                                      average=None, zero_division=0).tolist())),
            "confusion_matrix": confusion_matrix(expected, predicted, labels=EMOTIONS).tolist(),
            "support": {label: int(np.count_nonzero(expected == label)) for label in EMOTIONS}}


def train(manifest_path, directory, bundle_path, subset, seed):
    manifest, clips = read_manifest(manifest_path)
    config = settings("audio")
    clip_ids = manifest["train_subset"]["clip_ids"] if subset else [
        key for key, clip in clips.items() if clip["split"] == "train"
    ]
    if any(clips[key]["split"] != "train" for key in clip_ids) or len(set(clip_ids)) != len(clip_ids):
        raise ValueError("Training IDs must be unique and belong to the train split")
    values, labels, missing = examples(clip_ids, clips, directory, config)
    unexpected = sorted(set(labels).difference(EMOTIONS))
    if unexpected:
        raise ValueError(f"Unknown training emotions: {unexpected}")
    missing_classes = sorted(set(EMOTIONS).difference(labels))
    if missing_classes:
        raise ValueError(f"Training features are missing for emotions: {', '.join(missing_classes)}")
    model = RandomForestClassifier(n_estimators=400, max_depth=7, min_samples_split=5, random_state=seed)
    fit_start = perf_counter()
    model.fit(values, labels)
    fit_seconds = perf_counter() - fit_start

    dev_ids = [key for key, clip in clips.items() if clip["split"] == "dev"]
    dev_values, dev_labels, dev_missing = examples(dev_ids, clips, directory, config)
    report = {
        "class_order": list(EMOTIONS),
        "seed": seed,
        "train_subset": subset,
        "model": type(model).__name__,
        "model_parameters": model.get_params(),
        "extractor": config,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "scikit_learn": version("scikit-learn"),
        "train": {"used": len(labels), "missing_feature_ids": missing,
                  "manifest_excluded": manifest.get("summary", {}).get("train", {}).get("excluded", 0),
                  "support": {label: int(np.count_nonzero(labels == label)) for label in EMOTIONS},
                  "classifier_fit_seconds": fit_seconds},
        "dev": {"used": len(dev_labels), "missing_feature_ids": dev_missing,
                "manifest_excluded": manifest.get("summary", {}).get("dev", {}).get("excluded", 0)},
    }
    if len(dev_labels):
        majority = Counter(labels).most_common(1)[0][0]
        predict_start = perf_counter()
        predictions = model.predict(dev_values)
        predict_seconds = perf_counter() - predict_start
        report["dev"].update(
            classifier_batch_seconds=predict_seconds,
            random_forest=scores(dev_labels, predictions),
            majority_class=majority,
            majority_baseline=scores(dev_labels, np.repeat(majority, len(dev_labels))),
        )

    bundle = {
        "schema_version": 1,
        "model": model,
        "class_order": list(EMOTIONS),
        "extractor": config,
        "scikit_learn": version("scikit-learn"),
        "manifest_sha256": report["manifest_sha256"],
        "seed": seed,
        "train_subset": subset,
        "report": report,
    }
    write_atomic(bundle_path, lambda stream: stream.write(skops.io.dumps(bundle)))
    return report


def load_bundle(path):
    bundle = skops.io.load(path, trusted=[])
    if (bundle["schema_version"] != 1 or bundle["extractor"] != settings("audio")
            or bundle["scikit_learn"] != version("scikit-learn")
            or bundle["class_order"] != list(EMOTIONS)
            or type(bundle["model"]) is not RandomForestClassifier
            or list(bundle["model"].classes_) != list(EMOTIONS)):
        raise ValueError("Audio model bundle does not match the supported extractor or class order")
    return bundle


def predict(bundle, values):
    model = bundle["model"]
    features = validate_features(values, "audio")
    probabilities = model.predict_proba(features[np.newaxis, :])[0]
    return {"emotion": str(model.classes_[np.argmax(probabilities)]),
            "scores": dict(zip(bundle["class_order"], map(float, probabilities)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--manifest", type=Path, default=Path("artifacts/meld-manifest.json"))
    training.add_argument("--features", type=Path, default=Path("artifacts/features"))
    training.add_argument("--bundle", type=Path, default=Path("artifacts/audio.skops"))
    training.add_argument("--train-subset", action="store_true")
    training.add_argument("--seed", type=int, default=42)
    prediction = commands.add_parser("predict")
    prediction.add_argument("clip", type=Path)
    prediction.add_argument("--bundle", type=Path, default=Path("artifacts/audio.skops"))
    args = parser.parse_args()
    try:
        if args.command == "train":
            result = train(args.manifest, args.features, args.bundle, args.train_subset, args.seed)
        else:
            result = predict(load_bundle(args.bundle), audio_features(args.clip))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Audio model failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
