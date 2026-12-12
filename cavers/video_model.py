"""Compare video heads on aligned MELD clips and run the selected model on an MP4."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from cavers.audio_model import scores
from cavers.features import VideoExtractor, feature_path, load_features, read_manifest, settings, write_atomic
from cavers.prepare import EMOTIONS


HEADS = ("mean", "bilstm")
VIEWS = ("video", "face")


def build_head(name):
    layers = tf.keras.layers
    inputs = layers.Input((16, 2048))
    if name == "mean":
        features = layers.GlobalAveragePooling1D()(inputs)
    elif name == "bilstm":
        features = inputs
        for units, dropout in ((512, 0.35), (256, 0.40), (128, 0.35)):
            features = layers.Bidirectional(layers.LSTM(units, return_sequences=True))(features)
            features = layers.BatchNormalization()(features)
            features = layers.Dropout(dropout)(features)
        features = layers.GlobalAveragePooling1D()(features)
        for units, dropout in ((256, 0.35), (128, 0.40)):
            features = layers.Dense(units, activation="relu")(features)
            features = layers.BatchNormalization()(features)
            features = layers.Dropout(dropout)(features)
    else:
        raise ValueError(f"Unknown video head: {name}")
    outputs = layers.Dense(len(EMOTIONS), activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy")
    return model


def save_bundle(path, model, name, view):
    metadata = dict(schema_version=1, head=name, view=view, extractor=settings(view),
                    class_order=list(EMOTIONS))
    weights = {f"weight_{i}": w for i, w in enumerate(model.get_weights())}
    write_atomic(path, lambda stream: np.savez(stream, metadata=json.dumps(metadata), **weights))


def load_bundle(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        view = metadata["view"]
        if (metadata["schema_version"] != 1 or view not in VIEWS or metadata["extractor"] != settings(view)
                or metadata["class_order"] != list(EMOTIONS)):
            raise ValueError("Incompatible video model bundle")
        model = build_head(metadata["head"])
        weights = [archive[f"weight_{i}"] for i in range(len(model.weights))]
        if any(not np.isfinite(w).all() for w in weights):
            raise ValueError("Invalid video model weights")
        model.set_weights(weights)
    return model, view


def batch_scores(model, features):
    return np.concatenate([model(features[i:i + 32], training=False).numpy()
                           for i in range(0, len(features), 32)])


def compare(manifest_path, root, cache, bundle, epochs, seed, train_subset=False):
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    manifest, clips = read_manifest(manifest_path)
    ids = {split: sorted(k for k, row in clips.items() if row["split"] == split) for split in ("train", "dev")}
    if train_subset:
        selected = manifest["train_subset"]["clip_ids"]
        if len(set(selected)) != len(selected) or not set(selected).issubset(ids["train"]):
            raise ValueError("Invalid training subset")
        ids["train"] = sorted(selected)
    labels = {split: np.array([clips[k]["emotion"] for k in keys]) for split, keys in ids.items()}
    if set(labels["train"]) != set(EMOTIONS) or not len(labels["dev"]):
        raise ValueError("Need training examples for all emotions and development examples")
    target = np.array([EMOTIONS.index(label) for label in labels["train"]])
    # Require identical source bytes across views. A missing cache aborts the comparison.
    digests = {}
    root = root.resolve()
    for keys in ids.values():
        for key in keys:
            path = (root / clips[key]["video_path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Video outside data root: {key}")
            with path.open("rb") as stream:
                digests[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(seed=seed, epochs=epochs, batch_size=32, class_order=list(EMOTIONS),
                  manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  source_sha256=digests, coverage={s: manifest["summary"][s] for s in ids},
                  used={s: len(keys) for s, keys in ids.items()},
                  train_subset=train_subset, candidates={}, selection_metric="dev macro_f1")
    train_counts = manifest["summary"]["train"]["by_emotion"]
    majority = max(EMOTIONS, key=lambda label: train_counts[label]["included"] + train_counts[label]["excluded"])
    report["annotated_training_majority_baseline"] = dict(label=majority, **scores(
        labels["dev"], np.repeat(majority, len(labels["dev"]))))
    best = -1
    tf.config.experimental.enable_op_determinism()
    for view in VIEWS:
        config = settings(view)
        samples = {split: np.stack([load_features(feature_path(cache, view, key), view, key, config,
                                                  digests[key]) for key in keys]) for split, keys in ids.items()}
        for name in HEADS:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            rng = np.random.default_rng(seed)
            model = build_head(name)
            start = perf_counter()
            for _ in range(epochs):
                order = rng.permutation(len(target))
                for i in range(0, len(order), 32):
                    batch = order[i:i + 32]
                    model.train_on_batch(samples["train"][batch], target[batch])
            fit_seconds = perf_counter() - start
            start = perf_counter()
            probabilities = batch_scores(model, samples["dev"])
            if (not np.isfinite(probabilities).all()
                    or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
                raise ValueError(f"Invalid probabilities from {view} {name}")
            predicted = np.asarray(EMOTIONS)[probabilities.argmax(axis=1)]
            metrics = scores(labels["dev"], predicted)
            candidate = f"{view}_{name}"
            report["candidates"][candidate] = dict(**metrics, fit_seconds=fit_seconds,
                                                    dev_head_seconds=perf_counter() - start)
            print(f"{candidate}: dev macro-F1 {metrics['macro_f1']:.4f}, "
                  f"accuracy {metrics['accuracy']:.2%}", file=sys.stderr, flush=True)
            if metrics["macro_f1"] > best:
                best = metrics["macro_f1"]
                report["selected"] = candidate
                best_weights = model.get_weights()
                best_head, best_view = name, view
                reference = samples["dev"][:8].copy(), probabilities[:8].copy()
        del samples
    tf.keras.backend.clear_session()
    winner = build_head(best_head)
    winner.set_weights(best_weights)
    save_bundle(bundle, winner, best_head, best_view)
    loaded, loaded_view = load_bundle(bundle)
    if loaded_view != best_view:
        raise ValueError("Saved view mismatch")
    np.testing.assert_allclose(batch_scores(loaded, reference[0]), reference[1], atol=1e-6)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("compare")
    training.add_argument("--manifest", type=Path, required=True)
    training.add_argument("--data-root", type=Path, required=True)
    training.add_argument("--features", type=Path, required=True)
    training.add_argument("--report", type=Path, required=True)
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--train-subset", action="store_true")
    training.add_argument("--seed", type=int, default=42)
    prediction = commands.add_parser("predict")
    prediction.add_argument("clip", type=Path)
    for command in (training, prediction):
        command.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        result = compare(args.manifest, args.data_root, args.features, args.bundle, args.epochs, args.seed, args.train_subset)
        write_atomic(args.report, lambda stream: stream.write((json.dumps(result, indent=2) + "\n").encode()))
        print(result["selected"])
    else:
        model, view = load_bundle(args.bundle)
        values = VideoExtractor(face=view == "face")(args.clip)
        probabilities = batch_scores(model, values[None])[0]
        print(json.dumps(dict(emotion=EMOTIONS[probabilities.argmax()],
                              scores=dict(zip(EMOTIONS, map(float, probabilities)))), indent=2))


if __name__ == "__main__":
    main()
