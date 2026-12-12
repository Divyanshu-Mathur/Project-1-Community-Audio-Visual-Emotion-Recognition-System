"""Compare audio classifiers and package frozen speech embeddings for prediction."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import skops.io
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cavers.audio_model import load_bundle as load_mfcc_bundle, scores
from cavers.features import decode_audio, feature_path, load_features, read_manifest, settings, write_atomic
from cavers.prepare import EMOTIONS
from cavers.speech_features import HIDDEN_SIZE, MODEL, SpeechEncoder, encoder_settings, read_frame_cache

SEGMENTS = 8
EPOCHS = 12


class AttentionHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(HIDDEN_SIZE)
        self.attention = torch.nn.Linear(HIDDEN_SIZE, 1)
        self.classifier = torch.nn.Linear(HIDDEN_SIZE, len(EMOTIONS))

    def forward(self, sequence):
        sequence = self.norm(sequence)
        weights = self.attention(sequence).softmax(dim=1)
        return self.classifier((sequence * weights).sum(dim=1))


def reduce_frames(frames):
    values = frames.astype(np.float32)
    groups = np.array_split(values, min(len(values), SEGMENTS))
    segments = np.stack([group.mean(axis=0) for group in groups])
    if len(segments) < SEGMENTS:
        segments = segments[np.linspace(0, len(segments) - 1, SEGMENTS, dtype=int)]
    return values.mean(axis=0), segments


def load_split(clips, split, mfcc_dir, speech_dir):
    mfcc, means, segments, labels, used, missing = [], [], [], [], [], []
    mfcc_config, speech_config = settings("audio"), encoder_settings()
    for key, clip in sorted(clips.items()):
        if clip["split"] != split:
            continue
        try:
            frames, digest = read_frame_cache(feature_path(speech_dir, "speech", key), key, speech_config)
            audio = load_features(feature_path(mfcc_dir, "audio", key), "audio", key, mfcc_config, digest)
        except FileNotFoundError:
            missing.append(key)
            continue
        mean, sequence = reduce_frames(frames)
        mfcc.append(audio)
        means.append(mean)
        segments.append(sequence)
        labels.append(clip["emotion"])
        used.append(key)
    if not used:
        raise ValueError(f"No common MFCC and speech features for {split}")
    return {"mfcc": np.stack(mfcc), "mean": np.stack(means), "attention": np.stack(segments),
            "labels": np.asarray(labels), "used": used, "missing": missing}


def train_attention(features, labels, seed, weighted):
    torch.manual_seed(seed)
    module = AttentionHead()
    targets = torch.tensor([EMOTIONS.index(label) for label in labels])
    values = torch.from_numpy(features)
    weights = None
    if weighted:
        weights = len(labels) / (len(EMOTIONS) * torch.bincount(targets, minlength=len(EMOTIONS)))
    loss = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.001)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(targets)).split(128):
            optimizer.zero_grad()
            loss(module(values[batch]), targets[batch]).backward()
            optimizer.step()
    return {name: value.detach().numpy().copy() for name, value in module.state_dict().items()}


def probabilities(family, model, values):
    if family != "attention":
        return model.predict_proba(values)
    attention = AttentionHead().eval()
    attention.load_state_dict({key: torch.from_numpy(value) for key, value in model.items()})
    with torch.inference_mode():
        return torch.cat([attention(batch).softmax(dim=1)
                          for batch in torch.from_numpy(values).split(256)]).numpy()


def compare(args):
    manifest, clips = read_manifest(args.manifest)
    training = load_split(clips, "train", args.mfcc_features, args.speech_features)
    dev = load_split(clips, "dev", args.mfcc_features, args.speech_features)
    if set(training["labels"]) != set(EMOTIONS):
        raise ValueError("The training split must cover all seven emotions")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    baseline = load_mfcc_bundle(args.mfcc_bundle)
    if (baseline["manifest_sha256"] != manifest_hash or baseline["train_subset"]
            or baseline["report"]["train"]["used"] != len(training["used"]) or training["missing"]):
        raise ValueError("Use the full MFCC model from the same manifest and complete training caches")

    results = {}
    winner = None
    for name, family, weighted in [
        ("mfcc_forest", "mfcc", False), ("mfcc_logistic", "mfcc", False),
        ("wavlm_mean", "mean", False), ("wavlm_attention", "attention", False),
        ("wavlm_mean_balanced", "mean", True), ("wavlm_attention_balanced", "attention", True),
    ]:
        started = perf_counter()
        if name == "mfcc_forest":
            model = baseline["model"]
        elif family == "attention":
            model = train_attention(training[family], training["labels"], args.seed, weighted)
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=500, class_weight="balanced" if weighted else None))
            model.fit(training[family], training["labels"])
        fit_seconds = None if name == "mfcc_forest" else perf_counter() - started
        started = perf_counter()
        predicted = probabilities(family, model, dev[family])
        predict_seconds = perf_counter() - started
        result = scores(dev["labels"], np.asarray(EMOTIONS)[predicted.argmax(axis=1)])
        result.update(fit_seconds=fit_seconds, dev_classifier_seconds=predict_seconds)
        results[name] = result
        if winner is None or result["macro_f1"] > results[winner["name"]]["macro_f1"]:
            winner = {"name": name, "family": family, "model": model}
        print(f"{name}: macro-F1 {result['macro_f1']:.4f}", flush=True)

    metadata = {
        "schema_version": 1, "class_order": list(EMOTIONS), "seed": args.seed,
        "speech_encoder": encoder_settings(), "mfcc_extractor": settings("audio"),
        "scikit_learn": version("scikit-learn"), "attention_segments": SEGMENTS,
        "attention_epochs": EPOCHS, "manifest_sha256": manifest_hash,
    }
    bundle = {**metadata, **winner}
    write_atomic(args.bundle, lambda stream: stream.write(skops.io.dumps(bundle)))
    report = {
        **metadata, "selected": winner["name"], "selection_metric": "dev_macro_f1",
        "candidates": results,
        "coverage": {split: {"evaluated": len(data["used"]), "missing_features": data["missing"],
                             "manifest_excluded": manifest["summary"][split]["excluded"]}
                     for split, data in [("train", training), ("dev", dev)]},
    }
    write_atomic(args.report, lambda stream: stream.write((json.dumps(report, indent=2) + "\n").encode()))


def load_selected(path):
    bundle = skops.io.load(path, trusted=[])
    if (bundle["schema_version"] != 1 or bundle["class_order"] != list(EMOTIONS)
            or bundle["scikit_learn"] != version("scikit-learn")
            or bundle["speech_encoder"] != encoder_settings()
            or bundle["mfcc_extractor"] != settings("audio")
            or bundle["attention_segments"] != SEGMENTS):
        raise ValueError("Incompatible selected audio bundle")
    return bundle


def predict_clip(args):
    from cavers.features import audio_features

    bundle = load_selected(args.bundle)
    family = bundle["family"]
    if family == "mfcc":
        values = audio_features(args.clip)
    else:
        encoder = SpeechEncoder(args.checkpoint, args.device)
        frames = encoder.frames([decode_audio(args.clip)])[0]
        mean, segments = reduce_frames(frames)
        values = mean if family == "mean" else segments
    row = probabilities(family, bundle["model"], values[np.newaxis])[0]
    print(json.dumps({"emotion": EMOTIONS[int(row.argmax())], "model_version": bundle["name"],
                      "scores": dict(zip(EMOTIONS, map(float, row)))}, indent=2))


def export_dev(args):
    bundle = load_selected(args.bundle)
    _, clips = read_manifest(args.manifest)
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != bundle["manifest_sha256"]:
        raise ValueError("Export requires the bundle's original manifest")
    dev = load_split(clips, "dev", args.mfcc_features, args.speech_features)
    outputs = probabilities(bundle["family"], bundle["model"], dev[bundle["family"]])
    model_hash = hashlib.sha256(args.bundle.read_bytes()).hexdigest()
    records = [
        {"clip_id": key, "split": "dev", "model_version": bundle["name"], "bundle_sha256": model_hash,
         "base_model_trained_on_clip": False, "scores": dict(zip(EMOTIONS, map(float, row)))}
        for key, row in zip(dev["used"], outputs)
    ]
    write_atomic(args.output, lambda stream: stream.write(
        "".join(json.dumps(record) + "\n" for record in records).encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("compare")
    export = commands.add_parser("export-dev")
    prediction = commands.add_parser("predict")
    for command in (training, export, prediction):
        command.add_argument("--bundle", type=Path, required=True)
    for command in (training, export):
        for name in ("manifest", "mfcc-features", "speech-features"):
            command.add_argument(f"--{name}", type=Path, required=True)
    training.add_argument("--mfcc-bundle", type=Path, required=True)
    training.add_argument("--report", type=Path, required=True)
    training.add_argument("--seed", type=int, default=42)
    export.add_argument("--output", type=Path, required=True)
    prediction.add_argument("clip", type=Path)
    prediction.add_argument("--checkpoint", default=MODEL)
    prediction.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        {"compare": compare, "predict": predict_clip, "export-dev": export_dev}[args.command](args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Speech model failed: {error}\n")


if __name__ == "__main__":
    main()
