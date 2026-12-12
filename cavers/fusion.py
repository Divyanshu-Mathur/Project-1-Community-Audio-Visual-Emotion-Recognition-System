"""Fit dialogue-disjoint late fusion and compare the selected MELD audio and video heads."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from cavers.audio_model import scores
from cavers.features import feature_path, load_features, read_manifest, settings, write_atomic
from cavers.prepare import EMOTIONS


def named_rows(ids, values):
    if len(ids) != len(values) or len(set(ids)) != len(ids):
        raise ValueError("Prediction rows require unique clip IDs and one vector per clip")
    return {key: dict(zip(EMOTIONS, map(float, row), strict=True)) for key, row in zip(ids, values)}


def aligned(ids, audio, video):
    keys = set(ids)
    if len(keys) != len(ids) or set(audio) != keys or set(video) != keys:
        raise ValueError("Prediction clip IDs must match the evaluation IDs exactly")
    rows = []
    for key in ids:
        pair = []
        for record in (audio[key], video[key]):
            if set(record) != set(EMOTIONS):
                raise ValueError(f"Emotion labels do not match for {key}")
            values = np.asarray([record[label] for label in EMOTIONS])
            if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-5):
                raise ValueError(f"Invalid probabilities for {key}")
            pair.extend(values)
        rows.append(pair)
    return np.asarray(rows)


def apply_policy(method, paired, learned):
    audio, video = np.split(paired, 2, axis=1)
    if method == "audio":
        return audio
    if method == "video":
        return video
    if method == "average":
        return (audio + video) / 2
    if method != "stacked":
        raise ValueError(f"Unknown fusion method: {method}")
    logits = paired @ np.asarray(learned["coefficients"]).T + learned["intercept"]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    write_atomic(path, lambda stream: stream.write((json.dumps(value, indent=2) + "\n").encode()))


def compare(args):
    import tensorflow as tf
    from cavers.speech_features import encoder_settings, read_frame_cache
    from cavers.speech_model import load_selected
    from cavers.video_model import build_head, batch_scores, load_bundle

    audio = load_selected(args.audio_bundle)
    video, view = load_bundle(args.video_bundle)
    previous = json.loads(args.video_report.read_text())
    hashes = {"audio": digest(args.audio_bundle), "video": digest(args.video_bundle)}
    if (audio["name"] != "wavlm_mean" or previous["selected"] != "video_mean" or view != "video"
            or previous["bundle_sha256"] != hashes["video"] or digest(args.audio_manifest) != audio["manifest_sha256"]):
        raise ValueError("Expected the selected Phase 3 and Phase 4 model bundles and matching manifests")
    _, audio_clips = read_manifest(args.audio_manifest)
    _, video_clips = read_manifest(args.video_manifest)
    source_hashes = previous["source_sha256"]
    train = sorted(k for k in source_hashes if k.startswith("train/"))
    dev = sorted(k for k in source_hashes if k.startswith("dev/"))
    if set(dev) != {k for k, c in audio_clips.items() if c["split"] == "dev"}:
        raise ValueError("Phase 3 and 4 development IDs differ")
    for k in train + dev:
        if (audio_clips[k]["emotion"] != video_clips[k]["emotion"] or
                audio_clips[k]["dialogue_id"] != video_clips[k]["dialogue_id"]):
            raise ValueError(f"Conflicting annotations for {k}")

    audio_ids = sorted(k for k, c in audio_clips.items() if c["split"] == "train")
    speech_config = encoder_settings()
    audio_root = args.audio_root.resolve()

    def means(ids):
        data = []
        for k in ids:
            source = (audio_root / audio_clips[k]["audio_path"]).resolve()
            if not source.is_relative_to(audio_root):
                raise ValueError(f"Audio outside data root: {k}")
            frames, _ = read_frame_cache(feature_path(args.speech_features, "speech", k), k,
                                         speech_config, digest(source))
            data.append(frames.mean(axis=0, dtype=np.float32))
        return np.stack(data)

    config = settings(view)

    def videos(ids):
        return np.stack([load_features(feature_path(args.video_features, view, k), view, k, config,
                                       source_hashes[k]) for k in ids])

    x_audio, x_video = means(audio_ids), videos(train)
    positions = {k: i for i, k in enumerate(audio_ids)}
    audio_groups = np.array([audio_clips[k]["dialogue_id"] for k in audio_ids])
    audio_labels = np.array([audio_clips[k]["emotion"] for k in audio_ids])
    groups = np.array([video_clips[k]["dialogue_id"] for k in train])
    labels = np.array([video_clips[k]["emotion"] for k in train])
    dev_labels = np.array([video_clips[k]["emotion"] for k in dev])
    target = np.array([EMOTIONS.index(label) for label in labels])
    folds = []
    oof_audio, oof_video = {}, {}
    seed = previous["seed"]
    tf.config.experimental.enable_op_determinism()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for training, validation in splitter.split(train, labels, groups):
        holdout = np.unique(groups[validation])
        fitting = ~np.isin(audio_groups, holdout)
        if set(groups[training]) & set(holdout) or set(labels[training]) != set(EMOTIONS):
            raise ValueError("Invalid training dialogue fold")
        keys = [train[i] for i in validation]
        fold_audio = clone(audio["model"]).fit(x_audio[fitting], audio_labels[fitting])
        if tuple(fold_audio.classes_) != EMOTIONS:
            raise ValueError("Audio model class order mismatch")
        oof_audio.update(named_rows(keys, fold_audio.predict_proba(x_audio[[positions[k] for k in keys]])))
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        fold_video = build_head("mean")
        rng = np.random.default_rng(seed)
        for _ in range(previous["epochs"]):
            order = rng.permutation(training)
            for start in range(0, len(order), previous["batch_size"]):
                batch = order[start:start + previous["batch_size"]]
                fold_video.train_on_batch(x_video[batch], target[batch])
        oof_video.update(named_rows(keys, batch_scores(fold_video, x_video[validation])))
        folds.append(dict(validation_clip_ids=keys, validation_dialogue_ids=holdout.tolist(),
                          audio_fit_clips=int(fitting.sum()), video_fit_clips=len(training),
                          audio_solver_iterations=fold_audio[-1].n_iter_.tolist()))
        print(f"Finished training fold {len(folds)}/5", flush=True)

    oof = aligned(train, oof_audio, oof_video)
    stacker = LogisticRegression(max_iter=500).fit(oof, labels)
    if tuple(stacker.classes_) != EMOTIONS:
        raise ValueError("Fusion model class order mismatch")
    learned = {"coefficients": stacker.coef_.tolist(), "intercept": stacker.intercept_.tolist()}
    a = named_rows(dev, audio["model"].predict_proba(means(dev)))
    v = named_rows(dev, batch_scores(video, videos(dev)))
    paired = aligned(dev, a, v)
    rng = np.random.default_rng(seed)
    shuffled = aligned(dev, {k: a[k] for k in rng.permutation(dev)}, {k: v[k] for k in rng.permutation(dev)})
    np.testing.assert_array_equal(paired, shuffled)
    np.testing.assert_allclose(apply_policy("stacked", paired, learned), stacker.predict_proba(paired), atol=1e-12)
    candidates = {}
    for method in ("audio", "video", "average", "stacked"):
        probs = apply_policy(method, paired, learned)
        candidates[method] = scores(dev_labels, np.asarray(EMOTIONS)[probs.argmax(axis=1)])
    winner = max(candidates, key=lambda m: candidates[m]["macro_f1"])
    policy = dict(schema_version=1, class_order=list(EMOTIONS), base_bundle_sha256=hashes,
                  selected=winner, learned=learned)
    report = dict(class_order=list(EMOTIONS), seed=seed, selected=winner, selection_metric="dev macro-F1",
                  candidates=candidates, folds=folds, paired_train=len(train), paired_dev=len(dev),
                  paired_train_dialogues=len(set(groups)), base_bundle_sha256=hashes,
                  audio_fold_max_iter=audio["model"][-1].max_iter,
                  video_fold_epochs=previous["epochs"], video_fold_batch_size=previous["batch_size"],
                  shuffled_inputs_identical=True, fusion_fit_split="train", dev_ids=dev)
    write_json(args.policy, policy)
    write_json(args.report, report)
    print(json.dumps({k: [m["accuracy"], m["macro_f1"]] for k, m in candidates.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio-bundle", "video-bundle", "video-report", "audio-manifest", "video-manifest",
                 "audio-root", "speech-features", "video-features", "report", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
