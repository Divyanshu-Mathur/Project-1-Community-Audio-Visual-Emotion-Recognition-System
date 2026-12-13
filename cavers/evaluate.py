"""Evaluate the frozen Phase 6 policy against the official MELD test MP4s."""

import argparse
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from cavers.audio_model import scores
from cavers.features import DecodeError, write_atomic
from cavers.predict import ASSETS, predict
from cavers.prepare import EMOTIONS, read_split
from cavers.speech_features import AudioLengthError


RELEASE = "4695141c537bc98b04409c7267b44fb0dc60b893"
POLICY_SHA256 = "c31da07e90d3cbaf4dec652d404af600d747a06b32d0c3a4555dfd9419123a7c"
ANNOTATIONS_SHA256 = "8d37103938f7067600839fe29d5a114a6cd1bcdafb75bec101e06464c5006888"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(rows):
    used = [row for row in rows if row["status"] == "predicted"]
    if not used:
        raise ValueError("No test clips could be scored")
    expected = np.array([row["emotion"] for row in used])
    predicted = np.array([row["prediction"] for row in used])
    metrics = scores(expected, predicted)
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=EMOTIONS, zero_division=0)
    metrics["weighted_f1"] = float(np.average(f1, weights=support))
    metrics["per_emotion"] = {
        label: dict(precision=float(p), recall=float(r), f1=float(f), support=int(n))
        for label, p, r, f, n in zip(EMOTIONS, precision, recall, f1, support)
    }
    timings = [row["seconds"] for row in used]
    return dict(annotated=len(rows), scored=len(used), coverage=len(used) / len(rows),
                statuses=dict(Counter(row["status"] for row in rows)),
                modes=dict(Counter(row["mode"] for row in used)), metrics=metrics,
                accuracy_over_all_annotations=float((expected == predicted).sum() / len(rows)),
                majority_neutral=scores(expected, np.repeat("neutral", len(expected))),
                first_prediction_seconds=timings[0],
                median_subsequent_seconds=float(np.median(timings[1:])) if len(timings) > 1 else None)


def evaluate(root, metadata, output, checkpoint):
    if digest(metadata / "test_sent_emo.csv") != ANNOTATIONS_SHA256:
        raise ValueError("Test annotations differ from the frozen MELD CSV")
    policy_path = ASSETS / "phase-5-policy.json"
    if digest(policy_path) != POLICY_SHA256:
        raise ValueError("Phase 6 policy checksum mismatch")
    included, excluded, _ = read_split(root, metadata, "test")
    started = perf_counter()
    rows = []
    for clip in included + excluded:
        row = dict(clip_id=clip["clip_id"], emotion=clip["emotion"], status=clip.get("reason", "predicted"))
        if row["status"] == "predicted":
            path = root / clip["video_path"]
            row["source_sha256"] = digest(path)
            start = perf_counter()
            try:
                # The frozen release passed all decoder output to the encoder.
                result = predict(path, checkpoint, limit_samples=False)
            except AudioLengthError:
                row["status"] = "audio_exceeds_encoder_capacity"
            except DecodeError:
                row["status"] = "undecodable"
            else:
                row.update(prediction=result["emotion"], mode=result["mode"], **result["scores"])
            row["seconds"] = perf_counter() - start
        rows.append(row)
        if len(rows) % 250 == 0:
            print(f"Processed {len(rows)} test annotations", flush=True)

    report = summarize(rows)
    report.update(frozen_commit=RELEASE, policy_sha256=POLICY_SHA256, annotations_sha256=ANNOTATIONS_SHA256,
                  base_bundle_sha256=json.loads(policy_path.read_text())["base_bundle_sha256"],
                  annotation_revision="e8cedf27b5d2877e198332c957127e16eb214afe",
                  media_revision="9abc51ee7903424ffb971297608aa6d3d0de3bfa",
                  class_order=list(EMOTIONS), device="cpu", platform=platform.platform(),
                  processor=platform.machine(), python=platform.python_version(),
                  versions={name: version(name) for name in ("numpy", "torch", "transformers",
                            "scikit-learn", "imageio-ffmpeg", "tensorflow", "keras", "opencv-python-headless")},
                  evaluation_seconds=perf_counter() - started)
    csv_output = io.StringIO(newline="")
    writer = csv.DictWriter(csv_output, fieldnames=["clip_id", "emotion", "status", "mode", "prediction",
                                                    "source_sha256", "seconds", *EMOTIONS], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = csv_output.getvalue().encode()
    report["predictions_sha256"] = hashlib.sha256(data).hexdigest()
    write_atomic(output / "phase-7-predictions.csv", lambda f: f.write(data))
    write_atomic(output / "phase-7-test.json", lambda f: f.write((json.dumps(report, indent=2) + "\n").encode()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", help="local pinned WavLM checkpoint")
    args = parser.parse_args()
    report = evaluate(args.data_root, args.metadata_dir, args.output, args.checkpoint)
    print(f"Scored {report['scored']} of {report['annotated']} clips; macro-F1 {report['metrics']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
