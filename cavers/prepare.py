"""Build a reproducible manifest from extracted MELD media and annotations."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

MEDIA_DIRS = {
    "train": "train_splits",
    "dev": "dev_splits_complete",
    "test": "output_repeated_splits_test",
}
EMOTIONS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
COLUMNS = {"Dialogue_ID", "Utterance_ID", "Emotion"}


def numeric_id(value, column, location):
    if not value or not value.isascii() or not value.isdecimal():
        raise ValueError(f"{location}: invalid {column} {value!r} (expected a nonnegative integer)")
    return int(value)


def read_split(root, metadata_dir, split, audio_flac=False):
    directory = root / (split if audio_flac else MEDIA_DIRS[split])
    if not directory.is_dir():
        raise ValueError(f"Missing media directory: {directory}")
    csv_path = metadata_dir / f"{split}_sent_emo.csv"
    labels = {}
    clips = []
    excluded = []
    counts = {emotion: {"included": 0, "excluded": 0} for emotion in EMOTIONS}

    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")
        for row in reader:
            location = f"{csv_path}, line {reader.line_num}"
            dialogue = numeric_id(row["Dialogue_ID"], "Dialogue_ID", location)
            utterance = numeric_id(row["Utterance_ID"], "Utterance_ID", location)
            stem = f"dia{dialogue}_utt{utterance}"
            clip_id = f"{split}/{stem}"
            emotion = (row["Emotion"] or "").strip()
            if emotion not in EMOTIONS:
                raise ValueError(f"{location}: {clip_id} has unknown emotion {emotion!r}")
            if clip_id in labels:
                raise ValueError(f"{location}: duplicate {clip_id} (labels {labels[clip_id]!r}, {emotion!r})")
            labels[clip_id] = emotion
            media = directory / (f"{stem}.flac" if audio_flac else f"{stem}.mp4")
            record = {
                "split": split,
                "dialogue_id": dialogue,
                "utterance_id": utterance,
                "clip_id": clip_id,
                "emotion": emotion,
                ("audio_path" if audio_flac else "video_path"): media.relative_to(root).as_posix(),
            }
            reason = None
            if not media.is_file():
                reason = "missing_media"
            elif media.stat().st_size == 0:
                reason = "empty_media"
            if reason:
                excluded.append(dict(record, reason=reason))
                counts[emotion]["excluded"] += 1
            else:
                clips.append(record)
                counts[emotion]["included"] += 1

    if not labels:
        raise ValueError(f"{csv_path}: no annotations")
    def clip_order(item):
        return item["dialogue_id"], item["utterance_id"]

    return sorted(clips, key=clip_order), sorted(excluded, key=clip_order), counts


def build_manifest(root, metadata_dir, per_emotion, seed, audio_flac=False):
    if per_emotion < 1:
        raise ValueError("Subset size per emotion must be positive")
    clips = []
    exclusions = []
    summary = {}
    splits = ("train", "dev") if audio_flac else MEDIA_DIRS
    for split in splits:
        included, excluded, counts = read_split(root, metadata_dir, split, audio_flac)
        clips.extend(included)
        exclusions.extend(excluded)
        summary[split] = {
            "annotated": len(included) + len(excluded),
            "included": len(included),
            "excluded": len(excluded),
            "by_emotion": counts,
        }

    selected = []
    for emotion in EMOTIONS:
        ids = [row["clip_id"] for row in clips if row["split"] == "train" and row["emotion"] == emotion]
        ranked = sorted(ids, key=lambda key: hashlib.sha256(f"{seed}/{key}".encode()).digest())
        selected.extend(ranked[:per_emotion])
    return {
        "schema_version": 1,
        "clips": clips,
        "exclusions": exclusions,
        "summary": summary,
        "train_subset": {"seed": seed, "per_emotion": per_emotion, "clip_ids": sorted(selected)},
    }


def write_manifest(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="directory containing extracted split folders")
    parser.add_argument("--metadata-dir", type=Path, help="annotation CSV directory (default: data root)")
    parser.add_argument("--output", type=Path, default=Path("artifacts/meld-manifest.json"))
    parser.add_argument("--per-emotion", type=int, default=10, help="maximum training subset clips per emotion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audio-flac", action="store_true",
                        help="read MELD FLAC files from train/ and dev/ for an audio benchmark")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("--output must be a JSON file")
    try:
        manifest = build_manifest(args.data_root, args.metadata_dir or args.data_root, args.per_emotion, args.seed, args.audio_flac)
        for split, counts in manifest["summary"].items():
            print(f"{split}: {counts['included']} included, {counts['excluded']} excluded")
        if not manifest["clips"]:
            raise ValueError("No matching nonempty media files in any split. Check the data root.")
        write_manifest(args.output, manifest)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(f"Manifest: {args.output} (training subset: {len(manifest['train_subset']['clip_ids'])})")


if __name__ == "__main__":
    main()
