"""Extract and cache CAVERS audio and video features."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

SHAPES = {"audio": (13,), "video": (16, 2048), "face": (16, 2048)}
CLIP_ID = re.compile(r"(train|dev|test)/dia[0-9]+_utt[0-9]+")
AUDIO_SETTINGS = {"sample_rate": 16000, "seconds": 5, "n_mfcc": 13,
                  "n_fft": 1024, "hop_length": 256, "n_mels": 64}


class DecodeError(ValueError):
    """The input media could not be decoded for this modality."""


def settings(modality):
    if modality == "audio":
        return {"revision": 1, **AUDIO_SETTINGS,
                "librosa": version("librosa"), "ffmpeg_package": version("imageio-ffmpeg"),
                "numpy": np.__version__}
    extra = {"crop": "frontal-mouth-motion-v2", "detection_width": 320, "fallback": "full-frame"} if modality == "face" else {}
    return {**extra, "revision": 1, "frames": 16, "resolution": 224, "weights": "imagenet",
            "tensorflow": version("tensorflow"), "opencv": version("opencv-python-headless"),
            "keras": version("keras"), "numpy": np.__version__}


def decode_audio(path, *, limit_samples=True):
    import imageio_ffmpeg

    config = AUDIO_SETTINGS
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path.resolve()),
        "-map", "0:a:0", "-vn", "-t", str(config["seconds"]), "-ac", "1",
        "-ar", str(config["sample_rate"]), "-f", "f32le", "pipe:1",
    ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=60, check=False)
    except subprocess.TimeoutExpired as error:
        raise DecodeError("Audio decode timed out") from error
    if result.returncode or not result.stdout:
        raise DecodeError(result.stderr.decode(errors="replace").strip() or "No audio samples")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    # FFmpeg's timestamp cutoff can emit extra samples after resampling.
    if limit_samples:
        return samples[:config["seconds"] * config["sample_rate"]]
    return samples


def audio_features(path):
    import librosa

    config = AUDIO_SETTINGS
    samples = decode_audio(path)
    samples = librosa.util.fix_length(samples, size=config["sample_rate"] * config["seconds"])
    features = librosa.feature.mfcc(
        y=samples, sr=config["sample_rate"], n_mfcc=config["n_mfcc"],
        n_fft=config["n_fft"], hop_length=config["hop_length"], n_mels=config["n_mels"],
    )
    return features.mean(axis=1)


def moving_face(frame, reference, detector):
    """Choose a frontal face by lower-face motion, falling back to the full frame."""
    import cv2

    height, width = frame.shape[:2]
    scale = min(320 / width, 1)
    def detection_image(image):
        if scale < 1:
            image = cv2.resize(image, (320, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = detection_image(frame)
    faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
    if not len(faces):
        return frame
    motion = None
    if reference is not None and reference.shape == frame.shape:
        motion = cv2.absdiff(gray, detection_image(reference))

    def rank(box):
        x, y, w, h = box
        score = 0.0
        if motion is not None:
            region = motion[y:y + h, x + w // 4:x + 3 * w // 4]
            score = float(region[2 * h // 3:].mean() - region[:h // 2].mean())
        return score, w * h, -x, -y

    x, y, w, h = max(faces, key=rank)
    return frame[round(y / scale):round((y + h) / scale), round(x / scale):round((x + w) / scale)]


class VideoExtractor:
    def __init__(self, face=False):
        import cv2
        import tensorflow as tf

        self.detector = None
        if face:
            self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if self.detector.empty():
                raise ValueError("OpenCV frontal face detector unavailable")

        self.resnet = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, pooling="avg")
        self.preprocess = tf.keras.applications.resnet50.preprocess_input

    def __call__(self, path):
        return self.embed(sample_video(path, self.detector))

    def embed(self, frames):
        return self.resnet(self.preprocess(np.asarray(frames, dtype=np.float32)), training=False).numpy()


def sample_video(path, detector=None):
    import cv2

    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(str(path))
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 1:
            raise DecodeError("No readable video frames")
        indices = np.linspace(0, frame_count - 1, SHAPES["video"][0], dtype=int)
        targets = set(indices)
        needed = set(targets)
        if detector is not None:
            needed.update(i - 2 for i in targets if i >= 2)
        recent = {}
        sampled = {}
        position = 0
        for index in sorted(needed):
            if index - position > 32:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                    raise DecodeError(f"Could not seek to frame {index}")
                position = index
            while position < index:
                if not capture.grab():
                    raise DecodeError(f"Could not advance past frame {position}")
                position += 1
            ok, frame = capture.read()
            if not ok:
                raise DecodeError(f"Could not decode video frame {index}")
            position += 1
            if detector is not None:
                recent = {i: value for i, value in recent.items() if i >= index - 2}
                recent[index] = frame
            if index in targets:
                if detector is not None:
                    frame = moving_face(frame, recent.get(index - 2), detector)
                resized = cv2.resize(frame, (224, 224))
                sampled[index] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        frames = [sampled[i] for i in indices]
    finally:
        capture.release()
    return frames


def feature_path(output, modality, clip_id):
    if not CLIP_ID.fullmatch(clip_id):
        raise ValueError(f"Invalid clip ID: {clip_id!r}")
    return output / modality / f"{clip_id}.npz"


def validate_features(values, modality):
    if values.shape != SHAPES[modality] or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"Invalid {modality} features: expected finite float32 {SHAPES[modality]}")
    return values


def load_features(path, modality, clip_id, config, source_hash=None):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if (metadata["clip_id"] != clip_id or metadata["settings"] != config
                or (source_hash is not None and metadata["source_sha256"] != source_hash)):
            raise ValueError(f"Feature metadata mismatch for {clip_id}")
        return validate_features(archive["values"], modality)


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            write(temp)
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("Expected a Phase 1 manifest with schema_version 1")
    clips = {}
    for clip in manifest["clips"]:
        clip_id = clip["clip_id"]
        match = CLIP_ID.fullmatch(clip_id)
        if not match or match[1] != clip["split"] or clip_id in clips:
            raise ValueError(f"Invalid or duplicate manifest clip ID: {clip_id!r}")
        clips[clip_id] = clip
    return manifest, clips


def extract(manifest_path, data_root, output, modalities, subset, splits=None):
    manifest, clips = read_manifest(manifest_path)
    selected = manifest["train_subset"]["clip_ids"] if subset else clips
    counts = {"written": 0, "cached": 0, "failed": 0}
    failures = []
    data_root = data_root.resolve()
    for modality in modalities:
        config = settings(modality)
        extractor = audio_features if modality == "audio" else None
        for clip_id in sorted(selected):
            if splits and clips[clip_id]["split"] not in splits:
                continue
            path = feature_path(output, modality, clip_id)
            try:
                clip = clips[clip_id]
                relative_path = clip.get(f"{modality}_path") or clip.get("video_path")
                if relative_path is None:
                    raise DecodeError(f"No {modality} source listed in the manifest")
                source = (data_root / relative_path).resolve()
                if not source.is_relative_to(data_root):
                    raise DecodeError("Media path is outside the data root")
                with source.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except (DecodeError, OSError) as error:
                path.unlink(missing_ok=True)
                failures.append(dict(clip_id=clip_id, modality=modality, reason=str(error)))
                counts["failed"] += 1
                continue
            try:
                load_features(path, modality, clip_id, config, digest)
            except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
                pass
            else:
                counts["cached"] += 1
                continue
            if extractor is None:
                extractor = VideoExtractor(face=modality == "face")
            try:
                values = validate_features(np.asarray(extractor(source), dtype=np.float32), modality)
            except ValueError as error:
                path.unlink(missing_ok=True)
                failures.append(dict(clip_id=clip_id, modality=modality, reason=str(error)))
                counts["failed"] += 1
                continue
            metadata = json.dumps(dict(clip_id=clip_id, settings=config, source_sha256=digest))
            write_atomic(path, lambda stream: np.savez(stream, values=values, metadata=metadata))
            counts["written"] += 1
    return dict(counts=counts, failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/meld-manifest.json"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--modality", choices=("audio", "video", "face", "both"), default="both")
    parser.add_argument("--train-subset", action="store_true")
    parser.add_argument("--split", choices=("train", "dev", "test"), action="append",
                        help="include only this split; repeat to select multiple splits")
    args = parser.parse_args()
    modalities = ("audio", "video") if args.modality == "both" else (args.modality,)
    report = extract(args.manifest, args.data_root, args.output, modalities, args.train_subset, args.split)
    write_atomic(args.output / "extraction-report.json",
                 lambda stream: stream.write(json.dumps(report, indent=2).encode()))
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
