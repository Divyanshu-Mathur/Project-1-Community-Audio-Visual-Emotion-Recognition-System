"""Predict a clip's MELD emotion with the released Phase 5 policy."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from cavers.features import DecodeError, VideoExtractor, decode_audio, sample_video
from cavers.prepare import EMOTIONS

ASSETS = Path(__file__).resolve().parents[1] / "benchmarks"
AUDIO = "phase-3-audio.skops"
VIDEO = "phase-4-video.npz"


def checked_asset(policy, mode, filename):
    path = ASSETS / filename
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != policy["base_bundle_sha256"][mode]:
        raise ValueError(f"{mode} classifier checksum mismatch")
    return path


def score_audio(samples, bundle_path, checkpoint):
    import torch
    from cavers.speech_features import MODEL, SpeechEncoder
    from cavers.speech_model import load_selected, reduce_frames

    bundle = load_selected(bundle_path)
    if bundle["name"] != "wavlm_mean" or tuple(bundle["model"].classes_) != EMOTIONS:
        raise ValueError("Unexpected audio classifier")
    torch.set_num_threads(4)
    encoder = SpeechEncoder(checkpoint or MODEL, "cpu")
    mean, _ = reduce_frames(encoder.frames([samples])[0])
    return bundle["model"].predict_proba(mean[None])[0]


def score_video(frames, bundle_path):
    from cavers.video_model import load_bundle, batch_scores

    model, view = load_bundle(bundle_path)
    if view != "video":
        raise ValueError("Expected the full-frame video classifier")
    return batch_scores(model, VideoExtractor().embed(frames)[None])[0]


def predict(clip, checkpoint=None):
    if not clip.is_file():
        raise FileNotFoundError(f"Clip does not exist: {clip}")
    policy = json.loads((ASSETS / "phase-5-policy.json").read_text())
    if (policy["schema_version"] != 1 or policy["selected"] != "audio"
            or tuple(policy["class_order"]) != EMOTIONS):
        raise ValueError("Unsupported prediction policy")
    try:
        samples = decode_audio(clip)
    except DecodeError:
        try:
            frames = sample_video(clip)
        except DecodeError as error:
            raise DecodeError("No decodable audio or video in the input clip") from error
        mode, reason = "video", "audio_unavailable"
        values = score_video(frames, checked_asset(policy, mode, VIDEO))
    else:
        mode, reason = "audio", "selected_policy"
        values = score_audio(samples, checked_asset(policy, mode, AUDIO), checkpoint)
    if (values.shape != (len(EMOTIONS),) or not np.isfinite(values).all()
            or np.any(values < 0) or not np.isclose(values.sum(), 1, atol=1e-5)):
        raise ValueError("Classifier returned invalid probabilities")
    return dict(mode=mode, reason=reason, emotion=EMOTIONS[values.argmax()],
                scores=dict(zip(EMOTIONS, map(float, values))), bundle_sha256=policy["base_bundle_sha256"][mode])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--checkpoint", help="local directory containing the pinned WavLM checkpoint")
    args = parser.parse_args()
    try:
        # Keep dependency diagnostics and download progress out of the JSON result.
        with redirect_stdout(sys.stderr):
            result = predict(args.clip, args.checkpoint)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, json.dumps({"error": str(error)}) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
