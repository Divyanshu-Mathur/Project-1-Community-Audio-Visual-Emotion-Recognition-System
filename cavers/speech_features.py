"""Cache frozen WavLM Base frame embeddings for audio emotion recognition."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import torch

from cavers.features import AUDIO_SETTINGS, decode_audio, feature_path, read_manifest, write_atomic

MODEL = "microsoft/wavlm-base"
REVISION = "efa81aae7ff777e464159e0f877d54eac5b84f81"
LAYERS = 4
HIDDEN_SIZE = 768
MAX_SAMPLES = AUDIO_SETTINGS["sample_rate"] * AUDIO_SETTINGS["seconds"]
BUCKET = 8000
CHECKPOINT_HASHES = {
    "config.json": "cfed33769f4e9ba561b6dee7e37f86e8d7cbef28543515b18d950ceb0f5637f9",
    "pytorch_model.bin": "b41ab60fdcdc113ff164212c72b371dcd420a5773ca1f6c8f54d6809225ce072",
}


class AudioLengthError(ValueError):
    """The decoded waveform exceeds the frozen encoder input capacity."""


def encoder_settings():
    return {
        "model": MODEL, "revision": REVISION, "encoder_layers": LAYERS, "schema": 1,
        "duration": AUDIO_SETTINGS["seconds"], "sample_rate": AUDIO_SETTINGS["sample_rate"],
        "torch": version("torch"), "transformers": version("transformers"),
        "ffmpeg_package": version("imageio-ffmpeg"),
    }


class SpeechEncoder:
    def __init__(self, checkpoint, device):
        from transformers import WavLMConfig, WavLMModel

        if checkpoint == MODEL:
            from huggingface_hub import snapshot_download
            checkpoint = snapshot_download(MODEL, revision=REVISION, allow_patterns=list(CHECKPOINT_HASHES))
        for filename, expected in CHECKPOINT_HASHES.items():
            with (Path(checkpoint) / filename).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"WavLM checkpoint hash mismatch for {filename}")
        config = WavLMConfig.from_pretrained(checkpoint)
        config.num_hidden_layers = LAYERS
        self.model = WavLMModel.from_pretrained(checkpoint, config=config, use_safetensors=False).eval().to(device)
        self.device = device

    def frames(self, waveforms):
        buckets = {}
        frames = [None] * len(waveforms)
        for index, row in enumerate(waveforms):
            if len(row) > MAX_SAMPLES:
                raise AudioLengthError(f"Decoded {len(row)} samples for a {MAX_SAMPLES}-sample encoder")
            size = min(MAX_SAMPLES, ((len(row) + BUCKET - 1) // BUCKET) * BUCKET)
            buckets.setdefault(size, []).append(index)
        for size, indices in buckets.items():
            for offset in range(0, len(indices), 8):
                selected = indices[offset:offset + 8]
                rows = self._encode([waveforms[index] for index in selected], size)
                for index, row in zip(selected, rows):
                    frames[index] = row
        return frames

    @torch.inference_mode()
    def _encode(self, waveforms, size):
        # Normalize each utterance before padding. Front-end normalization uses the same
        # padded length in batched extraction and single-clip prediction.
        batch = np.zeros((len(waveforms), size), dtype=np.float32)
        lengths = np.array([len(row) for row in waveforms], dtype=np.int64)
        for index, row in enumerate(waveforms):
            batch[index, :len(row)] = (row - row.mean()) / np.sqrt(row.var() + 1e-7)
        mask = np.arange(size)[None, :] < np.maximum(lengths, 400)[:, None]
        inputs = torch.from_numpy(batch).to(self.device)
        attention = torch.from_numpy(mask).to(self.device)
        # Reuse a static accelerator graph for each time bucket.
        if self.device.startswith("mps") and len(waveforms) < 8:
            extra = 8 - len(waveforms)
            inputs = torch.cat((inputs, inputs[:1].expand(extra, -1)))
            attention = torch.cat((attention, attention[:1].expand(extra, -1)))
        outputs = self.model(inputs, attention_mask=attention).last_hidden_state.cpu().numpy()
        valid_frames = self.model._get_feat_extract_output_lengths(torch.from_numpy(lengths)).numpy()
        return [row[:max(int(count), 1)].astype(np.float16) for row, count in zip(outputs, valid_frames)]


def read_frame_cache(path, clip_id, config, digest=None):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        frames = archive["frames"]
    if (metadata["clip_id"] != clip_id or metadata["settings"] != config
            or (digest is not None and metadata["source_sha256"] != digest)
            or frames.dtype != np.float16 or frames.ndim != 2 or frames.shape[1] != HIDDEN_SIZE
            or not len(frames) or not np.isfinite(frames).all()):
        raise ValueError(f"Invalid speech cache for {clip_id}")
    return frames, metadata["source_sha256"]


def available_jobs(clips, data_root, output, config):
    for clip_id, clip in sorted(clips.items()):
        if clip["split"] not in ("train", "dev"):
            continue
        path = (data_root / (clip.get("audio_path") or clip["video_path"])).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"Audio source outside data root for {clip_id}")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        target = feature_path(output, "speech", clip_id)
        try:
            read_frame_cache(target, clip_id, config, digest)
        except (OSError, ValueError, KeyError, BadZipFile, EOFError):
            yield clip_id, path, digest, target


def extract(manifest, data, output, checkpoint, device, batch_size):
    _, clips = read_manifest(manifest)
    config = encoder_settings()
    jobs = list(available_jobs(clips, data.resolve(), output, config))
    started = perf_counter()
    if jobs:
        encoder = SpeechEncoder(checkpoint, device)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(jobs), batch_size):
                batch = jobs[start:start + batch_size]
                raw = list(pool.map(decode_audio, [row[1] for row in batch]))
                values = encoder.frames(raw)
                for (clip_id, _, digest, target), frames in zip(batch, values):
                    if not np.isfinite(frames).all():
                        raise ValueError(f"Nonfinite embedding for {clip_id}")
                    metadata = json.dumps(dict(clip_id=clip_id, settings=config, source_sha256=digest))
                    write_atomic(target, lambda stream: np.savez(stream, frames=frames, metadata=metadata))
                if start % (batch_size * 20) == 0:
                    print(f"{start + len(batch)}/{len(jobs)} extracted in {perf_counter() - started:.1f}s", flush=True)
    return {"extracted": len(jobs), "seconds": perf_counter() - started, "encoder": config}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    checkpoint = args.checkpoint
    print(json.dumps(extract(args.manifest, args.data_root, args.output, checkpoint,
                             args.device, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
