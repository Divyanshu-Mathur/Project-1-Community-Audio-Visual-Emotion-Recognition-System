import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from cavers.features import DecodeError, decode_audio, extract, feature_path, load_features


@unittest.skipIf(np is None, "Install the feature dependencies")
class FeatureCacheTests(unittest.TestCase):
    def test_audio_sample_boundary_after_decoding(self):
        for size in (79999, 80000, 80005):
            with self.subTest(size=size):
                waveform = np.arange(size, dtype="<f4")
                result = subprocess.CompletedProcess([], 0, stdout=waveform.tobytes())
                with patch("cavers.features.subprocess.run", return_value=result):
                    path = Path("clip.mp4")
                    np.testing.assert_array_equal(decode_audio(path), waveform[:80000])
                    np.testing.assert_array_equal(decode_audio(path, limit_samples=False), waveform)

    def test_resume_reordering_and_invalidation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            output = root / "features"
            clips = []
            for index in (0, 1):
                name = f"dia0_utt{index}"
                clips.append(dict(clip_id=f"train/{name}", split="train", video_path=f"{name}.mp4"))
                (root / f"{name}.mp4").write_bytes(bytes([index]))

            def write_manifest():
                manifest_path.write_text(json.dumps(dict(schema_version=1, clips=clips)))

            def decode(path):
                return np.full((13,), path.read_bytes()[0], dtype=np.float32)

            write_manifest()
            with (patch("cavers.features.settings", return_value={"revision": 1}) as config,
                  patch("cavers.features.audio_features", side_effect=decode) as decoder):
                self.assertEqual(extract(manifest_path, root, output, ("audio",), False)["counts"]["written"], 2)
                clips.reverse()
                write_manifest()
                self.assertEqual(extract(manifest_path, root, output, ("audio",), False)["counts"]["cached"], 2)
                self.assertEqual(decoder.call_count, 2)
                path = feature_path(output, "audio", clips[0]["clip_id"])
                values = load_features(path, "audio", clips[0]["clip_id"], config.return_value)
                self.assertTrue((values == 1).all())

                (root / clips[0]["video_path"]).write_bytes(b"changed")
                self.assertEqual(extract(manifest_path, root, output, ("audio",), False)["counts"]["written"], 1)
                config.return_value = {"revision": 2}
                decoder.side_effect = DecodeError("no audio")
                result = extract(manifest_path, root, output, ("audio",), False)
                self.assertEqual(result["counts"]["failed"], 2)
                self.assertFalse(path.exists())
