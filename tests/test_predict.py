import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Install prediction dependencies")
class PredictionTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from cavers.prepare import EMOTIONS

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.clip = Path(self.temp.name) / "clip.mp4"
        self.clip.touch()
        self.row = np.eye(len(EMOTIONS))[0]

    def test_silence_uses_audio_without_opening_video(self):
        import numpy as np
        from cavers.predict import predict

        with (patch("cavers.predict.decode_audio", return_value=np.zeros(16000)),
              patch("cavers.predict.score_audio", return_value=self.row),
              patch("cavers.predict.sample_video") as video):
            self.assertEqual(predict(self.clip)["mode"], "audio")
            video.assert_not_called()

    def test_missing_audio_uses_video(self):
        from cavers.predict import DecodeError, predict

        with (patch("cavers.predict.decode_audio", side_effect=DecodeError("missing")),
              patch("cavers.predict.sample_video", return_value=[]),
              patch("cavers.predict.score_video", return_value=self.row)):
            result = predict(self.clip)
            self.assertEqual((result["mode"], result["reason"]), ("video", "audio_unavailable"))

    def test_audio_model_failure_does_not_change_mode(self):
        from cavers.predict import predict

        with (patch("cavers.predict.decode_audio", return_value=[0]),
              patch("cavers.predict.score_audio", side_effect=RuntimeError("checkpoint unavailable")),
              patch("cavers.predict.sample_video") as video):
            with self.assertRaisesRegex(RuntimeError, "checkpoint unavailable"):
                predict(self.clip)
            video.assert_not_called()
