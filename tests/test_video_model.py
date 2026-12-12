import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, "Install the video training dependencies")
class VideoModelTests(unittest.TestCase):
    def test_face_selection_and_missing_face_fallback(self):
        import numpy as np
        from cavers.features import moving_face

        reference = np.zeros((60, 100, 3), dtype=np.uint8)
        frame = reference.copy()
        frame[30:40, 60:80] = 100
        detector = Mock()
        detector.detectMultiScale.return_value = [(0, 0, 42, 42), (50, 0, 40, 40)]
        np.testing.assert_array_equal(moving_face(frame, reference, detector), frame[:40, 50:90])
        detector.detectMultiScale.return_value = []
        self.assertIs(moving_face(frame, reference, detector), frame)

    def test_short_video_repeats_the_requested_frames(self):
        import cv2
        import numpy as np
        from cavers.features import VideoExtractor

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "short.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
            self.assertTrue(writer.isOpened())
            for intensity in (20, 100, 200):
                writer.write(np.full((32, 32, 3), intensity, dtype=np.uint8))
            writer.release()
            extractor = VideoExtractor.__new__(VideoExtractor)
            extractor.detector = None
            extractor.preprocess = np.asarray
            extractor.resnet = lambda frames, training: tf.convert_to_tensor(frames[:, 0, 0, 0])
            indices = np.linspace(0, 2, 16, dtype=int)
            np.testing.assert_allclose(extractor(path), np.array([20, 100, 200])[indices], atol=2)

    def test_heads_reload_with_named_view_and_stable_probabilities(self):
        import numpy as np
        from cavers.video_model import HEADS, batch_scores, build_head, load_bundle, save_bundle

        features = np.random.default_rng(42).normal(size=(2, 16, 2048)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "head.npz"
            for name in HEADS:
                model = build_head(name)
                probabilities = batch_scores(model, features)
                save_bundle(path, model, name, "face")
                loaded, view = load_bundle(path)
                self.assertEqual(view, "face")
                np.testing.assert_allclose(batch_scores(loaded, features), probabilities, atol=1e-6)
                np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
