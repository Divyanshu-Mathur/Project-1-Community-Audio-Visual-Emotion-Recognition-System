import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_SPEECH = all(importlib.util.find_spec(name) for name in ("torch", "skops", "transformers"))
if HAS_SPEECH:
    import numpy as np
    import skops.io
    import torch

    from cavers.prepare import EMOTIONS
    from cavers.speech_features import HIDDEN_SIZE
    from cavers.speech_model import SEGMENTS, probabilities, reduce_frames, train_attention


@unittest.skipUnless(HAS_SPEECH, "Install the speech dependencies")
class SpeechModelTests(unittest.TestCase):
    def test_short_sequence_and_attention_bundle_round_trip(self):
        torch.set_num_threads(1)
        frame = np.ones((1, HIDDEN_SIZE), dtype=np.float16)
        mean, sequence = reduce_frames(frame)
        self.assertEqual(sequence.shape, (SEGMENTS, HIDDEN_SIZE))
        np.testing.assert_array_equal(sequence[0], mean)

        values = np.stack([sequence * index for index in range(len(EMOTIONS))])
        state = train_attention(values, np.asarray(EMOTIONS), seed=42, weighted=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.skops"
            skops.io.dump(state, path)
            restored = skops.io.load(path, trusted=[])
        actual = probabilities("attention", restored, values)
        self.assertEqual(actual.shape, (7, 7))
        np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(actual, probabilities("attention", state, values))
