import importlib.util
import unittest

requires_training = all(importlib.util.find_spec(name) for name in ("numpy", "sklearn", "skops"))


@unittest.skipUnless(requires_training, "Install the training dependencies")
class FusionTests(unittest.TestCase):
    def test_alignment_uses_ids_and_emotion_names(self):
        import numpy as np
        from cavers.fusion import aligned, apply_policy, named_rows
        from cavers.prepare import EMOTIONS

        ids = ["dev/dia1_utt0", "dev/dia2_utt0"]
        audio = named_rows(ids, np.eye(len(EMOTIONS))[:2])
        video = named_rows(ids, np.eye(len(EMOTIONS))[2:4])
        shuffled = {k: dict(reversed(list(video[k].items()))) for k in reversed(ids)}
        joined = aligned(ids, dict(reversed(list(audio.items()))), shuffled)
        np.testing.assert_array_equal(joined, aligned(ids, audio, video))
        result = apply_policy("average", joined, None)
        np.testing.assert_allclose(result[0, :4], [0.5, 0, 0.5, 0])
        np.testing.assert_allclose(result[1, :4], [0, 0.5, 0, 0.5])

    def test_invalid_predictions_fail_closed(self):
        import numpy as np
        from cavers.fusion import aligned, named_rows
        from cavers.prepare import EMOTIONS

        key = "train/dia1_utt0"
        audio = named_rows([key], np.eye(len(EMOTIONS))[:1])
        with self.assertRaises(ValueError):
            named_rows([key, key], [list(audio[key].values())] * 2)
        for invalid in ({}, {key: {}}, {key: {**audio[key], EMOTIONS[0]: np.nan}},
                        {key: {**audio[key], EMOTIONS[0]: 0.2}}):
            with self.assertRaises(ValueError):
                aligned([key], audio, invalid)
