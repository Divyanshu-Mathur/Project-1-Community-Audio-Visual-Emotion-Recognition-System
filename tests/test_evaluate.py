import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("sklearn", "skops", "torch")),
                     "Install prediction dependencies")
class EvaluationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install speech dependencies")
    def test_encoder_reports_overlength_before_model_execution(self):
        import numpy as np
        from cavers.speech_features import AudioLengthError, MAX_SAMPLES, SpeechEncoder

        with self.assertRaises(AudioLengthError):
            SpeechEncoder.__new__(SpeechEncoder).frames([np.zeros(MAX_SAMPLES + 5, dtype=np.float32)])

    def test_denominators_include_missing_and_undecodable_annotations(self):
        from cavers.evaluate import summarize

        rows = [dict(emotion="joy", prediction="joy", status="predicted", mode="audio", seconds=2.0),
                dict(emotion="anger", prediction="neutral", status="predicted", mode="video", seconds=1.0),
                dict(emotion="joy", status="missing_media"), dict(emotion="sadness", status="undecodable")]
        result = summarize(rows)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["metrics"]["accuracy"], 0.5)
        self.assertEqual(result["accuracy_over_all_annotations"], 0.25)
        self.assertEqual(result["modes"], {"audio": 1, "video": 1})
        self.assertEqual(result["metrics"]["per_emotion"]["joy"]["support"], 1)
