import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cavers.prepare import MEDIA_DIRS, build_manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = [(1, 0, "fear"), (1, 1, "joy"), (0, 0, "joy")]
        for split, dirname in MEDIA_DIRS.items():
            media = self.root / dirname
            media.mkdir()
            self.annotations(split, self.rows)
            for dialogue, utterance, _ in self.rows:
                # Phase 1 checks file presence and size. Decoding belongs to extraction.
                (media / f"dia{dialogue}_utt{utterance}.mp4").write_bytes(b"fixture")

    def annotations(self, split, rows):
        with (self.root / f"{split}_sent_emo.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Dialogue_ID", "Utterance_ID", "Emotion"])
            writer.writerows(rows)

    def manifest(self):
        return build_manifest(self.root, self.root, 1, 42)

    def test_order_and_subset_are_reproducible_across_splits(self):
        expected = self.manifest()
        for split in MEDIA_DIRS:
            self.annotations(split, reversed(self.rows))
        self.assertEqual(self.manifest(), expected)
        clips = {r["clip_id"]: r for r in expected["clips"]}
        self.assertEqual(len(clips), 9)
        for split, dirname in MEDIA_DIRS.items():
            self.assertEqual(clips[f"{split}/dia1_utt0"]["video_path"], f"{dirname}/dia1_utt0.mp4")
        subset = [clips[key] for key in expected["train_subset"]["clip_ids"]]
        self.assertEqual([r["split"] for r in subset], ["train", "train"])
        self.assertEqual({r["emotion"] for r in subset}, {"fear", "joy"})

    def test_missing_and_empty_files_are_accounted_for(self):
        media = self.root / MEDIA_DIRS["train"]
        (media / "dia1_utt0.mp4").unlink()
        (media / "dia1_utt1.mp4").write_bytes(b"")
        manifest = self.manifest()
        self.assertEqual([(r["clip_id"], r["reason"]) for r in manifest["exclusions"]],
                         [("train/dia1_utt0", "missing_media"), ("train/dia1_utt1", "empty_media")])
        counts = manifest["summary"]["train"]
        self.assertEqual((counts["annotated"], counts["included"], counts["excluded"]), (3, 1, 2))
        self.assertEqual(counts["by_emotion"]["joy"], {"included": 1, "excluded": 1})
        self.assertEqual(manifest["train_subset"]["clip_ids"], ["train/dia0_utt0"])

    def test_invalid_metadata(self):
        for row, error in [((1, 0, "fear"), "duplicate train/dia1_utt0"),
                           ((1, 0, "anger"), "labels 'fear', 'anger'"),
                           ((1, 2, "unknown"), "unknown emotion"),
                           ((-1, 0, "joy"), "invalid Dialogue_ID")]:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, error):
                self.annotations("train", self.rows + [row])
                self.manifest()

    def test_missing_header_empty_annotations_and_missing_directory(self):
        csv_path = self.root / "train_sent_emo.csv"
        csv_path.write_text("Dialogue_ID,Emotion\n1,joy\n")
        with self.assertRaisesRegex(ValueError, "missing columns.*Utterance_ID"):
            self.manifest()
        self.annotations("train", [])
        with self.assertRaisesRegex(ValueError, "no annotations"):
            self.manifest()
        (self.root / MEDIA_DIRS["train"]).rename(self.root / "moved")
        with self.assertRaisesRegex(ValueError, "Missing media directory"):
            self.manifest()

    def test_flac_manifest_covers_train_and_dev_only(self):
        for split in ("train", "dev"):
            directory = self.root / split
            directory.mkdir()
            (directory / "dia1_utt0.flac").write_bytes(b"fixture")
        (self.root / "test_sent_emo.csv").unlink()

        manifest = build_manifest(self.root, self.root, 1, 42, audio_flac=True)

        self.assertEqual(list(manifest["summary"]), ["train", "dev"])
        self.assertEqual([clip["audio_path"] for clip in manifest["clips"]],
                         ["train/dia1_utt0.flac", "dev/dia1_utt0.flac"])
        self.assertEqual(manifest["train_subset"]["clip_ids"], ["train/dia1_utt0"])

    def test_cli_writes_and_preserves_last_good_output(self):
        output = self.root / "results" / "manifest.json"
        args = [sys.executable, "-m", "cavers.prepare", "--data-root", str(self.root),
                "--output", str(output)]
        subprocess.run(args, check=True, capture_output=True)
        original = output.read_bytes()
        self.assertEqual(len(json.loads(original)["clips"]), 9)
        self.annotations("test", self.rows + [self.rows[0]])
        failed = subprocess.run(args, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("duplicate test/dia1_utt0", failed.stderr)
        self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
