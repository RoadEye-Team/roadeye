import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from roadeye.detection import finetune_recovery, night_addon
from scripts import night_selection as night


class NightSelectionTest(unittest.TestCase):
    def test_resume_requires_pinned_addition_even_if_both_records_change(self):
        base = dict.fromkeys(finetune_recovery.RUN_KEYS, "test")
        base["release"] = night_addon.RELEASE
        valid = {**base, "addition_manifest_sha256": night_addon.MANIFEST_SHA256}
        finetune_recovery.check_run(valid, valid)
        for damaged in (base, {**base, "addition_manifest_sha256": "other"}):
            for pair in ((valid, damaged), (damaged, valid), (damaged, damaged)):
                with self.subTest(pair=pair), self.assertRaises(ValueError):
                    finetune_recovery.check_run(*pair)

    def test_untrusted_addition_is_rejected_before_copying(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest_additions.csv").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "manifest"):
                night_addon.add_training_inputs(root, root / "new", {})
            self.assertFalse((root / "new").exists())

    def test_paired_prediction_and_record_edits_cannot_change_baseline(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "final"
            folder.mkdir()
            (folder / "predictions.jsonl").write_bytes(b"")
            record = folder / "run.json"
            record.write_text(
                json.dumps(
                    {
                        "predictions_sha256": hashlib.sha256(b"").hexdigest(),
                        "split": "val",
                        "detections": 0,
                    }
                )
            )
            with (
                patch.object(night, "verified_val_export", return_value=b"{}"),
                patch.object(
                    night,
                    "coco_index",
                    return_value=SimpleNamespace(dataset={"images": []}),
                ),
                patch.object(night, "sha256", return_value=night.IMAGE_IDS_SHA),
                self.assertRaisesRegex(ValueError, "predictions"),
            ):
                night.read_run(folder, record)

    def test_first_changed_frame_in_sequence_and_empty_class_support(self):
        gt = SimpleNamespace(
            imgs={
                i: {
                    "id": i,
                    "scene_group": "s",
                    "sample_id": str(i),
                    "light_condition": "night",
                    "sequence_frame_number": i,
                }
                for i in (4, 2, 3, 1)
            },
            cats={0: {"name": "vehicle"}, 3: {"name": "bicycle"}},
            imgToAnns={i: [{"id": i, "category_id": 0}] for i in range(1, 5)},
        )
        rows = night.case_keys(gt, {3: 1}, {2: 1, 4: 2})
        self.assertEqual(
            [(r["frames"], r["image_id"]) for r in rows],
            [(2, 2), (1, 3), (1, None), (0, None), (0, None), (4, None)],
        )
        self.assertEqual(night.bottom_offset([0, 0, 4, 7], [2, 1, 8, 3]), (4, -3))
