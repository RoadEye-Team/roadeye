import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from roadeye.detection.evaluation import coco_index
from scripts.issue_19.compare import (
    choose_model,
    choose_operating_point,
    verified_predictions,
)


class SelectionTests(unittest.TestCase):
    def test_common_metric_then_pedestrian_recall_then_latency(self):
        def result(ap, recall):
            return {
                "all": {
                    "map50_95": ap,
                    "classes": [{"class_name": "pedestrian", "recall": recall}],
                }
            }

        mac = {"summary": {"B0": {"p95_ms": 20}, "F1": {"p95_ms": 18}}}
        for second, winner in [
            (result(0.3, 0.1), "F1"),
            (result(0.1, 0.8), "B0"),
            (result(0.2, 0.3), "B0"),
            (result(0.2, 0.4), "F1"),
        ]:
            with self.subTest(second=second):
                self.assertEqual(
                    choose_model({"B0": result(0.2, 0.4), "F1": second}, mac), winner
                )

    def test_operating_point_preserves_selected_models_reference_recall(self):
        reference = {
            "model": "B0",
            "nms": 0.7,
            "conf": 0.25,
            "macro_f1": 0.50,
            "fp": 100,
            "pedestrian_recall": 0.4,
        }
        better = {**reference, "conf": 0.15, "macro_f1": 0.55}
        rows = [
            reference,
            better,
            {**better, "conf": 0.10, "fp": 110},
            {**better, "conf": 0.3, "macro_f1": 0.60, "pedestrian_recall": 0.3},
            {**reference, "model": "F1", "macro_f1": 0.95},
        ]
        self.assertEqual(choose_operating_point(rows, "B0"), better)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.gt = coco_index(
            [{"id": 12, "sample_id": "a"}, {"id": 15, "sample_id": "b"}],
            [{"id": 0, "name": "vehicle"}],
            [],
        )
        self.records = [
            {"image_id": 12, "sample_id": "a", "status": "ok", "detections": []},
            {
                "image_id": 15,
                "sample_id": "b",
                "status": "ok",
                "detections": [
                    {
                        "class_id": 0,
                        "class_name": "vehicle",
                        "confidence": 0.18,
                        "bbox_xyxy": [10, 20, 40, 60],
                    }
                ],
            },
        ]

    def write_predictions(self, records):
        raw = "".join(json.dumps(row) + "\n" for row in records).encode()
        (self.folder / "predictions.jsonl").write_bytes(raw)
        return {
            "predictions_sha256": hashlib.sha256(raw).hexdigest(),
            "processed": 2,
            "detections": 1,
        }

    def test_low_scores_come_from_checked_rows_even_with_stale_coco_output(self):
        run = self.write_predictions(self.records)
        (self.folder / "predictions.coco.json").write_text("[]")
        self.assertEqual(
            verified_predictions(self.folder, run, self.gt),
            [
                {
                    "image_id": 15,
                    "category_id": 0,
                    "score": 0.18,
                    "bbox": [10, 20, 30, 40],
                }
            ],
        )
        self.records[1]["detections"][0]["confidence"] = 0.12
        self.write_predictions(self.records)
        with self.assertRaisesRegex(ValueError, "invalid raw predictions"):
            verified_predictions(self.folder, run, self.gt)

    def test_missing_duplicate_failed_or_mismatched_samples_are_rejected(self):
        empty, detected = self.records
        for rows in (
            [detected],
            [empty, empty, detected],
            [dict(empty, status="error"), detected],
            [dict(empty, sample_id="b"), detected],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                verified_predictions(self.folder, self.write_predictions(rows), self.gt)
