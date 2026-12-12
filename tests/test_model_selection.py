import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from roadeye.detection.evaluate import verified_val_export, write_json
from roadeye.detection.evaluation import coco_index
from roadeye.detection.selection_evidence import (
    PREDICTIONS_SHA256,
    RECORDS,
    recorded_mac,
)
from scripts.issue_19.compare import (
    choose_model,
    choose_operating_point,
    main,
    verified_predictions,
)


class SelectionTests(unittest.TestCase):
    def test_prediction_hashes_match_the_committed_evaluator_records(self):
        records = Path(__file__).resolve().parents[1] / RECORDS
        for name in ("b0", "f1", "f1-nms60", "f1-nms80"):
            with self.subTest(name=name):
                run = json.loads((records / f"{name}-run.json").read_bytes())
                self.assertEqual(PREDICTIONS_SHA256[name], run["predictions_sha256"])

    def test_changed_benchmark_cannot_break_a_tie(self):
        mac = recorded_mac(Path(__file__).resolve().parents[1])
        mac["summary"]["F1"]["p95_ms"] = 0.1
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / RECORDS).mkdir(parents=True)
            write_json(repo / RECORDS / "mac.json", mac)
            with self.assertRaisesRegex(ValueError, "recorded #19 benchmark"):
                recorded_mac(repo)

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


class GroundTruthTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.truth = {
            "images": [{"id": 12, "sample_id": "a"}],
            "categories": [{"id": 0, "name": "vehicle"}],
            "annotations": [
                {"id": 1, "image_id": 12, "category_id": 0, "bbox": [1, 2, 3, 4]}
            ],
        }
        self.path = self.root / "ground_truth.coco.json"
        write_json(self.path, self.truth)
        self.original = self.path.read_bytes().replace(b"\r\n", b"\n")
        self.enterContext(
            patch(
                "roadeye.detection.evaluate.VAL_GROUND_TRUTH_SHA256",
                hashlib.sha256(self.original).hexdigest(),
            )
        )

    def test_verified_export_accepts_both_line_endings(self):
        for newline in (b"\n", b"\r\n"):
            with self.subTest(newline=newline):
                self.path.write_bytes(self.original.replace(b"\n", newline))
                self.assertEqual(verified_val_export(self.root), self.original)

    def test_identical_label_changes_cannot_produce_a_recommendation(self):
        self.truth["annotations"][0]["bbox"][0] += 1
        for name in ("b0", "f1", "f1-nms60", "f1-nms80"):
            folder = self.root / name
            folder.mkdir()
            write_json(folder / self.path.name, self.truth)
            write_json(folder / "run.json", {})
        output = self.root / "tables"
        with (
            patch("sys.argv", ["compare.py", str(self.root), str(output)]),
            self.assertRaisesRegex(ValueError, "fixed v1.1 val ground truth"),
        ):
            main()
        self.assertFalse(output.exists())


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "b0"
        self.folder.mkdir()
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
        self.run = self.write_predictions(self.records)
        self.enterContext(
            patch.dict(PREDICTIONS_SHA256, b0=self.run["predictions_sha256"])
        )

    def write_predictions(self, records):
        raw = "".join(json.dumps(row) + "\n" for row in records).encode()
        (self.folder / "predictions.jsonl").write_bytes(raw)
        return {
            "predictions_sha256": hashlib.sha256(raw).hexdigest(),
            "processed": 2,
            "detections": 1,
        }

    def test_low_scores_come_from_checked_rows_even_with_stale_coco_output(self):
        (self.folder / "predictions.coco.json").write_text("[]")
        self.assertEqual(
            verified_predictions(self.folder, self.run, self.gt),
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
            verified_predictions(self.folder, self.run, self.gt)

    def test_changed_prediction_with_a_matching_run_hash_is_rejected(self):
        self.records[1]["detections"][0]["confidence"] = 0.99
        forged = self.write_predictions(self.records)
        with self.assertRaisesRegex(ValueError, "recorded #19 run"):
            verified_predictions(self.folder, forged, self.gt)

    def test_crlf_run_must_match_its_own_digest_before_normalization(self):
        expected = verified_predictions(self.folder, self.run, self.gt)
        path = self.folder / "predictions.jsonl"
        raw = path.read_bytes().replace(b"\n", b"\r\n")
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "invalid raw predictions"):
            verified_predictions(self.folder, self.run, self.gt)
        run = dict(self.run, predictions_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(verified_predictions(self.folder, run, self.gt), expected)

    def test_missing_duplicate_failed_or_mismatched_samples_are_rejected(self):
        empty, detected = self.records
        for rows in (
            [detected],
            [empty, empty, detected],
            [dict(empty, status="error"), detected],
            [dict(empty, sample_id="b"), detected],
        ):
            run = self.write_predictions(rows)
            with (
                self.subTest(rows=rows),
                patch.dict(PREDICTIONS_SHA256, b0=run["predictions_sha256"]),
                self.assertRaisesRegex(
                    ValueError, "prediction record|prediction counts"
                ),
            ):
                verified_predictions(self.folder, run, self.gt)
