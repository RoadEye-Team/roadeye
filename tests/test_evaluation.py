import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from roadeye.detection import evaluate
from roadeye.detection.evaluation import coco_index, evaluate_split

NAMES = ["vehicle", "pedestrian", "motorcycle", "bicycle"]


def manifest_row(sample, light="day", split="val", width=200, height=100):
    return {
        "sample_id": sample,
        "split": split,
        "width": str(width),
        "height": str(height),
        "exported_image": f"images/{split}/{sample}.png",
        "exported_label": f"labels/{split}/{sample}.txt",
        "source_video_id": sample,
        "scene_group": sample,
        "sequence_frame_number": "0",
        "light_condition": light,
    }


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.rows = [
            manifest_row("unused", split="test"),
            manifest_row("a"),
            manifest_row("b", "night", width=100, height=200),
        ]
        self.images = evaluate.image_map(self.rows, "val")
        self.boxes = [
            ("0", 0.5, 0.5, 1.0, 1.0),
            ("1", 0.25, 0.25, 0.5, 0.5),
            ("2", 0.5, 0.5, 0.25, 0.25),
            ("3", 0.75, 0.75, 0.5, 0.5),
        ]
        self.anns = [
            evaluate.annotation(self.images[i % 2], box, i + 1)
            for i, box in enumerate(self.boxes)
        ]
        self.gt = coco_index(
            self.images, [{"id": i, "name": n} for i, n in enumerate(NAMES)], self.anns
        )

    def prediction(self, cid, score=0.9, **overrides):
        gt = self.anns[cid]
        return {
            "image_id": gt["image_id"],
            "category_id": cid,
            "bbox": gt["bbox"],
            "score": score,
            **overrides,
        }

    def test_perfect_predictions_keep_vehicle_zero_and_original_geometry(self):
        self.assertEqual([i["id"] for i in self.images], [2, 3])
        self.assertEqual(self.anns[0]["bbox"], [0, 0, 200, 100])
        self.assertEqual(self.anns[1]["bbox"], [0, 0, 50, 100])
        self.assertEqual(self.anns[3]["area"], 5000)
        metrics, diag, errors = evaluate_split(
            self.gt, [self.prediction(i) for i in range(4)], 0.25
        )
        self.assertAlmostEqual(metrics["all"]["map50_95"], 1)
        for item in metrics["all"]["classes"]:
            self.assertEqual((item["tp"], item["fp"], item["fn"]), (1, 0, 0))
            self.assertAlmostEqual(item["ap50"], 1)
        self.assertEqual(len(diag["recall"]), 101)
        self.assertEqual(errors, [])

    def test_empty_predictions_and_unsupported_classes(self):
        metrics, _, _ = evaluate_split(self.gt, [], 0.25)
        for item in metrics["all"]["classes"]:
            self.assertEqual(
                (item["recall"], item["ap50"], item["ap50_95"], item["fn"]),
                (0, 0, 0, 1),
            )
            self.assertIsNone(item["precision"])
        self.assertEqual(metrics["all"]["map50"], 0)
        night_vehicle = metrics["night"]["classes"][0]
        self.assertIsNone(night_vehicle["recall"])
        self.assertIsNone(night_vehicle["ap50"])

    def test_low_confidence_tp_duplicate_and_background_fp(self):
        pred = [
            self.prediction(0),
            self.prediction(0, 0.8),
            self.prediction(1, 0.25),
            self.prediction(2, bbox=[0, 0, 5, 5]),
            self.prediction(3, image_id=2, bbox=[20, 5, 5, 5]),
        ]
        metrics, _, _ = evaluate_split(self.gt, pred, 0.25)
        v, p, m, b = metrics["all"]["classes"]
        self.assertEqual((v["tp"], v["fp"], v["precision"]), (1, 1, 0.5))
        self.assertAlmostEqual(v["ap50"], 1)
        self.assertEqual((p["recall"], p["fn"]), (0, 1))
        self.assertAlmostEqual(p["ap50"], 1)
        for item in (m, b):
            self.assertEqual(
                (item["tp"], item["fp"], item["fn"], item["ap50"]), (0, 1, 1, 0)
            )
        self.assertAlmostEqual(metrics["all"]["map50"], 0.5)
        day_bike = metrics["day"]["classes"][3]
        self.assertEqual(
            (day_bike["gt"], day_bike["predictions"], day_bike["fp"]), (0, 1, 1)
        )
        self.assertIsNone(day_bike["ap50_95"])
        self.assertIsNone(day_bike["recall"])

    def test_off_diagonal_confusion_is_fp_and_fn_in_classwise_metrics(self):
        metrics, diag, _ = evaluate_split(
            self.gt, [self.prediction(0, category_id=1)], 0.25
        )
        v, p, *_ = metrics["all"]["classes"]
        self.assertEqual((v["fn"], p["fp"], p["tp"]), (1, 1, 0))
        matrix = diag["confusion_gt_by_prediction"]
        self.assertEqual(matrix[0][1], 1)
        self.assertEqual(matrix[1][-1], 1)
        self.assertEqual(matrix[-1][1], 0)

    def test_ap_cap_does_not_truncate_operating_predictions(self):
        preds = [self.prediction(0, bbox=[0, 0, 2, 2]) for _ in range(100)] + [
            self.prediction(0, 0.5)
        ]
        metrics, _, _ = evaluate_split(self.gt, preds, 0.25)
        item = metrics["all"]["classes"][0]
        self.assertEqual((item["tp"], item["fp"], item["ap50"]), (1, 100, 0))

    def test_id_map_rejects_missing_duplicate_or_absent_selection(self):
        for sample in ("", "a"):
            with self.assertRaisesRegex(ValueError, "sample_id"):
                evaluate.image_map([*self.rows, manifest_row(sample)], "val")
        with self.assertRaisesRegex(ValueError, "no manifest images"):
            evaluate.image_map(self.rows, "train")

    def test_failed_sample_is_recorded_separately_from_empty_success(self):
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        detector = Mock()
        detector.detect.return_value = []
        self.enterContext(
            patch.object(
                evaluate,
                "read_sample",
                side_effect=[(None, [self.boxes[0]]), ValueError("bad PNG")],
            )
        )
        with self.assertRaisesRegex(RuntimeError, "b: bad PNG"):
            evaluate.collect_predictions(
                output, self.rows, self.images, {}, detector, 0.001, output
            )
        records = [
            json.loads(s)
            for s in (output / "predictions.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            records[0],
            {"image_id": 2, "sample_id": "a", "status": "ok", "detections": []},
        )
        self.assertEqual(
            records[1],
            {"image_id": 3, "sample_id": "b", "status": "error", "error": "bad PNG"},
        )


class EvaluationOutputTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = root / "val"
        row = manifest_row("sample")
        png, label = root / row["exported_image"], root / row["exported_label"]
        png.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        cv2.imwrite(str(png), np.zeros((100, 200, 3), dtype=np.uint8))
        label.write_text("0 0.5 0.5 0.5 0.5\n")
        row.update(
            sha256=evaluate.sha256(png),
            exported_label_sha256=evaluate.sha256(label),
            exported_boxes="1",
        )
        intake = root / "intake.json"
        intake.write_text(
            json.dumps(
                {
                    "manifest_sha256": "fixture",
                    "class_box_counts": {"val": {"0": 1, "1": 0, "2": 0, "3": 0}},
                    "scene_counts": {"val": 1},
                }
            )
        )
        self.enterContext(
            patch.object(
                evaluate,
                "verified_manifest",
                return_value=({"names": dict(enumerate(NAMES))}, [row]),
            )
        )
        self.enterContext(
            patch.object(evaluate, "ObjectDetector")
        ).return_value.detect.return_value = []
        self.argv = [
            "evaluate",
            "--dataset",
            str(root),
            "--intake",
            str(intake),
            "--config",
            str(Path(__file__).resolve().parents[1] / "configs/detection.toml"),
            "--output",
            str(self.output),
        ]

    def test_failed_final_record_keeps_partial_run_and_allows_retry(self):
        self.enterContext(patch("sys.argv", self.argv))
        with (
            patch.object(
                evaluate, "code_version", side_effect=OSError("cannot record version")
            ),
            self.assertRaisesRegex(OSError, "cannot record version"),
        ):
            evaluate.main()
        self.assertFalse(self.output.exists())
        (partial,) = self.output.parent.glob(".val.partial-*")
        self.assertTrue((partial / "predictions.jsonl").is_file())
        self.assertFalse((partial / "run.json").exists())

        evaluate.main()
        self.assertEqual(
            json.loads((self.output / "run.json").read_text())["processed"], 1
        )
        self.assertTrue((self.output / "metrics.csv").is_file())
        self.assertFalse((self.output / "pr50.png").exists())
        self.assertEqual(list(self.output.glob("error-*.jpg")), [])
        with self.assertRaises(FileExistsError):
            evaluate.main()

    def test_report_figures_use_the_same_verified_reader_as_inference(self):
        self.enterContext(patch("sys.argv", [*self.argv, "--figures"]))
        reader = self.enterContext(
            patch.object(evaluate, "read_sample", wraps=evaluate.read_sample)
        )
        evaluate.main()
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(*reader.call_args_list)
        self.assertTrue((self.output / "pr50.png").is_file())
        self.assertEqual(
            cv2.imread(str(self.output / "error-day-sample.jpg")).shape, (100, 200, 3)
        )
