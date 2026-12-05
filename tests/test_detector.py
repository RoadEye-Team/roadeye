import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from ultralytics.engine.results import Results
from ultralytics.utils import ROOT, YAML

from roadeye.detection.config import load_config
from roadeye.detection.detector import ObjectDetector
from roadeye.detection.example import detect_video

CONFIG = Path(__file__).resolve().parents[1] / "configs/detection.toml"


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG)
        self.frame = np.arange(27 * 51 * 3, dtype=np.uint8).reshape(27, 51, 3)
        self.names = YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"]
        self.model = Mock(names=self.names)
        self.load = self.enterContext(
            patch("roadeye.detection.detector.load_model", return_value=self.model)
        )

    def output(self, rows):
        data = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
        self.model.predict.return_value = [
            Results(self.frame, "sample.png", self.model.names, boxes=data)
        ]

    def test_coco_mapping_clipping_and_json(self):
        detector = ObjectDetector(self.config)
        ids = [0, 1, 2, 3, 5, 7, 11]
        self.output([[i * 5 - 1, -2, i * 5 + 4, 34, 0.9, k] for i, k in enumerate(ids)])
        before = self.frame.copy()
        records = detector.detect(self.frame)
        self.assertEqual([r["class_id"] for r in records], [1, 3, 0, 2, 0, 0])
        self.assertEqual(
            [r["class_name"] for r in records],
            ["pedestrian", "bicycle", "vehicle", "motorcycle", "vehicle", "vehicle"],
        )
        self.assertEqual(records[0]["bbox_xyxy"], [0, 0, 4, 27])
        self.assertAlmostEqual(records[0]["confidence"], 0.9)
        self.assertEqual(json.loads(json.dumps(records, allow_nan=False)), records)
        np.testing.assert_array_equal(self.frame, before)
        kwargs = self.model.predict.call_args.kwargs
        self.assertIs(kwargs["source"], self.frame)
        self.assertEqual(set(kwargs["classes"]), {0, 1, 2, 3, 5, 7})
        self.assertFalse(kwargs["agnostic_nms"])
        self.assertEqual(
            (kwargs["conf"], kwargs["iou"], kwargs["device"], kwargs["imgsz"]),
            (0.25, 0.7, "cpu", 640),
        )
        detector.detect(self.frame, conf=0.001)
        self.assertEqual(self.model.predict.call_args.kwargs["conf"], 0.001)
        detector.detect(self.frame)
        self.assertEqual(self.model.predict.call_args.kwargs["conf"], 0.25)
        self.load.assert_called_once_with(self.config)

    def test_vehicle_nms_preserves_other_classes_and_separate_boxes(self):
        detector = ObjectDetector(self.config)
        self.output(
            [
                [0, 0, 8, 8, 0.6, 2],
                [0, 0, 8, 8, 0.9, 5],
                [0, 0, 8, 8, 0.7, 7],
                [0, 0, 8, 8, 0.8, 0],
                [0, 0, 8, 8, 0.6, 1],
                [30, 10, 55, 27, 0.4, 2],
            ]
        )
        records = detector.detect(self.frame)
        self.assertEqual([r["class_id"] for r in records], [0, 1, 3, 0])
        self.assertAlmostEqual(records[0]["confidence"], 0.9)
        self.assertEqual(records[-1]["bbox_xyxy"], [30, 10, 51, 27])

    def test_finetuned_direct_ids(self):
        config = replace(
            self.config,
            model_kind="finetuned",
            mapping=replace(self.config.mapping, coco_to_project={}),
        )
        self.model.names = dict(enumerate(config.mapping.project_names))
        detector = ObjectDetector(config)
        self.output([[1, 1, 4, 5, 0.01, k] for k in range(4)])
        records = detector.detect(self.frame, conf=0.001)
        self.assertEqual([r["class_id"] for r in records], list(range(4)))
        self.assertEqual(
            [r["class_name"] for r in records], config.mapping.project_names
        )

    def test_empty_and_degenerate_boxes(self):
        detector = ObjectDetector(self.config)
        for rows in ([], [[51, 1, 60, 20, 0.5, 2]], [[10, 10, 5, 11, 0.5, 2]]):
            self.output(rows)
            self.assertEqual(detector.detect(self.frame), [])

    def test_invalid_frame_or_conf_never_predicts(self):
        detector = ObjectDetector(self.config)
        for frame in (None, self.frame.astype(float), self.frame[:, :, :2]):
            with self.assertRaises((TypeError, ValueError)):
                detector.detect(frame)
        for conf in (-1, True, np.nan, 1.1, "0.25"):
            with self.assertRaises(ValueError):
                detector.detect(self.frame, conf=conf)
        self.model.predict.assert_not_called()

    def test_missing_mapping(self):
        with self.assertRaisesRegex(ValueError, "mapping"):
            ObjectDetector(replace(self.config, mapping=None))
        self.load.assert_not_called()

    def test_malformed_output_and_backend_failure(self):
        detector = ObjectDetector(self.config)
        for row in (
            [1, 2, np.inf, 7, 0.5, 2],
            [1, 2, 4, 7, np.nan, 2],
            [1, 2, 4, 7, 0.5, 99],
            [1, 2, 4, 7, 0.5, 2.5],
        ):
            self.output([row])
            with self.assertRaises(ValueError):
                detector.detect(self.frame)
        self.model.predict.return_value = [Results(self.frame, "sample", self.names)]
        with self.assertRaises(ValueError):
            detector.detect(self.frame)
        self.model.predict.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            detector.detect(self.frame)


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.capture = self.enterContext(
            patch("roadeye.detection.example.cv2.VideoCapture")
        ).return_value
        self.capture.read.side_effect = [(True, Mock()), (False, None)]
        self.detector = Mock()
        self.detector.detect.return_value = []
        self.path = Path("sample.mp4")
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))

    def test_eof_after_last_frame(self):
        self.capture.get.return_value = 1
        detect_video(self.path, self.detector)
        self.assertEqual(
            json.loads(self.stdout.getvalue()),
            {
                "video_id": "sample.mp4",
                "frame_index": 0,
                "timestamp_ms": 0.0,
                "detections": [],
            },
        )
        self.capture.release.assert_called_once()

    def test_relative_decoder_time_and_unavailable_timestamps(self):
        for times, expected in (
            ([300, 340, 340, 320, 460], [0, 40, None, None, 160]),
            ([float("nan"), 50], [None, None]),
        ):
            self.stdout.seek(0)
            self.stdout.truncate()
            self.capture.get.side_effect = [len(times), *times]
            self.capture.read.side_effect = [(True, Mock())] * len(times) + [
                (False, None)
            ]
            detect_video(self.path, self.detector)
            records = [json.loads(line) for line in self.stdout.getvalue().splitlines()]
            self.assertEqual([r["timestamp_ms"] for r in records], expected)
            self.assertEqual(
                [r["frame_index"] for r in records], list(range(len(times)))
            )

    def test_premature_or_unconfirmed_eof(self):
        for declared in (2, 0):
            self.capture.get.return_value = declared
            self.capture.read.side_effect = [(True, Mock()), (False, None)]
            with self.assertRaisesRegex(OSError, "sample.mp4: read stopped at frame 1"):
                detect_video(self.path, self.detector)
        self.assertEqual(self.capture.release.call_count, 2)

    def test_failed_open_and_inference_release_capture(self):
        self.capture.isOpened.return_value = False
        with self.assertRaisesRegex(OSError, "sample.mp4"):
            detect_video(self.path, self.detector)
        self.capture.isOpened.return_value = True
        self.capture.get.side_effect = [1, 0.0]
        self.detector.detect.side_effect = ValueError("bad frame")
        with self.assertRaisesRegex(ValueError, "bad frame"):
            detect_video(self.path, self.detector)
        self.assertEqual(self.capture.release.call_count, 2)
