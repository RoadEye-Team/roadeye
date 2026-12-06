import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from ultralytics.engine.results import Results

from roadeye.detection.config import _read_passes, load_config
from roadeye.detection.detector import ObjectDetector


class MultiScaleTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path("configs/detection-night-multiscale.toml"))
        self.frame = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
        names = dict(enumerate(self.config.mapping.project_names))
        self.model = Mock(names=names)
        self.loader = self.enterContext(
            patch("roadeye.detection.detector.load_model", return_value=self.model)
        )
        self.detector = ObjectDetector(self.config)

        def predict(**kwargs):
            rows = [
                [1, 2, 5, 5, score, cid]
                for cid, score in enumerate((0.2, 0.1, 0.04, 0.03))
            ]
            return [
                Results(kwargs["source"], "fixture", names, boxes=torch.tensor(rows))
            ]

        self.model.predict.side_effect = predict

    def test_operating_and_ap_calls_use_same_geometry_and_candidate_cap(self):
        before = self.frame.copy()
        for cap in [300, 2]:
            with (
                self.subTest(cap=cap),
                patch("roadeye.detection.detector.INFERENCE_MAX_DET", cap),
            ):
                ap = self.detector.detect(self.frame, conf=0.001)
                op = self.detector.detect(self.frame)
                self.assertEqual(
                    op,
                    [
                        r
                        for r in ap
                        if r["confidence"] > self.config.operating_conf[r["class_id"]]
                    ],
                )
                self.assertEqual(
                    [o["class_id"] for o in op], [1, 2] if cap == 300 else [1]
                )
                self.assertEqual(op[0]["bbox_xyxy"], [6, 2, 10, 5])
                if cap == 300:
                    self.assertEqual(op[1]["bbox_xyxy"], [1, 2, 5, 5])
        self.loader.assert_called_once()
        first, second = [call.kwargs for call in self.model.predict.call_args_list[-2:]]
        np.testing.assert_array_equal(first["source"], before[:, ::-1])
        np.testing.assert_array_equal(second["source"], before)
        self.assertEqual([first["imgsz"], second["imgsz"]], [640, 704])
        np.testing.assert_array_equal(self.frame, before)

    def test_backend_caps_only_the_classes_owned_by_each_pass(self):
        names = dict(enumerate(self.config.mapping.project_names))

        def predict(**kwargs):
            rows = [[1, 1, 5, 5, 0.95, 0], [2, 1, 6, 5, 0.90, 0], [3, 1, 7, 5, 0.75, 2]]
            if kwargs["imgsz"] == 640:
                rows = []
            selected = [r for r in rows if r[-1] in kwargs["classes"]][
                : kwargs["max_det"]
            ]
            return [
                Results(
                    kwargs["source"],
                    "fixture",
                    names,
                    boxes=torch.tensor(selected).reshape(-1, 6),
                )
            ]

        self.model.predict.side_effect = predict
        with patch("roadeye.detection.detector.INFERENCE_MAX_DET", 2):
            self.assertEqual(
                [d["class_id"] for d in self.detector.detect(self.frame)], [2]
            )
        first, second = [call.kwargs for call in self.model.predict.call_args_list]
        self.assertEqual(set(first["classes"]), {0, 1, 3})
        self.assertEqual(second["classes"], [2])

    def test_caller_edits_do_not_change_a_loaded_policy(self):
        expected = self.detector.detect(self.frame)
        self.config.passes[0].class_conf.clear()
        self.config.passes.clear()
        self.assertEqual(self.detector.detect(self.frame), expected)

    def test_rejects_invalid_python_profiles_before_loading_weights(self):
        first, second = self.config.passes
        self.loader.reset_mock()
        for passes in (
            [],
            [first],
            [first, first],
            [second, replace(first, imgsz=0)],
            [first, replace(second, class_conf={"motorcycle": float("nan")})],
        ):
            with self.subTest(passes=passes), self.assertRaises(ValueError):
                ObjectDetector(replace(self.config, passes=passes))
        self.loader.assert_not_called()

    def test_rejects_missing_repeated_unknown_classes_and_invalid_geometry(self):
        base = load_config(Path("configs/detection-final.toml"))
        first = {"class_conf": {"vehicle": 0.1, "pedestrian": 0.2, "bicycle": 0.2}}
        last = {"class_conf": {"motorcycle": 0.1}}
        for passes in (
            [first],
            [first, last, last],
            [first, {"class_conf": {"other": 0.1}}],
            [first, {**last, "imgsz": 0}],
            [first, {**last, "flip_horizontal": 1}],
            [first, {"class_conf": {"motorcycle": float("nan")}}],
        ):
            with self.subTest(passes=passes), self.assertRaises(ValueError):
                _read_passes(passes, base)
        with self.assertRaises(ValueError):
            _read_passes([first, last], replace(base, model_kind="coco"))
