import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.candidate import load_detector
from roadeye.detection.night_recall import NightRecallDetector, supplement


def box(category, score, x):
    return {"class_id": category, "confidence": score, "bbox_xyxy": [x, 0, x + 10, 10]}


class NightRecallTests(unittest.TestCase):
    def test_supplement_respects_primary_source_rules_thresholds_and_ties(self):
        primary = [box(1, 0.4, 0)]
        raw = [box(1, 0.9, 1), box(1, 0.037, 20), box(1, 0.1, 40), box(3, 0.9, 80)]
        coco = [
            box(1, 0.1, 41),
            box(2, 0.9, 100),
            box(3, 0.004, 80),
            box(3, 0.005, 100),
            box(3, 0.006, 120),
        ]
        quality = [
            box(2, 0.034, 100),
            box(2, 0.033, 120),
            box(3, 0.003, 60),
            box(3, 0.0031, 80),
        ]
        result = supplement(
            primary,
            {"raw": raw, "coco": coco, "quality": quality},
            [1, 0.24, 0.38, 0.1],
        )
        self.assertEqual(
            result,
            [
                *primary,
                box(1, 0.1 * 0.24, 40),
                box(2, 0.034 * 0.38, 100),
                box(3, 0.006 * 0.1, 120),
                box(3, 0.0031 * 0.1, 80),
            ],
        )

    def test_budget_is_split_evenly_among_three_classes(self):
        primary = [box(0, 0.9, 0)] * 296
        candidates = [box(category, 0.8, x) for category in (1, 2, 3) for x in (0, 30)]
        result = supplement(
            primary, {"raw": [], "coco": candidates, "quality": candidates}, [1] * 4
        )
        self.assertEqual([b["class_id"] for b in result[296:]], [1, 2, 3])

    @patch("roadeye.detection.night_recall.frame_probability")
    @patch("roadeye.detection.night_recall.ObjectDetector")
    @patch("roadeye.detection.night_motorcycle.NightMotorcycleDetector")
    def test_loaded_profile_gates_auxiliary_inference_and_uses_phase2_score_scale(
        self, phase2_factory, aux_factory, probability
    ):
        phase2 = phase2_factory.return_value
        phase2.detect.side_effect = lambda frame, conf=None: (
            [box(0, 0.7, 0)] if conf is None else []
        )
        phase2.base.rules = [
            {"day": {"threshold": 0.3}, "night": {"threshold": 0.1}}
        ] * 4
        phase2.threshold = 0.38
        coco, quality = Mock(), Mock()
        coco.detect.return_value = []
        quality.detect.return_value = [box(2, 0.5, 0)]
        aux_factory.side_effect = [coco, quality]
        cfg = (
            Path(__file__).resolve().parents[1]
            / "configs/detection-night-recall-1280.json"
        )
        detector = load_detector(cfg, device="cpu")
        for call, floor in zip(aux_factory.call_args_list, (0.005, 0.001), strict=True):
            config = call.args[0]
            self.assertEqual(
                (config.imgsz, config.inference_floor, config.device),
                (1280, floor, "cpu"),
            )
            self.assertEqual(call.kwargs["project_classes"], (1, 2, 3))
        frame = np.zeros((64, 64, 3), np.uint8)
        probability.return_value = 0.0999
        self.assertEqual(detector.detect(frame), [box(0, 0.7, 0)])
        coco.detect.assert_not_called()
        quality.detect.assert_not_called()
        for p, scale in ((0.10, 0.3), (0.50, 0.38)):
            probability.return_value = p
            self.assertEqual(
                detector.detect(frame), [box(0, 0.7, 0), box(2, 0.5 * scale, 0)]
            )
        self.assertEqual(detector.detect(frame, conf=0.19), [box(0, 0.7, 0)])

    @patch("roadeye.detection.night_recall.frame_probability", return_value=0.8)
    def test_failed_optional_stream_preserves_primary_and_healthy_streams(self, _):
        detector = NightRecallDetector.__new__(NightRecallDetector)
        detector.phase2 = Mock(threshold=0.38)
        detector.phase2.base.rules = [{"night": {"threshold": 0.5}}] * 4
        detector.aux = {"coco": Mock(), "quality": Mock()}
        frame = np.zeros((64, 64, 3), np.uint8)
        primary = box(0, 0.8, 0)
        supplemental = {
            "raw": box(1, 0.10, 10),
            "coco": box(3, 0.20, 30),
            "quality": box(2, 0.50, 20),
        }
        for failed in ({"raw"}, {"coco"}, {"quality"}, set(supplemental)):
            with self.subTest(failed=failed):

                def optional(name, failed=failed):
                    if name in failed:
                        raise RuntimeError(f"{name} inference failed")
                    return [supplemental[name]]

                detector.phase2.detect.side_effect = lambda frame, conf=None: (
                    [primary] if conf is None else optional("raw")
                )
                for name, model in detector.aux.items():
                    model.detect.side_effect = lambda frame, name=name: optional(name)
                with self.assertLogs(
                    "roadeye.detection.night_recall", level="WARNING"
                ) as logs:
                    output = detector.detect(frame)
                self.assertIn(primary, output)
                self.assertCountEqual(
                    [b["class_id"] for b in output],
                    [0]
                    + [
                        obj["class_id"]
                        for name, obj in supplemental.items()
                        if name not in failed
                    ],
                )
                for name in failed:
                    self.assertIn(name, " ".join(logs.output))
        detector.phase2.detect.side_effect = RuntimeError("primary failed")
        with self.assertRaisesRegex(RuntimeError, "primary failed"):
            detector.detect(frame)
