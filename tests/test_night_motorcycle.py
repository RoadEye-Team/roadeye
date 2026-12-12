import unittest
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.night_motorcycle import NightMotorcycleDetector


def box(class_id, confidence):
    return {
        "class_id": class_id,
        "class_name": ["vehicle", "pedestrian", "motorcycle", "bicycle"][class_id],
        "bbox_xyxy": [2, 4, 10, 12],
        "confidence": confidence,
    }


class MotorcycleRefinementTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((32, 32, 3), np.uint8)
        self.detector = NightMotorcycleDetector.__new__(NightMotorcycleDetector)
        self.detector.base = Mock()
        self.detector.base.rules = [{"night": {"threshold": 0.3}}] * 4
        self.detector.layers = [{"source": "extra", "weight": 1.0}]
        self.detector.models = {"extra": Mock()}
        self.detector.threshold = 0.4

    @patch("roadeye.detection.night_motorcycle.frame_probability", return_value=0.9)
    def test_preserves_other_classes_and_respects_capacity(self, _):
        other = [box(0, 0.6)] * 299
        self.detector.base.detect.return_value = other + [box(0, 0.2)]
        self.detector.models["extra"].detect.return_value = [
            box(2, 0.8),
            box(2, 0.7),
            box(3, 0.9),
        ]
        output = self.detector.detect(self.frame)
        self.assertEqual(output[1:], other)
        self.assertEqual(output[0], box(2, 0.8))
        self.assertEqual(self.detector.detect(self.frame, conf=0.85), [])

    @patch("roadeye.detection.night_motorcycle.frame_probability", return_value=0.4)
    def test_day_uses_original_profile_and_caller_threshold(self, _):
        self.detector.base.detect.return_value = [box(3, 0.51)]
        self.assertEqual(self.detector.detect(self.frame, conf=0.5), [box(3, 0.51)])
        self.detector.base.detect.assert_called_once_with(self.frame, conf=0.5)
        self.detector.models["extra"].detect.assert_not_called()
