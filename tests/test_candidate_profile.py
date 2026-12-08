import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.candidate import ProfileDetector, load_detector
from roadeye.detection.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class ProfileTests(unittest.TestCase):
    def detector(self):
        detector = ProfileDetector.__new__(ProfileDetector)
        detector.lighting = {}
        detector.detectors = {"day": Mock(), "night": Mock()}
        detector.rules = []
        for name in ("vehicle", "pedestrian", "motorcycle", "bicycle"):
            rules = {"name": name}
            for phase, threshold in (("day", 0.25), ("night", 0.40)):
                rules[phase] = {
                    "sources": [phase],
                    "mode": "single",
                    "weights": [1.0] * 4,
                    "threshold": threshold,
                }
            detector.rules.append(rules)
        for arm in detector.detectors.values():
            arm.detect.return_value = [
                {
                    "class_id": 1,
                    "confidence": 0.35,
                    "bbox_xyxy": [10, 10, 20, 20],
                }
            ]
        return detector

    @patch("roadeye.detection.candidate.frame_probability")
    def test_one_inference_per_selected_source_and_conf_override(self, probability):
        frame = np.zeros((64, 64, 3), np.uint8)
        detector = self.detector()
        probability.return_value = 0.1
        result = detector.detect(frame)
        self.assertEqual([r["class_name"] for r in result], ["pedestrian"])
        detector.detectors["day"].detect.assert_called_once()
        detector.detectors["night"].detect.assert_not_called()

        probability.return_value = 0.8
        self.assertEqual(detector.detect(frame), [])
        self.assertEqual(len(detector.detect(frame, conf=0.30)), 1)
        self.assertEqual(detector.detectors["night"].detect.call_count, 2)

    def test_invalid_conf_is_rejected_before_inference(self):
        detector = self.detector()
        with self.assertRaises(ValueError):
            detector.detect(np.zeros((64, 64, 3), np.uint8), conf=True)
        self.assertFalse(any(d.detect.called for d in detector.detectors.values()))


class LoadDetectorTests(unittest.TestCase):
    @patch("roadeye.detection.candidate.ObjectDetector")
    def test_existing_toml_keeps_its_model_and_allows_device_override(self, detector):
        path = CONFIGS / "detection-final.toml"
        self.assertIs(load_detector(path), detector.return_value)
        detector.assert_called_once_with(load_config(path))
        self.assertIs(load_detector(path, device="mps"), detector.return_value)
        self.assertEqual(detector.call_args.args[0].device, "mps")
        self.assertEqual(detector.call_args.args[0].weights, load_config(path).weights)

    @patch("roadeye.detection.night_motorcycle.NightMotorcycleDetector")
    def test_phase2_config_dispatches_to_night_refinement(self, detector):
        path = CONFIGS / "detection-candidate-night-v2.json"
        self.assertIs(load_detector(path, device="mps"), detector.return_value)
        config_path, settings, base_factory = detector.call_args.args
        self.assertEqual(config_path, path)
        self.assertEqual(settings["base"], "detection-candidate.json")
        self.assertEqual(set(settings["models"]), {"coco26m_960", "motorbest_768"})
        self.assertIs(base_factory, ProfileDetector)
        self.assertEqual(detector.call_args.kwargs, {"device": "mps"})
