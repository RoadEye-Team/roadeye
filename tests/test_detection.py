import gc
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.config import load_config
from roadeye.detection.contract import make_detection, validate_frame
from roadeye.detection.model import load_model, validate_model_names

CONFIG = Path(__file__).resolve().parents[1] / "configs/detection.toml"
# 가상 이름으로 ID 순서만 검사한다.
MAPPING = """
[mapping]
version = "test-v1"
project_names = ["sample-a", "sample-b", "sample-c", "sample-d"]
"""
COCO_SOURCES = """
[mapping.coco_to_project]
car = "sample-a"
bus = "sample-a"
bicycle = "sample-b"
motorcycle = "sample-c"
person = "sample-d"
"""


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "detector.toml"
        self.default, _ = CONFIG.read_text(encoding="utf-8").split("[mapping]", 1)

    def read(self, content):
        self.path.write_text(content, encoding="utf-8")
        return load_config(self.path)

    def test_unmapped_config(self):
        config = self.read(self.default)
        self.assertEqual(
            config.weights, (self.path.parent / "../weights/yolo11n.pt").resolve()
        )
        self.assertEqual(config.model_kind, "coco")
        self.assertIsNone(config.mapping)

    def test_release_mapping(self):
        mapping = load_config(CONFIG).mapping
        self.assertEqual(mapping.version, "aihub597-road-objects-v1.1")
        self.assertEqual(
            mapping.project_names, ["vehicle", "pedestrian", "motorcycle", "bicycle"]
        )
        self.assertEqual(
            mapping.coco_to_project,
            {
                "person": "pedestrian",
                "bicycle": "bicycle",
                "car": "vehicle",
                "motorcycle": "motorcycle",
                "bus": "vehicle",
                "truck": "vehicle",
            },
        )

    def test_invalid_configs(self):
        for old, new, error in (
            ('device = "cpu"', "", "missing fields"),
            ("nms_iou", "iou", "nms_iou"),
            ('"cpu"', '"gpu"', "device"),
            ("640", "true", "imgsz"),
            ("640", "0", "imgsz"),
            ("0.25", "nan", "conf"),
            ("0.7", "1.1", "nms_iou"),
            ('"coco"', '"finetuned"', "mapping"),
            ('"coco"', '"unknown"', "model_kind"),
            ('"../weights/yolo11n.pt"', '""', "weights"),
        ):
            with (
                self.subTest(old=old, new=new),
                self.assertRaisesRegex(ValueError, error),
            ):
                self.read(self.default.replace(old, new))

    def test_missing_weights(self):
        config = self.read(self.default.replace("../weights/yolo11n.pt", "missing.pt"))
        with self.assertRaises(FileNotFoundError):
            load_model(config)

    def test_digest_is_required_and_validated(self):
        line = next(
            s for s in self.default.splitlines() if s.startswith("weights_sha256")
        )
        for replacement in (
            "",
            'weights_sha256 = "' + "z" * 64 + '"',
            'weights_sha256 = "1234"',
            "weights_sha256 = 123",
        ):
            with (
                self.subTest(replacement=replacement),
                self.assertRaisesRegex(ValueError, "weights_sha256"),
            ):
                self.read(self.default.replace(line, replacement))

    def test_replaced_weights_rejected_before_yolo(self):
        config = self.read(self.default.replace("../weights/yolo11n.pt", "changed.pt"))
        config.weights.write_bytes(b"replacement")
        with patch("roadeye.detection.model.YOLO") as yolo:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_model(config)
            yolo.assert_not_called()

    def test_finetuned_load_uses_verified_snapshot(self):
        checkpoint = b"chosen checkpoint"
        original = self.path.parent / "best.pt"
        original.write_bytes(checkpoint)
        digest = hashlib.sha256(checkpoint).hexdigest()
        settings = self.default.replace("../weights/yolo11n.pt", original.name)
        old_digest = load_config(CONFIG).weights_sha256
        config = self.read(
            settings.replace(old_digest, digest.upper()).replace(
                '"coco"', '"finetuned"'
            )
            + MAPPING
        )

        def open_snapshot(path):
            original.write_bytes(b"new export")
            self.assertEqual(path.read_bytes(), checkpoint)
            model = Mock(
                task="detect", names=dict(enumerate(config.mapping.project_names))
            )
            model.to.return_value = model
            model.ckpt_path = path
            return model

        with patch("roadeye.detection.model.YOLO", side_effect=open_snapshot):
            model = load_model(config)
        snapshot = model.ckpt_path
        self.assertEqual(snapshot.read_bytes(), checkpoint)
        del model
        gc.collect()
        self.assertFalse(snapshot.exists())

    def test_finetuned_class_order(self):
        config = self.read(self.default.replace('"coco"', '"finetuned"') + MAPPING)
        expected = dict(enumerate(config.mapping.project_names))
        validate_model_names(config, expected)
        with self.assertRaisesRegex(ValueError, "model.names"):
            validate_model_names(config, {**expected, 1: expected[0]})

    def test_coco_mapping(self):
        config = self.read(self.default + MAPPING + COCO_SOURCES)
        self.assertEqual(config.mapping.version, "test-v1")
        self.assertEqual(config.mapping.coco_to_project["bus"], "sample-a")
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_model_names(config, {0: "unrecognized"})

    def test_invalid_mappings(self):
        for mapping in (
            MAPPING,
            MAPPING.replace('"test-v1"', '""') + COCO_SOURCES,
            MAPPING.replace("sample-d", "sample-a") + COCO_SOURCES,
            MAPPING + COCO_SOURCES.replace("sample-c", "sample-a"),
        ):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                self.read(self.default + mapping)

    def test_base_model_rejects_project_names(self):
        with self.assertRaisesRegex(ValueError, "model.names"):
            validate_model_names(self.read(self.default), {0: "sample-a"})


class ContractTests(unittest.TestCase):
    def test_frame_is_read_only_for_validation(self):
        frame = np.zeros((27, 51, 3), dtype=np.uint8)
        frame.setflags(write=False)
        validate_frame(frame)
        self.assertFalse(frame.any())

    def test_invalid_frames(self):
        for frame, error in (
            (None, TypeError),
            (np.empty((10, 10, 3), np.float32), TypeError),
            (np.empty((10, 10), np.uint8), ValueError),
            (np.empty((10, 10, 4), np.uint8), ValueError),
            (np.empty((0, 10, 3), np.uint8), ValueError),
        ):
            with self.subTest(error=error), self.assertRaises(error):
                validate_frame(frame)

    def test_detection_is_json_serializable(self):
        box = np.array([0, 1.5, 31, 19], dtype=np.float32)
        record = make_detection(np.int64(2), "motorcycle", np.float32(0.75), box)
        self.assertEqual(
            json.loads(json.dumps([record], allow_nan=False)),
            [
                {
                    "class_id": 2,
                    "class_name": "motorcycle",
                    "confidence": 0.75,
                    "bbox_xyxy": [0, 1.5, 31, 19],
                }
            ],
        )
        self.assertIs(type(record["class_id"]), int)
        self.assertTrue(all(type(value) is float for value in record["bbox_xyxy"]))

    def test_invalid_detection(self):
        for class_id, score, box in (
            (True, 0.5, [0, 0, 1, 1]),
            (1, float("nan"), [0, 0, 1, 1]),
            (1, 0.5, [0, 1, 2, float("inf")]),
            (1, 0.5, [0, 0, 0, 1]),
        ):
            with self.subTest(box=box), self.assertRaises(ValueError):
                make_detection(class_id, "test", score, box)
