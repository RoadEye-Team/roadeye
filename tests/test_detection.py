import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection import checkpoint as snapshots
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
        self.snapshot_root = self.path.parent.resolve() / ".roadeye" / "snapshots"
        self.enterContext(
            patch.object(snapshots, "_snapshot_root", return_value=self.snapshot_root)
        )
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
        self.assertFalse(self.snapshot_root.exists())

    def test_finetuned_load_uses_verified_snapshot(self):
        checkpoint = b"chosen checkpoint"
        original = self.path.parent / "yolov5n.pt"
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
            self.assertEqual(path.name, "checkpoint.pt")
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

    def test_copy_budget_survives_source_change(self):
        path = self.path.parent / "source.pt"
        expected = hashlib.sha256(b"abc").hexdigest()
        for replacement, written in ((b"abcdef", 3), (b"xyz", 3), (b"a", 1)):
            with self.subTest(replacement=replacement):
                path.write_bytes(b"abc")
                target = self.path.parent / "copy.pt"

                @contextmanager
                def change_source_before_copy(replacement=replacement, target=target):
                    path.write_bytes(replacement)
                    yield target

                with (
                    patch.object(
                        snapshots, "_snapshot_path", change_source_before_copy
                    ),
                    self.assertRaisesRegex(ValueError, "checkpoint"),
                    snapshots.verified_checkpoint(path, expected),
                ):
                    self.fail("changed checkpoint was accepted")
                self.assertEqual(target.stat().st_size, written)
                target.unlink()

    def test_reclaim_interrupted_copy_preserves_live_model(self):
        path = self.path.parent / "weights.pt"
        path.write_bytes(b"model")
        expected = hashlib.sha256(b"model").hexdigest()
        child = """
import os, sys
from pathlib import Path
from roadeye.detection import checkpoint
checkpoint._snapshot_root = lambda: Path(sys.argv[1])
with checkpoint._snapshot_path() as path:
    path.write_bytes(b'partial')
    print(path, flush=True)
    os._exit(0)
"""
        with snapshots.verified_checkpoint(path, expected) as live:
            result = subprocess.run(
                [sys.executable, "-c", child, str(self.snapshot_root)],
                check=True,
                capture_output=True,
                text=True,
                timeout=20,
            )
            orphan = Path(result.stdout.strip())
            self.assertTrue(orphan.is_file())
            with snapshots.verified_checkpoint(path, expected) as second:
                self.assertFalse(orphan.parent.exists())
                self.assertEqual(live.read_bytes(), b"model")
                self.assertEqual(second.read_bytes(), b"model")
        self.assertEqual(list(self.snapshot_root.glob("load-*")), [])

    @unittest.skipUnless(os.name == "posix", "POSIX directory mode")
    def test_unsafe_snapshot_path_is_rejected_before_cleanup(self):
        root = self.snapshot_root
        snapshots._prepare_snapshot_root(root)
        for path, mode in ((root, 0o755), (root.parent, 0o777)):
            with self.subTest(path=path):
                old = path.stat().st_mode
                path.chmod(mode)
                with (
                    patch.object(snapshots, "_reclaim_unused") as reclaim,
                    self.assertRaises(PermissionError),
                    snapshots._snapshot_path(),
                ):
                    self.fail("unsafe directory accepted")
                reclaim.assert_not_called()
                path.chmod(old)

    @unittest.skipUnless(os.name == "posix", "POSIX symbolic link")
    def test_symlink_parent_rejected_before_root_creation(self):
        target = self.path.parent / "other"
        target.mkdir()
        self.snapshot_root.parent.symlink_to(target, target_is_directory=True)
        with self.assertRaises(PermissionError):
            snapshots._prepare_snapshot_root(self.snapshot_root)
        self.assertFalse((target / "snapshots").exists())

    @unittest.skipUnless(sys.platform == "darwin", "macOS ACL")
    def test_writable_acl_on_snapshot_parent_is_rejected(self):
        root = self.snapshot_root
        root.parent.mkdir(mode=0o700)
        subprocess.run(
            ["/bin/chmod", "+a", "everyone allow add_file", str(root.parent)],
            check=True,
        )
        self.addCleanup(
            subprocess.run, ["/bin/chmod", "-N", str(root.parent)], check=True
        )
        with self.assertRaisesRegex(PermissionError, "ACL"):
            snapshots._prepare_snapshot_root(root)
        self.assertFalse(root.exists())

    @unittest.skipUnless(os.name == "posix", "POSIX ownership")
    def test_other_owner_is_rejected_even_in_private_mode(self):
        root = self.snapshot_root
        snapshots._prepare_snapshot_root(root)
        original_lstat = Path.lstat

        def different_owner(path):
            info = original_lstat(path)
            if path == root:
                fields = list(info)
                fields[4] = os.geteuid() + 1
                return os.stat_result(fields)
            return info

        with (
            patch.object(Path, "lstat", different_owner),
            self.assertRaises(PermissionError),
        ):
            snapshots._prepare_snapshot_root(root)

    def test_registry_lock_error_stops_snapshot_creation(self):
        with (
            patch.object(snapshots, "_lock", side_effect=PermissionError("registry")),
            self.assertRaisesRegex(PermissionError, "registry"),
            snapshots._snapshot_path(),
        ):
            self.fail("snapshot created without registry")
        self.assertEqual(list(self.snapshot_root.iterdir()), [])

    def test_load_error_survives_snapshot_teardown_failures(self):
        config = self.read(self.default.replace("../weights/yolo11n.pt", "test.pt"))
        config.weights.write_bytes(b"test")
        config.weights_sha256 = hashlib.sha256(b"test").hexdigest()

        def check_failure(failure):
            with ExitStack() as faults:
                original = ValueError("model initialization failed")

                def fail_loading(_snapshot):
                    if failure == "remove":
                        target = patch.object(snapshots.shutil, "rmtree")
                    else:
                        method = "release" if failure == "owner" else "acquire"
                        target = patch.object(snapshots.FileLock, method)
                    # 복사본 생성 후 정리 단계에만 오류를 주입한다.
                    faults.enter_context(target).side_effect = PermissionError(failure)
                    raise original

                with (
                    patch("roadeye.detection.model.YOLO", side_effect=fail_loading),
                    self.assertLogs(snapshots.__name__, level="WARNING") as logs,
                    self.assertRaises(ValueError) as caught,
                ):
                    load_model(config)
                self.assertIs(caught.exception, original)
                self.assertIn(str(self.snapshot_root / "load-"), logs.output[0])
                self.assertIn(failure, logs.output[0])

        for failure in ("registry", "owner", "remove"):
            with self.subTest(failure=failure):
                check_failure(failure)

    def test_finalizer_logs_failed_removal_and_next_load_recovers(self):
        config = self.read(self.default.replace("../weights/yolo11n.pt", "test.pt"))
        config.weights.write_bytes(b"test")
        config.weights_sha256 = hashlib.sha256(b"test").hexdigest()
        with (
            patch("roadeye.detection.model.YOLO") as yolo,
            patch("roadeye.detection.model.validate_model_names"),
        ):
            yolo.return_value.task = "detect"
            yolo.return_value.to.return_value = yolo.return_value
            model = load_model(config)
            directory = yolo.call_args.args[0].parent
        del yolo
        with (
            patch.object(
                snapshots.shutil, "rmtree", side_effect=PermissionError("busy")
            ),
            self.assertLogs(snapshots.__name__, level="WARNING") as logs,
        ):
            del model
            gc.collect()
        self.assertIn(str(directory), logs.output[0])
        self.assertIn("busy", logs.output[0])
        self.assertTrue(directory.exists())
        with snapshots._snapshot_path():
            self.assertFalse(directory.exists())

    def test_reclamation_error_is_local_to_one_stale_entry(self):
        root = self.snapshot_root
        snapshots._prepare_snapshot_root(root)
        stuck = root / "load-stuck"
        real_remove = snapshots.shutil.rmtree
        real_lock = snapshots._lock

        def remove(directory):
            if directory == stuck and failure == "delete":
                raise PermissionError("cannot remove stale snapshot")
            real_remove(directory)

        def lock(path):
            if path.parent == stuck and failure == "lock":
                raise PermissionError("cannot open stale lock")
            return real_lock(path)

        stuck.mkdir(mode=0o700)
        for failure in ("lock", "delete"):
            with self.subTest(failure=failure):
                other = root / "load-other"
                other.mkdir(mode=0o700)
                with (
                    patch.object(snapshots, "_lock", side_effect=lock),
                    patch.object(snapshots.shutil, "rmtree", side_effect=remove),
                    self.assertLogs(snapshots.__name__, level="WARNING") as logs,
                    snapshots._snapshot_path() as new,
                ):
                    self.assertTrue(new.parent.is_dir())
                    self.assertTrue(stuck.exists())
                    self.assertFalse(other.exists())
                self.assertIn(str(stuck), logs.output[0])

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
