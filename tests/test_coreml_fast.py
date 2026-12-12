import hashlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.candidate import load_detector
from roadeye.detection.coreml import MODEL_ORDER, CoreMLDetector

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class FastProfileTest(unittest.TestCase):
    @patch("roadeye.detection.coreml.CoreMLDetector")
    def test_only_explicit_fast_config_selects_mixed_precision(self, factory):
        for suffix in ("coreml", "fast"):
            config = CONFIGS / f"detection-night-recall-1280-{suffix}.json"
            load_detector(config, device="mps")
            factory.assert_called_once_with(
                CONFIGS / "detection-candidate-night-v2.json",
                night_recall=True,
                fast_recall=suffix == "fast",
            )
            factory.reset_mock()
            with self.assertRaises(ValueError):
                load_detector(config, device="cpu")

    def test_invalid_combinations_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            settings = json.loads(
                (CONFIGS / "detection-night-recall-1280-fast.json").read_bytes()
            )
            for change in (
                {"base": "detection-candidate-night-v2.json"},
                {"profile": "typo"},
                {"extra": True},
            ):
                path.write_text(json.dumps(settings | change))
                with self.assertRaisesRegex(ValueError, "unknown Core ML profile"):
                    load_detector(path)

    def test_fast_assets_require_separate_verification(self):
        detector = CoreMLDetector.__new__(CoreMLDetector)
        detector.fast_recall = True
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "--fast"):
                detector._load_night_recall(CONFIGS, root)
            (root / "files.json").write_bytes(b"{}")
            with (
                patch.dict(
                    os.environ,
                    {
                        "ROADEYE_RECALL_MANIFEST_SHA256": hashlib.sha256(
                            b"{}"
                        ).hexdigest()
                    },
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, "manifest"),
            ):
                detector._load_night_recall(CONFIGS, root)

    @patch("roadeye.detection.coreml.CoreMLModel")
    def test_576_base_package_is_verified_before_loading(self, factory):
        detector = CoreMLDetector.__new__(CoreMLDetector)
        detector.models = {}
        detector.bridge = Mock()
        detector._base_960_units = 2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "coco26m_960-576.mlpackage"
            hashes = {}
            for member in (
                "Manifest.json",
                "Data/com.apple.CoreML/model.mlmodel",
                "Data/com.apple.CoreML/weights/weight.bin",
            ):
                path = package / member
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test")
                hashes[str(path.relative_to(root))] = hashlib.sha256(
                    b"test"
                ).hexdigest()
            detector._load_base_576(root, hashes)
            self.assertIs(
                detector.models["coco26m_960", 576, 960], factory.return_value
            )
            self.assertEqual(factory.call_args.args[2:], ((1, 84, 11340), 2))
            (package / "Manifest.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                detector._load_base_576(root, hashes)
            factory.assert_called_once()

    def test_invalid_optional_576_does_not_block_other_shapes(self):
        detector = CoreMLDetector.__new__(CoreMLDetector)
        detector.models = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "coco26m_960-576.mlpackage"
            package.mkdir()
            for partial in (True, False):
                if not partial:
                    (package / "Manifest.json").write_bytes(b"invalid")
                with (
                    self.subTest(partial=partial),
                    self.assertLogs("roadeye.detection.coreml", level="WARNING"),
                ):
                    detector._load_optional_base_576(root)
                self.assertFalse(detector.models)

    def test_failed_optional_warmup_releases_only_the_extra_model(self):
        detector = CoreMLDetector.__new__(CoreMLDetector)
        detector.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(detector.pool.shutdown)
        key = ("coco26m_960", 576, 960)
        required = ("coco26m_960", 544, 960)
        base, extra = Mock(), Mock()
        detector.models = {required: base}
        detector._component = Mock(side_effect=RuntimeError("warmup failed"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "coco26m_960-576.mlpackage").mkdir()
            with (
                patch.object(
                    detector,
                    "_load_base_576",
                    side_effect=lambda *_: detector.models.update({key: extra}),
                ),
                self.assertLogs("roadeye.detection.coreml", level="WARNING"),
            ):
                detector._load_optional_base_576(root)
        self.assertEqual(detector.models, {required: base})
        extra.close.assert_called_once_with()
        base.close.assert_not_called()
        self.assertEqual(detector._component.call_args.args[1].shape, (1, 3, 576, 960))
        # A required model's warmup failure must still stop initialization.
        detector.models = {key: base}
        with self.assertRaisesRegex(RuntimeError, "warmup failed"):
            detector._warm_models()

    def test_fast_576_is_required_when_declared_and_takes_precedence(self):
        detector = CoreMLDetector.__new__(CoreMLDetector)
        detector.fast_recall = True
        detector.models = {}
        detector.components = {}
        detector.engine = Mock()
        detector.pads = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fast = root / "night-recall-1280-fast"
            fast.mkdir()
            (root / "coco26m_960-576.mlpackage").mkdir()
            hashes = {"coco26m_960-576.mlpackage/Manifest.json": "digest"}
            data = json.dumps(hashes).encode()
            (fast / "files.json").write_bytes(data)
            key = ("coco26m_960", 576, 960)
            with patch.dict(
                os.environ,
                ROADEYE_FAST_RECALL_MANIFEST_SHA256=hashlib.sha256(data).hexdigest(),
            ):
                with self.assertRaises(FileNotFoundError):
                    detector._load_night_recall(CONFIGS, fast)
                with (
                    patch.object(detector, "_load_base_576") as load,
                    patch(
                        "roadeye.detection.night_recall.NightRecallDetector",
                        return_value=Mock(aux={}),
                    ),
                ):
                    load.side_effect = lambda *_: detector.models.update({key: Mock()})
                    detector._load_night_recall(CONFIGS, fast)
                    detector._load_optional_base_576(root)
                    load.assert_called_once_with(fast, hashes)


class FastDispatchTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)
        det = self.det = CoreMLDetector.__new__(CoreMLDetector)
        det.fast_recall = True
        det.closed = False
        det.lock = Lock()
        det.pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(det.pool.shutdown)
        det.pending = {}
        det.engine = Mock()
        det.day_models = MODEL_ORDER[-2:]
        det.recall = Mock()
        det.recall.aux = {"quality": Mock(), "coco": Mock()}
        det.components = {
            name: Mock(_imgsz=8) for name in (*MODEL_ORDER, *det.recall.aux)
        }
        det.models = {(name, 4, 8): Mock() for name in det.components}
        det.pads = {8: lambda *, image: image}
        det._component = Mock(return_value=[])

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.9)
    def test_auxiliary_dispatched_once_before_fusion_and_drained_on_failure(
        self, _light
    ):
        def fuse(frame, *, start_aux, **kwargs):
            self.assertIsNone(start_aux)
            self.assertCountEqual(self.det.pending, self.det.components)
            raise RuntimeError("fusion failed")

        self.det.recall.detect.side_effect = fuse
        with self.assertRaisesRegex(RuntimeError, "fusion failed"):
            self.det.detect(self.frame)
        self.assertFalse(self.det.pending)
        calls = self.det._component.call_args_list
        self.assertCountEqual([c.args[0] for c in calls], self.det.components)
        self.assertEqual(len({id(c.args[1]) for c in calls}), 1)
        expected = (
            self.frame[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        )
        np.testing.assert_array_equal(calls[0].args[1], expected)

    @patch("roadeye.detection.coreml.frame_probability")
    def test_day_and_scheduled_skips_do_not_launch_auxiliary_models(self, light):
        for probability, schedule, expected in (
            (0.09, None, self.det.day_models),
            (0.9, Mock(), MODEL_ORDER),
        ):
            light.return_value = probability
            self.det._component.reset_mock()
            self.det.detect(self.frame, schedule=schedule)
            args = self.det.recall.detect.call_args.kwargs
            self.assertIs(args["schedule"], schedule)
            self.assertEqual(callable(args["start_aux"]), schedule is not None)
            self.assertCountEqual(
                [c.args[0] for c in self.det._component.call_args_list], expected
            )

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.9)
    def test_speculative_results_do_not_displace_crowded_primary(self, _light):
        from roadeye.detection.night_recall import NightRecallDetector

        primary = [{"class_id": 0, "confidence": 0.8}] * 298
        recall = NightRecallDetector.__new__(NightRecallDetector)
        recall.phase2 = self.det.engine
        recall.phase2.prepare.return_value.return_value = primary
        recall.aux = self.det.recall.aux
        self.det.recall = recall
        self.assertIs(self.det.detect(self.frame), primary)
        self.assertFalse(self.det.pending)
        self.assertEqual(self.det._component.call_count, len(MODEL_ORDER) + 2)
        for detector in recall.aux.values():
            detector.detect.assert_not_called()

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.9)
    def test_interrupted_submission_cannot_run_unregistered_inference(self, _light):
        submit = self.det.pool.submit
        accepted = []

        def interrupt(*args, **kwargs):
            job = submit(*args, **kwargs)
            accepted.append(job)
            if len(accepted) == len(MODEL_ORDER) + 1:
                raise KeyboardInterrupt
            return job

        with (
            patch.object(self.det.pool, "submit", side_effect=interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.det.detect(self.frame)
        self.assertFalse(self.det.pending)
        accepted[-1].result(timeout=2)
        self.assertCountEqual(
            [call.args[0] for call in self.det._component.call_args_list], MODEL_ORDER
        )
        self.det._component.reset_mock()
        self.det.detect(self.frame.copy())
        self.assertCountEqual(
            [call.args[0] for call in self.det._component.call_args_list],
            self.det.components,
        )

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.9)
    def test_closed_worker_falls_back_only_for_its_own_stream_and_shape(self, _light):
        from roadeye.detection.coreml_native import IsolatedCoreMLModel

        failed = IsolatedCoreMLModel.__new__(IsolatedCoreMLModel)
        failed.closed = True
        self.det.models["quality", 4, 8] = failed
        fallback = Mock(return_value=["mps"])
        quality = self.det._dispatch("quality", fallback, expected_conf=None)
        coco = self.det._dispatch(
            "coco", Mock(side_effect=AssertionError), expected_conf=None
        )
        self.det._component.return_value = ["coreml"]

        def fuse(frame, *, start_aux, **kwargs):
            if start_aux is not None:
                start_aux()
            return quality(frame) + coco(frame)

        self.det.recall.detect.side_effect = fuse
        for fast in (True, False):
            self.det.fast_recall = fast
            self.det._component.reset_mock()
            self.assertEqual(self.det.detect(self.frame), ["mps", "coreml"])
            self.assertCountEqual(
                [call.args[0] for call in self.det._component.call_args_list],
                [*MODEL_ORDER, "coco"],
            )
        self.assertEqual(fallback.call_count, 2)
        for name in self.det.components:
            self.det.models[name, 3, 8] = Mock()
        self.assertEqual(self.det.detect(self.frame[:3]), ["coreml", "coreml"])
        self.assertEqual(fallback.call_count, 2)
