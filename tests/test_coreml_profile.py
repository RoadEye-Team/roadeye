import json
import os
import stat
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.candidate import load_detector
from roadeye.detection.coreml import MODEL_ORDER, CoreMLDetector


class CoreMLRouteTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((4, 8, 3), np.uint8)
        self.det = CoreMLDetector.__new__(CoreMLDetector)
        self.det.lock = Lock()
        self.det.closed = False
        self.det.pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.det.pool.shutdown)
        self.det.pending = {}
        self.det.engine = Mock()
        self.det.recall = None
        self.det.day_models = MODEL_ORDER[-2:]
        self.det.components = {name: Mock(_imgsz=8) for name in MODEL_ORDER}
        self.det.models = {(name, 4, 8): Mock() for name in MODEL_ORDER}
        self.det.pads = {8: lambda *, image: image}
        self.det._component = Mock(return_value=[])

    def test_verified_profile_can_retry_interrupted_fast_shutdown(self):
        profile = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "detection-night-recall-1280-verified.json"
        )
        with (
            patch("roadeye.detection.coreml.CoreMLDetector", return_value=self.det),
            patch("roadeye.detection.night_verifier.open_night_verifier") as verifier,
        ):
            detector = load_detector(profile)

        model = next(iter(self.det.models.values()))
        model.close.side_effect = [KeyboardInterrupt, None]
        with self.assertRaises(KeyboardInterrupt):
            detector.close()
        self.assertTrue(self.det.closed)
        self.assertIsNotNone(self.det.engine)

        detector.close()
        detector.close()
        self.assertIsNone(self.det.engine)
        self.assertEqual(model.close.call_count, 2)
        verifier.return_value.__exit__.assert_called_once()

    def test_active_models_share_one_tensor_and_clear_after_errors(self):
        for level, active in [(0.1, self.det.day_models), (0.9, MODEL_ORDER)]:
            with (
                self.subTest(level=level),
                patch("roadeye.detection.coreml.frame_probability", return_value=level),
            ):
                self.det._component.reset_mock()
                self.det.engine.detect.side_effect = RuntimeError("fusion failed")
                with self.assertRaisesRegex(RuntimeError, "fusion failed"):
                    self.det.detect(self.frame)
                calls = self.det._component.call_args_list
                self.assertCountEqual([c.args[0] for c in calls], active)
                self.assertEqual(len({id(c.args[1]) for c in calls}), 1)
                self.assertFalse(self.det.pending)

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.1)
    def test_unsupported_shape_delegates_the_original_frame(self, _lighting):
        frame = self.frame[:, :4]
        result = self.det.detect(frame, conf=0.4)
        self.assertIs(result, self.det.engine.detect.return_value)
        self.det.engine.detect.assert_called_once_with(frame, conf=0.4)
        self.det._component.assert_not_called()

    def test_recall_gate_selects_auxiliary_coreml_models_and_reuses_pending_results(
        self,
    ):
        self.det.recall = Mock()
        self.det.recall.aux = {"coco": Mock(), "quality": Mock()}
        for name in self.det.recall.aux:
            self.det.components[name] = Mock(_imgsz=8)
            self.det.models[name, 4, 8] = Mock()
        fallback = Mock(side_effect=AssertionError)
        read_base = self.det._dispatch(self.det.day_models[0], fallback)
        read_aux = self.det._dispatch("coco", fallback, expected_conf=None)
        for probability in (0.099, 0.10, 0.50):

            def fuse(frame, probability=probability, **kwargs):
                first = read_base(frame, conf=0.001)
                self.assertIs(first, read_base(frame, conf=0.001))
                if probability >= 0.10:
                    kwargs["start_aux"]()
                    return read_aux(frame)
                return first

            self.det.recall.detect.side_effect = fuse
            self.det._component.reset_mock()
            with patch(
                "roadeye.detection.coreml.frame_probability", return_value=probability
            ):
                self.det.detect(self.frame)
            active = list(MODEL_ORDER if probability >= 0.5 else self.det.day_models)
            if probability >= 0.10:
                active.extend(self.det.recall.aux)
            self.assertCountEqual(
                [call.args[0] for call in self.det._component.call_args_list], active
            )
        self.det.engine.detect.assert_not_called()

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.8)
    def test_recall_shape_fallback_keeps_supplement(self, _):
        self.det.recall = Mock()
        self.det.recall.aux = {"quality": Mock()}
        self.det.components["quality"] = Mock(_imgsz=16)
        self.det.pads[16] = Mock(side_effect=lambda *, image: image)
        fallback = Mock(return_value=["mps"])
        read_aux = self.det._dispatch("quality", fallback, expected_conf=None)
        read_base = self.det._dispatch(MODEL_ORDER[0], Mock(side_effect=AssertionError))
        self.det._component.return_value = ["coreml"]

        def fuse(frame, *, conf, start_aux, **kwargs):
            primary = read_base(frame, conf=0.001)
            if conf == 0.2:
                start_aux()
                return primary + read_aux(frame)
            return primary

        self.det.recall.detect.side_effect = fuse
        self.assertEqual(self.det.detect(self.frame, conf=0.1), ["coreml"])
        self.det.pads[16].assert_not_called()
        self.assertEqual(self.det.detect(self.frame, conf=0.2), ["coreml", "mps"])
        fallback.assert_called_once_with(self.frame, conf=None)

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.9)
    @patch("roadeye.detection.night_recall.frame_probability", return_value=0.9)
    def test_aux_jobs_submitted_only_when_primary_leaves_three_slots(self, *_):
        from roadeye.detection.night_recall import NightRecallDetector

        recall = NightRecallDetector.__new__(NightRecallDetector)
        self.det.recall = recall
        recall.phase2 = self.det.engine
        recall.phase2.base.rules = [{"night": {"threshold": 0.1}}] * 4
        recall.phase2.threshold = 0.38
        recall.aux = {}
        for name in ("coco", "quality"):
            detector = Mock(_imgsz=8)
            detector.detect = self.det._dispatch(
                name, Mock(side_effect=AssertionError), expected_conf=None
            )
            recall.aux[name] = self.det.components[name] = detector
            self.det.models[name, 4, 8] = Mock()
        for count in (300, 298, 297):
            with self.subTest(count=count):
                primary = [{"class_id": 0, "confidence": 0.9}] * count
                recall.phase2.prepare.return_value.side_effect = (
                    lambda conf=None, primary=primary: primary if conf is None else []
                )
                self.det._component.reset_mock()
                self.assertEqual(self.det.detect(self.frame), primary)
                expected = list(MODEL_ORDER) + (
                    list(recall.aux) if count == 297 else []
                )
                self.assertCountEqual(
                    [c.args[0] for c in self.det._component.call_args_list], expected
                )
                self.assertFalse(self.det.pending)

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.9)
    def test_interval_skips_auxiliary_preprocessing_and_fallback(self, lighting):
        from roadeye.detection.night_recall import NightRecallDetector, ScheduledRecall

        recall = NightRecallDetector.__new__(NightRecallDetector)
        self.det.recall = recall
        recall.phase2 = self.det.engine
        recall.phase2.base.rules = [{"night": {"threshold": 0.1}}] * 4
        recall.phase2.threshold = 0.38
        recall.phase2.prepare.return_value.return_value = []
        recall.aux = {}
        self.det.pads[16] = Mock(
            side_effect=lambda *, image: np.zeros((8, 16, 3), np.uint8)
        )
        fallback = Mock(return_value=[])
        for name in ("quality", "coco"):
            model = Mock(_imgsz=16)
            model.detect = self.det._dispatch(name, fallback, expected_conf=None)
            recall.aux[name] = self.det.components[name] = model
            self.det.models[name, 8, 16] = Mock()
        video = ScheduledRecall(self.det, 3)
        with patch(
            "roadeye.detection.night_recall.frame_probability",
            side_effect=AssertionError,
        ):
            for _ in range(4):
                video.detect(self.frame)
        self.assertEqual(lighting.call_count, 4)
        self.assertEqual(self.det.pads[16].call_count, 2)
        self.assertEqual(self.det._component.call_count, 4 * len(MODEL_ORDER) + 4)
        fallback.assert_not_called()
        self.assertFalse(self.det.pending)

    def test_recall_manifest_requires_independent_trust_anchor(self):
        from hashlib import sha256

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", clear=True):
            assets = Path(tmp)
            data = b"{}"
            (assets / "files.json").write_bytes(data)
            with self.assertRaisesRegex(ValueError, "Unexpected night recall"):
                self.det._load_night_recall(assets, assets)
            with (
                patch.dict(
                    "os.environ",
                    ROADEYE_RECALL_MANIFEST_SHA256=sha256(data).hexdigest(),
                ),
                patch(
                    "roadeye.detection.night_recall.NightRecallDetector",
                    side_effect=RuntimeError("verified"),
                ),
                self.assertRaisesRegex(RuntimeError, "verified"),
            ):
                self.det._load_night_recall(assets, assets)

    def test_recall_checks_open_descriptor_before_accepting_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            (assets / "files.json").write_bytes(b"{}")
            with (
                patch("roadeye.detection.coreml.os.open", wraps=os.open) as opened,
                patch(
                    "roadeye.detection.coreml.os.fstat",
                    return_value=Mock(st_mode=stat.S_IFCHR),
                ),
                self.assertRaisesRegex(ValueError, "Expected a regular Core ML asset"),
            ):
                self.det._load_night_recall(assets, assets)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(opened.call_args.args[1] & os.O_NONBLOCK)

    def test_verified_manifest_checks_member_type_and_digest_before_loading(self):
        from hashlib import sha256

        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            package = assets / "coco-736.mlpackage"
            package.mkdir()
            (package / "Manifest.json").write_bytes(b"unexpected")
            manifest = json.dumps(
                {"coco-736.mlpackage/Manifest.json": sha256(b"expected").hexdigest()}
            ).encode()
            (assets / "files.json").write_bytes(manifest)
            recall = Mock(aux={"coco": Mock()})
            recall.aux["coco"]._model.names = {0: "person"}
            with (
                patch.dict(
                    "os.environ",
                    ROADEYE_RECALL_MANIFEST_SHA256=sha256(manifest).hexdigest(),
                ),
                patch(
                    "roadeye.detection.night_recall.NightRecallDetector",
                    return_value=recall,
                ),
                patch("roadeye.detection.coreml.IsolatedCoreMLModel") as loader,
            ):
                with self.assertRaisesRegex(
                    ValueError, "Core ML asset checksum mismatch"
                ):
                    self.det._load_night_recall(assets, assets)
                fstat = os.fstat
                member_stat = (package / "Manifest.json").stat()

                def member_is_special(fd):
                    info = fstat(fd)
                    return (
                        Mock(st_mode=stat.S_IFCHR)
                        if os.path.samestat(info, member_stat)
                        else info
                    )

                with (
                    patch(
                        "roadeye.detection.coreml.os.fstat",
                        side_effect=member_is_special,
                    ),
                    self.assertRaisesRegex(
                        ValueError,
                        "regular Core ML asset: .*coco-736.mlpackage/Manifest.json",
                    ),
                ):
                    self.det._load_night_recall(assets, assets)
                loader.assert_not_called()

    def test_expanded_and_original_packages_open_their_verified_shapes(self):
        from hashlib import sha256

        members = (
            "Manifest.json",
            "Data/com.apple.CoreML/model.mlmodel",
            "Data/com.apple.CoreML/weights/weight.bin",
        )
        for folder, heights in (
            ("night-recall-1280", (736, 992)),
            ("night-recall-1280-v2", (736, 768, 992, 1024)),
        ):
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as tmp:
                assets = Path(tmp) / folder
                hashes = {}
                aux = {"coco": Mock(), "quality": Mock()}
                for name, detector in aux.items():
                    detector._model.names = {0: "person"}
                    for height in heights:
                        for member in members:
                            rel = f"{name}-{height}.mlpackage/{member}"
                            dest = assets / rel
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(b"data")
                            hashes[rel] = sha256(b"data").hexdigest()
                manifest = json.dumps(hashes).encode()
                (assets / "files.json").write_bytes(manifest)
                with (
                    patch.dict(
                        "os.environ",
                        ROADEYE_RECALL_MANIFEST_SHA256=sha256(manifest).hexdigest(),
                    ),
                    patch(
                        "roadeye.detection.night_recall.NightRecallDetector",
                        return_value=Mock(aux=aux),
                    ),
                    patch("roadeye.detection.coreml.IsolatedCoreMLModel") as loader,
                ):
                    self.det._load_night_recall(assets, assets)
                self.assertCountEqual(
                    [
                        (call.args[1].stem, call.args[2])
                        for call in loader.call_args_list
                    ],
                    [
                        (f"{name}-{height}", (1, 3, height, 1280))
                        for name in aux
                        for height in heights
                    ],
                )

    def test_cpu_profile_fails_before_loading_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coreml.json"
            path.write_text(
                json.dumps({"schema": 3, "base": "detection-candidate-night-v2.json"})
            )
            with self.assertRaisesRegex(ValueError, "MPS"):
                load_detector(path, device="cpu")

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.1)
    def test_interrupted_cleanup_before_shape_fallback(self, _lighting):
        name = self.det.day_models[0]
        original = Mock(return_value=["fresh"])
        dispatch = self.det._dispatch(name, original)
        self.det._component.return_value = ["old"]
        self.det.engine.detect.side_effect = lambda frame, **_: dispatch(
            frame, conf=0.001
        )
        with (
            patch("roadeye.detection.coreml.wait", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.det.detect(self.frame)
        other = self.frame[:, :4]
        self.assertEqual(self.det.detect(other), ["fresh"])
        original.assert_called_once_with(other, conf=0.001)
        self.assertFalse(self.det.pending)

    def test_close_releases_fallback_engine_and_is_idempotent(self):
        self.det.close()
        self.det.close()
        self.assertFalse(self.det.components)
        self.assertIsNone(self.det.engine)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.det.detect(self.frame)

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.1)
    def test_two_callers_consume_only_their_frame(self, _lighting):
        from threading import Event

        first_in_fusion, second_attempted, release_first = Event(), Event(), Event()
        lock = self.det.lock

        class ObservedLock:
            def __enter__(self):
                if first_in_fusion.is_set():
                    second_attempted.set()
                lock.acquire()

            def __exit__(self, *_):
                lock.release()

        self.det.lock = ObservedLock()
        self.det._component.side_effect = lambda name, tensor, shape: tensor[
            0, 0, 0, 0
        ].item()
        dispatch = self.det._dispatch(
            self.det.day_models[0], Mock(side_effect=AssertionError)
        )

        def fuse(frame, **_):
            if frame is self.frame:
                first_in_fusion.set()
                if not release_first.wait(timeout=5):
                    raise AssertionError("second caller did not reach the lock")
            return dispatch(frame, conf=0.001)

        self.det.engine.detect.side_effect = fuse
        other = np.full_like(self.frame, 255)
        with ThreadPoolExecutor(max_workers=2) as callers:
            first = callers.submit(self.det.detect, self.frame)
            try:
                self.assertTrue(first_in_fusion.wait(timeout=5))
                second = callers.submit(self.det.detect, other)
                self.assertTrue(second_attempted.wait(timeout=5))
            finally:
                release_first.set()
            self.assertEqual((first.result(), second.result()), (0.0, 1.0))
        self.assertFalse(self.det.pending)

    @patch("roadeye.detection.coreml.frame_probability", return_value=0.1)
    def test_interrupted_close_blocks_both_routes_and_can_resume(self, _lighting):
        pool = self.det.pool
        pool.shutdown(wait=True)
        with patch.object(
            pool, "shutdown", side_effect=[KeyboardInterrupt, None]
        ) as shutdown:
            with self.assertRaises(KeyboardInterrupt):
                self.det.close()
            for frame in (self.frame, self.frame[:, :4]):
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    self.det.detect(frame)
            self.det.engine.detect.assert_not_called()
            self.det.close()
            self.det.close()
            self.assertEqual(shutdown.call_count, 2)
        self.assertIsNone(self.det.engine)
