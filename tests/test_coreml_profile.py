import json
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

            def fuse(frame, **kwargs):
                first = read_base(frame, conf=0.001)
                self.assertIs(first, read_base(frame, conf=0.001))
                return read_aux(frame) if probability >= 0.10 else first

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
        self.det.pads[16] = lambda *, image: image
        self.det.detect(self.frame, conf=0.2)
        self.det.recall.detect.assert_called_once_with(self.frame, conf=0.2)
        self.det._component.assert_not_called()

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
