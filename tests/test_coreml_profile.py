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

    def test_cpu_profile_fails_before_loading_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coreml.json"
            path.write_text(
                json.dumps({"schema": 3, "base": "detection-candidate-night-v2.json"})
            )
            with self.assertRaisesRegex(ValueError, "MPS"):
                load_detector(path, device="cpu")
