import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from roadeye.lane.config import LaneConfig, load_config
from roadeye.lane.coreml import CoreMLLaneError, CoreMLLaneModel
from roadeye.lane.detector import OUTPUT_SHAPES, LaneDetector, _decode, _preprocess
from roadeye.lane.geometry import build_path_polygon, select_ego_lane
from roadeye.lane.onnx_coreml import OnnxCoreMLError


class LaneInferenceTest(unittest.TestCase):
    def setUp(self):
        self.config = LaneConfig(weights=Path("unused.onnx"))
        self.frame_shape = (720, 1280)

    def test_ego_x_ratio_must_be_inside_the_frame(self):
        for ratio in (0.0, 1.0, True):
            with self.subTest(ratio=ratio):
                with self.assertRaisesRegex(ValueError, "ego_x_ratio"):
                    LaneConfig(weights=Path("unused.onnx"), ego_x_ratio=ratio)
        self.assertEqual(self.config.ego_x_ratio, 0.5)

    def test_preprocess_rgb_without_mutating_frame(self):
        frame = np.full((3, 4, 3), [0, 0, 255], dtype=np.uint8)
        before = frame.copy()
        transformed = _preprocess(frame)
        self.assertEqual(transformed.shape, (1, 3, 320, 1600))
        self.assertEqual(transformed.dtype, np.float32)
        np.testing.assert_allclose(
            transformed[0, :, 0, 0],
            [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        )
        np.testing.assert_array_equal(frame, before)

    def test_decode_uses_original_coordinates_for_both_anchor_types(self):
        loc_row, loc_col, exist_row, exist_col = [
            np.zeros(shape, dtype=np.float32) for shape in OUTPUT_SHAPES.values()
        ]
        outputs = [loc_row, loc_col, exist_row, exist_col]
        self.assertEqual(_decode(outputs, 720, 1280), [])
        loc_row[0, 50, :, 1] = 30
        exist_row[0, 1, :, 1] = 1
        loc_col[0, 75, :, 3] = 30
        exist_col[0, 1, :, 3] = 1
        inner, outer = _decode(outputs, 720, 1280)
        np.testing.assert_allclose(inner[0], [50.5 / 199 * 1280, 0.42 * 720])
        np.testing.assert_allclose(inner[-1], [50.5 / 199 * 1280, 720])
        np.testing.assert_allclose(outer[-1], [1280, 75.5 / 99 * 720])

    def test_weak_anchors_are_separate_from_the_normal_detections(self):
        outputs = [np.zeros(shape, dtype=np.float32) for shape in OUTPUT_SHAPES.values()]
        _, _, row_existence, col_existence = outputs
        row_existence[0, 1, :36, 1] = 1
        row_existence[0, 1, :37, 2] = 1
        col_existence[0, 1, :14, 0] = 1
        col_existence[0, 1, :20, 3] = 1

        weak = []
        strong = _decode(outputs, 720, 1280, weak_candidates=weak)

        self.assertEqual(strong, _decode(outputs, 720, 1280))
        self.assertEqual([len(curve) for curve in strong], [37])
        self.assertEqual([len(curve) for curve in weak], [36, 20])

    def test_path_selects_near_boundaries_and_adds_half_width_each_side(self):
        left = [[560, 400], [420, 700]]
        right = [[720, 400], [860, 700]]
        outer = [[480, 400], [250, 700]]
        selected = select_ego_lane([outer, right, left], self.frame_shape, self.config)
        self.assertEqual(selected, {"left": left, "right": right})
        self.assertEqual(
            build_path_polygon(selected, self.frame_shape, self.config),
            [[480, 400], [200, 700], [1080, 700], [800, 400]],
        )

    def test_path_rejects_missing_crossing_and_short_boundaries(self):
        left = [[560, 400], [420, 700]]
        for lanes in (
            [left],
            [left, [[500, 400], [860, 700]]],
            [left, [[720, 610], [860, 700]]],
        ):
            with self.subTest(lanes=lanes):
                self.assertIsNone(select_ego_lane(lanes, self.frame_shape, self.config))

    def test_polygon_clips_at_frame_boundary_without_changing_unclipped_edge(self):
        ego_lane = {"left": [[50, 400], [10, 700]], "right": [[130, 400], [210, 700]]}
        np.testing.assert_allclose(
            build_path_polygon(ego_lane, self.frame_shape, self.config),
            [[10, 400], [0, 430], [0, 700], [310, 700], [170, 400]],
            atol=1e-12,
        )


class LaneBackendTest(unittest.TestCase):
    def setUp(self):
        self.weights = Path("test.onnx")
        self.compiled = Path("test.mlmodelc")
        self.frame = np.zeros((20, 30, 3), dtype=np.uint8)
        self.outputs = [np.zeros(shape, dtype=np.float32) for shape in OUTPUT_SHAPES.values()]
        self.native = self.enterContext(patch("roadeye.lane.detector.CoreMLLaneModel"))
        self.native.return_value.predict.return_value = self.outputs
        self.onnx_coreml = self.enterContext(patch("roadeye.lane.detector.OnnxCoreMLWorker"))
        self.onnx_coreml.side_effect = OnnxCoreMLError("provider unavailable")
        self.onnx_coreml.return_value.predict.return_value = self.outputs
        self.session = Mock()
        self.session.run.return_value = self.outputs

        def load_onnx(detector):
            detector._input_name = "images"
            detector._session = self.session

        self.load_onnx = self.enterContext(
            patch.object(LaneDetector, "_load_onnx", autospec=True, side_effect=load_onnx)
        )

    def test_auto_uses_compiled_and_accepts_no_lanes(self):
        detector = LaneDetector(self.weights, coreml_weights=self.compiled)
        self.assertEqual(detector.detect(self.frame), [])
        self.native.assert_called_once()
        self.native.return_value.predict.assert_called_once()
        self.onnx_coreml.assert_not_called()
        self.load_onnx.assert_not_called()

    def test_auto_falls_back_on_load_error(self):
        self.native.side_effect = CoreMLLaneError("missing compiled model")
        with self.assertLogs("roadeye.lane.detector", level="WARNING"):
            detector = LaneDetector(self.weights, coreml_weights=self.compiled)
        self.assertEqual(detector.detect(self.frame), [])
        self.load_onnx.assert_called_once_with(detector)
        self.session.run.assert_called_once()
        self.onnx_coreml.assert_called_once_with(self.weights, OUTPUT_SHAPES)
        self.assertEqual(detector._onnx_device, "cpu")

    def test_inaccessible_compiled_directory_falls_back(self):
        self.native.side_effect = CoreMLLaneModel
        with (
            patch("roadeye.lane.coreml.sys.platform", "darwin"),
            patch("roadeye.lane.coreml.platform.machine", return_value="arm64"),
            patch.object(Path, "is_dir", side_effect=PermissionError("denied")),
            self.assertLogs("roadeye.lane.detector", level="WARNING") as logs,
        ):
            detector = LaneDetector(self.weights, coreml_weights=self.compiled)
        self.assertIn("denied", logs.output[0])
        self.load_onnx.assert_called_once_with(detector)

    def test_auto_retries_same_tensor_on_prediction_error_and_stays_on_onnx(self):
        self.native.return_value.predict.side_effect = CoreMLLaneError("inference failed")
        detector = LaneDetector(self.weights, coreml_weights=self.compiled)
        with self.assertLogs("roadeye.lane.detector", level="WARNING"):
            self.assertEqual(detector.detect(self.frame), [])
        native_input = self.native.return_value.predict.call_args.args[0]
        onnx_input = self.session.run.call_args.args[1]["images"]
        self.assertIs(native_input, onnx_input)
        self.assertEqual(detector.detect(self.frame), [])
        self.native.return_value.predict.assert_called_once()
        self.load_onnx.assert_called_once_with(detector)
        self.assertEqual(self.session.run.call_count, 2)
        self.assertEqual(detector._onnx_device, "cpu")

    def test_auto_uses_onnx_coreml_after_native_failure(self):
        self.native.return_value.predict.side_effect = CoreMLLaneError("native failed")
        self.onnx_coreml.side_effect = None
        detector = LaneDetector(self.weights, coreml_weights=self.compiled)
        with self.assertLogs("roadeye.lane.detector", level="WARNING"):
            self.assertEqual(detector.detect(self.frame), [])
        worker = self.onnx_coreml.return_value
        self.assertIs(self.native.return_value.predict.call_args.args[0],
                      worker.predict.call_args.args[0])
        self.assertEqual(detector.detect(self.frame), [])
        self.onnx_coreml.assert_called_once_with(self.weights, OUTPUT_SHAPES)
        self.assertEqual(worker.predict.call_count, 2)
        self.load_onnx.assert_not_called()

    def test_auto_retries_worker_failure_on_cpu_and_keeps_using_cpu(self):
        self.native.side_effect = CoreMLLaneError("native unavailable")
        self.onnx_coreml.side_effect = None
        worker = self.onnx_coreml.return_value
        worker.predict.side_effect = BrokenPipeError("worker exited")
        with self.assertLogs("roadeye.lane.detector", level="WARNING"):
            detector = LaneDetector(self.weights, coreml_weights=self.compiled)
            self.assertEqual(detector.detect(self.frame), [])
        self.assertIs(worker.predict.call_args.args[0], self.session.run.call_args.args[1]["images"])
        self.assertEqual(detector.detect(self.frame), [])
        worker.close.assert_called_once()
        worker.predict.assert_called_once()
        self.onnx_coreml.assert_called_once_with(self.weights, OUTPUT_SHAPES)
        self.load_onnx.assert_called_once_with(detector)
        self.assertEqual(self.session.run.call_count, 2)

    def test_failed_onnx_initialization_is_not_retried_per_frame(self):
        self.native.return_value.predict.side_effect = CoreMLLaneError("inference failed")
        self.load_onnx.side_effect = ValueError("corrupt ONNX")
        detector = LaneDetector(self.weights, coreml_weights=self.compiled)
        with self.assertLogs("roadeye.lane.detector", level="WARNING"):
            with self.assertRaisesRegex(RuntimeError, "corrupt ONNX"):
                detector.detect(self.frame)
        with self.assertRaisesRegex(RuntimeError, "corrupt ONNX"):
            detector.detect(self.frame)
        self.load_onnx.assert_called_once_with(detector)
        self.session.run.assert_not_called()

    def test_auto_retries_invalid_native_output(self):
        invalid = [self.outputs[0].copy(), *self.outputs[1:]]
        invalid[0][0, 0, 0, 0] = np.nan
        self.native.return_value.predict.return_value = invalid
        # The ONNX result has a weak lane but no strong lanes.
        self.outputs[2][0, 1, :36, 1] = 1
        detector = LaneDetector(self.weights, coreml_weights=self.compiled)
        weak = []
        with self.assertLogs("roadeye.lane.detector", level="WARNING"):
            self.assertEqual(detector.detect(self.frame, weak_candidates=weak), [])
        self.assertEqual([len(points) for points in weak], [36])
        self.session.run.assert_called_once()

    def test_explicit_onnx_devices_bypass_compiled(self):
        for device in ("cpu", "coreml"):
            with self.subTest(device=device):
                detector = LaneDetector(
                    self.weights, coreml_weights=self.compiled, device=device
                )
                self.assertEqual(detector.detect(self.frame), [])
                self.assertEqual(detector._onnx_device, device)
        self.native.assert_not_called()
        self.onnx_coreml.assert_not_called()

    def test_config_resolves_optional_compiled_model_relative_to_toml(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lane.toml"
            path.write_text('weights = "lane.onnx"\n', encoding="utf-8")
            self.assertIsNone(load_config(path).coreml_weights)
            path.write_text(
                'weights = "lane.onnx"\ncoreml_weights = "lane.mlmodelc"\n',
                encoding="utf-8",
            )
            config = load_config(path)
            self.assertEqual(config.weights, path.parent / "lane.onnx")
            self.assertEqual(config.coreml_weights, path.parent / "lane.mlmodelc")
