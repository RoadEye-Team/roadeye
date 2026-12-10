import unittest
from pathlib import Path

import numpy as np

from roadeye.lane.config import LaneConfig
from roadeye.lane.detector import OUTPUT_SHAPES, _decode, _preprocess
from roadeye.lane.geometry import build_path_polygon, select_ego_lane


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
