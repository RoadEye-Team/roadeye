import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from roadeye.app.judge import JudgeConfig, judge_in_path
from roadeye.app.lane_path import LanePath
from roadeye.app.pipeline import FrameProcessor
from roadeye.app.render import LANE_CHANGE_LINE, PATH_FILL, render_frame
from roadeye.app.risk_stub import NoRisk
from roadeye.lane.config import LaneConfig
from roadeye.lane.smoothing import smooth_path_outline

CONFIG = LaneConfig(weights=Path("unused.onnx"), temporal_path=True, margin_ratio=0.1)


class StabilizedLaneTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.lane_model = self.enterContext(patch("roadeye.lane.estimator.LaneDetector"))
        with patch("roadeye.lane.config.load_config", return_value=CONFIG):
            self.path = LanePath(Path("unused.toml"))

    def test_render_and_judge_share_the_smoothed_polygon_during_lane_change(self):
        shifts = [0] * 8 + list(range(6, 114, 6)) + [108] * 70
        self.lane_model.return_value.detect.side_effect = [
            [
                [[x + shift + y * y * 0.00012, y] for y in range(190, 360, 10)]
                for x in (80, 230, 380, 530)
                if x + shift < 638
            ]
            for shift in shifts
        ]
        detections = [
            {
                "class_name": "vehicle",
                "confidence": 0.9,
                "bbox_xyxy": [x - 9, 270, x + 9, 300],
            }
            for x in (280, 470)
        ]
        processor = FrameProcessor(
            Mock(detect=Mock(return_value=detections)), self.path, JudgeConfig(), NoRisk()
        )
        with (
            patch(
                "roadeye.lane.estimator.smooth_path_outline", wraps=smooth_path_outline
            ) as smooth,
            patch("roadeye.app.pipeline.judge_in_path", wraps=judge_in_path) as judge,
        ):
            rows = []
            for i in range(len(shifts)):
                smooth.reset_mock()
                judge.reset_mock()
                row = processor.process(
                    {"video_id": "lane-change", "frame_index": i, "timestamp_ms": 33 * i},
                    self.frame,
                )
                polygon = row["path"]["path_polygon"]
                if polygon is not None:
                    smooth.assert_called_once()
                    before, shape = smooth.call_args.args
                    self.assertEqual(polygon, smooth_path_outline(before, shape))
                    for call in judge.call_args_list:
                        self.assertIs(call.args[1], polygon)
                rows.append(row)

        self.assertEqual(self.lane_model.return_value.detect.call_count, len(shifts))
        moving = [row for row in rows if row["path"].get("path_transition")]
        self.assertGreater(len(moving), 3)
        start, middle = moving[0], moving[len(moving) // 2]
        self.assertEqual(start["path"]["path_transition"]["direction"], "left")
        self.assertEqual([d["in_path"] for d in start["detections"]], [False, True])
        self.assertEqual([d["in_path"] for d in middle["detections"]], [True, False])
        self.assertNotEqual(
            middle["path"]["path_polygon"], rows[-1]["path"]["path_polygon"]
        )

        with (
            patch("roadeye.app.render.cv2.fillPoly", wraps=cv2.fillPoly) as fill,
            patch("roadeye.app.render._label") as label,
        ):
            drawn = render_frame(self.frame, middle)
        _, points, color = fill.call_args.args
        self.assertEqual(color, PATH_FILL)
        np.testing.assert_array_equal(
            points[0], np.rint(middle["path"]["path_polygon"]).astype(np.int32)
        )
        self.assertTrue(np.any(np.all(drawn == LANE_CHANGE_LINE, axis=2)))
        self.assertIn(
            "LANE CHANGE LEFT IN PROGRESS", [call.args[1] for call in label.call_args_list]
        )

        event_row = next(
            i for i, row in enumerate(rows) if "event" in row["path"]["lane_change"]
        )
        change = rows[event_row + 1]["path"]["lane_change"]
        self.assertEqual(change["recent_event"], rows[event_row]["path"]["lane_change"]["event"])
        with patch("roadeye.app.render._label") as label:
            render_frame(self.frame, rows[event_row + 1])
        self.assertIn(
            "LANE CHANGE LEFT CONFIRMED", [call.args[1] for call in label.call_args_list]
        )
        self.assertNotIn("recent_event", rows[-1]["path"]["lane_change"])
        self.path.reset()
        self.lane_model.return_value.detect.side_effect = None
        self.lane_model.return_value.detect.return_value = []
        self.assertIsNone(self.path.estimate(self.frame, 0, 0)["path_polygon"])

    def test_paint_supplies_a_missing_boundary_then_expires(self):
        lanes = [[[x, y] for y in range(190, 360, 10)] for x in (230, 380)]
        for x in (230, 380):
            for y in range(185, 355, 31):
                cv2.rectangle(self.frame, (x - 2, y), (x + 2, y + 16), (240, 240, 240), -1)
        self.lane_model.return_value.detect.side_effect = [lanes] * 6 + [lanes[:1]] * 41
        rows = [self.path.estimate(self.frame, i, i * 33) for i in range(47)]
        self.assertEqual(rows[10]["observation"], "observed")
        self.assertEqual(len(rows[10]["lanes"]), 2)
        self.assertEqual(rows[41]["observation"], "held")
        self.assertEqual(rows[45]["status"], "unavailable")
