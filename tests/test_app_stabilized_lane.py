import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from roadeye.app.judge import JudgeConfig, judge_in_path
from roadeye.app.lane_path import LanePath
from roadeye.app.path_stub import FallbackPath, StaticPath
from roadeye.app.pipeline import FrameProcessor
from roadeye.app.render import LANE_CHANGE_LINE, PATH_FILL, render_frame
from roadeye.app.risk_stub import NoRisk
from roadeye.lane.config import LaneConfig
from roadeye.lane.continuity import ContinuousCorridor
from roadeye.lane.optical import Boundary
from roadeye.lane.smoothing import smooth_path_outline
from roadeye.lane.stabilization import SWITCH_FRAMES, CorridorStabilizer

CONFIG = LaneConfig(weights=Path("unused.onnx"), temporal_path=True, margin_ratio=0.1)
SHAPE = (360, 640)


def line(x):
    return [[x, y] for y in range(190, 360, 10)]


def boundary(x, stamp, *, painted=False, flow_hits=0):
    curve = np.asarray(line(x), dtype=np.float64)
    if painted:
        return Boundary(x, curve, stamp - 100, stamp, "paint", 24, flow_hits)
    return Boundary(x, curve, stamp, stamp)


class StabilizedLaneTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        self.lane_model = self.enterContext(patch("roadeye.lane.estimator.LaneDetector"))
        with patch("roadeye.lane.config.load_config", return_value=CONFIG):
            self.path = LanePath(Path("unused.toml"))

    def test_sparse_frames_keep_the_model_path_for_vehicle_classification(self):
        lanes = [line(230), line(380)]
        stamps = [0, 33, 66, 99, 132, 165, 415, 666, 966, 1266, 1566, 2000]
        self.lane_model.return_value.detect.side_effect = [lanes] * 11 + [[]]
        detections = [
            {
                "class_name": "vehicle",
                "confidence": 0.9,
                "bbox_xyxy": [x - 9, 270, x + 9, 300],
            }
            for x in (120, 320)
        ]
        fallback = StaticPath([(0.05, 0.55), (0.25, 0.55), (0.25, 1), (0.05, 1)])
        processor = FrameProcessor(
            Mock(detect=Mock(return_value=detections)),
            FallbackPath(self.path, fallback),
            JudgeConfig(),
            NoRisk(),
        )
        rows = [
            processor.process(
                {"video_id": "sparse", "frame_index": i, "timestamp_ms": stamp}, self.frame
            )
            for i, stamp in enumerate(stamps)
        ]
        # The 250 ms frame and the repeated 251–300 ms gaps all have model paths.
        for row in rows[6:-1]:
            with self.subTest(stamp=row["timestamp_ms"]):
                self.assertEqual(row["path"]["status"], "ok")
                self.assertIsNotNone(row["path"]["path_polygon"])
                self.assertIsNone(row["path"]["fallback_polygon"])
                self.assertNotIn("path_transition", row["path"])
                judged = [obj["in_path"] for obj in row["detections"]]
                self.assertEqual(judged, [False, True])
        self.assertEqual(rows[-1]["path"]["status"], "unavailable")
        self.assertIsNotNone(rows[-1]["path"]["fallback_polygon"])
        self.assertEqual([obj["in_path"] for obj in rows[-1]["detections"]], [True, False])

    def test_ten_fps_preserves_the_path_as_soon_as_the_model_has_one(self):
        self.lane_model.return_value.detect.return_value = [line(230), line(380)]
        self.path.estimate(self.frame, 0, 0)
        for index in range(1, 7):
            with self.subTest(stamp=index * 100):
                result = self.path.estimate(self.frame, index, index * 100)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["observation"], "observed")
                self.assertIsNotNone(result["ego_lane"])
                self.assertIsNotNone(result["path_polygon"])

    def test_unavailable_path_preserves_the_model_failure_reason(self):
        cases = (([], "no_lane_detected"), ([line(230)], "no_valid_boundary_pair"))
        for lanes, reason in cases:
            with self.subTest(reason=reason):
                self.path.reset()
                self.lane_model.return_value.detect.return_value = lanes
                self.path.estimate(self.frame, 0, 0)
                result = self.path.estimate(self.frame, 1, 33)
                self.assertEqual(result["status"], "unavailable")
                self.assertEqual(result["reason"], reason)

    def test_returned_ego_lane_is_independent_of_the_next_frame(self):
        def estimate_next(edit=None):
            self.path.reset()
            self.lane_model.return_value.detect.return_value = [line(230), line(380)]
            for i in range(6):
                previous = self.path.estimate(self.frame, i, i * 33)
            self.assertEqual(previous["status"], "ok")
            if edit is not None:
                edit(previous["ego_lane"]["left"])
            return self.path.estimate(self.frame, 6, 198)

        def edit_point(left):
            left[0][0] = -999

        expected = estimate_next()
        self.assertEqual(estimate_next(list.clear), expected)
        self.assertEqual(estimate_next(edit_point), expected)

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
        self.assertIsNone(rows[10]["reason"])
        self.assertEqual(len(rows[10]["lanes"]), 2)
        self.assertEqual(rows[41]["observation"], "held")
        self.assertEqual(rows[45]["status"], "unavailable")


class CorridorEvidenceTests(unittest.TestCase):
    def test_continuous_candidates_accumulate_at_ten_fps(self):
        unavailable = {"ego_lane": None, "observation": "unavailable"}
        observed = {
            "ego_lane": {"left": line(230), "right": line(380)},
            "observation": "observed",
        }
        for adoption_ms in (100, 300):
            with self.subTest(adoption_ms=adoption_ms):
                corridor = ContinuousCorridor(CONFIG)
                baseline = observed if adoption_ms == 100 else unavailable
                measurements = [line(230), line(380)] if baseline is observed else []
                for stamp in (0, 100, 200, 300):
                    tracks = [boundary(230, stamp), boundary(380, stamp)]
                    row = corridor.update_with_evidence(
                        tracks, baseline, SHAPE, stamp, measurements=measurements,
                        assisted=unavailable, assisted_mode="unavailable",
                    )
                    expected = "observed" if stamp >= adoption_ms else "unavailable"
                    self.assertEqual(row.observation, expected)

    def test_candidate_gap_expires_before_counting_the_returning_observation(self):
        for returning, expected_count in ((141, 4), (142, 1), (165, 1)):
            with self.subTest(gap=returning - 66):
                corridor = ContinuousCorridor(CONFIG)
                for stamp in (0, 33, 66, 99, 132, returning):
                    target = None
                    if stamp not in (99, 132):
                        target = (boundary(230, stamp), boundary(380, stamp))
                    ready = corridor._pending_ready(target, SHAPE, stamp, SWITCH_FRAMES)
                self.assertEqual(corridor.pending.frames, expected_count)
                self.assertEqual(ready, expected_count == 4)

    def test_only_eligible_paint_blocks_a_model_pair_with_an_inner_boundary(self):
        for flow_hits in (0, 12):
            with self.subTest(flow_hits=flow_hits):
                corridor = CorridorStabilizer(CONFIG)
                for stamp in (0, 33, 66, 99):
                    tracks = [
                        boundary(120, stamp),
                        boundary(270, stamp, painted=True, flow_hits=flow_hits),
                        boundary(420, stamp),
                    ]
                    row = corridor.update(tracks, SHAPE, stamp)
                if flow_hits:
                    self.assertIsNone(row.lane)
                else:
                    self.assertEqual(tuple(t.identity for t in corridor.pair), (120, 420))

    def test_switch_waits_for_both_model_edges(self):
        cases = (("right", (120, 270, 420)), ("left", (520, 370, 220)))
        for direction, positions in cases:
            with self.subTest(direction=direction):
                old_outer, shared, new_outer = positions
                corridor = CorridorStabilizer(CONFIG)
                corridor.pair = tuple(boundary(x, 0) for x in sorted((old_outer, shared)))
                for stamp in (33, 66, 99, 132):
                    tracks = [
                        boundary(old_outer, stamp),
                        boundary(shared, stamp, painted=True, flow_hits=12),
                        boundary(new_outer, stamp),
                    ]
                    row = corridor.update(tracks, SHAPE, stamp)
                    self.assertIsNone(row.transition)
                    self.assertEqual({t.identity for t in corridor.pair}, {old_outer, shared})

                for stamp in (165, 198, 231, 264):
                    tracks = [boundary(x, stamp) for x in positions]
                    row = corridor.update(tracks, SHAPE, stamp)
                    if stamp < 264:
                        self.assertIsNone(row.transition)
                self.assertEqual(row.transition, {"direction": direction, "progress": 0.0})
                self.assertEqual({t.identity for t in corridor.pair}, {shared, new_outer})

    def test_sparse_mixed_pair_does_not_count_towards_new_model_pair(self):
        baseline = {"ego_lane": None, "observation": "unavailable"}
        assisted = {"ego_lane": {"left": line(230), "right": line(380)}}
        for previous in (None, (80, 230)):
            with self.subTest(previous=previous):
                corridor = ContinuousCorridor(CONFIG)
                if previous is not None:
                    corridor.pair = tuple(boundary(x, 0) for x in previous)

                for i in range(8):
                    stamp = 1200 + 33 * i
                    tracks = [boundary(230, stamp), boundary(380, stamp, painted=i < 4)]
                    row = corridor.update_with_evidence(
                        tracks, baseline, SHAPE, stamp, measurements=[], assisted=assisted,
                        assisted_mode="observed",
                    )
                    if i < 7:
                        ids = tuple(t.identity for t in corridor.pair) if corridor.pair else None
                        self.assertEqual(ids, previous)
                        self.assertEqual(row.observation, "unavailable")

                self.assertEqual(row.observation, "observed")
                self.assertEqual(tuple(t.identity for t in corridor.pair), (230, 380))
                self.assertEqual([t.source for t in corridor.pair], ["model", "model"])

    def test_verified_same_corridor_recovery_follows_current_paint_without_lk(self):
        corridor = ContinuousCorridor(CONFIG)
        corridor.pair = (boundary(230, 0), boundary(380, 0))
        baseline = {"ego_lane": None, "observation": "unavailable"}
        assisted = {"ego_lane": {"left": line(230), "right": line(380)}}
        for stamp in (1200, 1233, 1266):
            current = [boundary(230, stamp), boundary(380, stamp, painted=True)]
            recovered = corridor.update_with_evidence(
                current, baseline, SHAPE, stamp, measurements=[], assisted=assisted,
                assisted_mode="observed",
            )
        self.assertEqual(recovered.observation, "observed")
        self.assertEqual(recovered.observation_age_ms, 0)
        self.assertEqual(corridor.pair[1].source, "paint")
        self.assertIsNone(recovered.transition)
        held = corridor.update([boundary(230, 1299)], SHAPE, 1299)
        self.assertEqual(held.observation, "held")
        self.assertEqual(held.observation_age_ms, 33)
