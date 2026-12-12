import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from roadeye.detection.contract import Detection
from roadeye.app.path_stub import FallbackPath, StaticPath
from roadeye.app.pipeline import _polygon
from roadeye.lane.change_recovery import _GapRecovery
from roadeye.lane.config import LaneConfig
from roadeye.lane.contract import Direction, PathResult
from roadeye.lane.estimator import PathEstimator, VideoPathEstimator
from roadeye.lane.example import associate_detections, render_path
from roadeye.lane.geometry import build_lane_change_polygon, select_target_lane
from roadeye.lane.optical import Boundary
from roadeye.lane.smoothing import smooth_path_outline
from roadeye.lane.temporal import TemporalLaneTracker
from roadeye.lane.tracker import LaneChangeDecision, LaneChangeTracker

SHAPE = (720, 1280)
CONFIG = LaneConfig(weights=Path("unused.onnx"))


def boundary(x, top=400):
    return [[x, top], [x, 720]]


def lanes_at(shift, *, reverse=False):
    lanes = [
        boundary(x)
        for start in (190, 490, 790, 1090)
        if 0 <= (x := start + shift) <= 1280
    ]
    return lanes[::-1] if reverse else lanes


class LaneChangeTest(unittest.TestCase):
    def test_optical_shared_edge_requires_model_pair_to_confirm(self):
        recovery = _GapRecovery(CONFIG)
        decision = LaneChangeDecision("unknown", None)
        for index, shift in enumerate((0, 30, 60, 90, 120, 145)):
            recovery.update(lanes_at(shift), [], SHAPE, index * 33, decision)
        outer_left, shared, old_outer = lanes_at(170)[:3]

        for stamp in range(198, 727, 33):
            paint = Boundary(
                1, np.array(shared), 165, stamp, "paint", paint_hits=24, flow_hits=12
            )
            result = recovery.update(
                [outer_left, old_outer], [], SHAPE, stamp, decision, optical=[paint]
            )
            self.assertIsNone(result)

        events = [
            result.decision.event
            for stamp in range(759, 1288, 33)
            if (result := recovery.update(
                [outer_left, shared, old_outer], [], SHAPE, stamp, decision
            )) is not None
        ]
        self.assertEqual(events, [
            {"direction": "left", "transition_ms": 198, "confirmed_ms": 1287},
        ])

    def test_temporal_path_acquires_at_supported_frame_intervals(self):
        lanes = [[[x, y] for y in range(400, 721, 20)] for x in (490, 790)]
        for interval in (33, 100, 200, 201):
            with self.subTest(interval=interval):
                tracker = TemporalLaneTracker(CONFIG)
                self.assertEqual(tracker.update(lanes, SHAPE, 0).mode, "unavailable")
                result = tracker.update(lanes, SHAPE, interval)
                if interval <= 200:
                    self.assertEqual(result.mode, "observed")
                    self.assertIsNotNone(result.path["path_polygon"])
                else:
                    self.assertEqual(result.mode, "unavailable")

    def test_recovery_settles_using_only_consecutive_target_observations(self):
        scenarios = (
            ("30 fps", [(i * 33, True) for i in range(17)], 528),
            ("15 fps", [(i * 67, True) for i in range(9)], 536),
            ("long gap", [(0, True), (180, True)] +
             [(361 + i * 33, True) for i in range(17)], 889),
            ("short gap", [(0, True), (33, True), (50, False)] +
             [(67 + i * 33, True) for i in range(16)], 562),
            ("alternating gaps", [(i * 17, i % 2 == 0) for i in range(34)], None),
        )
        for name, frames, expected in scenarios:
            with self.subTest(scenario=name):
                recovery = _GapRecovery(CONFIG)
                decision = LaneChangeDecision("unknown", None)
                for index, shift in enumerate((0, 30, 60, 90, 120, 145)):
                    recovery.update(lanes_at(shift), [], SHAPE, index * 33, decision)
                confirmations = []
                for elapsed, observed in frames:
                    stamp = 198 + elapsed
                    lanes = lanes_at(170) if observed else []
                    result = recovery.update(lanes, [], SHAPE, stamp, decision)
                    if result is not None:
                        confirmations.append(result.decision.event)
                self.assertEqual(confirmations, [] if expected is None else [{
                    "direction": "left", "transition_ms": 198, "confirmed_ms": 198 + expected,
                }])

    def test_predicted_boundaries_do_not_advance_settling(self):
        for direction, sign in (("left", 1), ("right", -1)):
            with self.subTest(direction=direction):
                tracker = LaneChangeTracker(replace(CONFIG, temporal_path=True))
                events = []
                for index in range(23):
                    lanes = lanes_at(sign * min(220, index * 20))
                    measured = () if 11 <= index < 16 else tuple(lanes)
                    result = tracker.update(
                        lanes, SHAPE, frame_index=index,
                        timestamp_ms=index * 100, measured=measured,
                    )
                    if result.event:
                        events.append(result.event)
                self.assertEqual(events, [{
                    "direction": direction, "transition_ms": 1600, "confirmed_ms": 2100,
                }])

    def test_app_judges_with_held_polygon_until_400_ms(self):
        lanes = [[[x, y] for y in range(400, 721, 20)] for x in (490, 790)]
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        with patch("roadeye.lane.estimator.LaneDetector") as detector:
            detector.return_value.detect.side_effect = [lanes, lanes, [], lanes[:1]]
            estimator = VideoPathEstimator(
                replace(CONFIG, temporal_path=True), track_lane_changes=False
            )
            # The app's PathProvider takes frame identity positionally.
            def estimate(frame, index, stamp):
                return estimator.update(frame, frame_index=index, timestamp_ms=stamp)

            provider = FallbackPath(
                SimpleNamespace(estimate=estimate),
                StaticPath([[0.4, 0.7], [0.6, 0.7], [0.7, 1], [0.3, 1]]),
            )
            provider.estimate(frame, 0, 0)
            fresh = provider.estimate(frame, 1, 33)
            held = provider.estimate(frame, 2, 432)
            expired = provider.estimate(frame, 3, 433)

        self.assertEqual(fresh["observation"], "observed")
        self.assertEqual((held["status"], held["observation_age_ms"]), ("ok", 399))
        self.assertEqual(held["observation"], "held")
        self.assertEqual(_polygon(held), fresh["path_polygon"])
        self.assertIsNone(held["fallback_polygon"])
        self.assertEqual((expired["status"], expired["observation_age_ms"]), ("unavailable", 400))
        self.assertEqual(_polygon(expired), expired["fallback_polygon"])

    def test_stateless_image_returns_fitted_curves_and_smoothed_outline(self):
        lanes = [[[x + (-1) ** i * 3, y] for i, y in enumerate(range(400, 721, 20))]
                 for x in (490, 790)]
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        with (
            patch("roadeye.lane.estimator.LaneDetector") as detector,
            patch("roadeye.lane.estimator.smooth_path_outline", wraps=smooth_path_outline) as outline,
        ):
            detector.return_value.detect.return_value = lanes
            result = PathEstimator(replace(CONFIG, temporal_path=True)).estimate_path(frame)
        outline.assert_called_once()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["lanes"][0]), 56)
        self.assertNotEqual(result["lanes"], lanes)

    def test_weak_change_candidate_cannot_refresh_path_and_clears_on_reset(self):
        left, right = [[[x, y] for y in range(400, 721, 20)] for x in (490, 790)]
        inputs = iter([([left, right], []), ([left, right], []), ([], [left]), ([], [left])])
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)

        def detect(frame, *, weak_candidates):
            normal, weak = next(inputs)
            weak_candidates.extend(weak)
            return normal

        with patch("roadeye.lane.estimator.LaneDetector") as detector:
            detector.return_value.detect.side_effect = detect
            estimator = VideoPathEstimator(replace(CONFIG, temporal_path=True))
            estimator.update(frame, frame_index=0, timestamp_ms=0)
            fresh = estimator.update(frame, frame_index=1, timestamp_ms=33)
            details = {}
            held = estimator.update(frame, frame_index=2, timestamp_ms=66, diagnostics=details)
            self.assertEqual(len(details["weak_lanes"]), 1)
            self.assertEqual((held["observation"], held["observation_age_ms"]), ("held", 33))
            self.assertEqual(held["path_polygon"], fresh["path_polygon"])
            details = {}
            restarted = estimator.update(frame, frame_index=0, timestamp_ms=0, diagnostics=details)
            self.assertEqual(restarted["observation"], "unavailable")
            self.assertEqual(details["weak_lanes"], [])
            self.assertEqual(detector.return_value.detect.call_count, 4)

    def test_settling_continues_with_only_the_target_boundaries(self):
        tracker = LaneChangeTracker(CONFIG)
        for index in range(16):
            shift = min(220, index * 20)
            observed = lanes_at(shift)
            if index >= 10:
                observed = observed[:2]
            result = tracker.update(
                observed, SHAPE, frame_index=index, timestamp_ms=index * 100
            )
            if index == 10:
                self.assertEqual(
                    (result.state, result.reason), ("settling", "missing_source_lane")
                )
        self.assertEqual(result.state, "keep")
        self.assertEqual(result.ego_lane["left"][0][0], 410)

    def test_stale_approach_does_not_expand_after_one_jump(self):
        tracker = LaneChangeTracker(CONFIG)
        shifts = [0, 20, 40, 60] + [60] * 18 + [79]
        results = [
            tracker.update(lanes_at(shift), SHAPE, frame_index=i, timestamp_ms=i * 100)
            for i, shift in enumerate(shifts)
        ]
        self.assertEqual(results[3].state, "approaching")
        self.assertTrue(all(result.state == "keep" for result in results[8:]))

    def test_detection_inclusion_and_missing_path(self):
        detections: list[Detection] = [
            {
                "class_id": 0,
                "class_name": "vehicle",
                "confidence": 0.9,
                "bbox_xyxy": box,
            }
            for box in (
                [490.0, 410.0, 510.0, 600.0],
                [800.0, 410.0, 820.0, 600.0],
                [390.0, 410.0, 410.0, 600.0],
            )
        ]
        path: PathResult = {
            "status": "ok",
            "reason": None,
            "lanes": [],
            "ego_lane": None,
            "path_polygon": [[400, 400], [400, 700], [750, 700], [750, 400]],
        }
        classified = associate_detections(detections, path)
        self.assertEqual([item["in_path"] for item in classified], [True, False, True])
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        overlay = render_path(frame, path, detections=classified)
        np.testing.assert_array_equal(overlay[410, 500], (65, 220, 90))
        np.testing.assert_array_equal(overlay[410, 810], (128, 128, 128))

        path.update(
            status="unavailable", reason="missing_source_lane", path_polygon=None
        )
        classified = associate_detections(detections, path)
        self.assertTrue(all(item["in_path"] is None for item in classified))
        overlay = render_path(frame, path, detections=classified)
        np.testing.assert_array_equal(overlay[410, 810], (65, 220, 90))
        self.assertFalse(frame.any())

    def test_change_margin_only_extends_the_target_side(self):
        left, right = boundary(480), boundary(800)
        source = {"left": left, "right": right}
        for direction, target, edges in (
            ("left", {"left": boundary(170), "right": left}, (15, 800)),
            ("right", {"left": right, "right": boundary(1100)}, (480, 1250)),
        ):
            with self.subTest(direction=direction):
                result, reason = build_lane_change_polygon(
                    source, target, direction, SHAPE, CONFIG
                )
                self.assertIsNone(reason)
                self.assertEqual(
                    (min(x for x, y in result), max(x for x, y in result)), edges
                )

        target = {"left": boundary(50), "right": left}
        clipped, _ = build_lane_change_polygon(source, target, "left", SHAPE, CONFIG)
        self.assertEqual(min(point[0] for point in clipped), 0)

    def test_rejects_short_or_crossing_target_boundaries(self):
        left, right = boundary(480), boundary(800)
        source = {"left": left, "right": right}
        for outer, reason in (
            (boundary(200, top=650), "insufficient_common_span"),
            ([[200, 400], [520, 720]], "invalid_path_polygon"),
        ):
            with self.subTest(reason=reason):
                target = {"left": outer, "right": left}
                self.assertEqual(
                    build_lane_change_polygon(source, target, "left", SHAPE, CONFIG),
                    (None, reason),
                )

    def test_overlapping_target_candidates_are_ambiguous(self):
        source = {"left": boundary(490), "right": boundary(790)}
        left_candidates = [boundary(190), boundary(200)]
        self.assertIsNone(
            select_target_lane(left_candidates, source, "left", SHAPE, CONFIG)
        )

    def test_short_adjacent_boundary_blocks_a_more_distant_target(self):
        source = {"left": boundary(490), "right": boundary(790)}
        for direction, near_x, far_x in (("left", 340, 190), ("right", 940, 1090)):
            with self.subTest(direction=direction):
                short_boundary = [[near_x, 400], [near_x, 600]]
                far_boundary = boundary(far_x)
                self.assertIsNotNone(
                    select_target_lane([far_boundary], source, direction, SHAPE, CONFIG)
                )
                self.assertIsNone(
                    select_target_lane(
                        [short_boundary, far_boundary], source, direction, SHAPE, CONFIG
                    )
                )
                target = select_target_lane(
                    [boundary(near_x), far_boundary], source, direction, SHAPE, CONFIG
                )
                self.assertEqual(target[direction], boundary(near_x))

    def test_late_target_detection_preserves_observed_crossing(self):
        for direction, sign in (("left", 1), ("right", -1)):
            with self.subTest(direction=direction):
                tracker = LaneChangeTracker(CONFIG)
                results = []
                for i, shift in enumerate((0, 90, 180, 180, 180, 180, 180, 180)):
                    lanes = lanes_at(sign * shift)
                    if i < 2:
                        lanes = lanes[1:3]
                    results.append(
                        tracker.update(lanes, SHAPE, frame_index=i, timestamp_ms=i * 100)
                    )
                self.assertEqual(results[2].state, "settling")
                self.assertEqual(results[2].direction, direction)
                self.assertEqual(results[-1].state, "keep")
                self.assertEqual(
                    results[-1].ego_lane["left"][0][0], 370 if sign > 0 else 610
                )

    def test_video_estimator_reacquires_after_boundary_match_failure(self):
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        with patch("roadeye.lane.estimator.LaneDetector") as detector:
            detector.return_value.detect.side_effect = [
                [boundary(490), boundary(790)],
                [boundary(610), boundary(910)],
                [boundary(610), boundary(910)],
            ]
            estimator = VideoPathEstimator(CONFIG)
            results = [
                estimator.update(frame, frame_index=i, timestamp_ms=i * 100)
                for i in range(3)
            ]
        self.assertEqual(results[1]["lane_change"]["state"], "unknown")
        self.assertIsNotNone(results[1]["path_polygon"])
        self.assertEqual(results[2]["lane_change"]["state"], "keep")
        self.assertEqual(results[2]["ego_lane"]["left"], boundary(610))

    def test_video_results_do_not_share_boundaries_with_the_tracker(self):
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        with patch("roadeye.lane.estimator.LaneDetector") as detector:
            detector.return_value.detect.side_effect = [lanes_at(0) for _ in range(3)]
            estimator = VideoPathEstimator(CONFIG)
            first = estimator.update(frame, frame_index=0, timestamp_ms=0)
            first["ego_lane"]["left"].clear()
            second = estimator.update(frame, frame_index=1, timestamp_ms=100)
            self.assertEqual(second["ego_lane"]["left"], boundary(490))
            second["lanes"][1].clear()
            third = estimator.update(frame, frame_index=2, timestamp_ms=200)
            self.assertEqual(third["lane_change"]["state"], "keep")
            self.assertEqual(third["ego_lane"]["left"], boundary(490))

    def test_video_estimator_locks_source_across_the_shared_boundary(self):
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        directions: tuple[tuple[Direction, int, int], ...] = (
            ("left", 1, 410),
            ("right", -1, 570),
        )
        for direction, sign, final_left in directions:
            with (
                self.subTest(direction=direction),
                patch("roadeye.lane.estimator.LaneDetector") as detector,
            ):
                instance = detector.return_value
                instance.detect.side_effect = [
                    lanes_at(sign * min(220, index * 20), reverse=bool(index % 2))
                    for index in range(19)
                ]
                estimator = VideoPathEstimator(CONFIG)
                results = [
                    estimator.update(frame, frame_index=i, timestamp_ms=i * 100)
                    for i in range(19)
                ]
                self.assertEqual(instance.detect.call_count, 19)
                self.assertEqual(results[0]["lane_change"]["state"], "keep")
                self.assertIn(
                    "changing", [entry["lane_change"]["state"] for entry in results]
                )
                crossed = results[9]
                self.assertEqual(
                    crossed["lane_change"],
                    {"state": "settling", "direction": direction, "source": "video"},
                )
                self.assertEqual(crossed["ego_lane"]["left"][0][0], 490 + sign * 180)
                self.assertIsNotNone(crossed["path_polygon"])
                self.assertEqual(results[-1]["lane_change"]["state"], "keep")
                self.assertEqual(results[-1]["ego_lane"]["left"][0][0], final_left)

    def test_brief_crossing_and_cancellation_do_not_adopt_target_lane(self):
        tracker = LaneChangeTracker(CONFIG)
        shifts = (0, 20, 40, 60, 80, 100, 120, 145, 155, 145, 115, 85, 55, 25, 0)
        results = [
            tracker.update(lanes_at(shift), SHAPE, frame_index=i, timestamp_ms=i * 100)
            for i, shift in enumerate(shifts)
        ]
        states = [result.state for result in results]
        self.assertIn("changing", states)
        self.assertNotIn("settling", states)
        self.assertEqual(states[-1], "keep")
        self.assertEqual(results[-1].ego_lane["left"][0][0], 490)

    def test_missing_target_uses_no_stale_polygon_and_can_recover(self):
        frame = np.zeros((*SHAPE, 3), dtype=np.uint8)
        with patch("roadeye.lane.estimator.LaneDetector") as detector:
            inputs = [lanes_at(i * 20) for i in range(10)]
            inputs[7] = inputs[7][1:]
            detector.return_value.detect.side_effect = inputs
            estimator = VideoPathEstimator(CONFIG)
            results = [
                estimator.update(frame, frame_index=i, timestamp_ms=i * 100)
                for i in range(10)
            ]
        self.assertEqual(results[6]["lane_change"]["state"], "changing")
        self.assertEqual(results[7]["lane_change"]["state"], "unknown")
        self.assertEqual(results[7]["reason"], "missing_target_lane")
        self.assertIsNone(results[7]["path_polygon"])
        self.assertEqual(results[8]["lane_change"]["state"], "changing")
        self.assertIsNotNone(results[8]["path_polygon"])

    def test_video_discontinuities_clear_active_maneuver(self):
        for index, timestamp in ((0, 0), (7, None), (7, 2000)):
            with self.subTest(index=index, timestamp=timestamp):
                tracker = LaneChangeTracker(CONFIG)
                for i in range(7):
                    active = tracker.update(
                        lanes_at(i * 20), SHAPE, frame_index=i, timestamp_ms=i * 100
                    )
                self.assertEqual(active.state, "changing")
                next_frame = tracker.update(
                    lanes_at(0), SHAPE, frame_index=index, timestamp_ms=timestamp
                )
                self.assertEqual(next_frame.state, "unknown")
                self.assertIsNone(next_frame.direction)
                self.assertIsNone(next_frame.target_lane)
                self.assertEqual(next_frame.ego_lane["left"][0][0], 490)

    def test_curve_and_small_detection_jitter_keep_the_same_lane(self):
        tracker = LaneChangeTracker(CONFIG)
        for i in range(20):
            jitter = 12 if i % 2 else -12
            lanes = [
                [[x + 70, 400], [x + 45, 520], [x + jitter, 720]]
                for x in (190, 490, 790, 1090)
            ]
            result = tracker.update(lanes, SHAPE, frame_index=i, timestamp_ms=i * 100)
            self.assertEqual(result.state, "keep")

    def test_reacquires_current_lane_after_an_unobserved_crossing(self):
        tracker = LaneChangeTracker(CONFIG)
        for i in range(15):
            shift = min(220, i * 20)
            observed = [boundary(490 + shift), boundary(790 + shift)]
            tracker.update(observed, SHAPE, frame_index=i, timestamp_ms=i * 100)

        result = tracker.update(lanes_at(220), SHAPE, frame_index=15, timestamp_ms=1500)
        self.assertEqual(result.state, "keep")
        self.assertEqual(result.ego_lane["left"][0][0], 410)


if __name__ == "__main__":
    unittest.main()
