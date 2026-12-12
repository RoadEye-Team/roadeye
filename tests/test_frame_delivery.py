import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import patch

from roadeye.tracking import (
    FrameContext,
    FrameDelivery,
    SegmentSpeed,
    ValidatedProfile,
    optical_distance_batch,
)
from roadeye.tracking.contract import Observation

SCOPE = ("controlled", "two-cars", 0)
# Synthetic ground truth. This test alone simulates independently verified bumper measurements.
PROFILE = ValidatedProfile("test-bumper", "test-cal", 0, 100, 0, 0, 45, 100)


def packet(index, ttl=100, count=2):
    ms = 100 * index
    ctx = FrameContext(*SCOPE, index, ms)
    detections, objects, routes = [], [], []
    for j in range(count):
        det = {
            "class_id": 0,
            "class_name": "vehicle",
            "confidence": 0.9,
            "bbox_xyxy": [10 + 100 * j, 20, 30 + 100 * j, 40],
        }
        detections.append(det)
        token = Observation.capture(ctx, j, det).detection_token
        objects.append(
            {
                "detection_index": j,
                "detection_token": token,
                "range_ref": "front_bumper_longitudinal",
                "distance_m": (19.5 - index, 20 + index / 2, 30)[j],
                "measured_timestamp_ms": ms,
                "error_m": 0,
                "quality": "ok",
                "measurement_kind": "observed",
            }
        )
        route = {"detection_token": token, "state": "in_path"}
        if ttl is not None:
            route["valid_until_ms"] = ms + ttl
        routes.append(route)
    batch = {
        **asdict(ctx),
        "source": "measured",
        "method_id": PROFILE.method_id,
        "calibration_id": PROFILE.calibration_id,
        "objects": objects,
    }
    return ctx, detections, batch, routes


def warmed(ttl=100):
    core = FrameDelivery(*SCOPE, profile=PROFILE)
    for i in range(7):
        core.accept(*packet(i, ttl))
    return core


class DeliveryTests(unittest.TestCase):
    def test_optional_box_motion_is_independent_of_ranges_routes_and_profile_age(self):
        core = FrameDelivery(*SCOPE, profile=PROFILE, image_size_px=(200, 100))
        for i in range(7):
            ctx, dets, batch, routes = packet(i)
            batch["objects"].reverse()
            if i == 6:
                batch["objects"][1]["distance_m"] = None
            core.accept(ctx, dets, batch, routes[::-1] if i % 2 else None)
        a, b = core.view(ctx, 600)["objects"]
        self.assertEqual(
            (a["speed_status"], b["speed_status"]), ("missing_range", "valid")
        )
        for row in (a, b):
            self.assertEqual(
                row["box_motion"], {"status": "available", "bottom_rate_per_s": 0.0}
            )
        late = core.view(ctx, 601)
        self.assertEqual(late["state"], "observed")
        self.assertEqual(late["objects"][1]["closing_speed_mps"], -5)
        for row in late["objects"]:
            self.assertEqual(
                row["box_motion"], {"status": "stale", "bottom_rate_per_s": None}
            )

    def test_parallel_ack_and_measurement_vs_display_time(self):
        core = warmed()
        args = packet(7)
        with ThreadPoolExecutor(8) as workers:
            acks = Counter(workers.map(lambda _: core.accept(*args), range(32)))
        self.assertEqual(acks, {"accepted": 1, "replay": 31})
        a, b = core.view(args[0], 750)["objects"]
        self.assertEqual((a["track_id"], b["track_id"]), (1, 2))
        self.assertEqual((a["closing_speed_mps"], b["closing_speed_mps"]), (10, -5))
        self.assertEqual(
            (a["speed_timestamp_ms"], a["interval_timestamp_ms"]), (700, 750)
        )
        self.assertEqual(
            (a["distance_interval_m"], b["distance_interval_m"]),
            ((12, 12), (23.75, 23.75)),
        )

    def test_failure_on_second_object_rolls_back_ids_histories_and_publication(self):
        core, clean = warmed(), warmed()
        before = core.view(packet(6)[0], 600)
        args = packet(7, count=3)  # tracker allocates a new ID before the speed failure
        observe = SegmentSpeed._observe
        attempted = []

        def fail(speed, row, ctx):
            attempted.append(row["track_id"])
            if len(attempted) == 2:
                raise RuntimeError("injected")
            return observe(speed, row, ctx)

        with (
            patch.object(SegmentSpeed, "_observe", fail),
            self.assertRaisesRegex(RuntimeError, "injected"),
        ):
            core.accept(*args)
        self.assertEqual(attempted, [1, 2])
        self.assertEqual(core.view(packet(6)[0], 600), before)
        self.assertEqual(core.view(args[0], 700)["state"], "frame_unavailable")
        for service in (core, clean):
            self.assertEqual(service.accept(*args), "accepted")
        for i in range(7, 13):
            if i > 7:
                for service in (core, clean):
                    service.accept(*packet(i, count=3))
            view = core.view(packet(i)[0], 100 * i)
            self.assertEqual(view, clean.view(packet(i)[0], 100 * i))
            self.assertEqual([r["track_id"] for r in view["objects"]], [1, 2, 3])
        self.assertEqual([r["closing_speed_mps"] for r in view["objects"]], [10, -5, 0])

    def test_input_output_isolation_and_deadline(self):
        core = warmed()
        ctx, det, batch, routes = packet(7)
        core.accept(ctx, det, batch, routes)
        before = core.view(ctx, 700)
        copy_view = core.view(ctx, 700)
        copy_view["objects"][0]["distance"]["distance_m"] = 999
        copy_view["objects"][1]["bbox_xyxy"].clear()
        det[0]["bbox_xyxy"][0] = -100
        batch["objects"].clear()
        routes[1]["state"] = "out_of_path"
        self.assertEqual(before, core.view(ctx, 700))
        with self.assertRaisesRegex(ValueError, "conflicting_frame"):
            core.accept(ctx, det, batch, routes)
        ctx, det, batch, routes = packet(7)
        batch["objects"].reverse()
        self.assertEqual(core.accept(ctx, det, batch, routes[::-1]), "replay")
        ctx, det, batch, routes = packet(8)
        self.assertEqual(core.accept(ctx, det, None, routes), "accepted")
        with self.assertRaisesRegex(ValueError, "conflicting_frame"):
            core.accept(ctx, det, batch, routes)
        view = core.view(ctx, 800)
        self.assertEqual(view["state"], "observed")
        self.assertEqual(len(view["objects"]), 2)
        self.assertTrue(
            all(
                r["speed_status"] == "missing_range" and r["distance"] is None
                for r in view["objects"]
            )
        )
        core.accept(*packet(9))
        self.assertEqual(
            core.view(packet(9)[0], 900)["objects"][0]["speed_status"], "warming_up"
        )

    def test_bad_distance_is_local_and_retries_validate_wire_types(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            core = warmed()
            ctx, det, batch, routes = packet(7)
            batch["objects"][0]["distance_m"] = value
            self.assertEqual(core.accept(ctx, det, batch, routes), "accepted")
            self.assertEqual(core.accept(ctx, det, batch, routes[::-1]), "replay")
            bad, good = core.view(ctx, 700)["objects"]
            self.assertIsNone(bad["distance"])
            self.assertEqual(good["closing_speed_mps"], -5)
            for changed in (None, 13, str(value)):
                batch["objects"][0]["distance_m"] = changed
                with self.assertRaisesRegex(ValueError, "conflicting_frame"):
                    core.accept(ctx, det, batch, routes)
            batch["objects"][0]["distance_m"] = value
            det[0]["bbox_xyxy"] = tuple(det[0]["bbox_xyxy"])
            with self.assertRaises(TypeError):
                core.accept(ctx, det, batch, routes)

    def test_order_segment_and_retry_horizon(self):
        core = FrameDelivery(*SCOPE)
        for i in range(66):
            core.accept(*packet(i, count=0))
        self.assertEqual(core.accept(*packet(2, count=0)), "replay")
        with self.assertRaisesRegex(ValueError, "out_of_order"):
            core.accept(*packet(1, count=0))
        ctx = packet(65)[0]
        with self.assertRaisesRegex(ValueError, "out_of_order"):
            core.accept(replace(ctx, frame_index=66), [])
        with self.assertRaisesRegex(ValueError, "fresh segment"):
            core.reset(*SCOPE)
        self.assertEqual(core.view(ctx, 6500)["state"], "no_observations")
        core.reset(*SCOPE[:2], 1)
        with self.assertRaisesRegex(ValueError, "foreign_segment"):
            core.accept(*packet(65, count=0))
        with self.assertRaisesRegex(ValueError, "fresh segment"):
            core.reset(*SCOPE)
        self.assertEqual(core.view(ctx, 6500)["objects"], [])
        new = replace(ctx, segment_id=1, frame_index=0, timestamp_ms=0)
        core.accept(new, packet(0)[1])
        self.assertEqual(core.view(new, 0)["objects"][0]["track_id"], 1)

    def test_interrupted_reset_preserves_old_commit_and_allows_retry(self):
        core = warmed()
        ctx = packet(6)[0]
        before = core.view(ctx, 625)
        new = replace(ctx, segment_id=1, frame_index=0, timestamp_ms=0)
        with (
            patch("roadeye.tracking.delivery._Segment", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            core.reset(*new.scope)
        self.assertEqual(core.view(ctx, 625), before)
        self.assertEqual(core.view(ctx, 620)["state"], "clock_unavailable")
        self.assertEqual(core.accept(*packet(6)), "replay")
        core.reset(*new.scope)
        core.accept(new, [])
        self.assertEqual(core.view(new, 0)["state"], "no_observations")
        with self.assertRaisesRegex(ValueError, "fresh segment"):
            core.reset(*ctx.scope)

    def test_loss_keeps_last_valid_until_track_end(self):
        core = warmed()
        ctx, det, _, routes = packet(7)
        core.accept(ctx, det, None, routes)
        for i in (8, 9, 11):
            core.accept(*packet(i, count=0))
            ctx = packet(i)[0]
            view = core.view(ctx, ctx.timestamp_ms)
            self.assertEqual(view["state"], "no_observations")
            if i == 9:
                self.assertEqual(view["lost_tracks"], [])
                continue
            kind = "track_unobserved" if i == 8 else "track_ended"
            self.assertEqual(
                [
                    (e["kind"], e["track_id"], e["last_seen_ms"], e["last_valid_ms"])
                    for e in view["lost_tracks"]
                ],
                [(kind, 1, 700, 600), (kind, 2, 700, 600)],
            )
            view["lost_tracks"][0].clear()
            self.assertEqual(
                core.view(ctx, ctx.timestamp_ms)["lost_tracks"][0]["kind"], kind
            )

    def test_independent_path_speed_expiry_and_frame_clock(self):
        ctx = packet(6)[0]
        for ttl in (None, 25, 160):
            core = warmed(ttl)
            end = 600 + (ttl or 0)
            row = core.view(ctx, min(end, 700))["objects"][0]
            self.assertEqual(
                (row["path_status"], row["speed_status"]), ("in_path", "valid")
            )
            t = min(end, 700) + 0.01
            row = core.view(ctx, t)["objects"][0]
            self.assertEqual(row["path_status"], "in_path" if ttl == 160 else "unknown")
            self.assertEqual(row["speed_status"], "stale" if ttl == 160 else "valid")
            self.assertEqual(row["threshold_2_0"], "unknown")
            if ttl == 160:
                self.assertIsNone(row["closing_speed_mps"])
            self.assertEqual(core.view(ctx, 600)["state"], "clock_unavailable")
        core = warmed()
        self.assertEqual(core.view(ctx, True)["state"], "clock_unavailable")
        self.assertEqual(core.view(ctx, 599)["state"], "clock_unavailable")
        self.assertEqual(core.view(ctx, 650)["objects"][0]["threshold_1_3"], "outside")
        self.assertEqual(
            core.view(ctx, 650.01)["objects"][0]["threshold_1_3"], "inside"
        )
        self.assertEqual(core.view(replace(ctx, timestamp_ms=599), 651)["objects"], [])
        self.assertEqual(core.view(packet(7)[0], 700)["objects"], [])
        self.assertEqual(core.view(ctx, 700)["objects"], [])
        self.assertEqual(core.accept(*packet(5)), "replay")

    def test_invalid_route_does_not_commit_tracker(self):
        core = warmed()
        ctx, det, batch, routes = packet(7, count=3)
        routes[1]["detection_token"] = routes[0]["detection_token"]
        with self.assertRaisesRegex(ValueError, "bad_token"):
            core.accept(ctx, det, batch, routes)
        # Changed current detections can still be committed after a rejected candidate.
        core.accept(*packet(7))
        core.accept(*packet(8, count=3))
        self.assertEqual(core.view(packet(8)[0], 800)["objects"][-1]["track_id"], 3)


class OpticalRunnerTests(unittest.TestCase):
    def setUp(self):
        # Two original rows of KITTI 0011 frame 155 (clip frame 5), with runner tokens.
        self.ctx = FrameContext("kitti-02", "front_approach.mp4", 0, 5, 500.0)
        self.det = [
            {
                "class_id": 0,
                "class_name": "vehicle",
                "confidence": 0.9311437010765076,
                "bbox_xyxy": [
                    734.7560424804688,
                    174.62242126464844,
                    926.439208984375,
                    267.5736389160156,
                ],
            },
            {
                "class_id": 0,
                "class_name": "vehicle",
                "confidence": 0.9240437746047974,
                "bbox_xyxy": [
                    957.9962158203125,
                    170.3359832763672,
                    1241.25341796875,
                    375.33905029296875,
                ],
            },
        ]
        self.response = {
            "video_id": self.ctx.video_id,
            "frame_index": 5,
            "timestamp_ms": 500.0,
            "unit": "m",
            "distance_definition": "camera_optical_axis_depth_at_object_bottom_center_approximation",
            "distances": [
                {
                    "detection_index": 1,
                    "class_id": 0,
                    "detection_id": None,
                    "valid": False,
                    "reason": "invalid_bbox",
                    "distance_m": None,
                    "detection_token": "1037ad71fc80b0d224f02f137b332309c13e517e9966a8b7fb902bb7384ec8e1",
                },
                {
                    "detection_index": 0,
                    "class_id": 0,
                    "detection_id": None,
                    "valid": True,
                    "reason": None,
                    "distance_m": 11.653309969953018,
                    "detection_token": "2f9d66c12c28dddc36b58c79e7187a9ea815034fc25893d7dd37b9b4cc56679e",
                },
            ],
        }

    def adapt(self, ctx, response):
        return optical_distance_batch(
            ctx,
            self.det,
            response,
            method_id=PROFILE.method_id,
            calibration_id=PROFILE.calibration_id,
        )

    def test_actual_runner_rows_and_optical_warning_gate(self):
        core = FrameDelivery(*self.ctx.scope, profile=PROFILE)
        # First frame is real. Repeated boxes/depth at later times are controlled test inputs.
        for i in range(5, 11):
            ctx = replace(self.ctx, frame_index=i, timestamp_ms=float(i * 100))
            reply = deepcopy(self.response)
            reply.update(frame_index=i, timestamp_ms=ctx.timestamp_ms)
            if i > 5:
                for row in reply["distances"]:
                    n = row["detection_index"]
                    row["detection_token"] = Observation.capture(
                        ctx, n, self.det[n]
                    ).detection_token
            core.accept(ctx, self.det, self.adapt(ctx, reply))
            ok, invalid = core.view(ctx, ctx.timestamp_ms)["objects"]
            self.assertEqual(ok["distance"]["distance_m"], 11.653309969953018)
            self.assertEqual(
                (invalid["distance"], invalid["distance_reason"]),
                (None, "invalid_bbox"),
            )
            self.assertIsNone(ok["closing_speed_mps"])
            self.assertIsNone(ok["distance_interval_m"])
            self.assertEqual(ok["threshold_2_0"], "unknown")
        self.assertEqual(
            (ok["speed_status"], ok["diagnostic_closing_speed_mps"]),
            ("estimate_only", 0),
        )

    def test_runner_rejects_wrong_frame_token_class_shape_and_invalid_measurement(self):
        for key, value in (
            ("frame_index", True),
            ("run_id", "other"),
            ("timestamp_ms", 600),
            ("unit", "cm"),
            ("distance_definition", "bumper"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.adapt(self.ctx, {**self.response, key: value})
        for key, value in (
            ("detection_token", "foreign"),
            ("class_id", True),
            ("distance_m", 7),
            ("reason", ""),
            ("valid", 0),
            ("detection_index", 0),
        ):
            reply = deepcopy(self.response)
            reply["distances"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.adapt(self.ctx, reply)
        with self.assertRaises(ValueError):
            self.adapt(replace(self.ctx, segment_id=1), self.response)
