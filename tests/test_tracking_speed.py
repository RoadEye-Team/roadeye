import unittest
from dataclasses import asdict, replace
from fractions import Fraction
from random import Random
from unittest.mock import patch

from roadeye.app.ttc import TtcConfig, assess_ttc
from roadeye.tracking import (
    FrameContext,
    SegmentSpeed,
    SegmentTracker,
    ValidatedProfile,
)
from roadeye.tracking.motion import trajectory_status
from roadeye.tracking.speed import _Sample

BOX = {
    "class_id": 0,
    "class_name": "vehicle",
    "confidence": 0.9,
    "bbox_xyxy": [5, 5, 45, 45],
}
# Controlled fixture only. No production profile ships with RoadEye.
PROFILE = ValidatedProfile("fixture", "v1", 0, 100, 1, 4, 45, 100)


class Stream:
    def __init__(self, profile=PROFILE):
        self.tracker = SegmentTracker("test", "clip")
        self.speed = SegmentSpeed("test", "clip", profile=profile)
        self.frame = self.tracker.update(FrameContext("test", "clip", 0, 0, 0), [BOX])
        self.speed.update(self.frame)

    def feed(
        self,
        ms,
        distance,
        *,
        source="measured",
        method_id="fixture",
        calibration_id="v1",
        skip=0,
        visible=True,
        **fields,
    ):
        index = self.frame.context.frame_index + 1 + skip
        self.frame = self.tracker.update(
            FrameContext("test", "clip", 0, index, ms), [BOX] if visible else []
        )
        rows = [
            {
                "detection_index": 0,
                "detection_token": a.observation.detection_token,
                "distance_m": distance,
                "measured_timestamp_ms": ms,
                "measurement_kind": "observed",
                "quality": "ok",
                "range_ref": "front_bumper_longitudinal",
                "error_m": 0,
            }
            for a in self.frame.objects
            if distance is not None
        ]
        if rows:
            rows[0].update(fields)
        self.batch = dict(
            **asdict(self.frame.context),
            objects=rows,
            source=source,
            method_id=method_id,
            calibration_id=calibration_id,
        )
        result = self.speed.update(self.frame, self.batch)
        return result[0] if result else None

    def series(self, distances=(20, 19, 18, 17, 16), **fields):
        for i, d in enumerate(distances, 1):
            row = self.feed(i * 100, d, **fields)
        return row


class SpeedTests(unittest.TestCase):
    def test_signed_irregular_motion_exact_decimal_boundary(self):
        for speed in (10, 0, -5):
            with self.subTest(speed=speed):
                s = Stream()
                times = (99.99, 200.01, 310, 350, 499.99)
                for ms in times:
                    d = float(30 - speed * Fraction(str(ms)) / 1000)
                    row = s.feed(ms, d)
                self.assertEqual(row["speed_status"], "valid")
                self.assertEqual(row["closing_speed_mps"], speed)
                low, high = row["speed_interval_mps"]
                self.assertLessEqual(low, speed)
                self.assertGreaterEqual(high, speed)
        s = Stream()
        for ms in (99.99, 200.01, 310, 350, 499.98999999999995):
            row = s.feed(ms, 30)
        self.assertEqual(row["speed_status"], "warming_up")
        self.assertIsNone(row["closing_speed_mps"])

    def test_minimum_count_and_time_and_64_sample_caps(self):
        s = Stream()
        for ms in (50, 200, 350, 500):
            row = s.feed(ms, 20)
        self.assertEqual(row["speed_status"], "warming_up")
        for ms in range(501, 565):
            row = s.feed(ms, 20)
        self.assertEqual(row["speed_status"], "warming_up")
        s = Stream()
        s.feed(100, 20, error_m=None)
        for ms in range(200, 701, 100):
            row = s.feed(ms, 20)
        self.assertEqual(
            row["speed_status"], "estimate_only"
        )  # includes exactly 600 ms
        self.assertEqual(s.feed(700.001, 20)["speed_status"], "valid")

    def test_units_missing_time_and_predictions_break_history(self):
        for fields in (
            {"distance_unit": "cm"},
            {"timestamp_unit": "s"},
            {"measurement_kind": "predicted"},
            {"source": "predicted"},
            {"measured_timestamp_ms": 0.6},
            {"unit": "km"},
        ):
            with self.subTest(fields=fields):
                s = Stream()
                s.series()
                row = s.feed(600, 15, **fields)
                self.assertEqual(row["speed_status"], "missing_range")
                self.assertIsNone(row["closing_speed_mps"])
                for key in ("measurement_kind", "source"):
                    if key in fields:
                        self.assertEqual(row["range_provenance"][key], fields[key])
                self.assertEqual(s.feed(700, 14)["speed_status"], "warming_up")
        s = Stream()
        s.series()
        self.assertEqual(s.feed(None, 15)["speed_status"], "missing_range")
        self.assertIsNone(s.feed(700, 14)["closing_speed_mps"])

    def test_continuity_after_loss_skip_gap_and_missing_distance(self):
        s = Stream()
        s.series()
        self.assertIsNone(s.feed(600, None, visible=False))
        self.assertEqual(s.feed(700, 14)["speed_status"], "ambiguous_identity")
        self.assertEqual(s.feed(800, 13)["speed_status"], "warming_up")
        for ms, distance, fields, expected in (
            (600, 15, {"skip": 1}, "ambiguous_identity"),
            (650.0000001, 15, {}, "warming_up"),
            (600, None, {}, "missing_range"),
        ):
            s = Stream()
            s.series()
            self.assertEqual(s.feed(ms, distance, **fields)["speed_status"], expected)
            self.assertEqual(s.feed(750, 14)["speed_status"], "warming_up")
        s = Stream()
        s.series()
        self.assertEqual(s.feed(650, 14.5)["speed_status"], "valid")

    def test_lineage_changes_and_unverified_sources(self):
        for change in (
            {"method_id": "other"},
            {"calibration_id": "v2"},
            {"source": "synthetic"},
            {"source": "ground_truth"},
            {"range_ref": "camera_optical_z"},
        ):
            s = Stream()
            s.series()
            self.assertEqual(s.feed(600, 15, **change)["speed_status"], "warming_up")
            for t in (700, 800, 900, 1000):
                row = s.feed(t, 21 - t / 100, **change)
            self.assertEqual(row["speed_status"], "estimate_only")
            self.assertEqual(row["diagnostic_closing_speed_mps"], 10)
            self.assertIsNone(row["closing_speed_mps"])
            self.assertIsNone(row["speed_interval_mps"])
            for key, value in change.items():
                self.assertEqual(row["range_provenance"][key], value)
        s = Stream()
        row = s.series(source="ground_truth", range_ref="camera_optical_z")
        self.assertEqual(row["distance"]["range_ref"], "camera_optical_z")
        self.assertIsNone(s.frame.join(s.batch)[0]["distance"])

    def test_profile_gates_include_all_samples(self):
        for profile, fields in (
            (None, {}),
            (PROFILE, {"error_m": None}),
            (PROFILE, {"error_m": True}),
            (PROFILE, {"error_m": 1.1}),
            (replace(PROFILE, range_min_m=16), {"error_m": 0.1}),
        ):
            row = Stream(profile).series(**fields)
            self.assertEqual(row["speed_status"], "estimate_only")
            self.assertIsNone(row["closing_speed_mps"])
            if fields.get("error_m") in (None, True) and fields:
                self.assertIsNone(row["distance"]["error_m"])
        with self.assertRaises(ValueError):
            replace(PROFILE, max_accel_mps2=float("nan"))

    def test_inconsistent_means_reset_and_exact_pair_intersection(self):
        s = Stream()
        self.assertEqual(
            s.series((20, 19.1, 18, 17, 16))["speed_status"], "inconsistent_range"
        )
        self.assertEqual(s.feed(600, 15)["speed_status"], "warming_up")
        self.assertEqual(
            Stream().series((20, 19.1, 18, 17, 16), error_m=0.15)["speed_status"],
            "valid",
        )
        # The adjacent uncertain samples can accommodate 10 m/s. The exact
        # first, second and last samples make the all-pairs intersection empty.
        s = Stream(replace(PROFILE, max_accel_mps2=0))
        for i, (d, e) in enumerate(
            ((20, 0), (19, 0), (18, 0.1), (17, 0.1), (16.000000000000004, 0)), 1
        ):
            row = s.feed(i * 100, d, error_m=e)
        self.assertEqual(row["speed_status"], "inconsistent_range")
        self.assertIsNone(row["speed_interval_mps"])

    def test_overlapping_acceleration_constraints_require_a_common_path(self):
        s = Stream()
        row = s.series((20, 19, 18, 16.96, 15.96))
        self.assertEqual(row["speed_status"], "inconsistent_range")
        self.assertIsNone(row["closing_speed_mps"])
        self.assertEqual(s.feed(600, 15)["speed_status"], "warming_up")
        self.assertEqual(Stream().series()["closing_speed_mps"], 10)
        self.assertEqual(
            Stream().series((20, 19, 18, 16.96, 15.96), error_m=0.05)["speed_status"],
            "valid",
        )

    def test_common_trajectory_contains_known_bounded_motion(self):
        rng = Random(38)
        for _ in range(24):
            t, gap, velocity = Fraction(0), Fraction(25), Fraction(rng.randrange(-6, 7))
            history = [_Sample(t, gap, Fraction(0))]
            for _interval in range(6):
                dt = Fraction(rng.randint(40, 75), 1000)
                for _half in range(2):
                    accel = rng.randint(-4, 4)
                    gap -= velocity * dt + accel * dt**2 / 2
                    velocity += accel * dt
                    t += 1000 * dt
                error = Fraction(rng.randint(0, 10), 100)
                history.append(_Sample(t, gap + rng.choice((-1, 1)) * error, error))
            self.assertEqual(
                trajectory_status(history, Fraction(4), Fraction(20), velocity), "valid"
            )

    def test_pair_median_and_outward_interval_rounding(self):
        s = Stream()
        # The endpoint slope is 15 m/s. Six of the ten pairs yield the median of 10 m/s.
        row = s.series((20, 19, 18, 17, 14), source="synthetic")
        self.assertEqual(row["diagnostic_closing_speed_mps"], 10)
        self.assertIsNone(row["closing_speed_mps"])
        # 1 m per 150 ms gives an exact point interval of 20/3 m/s.
        s = Stream(replace(PROFILE, max_accel_mps2=0))
        for i in range(1, 6):
            row = s.feed(150 * i, 21 - i)
        low, high = (Fraction(str(v)) for v in row["speed_interval_mps"])
        self.assertLessEqual(low, Fraction(20, 3))
        self.assertGreaterEqual(high, Fraction(20, 3))
        self.assertLess(float(high - low), 2e-15)

    def test_optical_depth_step_restarts_at_new_level(self):
        stream = Stream(None)
        optical = {"range_ref": "camera_optical_z"}
        row = stream.series((20, 20, 20, 5, 5), **optical)
        self.assertEqual(row["speed_status"], "range_discontinuity")
        self.assertIsNone(row["diagnostic_closing_speed_mps"])
        for ms in (600, 700, 800):
            row = stream.feed(ms, 5, **optical)
        self.assertEqual(row["diagnostic_closing_speed_mps"], 0)

    def test_optical_depth_two_step_break_and_sustained_approach(self):
        optical = {"range_ref": "camera_optical_z"}
        stream = Stream(None)
        row = stream.series((20, 20, 12.5, 5, 5), **optical)
        self.assertEqual(row["speed_status"], "range_discontinuity")
        self.assertIsNone(row["diagnostic_closing_speed_mps"])
        for ms in (600, 700, 800):
            row = stream.feed(ms, 5, **optical)
        self.assertEqual(row["diagnostic_closing_speed_mps"], 0)
        stream = Stream(None)
        for ms in (100, 250, 300, 350, 500):
            row = stream.feed(ms, 24 - 0.04 * ms, **optical)
        self.assertAlmostEqual(row["diagnostic_closing_speed_mps"], 40)

    def test_irregular_optical_samples_preserve_accelerating_approach_warning(self):
        stream = Stream(None)
        # z(t) = 2.54 - t - 4*t², with elapsed t in seconds.
        for ms, z in zip((100, 180, 260, 350, 500), (2.54, 2.4344, 2.2776, 2.04, 1.50)):
            row = stream.feed(ms, z, range_ref="camera_optical_z")
        self.assertEqual(row["speed_status"], "estimate_only")
        ttc = assess_ttc(
            in_path=True,
            distance_m=row["distance"]["distance_m"],
            closing_speed_mps=row["closing_speed_mps"],
            diagnostic_closing_speed_mps=row["diagnostic_closing_speed_mps"],
            unavailable_reason=row["speed_status"],
            config=TtcConfig(use_diagnostic_speed=True),
        )
        self.assertAlmostEqual(ttc.ttc_s, 0.6097561)
        self.assertEqual(ttc.risk, "high")

    def test_long_optical_interval_at_and_beyond_acceleration_bound(self):
        # Starting from rest, the last 150 ms account for exactly 39/64
        # of the full travel. A larger final step exceeds that time allowance.
        for last, status in ((1.5, "estimate_only"), (1.49, "range_discontinuity")):
            with self.subTest(last=last):
                stream = Stream(None)
                for ms, z in zip(
                    (100, 180, 260, 350, 500), (2.3, 2.268, 2.172, 1.9875, last)
                ):
                    row = stream.feed(ms, z, range_ref="camera_optical_z")
                self.assertEqual(row["speed_status"], status)

    def test_median_outside_current_interval(self):
        # A physically possible acceleration whose window median lags current speed.
        s = Stream()
        row = s.series((20, 19.18, 18.32, 17.42, 16.48))
        self.assertEqual(row["speed_status"], "changing_speed")
        self.assertIsNone(row["closing_speed_mps"])

    def test_display_time_projection_age_clock_and_contact(self):
        s = Stream()
        row = s.series(error_m=0.1)
        later = s.speed.view(550)[0]
        self.assertEqual(
            (later["speed_timestamp_ms"], later["interval_timestamp_ms"]), (500, 550)
        )
        self.assertEqual(later["closing_speed_mps"], 10)
        low, high = row["speed_interval_mps"]
        self.assertAlmostEqual(later["speed_interval_mps"][0], low - 0.2)
        self.assertAlmostEqual(later["speed_interval_mps"][1], high + 0.2)
        self.assertAlmostEqual(
            later["distance_interval_m"][1], 16.1 - low * 0.05 + 0.005
        )
        for t, status in (
            (600, "valid"),
            (600.00001, "stale"),
            (499, "stale"),
            (None, "clock_unknown"),
        ):
            self.assertEqual(s.speed.view(t)[0]["speed_status"], status)
        s = Stream(replace(PROFILE, max_accel_mps2=0))
        s.series((5, 4, 3, 2, 1))
        contact = s.speed.view(600)[0]
        self.assertEqual(contact["speed_status"], "possible_contact")
        self.assertIsNone(contact["closing_speed_mps"])

    def test_interrupted_standalone_speed_update_preserves_capture_and_retry(self):
        stream = Stream()
        previous = stream.series()
        with (
            patch("roadeye.tracking.speed._SpeedState", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            stream.feed(600, 15)
        self.assertEqual(stream.speed.view(500), [previous])
        row = stream.speed.update(stream.frame, stream.batch)[0]
        self.assertEqual(
            (row["speed_timestamp_ms"], row["closing_speed_mps"]), (600, 10)
        )

    def test_retries_and_scoped_ids(self):
        s = Stream()
        row = s.series()
        row["distance"]["distance_m"] = 999
        again = s.speed.update(s.frame, s.batch)[0]
        self.assertEqual(again["distance"]["distance_m"], 16)
        s.batch["objects"][0]["distance_m"] = 15
        with self.assertRaisesRegex(ValueError, "conflicting_frame"):
            s.speed.update(s.frame, s.batch)
        with self.assertRaisesRegex(ValueError, "foreign_segment"):
            SegmentSpeed("test", "another").update(s.frame)
        self.assertEqual(s.feed(600, 15)["closing_speed_mps"], 10)
