import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import combinations
from statistics import median
from unittest.mock import patch

from roadeye.tracking import FrameContext, FrameDelivery
from roadeye.tracking.box_motion import BoxMotion

SCOPE = ("test", "boxes", 0)
SIZE = (200, 100)


def vehicle(x=20, bottom=60, **fields):
    return {
        "class_id": 0,
        "class_name": "vehicle",
        "bbox_xyxy": [x, bottom - 20, x + 30, bottom],
        "confidence": 0.9,
        **fields,
    }


def observe(core, i, detections, ms=None):
    ctx = FrameContext(*SCOPE, i, i * 100 if ms is None else ms)
    core.accept(ctx, detections)
    return core.view(ctx, ctx.timestamp_ms)["objects"]


class BoxMotionTests(unittest.TestCase):
    def setUp(self):
        self.core = FrameDelivery(*SCOPE, image_size_px=SIZE)

    def test_pair_median_per_track_with_jitter_reordered_detections_and_missing_range(
        self,
    ):
        times = [0, 99, 212, 306, 409, 501, 640, 750, 850, 950]
        bottoms = [60, 60.5, 63, 63.5, 63, 65, 68, 63, 62, 69]
        for i, (ms, y) in enumerate(zip(times, bottoms)):
            cars = [vehicle(bottom=y), vehicle(120, 100 - y + 20)]
            rows = observe(self.core, i, cars if i % 2 == 0 else cars[::-1], ms)
            for row in rows:
                box = row["box_motion"]
                if i < 5:
                    self.assertEqual(
                        box,
                        {
                            "bottom_rate_per_s": None,
                            "status": "warming_up" if i else "ambiguous_identity",
                        },
                    )
                    continue
                active = [
                    (t, b)
                    for t, b in zip(times[1 : i + 1], bottoms[1 : i + 1])
                    if ms - t <= 600
                ]
                slope = median(
                    (b - a) * 10 / (t - s) for (s, a), (t, b) in combinations(active, 2)
                )
                self.assertEqual(box["status"], "available")
                self.assertAlmostEqual(
                    box["bottom_rate_per_s"], slope if row["track_id"] == 1 else -slope
                )
                self.assertEqual(row["speed_status"], "missing_range")

    def test_bad_geometry_only_resets_that_vehicle_and_other_classes_are_excluded(self):
        pedestrian = vehicle(160, class_id=1, class_name="pedestrian")
        for invalid in [
            vehicle(severely_truncated=True),
            vehicle(bbox_xyxy=[20, 1, 50, 60]),
            vehicle(bottom=99),
            vehicle(bbox_xyxy=[20, 40, 201, 60]),
        ]:
            core = FrameDelivery(*SCOPE, image_size_px=SIZE)
            # Use distinct vertical regions to avoid tracker overlap between the cars.
            neighbour = vehicle(120, 25)
            for i in range(6):
                observe(core, i, [vehicle(), neighbour, pedestrian])
            rows = observe(core, 6, [invalid, neighbour, pedestrian])
            self.assertEqual(
                [r["box_motion"]["status"] for r in rows],
                ["invalid_box", "available", "not_applicable"],
            )
            self.assertEqual(rows[1]["box_motion"]["bottom_rate_per_s"], 0)
            self.assertIsNone(rows[0]["box_motion"]["bottom_rate_per_s"])
            self.assertIsNone(rows[2]["box_motion"]["bottom_rate_per_s"])
            row = observe(core, 7, [vehicle(), neighbour, pedestrian])[0]
            self.assertIsNone(row["box_motion"]["bottom_rate_per_s"])

    def test_window_cap_and_inclusive_time_limits(self):
        # A 6 ms cadence never spans 400 ms in the last 64 observations.
        for i in range(75):
            row = observe(self.core, i, [vehicle()], i * 6)[0]
        self.assertEqual(row["box_motion"]["status"], "warming_up")
        row = observe(self.core, 75, [vehicle()], 74 * 6 + 150)[0]
        self.assertEqual(row["box_motion"]["status"], "available")
        row = observe(self.core, 76, [vehicle()], 74 * 6 + 300.0000000000001)[0]
        self.assertEqual(row["box_motion"]["status"], "warming_up")

    def test_first_confirmed_after_break_starts_new_window(self):
        for kind in ["empty", "skip", "overlap", "time"]:
            with self.subTest(kind=kind):
                core = FrameDelivery(*SCOPE, image_size_px=SIZE)
                for i in range(6):
                    observe(core, i, [vehicle()])
                if kind == "empty":
                    self.assertEqual(observe(core, 6, []), [])
                if kind == "overlap":
                    rows = observe(core, 6, [vehicle(), vehicle(21)])
                    self.assertTrue(
                        all(
                            r["box_motion"]["status"] == "ambiguous_identity"
                            for r in rows
                        )
                    )
                start = 6 if kind == "time" else 7
                # Jump 200 ms with a consecutive index, or break frame/identity continuity.
                offset = 100 if kind == "time" else 0
                streak = 0
                for i in range(start, start + 12):
                    row = observe(core, i, [vehicle()], i * 100 + offset)[0]
                    streak = streak + 1 if row["association"] == "confirmed" else 0
                    expected = (
                        "available"
                        if streak >= 5
                        else "warming_up"
                        if streak
                        else "ambiguous_identity"
                    )
                    self.assertEqual(row["box_motion"]["status"], expected)
                self.assertGreaterEqual(streak, 5)

    def test_transaction_reset_replay_and_view_isolation(self):
        clean = FrameDelivery(*SCOPE, image_size_px=SIZE)
        for core in (self.core, clean):
            for i in range(6):
                observe(core, i, [vehicle(bottom=60 + i), vehicle(120)])
        ctx = FrameContext(*SCOPE, 6, 600)
        prior = replace(ctx, frame_index=5, timestamp_ms=500)
        before = self.core.view(prior, 500)
        dets = [vehicle(bottom=62), vehicle(120)]
        observe_box = BoxMotion._observe

        def fail_second(motion, assignment, det, ms):
            if assignment.observation.detection_index == 1:
                raise RuntimeError("second object")
            return observe_box(motion, assignment, det, ms)

        with (
            patch.object(BoxMotion, "_observe", fail_second),
            self.assertRaises(RuntimeError),
        ):
            self.core.accept(ctx, dets)
        with self.assertRaises(ValueError):
            self.core.accept(ctx, [dets[0], vehicle(bbox_xyxy=[1, 2, 0, 4])])
        for size in ((False, 100), (0, 100), (100.0, 100), (20,), "size", [20, 100]):
            with self.assertRaises(ValueError):
                self.core.reset(*SCOPE[:2], 1, image_size_px=size)
        self.assertEqual(self.core.view(prior, 500), before)
        with ThreadPoolExecutor(8) as pool:
            acks = Counter(pool.map(lambda _: self.core.accept(ctx, dets), range(20)))
        self.assertEqual(acks, {"accepted": 1, "replay": 19})
        clean.accept(ctx, dets)
        actual = self.core.view(ctx, 600)
        self.assertEqual(actual, clean.view(ctx, 600))
        actual["objects"][0]["box_motion"].clear()
        self.assertEqual(self.core.view(ctx, 600), clean.view(ctx, 600))
        self.assertEqual(
            self.core.view(ctx, 601)["objects"][0]["box_motion"],
            {"status": "stale", "bottom_rate_per_s": None},
        )
        self.assertEqual(self.core.view(ctx, 600)["objects"], [])
        self.core.reset(*SCOPE[:2], 1)
        new = replace(ctx, segment_id=1)
        self.core.accept(new, dets)
        self.assertNotIn("box_motion", self.core.view(new, 600)["objects"][0])
        self.core.reset(*SCOPE[:2], 2, image_size_px=(SIZE[0], 45))
        new = replace(ctx, segment_id=2)
        self.core.accept(new, dets)
        self.assertEqual(
            self.core.view(new, 600)["objects"][0]["box_motion"]["status"],
            "invalid_box",
        )


if __name__ == "__main__":
    unittest.main()
