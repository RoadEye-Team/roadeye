"""Regression tests use two distinguishable textured vehicles and real ROI flow."""

import unittest
from dataclasses import asdict
from unittest.mock import patch

import cv2
import numpy as np
from roadeye.tracking import FrameContext, FrameDelivery, ValidatedProfile
from roadeye.tracking.contract import BUMPER_RANGE, OPTICAL_Z, Observation

SCOPE = ("review", "moving vehicles", 0)
IMAGE = np.random.default_rng(16).integers(0, 256, (180, 520, 3), dtype=np.uint8)
PROFILE = ValidatedProfile("fixture", "cal", 0, 100, 0, 0, 45, 100)


def packet(
    i,
    *,
    centers=(130,),
    wide=False,
    route_indices=(0,),
    scope=SCOPE,
    ms=None,
    ref=OPTICAL_Z,
    metres=None,
    method="fixture",
):
    ctx = FrameContext(*scope, i, 100 * i if ms is None else ms)
    dets, distances, routes = [], [], []
    for j, c in enumerate(centers):
        half = 68 if wide else 50
        d = dict(
            class_id=0,
            class_name="vehicle",
            confidence=0.9,
            bbox_xyxy=[c - half, 35, c + half, 135],
        )
        token = Observation.capture(ctx, j, d).detection_token
        dets.append(d)
        distances.append(
            dict(
                detection_index=j,
                detection_token=token,
                range_ref=ref,
                distance_m=30 - i if metres is None else metres,
                measured_timestamp_ms=ctx.timestamp_ms,
                error_m=0,
                quality="ok",
                measurement_kind="observed",
            )
        )
        if j in route_indices:
            routes.append(dict(detection_token=token, state="in_path"))
    return (
        ctx,
        dets,
        dict(
            **asdict(ctx),
            method_id=method,
            calibration_id="cal",
            source="measured",
            objects=distances,
        ),
        routes,
    )


def accept(core, args, img=IMAGE):
    core.accept(*args, source_image=img)
    return core.view(args[0], args[0].timestamp_ms)["objects"]


def warmed(**kwargs):
    core = FrameDelivery(*SCOPE, profile=PROFILE)
    for i in range(7):
        accept(core, packet(i, **kwargs))
    return core


class ContinuityTests(unittest.TestCase):
    def test_route_join_first_normal_replay_and_cooldown(self):
        cars = (130, 370)
        core = warmed(centers=cars, route_indices=())
        args = packet(7, centers=cars, wide=True, route_indices=(1,))
        a, b = accept(core, args)
        self.assertIsNone(a["diagnostic_closing_speed_mps"])
        self.assertEqual(b["diagnostic_history"], "visual_match")
        self.assertEqual(
            (b["association"], b["reasons"], b["reuse_speed_history"]),
            ("ambiguous", ["shape_change"], False),
        )
        self.assertEqual(
            (b["speed_status"], b["closing_speed_mps"], b["threshold_1_3"]),
            ("estimate_only", None, "unknown"),
        )
        with patch(
            "roadeye.tracking.continuity.visual_match", side_effect=AssertionError
        ):
            self.assertEqual(core.accept(*args, source_image=IMAGE), "replay")
            b = accept(core, packet(8, centers=cars, wide=True, route_indices=(1,)))[1]
            self.assertEqual(
                (b["diagnostic_history"], b["diagnostic_closing_speed_mps"]),
                ("confirmed_followup", 10),
            )
            b = accept(core, packet(9, centers=cars, route_indices=(1,)))[1]
            self.assertIsNone(b["diagnostic_closing_speed_mps"])

    def test_holds_on_provenance_time_gaps_recession_and_unverified_images(self):
        for change in (
            dict(method="other"),
            dict(ms=800),
            dict(metres=27),
            dict(route_indices=()),
            dict(ref=BUMPER_RANGE),
        ):
            with self.subTest(change=change):
                row = accept(warmed(), packet(7, wide=True, **change))[0]
                self.assertIsNone(row["diagnostic_closing_speed_mps"])
                self.assertIsNone(row["closing_speed_mps"])
        core = warmed()
        self.assertIsNone(accept(core, packet(8, wide=True))[0]["diagnostic_history"])
        for image in (None, np.zeros_like(IMAGE), np.flip(IMAGE, axis=1)):
            row = accept(warmed(), packet(7, wide=True), image)[0]
            self.assertIsNone(row["diagnostic_closing_speed_mps"])
        core = warmed(ref=BUMPER_RANGE)
        self.assertEqual(
            accept(core, packet(7, ref=BUMPER_RANGE))[0]["closing_speed_mps"], 10
        )
        row = accept(core, packet(8, wide=True, ref=BUMPER_RANGE))[0]
        self.assertIsNone(row["closing_speed_mps"])
        self.assertIsNone(row["diagnostic_history"])

    def test_roi_error_holds_only_the_candidate(self):
        core = warmed(centers=(130, 370))
        with patch(
            "roadeye.tracking.continuity.visual_match", side_effect=cv2.error("flow")
        ):
            a, b = accept(
                core, packet(7, centers=(130, 370), wide=True, route_indices=(0,))
            )
        self.assertEqual(a["diagnostic_history"], "visual_rejected")
        self.assertIsNone(b["diagnostic_history"])

    def test_approaching_side_entry_with_real_lateral_pixel_motion(self):
        for direction in (-1, 1):
            core = FrameDelivery(*SCOPE)
            for i in range(10):
                shift = direction * 4 * i
                image = cv2.warpAffine(
                    IMAGE, np.float32([[1, 0, shift], [0, 1, 0]]), (520, 180)
                )
                args = packet(
                    i,
                    centers=(250 + shift,),
                    wide=i >= 7,
                    route_indices=(0,) if i >= 7 else (),
                )
                row = accept(core, args, image)[0]
                if i == 7:
                    self.assertEqual(row["diagnostic_history"], "visual_match")
                if i >= 7:
                    self.assertEqual(row["diagnostic_closing_speed_mps"], 10)
            for i in range(10, 18):
                row = accept(
                    core,
                    packet(i, centers=(250 + direction * 4 * i,), wide=True, metres=22),
                    image,
                )[0]
            self.assertEqual(row["diagnostic_closing_speed_mps"], 0)

    def test_reversal_interrupted_commit_and_restart(self):
        core = warmed()
        with self.assertRaisesRegex(ValueError, "out_of_order"):
            core.accept(*packet(7, wide=True, ms=500), source_image=IMAGE)
        args = packet(7, wide=True)
        with (
            patch(
                "roadeye.tracking.speed.reuse_reason",
                side_effect=RuntimeError("interrupted"),
            ),
            self.assertRaises(RuntimeError),
        ):
            core.accept(*args, source_image=np.zeros_like(IMAGE))
        self.assertEqual(accept(core, args)[0]["diagnostic_history"], "visual_match")
        fresh = (*SCOPE[:2], 1)
        core.reset(*fresh)
        row = accept(core, packet(0, scope=fresh, wide=True))[0]
        self.assertEqual(row["reasons"], ["new"])
        self.assertIsNone(row["diagnostic_closing_speed_mps"])

    def test_lateral_motion_both_directions_overlap_crossing_and_occlusion(self):
        for direction in (-1, 1):
            core = FrameDelivery(*SCOPE)
            for i in range(10):
                row = accept(core, packet(i, centers=(250 + direction * i * 5,)))[0]
            self.assertEqual(row["diagnostic_closing_speed_mps"], 10)
        core = warmed(centers=(130, 300))
        # Similar boxes move toward one another, overlap, cross, then one is hidden.
        for i, centers in enumerate(
            [(143, 280), (158, 260), (178, 235), (197, 212), (217, 192), (234,)], 7
        ):
            rows = accept(
                core, packet(i, centers=centers, wide=i >= 9, route_indices=(0, 1))
            )
            if i in (9, 10, 11):
                self.assertTrue(all("overlap" in r["reasons"] for r in rows))
                self.assertTrue(
                    all(r["diagnostic_closing_speed_mps"] is None for r in rows)
                )
            self.assertTrue(all(r["diagnostic_history"] is None for r in rows))
        accept(core, packet(13, centers=()))
        rows = accept(core, packet(14, centers=(250, 160), wide=True))
        self.assertTrue(all(r["diagnostic_closing_speed_mps"] is None for r in rows))
