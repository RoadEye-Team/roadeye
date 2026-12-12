"""A known expanding texture gives optical time to contact even without class height."""

import unittest

import cv2
import numpy as np

from roadeye.app.render import _ttc_text
from roadeye.app.role2 import NoDistance, Role2Tracking
from roadeye.app.ttc import TtcConfig, assess_ttc
from roadeye.tracking import FrameContext, FrameDelivery
from roadeye.tracking.contract import OPTICAL_Z, Observation
from roadeye.tracking.continuity import image_expansion

SIZE = 192
TEXTURE = np.random.default_rng(37).integers(0, 256, (SIZE, SIZE, 3), np.uint8)
TEXTURE = cv2.GaussianBlur(TEXTURE, (5, 5), 1)
LINEAGE = dict(
    measurement_kind="observed",
    source="measured",
    method_id="role1",
    range_ref=OPTICAL_Z,
    calibration_id="camera",
)
CONFIG = TtcConfig(use_diagnostic_speed=True, diagnostic_continuity=True)


def frame(i, rate=0.5, shift=0):
    # depth(t) = 1 - rate*t; apparent linear scale is proportional to 1/depth.
    scale = 1 / (1 - rate * 0.05 * i)
    transform = cv2.getRotationMatrix2D((96, 96), 0, scale)
    transform[0, 2] += shift * i
    return cv2.warpAffine(TEXTURE, transform, (SIZE, SIZE))


def row(i, kind="motorcycle"):
    return dict(
        timestamp_ms=i * 50,
        track_id=4,
        class_name=kind,
        bbox_xyxy=[35, 32, 155, 160],
        route={"state": "in_path"},
        association="confirmed",
        reasons=[],
        range_provenance=LINEAGE,
        distance=None,
        distance_reason="missing_class_height",
    )


class ImageTtcTests(unittest.TestCase):
    def test_current_scale_ttc_has_no_metric_distance_speed_or_warning(self):
        history = ()
        service = Role2Tracking(NoDistance(), CONFIG)
        for i in range(1, 6):
            raw = row(i)
            history, estimate = image_expansion(
                raw, row(i - 1), "missing_range", history, frame(i - 1), frame(i)
            )
            self.assertIsNotNone(estimate)
            self.assertAlmostEqual(estimate["ttc_s"], 2 - i * 0.05, delta=0.24)
            app = service._fields(
                {**raw, "image_expansion": estimate, "speed_status": "missing_range"},
                True,
                "observed",
            )
            self.assertEqual(app["ttc_speed_source"], "image_expansion")
            self.assertTrue(_ttc_text(app).startswith(" TTC(img)~"))
            self.assertEqual(
                (
                    app["risk"],
                    app["distance_m"],
                    app["closing_speed_mps"],
                    app["diagnostic_closing_speed_mps"],
                ),
                (None, None, None, None),
            )
        self.assertEqual(estimate["pairs"], 5)

    def test_translation_recession_and_unrelated_texture_do_not_give_ttc(self):
        for rate, shift in ((0, 0), (0, 2), (-0.5, 0)):
            history = ()
            for i in range(1, 4):
                history, value = image_expansion(
                    row(i),
                    row(i - 1),
                    "missing_range",
                    history,
                    frame(i - 1, rate, shift),
                    frame(i, rate, shift),
                )
                self.assertIsNone(value)
        _, value = image_expansion(
            row(1), row(0), "missing_range", (), frame(0), np.flip(frame(1), axis=0)
        )
        self.assertIsNone(value)

    def test_route_association_lineage_and_measurement_gates(self):
        for fields in (
            dict(route=None),
            dict(route={"state": "out_of_path"}),
            dict(route={"state": "in_path", "valid_until_ms": 20}),
            dict(association="ambiguous", reasons=["overlap"]),
            dict(range_provenance={**LINEAGE, "method_id": "new"}),
            dict(distance_reason="vertical_frame_boundary"),
        ):
            steps, value = image_expansion(
                {**row(1), **fields}, row(0), "missing_range", (), frame(0), frame(1)
            )
            self.assertEqual((steps, value), ((), None))
        for reason in ("overlap", "reappeared", "new", "uncertain_match"):
            steps, value = image_expansion(
                row(1),
                {**row(0), "association": "ambiguous", "reasons": [reason]},
                "missing_range",
                (),
                frame(0),
                frame(1),
            )
            self.assertEqual((steps, value), ((), None))

    def test_delivery_discards_image_steps_after_a_gap_and_on_late_views(self):
        core = FrameDelivery("review", "rider", 0)

        def accept(i):
            ctx = FrameContext("review", "rider", 0, i, 50 * i)
            det = dict(
                class_id=2,
                class_name="motorcycle",
                confidence=0.6,
                bbox_xyxy=[35, 32, 155, 160],
            )
            token = Observation.capture(ctx, 0, det).detection_token
            batch = dict(
                run_id=ctx.run_id,
                video_id=ctx.video_id,
                segment_id=0,
                frame_index=i,
                timestamp_ms=ctx.timestamp_ms,
                source="measured",
                method_id="role1",
                calibration_id="camera",
                objects=[
                    dict(
                        detection_token=token,
                        detection_index=0,
                        range_ref=OPTICAL_Z,
                        measurement_kind="observed",
                        quality="invalid",
                        reason="missing_class_height",
                        distance_m=None,
                        measured_timestamp_ms=ctx.timestamp_ms,
                    )
                ],
            )
            args = (ctx, [det], batch, [dict(detection_token=token, state="in_path")])
            image = frame(i)
            self.assertEqual(core.accept(*args, source_image=image), "accepted")
            self.assertEqual(core.accept(*args, source_image=image), "replay")
            return ctx, core.view(ctx, ctx.timestamp_ms)["objects"][0]

        for i in range(4):
            ctx, obs = accept(i)
        self.assertEqual(obs["image_expansion"]["pairs"], 2)
        self.assertIsNone(obs["closing_speed_mps"])
        self.assertNotIn(
            "image_expansion", core.view(ctx, ctx.timestamp_ms + 1)["objects"][0]
        )
        _, obs = accept(6)
        self.assertNotIn("image_expansion", obs)

    def test_assessment_prefers_signed_metric_speed_and_honors_switch(self):
        values = dict(
            in_path=True, distance_m=10, closing_speed_mps=None, image_ttc_s=0.5
        )
        for speed in (-1, 0):
            self.assertIsNone(
                assess_ttc(
                    **values, diagnostic_closing_speed_mps=speed, config=CONFIG
                ).ttc_s
            )
        for config in (
            TtcConfig(use_diagnostic_speed=True),
            TtcConfig(diagnostic_continuity=True),
        ):
            self.assertIsNone(assess_ttc(**values, config=config).ttc_s)
        self.assertIsNone(
            assess_ttc(**{**values, "in_path": False}, config=CONFIG).ttc_s
        )
        measured = assess_ttc(**{**values, "closing_speed_mps": 2}, config=CONFIG)
        self.assertEqual((measured.ttc_s, measured.speed_source), (5, "warning"))
