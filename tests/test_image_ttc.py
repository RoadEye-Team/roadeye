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
            history, estimate, _ = image_expansion(
                raw, row(i - 1), history, frame(i - 1), frame(i)
            )
            self.assertIsNotNone(estimate)
            self.assertAlmostEqual(estimate["ttc_s"], 2 - i * 0.05, delta=0.24)
            app = service._fields(
                {**raw, "image_expansion": estimate, "speed_status": "missing_range"},
                True,
                "observed",
            )
            self.assertEqual(app["ttc_speed_source"], "image_expansion")
            self.assertEqual(_ttc_text(app), f"TTC: {estimate['ttc_s']:.1f}s")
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
        for rate, shift in ((0, 0), (0, 2), (0, -2), (-0.5, 0)):
            history = ()
            for i in range(1, 4):
                history, value, _ = image_expansion(
                    row(i),
                    row(i - 1),
                    history,
                    frame(i - 1, rate, shift),
                    frame(i, rate, shift),
                )
                self.assertIsNone(value)
        _, value, _ = image_expansion(
            row(1), row(0), (), frame(0), np.flip(frame(1), axis=0)
        )
        self.assertIsNone(value)

    def test_all_classes_use_current_pixels_without_metric_calibration(self):
        for kind in ("vehicle", "pedestrian", "motorcycle", "bicycle"):
            old = {**row(0, kind), "range_provenance": None}
            new = {**row(1, kind), "range_provenance": None}
            _, est, status = image_expansion(new, old, (), frame(0), frame(1, shift=2))
            self.assertEqual(status, "estimated", kind)
            self.assertAlmostEqual(est["ttc_s"], 1.95, delta=0.25)
            for route in (
                None,
                {"state": "out_of_path"},
                {"state": "in_path", "valid_until_ms": 20},
            ):
                self.assertIsNone(
                    image_expansion(
                        {**new, "route": route}, old, (), frame(0), frame(1)
                    )[1]
                )

    def test_default_pipeline_updates_simultaneous_objects_at_variable_frame_times(
        self,
    ):
        svc = Role2Tracking(NoDistance())
        kinds = ("vehicle", "pedestrian", "motorcycle", "bicycle", "vehicle")
        rates = (0.35, 0.45, 0.55, 0.65, 0.5)
        flags = [True, True, True, True, False]
        observations = [
            dict(
                class_id=j % 4,
                class_name=kind,
                confidence=0.8,
                bbox_xyxy=[35 + SIZE * j, 32, 155 + SIZE * j, 160],
            )
            for j, kind in enumerate(kinds)
        ]
        times = (0, 40, 95, 150, 220)
        for index, ms in enumerate(times):
            image = np.concatenate([frame(ms / 50, rate, 1) for rate in rates], axis=1)
            results, status = svc.process(
                dict(video_id="mixed", frame_index=index, timestamp_ms=ms),
                observations,
                flags,
                image.shape[:2],
                source_image=image,
            )
            self.assertEqual(status, "ok")
            self.assertIsNone(results[-1]["ttc_s"])
            self.assertEqual(len(results), len(observations))
            for obj, rate in zip(results[:-1], rates[:-1], strict=True):
                if ms == 0:
                    self.assertIsNone(obj["ttc_s"])
                else:
                    self.assertEqual(obj["ttc_speed_source"], "image_expansion")
                    self.assertAlmostEqual(
                        obj["ttc_s"], 1 / rate - ms / 1000, delta=0.28
                    )
                    self.assertIsNone(obj["risk"])
        # Same-sized first frame from another file must start with a new clock and no prior pixels.
        result, _ = svc.process(
            dict(video_id="next", frame_index=0, timestamp_ms=0),
            observations,
            flags,
            image.shape[:2],
            source_image=image,
        )
        self.assertTrue(all(o["ttc_s"] is None for o in result))

    def test_ambiguous_pair_requires_exclusive_pixels(self):
        old, new = row(0), {**row(1), "association": "ambiguous"}
        rival = {**new, "track_id": 55}
        for masks in ({"old_rows": [rival]}, {"new_rows": [rival]}):
            _, value, status = image_expansion(
                new, old, (), frame(0), frame(1), **masks
            )
            self.assertEqual((value, status), (None, "unverified_match"))
        _, estimate, _ = image_expansion(new, old, (), frame(0), frame(1))
        self.assertTrue(estimate["pair_only"])

    def test_first_detection_can_measure_backwards_only_from_an_adjacent_image(self):
        new = row(1)
        _, est, _ = image_expansion(new, None, (), frame(0), frame(1), before_ms=0)
        self.assertAlmostEqual(est["ttc_s"], 1.95, delta=0.25)
        self.assertTrue(est["backward_from_detection"])
        self.assertIsNone(image_expansion(new, None, (), frame(0), frame(1))[1])
        _, value, _ = image_expansion(
            new,
            None,
            (),
            frame(0),
            frame(1),
            before_ms=0,
            old_rows=[{**row(0), "track_id": 10}],
        )
        self.assertIsNone(value)

    def test_textureless_expansion_uses_two_consistent_steps(self):
        blank = np.zeros_like(TEXTURE)
        history = ()
        for i in range(1, 4):
            old = {
                **row(i - 1),
                "bbox_xyxy": [25, 25, 89 + 4 * (i - 1), 89 + 4 * (i - 1)],
            }
            new = {**row(i), "bbox_xyxy": [25, 25, 89 + 4 * i, 89 + 4 * i]}
            history, value, _ = image_expansion(new, old, history, blank, blank)
            if i == 1:
                self.assertIsNone(value)
            else:
                self.assertEqual(value["method"], "box_expansion")
                self.assertAlmostEqual(value["ttc_s"], 0.8)
        new["bbox_xyxy"][0] = 0
        self.assertIsNone(image_expansion(new, old, history, blank, blank)[1])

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
        self.assertEqual(obs["image_expansion"]["pairs"], 3)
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
