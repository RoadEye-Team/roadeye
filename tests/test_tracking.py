import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import patch

from roadeye.tracking import FrameContext, SegmentTracker


def detection(x=30, y=40, w=40, h=40, cid=0):
    return {
        "class_id": cid,
        "class_name": ("vehicle", "pedestrian")[cid],
        "confidence": 0.8,
        "bbox_xyxy": [x, y, x + w, y + h],
    }


def sidecars(frame):
    context = asdict(frame.context)
    rows, routes = [], []
    for a in frame.objects:
        obs = a.observation
        key = {
            "detection_index": obs.detection_index,
            "detection_token": obs.detection_token,
        }
        rows.append(
            dict(
                **key,
                distance_m=20 + obs.detection_index,
                quality="ok",
                measurement_kind="observed",
                range_ref="front_bumper_longitudinal",
                measured_timestamp_ms=context["timestamp_ms"],
                error_m=0.1,
            )
        )
        routes.append(
            dict(**key, state="in_path" if obs.detection_index == 0 else "out_of_path")
        )
    return {
        **context,
        "objects": rows,
        "source": "synthetic",
        "method_id": "fixture",
        "calibration_id": "v1",
    }, routes


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SegmentTracker("test", "clip", 0)

    def update(self, i, ms, objects=None):
        return self.tracker.update(
            FrameContext("test", "clip", 0, i, ms),
            [detection()] if objects is None else objects,
        )

    def test_new_confirmed_then_history_and_exact_gap_limits(self):
        a = self.update(0, 0.2).objects[0]
        b = self.update(1, 100.2).objects[0]
        c = self.update(2, 250.2).objects[0]
        d = self.update(3, 400.20001).objects[0]
        self.assertEqual([a.track_id, b.track_id, c.track_id, d.track_id], [1] * 4)
        self.assertEqual(
            [x.association for x in (a, b, c, d)],
            ["ambiguous", "confirmed", "confirmed", "confirmed"],
        )
        self.assertEqual(
            [x.reuse_speed_history for x in (a, b, c, d)], [False, False, True, False]
        )

    def test_empty_occlusion_reappearance_and_expiry(self):
        self.update(0, 0)
        self.update(1, 100)
        lost = self.update(2, 200, [])
        self.assertEqual(lost.objects, ())
        self.assertEqual(
            [(e.kind, e.track_id, e.last_seen_ms) for e in lost.events],
            [("track_unobserved", 1, 100)],
        )
        self.assertFalse(self.update(3, 300, []).events)
        back = self.update(4, 450).objects[0]
        self.assertEqual(
            (back.track_id, back.reasons, back.reuse_speed_history),
            (1, ("reappeared",), False),
        )
        expired = self.update(5, 800.00001, [])
        self.assertEqual(
            [(e.kind, e.track_id) for e in expired.events], [("track_ended", 1)]
        )
        self.assertEqual(self.update(6, 900).objects[0].track_id, 2)

    def test_skipped_frame_or_unknown_timestamp_breaks_history(self):
        self.update(0, 0)
        skip = self.update(2, 120).objects[0]
        self.assertEqual((skip.track_id, skip.association), (1, "ambiguous"))
        unknown = self.update(3, None)
        self.assertIn("unknown_time", unknown.objects[0].reasons)
        self.assertEqual(len(unknown.objects), 1)
        self.assertIsNone(unknown.join(*sidecars(unknown))[0]["distance"])
        with self.assertRaisesRegex(ValueError, "out_of_order"):
            self.update(4, 110)
        good = self.update(4, 240).objects[0]
        self.assertFalse(good.reuse_speed_history)
        self.assertNotEqual(good.track_id, skip.track_id)

    def test_competition_duplicates_and_missing_predicted_rival(self):
        a = self.update(0, 0, [detection(x=20), detection(x=32)])
        b = self.update(1, 100, [detection(x=25), detection(x=25)])
        self.assertEqual(len({o.track_id for o in b.objects}), 2)
        for obj in b.objects:
            self.assertTrue({"duplicate", "uncertain_match"} <= set(obj.reasons))
            self.assertFalse(obj.reuse_speed_history)
        c = self.update(2, 200, [detection(x=25)])
        self.assertIn("predicted_overlap", c.objects[0].reasons)
        self.assertIn(c.objects[0].track_id, {o.track_id for o in a.objects})
        self.assertEqual(c.objects[0].association, "ambiguous")

    def test_class_gate_and_detection_order(self):
        objects = [detection(), detection(cid=1)]
        self.update(0, 0, objects)
        result = self.update(1, 100, list(reversed(objects)))
        self.assertEqual(
            [(a.track_id, a.association) for a in result.objects],
            [(2, "confirmed"), (1, "confirmed")],
        )

    def test_shape_change_and_residual_conditioned_height_trend(self):
        self.update(0, 0)
        self.update(1, 100)
        self.update(2, 200)
        a = self.update(3, 300, [detection(x=36, h=46)]).objects[0]
        self.assertEqual((a.track_id, a.reasons), (1, ("height_trend",)))
        b = self.update(4, 400, [detection(x=36, h=46, w=51)]).objects[0]
        self.assertIn("shape_change", b.reasons)

    def test_interrupted_standalone_reset_can_retry_either_operation(self):
        tracker = SegmentTracker("demo", "clip")
        ctx = FrameContext("demo", "clip", 0, 0, 0)
        rows = [detection()]
        before = tracker.update(ctx, rows)
        with (
            patch(
                "roadeye.tracking.tracker._TrackerState", side_effect=KeyboardInterrupt
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            tracker.reset("demo", "clip", 1)
        self.assertIs(tracker.update(ctx, rows), before)
        tracker.reset("demo", "clip", 1)
        new = tracker.update(replace(ctx, segment_id=1), rows)
        self.assertEqual(new.objects[0].track_id, 1)
        with self.assertRaisesRegex(ValueError, "fresh segment"):
            tracker.reset(*ctx.scope)

    def test_reset_for_seek_restart_and_video_change(self):
        prior = self.update(0, 0)
        scopes = [
            (1, "clip", "test"),
            (0, "clip", "other-run"),
            (0, "second-video", "test"),
        ]
        for seg, video, run in scopes:
            self.tracker.reset(run, video, seg)
            with self.assertRaisesRegex(ValueError, "foreign_segment"):
                self.update(1, 100)
            fresh = self.tracker.update(
                FrameContext(run, video, seg, 0, 0), [detection()]
            )
            self.assertEqual(fresh.objects[0].reasons, ("new",))
            self.assertNotEqual(
                fresh.objects[0].observation.detection_token,
                prior.objects[0].observation.detection_token,
            )
            with self.assertRaisesRegex(ValueError, "frame_mismatch"):
                fresh.join(*sidecars(prior))
        with self.assertRaisesRegex(ValueError, "fresh segment"):
            self.tracker.reset("test", "clip", 0)

    def test_replay_conflict_validation_and_cache_eviction(self):
        first = self.update(0, 0)
        self.update(1, 100)
        self.assertIs(self.update(0, 0), first)
        with self.assertRaisesRegex(ValueError, "conflicting_frame"):
            self.update(1, 100, [detection(x=50)])
        with self.assertRaisesRegex(ValueError, "out_of_order"):
            self.update(2, 100)
        with self.assertRaises(ValueError):
            self.update(2, 200, [detection(x=100), {**detection(), "class_id": True}])
        self.assertTrue(self.update(2, 200).objects[0].reuse_speed_history)
        for i in range(3, 65):
            self.update(i, 100 * i, [])
        with self.assertRaisesRegex(ValueError, "out_of_order"):
            self.update(0, 0)

    def test_input_is_preserved_and_result_owns_its_box(self):
        data = [detection(x=91), detection()]
        original = deepcopy(data)
        a = self.update(0, 0, data)
        self.assertEqual(data, original)
        data[0]["bbox_xyxy"][0] += 5
        output = a.join()
        self.assertEqual(output[0]["bbox_xyxy"], original[0]["bbox_xyxy"])
        output[0]["bbox_xyxy"].clear()
        self.assertEqual(a.join()[0]["bbox_xyxy"], original[0]["bbox_xyxy"])


class JoinTests(unittest.TestCase):
    def setUp(self):
        tracker = SegmentTracker("r", "v")
        self.context = FrameContext("r", "v", 0, 0, 0)
        for i in range(3):
            self.frame = tracker.update(
                replace(self.context, frame_index=i, timestamp_ms=i * 100),
                [detection(), detection(x=200)],
            )
        self.batch, self.routes = sidecars(self.frame)

    def test_permutations_and_token_only_routes(self):
        for row in self.routes:
            del row["detection_index"]
        self.batch["objects"].reverse()
        a, b = self.frame.join(self.batch, list(reversed(self.routes)))
        self.assertEqual(
            [a["distance"]["distance_m"], b["distance"]["distance_m"]], [20, 21]
        )
        self.assertEqual(
            [a["route"]["state"], b["route"]["state"]], ["in_path", "out_of_path"]
        )
        self.assertTrue(a["reuse_speed_history"])
        self.assertEqual(a["distance"]["source"], "synthetic")

    def test_invalid_distance_is_local_and_missing_path_is_unknown(self):
        for changes in [
            {"distance_m": float("nan")},
            {"measurement_kind": "predicted"},
            {"quality": "occluded"},
            {"range_ref": "camera_z"},
            {"measured_timestamp_ms": False},
            {"distance_m": 0},
        ]:
            with self.subTest(changes=changes):
                batch = deepcopy(self.batch)
                batch["objects"][0].update(changes)
                a, b = self.frame.join(batch)
                self.assertIsNone(a["distance"])
                self.assertFalse(a["reuse_speed_history"])
                self.assertIsNone(a["route"])
                self.assertEqual(b["distance"]["distance_m"], 21)
        self.batch["objects"].pop(0)
        self.assertIsNone(self.frame.join(self.batch)[0]["distance"])

    def test_reject_foreign_context_and_boolean_ids(self):
        for key, value in [
            ("run_id", "other"),
            ("video_id", "other"),
            ("segment_id", False),
            ("frame_index", True),
            ("frame_index", 3),
            ("timestamp_ms", 199),
        ]:
            with (
                self.subTest(key=key, value=value),
                self.assertRaisesRegex(ValueError, "frame_mismatch"),
            ):
                self.frame.join({**self.batch, key: value})
        for key in ("class_id", "frame_index", "segment_id"):
            with self.assertRaises(ValueError):
                if key == "class_id":
                    SegmentTracker("r", "v").update(
                        self.context, [{**detection(), key: False}]
                    )
                else:
                    replace(self.context, **{key: False})
        for rows in (self.batch["objects"], self.routes):
            for key in ("detection_index", "track_id"):
                rows[0][key] = True
                with self.assertRaises(ValueError):
                    self.frame.join(self.batch, self.routes)
                del rows[0][key]
                rows[0]["detection_index"] = 0

    def test_reject_swaps_duplicates_and_foreign_tokens(self):
        for route in (False, True):
            for fault in ("swapped", "duplicate", "foreign", "context"):
                with self.subTest(route=route, fault=fault):
                    batch, routes = deepcopy((self.batch, self.routes))
                    rows = routes if route else batch["objects"]
                    if fault == "swapped":
                        rows[0]["detection_token"], rows[1]["detection_token"] = (
                            rows[1]["detection_token"],
                            rows[0]["detection_token"],
                        )
                    elif fault == "duplicate":
                        rows.append(rows[0])
                    elif fault == "foreign":
                        rows[0]["detection_token"] = "other-frame-token"
                    else:
                        rows[0]["video_id"] = "other"
                    with self.assertRaises(ValueError):
                        self.frame.join(batch, routes)
        # A failed join does not alter the immutable assignments or the next retry.
        self.assertEqual(len(self.frame.join(self.batch, self.routes)), 2)
