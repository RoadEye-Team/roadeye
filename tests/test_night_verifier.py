"""Detector-side tests without a Core ML device or model downloads."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.night_verifier import NightVerifier, open_night_verifier


class Scores:
    def __init__(self, values=(1, 1, 1, 2, 0, 0, 0, 0)):
        self.calls = []
        self.values = values

    def predict(self, tensor):
        self.calls.append(tensor)
        return np.tile(np.array(self.values, dtype=np.float32), (4, 1))


class NightVerifierTest(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((300, 500, 3), np.uint8)
        self.bike = {
            "class_id": 3,
            "class_name": "bicycle",
            "confidence": 0.003,
            "bbox_xyxy": [125, 110, 170, 190],
        }
        self.truck = {
            "class_id": 0,
            "class_name": "vehicle",
            "confidence": 0.95,
            "bbox_xyxy": [100, 10, 260, 200],
        }
        self.model = Scores()
        self.check = NightVerifier(self.model)

    def keep(self, *items, ts=None):
        return self.check.apply(self.img, list(items), ts)[0]

    def test_vehicle_does_not_run_net(self):
        self.assertEqual(self.keep(self.truck), [self.truck])
        self.assertEqual(self.model.calls, [])

    def test_truck_and_reflector(self):
        part = dict(
            self.bike,
            class_id=2,
            class_name="motorcycle",
            confidence=0.45,
            bbox_xyxy=[125, 150, 180, 193],
        )
        self.assertEqual(self.keep(self.truck, self.bike, part), [self.truck])
        self.img[:] = [10, 83, 231]
        self.assertFalse(self.keep(self.bike))

    def test_three_frames_and_reset(self):
        for t in (0, 33):
            self.assertFalse(self.keep(self.bike, ts=t))
        self.assertEqual(self.keep(self.bike, ts=66), [self.bike])
        self.assertFalse(self.keep(self.bike, ts=400))
        self.assertFalse(self.keep(self.bike, ts=433))
        self.check.reset()
        self.assertFalse(self.keep(self.bike, ts=466))

    def test_reused_coordinates_do_not_move_bicycle_history(self):
        self.keep(self.bike, ts=0)
        self.keep(self.bike, ts=33)
        self.bike["bbox_xyxy"][:] = [300, 110, 345, 190]
        self.assertFalse(self.keep(self.bike, ts=66))

    def test_editing_kept_vehicle_does_not_change_previous_frame(self):
        (car,) = self.keep(self.truck, ts=0)
        car["bbox_xyxy"][:] = [300, 10, 460, 200]
        part = dict(self.bike, class_id=2, class_name="motorcycle", confidence=0.2)
        kept, rejected = self.check.apply(self.img, [part], 33)
        self.assertFalse(kept)
        self.assertEqual(rejected[0]["reason"], "recent_vehicle")

    def test_failed_prediction_breaks_bicycle_streak(self):
        self.keep(self.bike, ts=0)
        self.keep(self.bike, ts=33)
        with (
            patch.object(self.model, "predict", side_effect=RuntimeError("failed")),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            self.keep(self.bike, ts=66)
        self.assertFalse(self.keep(self.bike, ts=99))
        self.assertFalse(self.keep(self.bike, ts=132))
        self.assertEqual(self.keep(self.bike, ts=165), [self.bike])

    def test_interrupt_after_bicycle_update_breaks_streak(self):
        self.assertFalse(self.keep(self.bike, ts=0))
        update = self.check._bicycles

        def interrupt_after_update(*args):
            update(*args)
            raise KeyboardInterrupt

        with (
            patch.object(self.check, "_bicycles", interrupt_after_update),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.keep(self.bike, ts=33)
        self.assertFalse(self.keep(self.bike, ts=66))
        self.assertFalse(self.keep(self.bike, ts=99))
        self.assertEqual(self.keep(self.bike, ts=132), [self.bike])

    def test_stills_are_independent(self):
        self.assertEqual(self.keep(self.bike), [self.bike])
        self.assertFalse(self.keep(self.bike, ts=10))
        self.keep(ts=20)
        self.assertFalse(self.keep(self.bike, ts=30))
        self.assertFalse(self.keep(self.bike, ts=40))

    def test_duplicate(self):
        high = dict(self.bike, confidence=0.7)
        self.assertEqual(self.keep(self.bike, high), [high])
        self.assertEqual(len(self.model.calls), 1)

    def test_planar_rgb_geometry_and_zero_padding(self):
        self.img[:] = [7, 11, 55]
        obj = dict(self.bike, bbox_xyxy=[125, 110, 165, 190])
        self.assertEqual(self.keep(obj), [obj])
        x = self.model.calls[0]
        self.assertEqual(x.shape, (4, 49155))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags.c_contiguous)
        self.assertFalse(x[1:].any())
        np.testing.assert_array_equal(
            x[0, :-3].reshape(3, 128, 128)[:, 64, 64], [55, 11, 7]
        )
        np.testing.assert_allclose(x[0, -3:], np.log([0.5, 0.4, 0.06]) * [1, 0.2, 0.1])

    def test_multiple_batches(self):
        items = [
            dict(self.bike, class_id=1, class_name="pedestrian", confidence=0.7)
            for _ in range(9)
        ]
        self.assertEqual(self.keep(*items), items)
        self.assertEqual(len(self.model.calls), 3)

    def test_selective_fp32(self):
        reference = Scores((1, 1, 1, 1.4, 0, 0, 0, 0))
        self.check = NightVerifier(Scores((1, 1, 1, 1.51, 0, 0, 0, 0)), reference)
        self.assertFalse(self.keep(self.bike))
        self.assertEqual(len(reference.calls), 1)
        self.check = NightVerifier(self.model, reference)
        self.assertTrue(self.keep(self.bike))
        self.assertEqual(len(reference.calls), 1)

    def test_no_low_score_recovery_for_other_classes(self):
        for c in (1, 2):
            self.assertFalse(self.keep(dict(self.bike, class_id=c)))

    def test_box_correction_does_not_mutate_input(self):
        self.check = NightVerifier(Scores((1, 1, 1, 2, -1, 0, 0, 0)))
        obj = dict(self.bike, bbox_xyxy=[2, 10, 47, 90])
        (d,) = self.keep(obj)
        self.assertEqual(d["bbox_xyxy"][0], 0)
        self.assertEqual(obj["bbox_xyxy"][0], 2)
        self.assertEqual(d["confidence"], obj["confidence"])
        self.assertEqual(d.keys(), obj.keys())

    def test_nonfinite_output(self):
        self.check = NightVerifier(Scores((1, 1, 1, np.nan, 0, 0, 0, 0)))
        with self.assertRaisesRegex(ValueError, "Invalid night verifier output"):
            self.keep(self.bike)

    def test_bad_manifest_before_native_load(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "files.json").write_bytes(b"{}")
            with (
                self.assertRaisesRegex(ValueError, "checksum"),
                open_night_verifier(folder, "missing", manifest_sha256="bad"),
            ):
                self.fail("unreachable")

    def test_isolated_verifier_runs_both_precisions_outside_the_app(self):
        module = "roadeye.detection.night_verifier."
        with (
            TemporaryDirectory() as folder,
            patch(module + "load_bridge") as bridge,
            patch(module + "_verified_package") as package,
            patch(module + "IsolatedCoreMLModel") as worker,
        ):
            (Path(folder) / "files.json").write_bytes(b"{}")
            models = [Mock(), Mock()]
            worker.side_effect = models
            with open_night_verifier(
                folder,
                "bridge",
                manifest_sha256=hashlib.sha256(b"{}").hexdigest(),
                isolated=True,
            ):
                bridge.assert_not_called()
                self.assertEqual(
                    [call.args[0].stem for call in package.call_args_list],
                    ["fp16", "fp32"],
                )
                self.assertEqual(worker.call_count, 2)
                for call in worker.call_args_list:
                    self.assertEqual(call.args[2:], ((4, 3 * 128 * 128 + 3), (4, 8), 2))
            for model in models:
                model.close.assert_called_once_with()

    def test_release_first_model_when_second_fails(self):
        module = "roadeye.detection.night_verifier."
        with (
            TemporaryDirectory() as folder,
            patch(module + "load_bridge"),
            patch(module + "_verified_package"),
            patch(module + "CoreMLModel") as ctor,
        ):
            (Path(folder) / "files.json").write_bytes(b"{}")
            first = ctor.return_value
            ctor.side_effect = [first, RuntimeError("load failed")]
            with (
                self.assertRaisesRegex(RuntimeError, "load failed"),
                open_night_verifier(
                    folder, "unused", manifest_sha256=hashlib.sha256(b"{}").hexdigest()
                ),
            ):
                self.fail("unreachable")
            first.close.assert_called_once_with()
