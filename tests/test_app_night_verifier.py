"""Exercise the actual app/verification boundary without Core ML hardware."""

import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from roadeye.app import cli
from roadeye.app.judge import JudgeConfig
from roadeye.app.path_stub import StaticPath
from roadeye.app.pipeline import FrameProcessor
from roadeye.app.risk_stub import NoRisk
from roadeye.app.role2 import NoDistance, Role2Tracking
from roadeye.detection.candidate import load_detector, open_detector
from roadeye.detection.night_verifier import NightVerifier

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PROFILE = CONFIGS / "detection-night-recall-1280-verified.json"


def box(cls, score, coords):
    return {
        "class_id": cls,
        "class_name": ("vehicle", "pedestrian", "motorcycle", "bicycle")[cls],
        "confidence": score,
        "bbox_xyxy": coords,
    }


class VerifiedAppTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((300, 500, 3), np.uint8)
        self.bike = box(3, 0.003, [125, 110, 170, 190])
        self.truck = box(0, 0.95, [100, 10, 260, 200])
        self.part = box(2, 0.45, [125, 150, 180, 193])
        self.model = Mock()
        self.model.predict.return_value = np.tile(
            np.array([1, 1, 1, 2, 1, 0, 0, 0], dtype=np.float32), (4, 1)
        )
        self.verifier = NightVerifier(self.model)
        self.open_verifier = self.enterContext(
            patch(
                "roadeye.detection.night_verifier.open_night_verifier",
                return_value=nullcontext(self.verifier),
            )
        )
        self.factory = self.enterContext(
            patch("roadeye.detection.coreml.CoreMLDetector")
        )
        self.fast = self.factory.return_value
        self.predict = self.fast.detect_with_lighting
        self.predict.return_value = ([self.bike], 0.10)

    def processor(self, **options):
        detector = load_detector(PROFILE)
        self.addCleanup(detector.close)
        return FrameProcessor(
            detector,
            StaticPath([[0.3, 0.0], [0.7, 0.0], [0.7, 1.0], [0.3, 1.0]]),
            JudgeConfig(),
            NoRisk(),
            **options,
        )

    def process(self, processor, i, video="a.mp4"):
        return processor.process(
            {"video_id": video, "frame_index": i, "timestamp_ms": 33 * i}, self.frame
        )

    def test_recovery_and_refined_coordinates_precede_path_and_role2(self):
        processor = self.processor(role2=Role2Tracking(NoDistance()))
        for i in (0, 1):
            record = self.process(processor, i)
            self.assertEqual(record["detections"], [])
            self.assertEqual(
                record["night_verification"]["reasons"], {"bike_pending_repeat": 1}
            )
        result = self.process(processor, 2)
        self.assertEqual(result["tracking_status"], "ok")
        (bike,) = result["detections"]
        # Before refinement x=147.5 is outside. After refinement x=158.75 is inside.
        self.assertAlmostEqual(bike["bbox_xyxy"][0], 136.25)
        self.assertTrue(bike["in_path"])
        self.assertIsNotNone(bike["track_id"])
        self.assertEqual(self.bike["bbox_xyxy"][0], 125)
        self.assertEqual(self.predict.call_count, 3)

    def test_day_bypasses_verification_and_breaks_history(self):
        processor = self.processor()
        self.process(processor, 0)
        self.process(processor, 1)
        self.predict.return_value = ([self.bike], 0.099)
        self.model.reset_mock()
        result = self.process(processor, 2)
        self.assertFalse(result["night_verification"]["applied"])
        self.assertEqual(result["detections"][0]["bbox_xyxy"], self.bike["bbox_xyxy"])
        self.model.predict.assert_not_called()
        self.predict.return_value = ([self.bike], 0.10)
        self.assertFalse(self.process(processor, 3)["detections"])

    def test_video_change_and_frame_gap_break_history(self):
        proc = self.processor()
        for i, name in [(0, "a"), (1, "a"), (2, "b"), (3, "b"), (5, "b")]:
            self.assertFalse(self.process(proc, i, name)["detections"])

    def test_missing_timestamp_is_an_independent_observation(self):
        proc = self.processor()
        self.process(proc, 0)
        self.process(proc, 1)
        result = proc.process(
            {"video_id": "a.mp4", "frame_index": 2, "timestamp_ms": None}, self.frame
        )
        self.assertEqual(len(result["detections"]), 1)
        self.assertFalse(self.process(proc, 3)["detections"])
        self.assertEqual(len(proc.detector.detect(self.frame)), 1)

    def test_detector_and_verifier_failures_do_not_forward_raw_boxes(self):
        for component in (self.predict, self.model.predict):
            with self.subTest(component=component):
                proc = self.processor()
                for i in (0, 1):
                    self.process(proc, i)
                component.side_effect = RuntimeError("failed")
                with self.assertLogs("roadeye.app", level="WARNING"):
                    record = self.process(proc, 2)
                component.side_effect = None
                self.assertEqual(record["detector_status"], "error")
                self.assertEqual(record["detections"], [])
                self.assertFalse(self.process(proc, 3)["detections"])

    def test_camera_cli_filters_before_tracker_and_closes_models(self):
        self.predict.return_value = ([self.truck, self.part], 0.9)
        args = cli.parse_args(
            [
                "--camera",
                "--app-config",
                str(CONFIGS / "app.toml"),
                "--detection-config",
                str(PROFILE),
                "--device",
                "mps",
            ]
        )
        tracker = Mock()
        tracker.assign.return_value = [7]
        frames = iter(
            [
                (
                    {"video_id": "camera:0", "frame_index": 0, "timestamp_ms": 0},
                    self.frame,
                )
            ]
        )
        with (
            patch.object(cli, "read_camera", return_value=(f for f in frames)),
            patch.object(cli, "_show"),
            patch.object(cli.cv2, "waitKey", return_value=ord("q")),
        ):
            result = cli.run(args, tracker_factory=lambda fps: tracker)
        self.assertEqual(result["inputs"][0]["detector_errors"], 0)
        self.assertEqual([d["class_id"] for d in tracker.assign.call_args.args[0]], [0])
        self.factory.assert_called_once_with(
            CONFIGS / "detection-candidate-night-v2.json",
            night_recall=True,
            fast_recall=True,
        )
        self.fast.close.assert_called_once_with()

    def test_camera_handles_verifier_timeout_and_still_accepts_quit(self):
        self.model.predict.side_effect = TimeoutError("verifier timed out")
        args = cli.parse_args(
            [
                "--camera",
                "--app-config",
                str(CONFIGS / "app.toml"),
                "--detection-config",
                str(PROFILE),
            ]
        )
        identity = {"video_id": "camera:0", "frame_index": 0, "timestamp_ms": 0}
        frames = ((identity, self.frame) for _ in range(2))
        with (
            patch.object(cli, "read_camera", return_value=frames),
            patch.object(cli, "render_frame", wraps=cli.render_frame) as render,
            patch.object(cli, "_show") as show,
            patch.object(cli.cv2, "waitKey", return_value=ord("q")),
            self.assertLogs("roadeye.app", level="WARNING"),
        ):
            result = cli.run(args)
        self.assertTrue(self.open_verifier.call_args.kwargs["isolated"])
        self.assertEqual(result["inputs"][0]["detector_errors"], 1)
        show.assert_called_once()
        record = render.call_args.args[1]
        self.assertEqual(record["detector_status"], "error")
        self.assertEqual(record["detections"], [])

    def test_cli_releases_verifier_on_first_interrupted_fast_close(self):
        resource = MagicMock()
        self.open_verifier.return_value = resource
        self.fast.close.side_effect = [KeyboardInterrupt, None]
        with self.assertRaises(KeyboardInterrupt), open_detector(PROFILE) as detector:
            pass

        resource.__exit__.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            detector.detect(self.frame)
        self.predict.assert_not_called()

        detector.close()
        self.assertEqual(self.fast.close.call_count, 2)
        resource.__exit__.assert_called_once()

    def test_verifier_load_failure_never_falls_back_to_fast(self):
        self.open_verifier.side_effect = ValueError("checksum mismatch")
        with (
            patch.dict(os.environ, ROADEYE_VERIFIER_MANIFEST_SHA256="a" * 64),
            self.assertRaisesRegex(ValueError, "checksum mismatch"),
        ):
            load_detector(PROFILE)
        self.assertEqual(
            self.open_verifier.call_args.kwargs["manifest_sha256"], "a" * 64
        )
        self.factory.assert_not_called()

    def test_verifier_is_released_if_fast_fails_to_open(self):
        resource = MagicMock()
        self.open_verifier.return_value = resource
        self.factory.side_effect = RuntimeError("fast model missing")
        with self.assertRaisesRegex(RuntimeError, "fast model missing"):
            load_detector(PROFILE)
        resource.__exit__.assert_called_once()

    def test_verified_requires_1280_base_and_supported_device(self):
        with self.assertRaises(ValueError):
            load_detector(PROFILE, device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "invalid.json"
            settings = json.loads(PROFILE.read_text())
            for change in (
                {"base": "detection-candidate-night-v2.json"},
                {"extra": 1},
                {"profile": None},
            ):
                profile.write_text(json.dumps(settings | change))
                with self.assertRaisesRegex(ValueError, "unknown Core ML profile"):
                    load_detector(profile)
        self.open_verifier.assert_not_called()
