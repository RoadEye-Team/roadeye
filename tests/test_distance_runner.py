import errno
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from roadeye.distance import HeightPriorDistance, estimate_distance
from roadeye.distance._output import _require_private_staging
from roadeye.distance._output import write_output as _write_output
from roadeye.tracking import FrameContext, FrameDelivery, optical_distance_batch
from roadeye.tracking.contract import Observation

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "distance-kitti-0011.toml"
SAMPLE = {"class_id": 0, "bbox_xyxy": [100, 140, 160, 240]}
SETTINGS = {
    "width": 1242,
    "height": 375,
    "fy_px": 721.5377,
    "height_priors_m": {0: 1.5012235},
}


class DistanceRunnerTests(unittest.TestCase):
    def setUp(self):
        self.source = HeightPriorDistance.from_config(CONFIG)

    def test_uses_the_0011_calibration_and_class_profile(self):
        self.assertEqual(self.source.calibration_id, "kitti_tracking_0011_p2")
        self.assertEqual(self.source.method_id, "role1_bbox_height_v1")
        for class_id, height in ((0, 1.5012235), (1, 1.720672), (3, 1.7333005)):
            with self.subTest(class_id=class_id):
                ctx = FrameContext("test", "clip.mp4", 0, 0, 0)
                row = self.source.measure(ctx, [{**SAMPLE, "class_id": class_id}])[
                    "distances"
                ][0]
                self.assertEqual(row["distance_m"], 721.5377 * height / 100)
                self.assertTrue(row["valid"])
                self.assertIsNone(row["reason"])

    def test_invalid_detections_return_null_and_reason(self):
        cases = [
            ({"bbox_xyxy": [100, 140, float("nan"), 240]}, "invalid_bbox"),
            ({"bbox_xyxy": [100, 140, 160, 140]}, "invalid_bbox"),
            ({"bbox_xyxy": [100, 140, 160, 376]}, "invalid_bbox"),
            ({"bbox_xyxy": [100, 1, 160, 100]}, "vertical_frame_boundary"),
            ({"bbox_xyxy": [100, 140, 160, 374]}, "vertical_frame_boundary"),
            ({"severely_truncated": True}, "severe_truncation"),
            ({"class_id": 2}, "missing_class_height"),
        ]
        for update, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(
                    estimate_distance({**SAMPLE, **update}, **SETTINGS),
                    {"distance_m": None, "valid": False, "reason": reason},
                )

    def test_invalid_settings_fail_with_their_own_reason(self):
        for update, reason in (
            ({"height": 0}, "invalid_frame_size"),
            ({"boundary_guard_px": -1}, "invalid_boundary_guard"),
            ({"fy_px": float("inf")}, "missing_or_invalid_fy"),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(
                    estimate_distance(SAMPLE, **{**SETTINGS, **update})["reason"],
                    reason,
                )

    def test_one_response_per_current_box_without_mutating_requests(self):
        detections = [
            {
                **SAMPLE,
                "detection_index": 1,
                "detection_id": "far",
                "detection_token": "far-token",
            },
            {
                **SAMPLE,
                "bbox_xyxy": [100, 140, 160, 340],
                "detection_index": 0,
                "detection_token": "near-token",
            },
            {**SAMPLE, "class_id": 2, "detection_token": "unmeasurable"},
        ]
        original = deepcopy(detections)
        ctx = FrameContext("test", "clip.mp4", 2, 13, 1300)
        actual = self.source.measure(ctx, detections)
        far, near, invalid = actual["distances"]
        self.assertEqual(
            (actual["video_id"], actual["frame_index"], actual["timestamp_ms"]),
            ("clip.mp4", 13, 1300),
        )
        self.assertEqual(
            [x["detection_index"] for x in (far, near, invalid)], [1, 0, 2]
        )
        self.assertEqual(
            (far["detection_id"], far["detection_token"]), ("far", "far-token")
        )
        self.assertEqual(near["detection_token"], "near-token")
        self.assertAlmostEqual(far["distance_m"], near["distance_m"] * 2)
        self.assertEqual(
            (invalid["distance_m"], invalid["reason"]), (None, "missing_class_height")
        )
        self.assertEqual(detections, original)

    def test_empty_frame_and_unknown_timestamp(self):
        ctx = FrameContext("test", "image.png", 0, 0, None)
        result = self.source.measure(ctx, [])
        self.assertEqual(result["distances"], [])
        self.assertIsNone(result["timestamp_ms"])

    def test_tracking_receives_optical_depth_and_invalid_reason(self):
        ctx = FrameContext("test", "clip.mp4", 0, 0, 0)
        requests = [
            {**SAMPLE, "class_name": "vehicle", "confidence": 0.9},
            {
                "class_id": 2,
                "class_name": "motorcycle",
                "confidence": 0.8,
                "bbox_xyxy": [400, 150, 450, 250],
            },
        ]
        for index, request in enumerate(requests):
            request["detection_index"] = index
            request["detection_token"] = Observation.capture(
                ctx, index, request
            ).detection_token
        response = self.source.measure(ctx, requests)
        batch = optical_distance_batch(
            ctx,
            requests,
            response,
            method_id=self.source.method_id,
            calibration_id=self.source.calibration_id,
        )
        delivery = FrameDelivery("test", "clip.mp4", 0)
        self.assertEqual(delivery.accept(ctx, requests, batch), "accepted")
        vehicle, motorcycle = delivery.view(ctx, 0)["objects"]
        self.assertEqual(vehicle["distance"]["range_ref"], "camera_optical_z")
        self.assertEqual(vehicle["distance"]["distance_m"], 721.5377 * 1.5012235 / 100)
        self.assertIsNone(vehicle["closing_speed_mps"])
        self.assertIsNone(motorcycle["distance"])
        self.assertEqual(motorcycle["distance_reason"], "missing_class_height")

    def test_bad_camera_config_is_rejected_before_use(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "invalid.toml"
            path.write_text(
                CONFIG.read_text(encoding="utf-8").replace(
                    "fy_px = 721.5377", "fy_px = 0"
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "invalid distance config.*fy_px"):
                HeightPriorDistance.from_config(path)


class DistanceCliTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.input = self.root / "boxes.jsonl"
        self.output = self.root / "distances.jsonl"

    def run_cli(self):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "roadeye.distance",
                "--config",
                str(CONFIG),
                "--detections",
                str(self.input),
                "--out",
                str(self.output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_preserves_sparse_frame_order_and_invalid_box_does_not_block_valid_box(
        self,
    ):
        inputs = [
            {
                "video_id": "clip.mp4",
                "frame_index": 25,
                "detections": [{**SAMPLE, "bbox_xyxy": []}, SAMPLE],
            },
            {
                "video_id": "clip.mp4",
                "frame_index": 1,
                "timestamp_ms": 100,
                "detections": [],
            },
        ]
        self.input.write_text(
            "\n".join(map(json.dumps, inputs)) + "\n", encoding="utf-8-sig"
        )
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        first, second = map(
            json.loads, self.output.read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual((first["frame_index"], second["frame_index"]), (25, 1))
        self.assertIsNone(first["timestamp_ms"])
        self.assertEqual(first["distances"][0]["reason"], "invalid_bbox")
        self.assertTrue(first["distances"][1]["valid"])
        self.assertEqual(second["distances"], [])

    def test_rejects_duplicate_frames_before_writing_output(self):
        line = '{"video_id":"clip.mp4","frame_index":0,"detections":[]}\n'
        self.input.write_text(line * 2, encoding="utf-8")
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("repeated video_id and frame_index", result.stderr)
        self.assertFalse(self.output.exists())

    def test_does_not_replace_an_existing_output(self):
        self.input.write_text(
            '{"video_id":"clip.mp4","frame_index":0,"detections":[]}\n',
            encoding="utf-8",
        )
        self.output.write_text("existing", encoding="utf-8")
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing")

    def test_interrupted_write_leaves_no_output_and_same_path_can_be_retried(self):
        def interrupted_lines():
            yield '{"frame_index":0}'
            self.assertFalse(self.output.exists())
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            _write_output(self.output, interrupted_lines())
        self.assertEqual(list(self.root.iterdir()), [])

        self.input.write_text(
            '{"video_id":"clip.mp4","frame_index":0,"detections":[]}\n',
            encoding="utf-8",
        )
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.output.read_text())["frame_index"], 0)

    def test_failed_disk_sync_leaves_no_output(self):
        with (
            patch(
                "roadeye.distance._output.os.fsync", side_effect=OSError("disk full")
            ),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            _write_output(self.output, ['{"frame_index":0}'])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_other_writer_wins_if_destination_appears_during_staging(self):
        def competing_lines():
            yield '{"frame_index":0}'
            self.output.write_bytes(b"already published\n")
            yield '{"frame_index":1}'

        with self.assertRaises(FileExistsError):
            _write_output(self.output, competing_lines())
        self.assertEqual(self.output.read_bytes(), b"already published\n")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS exclusive rename")
    def test_native_rename_publishes_without_hard_links(self):
        with patch(
            "roadeye.distance._output.os.link",
            side_effect=OSError(errno.ENOTSUP, "hard links unavailable"),
        ) as link:
            _write_output(self.output, ['{"frame_index":0}'])

        link.assert_not_called()
        self.assertEqual(self.output.read_bytes(), b'{"frame_index":0}\n')
        self.assertEqual(list(self.root.iterdir()), [self.output])

    @unittest.skipIf(os.name == "nt", "Windows uses non-overwriting rename")
    def test_hard_links_are_a_fallback_when_exclusive_rename_is_unavailable(self):
        with (
            patch("roadeye.distance._output._try_exclusive_rename", return_value=False),
            patch("roadeye.distance._output.os.link", wraps=os.link) as link,
        ):
            _write_output(self.output, ['{"frame_index":0}'])
            self.assertEqual(link.call_args.args, ("result.jsonl", self.output.name))
            self.assertIsInstance(link.call_args.kwargs["src_dir_fd"], int)
            self.assertIsInstance(link.call_args.kwargs["dst_dir_fd"], int)
            with self.assertRaises(FileExistsError):
                _write_output(self.output, ['{"frame_index":1}'])

        self.assertEqual(self.output.read_bytes(), b'{"frame_index":0}\n')
        self.assertEqual(list(self.root.iterdir()), [self.output])

    @unittest.skipIf(os.name == "nt", "requires POSIX directory permissions")
    def test_staging_validation_rejects_group_access(self):
        staging = self.root / "shared-staging"
        staging.mkdir()
        staging.chmod(0o750)
        fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with self.assertRaisesRegex(PermissionError, "not private"):
                _require_private_staging(fd, staging)
        finally:
            os.close(fd)

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS ACL checks")
    def test_staging_validation_rejects_an_inherited_acl(self):
        staging = self.root / "staging"
        staging.mkdir(mode=0o700)
        fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with (
                patch("roadeye.distance._output.ctypes.CDLL") as libc,
                self.assertRaisesRegex(PermissionError, "inherited an ACL"),
            ):
                libc.return_value.acl_get_fd_np.return_value = 1
                _require_private_staging(fd, staging)
            libc.return_value.acl_free.assert_called_once()
        finally:
            os.close(fd)

    @unittest.skipIf(os.name == "nt", "Windows uses non-overwriting rename")
    def test_unsupported_volume_reports_why_output_was_not_published(self):
        with (
            patch("roadeye.distance._output._try_exclusive_rename", return_value=False),
            patch(
                "roadeye.distance._output.os.link",
                side_effect=OSError(errno.EOPNOTSUPP, "hard links unavailable"),
            ),
            self.assertRaisesRegex(OSError, "exclusive rename or hard links"),
        ):
            _write_output(self.output, ['{"frame_index":0}'])
        self.assertEqual(list(self.root.iterdir()), [])

    @unittest.skipIf(os.name == "nt", "Windows stages an exclusive file handle")
    def test_cleanup_failure_after_publication_leaves_successful_output(self):
        warnings = io.StringIO()
        with (
            patch(
                "roadeye.distance._output.os.rmdir",
                side_effect=PermissionError("cleanup denied"),
            ),
            redirect_stderr(warnings),
        ):
            _write_output(self.output, ['{"frame_index":0}'])

        self.assertEqual(self.output.read_bytes(), b'{"frame_index":0}\n')
        (staging,) = self.root.glob(".roadeye-distance-*")
        self.assertIn(str(staging), warnings.getvalue())
        self.assertIn("cleanup denied", warnings.getvalue())

    @unittest.skipIf(os.name == "nt", "Windows stages an exclusive file handle")
    def test_cleanup_failure_preserves_error_before_publication(self):
        with (
            patch(
                "roadeye.distance._output.os.rmdir",
                side_effect=PermissionError("cleanup denied"),
            ),
            patch(
                "roadeye.distance._output.os.fsync", side_effect=OSError("disk full")
            ),
            redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            _write_output(self.output, ['{"frame_index":0}'])
        self.assertFalse(self.output.exists())
