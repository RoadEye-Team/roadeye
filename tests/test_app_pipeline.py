import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import DEFAULT, Mock, patch

import cv2
import numpy as np

from roadeye.app import cli
from roadeye.app.cli import parse_args, run
from roadeye.app.judge import JudgeConfig
from roadeye.app.path_stub import FallbackPath, NoPath, StaticPath
from roadeye.app.pipeline import FrameProcessor
from roadeye.app.render import draw_camera_status, render_frame
from roadeye.app.risk_stub import NoRisk
from roadeye.app.source import SourceStats, read_camera, read_video

CONFIG = Path(__file__).resolve().parents[1] / "configs/app.toml"
# 200x100 프레임에서 x 60~140 (아래), y 50 위로 좁아지는 사다리꼴
RATIO = [[0.3, 1.0], [0.45, 0.5], [0.55, 0.5], [0.7, 1.0]]


def detection(class_id, bbox, confidence=0.9):
    names = ["vehicle", "pedestrian", "motorcycle", "bicycle"]
    return {
        "class_id": class_id,
        "class_name": names[class_id],
        "confidence": confidence,
        "bbox_xyxy": [float(v) for v in bbox],
    }


class FakeDetector:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.frames = []

    def detect(self, frame):
        self.frames.append(frame.copy())
        result = self.outputs.pop(0) if self.outputs else []
        if isinstance(result, Exception):
            raise result
        return result


class FakeTracker:
    def __init__(self, fps=30.0):
        self.calls = 0

    def assign(self, detections):
        self.calls += 1
        return list(range(1, len(detections) + 1))


class RecordingRisk(NoRisk):
    def __init__(self):
        self.calls = []

    def update(self, track_id, timestamp_ms, bbox_xyxy, image_hw):
        self.calls.append(track_id)
        return 1.2, "high"


IDENTITY = {"video_id": "sample.mp4", "frame_index": 3, "timestamp_ms": 200.0}


class FrameProcessorTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((100, 200, 3), 50, dtype=np.uint8)

    def processor(self, outputs, path=None, risk=None, tracker=None):
        return FrameProcessor(
            FakeDetector(outputs),
            path or StaticPath(RATIO),
            JudgeConfig(edge_margin_px=5),
            risk or NoRisk(),
            tracker,
        )

    def test_record_fields_and_judgement(self):
        inside = detection(0, [80, 60, 120, 95])
        outside = detection(1, [10, 60, 30, 95])
        cut = detection(0, [100, 40, 198, 99])
        before = self.frame.copy()
        record = self.processor(
            [[inside, outside, cut]], tracker=FakeTracker()
        ).process(IDENTITY, self.frame)
        np.testing.assert_array_equal(self.frame, before)
        self.assertEqual(
            {k: record[k] for k in ("video_id", "frame_index", "timestamp_ms")},
            IDENTITY,
        )
        self.assertEqual((record["img_w"], record["img_h"]), (200, 100))
        self.assertEqual(record["detector_status"], "ok")
        self.assertEqual(record["path"]["status"], "ok")
        objs = record["detections"]
        self.assertEqual([o["in_path"] for o in objs], [True, False, False])
        self.assertEqual(
            [o["in_path_reason"] for o in objs], ["inside", "outside", "edge_cut"]
        )
        self.assertEqual(
            [o["display"] for o in objs], ["in_path", "out_of_path", "out_of_path"]
        )
        self.assertEqual([o["track_id"] for o in objs], [1, 2, 3])
        self.assertEqual(objs[0]["bbox_xyxy"], inside["bbox_xyxy"])
        self.assertIsInstance(record["proc_ms"], float)
        self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)

    def test_unknown_path_is_gray_not_judged(self):
        objs = [detection(0, [80, 60, 120, 95]), detection(1, [1, 60, 30, 95])]
        record = self.processor([objs], path=NoPath()).process(IDENTITY, self.frame)
        self.assertEqual(record["path"]["status"], "unavailable")
        self.assertEqual([o["in_path"] for o in record["detections"]], [None, None])
        self.assertEqual(
            [o["display"] for o in record["detections"]],
            ["path_unknown", "path_unknown"],
        )

    def test_lane_failure_falls_back_to_static_trapezoid(self):
        # 차로 모듈이 실패하면 기본 사다리꼴(RATIO) 안은 녹색, 밖은 회색
        objs = [detection(0, [80, 60, 120, 95]), detection(1, [150, 60, 180, 95])]
        risk = RecordingRisk()
        path = FallbackPath(NoPath(), StaticPath(RATIO))
        record = self.processor(
            [objs], path=path, risk=risk, tracker=FakeTracker()
        ).process(IDENTITY, self.frame)
        self.assertEqual(
            (record["path"]["status"], record["path"]["reason"]),
            ("unavailable", "no_lane_detected"),
        )
        self.assertEqual(len(record["path"]["fallback_polygon"]), 4)
        self.assertEqual([o["in_path"] for o in record["detections"]], [True, False])
        # 사다리꼴 안 객체만 위험도를 계산해 색을 덮어쓴다 (RecordingRisk는 high)
        self.assertEqual(risk.calls, [1])
        self.assertEqual(
            [o["display"] for o in record["detections"]], ["danger", "out_of_path"]
        )

    def test_lane_ok_keeps_lane_polygon_without_fallback(self):
        objs = [detection(0, [80, 60, 120, 95])]
        path = FallbackPath(StaticPath(RATIO), StaticPath([[0, 0], [1, 0], [0, 1]]))
        record = self.processor([objs], path=path).process(IDENTITY, self.frame)
        self.assertIsNone(record["path"]["fallback_polygon"])
        self.assertEqual(record["detections"][0]["in_path"], True)

    def test_lane_module_error_also_falls_back(self):
        class Broken(NoPath):
            def estimate(self, frame, frame_index, timestamp_ms):
                raise RuntimeError("onnx")

        objs = [detection(0, [80, 60, 120, 95])]
        path = FallbackPath(Broken(), StaticPath(RATIO))
        with self.assertLogs("roadeye.app.path_stub", "WARNING"):
            record = self.processor([objs], path=path).process(IDENTITY, self.frame)
        self.assertEqual(record["path"]["reason"], "path_error: RuntimeError")
        self.assertEqual(record["detections"][0]["display"], "in_path")

    def test_detector_error_is_recorded_and_not_raised(self):
        record = self.processor([RuntimeError("boom")]).process(IDENTITY, self.frame)
        self.assertEqual(record["detector_status"], "error")
        self.assertEqual(record["detections"], [])
        self.assertIn("RuntimeError", record["detector_error"])

    def test_empty_detections(self):
        record = self.processor([[]]).process(IDENTITY, self.frame)
        self.assertEqual(record["detections"], [])
        self.assertEqual(record["detector_status"], "ok")

    def test_risk_only_for_tracked_objects_not_out_of_path(self):
        risk = RecordingRisk()
        objs = [detection(0, [80, 60, 120, 95]), detection(1, [10, 60, 30, 95])]
        record = self.processor([objs], risk=risk, tracker=FakeTracker()).process(
            IDENTITY, self.frame
        )
        self.assertEqual(risk.calls, [1])
        first, second = record["detections"]
        self.assertEqual(
            (first["risk"], first["ttc_s"], first["display"]), ("high", 1.2, "danger")
        )
        self.assertEqual((second["risk"], second["display"]), (None, "out_of_path"))

    def test_app_tracker_mode_keeps_same_ttc_fields(self):
        # 모드와 상관없이 JSONL 객체 필드 구성이 같다 (값은 null)
        record = self.processor(
            [[detection(0, [80, 60, 120, 95])]], tracker=FakeTracker()
        ).process(IDENTITY, self.frame)
        obj = record["detections"][0]
        for key in (
            "distance_m",
            "speed_status",
            "closing_speed_mps",
            "diagnostic_closing_speed_mps",
            "ttc_s",
            "risk",
            "ttc_reason",
            "ttc_speed_source",
        ):
            self.assertIn(key, obj)
        self.assertEqual(obj["ttc_reason"], "tracker_without_ttc")
        self.assertEqual(record["tracking_status"], "app_tracker")

    def test_render_does_not_modify_input(self):
        record = self.processor([[detection(0, [80, 60, 120, 95])]]).process(
            IDENTITY, self.frame
        )
        before = self.frame.copy()
        canvas = render_frame(self.frame, record)
        np.testing.assert_array_equal(self.frame, before)
        self.assertEqual(canvas.shape, self.frame.shape)
        self.assertFalse(np.array_equal(canvas, self.frame))


class FakeCapture:
    """POS_MSEC가 첫 프레임 33ms에서 시작하고 한 프레임은 시각이 멈추는 영상."""

    def __init__(self, times_ms, declared, opened=True):
        self.times = list(times_ms)
        self.declared = declared
        self.opened = opened
        self.index = -1
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self.declared
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.times[self.index]
        raise AssertionError(prop)

    def read(self):
        self.index += 1
        if self.index >= len(self.times):
            return False, None
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class SourceTests(unittest.TestCase):
    def read(self, capture):
        stats = SourceStats(kind="video", path="drive.mp4")
        frames = list(read_video(Path("drive.mp4"), stats, lambda _: capture))
        return [identity for identity, _ in frames], stats

    def test_identity_from_decoder_time(self):
        capture = FakeCapture([33.0, 66.0, 66.0, 132.0], declared=4)
        ids, stats = self.read(capture)
        self.assertEqual([i["video_id"] for i in ids], ["drive.mp4"] * 4)
        self.assertEqual([i["frame_index"] for i in ids], [0, 1, 2, 3])
        self.assertEqual([i["timestamp_ms"] for i in ids], [0.0, 33.0, None, 99.0])
        self.assertEqual(stats.end_reason, "end_of_stream")
        self.assertEqual(
            (stats.frames_read, stats.null_timestamps, stats.fps), (4, 1, 30.0)
        )
        self.assertTrue(capture.released)

    def test_early_stop_is_recorded(self):
        ids, stats = self.read(FakeCapture([0.0, 40.0], declared=10))
        self.assertEqual(len(ids), 2)
        self.assertEqual(stats.end_reason, "read_stopped")
        self.assertIn("frame 2", stats.error)

    def test_unknown_frame_count(self):
        _, stats = self.read(FakeCapture([0.0], declared=0))
        self.assertEqual(stats.end_reason, "end_unverified")

    def test_recorded_time_never_goes_backward(self):
        # 디코더 시각이 90으로 되돌아간 뒤 120은 이미 기록한 133보다 이르므로 null.
        # 33 다음에 20을 쓰면 위험도 계산의 시간 순서가 깨진다.
        ids, stats = self.read(FakeCapture([100.0, 133.0, 90.0, 120.0, 150.0], 5))
        self.assertEqual(
            [i["timestamp_ms"] for i in ids], [0.0, 33.0, None, None, 50.0]
        )
        self.assertEqual(stats.null_timestamps, 2)

    def test_open_failure(self):
        capture = FakeCapture([], declared=0, opened=False)
        ids, stats = self.read(capture)
        self.assertEqual(ids, [])
        self.assertEqual(stats.end_reason, "open_failed")
        self.assertTrue(capture.released)


class CameraTests(unittest.TestCase):
    def test_camera_arguments(self):
        args = parse_args(["--camera"])
        self.assertEqual(args.camera, 0)
        self.assertEqual(args.fps, 15)
        self.assertIsNone(args.input)
        self.assertIsNone(args.out)
        self.assertEqual(args.detection_config, Path("configs/detection-final.toml"))
        file_args = parse_args(["--input", "x.mp4", "--out", "out"])
        self.assertFalse(hasattr(file_args, "fps"))
        for argv in (
            ["--camera", "-1"],
            ["--camera", "--input", "x.mp4"],
            ["--camera", "--out", "out"],
            ["--camera", "--fps", "0"],
            ["--camera", "--fps", "-1"],
            ["--input", "x.mp4"],
            ["--out", "out"],
            ["--input", "x.mp4", "--out", "out", "--fps", "20"],
        ):
            with self.subTest(argv=argv), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_live_run_uses_requested_fps_and_no_file_outputs(self):
        args = parse_args(["--camera", "2", "--fps", "20", "--app-config", str(CONFIG)])
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = True, frame
        simulated_time = 1.0
        inference_times = []
        inference_durations = iter([0.02, 0.12, 0.02, 0.02])

        def sleep(seconds):
            nonlocal simulated_time
            simulated_time += seconds

        def detect(_):
            inference_times.append(simulated_time)
            sleep(next(inference_durations))
            return []

        def draw_frame(*args, **kwargs):
            sleep(0.005)
            return render_frame(*args, **kwargs)

        detector = Mock(detect=Mock(side_effect=detect))
        tracker_factory = Mock(return_value=FakeTracker())
        clock = Mock(monotonic=lambda: simulated_time, sleep=sleep)
        with (
            patch(
                "roadeye.app.source.cv2.VideoCapture", return_value=capture
            ) as open_capture,
            patch.object(cli.cv2, "waitKey", side_effect=[-1, -1, -1, ord("q")]),
            patch.object(cli, "_show") as show,
            patch.object(cli, "render_frame", side_effect=draw_frame),
            patch.object(cli, "draw_camera_status", wraps=draw_camera_status) as status,
            patch.object(cli, "time", clock),
            patch.multiple(
                cli,
                list_inputs=DEFAULT,
                JsonlWriter=DEFAULT,
                VideoOverlayWriter=DEFAULT,
                CaseCollector=DEFAULT,
                write_run=DEFAULT,
                write_image=DEFAULT,
            ) as file_io,
        ):
            result = run(args, detector=detector, tracker_factory=tracker_factory)

        open_capture.assert_called_once_with(2, cv2.CAP_AVFOUNDATION)
        capture.release.assert_called_once()
        tracker_factory.assert_called_once_with(20)
        for operation in file_io.values():
            operation.assert_not_called()
        self.assertEqual(show.call_count, 4)
        self.assertEqual(result["status"], "stopped_by_user")
        self.assertEqual(result["inputs"][0]["fps"], 20)
        self.assertEqual(result["inputs"][0]["frames_read"], 4)
        np.testing.assert_allclose(np.diff(inference_times), [0.05, 0.125, 0.05])
        metrics = status.call_args.kwargs
        self.assertEqual(metrics["path_mode"], "static")
        self.assertEqual(metrics["target_fps"], 20)
        self.assertAlmostEqual(metrics["actual_fps"], 3 / 0.225)
        self.assertAlmostEqual(metrics["processing_ms"], 50)

    def test_camera_status_formats_frame_budget_at_bottom_left(self):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        cases = ((42, "HEADROOM 37%"), (80, "OVER BUDGET 20%"))
        for processing_ms, budget_text in cases:
            with (
                self.subTest(processing_ms=processing_ms),
                patch("roadeye.app.render._label") as label,
            ):
                draw_camera_status(
                    canvas,
                    path_mode="lane",
                    path_status="ok",
                    target_fps=15,
                    actual_fps=14.8,
                    processing_ms=processing_ms,
                )
                _, text, origin, *_ = label.call_args.args
                expected = f"LANE OK | 14.8/15 FPS | {processing_ms}/67 ms | {budget_text}"
                self.assertEqual(text, expected)
                self.assertEqual(origin, (8, 472))

    def test_camera_uses_receipt_timestamps_and_releases_when_read_fails(self):
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.side_effect = [(True, frame), (True, frame), (False, None)]
        with (
            patch("roadeye.app.source.cv2.VideoCapture", return_value=capture),
            patch(
                "roadeye.app.source.monotonic_ns",
                side_effect=[100_000_000, 173_000_000],
            ),
        ):
            frames = read_camera(1)
            first, second = next(frames)[0], next(frames)[0]
            self.assertEqual(
                first,
                {"video_id": "camera:1", "frame_index": 0, "timestamp_ms": 0.0},
            )
            self.assertEqual(second["frame_index"], 1)
            self.assertEqual(second["timestamp_ms"], 73.0)
            with self.assertRaisesRegex(OSError, "stopped delivering frames"):
                next(frames)
        capture.release.assert_called_once()


class RunTests(unittest.TestCase):
    """합성 영상·이미지로 실행 전체(JSONL, 결과 파일, run.json)를 확인한다."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = self.tmp / "inputs"
        self.inputs.mkdir()
        frame = np.full((100, 200, 3), 80, dtype=np.uint8)
        cv2.imwrite(str(self.inputs / "still.png"), frame)
        writer = cv2.VideoWriter(
            str(self.inputs / "clip.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10,
            (200, 100),
        )
        for i in range(5):
            writer.write(np.full((100, 200, 3), i * 40, dtype=np.uint8))
        writer.release()

    def args(self, out, path="static"):
        return Namespace(
            input=self.inputs,
            out=self.tmp / out,
            detection_config=Path("unused.toml"),
            device=None,
            app_config=CONFIG,
            path=path,
            no_track=False,
            show=False,
        )

    def test_default_detector_is_phase2_model(self):
        args = parse_args(["--input", "x.mp4", "--out", "out"])
        self.assertEqual(
            args.detection_config, Path("configs/detection-candidate-night-v2.json")
        )

    def test_detector_is_loaded_with_team_loader_and_device(self):
        args = parse_args(
            ["--input", str(self.inputs), "--out", str(self.tmp / "dev")]
            + ["--detection-config", "configs/detection-candidate-night-v2.json"]
            + ["--device", "cpu", "--app-config", str(CONFIG)]
        )
        with patch(
            "roadeye.detection.candidate.load_detector",
            return_value=FakeDetector([]),
        ) as load:
            run(args, tracker_factory=FakeTracker)
        load.assert_called_once_with(
            Path("configs/detection-candidate-night-v2.json"), device="cpu"
        )

    def test_shutdown_interrupt_is_recorded_after_frame_outputs(self):
        class InterruptedClose(FakeDetector):
            def close(self):
                raise KeyboardInterrupt("during detector shutdown")

        args = self.args("interrupted-close")
        with (
            patch(
                "roadeye.detection.candidate.load_detector",
                return_value=InterruptedClose([]),
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            run(args, tracker_factory=FakeTracker)
        saved = json.loads((args.out / "run.json").read_text("utf-8"))
        self.assertEqual(saved["status"], "failed")
        self.assertIn("during detector shutdown", saved["error"])
        self.assertEqual(len(saved["inputs"]), 2)

    def test_missing_detector_weights_leave_no_output_folder(self):
        args = parse_args(
            ["--input", str(self.inputs), "--out", str(self.tmp / "noweights")]
            + ["--app-config", str(CONFIG)]
        )
        with (
            patch(
                "roadeye.detection.candidate.load_detector",
                side_effect=FileNotFoundError("weights/f1-best.pt"),
            ),
            self.assertRaises(FileNotFoundError),
        ):
            run(args, tracker_factory=FakeTracker)
        self.assertFalse((self.tmp / "noweights").exists())

    def test_folder_run_writes_outputs(self):
        vehicle = detection(0, [80, 60, 120, 99])
        # clip.mp4 5프레임(3번째는 탐지 예외) 다음 still.png
        detector = FakeDetector(
            [[vehicle], [], RuntimeError("x"), [vehicle], [vehicle], [vehicle]]
        )
        with patch.object(cli, "draw_camera_status") as camera_status:
            record = run(
                self.args("out"), detector=detector, tracker_factory=FakeTracker
            )
        camera_status.assert_not_called()
        out = self.tmp / "out"
        self.assertEqual(
            [i["video_id"] for i in record["inputs"]], ["clip.mp4", "still.png"]
        )
        clip, still = record["inputs"]
        self.assertEqual((clip["frames_read"], clip["detector_errors"]), (5, 1))
        self.assertEqual(
            (still["frames_read"], still["end_reason"]), (1, "end_of_stream")
        )
        self.assertIsNotNone(clip["processing_fps"])
        self.assertTrue((out / "clip.mp4" / "overlay.mp4").stat().st_size > 0)
        self.assertTrue((out / "still.png" / "overlay.png").exists())
        rows = [
            json.loads(line)
            for line in (out / "clip.mp4" / "frames.jsonl")
            .read_text("utf-8")
            .splitlines()
        ]
        self.assertEqual([r["frame_index"] for r in rows], [0, 1, 2, 3, 4])
        self.assertEqual(rows[0]["timestamp_ms"], 0.0)
        self.assertEqual(rows[1]["detections"], [])
        self.assertEqual(rows[2]["detector_status"], "error")
        self.assertEqual(rows[0]["detections"][0]["in_path"], True)
        image_rows = (
            (out / "still.png" / "frames.jsonl").read_text("utf-8").splitlines()
        )
        image = json.loads(image_rows[0])
        self.assertEqual((image["video_id"], image["frame_index"]), ("still.png", 0))
        self.assertIsNone(image["timestamp_ms"])
        saved = json.loads((out / "run.json").read_text("utf-8"))
        self.assertEqual(saved["timestamp_source"], record["timestamp_source"])
        self.assertEqual(len(saved["inputs"]), 2)
        self.assertEqual(saved["status"], "completed")
        # 탐지 예외 1구간(2번), 빈 프레임·예외로 사라졌다 3번에 돌아온 ID 1
        self.assertEqual(clip["cases"], {"detector_error": 1, "detection_gap": 1})
        self.assertEqual(still["cases"], {})
        cases = (out / "clip.mp4" / "cases.jsonl").read_text("utf-8").splitlines()
        self.assertEqual(len(cases), 2)

    def test_role2_mode_is_default_and_records_ttc_fields(self):
        args = self.args("role2")
        args.tracker = "role2"
        vehicle = detection(0, [80, 60, 120, 99])
        record = run(args, detector=FakeDetector([[vehicle]] * 6))
        self.assertEqual((record["tracker"], record["risk_provider"]), ("role2", "ttc"))
        self.assertEqual(record["ttc"]["distance_source"], "NoDistance")
        self.assertTrue(record["ttc"]["use_diagnostic_speed"])
        self.assertTrue(record["ttc"]["diagnostic_continuity"])
        rows = [
            json.loads(line)
            for line in (self.tmp / "role2" / "clip.mp4" / "frames.jsonl")
            .read_text("utf-8")
            .splitlines()
        ]
        obj = rows[-1]["detections"][0]
        self.assertIsNotNone(obj["track_id"])
        self.assertEqual(rows[-1]["tracking_status"], "ok")
        # 고정된 박스와 무늬 없는 영상은 접근을 관측할 수 없다.
        self.assertEqual(
            (obj["ttc_s"], obj["risk"], obj["display"]), (None, None, "in_path")
        )
        self.assertIsNotNone(obj["ttc_reason"])
        self.assertEqual(parse_args(["--input", "x", "--out", "y"]).tracker, "role2")

    def test_role1_distance_needs_config_and_is_recorded(self):
        from roadeye.app.cli import _make_role2, _ttc_record

        args = parse_args(["--input", "x", "--out", "y", "--distance", "role1"])
        with self.assertRaisesRegex(ValueError, "--distance-config"):
            _make_role2(args)
        config = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "distance-blackbox-1080p-assumed.toml"
        )
        args.distance_config = config
        record = _ttc_record(_make_role2(args), args)
        self.assertEqual(record["distance_source"], "Role1Distance")
        self.assertEqual(record["distance_method"], "role1_bbox_height_v1")
        self.assertEqual(
            record["distance_calibration"], "blackbox_1080p_assumed_hfov100"
        )
        self.assertEqual(len(record["distance_config"]["sha256"]), 64)

    def test_run_record_is_written_when_run_fails(self):
        class BrokenTracker(FakeTracker):
            def assign(self, detections):
                raise KeyboardInterrupt

        detector = FakeDetector([[detection(0, [80, 60, 120, 99])]])
        with self.assertRaises(KeyboardInterrupt):
            run(self.args("broken"), detector=detector, tracker_factory=BrokenTracker)
        saved = json.loads((self.tmp / "broken" / "run.json").read_text("utf-8"))
        self.assertEqual(saved["status"], "failed")
        self.assertIn("KeyboardInterrupt", saved["error"])
        self.assertEqual(saved["inputs"], [])

    def test_refuses_non_empty_output(self):
        out = self.tmp / "busy"
        out.mkdir()
        (out / "keep.txt").write_text("x")
        with self.assertRaises(FileExistsError):
            run(
                self.args("busy"),
                detector=FakeDetector([]),
                tracker_factory=FakeTracker,
            )


if __name__ == "__main__":
    unittest.main()
