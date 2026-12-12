"""2번 추적·속도 모듈 연결과 TTC 판정 (임시 거리 입력)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from roadeye.app.judge import JudgeConfig
from roadeye.app.path_stub import StaticPath
from roadeye.app.pipeline import FrameProcessor
from roadeye.app.risk_stub import NoRisk
from roadeye.app.role2 import (
    NoDistance,
    ReplayDistance,
    Role1Distance,
    Role2Tracking,
)
from roadeye.app.ttc import TtcConfig
from roadeye.tracking import FrameContext, optical_distance_batch
from roadeye.tracking.contract import Observation

# 200x100 프레임 가운데 사다리꼴
RATIO = [[0.3, 1.0], [0.45, 0.5], [0.55, 0.5], [0.7, 1.0]]
DEFINITION = "camera_optical_axis_depth_at_object_bottom_center_approximation"


def vehicle(x1, y1, x2, y2):
    return {
        "class_id": 0,
        "class_name": "vehicle",
        "confidence": 0.9,
        "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
    }


class ScriptedDetector:
    def __init__(self, frames):
        self.frames = list(frames)

    def detect(self, frame):
        return self.frames.pop(0)


class FixedDistances:
    """1번 응답 형식으로 프레임마다 정해 둔 거리(m)를 돌려주는 임시 입력."""

    method_id = "test_fixed"
    calibration_id = "test"

    def __init__(self, metres_by_frame):
        self.metres = metres_by_frame

    def measure(self, context, detections):
        value = self.metres[context.frame_index]
        return {
            "video_id": context.video_id,
            "frame_index": context.frame_index,
            "timestamp_ms": context.timestamp_ms,
            "distance_definition": DEFINITION,
            "unit": "m",
            "distances": [
                {
                    "detection_index": det["detection_index"],
                    "detection_token": det["detection_token"],
                    "detection_id": None,
                    "class_id": det["class_id"],
                    "distance_m": value,
                    "valid": True,
                    "reason": None,
                }
                for det in detections
            ],
        }


def run_frames(role2, boxes_by_frame, step_ms=100):
    processor = FrameProcessor(
        ScriptedDetector(boxes_by_frame),
        StaticPath(RATIO),
        JudgeConfig(edge_margin_px=5),
        NoRisk(),
        role2=role2,
    )
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    records = []
    for index in range(len(boxes_by_frame)):
        identity = {
            "video_id": "clip.mp4",
            "frame_index": index,
            "timestamp_ms": float(index * step_ms),
        }
        records.append(processor.process(identity, frame))
    return records


# 앞차가 프레임마다 조금씩 커지며 다가온다 (경로 안, 하단 중앙 x=100)
APPROACH = [[vehicle(85 - i, 60 - i, 115 + i, 90 + i)] for i in range(10)]
# 20 m에서 프레임(100 ms)마다 1 m씩 가까워짐 → 접근 10 m/s
METRES = [20.0 - i for i in range(10)]


class Role2ConnectionTests(unittest.TestCase):
    def test_track_ids_come_from_role2_and_stay_stable(self):
        records = run_frames(Role2Tracking(NoDistance()), APPROACH)
        ids = {r["detections"][0]["track_id"] for r in records}
        self.assertEqual(len(ids), 1)
        self.assertIsNotNone(ids.pop())
        self.assertTrue(all(r["tracking_status"] == "ok" for r in records))

    def test_no_distance_keeps_green_with_reason(self):
        last = run_frames(Role2Tracking(NoDistance()), APPROACH)[-1]["detections"][0]
        self.assertEqual((last["in_path"], last["display"]), (True, "in_path"))
        self.assertIsNone(last["ttc_s"])
        self.assertIsNone(last["risk"])
        self.assertIsNotNone(last["ttc_reason"])

    def test_real_camera_speed_with_diagnostic_ttc_disabled(self):
        # 광축 거리는 2번이 진단용 속도만 준다. 진단 TTC를 끄면 경고용 속도만 쓴다.
        role2 = Role2Tracking(FixedDistances(METRES), TtcConfig())
        last = run_frames(role2, APPROACH)[-1]["detections"][0]
        self.assertIsNone(last["closing_speed_mps"])
        self.assertGreater(last["diagnostic_closing_speed_mps"], 9.0)
        self.assertEqual(last["display"], "in_path")
        self.assertIsNone(last["risk"])
        self.assertEqual(last["distance_m"], 11.0)

    def test_diagnostic_speed_gives_ttc_colors_when_enabled(self):
        role2 = Role2Tracking(
            FixedDistances(METRES), TtcConfig(use_diagnostic_speed=True)
        )
        records = run_frames(role2, APPROACH)
        last = records[-1]["detections"][0]
        # 11 m / 약 10 m/s ≈ 1.1 s → 빨강
        self.assertAlmostEqual(last["ttc_s"], 1.1, delta=0.1)
        self.assertEqual((last["risk"], last["display"]), ("high", "danger"))
        self.assertEqual(last["ttc_speed_source"], "diagnostic")
        # 처음 몇 프레임은 2번이 신원 확인·이력 부족으로 속도를 보류한다
        first = records[0]["detections"][0]
        self.assertIsNone(first["ttc_s"])
        self.assertEqual(first["display"], "in_path")

    def test_out_of_path_object_never_gets_risk_color(self):
        side = [[vehicle(150 - i, 60 - i, 180 + i, 90 + i)] for i in range(10)]
        role2 = Role2Tracking(
            FixedDistances(METRES), TtcConfig(use_diagnostic_speed=True)
        )
        last = run_frames(role2, side)[-1]["detections"][0]
        self.assertEqual(last["in_path"], False)
        self.assertEqual((last["risk"], last["display"]), (None, "out_of_path"))
        self.assertEqual(last["ttc_reason"], "not_in_path")

    def test_new_input_starts_fresh_ids(self):
        role2 = Role2Tracking(NoDistance())
        first = run_frames(role2, APPROACH[:3])[-1]["detections"][0]["track_id"]
        role2.reset()
        second = run_frames(role2, APPROACH[:3])[0]["detections"][0]["track_id"]
        self.assertEqual(first, second)  # 새 구간의 첫 ID부터 다시 시작

    def test_frame_without_timestamp_has_no_track(self):
        processor = FrameProcessor(
            ScriptedDetector(APPROACH[:1]),
            StaticPath(RATIO),
            JudgeConfig(edge_margin_px=5),
            NoRisk(),
            role2=Role2Tracking(NoDistance()),
        )
        identity = {"video_id": "still.png", "frame_index": 0, "timestamp_ms": None}
        record = processor.process(identity, np.zeros((100, 200, 3), dtype=np.uint8))
        obj = record["detections"][0]
        self.assertIsNone(obj["track_id"])
        self.assertEqual(obj["display"], "in_path")
        self.assertEqual(obj["ttc_reason"], "tracking_clock_unavailable")
        # ID를 주지 못한 상태를 프레임에 남긴다
        self.assertEqual(record["tracking_status"], "clock_unavailable")


class ReplayDistanceTests(unittest.TestCase):
    """1번 저장 응답 재생은 박스로 탐지 대응을 확인한 프레임만 쓴다."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        a, b = vehicle(10, 10, 50, 50), vehicle(100, 10, 140, 50)
        self.saved = [a, b]
        self.write("requests.jsonl", {"detections": self.saved})
        self.write(
            "distances.jsonl",
            {
                "distance_definition": DEFINITION,
                "unit": "m",
                "distances": [
                    {
                        "detection_index": i,
                        "detection_token": "saved-run-token",
                        "detection_id": None,
                        "class_id": 0,
                        "distance_m": metres,
                        "valid": True,
                        "reason": None,
                    }
                    for i, metres in enumerate((12.0, 30.0))
                ],
            },
        )
        self.replay = ReplayDistance(
            self.tmp / "distances.jsonl",
            self.tmp / "requests.jsonl",
            method_id="role1_bbox_height_v1",
            calibration_id="test",
        )
        self.context = FrameContext("roadeye-app", "clip.mp4", 0, 0, 0.0)

    def write(self, name, row):
        row = {"video_id": "clip.mp4", "frame_index": 0, "timestamp_ms": 0.0, **row}
        (self.tmp / name).write_text(json.dumps(row) + "\n", encoding="utf-8")

    def requests(self, boxes):
        out = []
        for index, det in enumerate(boxes):
            req = {**det, "detection_index": index}
            req["detection_token"] = Observation.capture(
                self.context, index, req
            ).detection_token
            out.append(req)
        return out

    def test_same_boxes_are_replayed_with_current_tokens(self):
        requests = self.requests(self.saved)
        reply = self.replay.measure(self.context, requests)
        self.assertEqual([r["distance_m"] for r in reply["distances"]], [12.0, 30.0])
        self.assertEqual(
            [r["detection_token"] for r in reply["distances"]],
            [r["detection_token"] for r in requests],
        )

    def test_swapped_same_class_order_is_rejected(self):
        # 같은 클래스 두 대의 순서가 바뀌면 서로의 거리를 받지 않도록 거절한다
        self.assertIsNone(
            self.replay.measure(self.context, self.requests(self.saved[::-1]))
        )

    def test_saved_run_context_is_replaced_with_current(self):
        # 저장 당시 실행 문맥(run_id·segment_id·detection_id)이 있어도 지금 요청에 맞춘다
        self.write(
            "distances.jsonl",
            {
                "run_id": "role1-run",
                "segment_id": 3,
                "distance_definition": DEFINITION,
                "unit": "m",
                "distances": [
                    {
                        "run_id": "role1-run",
                        "detection_index": i,
                        "detection_token": "saved-run-token",
                        "detection_id": f"old-{i}",
                        "class_id": 0,
                        "distance_m": 10.0 + i,
                        "valid": True,
                        "reason": None,
                    }
                    for i in range(2)
                ],
            },
        )
        replay = ReplayDistance(
            self.tmp / "distances.jsonl",
            self.tmp / "requests.jsonl",
            method_id="m",
            calibration_id="c",
        )
        requests = self.requests(self.saved)
        reply = replay.measure(self.context, requests)
        self.assertNotIn("run_id", reply)
        self.assertNotIn("segment_id", reply)
        self.assertEqual({r["detection_id"] for r in reply["distances"]}, {None})
        self.assertNotIn("run_id", reply["distances"][0])
        # 2번 변환기가 그대로 받아들인다
        batch = optical_distance_batch(
            self.context, requests, reply, method_id="m", calibration_id="c"
        )
        self.assertEqual(len(batch["objects"]), 2)

    def test_different_count_is_rejected(self):
        self.assertIsNone(
            self.replay.measure(self.context, self.requests(self.saved[:1]))
        )


class Role1DistanceTests(unittest.TestCase):
    """1번 거리 실행기를 현재 프레임 박스로 호출한다."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def config(self, width=200, height=100):
        path = self.tmp / f"camera-{width}x{height}.toml"
        path.write_text(
            'calibration_id = "test_camera"\n'
            f"image_width = {width}\nimage_height = {height}\n"
            'fy_px = 100.0\n\n[height_priors_m]\n"0" = 1.5\n',
            encoding="utf-8",
        )
        return path

    def test_distance_is_computed_from_current_boxes(self):
        distance = Role1Distance(self.config())
        self.assertEqual(distance.image_size, (200, 100))
        self.assertEqual(distance.method_id, "role1_bbox_height_v1")
        self.assertEqual(distance.calibration_id, "test_camera")
        records = run_frames(Role2Tracking(distance), APPROACH)
        # 거리 = fy × 대표 높이 ÷ 박스 높이: 6번째 프레임 박스 높이 40 px → 3.75 m
        obj = records[5]["detections"][0]
        self.assertAlmostEqual(obj["distance_m"], 100 * 1.5 / 40)
        self.assertEqual(records[5]["tracking_status"], "ok")
        # 마지막 프레임은 박스가 영상 아래 경계(1 px 허용)에 닿아 1번이 거리를 주지 않는다
        last = records[-1]["detections"][0]
        self.assertIsNone(last["distance_m"])
        self.assertIsNone(obj["closing_speed_mps"])
        self.assertGreater(obj["ttc_s"], 0)
        self.assertEqual(obj["ttc_speed_source"], "diagnostic")
        self.assertEqual(last["display"], "in_path")

    def test_frame_size_mismatch_is_reported(self):
        # 크기가 다르면 거리를 붙이지 않고 사유를 남긴다. 추적 ID는 그대로 준다.
        with self.assertLogs("roadeye.app.role2", "WARNING") as logs:
            records = run_frames(
                Role2Tracking(Role1Distance(self.config(width=300))), APPROACH[:2]
            )
        self.assertIn("300x100", logs.output[0])
        self.assertEqual(len(logs.output), 1)  # 영상마다 한 번
        record = records[-1]
        obj = record["detections"][0]
        self.assertEqual(record["tracking_status"], "ok")
        self.assertIsNotNone(obj["track_id"])
        self.assertIsNone(obj["distance_m"])
        self.assertEqual(obj["ttc_reason"], "distance_size_mismatch")
        self.assertEqual(obj["display"], "in_path")

    def test_one_pixel_encoding_padding_is_allowed(self):
        # KITTI 원본 1242x375가 MP4에서 1242x376이 된 것처럼, 설정보다 1 px 큰 영상은 허용
        records = run_frames(
            Role2Tracking(Role1Distance(self.config(height=99))), APPROACH[:2]
        )
        self.assertEqual(records[0]["tracking_status"], "ok")

    def test_loaded_settings_do_not_follow_later_file_changes(self):
        # 크기 검사·거리 계산·실행 기록 해시가 모두 처음 읽은 바이트를 쓴다
        import hashlib

        path = self.config()
        original = hashlib.sha256(path.read_bytes()).hexdigest()
        distance = Role1Distance(path)
        path.write_text(
            path.read_text("utf-8").replace("image_width = 200", "image_width = 300"),
            encoding="utf-8",
        )
        self.assertEqual(distance.config_sha256, original)
        self.assertEqual(distance.image_size, (200, 100))
        records = run_frames(Role2Tracking(distance), APPROACH[:6])
        self.assertAlmostEqual(
            records[5]["detections"][0]["distance_m"], 100 * 1.5 / 40
        )

    def test_invalid_config_names_the_file(self):
        path = self.tmp / "bad.toml"
        path.write_text('calibration_id = "x"\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "bad.toml"):
            Role1Distance(path)

    def test_repository_configs_load(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        sizes = {
            "distance-kitti-0011.toml": (1242, 375),
            "distance-blackbox-1080p-assumed.toml": (1920, 1080),
        }
        for name, size in sizes.items():
            self.assertEqual(Role1Distance(root / name).image_size, size, name)


if __name__ == "__main__":
    unittest.main()
