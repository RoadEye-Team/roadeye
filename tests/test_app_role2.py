"""2번 추적·속도 모듈 연결과 TTC 판정 (임시 거리 입력)."""

import unittest

import numpy as np

from roadeye.app.judge import JudgeConfig
from roadeye.app.path_stub import StaticPath
from roadeye.app.pipeline import FrameProcessor
from roadeye.app.risk_stub import NoRisk
from roadeye.app.role2 import NoDistance, Role2Tracking
from roadeye.app.ttc import TtcConfig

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

    def test_real_camera_speed_is_diagnostic_only_by_default(self):
        # 광축 거리는 2번이 진단용 속도만 준다. 기본 설정에서는 TTC를 내지 않는다.
        role2 = Role2Tracking(FixedDistances(METRES))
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


if __name__ == "__main__":
    unittest.main()
