"""경로 모듈 어댑터(LanePath) 검사.

실제 `roadeye.lane`과 ONNX 없이 돌도록 같은 이름의 가짜 모듈을 넣어 호출 방식만 확인한다.
"""

import json
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import cv2
import numpy as np

from roadeye.app.cli import run
from roadeye.app.lane_path import LanePath
from roadeye.app.render import render_frame

CONFIG = Path(__file__).resolve().parents[1] / "configs/app.toml"
# 200x100 프레임의 왼쪽 절반
LEFT_HALF = [[0.0, 100.0], [0.0, 0.0], [100.0, 0.0], [100.0, 100.0]]
LANES = [[[20.0, 100.0], [40.0, 40.0]], [[100.0, 100.0], [90.0, 40.0]]]


@dataclass(frozen=True)
class FakeLaneConfig:
    weights: Path
    device: str = "auto"
    margin_ratio: float = 0.5


class FakeVideoEstimator:
    instances: ClassVar[list["FakeVideoEstimator"]] = []
    missing_weights = False

    def __init__(self, config):
        if FakeVideoEstimator.missing_weights:
            raise FileNotFoundError(
                f"UFLDv2 CULane ONNX model not found: {config.weights}"
            )
        self.config = config
        self.detector = object()
        self.calls = []
        self.resets = 0
        FakeVideoEstimator.instances.append(self)

    def reset(self):
        self.resets += 1

    def update(self, frame, *, frame_index, timestamp_ms):
        self.calls.append((frame_index, timestamp_ms))
        return {
            "status": "ok",
            "reason": None,
            "lanes": LANES,
            "ego_lane": {"left": LANES[0], "right": LANES[1]},
            "path_polygon": LEFT_HALF,
            "lane_change": {"state": "keep", "direction": None, "source": "video"},
        }


class FakeImageEstimator:
    instances: ClassVar[list["FakeImageEstimator"]] = []

    def __init__(self, config, *, detector):
        self.frames = 0
        self.detector = detector
        FakeImageEstimator.instances.append(self)

    def estimate_path(self, frame):
        self.frames += 1
        return {
            "status": "unavailable",
            "reason": "no_lane_detected",
            "lanes": [],
            "ego_lane": None,
            "path_polygon": None,
        }


def fake_lane_modules(config_path_seen: list):
    package = types.ModuleType("roadeye.lane")
    package.__path__ = []
    config = types.ModuleType("roadeye.lane.config")

    def load_config(path):
        config_path_seen.append(path)
        return FakeLaneConfig(
            weights=path.parent / "../weights/ufldv2_culane_res18.onnx"
        )

    config.load_config = load_config
    estimator = types.ModuleType("roadeye.lane.estimator")
    estimator.PathEstimator = FakeImageEstimator
    integrated = types.ModuleType("roadeye.lane.integrated")
    integrated.IntegratedVideoPathEstimator = FakeVideoEstimator
    return {
        "roadeye.lane": package,
        "roadeye.lane.config": config,
        "roadeye.lane.estimator": estimator,
        "roadeye.lane.integrated": integrated,
    }


class FakeDetector:
    def detect(self, frame):
        # 왼쪽 차량(경로 안), 오른쪽 차량(경로 밖)
        return [
            {
                "class_id": 0,
                "class_name": "vehicle",
                "confidence": 0.9,
                "bbox_xyxy": [50.0, 40.0, 90.0, 80.0],
            },
            {
                "class_id": 0,
                "class_name": "vehicle",
                "confidence": 0.9,
                "bbox_xyxy": [110.0, 40.0, 150.0, 80.0],
            },
        ]


class LanePathTests(unittest.TestCase):
    def setUp(self):
        FakeVideoEstimator.instances = []
        FakeVideoEstimator.missing_weights = False
        FakeImageEstimator.instances = []
        self.seen = []
        self.enterContext(patch.dict(sys.modules, fake_lane_modules(self.seen)))
        self.frame = np.zeros((100, 200, 3), dtype=np.uint8)

    def test_video_frames_go_to_video_estimator_with_integer_ms(self):
        path = LanePath(Path("configs/lane.toml"))
        path.reset(video=True)
        result = path.estimate(self.frame, 3, 133.4)
        path.estimate(self.frame, 4, None)
        video = FakeVideoEstimator.instances[0]
        self.assertEqual(video.calls, [(3, 133), (4, None)])
        self.assertEqual(result["lane_change"]["state"], "keep")
        self.assertEqual(self.seen, [Path("configs/lane.toml")])

    def test_each_video_resets_lane_tracking(self):
        path = LanePath(Path("configs/lane.toml"))
        path.reset(video=True)
        path.reset(video=True)
        self.assertEqual(FakeVideoEstimator.instances[0].resets, 2)

    def test_images_use_single_frame_estimator_created_once(self):
        path = LanePath(Path("configs/lane.toml"))
        self.assertEqual(FakeImageEstimator.instances, [])
        for _ in range(2):
            path.reset(video=False)
            result = path.estimate(self.frame, 0, None)
        self.assertEqual(len(FakeImageEstimator.instances), 1)
        self.assertEqual(FakeImageEstimator.instances[0].frames, 2)
        self.assertIs(FakeImageEstimator.instances[0].detector,
                      FakeVideoEstimator.instances[0].detector)
        self.assertEqual(FakeVideoEstimator.instances[0].calls, [])
        self.assertEqual(result["status"], "unavailable")

    def test_device_override(self):
        path = LanePath(Path("configs/lane.toml"), device="cpu")
        self.assertEqual(path.config.device, "cpu")
        with self.assertRaises(ValueError):
            LanePath(Path("configs/lane.toml"), device="cuda:0")

    def test_missing_lane_module_gives_clear_error(self):
        with (
            patch.dict(sys.modules, dict.fromkeys(fake_lane_modules([]))),
            self.assertRaisesRegex(RuntimeError, "roadeye.lane"),
        ):
            LanePath(Path("configs/lane.toml"))

    def test_render_draws_lanes_on_copy(self):
        record = {
            "frame_index": 0,
            "timestamp_ms": 0.0,
            "detector_status": "ok",
            "path": {"status": "ok", "lanes": LANES, "path_polygon": LEFT_HALF},
            "detections": [],
        }
        canvas = render_frame(self.frame, record)
        self.assertEqual(int(self.frame.sum()), 0)
        self.assertGreater(int(canvas.sum()), 0)


class LaneRunTests(unittest.TestCase):
    def setUp(self):
        FakeVideoEstimator.instances = []
        FakeVideoEstimator.missing_weights = False
        FakeImageEstimator.instances = []
        self.enterContext(patch.dict(sys.modules, fake_lane_modules([])))
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = self.tmp / "inputs"
        self.inputs.mkdir()
        writer = cv2.VideoWriter(
            str(self.inputs / "clip.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10,
            (200, 100),
        )
        for _ in range(3):
            writer.write(np.full((100, 200, 3), 60, dtype=np.uint8))
        writer.release()

    def args(self, out):
        return Namespace(
            input=self.inputs,
            out=self.tmp / out,
            detection_config=Path("unused.toml"),
            device=None,
            app_config=CONFIG,
            path="lane",
            lane_config=Path("configs/lane.toml"),
            lane_device="cpu",
            no_track=True,
            show=False,
        )

    def test_lane_path_drives_in_path_judgement(self):
        record = run(self.args("out"), detector=FakeDetector())
        rows = [
            json.loads(line)
            for line in (self.tmp / "out" / "clip.mp4" / "frames.jsonl")
            .read_text("utf-8")
            .splitlines()
        ]
        self.assertEqual(len(rows), 3)
        left, right = rows[0]["detections"]
        self.assertEqual((left["in_path"], left["display"]), (True, "in_path"))
        self.assertEqual((right["in_path"], right["display"]), (False, "out_of_path"))
        self.assertEqual(rows[0]["path"]["lane_change"]["state"], "keep")
        self.assertEqual(rows[0]["path"]["path_polygon"], LEFT_HALF)
        self.assertEqual(FakeVideoEstimator.instances[0].resets, 1)
        self.assertEqual(record["path_provider"], "LanePath+fallback")
        self.assertEqual(record["path_config"]["weights"], "ufldv2_culane_res18.onnx")
        self.assertEqual(record["path_config"]["device"], "cpu")

    def test_missing_onnx_stops_before_output_folder(self):
        FakeVideoEstimator.missing_weights = True
        with self.assertRaises(FileNotFoundError):
            run(self.args("missing"), detector=FakeDetector())
        self.assertFalse((self.tmp / "missing").exists())


if __name__ == "__main__":
    unittest.main()
