"""한 프레임에서 통합 프로그램이 사용할 경로 결과를 구성한다."""

from copy import deepcopy

import numpy as np
from numpy.typing import NDArray

from .config import LaneConfig
from .contract import EgoLane, PathResult, Polyline
from .detector import LaneDetector
from .geometry import build_lane_change_polygon, build_path_polygon, select_ego_lane
from .tracker import LaneChangeTracker


def _base_result(lanes: list[Polyline], ego_lane: EgoLane | None) -> PathResult:
    return {
        "status": "unavailable",
        "reason": "no_valid_boundary_pair" if lanes else "no_lane_detected",
        "lanes": lanes,
        "ego_lane": ego_lane,
        "path_polygon": None,
    }


class PathEstimator:
    def __init__(self, config: LaneConfig):
        self._config = config
        self._detector = LaneDetector(config.weights, device=config.device)

    def estimate_path(self, frame: NDArray[np.uint8]) -> PathResult:
        """BGR 프레임에서 원본 좌표의 차선과 경로 상태를 반환한다."""
        lanes = self._detector.detect(frame)
        frame_shape = frame.shape[:2]
        ego_lane = select_ego_lane(lanes, frame_shape, self._config)
        result = _base_result(lanes, ego_lane)
        if ego_lane is None:
            return result

        polygon = build_path_polygon(ego_lane, frame_shape, self._config)
        if polygon is None:
            result["reason"] = "invalid_path_polygon"
            return result

        result.update(status="ok", reason=None, path_polygon=polygon)
        return result


class VideoPathEstimator:
    def __init__(self, config: LaneConfig):
        self._config = config
        self._detector = LaneDetector(config.weights, device=config.device)
        self._tracker = LaneChangeTracker(config)

    def reset(self) -> None:
        """새 영상을 열거나 재생 위치를 옮길 때 추적 상태를 초기화하고 모델은 유지한다."""
        self._tracker.reset()

    def update(
        self, frame: NDArray[np.uint8], *, frame_index: int, timestamp_ms: int | None
    ) -> PathResult:
        """영상 순서대로 한 프레임을 처리하고 경로와 차로 변경 상태를 반환한다."""
        lanes = self._detector.detect(frame)
        frame_shape = frame.shape[:2]
        decision = self._tracker.update(
            lanes, frame_shape, frame_index=frame_index, timestamp_ms=timestamp_ms
        )
        result = _base_result(deepcopy(lanes), deepcopy(decision.ego_lane))
        result["lane_change"] = {
            "state": decision.state,
            "direction": decision.direction,
            "source": "video",
        }
        if decision.reason is not None:
            result["reason"] = decision.reason
            return result
        if decision.ego_lane is None:
            return result

        if decision.target_lane is not None and decision.direction is not None:
            polygon, reason = build_lane_change_polygon(
                decision.ego_lane,
                decision.target_lane,
                decision.direction,
                frame_shape,
                self._config,
            )
            if reason is not None:
                result["reason"] = reason
                result["lane_change"]["state"] = "unknown"
                return result
        else:
            polygon = build_path_polygon(decision.ego_lane, frame_shape, self._config)

        if polygon is None:
            result["reason"] = "invalid_path_polygon"
            return result
        result.update(status="ok", reason=None, path_polygon=polygon)
        return result
