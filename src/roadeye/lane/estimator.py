"""한 프레임에서 통합 프로그램이 사용할 경로 결과를 구성한다."""

import numpy as np
from numpy.typing import NDArray

from .config import LaneConfig
from .contract import PathResult
from .detector import LaneDetector
from .geometry import build_path_polygon, select_ego_lane


class PathEstimator:
    def __init__(self, config: LaneConfig):
        self._config = config
        self._detector = LaneDetector(config.weights)

    def estimate_path(self, frame: NDArray[np.uint8]) -> PathResult:
        """BGR 프레임에서 원본 좌표의 차선과 경로 상태를 반환한다."""
        lanes = self._detector.detect(frame)
        result: PathResult = {
            "status": "unavailable",
            "reason": "no_lane_detected",
            "lanes": lanes,
            "ego_lane": None,
            "path_polygon": None,
        }
        if not lanes:
            return result

        frame_shape = frame.shape[:2]
        ego_lane = select_ego_lane(lanes, frame_shape, self._config)
        if ego_lane is None:
            result["reason"] = "no_valid_boundary_pair"
            return result

        result["ego_lane"] = ego_lane
        polygon = build_path_polygon(ego_lane, frame_shape, self._config)
        if polygon is None:
            result["reason"] = "invalid_path_polygon"
            return result

        result.update(status="ok", reason=None, path_polygon=polygon)
        return result
