"""한 프레임에서 통합 프로그램이 사용할 경로 결과를 구성한다."""

from copy import deepcopy

import numpy as np
from numpy.typing import NDArray

from .config import LaneConfig
from .contract import EgoLane, PathFailure, PathResult, Polyline
from .detector import LaneDetector
from .geometry import build_lane_change_polygon, build_path_polygon, select_ego_lane
from .smoothing import smooth_path_outline
from .temporal import TemporalLaneTracker, fit_observations
from .tracker import LaneChangeTracker, _match_boundaries


def _base_result(lanes: list[Polyline], ego_lane: EgoLane | None) -> PathResult:
    return {
        "status": "unavailable",
        "reason": "no_valid_boundary_pair" if lanes else "no_lane_detected",
        "lanes": lanes,
        "ego_lane": ego_lane,
        "path_polygon": None,
    }


def _with_polygon(
    result: PathResult, polygon: Polyline | None, *, reason: PathFailure | None = None
) -> PathResult:
    if polygon is None:
        result["reason"] = reason or "invalid_path_polygon"
    else:
        result.update(status="ok", reason=None, path_polygon=polygon)
    return result


def _estimate_current_lane(
    lanes: list[Polyline], frame_shape: tuple[int, int], config: LaneConfig
) -> PathResult:
    ego_lane = select_ego_lane(lanes, frame_shape, config)
    result = _base_result(lanes, ego_lane)
    if ego_lane is None:
        return result
    return _with_polygon(result, build_path_polygon(ego_lane, frame_shape, config))


def _smooth_polygon(result: PathResult, shape: tuple[int, int]) -> None:
    polygon = result["path_polygon"]
    if polygon is not None:
        result["path_polygon"] = smooth_path_outline(polygon, shape)


class PathEstimator:
    def __init__(self, config: LaneConfig):
        self._config = config
        self._detector = LaneDetector(config.weights, device=config.device)

    def estimate_path(
        self, frame: NDArray[np.uint8], *, diagnostics: dict | None = None
    ) -> PathResult:
        """BGR 프레임에서 원본 좌표의 차선과 경로 상태를 반환한다."""
        lanes = self._detector.detect(frame)
        if diagnostics is not None:
            diagnostics["raw_lanes"] = lanes
        shape = frame.shape[:2]
        if self._config.temporal_path:
            lanes = [curve.tolist() for curve in fit_observations(lanes, *shape)]
        result = _estimate_current_lane(lanes, shape, self._config)
        if self._config.temporal_path:
            if diagnostics is not None:
                diagnostics["before_outline"] = result["path_polygon"]
            _smooth_polygon(result, shape)
        return result


class VideoPathEstimator:
    def __init__(self, config: LaneConfig, *, track_lane_changes: bool = True):
        self._config = config
        self._detector = LaneDetector(config.weights, device=config.device)
        self._tracker = LaneChangeTracker(config) if track_lane_changes else None
        self._temporal = TemporalLaneTracker(config) if config.temporal_path else None
        self._last_temporal_index: int | None = None

    def reset(self) -> None:
        """새 영상을 열거나 재생 위치를 옮길 때 추적 상태를 초기화하고 모델은 유지한다."""
        if self._tracker is not None:
            self._tracker.reset()
        if self._temporal is not None:
            self._temporal.reset()
            self._last_temporal_index = None

    def update(
        self, frame: NDArray[np.uint8], *, frame_index: int, timestamp_ms: int | None,
        diagnostics: dict | None = None,
    ) -> PathResult:
        """영상 순서대로 한 프레임을 처리하고 경로와 차로 변경 상태를 반환한다."""
        lanes = self._detector.detect(frame)
        if diagnostics is not None:
            diagnostics["raw_lanes"] = lanes
        shape = frame.shape[:2]
        if self._temporal is None:
            return self._estimate_video_path(
                lanes, shape, frame_index=frame_index, timestamp_ms=timestamp_ms
            )

        if (
            timestamp_ms is None
            or timestamp_ms < 0
            or (self._last_temporal_index is not None and frame_index <= self._last_temporal_index)
        ):
            self.reset()
        if timestamp_ms is None or timestamp_ms < 0:
            curves = [curve.tolist() for curve in fit_observations(lanes, *shape)]
            result = self._estimate_video_path(
                curves, shape, frame_index=frame_index, timestamp_ms=None
            )
        else:
            self._last_temporal_index = frame_index
            result = self._estimate_temporal(
                lanes, shape, frame_index, timestamp_ms, diagnostics
            )
        if diagnostics is not None:
            diagnostics["before_outline"] = result["path_polygon"]
        _smooth_polygon(result, shape)
        return result

    def _estimate_temporal(
        self, lanes: list[Polyline], shape: tuple[int, int], index: int, stamp: int,
        diagnostics: dict | None,
    ) -> PathResult:
        assert self._temporal is not None
        tracked = self._temporal.update(lanes, shape, stamp)
        result = tracked.path
        result["observation"] = tracked.mode
        result["observation_age_ms"] = tracked.age_ms
        if diagnostics is not None:
            diagnostics.update(self._temporal.diagnostics(stamp))
            diagnostics["measurements"] = tracked.measurements
            diagnostics["fitted_count"] = tracked.observed_lines
            diagnostics["track_count"] = tracked.tracked_lines
        if self._tracker is None:
            return result

        decision = self._tracker.update(
            result["lanes"], shape, frame_index=index, timestamp_ms=stamp,
            measured=tracked.measurements,
        )
        result["lane_change"] = {
            "state": decision.state, "direction": decision.direction, "source": "video"
        }
        if decision.event is not None:
            result["lane_change"]["event"] = decision.event
        source, target, direction = decision.ego_lane, decision.target_lane, decision.direction
        if diagnostics is not None:
            diagnostics.update(source_lane=source, target_lane=target, expanded_path=False)
            diagnostics.update(self._tracker.diagnostics(stamp))
        if tracked.mode == "observed" and source and target and direction:
            # Widen only when all three boundary curves have current measurements.
            outer = target[direction]
            boundaries = (
                [outer, source["left"], source["right"]] if direction == "left"
                else [source["left"], source["right"], outer]
            )
            matches = _match_boundaries(
                boundaries, list(tracked.observed_curves),
                shape[0] * self._config.reference_y_ratio,
                shape[1] * 0.055,
            )
            left, shared, right = matches
            if left is not None and shared is not None and right is not None:
                first: EgoLane = {"left": left, "right": shared}
                second: EgoLane = {"left": shared, "right": right}
                start, goal = (second, first) if direction == "left" else (first, second)
                polygon, _ = build_lane_change_polygon(
                    start, goal, direction, shape, self._config
                )
                if polygon is not None:
                    result["path_polygon"] = polygon
                    if diagnostics is not None:
                        diagnostics["expanded_path"] = True
        return result

    def _estimate_video_path(
        self,
        lanes: list[Polyline],
        frame_shape: tuple[int, int],
        *,
        frame_index: int,
        timestamp_ms: int | None,
    ) -> PathResult:
        if self._tracker is None:
            return _estimate_current_lane(lanes, frame_shape, self._config)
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

        if decision.target_lane is None or decision.direction is None:
            polygon = build_path_polygon(decision.ego_lane, frame_shape, self._config)
            return _with_polygon(result, polygon)

        polygon, reason = build_lane_change_polygon(
            decision.ego_lane,
            decision.target_lane,
            decision.direction,
            frame_shape,
            self._config,
        )
        if reason is not None:
            result["lane_change"]["state"] = "unknown"
        return _with_polygon(result, polygon, reason=reason)
