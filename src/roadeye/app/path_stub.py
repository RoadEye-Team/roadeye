"""경로 제공자 인터페이스와 경로 모듈 없이 쓰는 고정 경로.

반환 형식은 lane-inference 브랜치의 `roadeye.lane.contract.PathResult`와 같다.
실제 경로 모듈은 `lane_path.LanePath`가 감싼다. 경로 모듈이 dev에 병합되면 이
형식 정의는 `roadeye.lane.contract`에서 가져온다.
"""

from collections.abc import Sequence
from typing import Literal, NotRequired, Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

Polyline = list[list[float]]


class EgoLane(TypedDict):
    left: Polyline
    right: Polyline


class LaneChange(TypedDict):
    state: Literal["keep", "approaching", "changing", "settling", "unknown"]
    direction: Literal["left", "right"] | None
    source: Literal["video"]


class PathResult(TypedDict):
    status: Literal["ok", "unavailable"]
    reason: str | None
    lanes: list[Polyline]
    ego_lane: EgoLane | None
    path_polygon: Polyline | None
    lane_change: NotRequired[LaneChange]


class PathProvider(Protocol):
    """프레임마다 원본 픽셀 좌표의 경로를 돌려주는 객체."""

    def estimate(
        self, frame: NDArray[np.uint8], frame_index: int, timestamp_ms: float | None
    ) -> PathResult: ...

    def reset(self, *, video: bool = True) -> None:
        """새 입력을 시작할 때 부른다. `video`는 입력이 영상인지 이미지인지다."""
        ...


def unavailable_path(reason: str) -> PathResult:
    return PathResult(
        status="unavailable", reason=reason, lanes=[], ego_lane=None, path_polygon=None
    )


class StaticPath:
    """프레임 크기에 비례한 고정 사다리꼴을 경로로 반환한다.

    `polygon_ratio`는 (x/W, y/H) 꼭짓점 목록이다. 경로 모듈이 붙기 전에 판정·표시·저장
    흐름을 확인하는 용도이며 실제 차로를 따르지 않는다.
    """

    def __init__(self, polygon_ratio: Sequence[Sequence[float]]):
        if len(polygon_ratio) < 3:
            raise ValueError("path polygon needs at least three points")
        for point in polygon_ratio:
            if len(point) != 2 or not all(0 <= v <= 1 for v in point):
                raise ValueError("path polygon ratios must be (x, y) pairs in [0, 1]")
        self._ratio = [(float(x), float(y)) for x, y in polygon_ratio]

    def estimate(
        self, frame: NDArray[np.uint8], frame_index: int, timestamp_ms: float | None
    ) -> PathResult:
        height, width = frame.shape[:2]
        polygon = [[x * width, y * height] for x, y in self._ratio]
        return PathResult(
            status="ok", reason=None, lanes=[], ego_lane=None, path_polygon=polygon
        )

    def reset(self, *, video: bool = True) -> None:
        pass


class NoPath:
    """경로 인식 실패 프레임의 표시(전체 녹색)를 확인할 때 쓴다."""

    def estimate(
        self, frame: NDArray[np.uint8], frame_index: int, timestamp_ms: float | None
    ) -> PathResult:
        return unavailable_path("no_lane_detected")

    def reset(self, *, video: bool = True) -> None:
        pass
