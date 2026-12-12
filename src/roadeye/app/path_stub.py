"""경로 제공자 인터페이스와 경로 모듈 없이 쓰는 고정 경로.

반환 형식은 lane-inference 브랜치의 `roadeye.lane.contract.PathResult`와 같다.
실제 경로 모듈은 `lane_path.LanePath`가 감싼다. 경로 모듈이 dev에 병합되면 이
형식 정의는 `roadeye.lane.contract`에서 가져온다.
"""

import logging
from collections.abc import Sequence
from typing import Literal, NotRequired, Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)
Polyline = list[list[float]]


class EgoLane(TypedDict):
    left: Polyline
    right: Polyline


class LaneChangeEvent(TypedDict):
    direction: Literal["left", "right"]
    transition_ms: int
    confirmed_ms: int


class LaneChange(TypedDict):
    state: Literal["keep", "approaching", "changing", "settling", "unknown"]
    direction: Literal["left", "right"] | None
    source: Literal["video"]
    event: NotRequired[LaneChangeEvent]
    recent_event: NotRequired[LaneChangeEvent]


class PathTransition(TypedDict):
    direction: Literal["left", "right", "reacquire"]
    progress: float


class PathResult(TypedDict):
    status: Literal["ok", "unavailable"]
    reason: str | None
    lanes: list[Polyline]
    ego_lane: EgoLane | None
    path_polygon: Polyline | None
    lane_change: NotRequired[LaneChange]
    path_transition: NotRequired[PathTransition]
    observation: NotRequired[Literal["observed", "held", "unavailable"]]
    observation_age_ms: NotRequired[int | None]
    # 통합이 붙이는 필드. 경로 모듈이 unavailable일 때 대신 판정에 쓴 기본 사다리꼴
    fallback_polygon: NotRequired[Polyline | None]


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


class FallbackPath:
    """경로 모듈이 경로를 못 구한 프레임에 기본 사다리꼴로 대신 판정하게 한다.

    12/9 팀 합의(경로 담당 요청): 차선 모듈이 `status="unavailable"`을 반환하면
    `configs/app.toml`의 기본 사다리꼴을 대체 영역으로 쓴다. 경로 모듈의 결과
    (`status`, `reason`, `lanes` 등)는 그대로 두어 평가와 문제 사례 수집에서 차선 실패를
    구분할 수 있게 하고, 대체 영역은 `fallback_polygon`에 따로 넣는다. 경로 모듈이
    예외를 내도 같은 방식으로 대신 판정한다.
    """

    def __init__(self, primary: "PathProvider", fallback: StaticPath):
        self.primary = primary
        self.fallback = fallback

    def estimate(
        self, frame: NDArray[np.uint8], frame_index: int, timestamp_ms: float | None
    ) -> PathResult:
        try:
            result = self.primary.estimate(frame, frame_index, timestamp_ms)
        except Exception as error:  # noqa: BLE001 - 경로 모듈 오류도 사다리꼴로 대신 판정
            log.warning("path module failed on frame %d: %r", frame_index, error)
            result = unavailable_path(f"path_error: {type(error).__name__}")
        result = dict(result)
        if result.get("status") == "ok":
            result["fallback_polygon"] = None
        else:
            fallback = self.fallback.estimate(frame, frame_index, timestamp_ms)
            result["fallback_polygon"] = fallback["path_polygon"]
        return result

    def reset(self, *, video: bool = True) -> None:
        self.primary.reset(video=video)


class NoPath:
    """판정할 경로가 없는 경우(회색, "경로 판정 불가")의 표시를 확인할 때 쓴다."""

    def estimate(
        self, frame: NDArray[np.uint8], frame_index: int, timestamp_ms: float | None
    ) -> PathResult:
        return unavailable_path("no_lane_detected")

    def reset(self, *, video: bool = True) -> None:
        pass
