"""차로 인식 결과의 자료형을 정의한다. 차선과 경로는 원본 픽셀 좌표로 표현한다."""

from typing import Literal, NotRequired, TypedDict

Polyline = list[list[float]]
Direction = Literal["left", "right"]
LaneChangeState = Literal["keep", "approaching", "changing", "settling", "unknown"]
PathObservation = Literal["observed", "held", "unavailable"]
PathFailure = Literal[
    "no_lane_detected",
    "no_valid_boundary_pair",
    "missing_source_lane",
    "invalid_path_polygon",
    "missing_target_lane",
    "insufficient_common_span",
]


class EgoLane(TypedDict):
    left: Polyline
    right: Polyline


class LaneChangeEvent(TypedDict):
    direction: Direction
    transition_ms: int
    confirmed_ms: int


class LaneChange(TypedDict):
    state: LaneChangeState
    direction: Direction | None
    source: Literal["video"]
    event: NotRequired[LaneChangeEvent]
    recent_event: NotRequired[LaneChangeEvent]


class PathTransition(TypedDict):
    direction: Literal["left", "right", "reacquire"]
    progress: float


class PathResult(TypedDict):
    status: Literal["ok", "unavailable"]
    reason: PathFailure | None
    lanes: list[Polyline]
    ego_lane: EgoLane | None
    path_polygon: Polyline | None
    lane_change: NotRequired[LaneChange]
    observation: NotRequired[PathObservation]
    observation_age_ms: NotRequired[int | None]
    path_transition: NotRequired[PathTransition]
