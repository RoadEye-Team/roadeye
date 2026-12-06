"""통합 호출자가 받는 원본 프레임 픽셀 좌표와 경로 상태."""

from typing import Literal, NotRequired, TypedDict

Polyline = list[list[float]]
Direction = Literal["left", "right"]
LaneChangeState = Literal["keep", "approaching", "changing", "settling", "unknown"]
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


class LaneChange(TypedDict):
    state: LaneChangeState
    direction: Direction | None
    source: Literal["video"]


class PathResult(TypedDict):
    status: Literal["ok", "unavailable"]
    reason: PathFailure | None
    lanes: list[Polyline]
    ego_lane: EgoLane | None
    path_polygon: Polyline | None
    lane_change: NotRequired[LaneChange]
