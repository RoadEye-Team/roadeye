"""통합 호출자가 받는 원본 프레임 픽셀 좌표와 경로 상태."""

from typing import Literal, TypedDict

Polyline = list[list[float]]


class EgoLane(TypedDict):
    left: Polyline
    right: Polyline


class PathResult(TypedDict):
    status: Literal["ok", "unavailable"]
    reason: (
        Literal["no_lane_detected", "no_valid_boundary_pair", "invalid_path_polygon"]
        | None
    )
    lanes: list[Polyline]
    ego_lane: EgoLane | None
    path_polygon: Polyline | None
