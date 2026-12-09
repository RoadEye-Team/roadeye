"""탐지 박스가 내 경로 안에 있는지 판정하고 표시 색 단계를 정한다.

좌표는 모두 원본 프레임 픽셀이며 변환하지 않는다. 판정 기준점은 박스 하단 중앙
`((x1 + x2) / 2, y2)`이다 (4·5차 회의).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

InPathReason = Literal["inside", "outside", "edge_cut", "too_small", "path_unavailable"]
Display = Literal["in_path", "out_of_path", "path_unknown", "caution", "danger"]


@dataclass(frozen=True)
class JudgeConfig:
    # 화면 좌우 끝에서 이 거리 안에 닿은 박스는 옆 차로에서 잘린 차로 보고 경로 밖 처리.
    # YOLO 박스는 잘린 차라도 끝에서 25px 안팎 떨어져 끝나는 경우가 많았다.
    edge_margin_px: float = 40.0
    # 이보다 낮은 박스는 경로 밖으로 처리해 먼 객체의 오판을 줄인다. 0이면 끄기.
    min_box_height_px: float = 0.0
    # 내 차 보닛 윗선의 높이(y/H). 지정하면 그 아래를 화면 끝처럼 보고
    # 기준점을 보닛선에 맞춘다. 해상도가 달라도 같은 설정을 쓰도록 비율로 받는다.
    hood_y_ratio: float | None = None

    def __post_init__(self):
        if self.edge_margin_px < 0 or self.min_box_height_px < 0:
            raise ValueError("edge_margin_px and min_box_height_px must be >= 0")
        if self.hood_y_ratio is not None and not 0 < self.hood_y_ratio <= 1:
            raise ValueError("hood_y_ratio must be within (0, 1]")


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """점이 다각형 안이나 경계 위에 있으면 True. 꼭짓점 순서 방향은 상관없다."""
    count = len(polygon)
    inside = False
    for i in range(count):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % count]
        if _on_segment(x, y, x1, y1, x2, y2):
            return True
        if (y1 > y) != (y2 > y):
            cross_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < cross_x:
                inside = not inside
    return inside


def _on_segment(px, py, x1, y1, x2, y2, eps=1e-6) -> bool:
    cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    if abs(cross) > eps * max(1.0, abs(x2 - x1) + abs(y2 - y1)):
        return False
    return min(x1, x2) - eps <= px <= max(x1, x2) + eps and (
        min(y1, y2) - eps <= py <= max(y1, y2) + eps
    )


def is_edge_cut(bbox_xyxy: Sequence[float], width_px: int, margin_px: float) -> bool:
    """좌우 한쪽 끝에만 닿은 박스. 양쪽에 모두 닿으면 바로 앞의 큰 객체로 본다."""
    x1, _, x2, _ = bbox_xyxy
    touches_left = x1 <= margin_px
    touches_right = x2 >= width_px - margin_px
    return touches_left != touches_right


def judge_in_path(
    bbox_xyxy: Sequence[float],
    polygon: Sequence[Sequence[float]] | None,
    image_hw: tuple[int, int],
    config: JudgeConfig,
) -> tuple[bool | None, InPathReason]:
    """경로 안이면 True, 밖이면 False, 경로가 없으면 None과 판정 이유를 반환한다."""
    if polygon is None:
        return None, "path_unavailable"
    height_px, width_px = image_hw
    x1, y1, x2, y2 = bbox_xyxy
    if is_edge_cut(bbox_xyxy, width_px, config.edge_margin_px):
        return False, "edge_cut"
    if y2 - y1 < config.min_box_height_px:
        return False, "too_small"
    bottom_y = y2
    if config.hood_y_ratio is not None:
        bottom_y = min(y2, config.hood_y_ratio * height_px)
    if point_in_polygon((x1 + x2) / 2, bottom_y, polygon):
        return True, "inside"
    return False, "outside"


def display_level(in_path: bool | None, risk: str | None) -> Display:
    """경로 밖은 회색, 경로 안은 녹색. 위험 등급은 경로 안 객체에만 덮어쓴다.

    `in_path`가 None이면 판정할 경로가 없는 것(경로 모듈과 기본 사다리꼴 모두 없음)이다.
    12/9 팀 합의에 따라 회색으로 두고 "경로 판정 불가"로 표시한다. 차선을 못 찾은 프레임은
    기본 사다리꼴로 대신 판정하므로 여기에 오지 않는다.
    """
    if in_path is None:
        return "path_unknown"
    if in_path is False:
        return "out_of_path"
    if risk == "high":
        return "danger"
    if risk == "caution":
        return "caution"
    return "in_path"
