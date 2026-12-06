"""픽셀 차선에서 현재 차로와 좌우 마진을 계산한다."""

from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from .config import LaneConfig
from .contract import EgoLane, Polyline


def _ordered_points(lane: Polyline) -> NDArray[np.float64]:
    points = np.asarray(sorted(lane, key=lambda point: point[1]), dtype=np.float64)
    # 열 앵커에서 동일한 높이가 여러 번 검출되면 해당 행의 중앙값을 쓴다.
    rows, starts, counts = np.unique(
        points[:, 1], return_index=True, return_counts=True
    )
    if len(rows) == len(points):
        return points
    x = [
        np.median(points[start : start + count, 0])
        for start, count in zip(starts, counts)
    ]
    return np.column_stack((x, rows))


def select_ego_lane(
    lanes: list[Polyline], frame_shape: tuple[int, int], config: LaneConfig
) -> EgoLane | None:
    """차량 기준점을 감싸는 유효한 경계 쌍을 공통 관측 구간에서 반환한다."""
    height, width = frame_shape
    ego_x = width * config.ego_x_ratio
    reference_y = height * config.reference_y_ratio
    candidates = [_ordered_points(lane) for lane in lanes if len(lane) >= 2]
    best = None
    best_width = float("inf")

    for first, second in combinations(candidates, 2):
        top = max(first[0, 1], second[0, 1])
        bottom = min(first[-1, 1], second[-1, 1])
        if bottom < reference_y or bottom - top < height * config.min_span_ratio:
            continue

        # 두 경계의 절점을 모두 검사하면 절점 사이의 교차도 검출된다.
        y = np.union1d(first[:, 1], second[:, 1])
        y = y[(y >= top) & (y <= bottom)]
        left = np.interp(y, first[:, 1], first[:, 0])
        right = np.interp(y, second[:, 1], second[:, 0])
        if left[-1] > right[-1]:
            left, right = right, left
        if np.any(left >= right):
            continue

        near_y = np.linspace(max(top, reference_y), bottom, 3)
        near_left = np.interp(near_y, y, left)
        near_right = np.interp(near_y, y, right)
        near_width = near_right - near_left
        if (
            np.any(near_left >= ego_x)
            or np.any(near_right <= ego_x)
            or np.any(near_width < width * config.min_lane_width_ratio)
            or np.any(near_width > width * config.max_lane_width_ratio)
        ):
            continue
        mean_width = float(near_width.mean())
        if mean_width < best_width:
            best_width = mean_width
            best = {
                "left": np.column_stack((left, y)).tolist(),
                "right": np.column_stack((right, y)).tolist(),
            }
    return best


def _clip_edge(x: NDArray[np.float64], y: NDArray[np.float64], width: int) -> Polyline:
    # 화면 좌우 경계를 통과하는 높이도 남겨 잘린 영역의 모양을 보존한다.
    clipped_y = y
    for bound in (0, width):
        crossings = ((x[:-1] < bound) & (x[1:] > bound)) | (
            (x[:-1] > bound) & (x[1:] < bound)
        )
        offset = (bound - x[:-1][crossings]) / np.diff(x)[crossings]
        clipped_y = np.union1d(
            clipped_y, y[:-1][crossings] + offset * np.diff(y)[crossings]
        )
    clipped_x = np.interp(clipped_y, y, x).clip(0, width)
    return np.column_stack((clipped_x, clipped_y)).tolist()


def build_path_polygon(
    ego_lane: EgoLane, frame_shape: tuple[int, int], config: LaneConfig
) -> Polyline | None:
    """공통 높이에서 차로 폭에 비례한 마진을 더한 경로를 반환한다."""
    _, width = frame_shape
    left_x, y = np.asarray(ego_lane["left"]).T
    right_x = np.asarray(ego_lane["right"])[:, 0]
    if len(y) < 2 or np.any(np.diff(y) <= 0) or np.any(left_x >= right_x):
        return None
    margin = (right_x - left_x) * config.margin_ratio
    left_edge = _clip_edge(left_x - margin, y, width)
    right_edge = _clip_edge(right_x + margin, y, width)
    return left_edge + right_edge[::-1]
