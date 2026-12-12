"""픽셀 좌표로 표현한 차선에서 현재 차로를 찾고 좌우 여유 폭을 계산한다."""

from collections.abc import Iterable
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from .config import LaneConfig
from .contract import Direction, EgoLane, PathFailure, Polyline


def _ordered_points(lane: Polyline) -> NDArray[np.float64]:
    points = np.asarray(sorted(lane, key=lambda point: point[1]), dtype=np.float64)
    # 같은 높이에 검출점이 여러 개 있으면 x좌표의 중앙값을 사용한다.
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


def _shared_rows(
    boundaries: list[NDArray[np.float64]],
    height: int,
    config: LaneConfig,
    *,
    require_reference: bool = True,
) -> NDArray[np.float64] | None:
    top = max(points[0, 1] for points in boundaries)
    bottom = min(points[-1, 1] for points in boundaries)
    if require_reference and bottom < height * config.reference_y_ratio:
        return None
    if bottom - top < height * config.min_span_ratio:
        return None
    rows = np.unique(np.concatenate([points[:, 1] for points in boundaries]))
    return rows[(rows >= top) & (rows <= bottom)]


def _x_at(
    points: NDArray[np.float64], rows: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.interp(rows, points[:, 1], points[:, 0])


def _near_rows(
    rows: NDArray[np.float64], height: int, config: LaneConfig
) -> NDArray[np.float64]:
    return np.linspace(max(rows[0], height * config.reference_y_ratio), rows[-1], 3)


def _widths_in_range(
    widths: NDArray[np.float64], width: int, config: LaneConfig
) -> bool:
    return bool(
        np.all(
            (widths >= width * config.min_lane_width_ratio)
            & (widths <= width * config.max_lane_width_ratio)
        )
    )


def _valid_widths(
    left_x: NDArray[np.float64],
    right_x: NDArray[np.float64],
    rows: NDArray[np.float64],
    frame_shape: tuple[int, int],
    config: LaneConfig,
) -> bool:
    height, width = frame_shape
    if np.any(left_x >= right_x):
        return False
    widths = np.interp(_near_rows(rows, height, config), rows, right_x - left_x)
    return _widths_in_range(widths, width, config)


def align_lane(
    left: Polyline, right: Polyline, frame_shape: tuple[int, int], config: LaneConfig
) -> EgoLane | None:
    """두 경계가 함께 관측되는 높이에서 폭을 검사하고 경계를 같은 높이 좌표에 맞춘다."""
    if len(left) < 2 or len(right) < 2:
        return None
    boundaries = [_ordered_points(left), _ordered_points(right)]
    rows = _shared_rows(boundaries, frame_shape[0], config)
    if rows is None:
        return None
    left_x, right_x = (_x_at(points, rows) for points in boundaries)
    if not _valid_widths(left_x, right_x, rows, frame_shape, config):
        return None
    return {
        "left": np.column_stack((left_x, rows)).tolist(),
        "right": np.column_stack((right_x, rows)).tolist(),
    }


def near_lane_position(
    lane: EgoLane, frame_shape: tuple[int, int], config: LaneConfig
) -> tuple[float, float]:
    """정렬된 차로에서 차량의 상대 위치(왼쪽 0, 오른쪽 1)와 차로 폭을 반환한다."""
    height, width = frame_shape
    left_x, rows = np.asarray(lane["left"]).T
    right_x = np.asarray(lane["right"])[:, 0]
    near = _near_rows(rows, height, config)
    left = np.interp(near, rows, left_x)
    widths = np.interp(near, rows, right_x - left_x)
    return float(np.median((width * config.ego_x_ratio - left) / widths)), float(
        np.median(widths)
    )


def reference_lane_offset(
    lane: EgoLane, frame_shape: tuple[int, int], config: LaneConfig
) -> float | None:
    """영상의 기준 높이에서 좌우 경계에 대한 차량의 상대 위치를 반환한다."""
    height, width = frame_shape
    row = height * config.reference_y_ratio
    left_x, rows = np.asarray(lane["left"]).T
    if not rows[0] <= row <= rows[-1]:
        return None
    left = np.interp(row, rows, left_x)
    right = np.interp(row, rows, np.asarray(lane["right"])[:, 0])
    return float((width * config.ego_x_ratio - left) / (right - left))


def _has_inner_boundary(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    candidates: list[NDArray[np.float64]],
    frame_shape: tuple[int, int],
    config: LaneConfig,
) -> bool:
    height, width = frame_shape
    min_width = width * config.min_lane_width_ratio
    for inner in candidates:
        if inner is left or inner is right:
            continue
        rows = _shared_rows(
            [left, inner, right], height, config, require_reference=False
        )
        if rows is None:
            continue
        inner_x = _x_at(inner, rows)
        left_gap = inner_x - _x_at(left, rows)
        right_gap = _x_at(right, rows) - inner_x
        # 공통 구간 하단에서 두 차로 폭을 확인해 중복 검출을 제외한다.
        if (
            min(left_gap[-1], right_gap[-1]) >= min_width
            and np.all((left_gap > 0) & (right_gap > 0))
        ):
            return True
    return False


def select_ego_lane(
    lanes: list[Polyline],
    frame_shape: tuple[int, int],
    config: LaneConfig,
    *,
    inner_boundaries: Iterable[Polyline] = (),
) -> EgoLane | None:
    """차량 기준점을 감싸는 경계 쌍을 반환한다.

    inner_boundaries는 경계 쌍 내부에 다른 차선이 있는지 검사할 때만 사용한다.
    """
    height, width = frame_shape
    ego_x = width * config.ego_x_ratio
    candidates = [_ordered_points(lane) for lane in lanes if len(lane) >= 2]
    inner_candidates = candidates + [
        _ordered_points(lane) for lane in inner_boundaries if len(lane) >= 2
    ]
    best = None
    best_width = float("inf")

    for left_boundary, right_boundary in combinations(candidates, 2):
        y = _shared_rows([left_boundary, right_boundary], height, config)
        if y is None:
            continue

        left = _x_at(left_boundary, y)
        right = _x_at(right_boundary, y)
        if left[-1] > right[-1]:
            left_boundary, right_boundary = right_boundary, left_boundary
            left, right = right, left
        # 두 경계의 절점을 모두 검사하면 절점 사이의 교차도 검출된다.
        if np.any(left >= right):
            continue

        near_y = _near_rows(y, height, config)
        near_left = np.interp(near_y, y, left)
        near_right = np.interp(near_y, y, right)
        near_width = near_right - near_left
        if (
            np.any(near_left >= ego_x)
            or np.any(near_right <= ego_x)
            or not _widths_in_range(near_width, width, config)
        ):
            continue
        mean_width = float(near_width.mean())
        if mean_width < best_width and not _has_inner_boundary(
            left_boundary, right_boundary, inner_candidates, frame_shape, config
        ):
            best_width = mean_width
            best = {
                "left": np.column_stack((left, y)).tolist(),
                "right": np.column_stack((right, y)).tolist(),
            }
    return best


def select_target_lane(
    lanes: list[Polyline],
    source: EgoLane,
    direction: Direction,
    frame_shape: tuple[int, int],
    config: LaneConfig,
) -> EgoLane | None:
    """출발 차로와 경계를 공유하는 가장 가까운 목표 차로를 찾는다."""
    shared_side = "left" if direction == "left" else "right"
    shared = source[shared_side]
    shared_points = _ordered_points(shared)
    candidates = [(lane, _ordered_points(lane)) for lane in lanes if len(lane) >= 2]
    candidate_points = [points for _, points in candidates]
    options = []
    for outer, outer_points in candidates:
        if direction == "left":
            target = {"left": outer, "right": shared}
            left_points, right_points = outer_points, shared_points
        else:
            target = {"left": shared, "right": outer}
            left_points, right_points = shared_points, outer_points
        aligned = align_lane(target["left"], target["right"], frame_shape, config)
        if (
            aligned is not None
            and not _has_inner_boundary(
                left_points, right_points, candidate_points, frame_shape, config
            )
            and build_lane_change_polygon(
                source, target, direction, frame_shape, config
            )[0]
            is not None
        ):
            _, width = near_lane_position(aligned, frame_shape, config)
            options.append((width, target))
    if not options:
        return None
    options.sort(key=lambda option: option[0])
    if len(options) >= 2:
        _, source_width = near_lane_position(source, frame_shape, config)
        if (
            options[1][0] - options[0][0]
            <= source_width * config.lane_change.crossing_margin_ratio
        ):
            return None
    return options[0][1]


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


def build_lane_change_polygon(
    source: EgoLane,
    target: EgoLane,
    direction: Direction,
    frame_shape: tuple[int, int],
    config: LaneConfig,
) -> tuple[Polyline | None, PathFailure | None]:
    """두 차로를 합치고 목표 차로 바깥쪽으로만 마진을 적용한다."""
    height, width = frame_shape
    lanes = (
        [target["left"], source["left"], source["right"]]
        if direction == "left"
        else [source["left"], source["right"], target["right"]]
    )
    if any(len(lane) < 2 for lane in lanes):
        return None, "insufficient_common_span"
    boundaries = [_ordered_points(lane) for lane in lanes]
    rows = _shared_rows(boundaries, height, config)
    if rows is None:
        return None, "insufficient_common_span"
    left, shared, right = (_x_at(points, rows) for points in boundaries)
    if not (
        _valid_widths(left, shared, rows, frame_shape, config)
        and _valid_widths(shared, right, rows, frame_shape, config)
    ):
        return None, "invalid_path_polygon"
    if direction == "left":
        left = left - (shared - left) * config.margin_ratio
    else:
        right = right + (right - shared) * config.margin_ratio
    return _clip_edge(left, rows, width) + _clip_edge(right, rows, width)[::-1], None
