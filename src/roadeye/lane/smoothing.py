"""앱에 반환할 경로 다각형의 외곽선을 평활화한다."""

import numpy as np

from .contract import Polyline

_KERNEL = np.array([1, 4, 6, 4, 1]) / 16


def smooth_path_outline(polygon: Polyline, frame_shape: tuple[int, int]) -> Polyline:
    """경로 외곽을 관측 높이 안에서 평활화하고 외곽선의 이동을 제한한다."""
    height, width = frame_shape
    points = np.asarray(polygon, dtype=np.float64)
    if len(points) < 6 or not np.isfinite(points).all():
        return polygon

    # 경로 생성기는 왼쪽을 위에서 아래로, 오른쪽을 아래에서 위로 넣는다.
    turn = int(np.argmax(points[:, 1])) + 1
    left, right = points[:turn], points[turn:][::-1]
    if min(len(left), len(right)) < 3:
        return polygon
    for edge in (left, right):
        if np.any(np.diff(edge[:, 1]) <= 0):
            return polygon
    if not np.array_equal(left[[0, -1], 1], right[[0, -1], 1]):
        return polygon

    top, bottom = left[[0, -1], 1]
    samples = int(np.ceil((bottom - top) * 80 / height)) + 1
    if samples < len(_KERNEL):
        return polygon
    sample_rows = np.linspace(top, bottom, samples)
    # 원본과 평활화 곡선의 절점을 모두 남겨 절점 사이의 최대 이동도 제한한다.
    rows = np.union1d(sample_rows, np.union1d(left[:, 1], right[:, 1]))

    max_shift_px = max(1.0, width * 0.005)
    edges = []
    for edge in (left, right):
        samples_x = np.interp(sample_rows, edge[:, 1], edge[:, 0])
        smoothed = np.convolve(np.pad(samples_x, 2, mode="edge"), _KERNEL, mode="valid")
        raw_x = np.interp(rows, edge[:, 1], edge[:, 0])
        shift = np.interp(rows, sample_rows, smoothed) - raw_x

        # 화면 가장자리에서 잘린 선과 경로의 시작·끝 위치는 보존한다.
        fixed = (raw_x <= 0) | (raw_x >= width)
        fixed[[0, -1]] = True
        shift[fixed] = 0
        if np.any(np.abs(shift) > 4 * max_shift_px):
            return polygon
        edges.append(raw_x + np.clip(shift, -max_shift_px, max_shift_px))

    left_x, right_x = edges
    if np.any(left_x >= right_x):
        return polygon
    return np.column_stack((left_x, rows)).tolist() + np.column_stack(
        (right_x[::-1], rows[::-1])
    ).tolist()
