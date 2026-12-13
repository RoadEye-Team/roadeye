"""Extend an assigned boundary using the changes in its observed terminal slope."""

import numpy as np


DECAY_HEIGHT = 0.10
MAX_SLOPE_CHANGE = 0.35


def terminal_branch(parts: list[np.ndarray]) -> np.ndarray | None:
    bottom = max(points[:, 1].max() for points in parts)
    branches = []
    for points in parts:
        distinct = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
        points = points[distinct]
        for oriented in (points, points[::-1]):
            breaks = np.flatnonzero(np.diff(oriented[:, 1]) <= 0) + 1
            for branch in np.split(oriented, breaks):
                if len(branch) > 1 and branch[-1, 1] == bottom:
                    branches.append(branch)
    return max(branches, key=lambda branch: np.ptp(branch[:, 1]), default=None)


def terminal_shape(branch: np.ndarray) -> tuple[float, float]:
    end_x, end_y = branch[-1]
    start_y = max(branch[0, 1], end_y - 0.13)
    y = np.linspace(start_y, end_y, 21) - end_y
    x = np.interp(y + end_y, branch[:, 1], branch[:, 0]) - end_x
    slope = float(np.dot(x, y) / np.dot(y, y))

    span = min(0.16, end_y - branch[0, 1])
    interior = (branch[:, 1] > end_y - span + 1e-7) & (branch[:, 1] < end_y)
    if span < 0.06 or not interior.any():
        return slope, 0.0

    t = np.linspace(-1.0, 0.0, 32)
    offsets = np.interp(end_y + span * t, branch[:, 1], branch[:, 0]) - end_x
    terms = np.column_stack((t, 0.5 * t**2))
    proximity = np.exp(t)
    weights = proximity
    for _ in range(4):
        scale = np.sqrt(weights)
        linear, quadratic = np.linalg.lstsq(
            terms * scale[:, None], offsets * scale, rcond=None
        )[0]
        residual = np.abs(offsets - terms @ [linear, quadratic])
        limit = max(0.001, 1.5 * np.median(residual))
        weights = proximity * np.minimum(1, limit / np.maximum(residual, 1e-12))

    slope = float(np.clip(linear / span, slope - MAX_SLOPE_CHANGE, slope + MAX_SLOPE_CHANGE))
    limit = MAX_SLOPE_CHANGE / DECAY_HEIGHT
    curvature = float(np.clip(quadratic / span**2, -limit, limit))
    return slope, curvature


def bottom_extension(
    parts: list[np.ndarray], bounds: tuple[int, int]
) -> np.ndarray | None:
    """Return an extrapolated segment in pixels, ending at the first image edge."""
    if not parts or min(bounds) <= 1:
        return None
    scale = np.asarray(bounds) - 1
    branch = terminal_branch([part / scale for part in parts])
    if branch is None:
        return None
    x, y = branch[-1]
    if y >= 1 or not 0 <= x <= 1:
        return None

    slope, curvature = terminal_shape(branch)
    rows = np.linspace(y, 1, 181)
    distance = rows - y
    decay = DECAY_HEIGHT
    # Curvature fades with distance, so the slope approaches a finite value.
    turn = decay * (distance + decay * np.expm1(-distance / decay))
    columns = x + slope * distance + curvature * turn
    path = np.column_stack((columns, rows))
    outside = np.flatnonzero((columns < 0) | (columns > 1))
    if len(outside):
        first = int(outside[0])
        edge = 0 if columns[first] < 0 else 1
        fraction = (edge - columns[first - 1]) / (columns[first] - columns[first - 1])
        exit_y = rows[first - 1] + fraction * (rows[first] - rows[first - 1])
        path = np.vstack((path[:first], [edge, exit_y]))
    # A boundary starting on the edge and pointing outward adds no segment.
    return path * scale if np.any(path[-1] != path[0]) else None
