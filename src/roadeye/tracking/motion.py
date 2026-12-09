"""Exact bounds on reachable (distance, closing speed) across one measurement window."""

from itertools import pairwise


def _hull(points):
    """Convex hull in boundary order, including point and segment degeneracies."""
    ordered = sorted(set(points))
    if len(ordered) < 3:
        return ordered

    def chain(vertices):
        result = []
        for x, y in vertices:
            while len(result) >= 2:
                (a, b), (c, d) = result[-2:]
                if (c - a) * (y - b) > (d - b) * (x - a):
                    break
                result.pop()
            result.append((x, y))
        return result

    return chain(ordered)[:-1] + chain(reversed(ordered))[:-1]


def _clip(points, axis, bound, *, lower):
    """Intersect a convex polygon with one closed coordinate half-plane."""
    result = []
    for start, end in zip(points[-1:] + points[:-1], points):
        a, b = start[axis] - bound, end[axis] - bound
        if a * b < 0:
            f = a / (a - b)
            result.append(tuple(x + f * (y - x) for x, y in zip(start, end)))
        inside = b >= 0 if lower else b <= 0
        if inside:
            result.append(end)
    return result


def _expand(points, distance_delta, speed_delta):
    # Independent bounded control adds a line segment to the whole reachable set.
    return _hull(
        (d + sign * distance_delta, v + sign * speed_delta)
        for d, v in points
        for sign in (-1, 1)
    )


def _terminal_speeds(history, accel, cap, *, outer):
    first = history[0]
    states = _hull(
        (first.distance + e, v)
        for e in (-first.error, first.error)
        for v in (-cap, cap)
    )
    for left, right in pairwise(history):
        # Two half-intervals allow acceleration to change between observations.
        dt = (right.time_ms - left.time_ms) / 2000
        dv = accel * dt
        for _ in range(2):
            if outer:
                # For arbitrary bounded acceleration, both (mean - start speed)
                # and (end - mean speed) are bounded by A*dt/2. Relax their
                # correlation to get an enclosure of every physical trajectory.
                states = _expand(states, 0, dv / 2)
            states = [(d - v * dt, v) for d, v in states]
            if outer:
                states = _expand(states, 0, dv / 2)
            else:
                # Constant acceleration on this subinterval: each reachable
                # endpoint has a continuous witness through all preceding samples.
                states = _expand(states, -dv * dt / 2, dv)
            states = _clip(_clip(states, 1, -cap, lower=True), 1, cap, lower=False)
        states = _clip(states, 0, right.distance - right.error, lower=True)
        states = _clip(states, 0, right.distance + right.error, lower=False)
        if not states:
            return None
    speeds = [velocity for _, velocity in states]
    return min(speeds), max(speeds)


def trajectory_status(history, accel, cap, point):
    """Certify one common path; only call a window inconsistent if proven impossible."""
    # Constant closing speed is common and only needs a common distance intercept.
    if abs(point) <= cap:
        offsets = [
            s.distance + point * (s.time_ms - history[0].time_ms) / 1000
            for s in history
        ]
        if max(x - s.error for x, s in zip(offsets, history)) <= min(
            x + s.error for x, s in zip(offsets, history)
        ):
            return "valid"
    inner = _terminal_speeds(history, accel, cap, outer=False)
    if inner is not None and inner[0] <= point <= inner[1]:
        return "valid"
    outer = _terminal_speeds(history, accel, cap, outer=True)
    if outer is None:
        return "inconsistent_range"
    if inner is not None and not outer[0] <= point <= outer[1]:
        return "changing_speed"
    return "trajectory_unconfirmed"
