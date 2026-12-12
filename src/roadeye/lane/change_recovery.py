"""Use weak detections and reconnect observed boundaries across a lane change."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import LaneConfig
from .contract import Direction, EgoLane, LaneChangeEvent, Polyline
from .geometry import align_lane, reference_lane_offset, select_ego_lane
from .temporal import TrackingResult, fit_observations
from .tracker import LaneChangeDecision, LaneChangeTracker

WEAK_MAX_AGE_MS = 240
RELINK_GAP_MS = 650
RECOVER_SETTLE_GAP_MS = 180
CANDIDATE_MAX_MS = 3600
PRE_CROSS_LOOKBACK_MS = 1200


def _x_at(curve: Polyline, row: float) -> float | None:
    points = np.asarray(curve)
    if not points[0, 1] <= row <= points[-1, 1]:
        return None
    return float(np.interp(row, points[:, 1], points[:, 0]))


def _curve_distance(a: Polyline, b: Polyline, height: int) -> float:
    """Use the shared road region, including samples above the crossing row."""
    first = np.asarray(a)
    second = np.asarray(b)
    top = max(first[0, 1], second[0, 1], height * 0.66)
    bottom = min(first[-1, 1], second[-1, 1], height * 0.98)
    if bottom - top < height * 0.08:
        return float("inf")
    rows = np.linspace(top, bottom, 7)
    delta = np.abs(
        np.interp(rows, first[:, 1], first[:, 0])
        - np.interp(rows, second[:, 1], second[:, 0])
    )
    return float(np.median(delta) + 0.25 * np.max(delta))


def _closest(
    edge: Polyline, curves: list[Polyline], shape: tuple[int, int], gate: float
) -> Polyline | None:
    if not curves:
        return None
    distances = [_curve_distance(edge, candidate, shape[0]) for candidate in curves]
    index = int(np.argmin(distances))
    if distances[index] > gate:
        return None
    nearby = sorted(distances)
    if len(nearby) > 1 and nearby[1] - nearby[0] < shape[1] * 0.012 and nearby[1] <= gate:
        return None
    return curves[index]


class _WeakMeasurements:
    def __init__(self):
        self.history: deque[tuple[int, list[Polyline]]] = deque()

    def update(
        self, candidates: list[Polyline], strong: list[Polyline],
        shape: tuple[int, int], stamp: int,
    ) -> list[Polyline]:
        height, width = shape
        while self.history and stamp - self.history[0][0] > WEAK_MAX_AGE_MS:
            self.history.popleft()
        accepted = []
        for curve in fit_observations(candidates, height, width):
            lane = curve.tolist()
            if any(
                _curve_distance(lane, existing, height) <= width * 0.035
                for existing in [*strong, *accepted]
            ):
                continue
            for _, references in reversed(self.history):
                reference = _closest(lane, references, shape, width * 0.035)
                if reference is not None:
                    accepted.append(lane)
                    break
        self.history.append((stamp, strong))
        return accepted


@dataclass
class _BoundarySample:
    curve: Polyline
    ms: int


@dataclass
class _Crossing:
    direction: Direction
    shared: _BoundarySample
    source_width: float
    started_ms: int
    last_pre_ms: int
    first_post_ms: int | None = None
    last_target_ms: int | None = None
    measured_settle_ms: int = 0


@dataclass(frozen=True)
class _Confirmation:
    decision: LaneChangeDecision
    interval_ms: tuple[int, int]


class _GapRecovery:
    """A confirmation path that can reconnect a temporarily missing marking."""

    def __init__(self, config: LaneConfig):
        self.config = config
        self.source_width = 0.0
        self.boundaries: dict[Direction, _BoundarySample] = {}
        self.history: dict[Direction, deque[tuple[int, float]]] = {
            "left": deque(), "right": deque(),
        }
        self.candidate: _Crossing | None = None
        self._last_frame_ms: int | None = None

    def _install(
        self, source: EgoLane, shape: tuple[int, int], stamp: int
    ) -> None:
        row = shape[0] * self.config.reference_y_ratio
        left, right = _x_at(source["left"], row), _x_at(source["right"], row)
        if left is None or right is None or right <= left:
            return
        self.source_width = right - left
        self.boundaries = {
            "left": _BoundarySample(source["left"], stamp),
            "right": _BoundarySample(source["right"], stamp),
        }
        for history in self.history.values():
            history.clear()
        self.candidate = None

    def _relink(
        self, sample: _BoundarySample, curves: list[Polyline],
        shape: tuple[int, int], stamp: int,
    ) -> Polyline | None:
        elapsed = stamp - sample.ms
        if elapsed > RELINK_GAP_MS:
            return None
        # The gate grows with the time since the last actual image measurement.
        gate = min(self.source_width * 0.38, shape[1] * (0.026 + 0.00011 * elapsed))
        return _closest(sample.curve, curves, shape, gate)

    def _arm(
        self, strong: list[Polyline], combined: list[Polyline],
        shape: tuple[int, int], stamp: int,
    ) -> None:
        center = shape[1] * self.config.ego_x_ratio
        row = shape[0] * self.config.reference_y_ratio
        if all(
            stamp - sample.ms > RELINK_GAP_MS for sample in self.boundaries.values()
        ):
            current = select_ego_lane(strong, shape, self.config)
            if current is not None:
                offset = reference_lane_offset(current, shape, self.config)
                if offset is not None and 0.12 <= offset <= 0.88:
                    self._install(current, shape, stamp)
            return
        for direction in ("left", "right"):
            previous = self.boundaries[direction]
            edge = self._relink(previous, combined, shape, stamp)
            if edge is None:
                continue
            self.boundaries[direction] = _BoundarySample(edge, stamp)
            edge_x = _x_at(edge, row)
            if edge_x is None:
                continue
            before = center - edge_x if direction == "left" else edge_x - center
            fraction = before / self.source_width
            history = self.history[direction]
            while history and stamp - history[0][0] > PRE_CROSS_LOOKBACK_MS:
                history.popleft()
            earlier = max((item[1] for item in history), default=fraction)
            history.append((stamp, fraction))
            if (
                0 <= fraction <= self.config.lane_change.approach_ratio
                and earlier - fraction >= self.config.lane_change.min_shift_ratio
            ):
                self.candidate = _Crossing(
                    direction, _BoundarySample(edge, stamp), self.source_width, stamp, stamp,
                )
                return
        # Refresh the width while the same two physical boundaries are still observed.
        left, right = self.boundaries["left"], self.boundaries["right"]
        if left.ms == right.ms == stamp:
            lane = align_lane(left.curve, right.curve, shape, self.config)
            if lane is not None:
                offset = reference_lane_offset(lane, shape, self.config)
                lx, rx = _x_at(lane["left"], row), _x_at(lane["right"], row)
                if offset is not None and 0.25 <= offset <= 0.75 and lx is not None and rx is not None:
                    measured_width = rx - lx
                    self.source_width = 0.9 * self.source_width + 0.1 * measured_width

    def _target(
        self, candidate: _Crossing, shared: Polyline, strong: list[Polyline],
        shape: tuple[int, int],
    ) -> EgoLane | None:
        # Only the shared marking may be a weak candidate. The outer boundary
        # must be a current standard measurement.
        target = select_ego_lane([*strong, shared], shape, self.config)
        if target is None:
            return None
        shared_side = "right" if candidate.direction == "left" else "left"
        if _curve_distance(target[shared_side], shared, shape[0]) > shape[1] * 0.027:
            return None
        row = shape[0] * self.config.reference_y_ratio
        left = _x_at(target["left"], row)
        right = _x_at(target["right"], row)
        if left is None or right is None:
            return None
        if not 0.55 <= (right - left) / candidate.source_width <= 1.55:
            return None
        return target

    def update(
        self, strong: list[Polyline], weak: list[Polyline], shape: tuple[int, int],
        stamp: int, decision: LaneChangeDecision,
    ) -> _Confirmation | None:
        previous_frame_ms = self._last_frame_ms
        self._last_frame_ms = stamp
        if decision.event is not None:
            if decision.ego_lane is not None:
                self._install(decision.ego_lane, shape, stamp)
            return None
        combined = [*strong, *weak]
        candidate = self.candidate
        if candidate is None:
            self._arm(strong, combined, shape, stamp)
            return None
        if stamp - candidate.started_ms > CANDIDATE_MAX_MS or stamp - candidate.shared.ms > RELINK_GAP_MS:
            self.candidate = None
            return None
        edge = self._relink(candidate.shared, combined, shape, stamp)
        if edge is None:
            return None
        candidate.shared = _BoundarySample(edge, stamp)
        row = shape[0] * self.config.reference_y_ratio
        edge_x = _x_at(edge, row)
        if edge_x is None:
            return None
        center = shape[1] * self.config.ego_x_ratio
        after = edge_x - center if candidate.direction == "left" else center - edge_x
        fraction = after / candidate.source_width
        if fraction < -0.38:
            self.candidate = None
            return None
        if fraction <= 0:
            candidate.last_pre_ms = stamp
            candidate.first_post_ms = None
            candidate.last_target_ms = None
            candidate.measured_settle_ms = 0
            return None
        if fraction < self.config.lane_change.crossing_margin_ratio:
            return None
        if candidate.first_post_ms is None:
            candidate.first_post_ms = stamp
        target = self._target(candidate, edge, strong, shape)
        if target is None:
            return None
        offset = reference_lane_offset(target, shape, self.config)
        margin = self.config.lane_change.crossing_margin_ratio
        if offset is None or not margin <= offset <= 1 - margin:
            return None

        if candidate.last_target_ms is not None:
            interval = stamp - candidate.last_target_ms
            if interval > RECOVER_SETTLE_GAP_MS:
                candidate.measured_settle_ms = 0
            elif candidate.last_target_ms == previous_frame_ms:
                candidate.measured_settle_ms += interval
        candidate.last_target_ms = stamp
        if candidate.measured_settle_ms < self.config.lane_change.settle_ms:
            return None

        event: LaneChangeEvent = {
            "direction": candidate.direction,
            "transition_ms": candidate.first_post_ms,
            "confirmed_ms": stamp,
        }
        interval_ms = (candidate.last_pre_ms, candidate.first_post_ms)
        self._install(target, shape, stamp)
        return _Confirmation(LaneChangeDecision("keep", target, event=event), interval_ms)

class TemporalLaneChange:
    """Keep weak candidates and recovered events on the lane-change branch."""

    def __init__(self, config: LaneConfig, tracker: LaneChangeTracker):
        self._config = config
        self._tracker = tracker
        self.reset()

    def reset(self) -> None:
        self._weak = _WeakMeasurements()
        self._recovery = _GapRecovery(self._config)

    def update(
        self, tracked: TrackingResult, candidates: list[Polyline],
        shape: tuple[int, int], *, frame_index: int, timestamp_ms: int,
        diagnostics: dict | None = None,
    ) -> LaneChangeDecision:
        strong = list(tracked.measurements)
        weak = self._weak.update(candidates, strong, shape, timestamp_ms)
        decision = self._tracker.update(
            [*tracked.path["lanes"], *weak], shape, frame_index=frame_index,
            timestamp_ms=timestamp_ms, measured=tuple([*strong, *weak]),
        )
        recovered = self._recovery.update(strong, weak, shape, timestamp_ms, decision)
        if recovered is not None:
            self._tracker.reset()
            decision = recovered.decision
        if diagnostics is not None:
            diagnostics["weak_lanes"] = weak
            diagnostics.update(self._tracker.diagnostics(timestamp_ms))
            diagnostics["crossing_interval_ms"] = recovered.interval_ms if recovered else None
        return decision
