"""Robust spline fitting and temporal tracking for RoadEye video."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline
from scipy.optimize import linear_sum_assignment

from .config import LaneConfig
from .contract import EgoLane, PathResult, Polyline
from .geometry import align_lane, build_path_polygon, select_ego_lane

Points = NDArray[np.float64]
_SAMPLE_COUNT = 56
_MAX_TENTATIVE_GAP_MS = 200
_SPLINE = BSpline([0, 0, 0, 0, 1 / 3, 2 / 3, 1, 1, 1, 1], np.eye(6), 3)
_CURVATURE = 0.025 * _SPLINE(np.linspace(0, 1, 9), nu=2)


@dataclass
class _Track:
    identity: int
    points: Points
    last_observation: Points
    observed_ms: int
    velocity_px_s: float = 0.0
    hits: int = 1
    observation_gain: float = 1.0


@dataclass(frozen=True)
class TrackingResult:
    path: PathResult
    mode: Literal["observed", "held", "unavailable"]
    age_ms: int | None
    observed_lines: int
    tracked_lines: int
    measurements: tuple[Polyline, ...]
    observed_curves: tuple[Polyline, ...]


def _plausible(points: Points, height: int, width: int) -> bool:
    dx, dy = np.diff(points, axis=0).T
    lateral_reversal = np.abs(dx).sum() - abs(dx.sum())
    return bool(
        lateral_reversal <= width * 0.10
        and np.max(np.abs(dx / dy)) <= 3.0 * width / height
    )


def _fit(points: Polyline, height: int, width: int) -> Points | None:
    """Fit x(y) with Huber weights so stray anchor points carry less weight."""
    coords = np.asarray(points, dtype=np.float64)
    if len(coords) < 6:
        return None
    finite = np.isfinite(coords).all(axis=1)
    x, y = coords[finite].T
    rows, groups = np.unique(y, return_inverse=True)
    if len(rows) < 6 or rows[-1] - rows[0] < height * 0.10:
        return None
    columns = np.array([np.median(x[groups == i]) for i in range(len(rows))])
    t = (rows - rows[0]) / (rows[-1] - rows[0])
    design = _SPLINE(t)
    weights = np.ones(len(rows))
    for _ in range(4):
        scale = np.sqrt(weights)
        system = np.vstack((scale[:, None] * design, _CURVATURE))
        target = np.r_[scale * columns, np.zeros(len(_CURVATURE))]
        coeff = np.linalg.lstsq(system, target, rcond=None)[0]
        residual = columns - design @ coeff
        mad = np.median(np.abs(residual - np.median(residual)))
        limit = max(width * 0.0015, 1.5 * 1.4826 * mad)
        weights = limit / np.maximum(limit, np.abs(residual))

    samples = np.linspace(0, 1, _SAMPLE_COUNT)
    x_fit = (_SPLINE(samples) @ coeff).clip(0, width)
    y_fit = np.linspace(rows[0], rows[-1], _SAMPLE_COUNT)
    fitted = np.column_stack((x_fit, y_fit))
    if not _plausible(fitted, height, width) or np.quantile(np.abs(residual), 0.8) > width * 0.035:
        return None
    return fitted


def _differences(a: Points, b: Points, height: int) -> NDArray[np.float64]:
    top = max(a[0, 1], b[0, 1])
    bottom = min(a[-1, 1], b[-1, 1])
    if bottom - top < 0.08 * height:
        return np.empty(0)
    rows = np.linspace(top, bottom, 16)
    return np.interp(rows, a[:, 1], a[:, 0]) - np.interp(rows, b[:, 1], b[:, 0])


def _match(
    tracks: list[_Track], observations: list[Points], height: int, width: int
) -> list[tuple[int, int]]:
    gate = width * 0.055
    invalid = gate * (len(tracks) + len(observations) + 1)
    cost = np.full((len(tracks), len(observations)), invalid)
    for i, track in enumerate(tracks):
        for j, observation in enumerate(observations):
            delta = np.abs(_differences(track.points, observation, height))
            if len(delta):
                distance = np.median(delta) + 0.25 * np.quantile(delta, 0.9)
                if distance <= gate:
                    cost[i, j] = distance
    before, current = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(before, current, strict=True) if cost[i, j] <= gate]


def _distinct(observation: Points, accepted: list[Points], height: int, width: int) -> bool:
    for other in accepted:
        delta = np.abs(_differences(observation, other, height))
        if len(delta) and np.quantile(delta, 0.8) < width * 0.018:
            return False
    return True


def fit_observations(lanes: list[Polyline], height: int, width: int) -> list[Points]:
    observations: list[Points] = []
    for lane in lanes:
        fitted = _fit(lane, height, width)
        if fitted is not None and _distinct(fitted, observations, height, width):
            observations.append(fitted)
    return observations


class TemporalLaneTracker:
    def __init__(self, config: LaneConfig, *, hold_ms: int = 400):
        if hold_ms <= 0:
            raise ValueError("hold_ms must be positive")
        self.config = config
        self.hold_ms = hold_ms
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 0
        self._frame_shape: tuple[int, int] | None = None
        self._last_ms: int | None = None
        self._last_path_ms: int | None = None
        self._ego_ids: tuple[int, int] | None = None
        self._last_ego: EgoLane | None = None
        self._last_polygon: Polyline | None = None
        self._nominal_width: float | None = None
        self._pending_ids: tuple[int, int] | None = None
        self._pending_frames = 0

    def update(
        self, lanes: list[Polyline], frame_shape: tuple[int, int], timestamp_ms: int
    ) -> TrackingResult:
        height, width = frame_shape
        if self._last_ms is not None and (
            frame_shape != self._frame_shape or timestamp_ms <= self._last_ms
        ):
            self.reset()
        elapsed_s = 0.0 if self._last_ms is None else (timestamp_ms - self._last_ms) / 1000
        self._last_ms = timestamp_ms
        self._frame_shape = frame_shape

        observations = fit_observations(lanes, height, width)
        self._predict(elapsed_s, timestamp_ms, width)
        matched = _match(self._tracks, observations, height, width)
        matched_observations = {j for _, j in matched}
        for i, j in matched:
            self._correct(self._tracks[i], observations[j], timestamp_ms, height, width)
        for index, observation in enumerate(observations):
            if index not in matched_observations:
                self._tracks.append(
                    _Track(self._next_id, observation.copy(), observation, timestamp_ms)
                )
                self._next_id += 1

        confirmed = [track for track in self._tracks if track.hits >= 2]
        projected = [track.points.tolist() for track in confirmed]
        measurements = tuple(
            track.last_observation.tolist() for track in confirmed
            if track.observed_ms == timestamp_ms
        )
        fresh = [track for track in confirmed if track.observed_ms == timestamp_ms]
        # A new path requires two independently observed boundaries. Held tracks
        # can maintain the last pair but cannot refresh its expiration time.
        ego = select_ego_lane([track.points.tolist() for track in fresh], frame_shape, self.config)
        polygon = None if ego is None else build_path_polygon(ego, frame_shape, self.config)
        age = None if self._last_path_ms is None else timestamp_ms - self._last_path_ms
        if ego is not None and polygon is not None:
            identities = (self._track_for(ego["left"], fresh), self._track_for(ego["right"], fresh))
            ego_width = self._width_at_reference(ego, height)
            if self._accept_pair(identities, ego_width, age):
                self._ego_ids = identities
                self._last_path_ms = timestamp_ms
                self._last_ego, self._last_polygon = deepcopy((ego, polygon))
                if self._nominal_width is None or (age is not None and age >= self.hold_ms):
                    self._nominal_width = ego_width
                else:
                    self._nominal_width = 0.93 * self._nominal_width + 0.07 * ego_width
                return self._result(projected, ego, polygon, "observed", 0, len(observations), measurements)
        else:
            self._pending_ids, self._pending_frames = None, 0

        if age is not None and age < self.hold_ms:
            ego, polygon = self._held_path(frame_shape)
            return self._result(projected, ego, polygon, "held", age, len(observations), measurements)
        return self._result(projected, None, None, "unavailable", age, len(observations), measurements)

    def _accept_pair(self, identities: tuple[int, int], width: float, age: int | None) -> bool:
        has_prior = age is not None and age < self.hold_ms and self._nominal_width is not None
        if has_prior and not 0.62 <= width / self._nominal_width <= 1.45:
            # When an inner marking disappears, the next outer marking can create
            # an apparent lane almost twice as wide. Do not refresh with that pair.
            self._pending_ids, self._pending_frames = None, 0
            return False
        if not has_prior or self._ego_ids == identities:
            self._pending_ids, self._pending_frames = None, 0
            return True
        if self._pending_ids != identities:
            self._pending_ids, self._pending_frames = identities, 0
        self._pending_frames += 1
        return self._pending_frames >= 3

    def _width_at_reference(self, ego: EgoLane, height: int) -> float:
        row = height * self.config.reference_y_ratio
        left, right = (np.asarray(ego[side]) for side in ("left", "right"))
        return float(np.interp(row, right[:, 1], right[:, 0]) - np.interp(row, left[:, 1], left[:, 0]))

    def _predict(self, elapsed_s: float, timestamp_ms: int, width: int) -> None:
        self._tracks = [
            track for track in self._tracks
            if timestamp_ms - track.observed_ms <= (
                _MAX_TENTATIVE_GAP_MS if track.hits < 2 else self.hold_ms - 1
            )
        ]
        # Exponentially damp velocity, limiting drift even if every point is missing.
        decay_s = 0.18
        decay = np.exp(-elapsed_s / decay_s)
        for track in self._tracks:
            shift = track.velocity_px_s * decay_s * (1 - decay)
            track.points[:, 0] = (track.points[:, 0] + shift).clip(0, width)
            track.velocity_px_s *= decay

    @staticmethod
    def _correct(track: _Track, observation: Points, stamp: int, height: int, width: int) -> None:
        previous_raw = _differences(observation, track.last_observation, height)
        if len(previous_raw):
            elapsed_s = (stamp - track.observed_ms) / 1000
            speed = np.median(previous_raw) / elapsed_s
            speed = np.clip(speed, -width * 0.8, width * 0.8)
            track.velocity_px_s = 0.72 * track.velocity_px_s + 0.28 * float(speed)

        rows = observation[:, 1]
        supported = (rows >= track.points[0, 1]) & (rows <= track.points[-1, 1])
        corrected = observation.copy()
        prior = np.interp(rows[supported], track.points[:, 1], track.points[:, 0])
        residual = observation[supported, 0] - prior
        # Follow a coherent lateral change faster than isolated shape noise.
        shift = abs(float(np.median(residual))) if len(residual) else 0.0
        gain = float(np.clip(0.22 + 0.36 * shift / (width * 0.035), 0.22, 0.58))
        corrected[supported, 0] = prior + gain * residual
        if _plausible(corrected, height, width):
            track.points = corrected
            track.observation_gain = gain
        else:
            track.points = observation.copy()
            track.observation_gain = 1.0
        track.last_observation = observation
        track.observed_ms = stamp
        track.hits += 1

    def diagnostics(self, timestamp_ms: int) -> dict:
        """Snapshot the same confirmed curves that are published in PathResult."""
        return {
            "tracks": [
                {
                    "id": track.identity,
                    "age_ms": timestamp_ms - track.observed_ms,
                    "lateral_px_s": track.velocity_px_s,
                    "gain": track.observation_gain if timestamp_ms == track.observed_ms else None,
                    "observations": track.hits,
                }
                for track in self._tracks if track.hits >= 2
            ],
            "ego_ids": self._ego_ids,
            "pending_pair": self._pending_ids,
            "pending_frames": self._pending_frames,
            "nominal_width_px": self._nominal_width,
            "hold_ms": self.hold_ms,
        }

    @staticmethod
    def _track_for(edge: Polyline, tracks: list[_Track]) -> int:
        x, y = np.asarray(edge).T

        def error(track: _Track) -> float:
            if y[0] < track.points[0, 1] or y[-1] > track.points[-1, 1]:
                return float("inf")
            trace = np.interp(y, track.points[:, 1], track.points[:, 0])
            return float(np.max(np.abs(x - trace)))

        return min(tracks, key=error).identity

    def _held_path(self, frame_shape: tuple[int, int]) -> tuple[EgoLane | None, Polyline | None]:
        active = {track.identity: track for track in self._tracks}
        if self._ego_ids is not None and all(identity in active for identity in self._ego_ids):
            left, right = (active[i].points.tolist() for i in self._ego_ids)
            ego = align_lane(left, right, frame_shape, self.config)
            if ego is not None:
                polygon = build_path_polygon(ego, frame_shape, self.config)
                if polygon is not None:
                    return ego, polygon
        # If the predicted edges stop forming a valid pair, hold the last valid shape.
        return deepcopy((self._last_ego, self._last_polygon))

    def _result(
        self,
        lanes: list[Polyline],
        ego: EgoLane | None,
        polygon: Polyline | None,
        mode: Literal["observed", "held", "unavailable"],
        age: int | None,
        observed: int,
        measurements: tuple[Polyline, ...],
    ) -> TrackingResult:
        path: PathResult = {
            "status": "ok" if polygon is not None else "unavailable",
            "reason": None if polygon is not None else (
                "no_valid_boundary_pair" if lanes else "no_lane_detected"
            ),
            "lanes": lanes,
            "ego_lane": ego,
            "path_polygon": polygon,
        }
        observed_curves = tuple(
            track.points.tolist()
            for track in self._tracks
            if track.hits >= 2 and track.observed_ms == self._last_ms
        )
        return TrackingResult(
            path, mode, age, observed, len(self._tracks), measurements, observed_curves
        )
