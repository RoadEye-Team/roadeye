"""Stabilize the lane corridor before rendering and vehicle classification."""

from dataclasses import dataclass, replace
from math import exp

import numpy as np

from .change_recovery import _x_at
from .contract import EgoLane, PathObservation, PathTransition, Polyline
from .geometry import align_lane, reference_lane_offset, select_ego_lane
from .optical import Boundary, curve_distance, match_curves

EDGE_HOLD_MS = 400
SINGLE_EDGE_HOLD_MS = 580
MAX_PAINT_AGE_MS = 650
SWITCH_FRAMES = 4
SWITCH_MS = 95
REACQUIRE_FRAMES = 6
MAX_FOLLOW_SPEED = 0.63  # fraction of image width per second
BLEND_MS = 90
MAX_CORRIDOR_GAP_MS = 250


def blend_lanes(before, target, fraction):
    """Blend x at the target's sample heights, keeping the two boundary orders."""
    if fraction >= 1.0:
        return target
    mixed = {}
    for side in ("left", "right"):
        old, new = np.asarray(before[side]), np.asarray(target[side])
        x = np.interp(new[:, 1], old[:, 1], old[:, 0])
        mixed[side] = np.column_stack((x + (new[:, 0] - x) * fraction, new[:, 1])).tolist()
    return mixed


def eligible(track, stamp):
    return track.source == "model" or (
        track.source == "paint" and track.observed_ms == stamp and track.flow_hits > 0
        and stamp - track.model_ms <= MAX_PAINT_AGE_MS
    )


@dataclass
class PendingPair:
    tracks: tuple[Boundary, Boundary]
    first_ms: int
    frames: int = 1


@dataclass
class DisplayTransition:
    origin: EgoLane
    started_ms: int
    duration_ms: int
    direction: str


@dataclass
class StabilizedGeometry:
    lane: EgoLane | None
    lanes: list[Polyline]
    observation: PathObservation
    observation_age_ms: int | None
    transition: PathTransition | None


class CorridorStabilizer:
    """Keep real boundary strokes separate from a time-blended path polygon."""

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.pair = None
        self.pending = None
        self.displayed = None
        self.physical = None
        self.outside_since = None
        self.last_stamp = None
        self.transition = None

    def _lane(self, pair, shape):
        return align_lane(pair[0].curve.tolist(), pair[1].curve.tolist(), shape, self.config)

    def _sample(self, lane, shape):
        if lane is None:
            return None
        y = shape[0] * self.config.reference_y_ratio
        left, right = (_x_at(lane[side], y) for side in ("left", "right"))
        if left is None or right is None:
            return None
        return (left + right) / 2, right - left

    def _same(self, first, second, shape):
        h, w = shape
        return all(
            curve_distance(a.curve, b.curve, h) < w * 0.045
            for a, b in zip(first, second, strict=True)
        )

    def _pending_ready(self, target, shape, stamp, minimum):
        if target is None:
            self.pending = None
            return False
        if self.pending is None or not self._same(self.pending.tracks, target, shape):
            self.pending = PendingPair(target, stamp)
        else:
            self.pending.tracks = target
            self.pending.frames += 1
        return self.pending.frames >= minimum and stamp - self.pending.first_ms >= SWITCH_MS

    def _follow_pair(self, usable, shape, stamp):
        if self.pair is None:
            return None
        h, w = shape
        matches = match_curves(
            [t.curve for t in self.pair], [t.curve for t in usable], h, w * 0.042
        )
        followed = [
            usable[matches[i]] if i in matches else replace(t, source="predicted")
            for i, t in enumerate(self.pair)
        ]
        if len(matches) == 1:
            # With one visible marking, carry only its measured frame-to-frame
            # lateral motion to the missing neighbor. The missing edge keeps its age.
            anchor = next(iter(matches))
            row = h * self.config.reference_y_ratio
            before, after = (self.pair[anchor].curve, followed[anchor].curve)
            if all(curve[0, 1] <= row <= curve[-1, 1] for curve in (before, after)):
                shift = np.interp(row, after[:, 1], after[:, 0]) - np.interp(
                    row, before[:, 1], before[:, 0]
                )
                missing_index = 1 - anchor
                missing = followed[missing_index]
                correction = np.array([np.clip(shift, -w * 0.025, w * 0.025), 0])
                followed[missing_index] = replace(missing, curve=missing.curve + correction)
        lane = self._lane(followed, shape)
        old = self._sample(self._lane(self.pair, shape), shape)
        current = self._sample(lane, shape)
        if not current or not old or not 0.68 <= current[1] / old[1] <= 1.40:
            return tuple(replace(t, source="predicted") for t in self.pair)
        return tuple(followed)

    def _expired(self, stamp):
        if self.pair is None:
            return True
        anchored = any(edge.observed_ms == stamp for edge in self.pair)
        allowance = SINGLE_EDGE_HOLD_MS if anchored else EDGE_HOLD_MS
        return any(stamp - edge.observed_ms > allowance for edge in self.pair)

    def _target_pair(self, models, paint, shape, stamp):
        lane = select_ego_lane(
            [track.curve.tolist() for track in models],
            shape,
            self.config,
            inner_boundaries=(track.curve.tolist() for track in paint),
        )
        if lane is None:
            return None, None
        h, w = shape
        matches = match_curves([np.asarray(lane[side]) for side in ("left", "right")],
                               [t.curve for t in models], h, w * 0.026)
        if len(matches) != 2:
            return None, None
        target = tuple(models[matches[i]] for i in (0, 1))
        offset = reference_lane_offset(lane, shape, self.config)
        if offset is None or not 0.07 <= offset <= 0.93:
            return None, None
        if self.pair is None:
            return target, "acquire"
        if self._same(self.pair, target, shape):
            return None, None

        source_lane = self._lane(self.pair, shape)
        source = self._sample(source_lane, shape)
        actual = self._sample(lane, shape)
        if source and actual and 0.62 <= actual[1] / source[1] <= 1.50:
            if curve_distance(self.pair[0].curve, target[1].curve, h) < w * 0.035:
                return target, "left"
            if curve_distance(self.pair[1].curve, target[0].curve, h) < w * 0.035:
                return target, "right"

        old_pair_expired = self._expired(stamp)
        if (old_pair_expired or (self.outside_since is not None and stamp - self.outside_since >= 420)):
            return target, "reacquire"
        return None, None

    def _adopt(self, target, lane, shape, stamp, direction):
        origin = self.displayed
        before, after = self._sample(origin, shape), self._sample(lane, shape)
        self.pair = target
        self.pending = None
        self.outside_since = None
        if before and after:
            distance = abs(before[0] - after[0])
            duration = max(420, round(1500 * distance / (MAX_FOLLOW_SPEED * shape[1])))
            self.transition = DisplayTransition(origin, stamp, duration, direction)
        else:
            self.transition = None
            self.physical = None

    def _following_fraction(self, current, target, shape, elapsed, tau):
        sample, goal = self._sample(current, shape), self._sample(target, shape)
        if sample is None or goal is None:
            return 1.0
        distance = abs(goal[0] - sample[0])
        allowed = shape[1] * MAX_FOLLOW_SPEED * elapsed / 1000
        speed_limit = allowed / distance if distance else 1.0
        return min(speed_limit, 1.0 - exp(-elapsed / tau))

    def update(self, tracks, shape, stamp, *, recovered_paint=()) -> StabilizedGeometry:
        elapsed = stamp - self.last_stamp if self.last_stamp is not None else 0
        if self.last_stamp is not None and not 0 < elapsed <= MAX_CORRIDOR_GAP_MS:
            self.reset()
            elapsed = 0
        self.last_stamp = stamp
        usable = tuple(replace(t) for t in tracks if eligible(t, stamp))
        self.pair = self._follow_pair((*recovered_paint, *usable), shape, stamp)
        physical = self._lane(self.pair, shape) if self.pair else None
        offset = reference_lane_offset(physical, shape, self.config) if physical else None
        if offset is None or -0.08 <= offset <= 1.08:
            self.outside_since = None
        elif self.outside_since is None:
            self.outside_since = stamp

        models = tuple(t for t in usable if t.source == "model" and t.observed_ms == stamp)
        paint = (t for t in usable if t.source == "paint")
        target, direction = self._target_pair(models, paint, shape, stamp)
        transitioning = (
            self.transition is not None
            and stamp - self.transition.started_ms < self.transition.duration_ms
        )
        minimum = REACQUIRE_FRAMES if direction == "reacquire" else SWITCH_FRAMES
        if self._pending_ready(target, shape, stamp, minimum) and not transitioning:
            physical = self._lane(target, shape)
            self._adopt(target, physical, shape, stamp, direction)

        state = "unavailable"
        progress = None
        switch_direction = None
        if physical is None or self._expired(stamp):
            self.displayed = self.physical = self.transition = None
        elif (
            self.outside_since is not None
            and stamp - self.outside_since > 600
            and self.transition is None
        ):
            self.displayed = self.physical = None
        else:
            state = "held" if any(t.source == "predicted" for t in self.pair) else "observed"
            # Only smear actual boundary estimates with their own previous estimates.
            # A new physical pair is installed as actual curves; only the fill moves between pairs.
            if self.physical is not None and (self.transition is None or stamp > self.transition.started_ms):
                physical = blend_lanes(self.physical, physical, 1.0 - exp(-elapsed / 60))
            self.physical = physical
            goal = physical
            if self.transition is not None:
                move = self.transition
                progress = min(1.0, (stamp - move.started_ms) / move.duration_ms)
                switch_direction = move.direction
                fraction = progress ** 2 * (3 - 2 * progress)
                goal = blend_lanes(move.origin, physical, fraction)
                if progress == 1.0:
                    self.transition = None
            if self.displayed is not None and elapsed > 0:
                alpha = self._following_fraction(self.displayed, goal, shape, elapsed, BLEND_MS)
                goal = blend_lanes(self.displayed, goal, alpha)
            self.displayed = goal

        pair = self.pair if self.physical is not None else None
        displayed_tracks = []
        if pair:
            displayed_tracks = [
                replace(t, curve=np.asarray(self.physical[side]))
                for t, side in zip(pair, ("left", "right"), strict=True)
            ]
        extras = [
            t for t in tracks
            if t.source == "model"
            and all(t.identity != edge.identity for edge in displayed_tracks)
            and all(
                curve_distance(t.curve, edge.curve, shape[0]) > shape[1] * 0.025
                for edge in displayed_tracks
            )
        ]
        transition = None
        if progress is not None and switch_direction in ("left", "right", "reacquire"):
            transition = {"direction": switch_direction, "progress": progress}
        lane = None
        if self.displayed is not None:
            lane = EgoLane(
                left=[point.copy() for point in self.displayed["left"]],
                right=[point.copy() for point in self.displayed["right"]],
            )
        return StabilizedGeometry(
            lane=lane,
            lanes=[edge.curve.tolist() for edge in extras + displayed_tracks],
            observation=state,
            observation_age_ms=max(stamp - edge.observed_ms for edge in pair) if pair else None,
            transition=transition,
        )
