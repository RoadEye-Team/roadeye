"""Signed closing speed from token-joined, contiguous distance observations."""

from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, pairwise
from math import inf, isfinite, nextafter
from statistics import median
from threading import RLock

import numpy as np
from numpy.typing import NDArray

from .association import decimal_gap
from .continuity import image_expansion, reuse_reason
from .contract import BUMPER_RANGE, OPTICAL_Z, FrameContext, TrackedFrame, number
from .motion import trajectory_status


def _exact(value):
    return Fraction(str(value))


def _endpoint(value, *, lower):
    """Round outwards against the decimal spelling that a JSON reader receives."""
    try:
        rounded = float(value)
    except OverflowError:
        return None
    wire = _exact(rounded)
    if lower and wire > value:
        rounded = nextafter(rounded, -inf)
    if not lower and wire < value:
        rounded = nextafter(rounded, inf)
    return rounded if isfinite(rounded) else None


@dataclass(frozen=True)
class ValidatedProfile:
    """Integration-supplied bounds for a verified bumper method, calibration and clock."""

    method_id: str
    calibration_id: str
    range_min_m: float
    range_max_m: float
    max_error_m: float
    max_accel_mps2: float
    max_speed_mps: float
    max_age_ms: float

    def __post_init__(self):
        limits = (
            self.range_min_m,
            self.range_max_m,
            self.max_error_m,
            self.max_accel_mps2,
            self.max_speed_mps,
            self.max_age_ms,
        )
        if (
            not all(
                type(s) is str and s.strip()
                for s in (self.method_id, self.calibration_id)
            )
            or not all(number(v) and v >= 0 for v in limits)
            or self.range_min_m >= self.range_max_m
        ):
            raise ValueError("invalid validated profile")


@dataclass(frozen=True)
class _Sample:
    time_ms: Fraction
    distance: Fraction
    error: Fraction | None


def _empty(status):
    return {
        "speed_status": status,
        "diagnostic_closing_speed_mps": None,
        "closing_speed_mps": None,
        "speed_timestamp_ms": None,
        "speed_interval_mps": None,
        "distance_interval_m": None,
        "interval_timestamp_ms": None,
    }


def _covered(history, provenance, profile):
    if (
        profile is None
        or provenance["source"] != "measured"
        or provenance["range_ref"] != BUMPER_RANGE
        or (provenance["method_id"], provenance["calibration_id"])
        != (profile.method_id, profile.calibration_id)
    ):
        return False
    low, high, max_error = map(
        _exact, (profile.range_min_m, profile.range_max_m, profile.max_error_m)
    )
    return all(
        s.error is not None
        and s.error <= max_error
        and low <= s.distance - s.error
        and s.distance + s.error <= high
        for s in history
    )


def _consistent_means(history, accel, cap):
    # Consecutive interval means can change by at most A times their midpoint separation.
    low, high, previous_mid = -cap, cap, None
    for a, b in pairwise(history):
        mid = (a.time_ms + b.time_ms) / 2
        if previous_mid is not None:
            change = accel * (mid - previous_mid) / 1000
            low, high = max(-cap, low - change), min(cap, high + change)
        dt = (b.time_ms - a.time_ms) / 1000
        delta, error = a.distance - b.distance, a.error + b.error
        low, high = max(low, (delta - error) / dt), min(high, (delta + error) / dt)
        if low > high:
            return False
        previous_mid = mid
    return True


def _depth_break(history):
    changes = [abs(a.distance - b.distance) for a, b in pairwise(history)]
    variation = sum(changes)
    edge = changes.index(max(changes))
    jump = changes[edge]
    near = min(history[edge].distance, history[edge + 1].distance)
    if 4 * variation <= min(sample.distance for sample in history):
        return None
    # A box can resize over several frames. Look for a concentrated net step
    # relative to both the total range variation and actual elapsed media time.
    span = history[-1].time_ms - history[0].time_ms
    for end in range(len(history) - 1, 0, -1):
        for start in range(end - 1, -1, -1):
            a, b = history[start], history[end]
            if 2 * (b.time_ms - a.time_ms) > span:
                break
            delta = abs(b.distance - a.distance)
            if 4 * delta > min(a.distance, b.distance) and 5 * delta >= 4 * variation:
                # Keep the earliest sample already on the new plateau.
                while end > start + 1 and history[end - 1].distance == b.distance:
                    end -= 1
                return end
    if 4 * jump > near and 2 * jump > variation:
        a, b = history[edge], history[edge + 1]
        dt = b.time_ms - a.time_ms
        # Under constant acceleration without reversal, interval mean speed is
        # the speed at its midpoint. Its largest possible share of travel is
        # reached with zero speed at one end of the full window.
        twice_mid_offset = abs(
            (a.time_ms - history[0].time_ms) - (history[-1].time_ms - b.time_ms)
        )
        if jump * span**2 > variation * dt * (span + twice_mid_offset):
            return edge + 1
    return None


def _estimate(history, provenance, profile):
    bounded = _covered(history, provenance, profile)
    now = history[-1].time_ms
    if bounded:
        accel, cap = map(_exact, (profile.max_accel_mps2, profile.max_speed_mps))
        low, high = -cap, cap
        if not _consistent_means(history, accel, cap):
            return _empty("inconsistent_range")
    slopes = []
    for a, b in combinations(history, 2):
        dt = (b.time_ms - a.time_ms) / 1000
        slope = (a.distance - b.distance) / dt
        slopes.append(slope)
        if bounded:
            since_mid = (2 * now - a.time_ms - b.time_ms) / 2000
            radius = (a.error + b.error) / dt + accel * since_mid
            low, high = max(low, slope - radius), min(high, slope + radius)
            if low > high:
                return _empty("inconsistent_range")
    point = median(slopes)
    diagnostic = _endpoint(point, lower=False)
    if diagnostic is None:
        return _empty("unrepresentable_speed")
    if not bounded:
        return {**_empty("estimate_only"), "diagnostic_closing_speed_mps": diagnostic}
    status = trajectory_status(history, accel, cap, point)
    if status != "valid":
        return _empty(status)
    if not low <= point <= high:
        return _empty("changing_speed")
    bounds = (_endpoint(low, lower=True), _endpoint(high, lower=False))
    if None in bounds:
        return _empty("unrepresentable_speed")
    return {
        **_empty("valid"),
        "closing_speed_mps": float(point),
        "speed_interval_mps": bounds,
    }


def _project(row, profile, display_ms):
    if row["speed_status"] != "valid":
        return row
    if not number(display_ms):
        return {**row, **_empty("clock_unknown")}
    age_ms = _exact(display_ms) - _exact(row["speed_timestamp_ms"])
    if not 0 <= age_ms <= _exact(profile.max_age_ms):
        return {**row, **_empty("stale")}
    dt, accel = age_ms / 1000, _exact(profile.max_accel_mps2)
    low, high = map(_exact, row["speed_interval_mps"])
    distance, error = map(
        _exact, (row["distance"]["distance_m"], row["distance"]["error_m"])
    )
    drift = accel * dt**2 / 2
    gap = (
        _endpoint(distance - error - high * dt - drift, lower=True),
        _endpoint(distance + error - low * dt + drift, lower=False),
    )
    speed = (
        _endpoint(low - accel * dt, lower=True),
        _endpoint(high + accel * dt, lower=False),
    )
    if None in (*speed, *gap) or gap[0] <= 0:
        return {**row, **_empty("possible_contact")}
    return {
        **row,
        "distance_interval_m": gap,
        "speed_interval_mps": speed,
        "interval_timestamp_ms": display_ms,
    }


@dataclass(frozen=True)
class _SpeedState:
    context: FrameContext | None
    windows: dict
    joined: list
    capture: list
    image: NDArray[np.uint8] | None = None
    last_match_ms: dict = field(default_factory=dict)
    scale_steps: dict = field(default_factory=dict)


class SegmentSpeed:
    """One ordered segment of tracked frames. A new segment requires a new instance."""

    def __init__(
        self,
        run_id: str,
        video_id: str,
        segment_id: int = 0,
        *,
        profile: ValidatedProfile | None = None,
    ):
        self._scope = FrameContext(run_id, video_id, segment_id, 0, None).scope
        self._profile = profile
        self._state = _SpeedState(None, {}, [], [])
        self._lock = RLock()

    def update(
        self,
        frame: TrackedFrame,
        distances: dict | None = None,
        *,
        routes: list[dict] | None = None,
        source_image: NDArray[np.uint8] | None = None,
    ) -> list[dict]:
        """Join the frame's distance sidecar and return estimates at capture time.

        Reject foreign, reversed or conflicting frames. Join failures leave all
        histories intact. Pass an immutable BGR frame to enable visual continuity.
        The latest accepted image is borrowed until the next commit.
        An exact retry of the latest frame returns its result.
        """
        context = frame.context
        with self._lock:
            if context.scope != self._scope:
                raise ValueError("foreign_segment")
            joined = frame.join(distances, routes, include_optical_z=True)
            if (
                self._state.context is not None
                and context.frame_index <= self._state.context.frame_index
            ):
                if context.frame_index < self._state.context.frame_index:
                    raise ValueError("out_of_order")
                if context != self._state.context or joined != self._state.joined:
                    raise ValueError("conflicting_frame")
                return self.view(context.timestamp_ms)
            previous = {}
            before_ms = None
            prior = self._state
            if (
                source_image is not None
                and prior.image is not None
                and context.frame_index == prior.context.frame_index + 1
                and context.timestamp_ms is not None
                and prior.context.timestamp_ms is not None
                and context.timestamp_ms > prior.context.timestamp_ms
            ):
                before_ms = prior.context.timestamp_ms
                previous = {r["track_id"]: r for r in prior.capture}
            last_matches = {}
            scale_steps = {}
            windows, capture = {}, []
            for row in joined:
                tid = row["track_id"]
                evidence = None
                if (
                    previous
                    and decimal_gap(context.timestamp_ms, prior.context.timestamp_ms)
                    <= 150
                ):
                    last_match = prior.last_match_ms.get(tid)
                    if last_match is not None:
                        last_matches[tid] = last_match
                    evidence = reuse_reason(
                        row, previous.get(tid), last_match, prior.image, source_image
                    )
                observation = row
                if evidence in ("visual_match", "confirmed_followup"):
                    # Only optical depth reaches this branch. Keep assignment fields on the wire.
                    observation = {
                        **row,
                        "association": "confirmed",
                        "reuse_speed_history": True,
                    }
                history, result = self._observe(observation, context)
                if evidence == "visual_match":
                    if (result["diagnostic_closing_speed_mps"] or 0) > 0:
                        last_matches[tid] = context.timestamp_ms
                    else:
                        history, result = self._observe(row, context)
                        evidence = "speed_rejected"
                if source_image is not None:
                    result["diagnostic_history"] = evidence
                    if (
                        result["closing_speed_mps"] is None
                        and result["diagnostic_closing_speed_mps"] is None
                    ):
                        steps, estimate, status = image_expansion(
                            row,
                            previous.get(tid),
                            prior.scale_steps.get(tid, ()),
                            prior.image,
                            source_image,
                            before_ms=before_ms,
                            old_rows=prior.capture,
                            new_rows=joined,
                        )
                        result["image_ttc_status"] = status
                        # Never seed future histories with an ambiguous association.
                        if steps and row["association"] == "confirmed":
                            scale_steps[tid] = steps
                        if estimate is not None:
                            result["image_expansion"] = estimate
                if history:
                    windows[tid] = (row["range_provenance"], history)
                capture.append({**row, **result})
            result = self._project_rows(capture, context.timestamp_ms)
            self._state = _SpeedState(
                context,
                windows,
                joined,
                capture,
                source_image,
                last_matches,
                scale_steps,
            )
            return result

    def _observe(self, row, context):
        data = row["distance"]
        if data is None:
            return (), _empty("missing_range")
        if row["association"] != "confirmed":
            return (), _empty("ambiguous_identity")
        now = _exact(context.timestamp_ms)
        lineage, old = self._state.windows.get(row["track_id"], (None, ()))
        history = ()
        if (
            row["reuse_speed_history"]
            and lineage == row["range_provenance"]
            and self._state.context.frame_index + 1 == context.frame_index
            and 0 < now - old[-1].time_ms <= 150
        ):
            history = tuple(s for s in old[-63:] if now - s.time_ms <= 600)
        error = data["error_m"]
        history += (
            _Sample(
                now,
                _exact(data["distance_m"]),
                None if error is None else _exact(error),
            ),
        )
        if len(history) < 5 or now - history[0].time_ms < 400:
            return history, _empty("warming_up")
        if data["range_ref"] == OPTICAL_Z:
            restart = _depth_break(history)
            if restart is not None:
                return history[restart:], _empty("range_discontinuity")
        result = _estimate(history, row["range_provenance"], self._profile)
        if result["speed_status"] == "inconsistent_range":
            history = ()
        if result["speed_status"] in ("valid", "estimate_only"):
            result["speed_timestamp_ms"] = context.timestamp_ms
        return history, result

    def view(self, display_ms: float | None) -> list[dict]:
        """Project the latest capture to a display time in the same media clock."""
        with self._lock:
            return self._project_rows(self._state.capture, display_ms)

    def _project_rows(self, rows, display_ms):
        result = [deepcopy(_project(row, self._profile, display_ms)) for row in rows]
        for row in result:
            if row["timestamp_ms"] != display_ms:
                row.pop("image_expansion", None)
                row.pop("image_ttc_status", None)
        return result
