"""Atomic frame ingestion and same-clock display queries for one ordered stream."""

import hashlib
import json
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
from threading import RLock

from .association import decimal_gap
from .box_motion import BoxMotion
from .contract import FrameContext, number
from .speed import SegmentSpeed, ValidatedProfile, _empty
from .tracker import SegmentTracker


def _ordered_rows(rows):
    if type(rows) is not list or not all(
        isinstance(r, dict) and isinstance(r.get("detection_token"), str) for r in rows
    ):
        raise ValueError("bad_batch")
    return sorted(rows, key=lambda r: r["detection_token"])


def _check_wire_types(value):
    # json.dumps silently converts tuples to arrays and non-string keys to strings.
    if type(value) is list:
        for item in value:
            _check_wire_types(item)
    elif type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("expected JSON object key")
            _check_wire_types(item)
    elif value is not None and type(value) not in (str, int, float, bool):
        raise TypeError("expected JSON input")


def _fingerprint(context, detections, distances, routes):
    if distances is not None:
        if not isinstance(distances, dict):
            raise ValueError("bad_batch")
        rows = []
        for row in _ordered_rows(distances.get("objects")):
            if "distance_m" in row:
                # Encode this scalar separately: NaN and ±Infinity are unusable
                # measurements, but each must be distinguishable from null or a correction.
                value = row["distance_m"]
                _check_wire_types(value)
                row = {
                    **row,
                    "distance_m": json.dumps(value, sort_keys=True, allow_nan=True),
                }
            rows.append(row)
        distances = {**distances, "objects": rows}
    payload = [asdict(context), detections, distances, _ordered_rows(routes)]
    _check_wire_types(payload)
    wire = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(wire.encode()).digest()


def _path_status(route, capture_ms, display_ms):
    if route is not None and route.get("state") in ("in_path", "out_of_path"):
        end = route.get("valid_until_ms", capture_ms)
        if number(end) and display_ms <= end:
            return route["state"]
    return "unknown"


def _threshold(row, seconds):
    if row["path_status"] != "in_path" or row["speed_status"] != "valid":
        return "unknown"
    low, high = (Fraction(str(x)) for x in row["distance_interval_m"])
    slow, fast = (Fraction(str(x)) for x in row["speed_interval_mps"])
    if low >= seconds * fast:
        return "outside"
    if high < seconds * slow:
        return "inside"
    return "unknown"


@dataclass(frozen=True)
class _Commit:
    tracker: SegmentTracker
    speed: SegmentSpeed
    context: FrameContext | None
    last_valid: dict
    lost: list
    ledger: dict
    box_motion: BoxMotion | None


@dataclass
class _Segment:
    scope: tuple[str, str, int]
    used_scopes: frozenset[tuple[str, str, int]]
    max_age_ms: float
    commit: _Commit
    display_index: int = -1
    display_ms: float = -1


class FrameDelivery:
    """accept() acknowledges a whole frame. Only view() publishes display values."""

    def __init__(
        self,
        run_id,
        video_id,
        segment_id=0,
        *,
        profile=None,
        image_size_px: tuple[int, int] | None = None,
    ):
        self._lock = RLock()
        self._segment: _Segment | None = None
        self.reset(
            run_id, video_id, segment_id, profile=profile, image_size_px=image_size_px
        )

    def reset(
        self,
        run_id,
        video_id,
        segment_id,
        *,
        profile=None,
        image_size_px: tuple[int, int] | None = None,
    ):
        """Seek/restart with a fresh scope and its independently selected bounds."""
        with self._lock:
            scope = FrameContext(run_id, video_id, segment_id, 0, None).scope
            used = (
                self._segment.used_scopes if self._segment is not None else frozenset()
            )
            if scope in used:
                raise ValueError("reset requires a fresh segment")
            if profile is not None and not isinstance(profile, ValidatedProfile):
                raise ValueError("expected validated profile")
            commit = _Commit(
                SegmentTracker(*scope),
                SegmentSpeed(*scope, profile=profile),
                None,
                {},
                [],
                {},
                BoxMotion(image_size_px) if image_size_px is not None else None,
            )
            self._segment = _Segment(
                scope, used | {scope}, profile.max_age_ms if profile else 0, commit
            )

    def accept(
        self,
        context: FrameContext,
        detections: list,
        distances=None,
        routes=None,
        *,
        source_image=None,
    ) -> str:
        """Commit missing ranges at the deadline when distances is None.

        Optional source_image is the original BGR capture, borrowed read-only
        until the next accepted frame. A wire-identical retry uses the first
        committed result and never replaces its image or reruns visual checks.
        """
        with self._lock:
            segment = self._segment
            if context.scope != segment.scope:
                raise ValueError("foreign_segment")
            detections, distances, routes = deepcopy(
                (detections, distances, [] if routes is None else routes)
            )
            digest = _fingerprint(context, detections, distances, routes)
            index = context.frame_index
            prior = segment.commit
            if index in prior.ledger:
                if prior.ledger[index] != digest:
                    raise ValueError("conflicting_frame")
                return "replay"
            # Both candidates replace their snapshots instead of mutating shared histories.
            tracker = copy(prior.tracker)
            speed = copy(prior.speed)
            frame = tracker.update(context, detections)
            capture = speed.update(
                frame, distances, routes=routes, source_image=source_image
            )
            last_valid = prior.last_valid.copy()
            lost = []
            for event in frame.events:
                lost.append(
                    {**asdict(event), "last_valid_ms": last_valid.get(event.track_id)}
                )
                if event.kind == "track_ended":
                    last_valid.pop(event.track_id, None)
            for row in capture:
                if row["speed_status"] == "valid":
                    last_valid[row["track_id"]] = context.timestamp_ms
            ledger = {**prior.ledger, index: digest}
            if len(ledger) > 64:
                del ledger[next(iter(ledger))]
            box_motion = prior.box_motion
            if box_motion is not None:
                box_motion = box_motion.advance(frame, detections)
            segment.commit = _Commit(
                tracker, speed, context, last_valid, lost, ledger, box_motion
            )
            return "accepted"

    def view(self, context: FrameContext, display_ms: float) -> dict:
        """Query the screen's frame key and nondecreasing media time, even if input stops."""
        with self._lock:
            segment = self._segment
            out = {
                **asdict(context),
                "state": "frame_unavailable",
                "objects": [],
                "lost_tracks": [],
            }
            if (
                context.scope != segment.scope
                or context.frame_index < segment.display_index
            ):
                return out
            segment.display_index = context.frame_index
            if (
                not number(display_ms)
                or display_ms < 0
                or display_ms < segment.display_ms
            ):
                return {**out, "state": "clock_unavailable"}
            segment.display_ms = display_ms
            commit = segment.commit
            if context != commit.context:
                return out
            out["lost_tracks"] = deepcopy(commit.lost)
            capture_ms = context.timestamp_ms
            if capture_ms is None or display_ms < capture_ms:
                return {**out, "state": "clock_unavailable"}
            stale = decimal_gap(display_ms, capture_ms) > Fraction(
                str(segment.max_age_ms)
            )
            rows = commit.speed.view(display_ms)
            for row in rows:
                if commit.box_motion is not None:
                    row["box_motion"] = commit.box_motion.view(
                        row["track_id"], at_capture=display_ms == capture_ms
                    )
                if stale:
                    row.update(_empty("stale"))
                row["path_status"] = _path_status(
                    row.pop("route"), capture_ms, display_ms
                )
                row["last_valid_ms"] = commit.last_valid.get(row["track_id"])
                row["threshold_1_3"] = _threshold(row, Fraction(13, 10))
                row["threshold_2_0"] = _threshold(row, 2)
            state = "stale" if stale else ("observed" if rows else "no_observations")
            return {**out, "display_ms": display_ms, "state": state, "objects": rows}
