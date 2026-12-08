"""Atomic frame ingestion and same-clock display queries for one ordered stream."""

import hashlib
import json
from copy import copy, deepcopy
from dataclasses import asdict
from fractions import Fraction
from threading import RLock

from .association import decimal_gap
from .contract import FrameContext, number
from .speed import SegmentSpeed, ValidatedProfile, _empty
from .tracker import SegmentTracker


def _ordered_rows(rows):
    if type(rows) is not list or not all(
        isinstance(r, dict) and isinstance(r.get("detection_token"), str) for r in rows
    ):
        raise ValueError("bad_batch")
    return sorted(rows, key=lambda r: r["detection_token"])


def _fingerprint(context, detections, distances, routes):
    if distances is not None:
        if not isinstance(distances, dict):
            raise ValueError("bad_batch")
        distances = {**distances, "objects": _ordered_rows(distances.get("objects"))}
    payload = [asdict(context), detections, distances, _ordered_rows(routes)]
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


class FrameDelivery:
    """accept() acknowledges a whole frame. Only view() publishes display values."""

    def __init__(self, run_id, video_id, segment_id=0, *, profile=None):
        self._lock = RLock()
        self._used = set()
        self.reset(run_id, video_id, segment_id, profile=profile)

    def reset(self, run_id, video_id, segment_id, *, profile=None):
        """Seek/restart with a fresh scope and its independently selected bounds."""
        with self._lock:
            scope = FrameContext(run_id, video_id, segment_id, 0, None).scope
            if scope in self._used:
                raise ValueError("reset requires a fresh segment")
            if profile is not None and not isinstance(profile, ValidatedProfile):
                raise ValueError("expected validated profile")
            self._tracker = SegmentTracker(*scope)
            self._speed = SegmentSpeed(*scope, profile=profile)
            self._used.add(scope)
            self._scope = scope
            self._max_age = profile.max_age_ms if profile else 0
            self._context = None
            self._ledger = {}
            self._last_valid = {}
            self._lost = []
            self._display_index = self._display_ms = -1

    def accept(
        self, context: FrameContext, detections: list, distances=None, routes=None
    ) -> str:
        """Supply None at the collection deadline to commit missing ranges for this frame."""
        with self._lock:
            if context.scope != self._scope:
                raise ValueError("foreign_segment")
            detections, distances, routes = deepcopy(
                (detections, distances, [] if routes is None else routes)
            )
            digest = _fingerprint(context, detections, distances, routes)
            index = context.frame_index
            if index in self._ledger:
                if self._ledger[index] != digest:
                    raise ValueError("conflicting_frame")
                return "replay"
            # Tracker owns a private retry cache. Both updates build new histories
            # locally; publish candidates only after all joins and projections succeed.
            tracker = self._tracker._stage()
            speed = copy(self._speed)
            frame = tracker.update(context, detections)
            capture = speed.update(frame, distances, routes=routes)
            last_valid = self._last_valid.copy()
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
            self._tracker, self._speed = tracker, speed
            self._context, self._last_valid, self._lost = context, last_valid, lost
            self._ledger[index] = digest
            if len(self._ledger) > 64:
                del self._ledger[next(iter(self._ledger))]
            return "accepted"

    def view(self, context: FrameContext, display_ms: float) -> dict:
        """Query the screen's frame key and nondecreasing media time, even if input stops."""
        with self._lock:
            out = {
                **asdict(context),
                "state": "frame_unavailable",
                "objects": [],
                "lost_tracks": [],
            }
            if (
                context.scope != self._scope
                or context.frame_index < self._display_index
            ):
                return out
            self._display_index = context.frame_index
            if (
                not number(display_ms)
                or display_ms < 0
                or display_ms < self._display_ms
            ):
                return {**out, "state": "clock_unavailable"}
            self._display_ms = display_ms
            if context != self._context:
                return out
            out["lost_tracks"] = deepcopy(self._lost)
            capture_ms = context.timestamp_ms
            if capture_ms is None or display_ms < capture_ms:
                return {**out, "state": "clock_unavailable"}
            stale = decimal_gap(display_ms, capture_ms) > Fraction(str(self._max_age))
            rows = self._speed.view(display_ms)
            for row in rows:
                if stale:
                    row.update(_empty("stale"))
                row["path_status"] = _path_status(
                    row.pop("route"), capture_ms, display_ms
                )
                row["last_valid_ms"] = self._last_valid.get(row["track_id"])
                row["threshold_1_3"] = _threshold(row, Fraction(13, 10))
                row["threshold_2_0"] = _threshold(row, 2)
            state = "stale" if stale else ("observed" if rows else "no_observations")
            return {**out, "display_ms": display_ms, "state": state, "objects": rows}
