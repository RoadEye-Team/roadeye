"""One owner for each ordered run/video/segment stream."""

from copy import copy
from threading import RLock

from roadeye.detection.contract import Detection

from .association import Track, associate, decimal_gap
from .contract import FrameContext, Observation, TrackedFrame, TrackEvent


class SegmentTracker:
    def __init__(self, run_id: str, video_id: str, segment_id: int = 0):
        self._lock = RLock()
        self._used_scopes = set()
        self.reset(run_id, video_id, segment_id)

    def reset(self, run_id: str, video_id: str, segment_id: int) -> None:
        """Start a fresh scope for a video change, seek or restart."""
        scope = FrameContext(run_id, video_id, segment_id, 0, None).scope
        with self._lock:
            if scope in self._used_scopes:
                raise ValueError("reset requires a fresh segment")
            self._used_scopes.add(scope)
            self._scope = scope
            self._tracks: dict[int, Track] = {}
            self._cache: dict[int, TrackedFrame] = {}
            self._last_index = -1
            self._last_known_ms = -1
            self._serial = 0

    def _stage(self):
        """Private candidate for FrameDelivery. update replaces tracks and advances its own ledger."""
        candidate = copy(self)
        candidate._cache = self._cache.copy()
        return candidate

    def update(
        self, context: FrameContext, detections: list[Detection]
    ) -> TrackedFrame:
        """Track all detections in order. Exact recent retries return their original frame.

        A missing capture time starts fresh IDs and breaks metric continuity. A
        known non-increasing time or conflicting retry raises before state changes.
        """
        with self._lock:
            if context.scope != self._scope:
                raise ValueError("foreign_segment")
            if type(detections) is not list:
                raise ValueError("expected detection list")
            objects = tuple(
                Observation.capture(context, i, obj) for i, obj in enumerate(detections)
            )
            index, ms = context.frame_index, context.timestamp_ms
            if index in self._cache:
                prior = self._cache[index]
                if (
                    prior.context != context
                    or tuple(a.observation for a in prior.objects) != objects
                ):
                    raise ValueError("conflicting_frame")
                return prior
            if index <= self._last_index or (
                ms is not None and ms <= self._last_known_ms
            ):
                raise ValueError("out_of_order")

            active = {}
            events = []
            for tid, track in self._tracks.items():
                if (
                    ms is None
                    or track.last_ms is None
                    or decimal_gap(ms, track.last_ms) > 350
                ):
                    events.append(
                        TrackEvent("track_ended", tid, track.last_index, track.last_ms)
                    )
                else:
                    active[tid] = track
            assignments, observed, serial = associate(
                context, objects, active, self._serial
            )
            for tid, track in active.items():
                if tid not in observed and track.last_index == self._last_index:
                    events.append(
                        TrackEvent(
                            "track_unobserved", tid, track.last_index, track.last_ms
                        )
                    )

            frame = TrackedFrame(context, tuple(assignments), tuple(events))
            active.update(observed)
            self._tracks = active
            self._serial = serial
            self._last_index = index
            if ms is not None:
                self._last_known_ms = ms
            self._cache[index] = frame
            if len(self._cache) > 64:
                del self._cache[next(iter(self._cache))]
            return frame
