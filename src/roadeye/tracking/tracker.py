"""One owner for each ordered run/video/segment stream."""

from dataclasses import dataclass, field, replace
from threading import RLock

from roadeye.detection.contract import Detection

from .association import Track, associate, decimal_gap
from .contract import FrameContext, Observation, TrackedFrame, TrackEvent


@dataclass(frozen=True)
class _TrackerState:
    scope: tuple[str, str, int]
    used_scopes: frozenset[tuple[str, str, int]]
    tracks: dict[int, Track] = field(default_factory=dict)
    cache: dict[int, TrackedFrame] = field(default_factory=dict)
    last_index: int = -1
    last_known_ms: float = -1
    serial: int = 0


class SegmentTracker:
    def __init__(self, run_id: str, video_id: str, segment_id: int = 0):
        self._lock = RLock()
        self._state: _TrackerState | None = None
        self.reset(run_id, video_id, segment_id)

    def reset(self, run_id: str, video_id: str, segment_id: int) -> None:
        """Start a fresh scope for a video change, seek or restart."""
        scope = FrameContext(run_id, video_id, segment_id, 0, None).scope
        with self._lock:
            used = self._state.used_scopes if self._state is not None else frozenset()
            if scope in used:
                raise ValueError("reset requires a fresh segment")
            self._state = _TrackerState(scope, used | {scope})

    def update(
        self, context: FrameContext, detections: list[Detection]
    ) -> TrackedFrame:
        """Track all detections in order. Exact recent retries return their original frame.

        A missing capture time starts fresh IDs and breaks metric continuity. A
        known non-increasing time or conflicting retry raises before state changes.
        """
        with self._lock:
            state = self._state
            if context.scope != state.scope:
                raise ValueError("foreign_segment")
            if type(detections) is not list:
                raise ValueError("expected detection list")
            objects = tuple(
                Observation.capture(context, i, obj) for i, obj in enumerate(detections)
            )
            index, ms = context.frame_index, context.timestamp_ms
            if index in state.cache:
                prior = state.cache[index]
                if (
                    prior.context != context
                    or tuple(a.observation for a in prior.objects) != objects
                ):
                    raise ValueError("conflicting_frame")
                return prior
            if index <= state.last_index or (
                ms is not None and ms <= state.last_known_ms
            ):
                raise ValueError("out_of_order")

            active = {}
            events = []
            for tid, track in state.tracks.items():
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
                context, objects, active, state.serial
            )
            for tid, track in active.items():
                if tid not in observed and track.last_index == state.last_index:
                    events.append(
                        TrackEvent(
                            "track_unobserved", tid, track.last_index, track.last_ms
                        )
                    )

            frame = TrackedFrame(context, tuple(assignments), tuple(events))
            active.update(observed)
            cache = {**state.cache, index: frame}
            if len(cache) > 64:
                del cache[next(iter(cache))]
            self._state = replace(
                state,
                tracks=active,
                cache=cache,
                last_index=index,
                last_known_ms=state.last_known_ms if ms is None else ms,
                serial=serial,
            )
            return frame
