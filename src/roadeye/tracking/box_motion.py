"""Capture-time image motion for confirmed vehicles in one camera ROI."""

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
from statistics import median

from .contract import Assignment, TrackedFrame


@dataclass(frozen=True)
class BoxMotion:
    image_size_px: tuple[int, int]
    windows: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)

    def __post_init__(self):
        size = self.image_size_px
        if not (
            isinstance(size, tuple)
            and len(size) == 2
            and all(type(value) is int and value > 0 for value in size)
        ):
            raise ValueError("image_size_px must be a pair of positive integers")

    def advance(self, frame: TrackedFrame, detections: list) -> "BoxMotion":
        # Build a fresh snapshot. Unobserved tracks drop out even on an empty frame.
        windows, results = {}, {}
        for assignment in frame.objects:
            detection = detections[assignment.observation.detection_index]
            status, rate, window = self._observe(
                assignment, detection, frame.context.timestamp_ms
            )
            tid = assignment.track_id
            if window:
                windows[tid] = window
            results[tid] = (status, rate)
        return BoxMotion(self.image_size_px, windows, results)

    def _observe(self, assignment: Assignment, detection: dict, timestamp_ms):
        obs = assignment.observation
        if obs.class_name != "vehicle":
            return "not_applicable", None, ()
        width, height = self.image_size_px
        _, top, right, bottom = obs.bbox_xyxy
        if (
            right > width
            or top <= 1
            or bottom >= height - 1
            or detection.get("severely_truncated") is True
        ):
            return "invalid_box", None, ()
        if assignment.association != "confirmed":
            return "ambiguous_identity", None, ()

        # The original assignment reflects identity, adjacent frames and the 150 ms gap.
        # The range-joined row additionally gates history on distance availability.
        now = Fraction(str(timestamp_ms))
        prior = (
            self.windows.get(assignment.track_id, ())
            if assignment.reuse_speed_history
            else ()
        )
        window = tuple(sample for sample in prior[-63:] if now - sample[0] <= 600)
        window += ((now, Fraction(str(bottom)) / height),)
        if len(window) < 5 or now - window[0][0] < 400:
            return "warming_up", None, window
        slope = median(
            (y2 - y1) * 1000 / (t2 - t1)
            for (t1, y1), (t2, y2) in combinations(window, 2)
        )
        return "available", float(slope), window

    def view(self, track_id, *, at_capture):
        status, rate = self.results[track_id] if at_capture else ("stale", None)
        return {"bottom_rate_per_s": rate, "status": status}
