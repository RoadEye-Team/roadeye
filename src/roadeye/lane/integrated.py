"""Video paths for the app, using the final stabilized polygon for all consumers."""

import numpy as np
from numpy.typing import NDArray

from .config import LaneConfig
from .continuity import CONTINUOUS_OBSERVATION_GAP_MS, ContinuousCorridor
from .contract import LaneChangeEvent, PathResult, Polyline
from .estimator import VideoPathEstimator
from .geometry import build_path_polygon
from .optical import OpticalBoundaries
from .stabilization import MAX_CORRIDOR_GAP_MS
from .temporal import TemporalLaneTracker

LANE_CHANGE_BANNER_MS = 1800


class IntegratedVideoPathEstimator(VideoPathEstimator):
    """Reuse model tracking and one inference, stabilizing the returned geometry."""

    def __init__(self, config: LaneConfig):
        super().__init__(config)
        self._optical = OpticalBoundaries()
        self._assisted = TemporalLaneTracker(config)
        self._corridor = ContinuousCorridor(config)
        self._last_event: LaneChangeEvent | None = None
        self._stamp: int | None = None
        self._frame: NDArray[np.uint8] | None = None

    def reset(self) -> None:
        super().reset()
        self._optical.reset()
        self._assisted.reset()
        self._corridor.reset()
        self._last_event = None
        self._stamp = None

    def update(
        self,
        frame: NDArray[np.uint8],
        *,
        frame_index: int,
        timestamp_ms: int | None,
        diagnostics: dict | None = None,
    ) -> PathResult:
        self._frame = frame
        try:
            # VideoPathEstimator smooths the final polygon after _estimate_temporal.
            return super().update(
                frame,
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                diagnostics=diagnostics,
            )
        finally:
            self._frame = None

    def _estimate_temporal(
        self,
        lanes: list[Polyline],
        candidates: list[Polyline],
        shape: tuple[int, int],
        index: int,
        stamp: int,
        diagnostics: dict | None,
    ) -> PathResult:
        assert self._frame is not None
        assert self._lane_change is not None
        debug = {} if diagnostics is None else diagnostics
        tracks, paint = self._optical.update(
            self._frame, lanes, stamp, self._config.reference_y_ratio
        )
        self._lane_change.set_optical(tracks)
        result = super()._estimate_temporal(lanes, candidates, shape, index, stamp, debug)
        change = result["lane_change"]
        if "event" in change:
            self._last_event = change["event"]
        event = self._last_event
        if event is not None:
            if stamp - event["confirmed_ms"] <= LANE_CHANGE_BANNER_MS:
                change["recent_event"] = event
            else:
                self._last_event = None

        elapsed = stamp - self._stamp if self._stamp is not None else 0
        self._stamp = stamp
        if elapsed > MAX_CORRIDOR_GAP_MS:
            # Sparse video cannot support a continuous optical/animation path.
            # Keep a currently observed model path usable at those frame rates.
            self._corridor.reset()
            self._assisted.reset()
            return result

        aided = self._assisted.update(lanes + paint, shape, stamp)
        stable = self._corridor.update_with_evidence(
            tracks, result, shape, stamp, measurements=debug["measurements"],
            assisted=aided.path, assisted_mode=aided.mode,
        )
        polygon = (
            build_path_polygon(stable.lane, shape, self._config) if stable.lane else None
        )
        if (
            polygon is None
            and elapsed >= CONTINUOUS_OBSERVATION_GAP_MS
            and result["observation"] == "observed"
        ):
            # Keep the observed model path while stabilization gathers evidence.
            return result
        result.update(
            lanes=stable.lanes, ego_lane=stable.lane, path_polygon=polygon,
            status="ok" if polygon else "unavailable",
            reason=None if polygon else (result["reason"] or "no_valid_boundary_pair"),
            observation=stable.observation if polygon else "unavailable",
            observation_age_ms=stable.observation_age_ms if polygon else None,
        )
        if polygon is not None and stable.transition is not None:
            result["path_transition"] = stable.transition
        if diagnostics is not None:
            diagnostics["expanded_path"] = False
        return result
