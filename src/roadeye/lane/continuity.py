"""Bridge sparse observations in the stabilized display without extending blind holds."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import reference_lane_offset
from .optical import Boundary, curve_distance, match_curves
from .stabilization import (
    MAX_CORRIDOR_GAP_MS,
    REACQUIRE_FRAMES,
    SWITCH_FRAMES,
    CorridorStabilizer,
    StabilizedGeometry,
    eligible,
)

ANCHORED_HOLD_MS = 1100
MISSED_CANDIDATE_GAP_MS = 75
CONTINUOUS_OBSERVATION_GAP_MS = 100


@dataclass(frozen=True)
class PairEvidence:
    pair: tuple[Boundary, Boundary]
    stamp: int
    hits: int


class ContinuousCorridor(CorridorStabilizer):
    """Keep the smoothing and geometric gates, adding observation-driven recovery."""

    def reset(self):
        super().reset()
        self._last_candidate_ms = None
        self._candidate_missing = False
        self._model_evidence: PairEvidence | None = None
        self._assisted_evidence: PairEvidence | None = None
        self._sparse_pair = None
        self._sparse_evidence = deque()

    def _anchored_extension(self, stamp):
        if self.pair is None or not super()._expired(stamp):
            return False
        fresh = [t for t in self.pair if t.observed_ms == stamp and t.source == "model"]
        return (len(fresh) == 1 and self._credible(self.pair, stamp)
                and max(stamp - t.observed_ms for t in self.pair) <= ANCHORED_HOLD_MS)

    @staticmethod
    def _credible(pair, stamp):
        return max(stamp - t.model_ms for t in pair) <= ANCHORED_HOLD_MS

    def _expired(self, stamp):
        return super()._expired(stamp) and not self._anchored_extension(stamp)

    def _pending_ready(self, target, shape, stamp, minimum):
        gap_limit = (
            MISSED_CANDIDATE_GAP_MS
            if target is None or self._candidate_missing
            else CONTINUOUS_OBSERVATION_GAP_MS
        )
        self._candidate_missing = target is None
        if self.pending is not None and self._last_candidate_ms is not None:
            if stamp - self._last_candidate_ms > gap_limit:
                self.pending = None
                self._last_candidate_ms = None
            elif target is None:
                return False  # Carry the candidate but count observation frames only.
        if target is not None:
            self._last_candidate_ms = stamp
            evidence = self._model_evidence
            if (
                minimum == REACQUIRE_FRAMES
                and evidence is not None
                and evidence.hits >= SWITCH_FRAMES
                and self._same(evidence.pair, target, shape)
            ):
                minimum = SWITCH_FRAMES
        return super()._pending_ready(target, shape, stamp, minimum)

    def _record_evidence(self, prior, pair, shape, stamp):
        if pair is None:
            return None
        hits = 1
        if (
            prior is not None
            and stamp - prior.stamp <= CONTINUOUS_OBSERVATION_GAP_MS
            and self._same(prior.pair, pair, shape)
        ):
            hits += prior.hits
        return PairEvidence(pair, stamp, hits)

    def _observed_model_pair(self, baseline, measurements, tracks, shape, stamp):
        ego = baseline["ego_lane"]
        if baseline["observation"] != "observed" or ego is None:
            return None
        h, w = shape
        current = [np.asarray(curve) for curve in measurements]
        target = [np.asarray(ego[side]) for side in ("left", "right")]
        matches = match_curves(target, current, h, w * 0.025)
        if len(matches) != 2:
            return None
        real = [current[matches[i]] for i in (0, 1)]
        model = [t for t in tracks if t.source == "model"]
        optical = match_curves(real, [t.curve for t in model], h, w * 0.020)
        pair = tuple(Boundary(model[optical[i]].identity if i in optical else -(i + 1),
                              curve, stamp, stamp)
                     for i, curve in enumerate(real))
        lane = self._lane(pair, shape)
        offset = reference_lane_offset(lane, shape, self.config) if lane else None
        return pair if offset is not None and 0.07 <= offset <= 0.93 else None

    def _observed_assisted_pair(self, assisted, observation, tracks, shape, stamp):
        ego = assisted["ego_lane"]
        if observation != "observed" or ego is None:
            return None
        h, w = shape
        current = [t for t in tracks if t.observed_ms == stamp and (
            t.source == "model" or (t.source == "paint" and t.paint_hits >= 14 and stamp - t.model_ms <= 620)
        )]
        target = [np.asarray(ego[side]) for side in ("left", "right")]
        matches = match_curves(target, [t.curve for t in current], h, w * 0.025)
        if len(matches) != 2:
            return None
        pair = tuple(current[matches[i]] for i in (0, 1))
        if {t.source for t in pair} != {"model", "paint"}:
            return None
        lane = self._lane(pair, shape)
        offset = reference_lane_offset(lane, shape, self.config) if lane else None
        if offset is None or not 0.10 <= offset <= 0.90:
            return None
        return pair

    def _resume_pair(self, candidate, shape, stamp):
        prior = self.pair
        if prior is None or not self._expired(stamp):
            return False
        width = shape[1]
        old_sample = self._sample(self._lane(prior, shape), shape)
        fresh_sample = self._sample(self._lane(candidate, shape), shape)
        if not old_sample or not fresh_sample or not 0.72 <= fresh_sample[1] / old_sample[1] <= 1.36:
            return False
        # A continuation must fit both historical markings. A neighbor pair goes
        # through ordinary recognition and the same transition as before.
        if abs(old_sample[0] - fresh_sample[0]) > width * 0.10:
            return False
        if max(curve_distance(old.curve, fresh.curve, shape[0])
               for old, fresh in zip(prior, candidate, strict=True)) > width * 0.12:
            return False
        self.pair = candidate
        self.pending = None
        self.outside_since = None
        return True

    def _verified_sparse_pair(self, assisted, tracks, shape, stamp, model_pair):
        pair = model_pair
        if pair is None and assisted["ego_lane"] is not None:
            h, w = shape
            target = [np.asarray(assisted["ego_lane"][side]) for side in ("left", "right")]
            current = [t for t in tracks if t.observed_ms == stamp and (eligible(t, stamp)
                       or (t.source == "paint" and t.paint_hits >= 16 and stamp - t.model_ms <= 450))]
            matches = match_curves(target, [t.curve for t in current], h, w * 0.030)
            if len(matches) == 2:
                proposal = tuple(current[matches[i]] for i in (0, 1))
                any_model = any(t.source == "model" for t in proposal)
                optical_agrees = all(eligible(t, stamp) for t in proposal)
                lane = self._lane(proposal, shape)
                offset = reference_lane_offset(lane, shape, self.config) if lane else None
                if (any_model or optical_agrees) and offset is not None and 0.06 <= offset <= 0.94:
                    pair = proposal

        history = self._sparse_evidence
        while history and stamp - history[0][0] > 230:
            history.popleft()
        if pair is None:
            if history and stamp - history[-1][0] > 100:
                history.clear()
            return None
        model_hits = sum(t.source == "model" for t in pair)
        if history and (
            not self._same(self._sparse_pair, pair, shape)
            or (history[-1][1] == 2) != (model_hits == 2)
        ):
            history.clear()
        self._sparse_pair = pair
        history.append((stamp, model_hits))
        if len(history) >= 4 and stamp - history[0][0] >= 95 and sum(hits for _, hits in history) >= 2:
            return pair
        return None

    def update_with_evidence(
        self, tracks, baseline, shape, stamp, *, measurements, assisted, assisted_mode
    ) -> StabilizedGeometry:
        if self.last_stamp is not None and not 0 < stamp - self.last_stamp <= MAX_CORRIDOR_GAP_MS:
            self.reset()
        model_pair = self._observed_model_pair(baseline, measurements, tracks, shape, stamp)
        assisted_pair = self._observed_assisted_pair(assisted, assisted_mode, tracks, shape, stamp)
        model = self._record_evidence(self._model_evidence, model_pair, shape, stamp)
        assisted_history = self._record_evidence(
            self._assisted_evidence, assisted_pair, shape, stamp
        )
        self._model_evidence = model
        self._assisted_evidence = assisted_history
        sparse_pair = self._verified_sparse_pair(assisted, tracks, shape, stamp, model_pair)

        recovered = False
        candidate = None
        if model is not None and model.hits >= 2:
            candidate = model.pair
            if self.pair is None:
                self.pair = candidate
                recovered = True
            else:
                recovered = self._resume_pair(candidate, shape, stamp)
        if not recovered and assisted_history is not None and assisted_history.hits >= 3:
            if self._resume_pair(assisted_history.pair, shape, stamp):
                recovered = True
                candidate = assisted_history.pair
        if not recovered and sparse_pair is not None and self._expired(stamp):
            if all(t.source == "model" for t in sparse_pair):
                lane = self._lane(sparse_pair, shape)
                if lane is not None:
                    self._adopt(sparse_pair, lane, shape, stamp, "reacquire")
                    candidate = sparse_pair
            elif self._resume_pair(sparse_pair, shape, stamp):
                candidate = sparse_pair

        augmented = list(tracks)
        recovered_paint = []
        if candidate is not None:
            for item in candidate:
                if item.source == "paint" and not eligible(item, stamp):
                    # A verified recovery can follow this paint in the current frame.
                    recovered_paint.append(item)
                    continue
                if not any(
                    t.source == item.source and eligible(t, stamp)
                    and curve_distance(t.curve, item.curve, shape[0]) <= shape[1] * 0.028
                    for t in augmented
                ):
                    augmented.append(item)

        return super().update(augmented, shape, stamp, recovered_paint=recovered_paint)
