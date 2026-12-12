"""Recover a model-seeded boundary from LK motion and current-frame paint."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from .temporal import fit_observations

MAX_IMAGE_GAP_MS = 180
MAX_MODEL_AGE_MS = 1400
MAX_CURVES = 4


@dataclass(frozen=True)
class Boundary:
    identity: int
    curve: NDArray[np.float64]
    model_ms: int
    observed_ms: int
    source: str = "model"
    paint_hits: int = 0
    flow_hits: int = 0


def curve_distance(a, b, height):
    top = max(a[0, 1], b[0, 1], height * 0.60)
    bottom = min(a[-1, 1], b[-1, 1])
    if bottom - top < height * 0.055:
        return float("inf")
    rows = np.linspace(top, bottom, 12)
    delta = np.abs(np.interp(rows, a[:, 1], a[:, 0]) - np.interp(rows, b[:, 1], b[:, 0]))
    return float(np.median(delta) + 0.25 * np.quantile(delta, 0.8))


def match_curves(old, new, height, radius):
    if not (len(old) and len(new)):
        return {}
    costs = np.array([[curve_distance(a, b, height) for b in new] for a in old])
    invalid = radius * (len(old) + len(new) + 1)
    old_ids, new_ids = linear_sum_assignment(np.where(costs <= radius, costs, invalid))
    return {
        int(i): int(j) for i, j in zip(old_ids, new_ids, strict=True)
        if costs[i, j] <= radius
    }


def track_features(before, after, curves, selected):
    """Track corners near several predicted curves in one forward/backward LK call."""
    mask = np.zeros_like(before)
    for i in selected:
        cv2.polylines(mask, [np.rint(curves[i]).astype(np.int32)], False, 255, 16)
    points = cv2.goodFeaturesToTrack(
        before, maxCorners=100, qualityLevel=0.012, minDistance=6, mask=mask, blockSize=5
    )
    if points is None:
        return {}
    params = dict(
        winSize=(21, 21),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.03),
    )
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **params)
    if next_points is None:
        return {}
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(after, before, next_points, None, **params)
    if returned is None:
        return {}
    start, end = points[:, 0], next_points[:, 0]
    good = status.ravel().astype(bool) & backward.ravel().astype(bool)
    good &= np.linalg.norm(returned[:, 0] - start, axis=1) <= 1.25
    good &= np.linalg.norm(end - start, axis=1) <= before.shape[1] * 0.055
    start, end = start[good], end[good]
    distances = np.stack(
        [
            np.abs(
                start[:, 0]
                - np.interp(
                    start[:, 1], curve[:, 1], curve[:, 0], left=np.inf, right=np.inf
                )
            )
            for curve in curves
        ]
    )
    owners = distances.argmin(axis=0)
    updates = {}
    for i in selected:
        use = (owners == i) & (distances[i] <= 10)
        curve, a, b = curves[i], start[use], end[use]
        on_curve = (b[:, 1] >= curve[0, 1]) & (b[:, 1] <= curve[-1, 1])
        a, b = a[on_curve], b[on_curve]
        if len(a) < 3:
            continue
        # Compare at the new y so forward motion along a sloped line is not lateral drift.
        dx = b[:, 0] - a[:, 0] - (
            np.interp(b[:, 1], curve[:, 1], curve[:, 0])
            - np.interp(a[:, 1], curve[:, 1], curve[:, 0])
        )
        median = np.median(dx)
        agree = np.abs(dx - median) <= 3
        if np.count_nonzero(agree) >= max(3, 0.55 * len(dx)):
            updates[i] = (float(np.clip(np.median(dx[agree]), -16, 16)), int(agree.sum()))
    return updates


def find_paint(gray, curve, radius, reference_y):
    """Find a coherent bright stripe across normals to the last observed curve."""
    height, width = gray.shape
    top = max(curve[0, 1], height * 0.53)
    bottom = min(curve[-1, 1], height * 0.98)
    if bottom - top < height * 0.105:
        return None
    rows = np.linspace(top, bottom, 48)
    center = np.interp(rows, curve[:, 1], curve[:, 0])
    normal = 1 / np.sqrt(1 + np.gradient(center, rows) ** 2)
    slope = np.gradient(center, rows)
    shifts = np.arange(-radius, radius + 1, dtype=np.float32)
    offsets = np.arange(-radius - 8, radius + 9, dtype=np.float32)
    xs = center[:, None] + normal[:, None] * offsets
    ys = rows[:, None] - (slope * normal)[:, None] * offsets
    profile = cv2.remap(
        gray, xs.astype("f"), ys.astype("f"),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")

    positions = shifts.astype(int) + radius + 8
    responses = []
    for half_width in (2, 4, 6):
        middle = (profile[:, positions - 1] + 2 * profile[:, positions]
                  + profile[:, positions + 1]) / 4
        left = (profile[:, positions - half_width] + profile[:, positions - half_width - 1]) / 2
        right = (profile[:, positions + half_width] + profile[:, positions + half_width + 1]) / 2
        responses.append(middle - np.maximum(left, right))
    scores = np.max(responses, axis=0)
    valid = (xs[:, positions] > 8) & (xs[:, positions] < width - 9)
    scores[~valid] = 0
    # Neighboring rows must favor the same offset. A small penalty favors the LK prior.
    pooled = np.maximum.reduce([np.roll(scores, i, axis=1) for i in (-1, 0, 1)])
    pooled[:, 0], pooled[:, -1] = scores[:, 0], scores[:, -1]
    strength = np.minimum(np.maximum(pooled - 7, 0), 38).sum(axis=0) - 4 * abs(shifts)
    peak = int(strength.argmax())
    neighborhood = np.arange(max(0, peak - 2), min(len(shifts), peak + 3))
    each = neighborhood[scores[:, neighborhood].argmax(axis=1)]
    support = scores[np.arange(len(rows)), each] >= 9
    hits = int(support.sum())
    if hits < 8 or np.ptp(rows[support]) < height * 0.072:
        return None
    # Allow a short gap between dashes at the crossing row, while requiring nearby paint.
    if np.min(np.abs(rows[support] - reference_y)) > height * 0.13:
        return None
    second = np.abs(shifts - shifts[peak]) > 5
    if second.any() and strength[second].max() * 1.16 >= strength[peak]:
        return None
    adjustment = float(np.median(shifts[each[support]] * normal[support]))
    refined = curve.copy()
    refined[:, 0] += adjustment
    return refined, hits


class OpticalBoundaries:
    def __init__(self):
        self.reset()

    def reset(self):
        self.image = None
        self.stamp = None
        self.frame_shape = None
        self.tracks = []
        self.next_id = 1

    def update(self, frame, strong, stamp, ref_ratio):
        height, width = frame.shape[:2]
        if (
            self.frame_shape != (height, width)
            or self.stamp is None
            or not 0 < stamp - self.stamp <= MAX_IMAGE_GAP_MS
        ):
            # Keep identities unique for the lane-change tracker across a gap.
            self.image = None
            self.tracks = []
        scale = min(1, 540 / height, 1280 / width)
        small_w, small_h = max(1, round(width * scale)), max(1, round(height * scale))
        scale_xy = np.array([small_w / width, small_h / height])
        small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        observed = fit_observations(strong, height, width)
        tracks = [
            t for t in self.tracks
            if stamp - t.observed_ms <= MAX_IMAGE_GAP_MS
            and stamp - t.model_ms <= MAX_MODEL_AGE_MS
        ]
        priors = [t.curve * scale_xy for t in tracks]
        pairs = match_curves([t.curve for t in tracks], observed, height, width * 0.035)
        missing = [i for i in range(len(tracks)) if i not in pairs]
        flows = (
            track_features(self.image, gray, priors, missing)
            if self.image is not None and missing else {}
        )
        supported = []
        predictions = []
        used = set(pairs.values())
        for i, track in enumerate(tracks):
            if i in pairs:
                supported.append(Boundary(track.identity, observed[pairs[i]], stamp, stamp))
                continue
            shift, flow_hits = flows.get(i, (0.0, 0))
            # Accumulate LK predictions during brief gaps, but never emit these as measurements.
            prediction = priors[i] + np.array([shift, 0])
            recovery = find_paint(gray, prediction, 12 if flow_hits else 9, small_h * ref_ratio)
            if recovery is not None:
                curve, hits = recovery
                curve = curve / scale_xy
                blockers = [*observed, *(t.curve for t in supported if t.source == "paint")]
                if not any(
                    curve_distance(curve, other, height) < width * 0.022
                    for other in blockers
                ):
                    supported.append(
                        replace(
                            track, curve=curve, observed_ms=stamp, source="paint",
                            paint_hits=hits, flow_hits=flow_hits,
                        )
                    )
                    continue
            predictions.append(
                replace(
                    track, curve=prediction / scale_xy, source="predicted",
                    paint_hits=0, flow_hits=flow_hits,
                )
            )

        for index, curve in enumerate(observed):
            if index not in used:
                track = Boundary(self.next_id, curve, stamp, stamp)
                self.next_id += 1
                supported.append(track)
        # At most four current curves, prioritizing direct model observations.
        supported.sort(key=lambda track: (track.source != "model", -track.paint_hits))
        supported = supported[:MAX_CURVES]
        self.tracks = supported + predictions[:MAX_CURVES - len(supported)]
        self.image, self.stamp = gray, stamp
        self.frame_shape = (height, width)
        return self.tracks, [t.curve.tolist() for t in supported if t.source == "paint"]
