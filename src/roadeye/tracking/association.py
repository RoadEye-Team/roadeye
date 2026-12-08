"""Frame-to-frame geometry and confirmed_shape identity checks."""

from dataclasses import dataclass
from fractions import Fraction
from math import log, log1p
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

from .contract import Assignment, FrameContext, Observation


@dataclass
class Track:
    box: np.ndarray  # centre x, centre y, width, height (source pixels)
    velocity: np.ndarray  # change per 100 ms
    class_id: int
    last_index: int
    last_ms: float | None
    heights: list[tuple[float, float]]
    confirmed: bool


def _pair_cost(left, right):
    sizes = np.maximum(left[:, None, 2:], right[None, :, 2:])
    delta = left[:, None, :2] - right[None, :, :2]
    centre = np.linalg.norm(delta / sizes, axis=2)
    low = np.maximum(
        left[:, None, :2] - left[:, None, 2:] / 2,
        right[None, :, :2] - right[None, :, 2:] / 2,
    )
    high = np.minimum(
        left[:, None, :2] + left[:, None, 2:] / 2,
        right[None, :, :2] + right[None, :, 2:] / 2,
    )
    inter = np.maximum(0, high - low).prod(axis=2)
    iou = inter / (
        left[:, 2:].prod(axis=1)[:, None] + right[:, 2:].prod(axis=1) - inter
    )
    change = np.abs(np.log(left[:, None, 2:] / right[None, :, 2:])).max(axis=2)
    cost = np.where(
        ((iou >= 0.20) | (centre < 0.35)) & (change < 0.80),
        1 - iou + 0.30 * centre,
        1e5,
    )
    return cost, iou, centre


def _matches(cost):
    n_tracks, n_objects = cost.shape
    # Dummy rows and columns let either side remain unmatched for 0.65.
    full = np.zeros((n_tracks + n_objects, n_tracks + n_objects))
    full[:n_tracks, :n_objects] = cost
    full[:n_tracks, n_objects:] = full[n_tracks:, :n_objects] = 0.65
    rows, cols = linear_sum_assignment(full)
    return [
        (i, j)
        for i, j in zip(rows, cols)
        if i < n_tracks and j < n_objects and cost[i, j] < 1.30
    ]


def _height_break(history, seconds, height):
    if len(history) < 3:
        return False
    samples = [(t, log(h)) for t, h in history]
    slope = median(
        (b - a) / (end - start)
        for j, (end, b) in enumerate(samples)
        for start, a in samples[:j]
    )
    projections = [value + slope * (seconds - t) for t, value in samples]
    prediction = median(projections)
    deviation = median(abs(value - prediction) for value in projections)
    return abs(log(height) - prediction) > max(log1p(0.10), 3 * 1.4826 * deviation)


def _associate(boxes, classes, tracks, ms, reasons):
    _, overlap, _ = _pair_cost(boxes, boxes)
    np.fill_diagonal(overlap, 0)
    same_class = classes[:, None] == classes
    for idx in np.flatnonzero(((overlap >= 0.80) & same_class).any(axis=0)):
        reasons[idx].append("duplicate")
    for idx in np.flatnonzero(((overlap >= 0.10) & same_class).any(axis=0)):
        reasons[idx].append("overlap")

    if not tracks:
        return {}
    keys = list(tracks)
    predicted = np.array(
        [t.box + t.velocity * ((ms - t.last_ms) / 100) for t in tracks.values()]
    )
    predicted[:, 2:] = np.maximum(predicted[:, 2:], 1.0)
    cost, overlap, residual = _pair_cost(predicted, boxes)
    same_class = np.array([t.class_id for t in tracks.values()])[:, None] == classes
    cost[~same_class] = 1e5
    matches = {}
    for i, j in _matches(cost):
        matches[j] = (keys[i], residual[i, j])
        rivals = (overlap[:, j] >= 0.10) & same_class[:, j]
        rivals[i] = False
        if rivals.any():
            reasons[j].append("predicted_overlap")
        alternatives = np.r_[
            cost[i, :j], cost[i, j + 1 :], cost[:i, j], cost[i + 1 :, j]
        ]
        if cost[i, j] > 0.95 or (
            alternatives.size and alternatives.min() - cost[i, j] < 0.15
        ):
            reasons[j].append("uncertain_match")
    return matches


def associate(
    context: FrameContext,
    observations: tuple[Observation, ...],
    tracks: dict[int, Track],
    serial: int,
) -> tuple[list[Assignment], dict[int, Track], int]:
    """Compute new assignments locally. Supplied tracks already satisfy the age cutoff."""
    if not observations:
        return [], {}, serial
    corners = np.array([obj.bbox_xyxy for obj in observations], dtype=float)
    boxes = np.column_stack(
        ((corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2])
    )
    classes = np.array([obj.class_id for obj in observations])
    reasons = [[] for _ in observations]
    ms, index = context.timestamp_ms, context.frame_index
    matches = _associate(boxes, classes, tracks, ms, reasons)
    assignments, observed = [], {}
    for j, (obj, box) in enumerate(zip(observations, boxes)):
        veto = reasons[j]
        heights = []
        velocity = np.zeros(4)
        continuous = False
        reusable = False
        if j in matches:
            tid, residual = matches[j]
            old = tracks[tid]
            velocity = 0.5 * old.velocity + 0.5 * (box - old.box) / (
                (ms - old.last_ms) / 100
            )
            continuous = old.last_index == index - 1
            if continuous:
                heights = [
                    (t, h) for t, h in old.heights if ms / 1000 - t <= 0.400000001
                ]
                if residual >= 0.12 and _height_break(heights, ms / 1000, box[3]):
                    veto.append("height_trend")
                if (
                    np.maximum(box[2:] / old.box[2:], old.box[2:] / box[2:]).max()
                    > 1.25
                ):
                    veto.append("shape_change")
                reusable = old.confirmed and decimal_gap(ms, old.last_ms) <= 150
        else:
            serial += 1
            tid = serial

        # Even an isolated first observation seeds the visual height trend.
        # Metric history starts only after identity is reconfirmed.
        if veto or ms is None:
            heights = []
        else:
            heights.append((ms / 1000, box[3]))
        if not continuous:
            veto.append("reappeared" if j in matches else "new")
        if ms is None:
            veto.append("unknown_time")
        confirmed = not veto
        observed[tid] = Track(
            box, velocity, obj.class_id, index, ms, heights, confirmed
        )
        assignments.append(
            Assignment(
                obj,
                tid,
                "confirmed" if confirmed else "ambiguous",
                bool(confirmed and reusable),
                tuple(veto),
            )
        )
    return assignments, observed, serial


def decimal_gap(now_ms, last_ms):
    # Inclusive 150/350 ms boundaries use the decimal timestamps on the wire.
    return Fraction(str(now_ms)) - Fraction(str(last_ms))
