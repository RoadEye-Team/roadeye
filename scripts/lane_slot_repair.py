"""Apply the reviewed slot reassessment to the five audited source images."""

import numpy as np


REVIEWED_SLOT_REPAIRS = {
    "4ce3b6b2308572921ae2aa60545b6457bc94afd009f24384e0f3cbe1461f26a3": (0,),
    "2e3860bf5dbadd578f6c4d3873f8bed3e8a82b214e15bb4721311a1ccfb61d2c": (0,),
    "69d3acd0b280bf8313952bd3daac5db0e8c1eb1c5931d65f0d4d008cbdf966e5": (2, 3),
    "814c5f6fa361e13ce9cc3f60611b96c95d1caccda7d73f1623a725170af2b64f": (3,),
    "a454ee88e400108383a25affd3506d6cb51eb80de5c0bd830cf7c6ed26b83c44": (3,),
}


def observed_position(candidate, left, right, rows):
    width = right - left
    common = (candidate >= 0) & (left >= 0) & (right >= 0)
    common &= (rows >= 0.54) & (width >= 0.065)
    heights = rows[common]
    if len(heights) < 6 or heights[-1] - heights[0] < 0.04:
        return None
    return (candidate[common] - left[common]) / width[common], candidate[common], heights


def nearer_ego(slots, inner, side, lanes, traces, rows, bounds):
    current = slots[inner]
    points = np.concatenate(lanes[current]) / bounds
    x, y = points[np.argmax(points[:, 1])]
    if y >= 0.90 or side * (x - 0.5) < 0.47:
        return current
    left, right = (traces[index] for index in slots[1:3])
    options = []
    for index in traces.keys() - set(slots):
        evidence = observed_position(traces[index], left, right, rows)
        if evidence is None:
            continue
        positions, candidate_x, heights = evidence
        low, high = np.quantile(positions, (0.1, 0.9))
        if 0.30 <= low <= high <= 0.75 and np.all(side * (candidate_x - 0.5) > 0):
            options.append((-heights[-1], abs(np.median(positions) - 0.5), index))
    return min(options)[2] if options else current


def neighboring_border(slots, outer, side, traces, rows):
    left, right = (traces[index] for index in slots[1:3])
    occupied = set(slots[:outer] + slots[outer + 1:])
    options = []
    for index in traces.keys() - occupied:
        evidence = observed_position(traces[index], left, right, rows)
        if evidence is None:
            continue
        positions, _, heights = evidence
        gap = positions - 1 if side > 0 else -positions
        low, median, high = np.quantile(gap, (0.1, 0.5, 0.9))
        if low >= 0.35 and 0.45 <= median <= 1.65 and high <= 1.90:
            options.append((median, -len(heights), index))
    return min(options)[2] if options else None


def repair_slots(slots, requested, lanes, traces, rows, bounds):
    """Revisit only the indicated V2 slots, using the original observed traces."""
    if any(index is None for index in slots[1:3]):
        return slots
    revised = slots.copy()
    for inner, outer, side in ((1, 0, -1), (2, 3, 1)):
        if inner in requested:
            revised[inner] = nearer_ego(revised, inner, side, lanes, traces, rows, bounds)
        if outer in requested:
            revised[outer] = neighboring_border(revised, outer, side, traces, rows)
    return revised
