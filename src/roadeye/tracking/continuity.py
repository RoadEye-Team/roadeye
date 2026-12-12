"""Image evidence for diagnostic optical-depth continuity on a single track."""

from dataclasses import dataclass
from math import expm1, log, sqrt

import cv2
import numpy as np

from .association import decimal_gap
from .contract import OPTICAL_Z, number


def _width_only(previous_box, current_box):
    old_left, old_top, old_right, old_bottom = previous_box
    new_left, new_top, new_right, new_bottom = current_box
    old_width, old_height, new_width, new_height = (
        old_right - old_left,
        old_bottom - old_top,
        new_right - new_left,
        new_bottom - new_top,
    )
    overlap = max(0, min(old_right, new_right) - max(old_left, new_left)) * max(
        0, min(old_bottom, new_bottom) - max(old_top, new_top)
    )
    return (
        min(old_width, old_height, new_width, new_height) >= 40
        and 1.25 < max(old_width / new_width, new_width / old_width) < 2
        and max(old_height / new_height, new_height / old_height) <= 1.10
        and abs(new_bottom - old_bottom) <= 0.10 * old_height
        and overlap / (old_width * old_height + new_width * new_height - overlap)
        >= 0.55
    )


def _flow_fit(
    before,
    after,
    previous_box,
    current_box,
    *,
    upper_body=False,
    identity_check=False,
    old_occluders=(),
    new_occluders=(),
):
    """Test motion and patch appearance inside the detection in adjacent source images."""
    if (
        before is None
        or after is None
        or before.shape != after.shape
        or after.ndim != 3
        or after.shape[2] != 3
        or before.dtype != np.uint8
        or after.dtype != np.uint8
    ):
        return None
    old_left, old_top, old_right, old_bottom = previous_box
    new_left, new_top, new_right, new_bottom = current_box
    height, width = after.shape[:2]
    if (
        min(old_left, new_left, old_top, new_top) < 0
        or max(old_right, new_right) > width
        or max(old_bottom, new_bottom) > height
    ):
        return None
    # Crop a shared neighborhood. Exclude box borders and most surrounding background.
    left = max(0, int(min(old_left, new_left)) - 16)
    top = max(0, int(min(old_top, new_top)) - 16)
    right = int(max(old_right, new_right)) + 17
    bottom = int(max(old_bottom, new_bottom)) + 17
    prev = cv2.cvtColor(before[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    cur = cv2.cvtColor(after[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(prev)
    old_width, old_height = old_right - old_left, old_bottom - old_top
    # Isolate torso/rider texture from limbs, wheels and surrounding road.
    x_margin, top_margin, bottom_margin = (
        (0.25, 0.10, 0.35) if upper_body else (0.18, 0.18, 0.22)
    )
    win = (15, 15) if upper_body else (21, 21)
    mask[
        int(old_top - top + top_margin * old_height) : int(
            old_bottom - top - bottom_margin * old_height
        ),
        int(old_left - left + x_margin * old_width) : int(
            old_right - left - x_margin * old_width
        ),
    ] = 255
    for x1, y1, x2, y2 in old_occluders:
        cv2.rectangle(
            mask,
            (int(x1) - left - 2, int(y1) - top - 2),
            (int(x2) - left + 2, int(y2) - top + 2),
            0,
            -1,
        )
    features = cv2.goodFeaturesToTrack(prev, 80, 0.015, 5, mask=mask)
    if features is None or len(features) < 10:
        return None
    dest, forward, err = cv2.calcOpticalFlowPyrLK(
        prev, cur, features, None, winSize=win
    )
    if dest is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(cur, prev, dest, None, winSize=win)
    if back is None:
        return None
    origins = features[:, 0]
    destinations = dest[:, 0]
    keep = (
        (forward.ravel() == 1)
        & (reverse.ravel() == 1)
        & (err.ravel() < 17)
        & (np.linalg.norm(back[:, 0] - origins, axis=1) < 1.0)
        & (destinations[:, 0] > new_left - left + 0.08 * (new_right - new_left))
        & (destinations[:, 0] < new_right - left - 0.08 * (new_right - new_left))
        & (destinations[:, 1] > new_top - top + 0.08 * (new_bottom - new_top))
        & (destinations[:, 1] < new_bottom - top - 0.08 * (new_bottom - new_top))
    )
    for x1, y1, x2, y2 in new_occluders:
        # Exclude points landing on a rival, as well as points starting on one.
        keep &= ~(
            (destinations[:, 0] >= x1 - left - 2)
            & (destinations[:, 0] <= x2 - left + 2)
            & (destinations[:, 1] >= y1 - top - 2)
            & (destinations[:, 1] <= y2 - top + 2)
        )
    if keep.sum() < 10:
        return None
    affine, consensus = cv2.estimateAffinePartial2D(
        origins[keep], destinations[keep], method=cv2.RANSAC, ransacReprojThreshold=2
    )
    if affine is None or consensus is None:
        return None
    support = origins[keep][consensus.ravel().astype(bool)]
    scale = float(np.linalg.norm(affine[:, 0]))
    # Reusing a vehicle's distance history requires a stronger identity vote.
    # For expansion on a confirmed track, allow limbs to move independently:
    # the fitted body still needs a spatially distributed majority of good pairs.
    seed_fraction, pair_fraction = (0.50, 0.70) if identity_check else (0.40, 0.50)
    if (
        len(support) < max(10, seed_fraction * len(origins), pair_fraction * keep.sum())
        or len(support) * 2 <= keep.sum()
        or np.ptp(support[:, 0]) <= 0.25 * old_width
        or np.ptp(support[:, 1]) <= 0.20 * old_height
        or not 0.90 < scale < 1.12
    ):
        return None
    return scale, support, destinations[keep][consensus.ravel().astype(bool)], affine


def visual_match(before, after, previous_box, current_box):
    return (
        _flow_fit(before, after, previous_box, current_box, identity_check=True)
        is not None
    )


@dataclass(frozen=True)
class _ScaleStep:
    start_ms: float
    log_scale: float
    noise: float
    method: str


def _box_step(old, new, image_hw, start):
    """A textureless object can still have two independently growing box dimensions."""
    height, width = image_hw
    for x, y, right, bottom in (old, new):
        if x <= 1 or y <= 1 or right >= width - 1 or bottom >= height - 1:
            return None
    old_w, old_h = old[2] - old[0], old[3] - old[1]
    new_w, new_h = new[2] - new[0], new[3] - new[1]
    short = min(old_w, old_h, new_w, new_h)
    if short < 8:
        return None
    horizontal, vertical = log(new_w / old_w), log(new_h / old_h)
    # Shape changes and quantization do not provide reliable optical depth.
    noise = max(1 / short, abs(horizontal - vertical) / 2)
    if max(abs(horizontal), abs(vertical)) > 0.16 or horizontal * vertical < 0:
        return None
    return _ScaleStep(start, (horizontal + vertical) / 2, noise, "box_expansion")


def _overlapping_boxes(target, others):
    x, y, right, bottom = target["bbox_xyxy"]
    return [
        b
        for other in others
        if other["track_id"] != target["track_id"]
        for b in (other["bbox_xyxy"],)
        if b[0] < right and b[2] > x and b[1] < bottom and b[3] > y
    ]


def image_expansion(
    row, previous, history, before, after, *, before_ms=None, old_rows=(), new_rows=()
):
    """Measure relative scale in two adjacent captures, even at first detection."""
    route = row["route"] or {}
    now = row["timestamp_ms"]
    if not number(now):
        return (), None, "clock_unknown"
    end = route.get("valid_until_ms", now)
    if route.get("state") != "in_path" or not number(end) or end < now:
        return (), None, "not_in_path"
    if previous is not None and previous["track_id"] != row["track_id"]:
        previous = None
    backward = previous is None
    start = before_ms if backward else previous["timestamp_ms"]
    if start is None:
        return (), None, "no_previous_observation"
    if not number(start) or now <= start:
        return (), None, "clock_unknown"
    if (
        before is None
        or after is None
        or before.shape != after.shape
        or after.ndim != 3
        or after.shape[2] != 3
        or before.dtype != np.uint8
        or after.dtype != np.uint8
    ):
        return (), None, "no_image_pair"
    new = row["bbox_xyxy"]
    old = new if backward else previous["bbox_xyxy"]
    # For a fresh detection, seed points inside the CURRENT object and look
    # backwards into the preceding image. This does not assign a previous ID.
    pair_only = (
        backward
        or row["association"] != "confirmed"
        or previous["association"] != "confirmed"
    )
    if pair_only or row["range_provenance"] != previous["range_provenance"]:
        history = ()
    old_masks = (
        _overlapping_boxes(row if backward else previous, old_rows) if pair_only else ()
    )
    new_masks = _overlapping_boxes(row, new_rows) if pair_only else ()
    images = (after, before, new, old) if backward else (before, after, old, new)
    masks = (new_masks, old_masks) if backward else (old_masks, new_masks)
    upper = row["class_name"] in ("motorcycle", "bicycle")
    try:
        for upper_body in (upper, not upper):
            fit = _flow_fit(
                *images,
                upper_body=upper_body,
                identity_check=backward,
                old_occluders=masks[0],
                new_occluders=masks[1],
            )
            if fit is not None:
                break
    except cv2.error:
        fit = None
    inliers = 0
    if fit is None:
        if pair_only:
            return (), None, "unverified_match"
        step = _box_step(old, new, after.shape[:2], start)
        if step is None:
            return (), None, "unresolved_motion"
    else:
        scale, points, dest, transform = fit
        residual = np.linalg.norm(
            dest - (points @ transform[:, :2].T + transform[:, 2]), axis=1
        )
        spread = np.linalg.norm(points - points.mean(axis=0))
        step = _ScaleStep(
            start,
            -log(scale) if backward else log(scale),
            max(0.001, float(np.median(residual) / spread)),
            "image_expansion",
        )
        inliers = len(points)
    if history and history[-1].method != step.method:
        history = ()
    history = tuple(s for s in history[-15:] if now - s.start_ms <= 350) + (step,)
    growth = sum(s.log_scale for s in history)
    floor = 2 * sqrt(sum(s.noise**2 for s in history))
    if growth < -floor or step.log_scale < -2 * step.noise:
        return history, None, "receding" if growth < -floor else "unresolved_motion"
    if (
        abs(growth) <= floor
        and len(history) >= 2
        and now - history[0].start_ms >= 150
        and all(abs(s.log_scale) <= s.noise for s in history)
    ):
        return history, None, "no_measurable_closure"
    if growth <= floor or (step.method == "box_expansion" and len(history) < 2):
        return history, None, "unresolved_motion"
    span = now - history[0].start_ms
    return (
        history,
        {
            "method": step.method,
            "ttc_s": span / 1000 / expm1(growth),
            "span_ms": span,
            "pairs": len(history),
            "inliers": inliers,
            "log_scale_change": growth,
            "log_scale_noise_floor": floor,
            "pair_only": pair_only,
            "backward_from_detection": backward,
        },
        "estimated",
    )


def reuse_reason(row, previous, last_match_ms, before, after):
    """Called only for adjacent captures. Joined rows retain raw tracker evidence."""
    if (
        previous is None
        or row["distance"] is None
        or previous["distance"] is None
        or row["distance"]["range_ref"] != OPTICAL_Z
        or row["range_provenance"] != previous["range_provenance"]
    ):
        return None
    if (
        previous.get("diagnostic_history") == "visual_match"
        and row["association"] == "confirmed"
        and not row["reasons"]
    ):
        return "confirmed_followup"
    route = row["route"] or {}
    now = row["timestamp_ms"]
    prior_speed = previous["diagnostic_closing_speed_mps"]
    if (
        row["reasons"] != ["shape_change"]
        or row["class_name"] != "vehicle"
        or route.get("state") != "in_path"
        or not number(route.get("valid_until_ms", now))
        or route.get("valid_until_ms", now) < now
        or previous["association"] != "confirmed"
        or prior_speed is None
        or prior_speed <= 0
        or row["distance"]["distance_m"] > previous["distance"]["distance_m"]
        or (last_match_ms is not None and decimal_gap(now, last_match_ms) <= 600)
        or not _width_only(previous["bbox_xyxy"], row["bbox_xyxy"])
    ):
        return None
    try:
        if visual_match(before, after, previous["bbox_xyxy"], row["bbox_xyxy"]):
            return "visual_match"
    except cv2.error:
        # A failed ROI comparison must not discard other objects in this frame.
        return "visual_rejected"
    return "visual_rejected"
