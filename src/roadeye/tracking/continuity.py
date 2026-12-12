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
    before, after, previous_box, current_box, *, upper_body=False, identity_check=False
):
    """Test motion and patch appearance in the car interior in adjacent source images."""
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


def image_expansion(row, previous, status, history, before, after):
    """Estimate time to optical contact using observed scale, without a metric height."""
    if (
        previous is None
        or row["association"] != "confirmed"
        or row["class_name"] not in ("pedestrian", "motorcycle", "bicycle")
    ):
        return (), None
    if previous["association"] != "confirmed" and previous["reasons"] != [
        "predicted_overlap"
    ]:
        return (), None
    lineage = row["range_provenance"] or {}
    if (
        lineage.get("range_ref") != OPTICAL_Z
        or lineage.get("source") != "measured"
        or lineage.get("measurement_kind") != "observed"
        or lineage != previous["range_provenance"]
    ):
        return (), None
    if status != "warming_up" and (
        status != "missing_range" or row["distance_reason"] != "missing_class_height"
    ):
        return (), None
    if (
        previous["distance"] is None
        and previous["distance_reason"] != "missing_class_height"
    ):
        return (), None
    route = row["route"] or {}
    now = row["timestamp_ms"]
    valid_until = route.get("valid_until_ms", now)
    if route.get("state") != "in_path" or not number(valid_until) or valid_until < now:
        return (), None
    # On the first confirmed observation after a predicted rival, start a new
    # image-only measurement using the two observed boxes. Never inherit speed.
    if previous["association"] != "confirmed":
        history = ()
    try:
        fit = _flow_fit(
            before,
            after,
            previous["bbox_xyxy"],
            row["bbox_xyxy"],
            upper_body=row["class_name"] in ("motorcycle", "bicycle"),
        )
        if fit is None and row["class_name"] == "pedestrian":
            # A walking person's legs move independently of the torso.
            fit = _flow_fit(
                before, after, previous["bbox_xyxy"], row["bbox_xyxy"], upper_body=True
            )
    except cv2.error:
        fit = None
    if fit is None:
        return (), None
    scale, points, dest, transform = fit
    residual = np.linalg.norm(
        dest - (points @ transform[:, :2].T + transform[:, 2]), axis=1
    )
    spread = np.linalg.norm(points - points.mean(axis=0))
    # Compare the expansion to pixel-fit scatter. Pure translation has unit scale.
    noise = max(0.001, float(np.median(residual) / spread))
    step = _ScaleStep(previous["timestamp_ms"], log(scale), noise)
    history = tuple(s for s in history[-15:] if now - s.start_ms <= 350) + (step,)
    growth = sum(s.log_scale for s in history)
    noise_floor = 2 * sqrt(sum(s.noise**2 for s in history))
    if growth <= noise_floor or step.log_scale < -2 * noise:
        return history, None
    elapsed_ms = now - history[0].start_ms
    # size_now / size_start = depth_start / depth_now for a rigid target.
    return history, {
        "ttc_s": (elapsed_ms / 1000) / expm1(growth),
        "span_ms": elapsed_ms,
        "pairs": len(history),
        "log_scale_change": growth,
        "log_scale_noise_floor": noise_floor,
        "inliers": len(points),
    }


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
