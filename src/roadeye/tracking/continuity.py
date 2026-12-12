"""Image evidence for diagnostic optical-depth continuity on a single track."""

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


def visual_match(before, after, previous_box, current_box):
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
        return False
    old_left, old_top, old_right, old_bottom = previous_box
    new_left, new_top, new_right, new_bottom = current_box
    height, width = after.shape[:2]
    if (
        min(old_left, new_left, old_top, new_top) < 0
        or max(old_right, new_right) > width
        or max(old_bottom, new_bottom) > height
    ):
        return False
    # Crop a shared neighborhood. Exclude box borders and most surrounding background.
    left = max(0, int(min(old_left, new_left)) - 16)
    top = max(0, int(min(old_top, new_top)) - 16)
    right = int(max(old_right, new_right)) + 17
    bottom = int(max(old_bottom, new_bottom)) + 17
    prev = cv2.cvtColor(before[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    cur = cv2.cvtColor(after[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(prev)
    old_width, old_height = old_right - old_left, old_bottom - old_top
    mask[
        int(old_top - top + 0.18 * old_height) : int(
            old_bottom - top - 0.22 * old_height
        ),
        int(old_left - left + 0.18 * old_width) : int(
            old_right - left - 0.18 * old_width
        ),
    ] = 255
    features = cv2.goodFeaturesToTrack(prev, 80, 0.015, 5, mask=mask)
    if features is None or len(features) < 10:
        return False
    dest, forward, err = cv2.calcOpticalFlowPyrLK(prev, cur, features, None)
    if dest is None:
        return False
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(cur, prev, dest, None)
    if back is None:
        return False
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
        return False
    affine, consensus = cv2.estimateAffinePartial2D(
        origins[keep], destinations[keep], method=cv2.RANSAC, ransacReprojThreshold=2
    )
    if affine is None or consensus is None:
        return False
    support = origins[keep][consensus.ravel().astype(bool)]
    return bool(
        len(support) >= max(10, 0.50 * len(origins), 0.70 * keep.sum())
        and np.ptp(support[:, 0]) > 0.25 * old_width
        and np.ptp(support[:, 1]) > 0.20 * old_height
        and 0.90 < np.linalg.norm(affine[:, 0]) < 1.12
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
