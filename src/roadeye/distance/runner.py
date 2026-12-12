"""Role 1 distance estimates for the current frame's detection boxes."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from roadeye.tracking import FrameContext

DISTANCE_DEFINITION = "camera_optical_axis_depth_at_object_bottom_center_approximation"


class DistanceEstimate(TypedDict):
    distance_m: float | None
    valid: bool
    reason: str | None


def _finite_number(value: object) -> bool:
    try:
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    except OverflowError:
        return False


def _positive_number(value: object) -> bool:
    return _finite_number(value) and value > 0


def _valid_boundary_guard(guard: float, height: int) -> bool:
    return _finite_number(guard) and 0 <= guard < height / 2


def _invalid(reason: str) -> DistanceEstimate:
    return {"distance_m": None, "valid": False, "reason": reason}


def estimate_distance(
    detection: Mapping,
    *,
    width: int,
    height: int,
    fy_px: float,
    height_priors_m: Mapping[int, float],
    boundary_guard_px: float = 1,
) -> DistanceEstimate:
    """Estimate depth as focal length times class height divided by box height."""
    if not _positive_number(width) or not _positive_number(height):
        return _invalid("invalid_frame_size")
    if not _valid_boundary_guard(boundary_guard_px, height):
        return _invalid("invalid_boundary_guard")
    box = detection.get("bbox_xyxy")
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or not all(map(_finite_number, box))
    ):
        return _invalid("invalid_bbox")
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return _invalid("invalid_bbox")
    if detection.get("severely_truncated") is True:
        return _invalid("severe_truncation")
    if top <= boundary_guard_px or bottom >= height - boundary_guard_px:
        return _invalid("vertical_frame_boundary")
    if not _positive_number(fy_px):
        return _invalid("missing_or_invalid_fy")
    class_id = detection.get("class_id")
    prior = height_priors_m.get(class_id) if type(class_id) is int else None
    if not _positive_number(prior):
        return _invalid("missing_class_height")
    distance = fy_px * prior / (bottom - top)
    if not _positive_number(distance):
        return _invalid("invalid_distance")
    return {"distance_m": float(distance), "valid": True, "reason": None}


class HeightPriorDistance:
    """Return one depth estimate per detection with the input identity intact."""

    method_id = "role1_bbox_height_v1"

    def __init__(
        self,
        *,
        calibration_id: str,
        width: int,
        height: int,
        fy_px: float,
        height_priors_m: Mapping[int, float],
        boundary_guard_px: float = 1,
    ):
        if not isinstance(calibration_id, str) or not calibration_id.strip():
            raise ValueError("calibration_id must be non-empty")
        if not all(
            type(size) is int and _positive_number(size) for size in (width, height)
        ):
            raise ValueError("image_width and image_height must be positive integers")
        if not _positive_number(fy_px):
            raise ValueError("fy_px must be a finite positive number")
        if not _valid_boundary_guard(boundary_guard_px, height):
            raise ValueError(
                "boundary_guard_px must be nonnegative and below half the image height"
            )
        if not height_priors_m or any(
            type(key) is not int or key < 0 or not _positive_number(value)
            for key, value in height_priors_m.items()
        ):
            raise ValueError(
                "height_priors_m must contain positive heights by class ID"
            )
        self.calibration_id = calibration_id
        self._settings = {
            "width": width,
            "height": height,
            "fy_px": fy_px,
            "height_priors_m": dict(height_priors_m),
            "boundary_guard_px": boundary_guard_px,
        }

    @classmethod
    def from_config(cls, path: str | Path) -> HeightPriorDistance:
        """Load an explicitly selected camera calibration and height profile."""
        with Path(path).open("rb") as stream:
            config = tomllib.load(stream)
        try:
            priors = config["height_priors_m"]
            if not isinstance(priors, dict) or any(
                not key.isascii() or not key.isdecimal() or str(int(key)) != key
                for key in priors
            ):
                raise ValueError("height_priors_m keys must be decimal class IDs")
            return cls(
                calibration_id=config["calibration_id"],
                width=config["image_width"],
                height=config["image_height"],
                fy_px=config["fy_px"],
                height_priors_m={int(key): value for key, value in priors.items()},
                boundary_guard_px=config.get("boundary_guard_px", 1),
            )
        except (KeyError, ValueError) as error:
            raise ValueError(f"{path}: invalid distance config: {error}") from error

    def estimate_frame(
        self,
        *,
        video_id: str,
        frame_index: int,
        timestamp_ms: float | None,
        detections: list[dict],
    ) -> dict:
        distances = []
        for index, detection in enumerate(detections):
            distances.append(
                {
                    "detection_index": detection.get("detection_index", index),
                    "detection_id": detection.get("detection_id"),
                    "class_id": detection.get("class_id"),
                    **estimate_distance(detection, **self._settings),
                    "detection_token": detection.get("detection_token"),
                }
            )
        return {
            "video_id": video_id,
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "distances": distances,
            "distance_definition": DISTANCE_DEFINITION,
            "unit": "m",
        }

    def measure(self, context: FrameContext, detections: list[dict]) -> dict:
        """Supply the distance response expected by the app's DistanceSource."""
        return self.estimate_frame(
            video_id=context.video_id,
            frame_index=context.frame_index,
            timestamp_ms=context.timestamp_ms,
            detections=detections,
        )
