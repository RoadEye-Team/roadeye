"""Segment-scoped RoadEye tracking and observation sidecars."""

from .contract import FrameContext, TrackedFrame
from .delivery import FrameDelivery
from .runner import optical_distance_batch
from .speed import SegmentSpeed, ValidatedProfile
from .tracker import SegmentTracker

__all__ = [
    "FrameContext",
    "FrameDelivery",
    "SegmentSpeed",
    "SegmentTracker",
    "TrackedFrame",
    "ValidatedProfile",
    "optical_distance_batch",
]
