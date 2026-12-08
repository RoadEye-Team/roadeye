"""Segment-scoped RoadEye tracking and observation sidecars."""

from .contract import FrameContext, TrackedFrame
from .speed import SegmentSpeed, ValidatedProfile
from .tracker import SegmentTracker

__all__ = [
    "FrameContext",
    "SegmentSpeed",
    "SegmentTracker",
    "TrackedFrame",
    "ValidatedProfile",
]
