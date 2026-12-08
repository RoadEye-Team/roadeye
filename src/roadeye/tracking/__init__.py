"""Segment-scoped RoadEye tracking and observation sidecars."""

from .contract import FrameContext, TrackedFrame
from .tracker import SegmentTracker

__all__ = ["FrameContext", "SegmentTracker", "TrackedFrame"]
