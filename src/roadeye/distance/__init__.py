"""Estimate camera optical-axis depth from RoadEye detection boxes."""

from .runner import HeightPriorDistance, estimate_distance

__all__ = ["HeightPriorDistance", "estimate_distance"]
