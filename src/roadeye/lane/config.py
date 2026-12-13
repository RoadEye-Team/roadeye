"""차로 추론과 경로 계산 설정."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class LaneChangeConfig:
    approach_ms: int = 300
    settle_ms: int = 500
    max_gap_ms: int = 250
    max_maneuver_ms: int = 5000
    approach_ratio: float = 0.30
    min_shift_ratio: float = 0.10
    crossing_margin_ratio: float = 0.05
    match_distance_ratio: float = 0.35

    def __post_init__(self) -> None:
        for name in ("approach_ms", "settle_ms", "max_gap_ms", "max_maneuver_ms"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "approach_ratio",
            "min_shift_ratio",
            "crossing_margin_ratio",
            "match_distance_ratio",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not 0 < value < 0.5:
                raise ValueError(f"{name} must be in (0, 0.5)")
        if self.crossing_margin_ratio >= self.approach_ratio:
            raise ValueError("crossing_margin_ratio must be below approach_ratio")
        if self.max_maneuver_ms <= self.approach_ms + self.settle_ms:
            raise ValueError("max_maneuver_ms must exceed approach_ms + settle_ms")


@dataclass(frozen=True)
class LaneConfig:
    weights: Path
    ego_x_ratio: float = 0.5
    reference_y_ratio: float = 0.85
    min_span_ratio: float = 0.15
    min_lane_width_ratio: float = 0.08
    max_lane_width_ratio: float = 0.90
    margin_ratio: float = 0.5
    lane_change: LaneChangeConfig = LaneChangeConfig()
    device: Literal["auto", "cpu", "coreml"] = "auto"
    temporal_path: bool = False
    coreml_weights: Path | None = None

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "coreml"):
            raise ValueError("device must be auto, cpu, or coreml")
        if not isinstance(self.temporal_path, bool):
            raise ValueError("temporal_path must be a boolean")
        if not 0 < self.ego_x_ratio < 1:
            raise ValueError("ego_x_ratio must be in (0, 1)")
        for name in (
            "reference_y_ratio",
            "min_span_ratio",
            "min_lane_width_ratio",
            "max_lane_width_ratio",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.min_lane_width_ratio >= self.max_lane_width_ratio:
            raise ValueError("min_lane_width_ratio must be below max_lane_width_ratio")
        if not math.isfinite(self.margin_ratio) or self.margin_ratio < 0:
            raise ValueError("margin_ratio must be finite and non-negative")


def load_config(path: Path) -> LaneConfig:
    """TOML을 읽고 상대 가중치 경로를 설정 파일 기준으로 해석한다."""
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    values["weights"] = path.parent / values["weights"]
    if "coreml_weights" in values:
        values["coreml_weights"] = path.parent / values["coreml_weights"]
    values["lane_change"] = LaneChangeConfig(**values.get("lane_change", {}))
    return LaneConfig(**values)
