"""차로 추론과 경로 계산 설정."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LaneConfig:
    weights: Path
    ego_x_ratio: float = 0.5
    reference_y_ratio: float = 0.85
    min_span_ratio: float = 0.15
    min_lane_width_ratio: float = 0.08
    max_lane_width_ratio: float = 0.90
    margin_ratio: float = 0.5

    def __post_init__(self) -> None:
        for name in (
            "ego_x_ratio",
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
    return LaneConfig(**values)
