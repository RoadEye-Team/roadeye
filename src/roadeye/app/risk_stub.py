"""위험도 모듈이 들어올 자리. 지금은 모든 객체에 등급과 TTC 없음(None)을 반환한다.

위험도 담당 모듈은 같은 메서드를 구현해 교체한다. 등급은 coding-convention.md의
낮음·주의·높음에 맞춰 "low", "caution", "high" 중 하나 또는 None이다.

12/9 팀 합의(위험도 담당 제안): 유효한 TTC가 1.3초 미만이면 high(빨강), 1.3초 이상
2초 미만이면 caution(주황). 경로 안이지만 거리·속도가 없거나 만료되면 등급과 TTC는
None으로 두고 녹색을 유지한다. 등급은 위험도 모듈이 정하고 통합은 색만 칠한다.
"""

from collections.abc import Sequence
from typing import Literal, Protocol

RiskLevel = Literal["low", "caution", "high"]


class RiskEstimator(Protocol):
    def update(
        self,
        track_id: int,
        timestamp_ms: float | None,
        bbox_xyxy: Sequence[float],
        image_hw: tuple[int, int],
    ) -> tuple[float | None, RiskLevel | None]:
        """같은 추적 ID의 연속 관측을 받아 (TTC 초, 위험 등급)을 반환한다."""
        ...

    def reset(self) -> None: ...


class NoRisk:
    def update(
        self,
        track_id: int,
        timestamp_ms: float | None,
        bbox_xyxy: Sequence[float],
        image_hw: tuple[int, int],
    ) -> tuple[float | None, RiskLevel | None]:
        return None, None

    def reset(self) -> None:
        pass
