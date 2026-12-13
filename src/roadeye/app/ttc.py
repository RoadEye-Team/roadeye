"""거리와 상대접근속도로 TTC(초)와 위험 단계를 정한다 (4번 담당).

거리는 1번, 추적 ID와 접근속도는 2번(`roadeye.tracking.FrameDelivery`) 출력을 받아 쓰고
여기서 다시 추정하지 않는다. 12/9 팀 합의:

| 조건 | 결과 |
| --- | --- |
| 경로 안(`in_path` 참, 대체 사다리꼴 포함)이 아님 | 계산하지 않음 (`not_in_path`) |
| 거리 또는 접근속도 없음·만료 | 녹색 유지, `ttc_s`·`risk` null, 사유 기록 |
| 접근속도 0 이하 (간격 유지·멀어짐) | 위험 없음 (`not_closing`) |
| TTC < 1.3초 | `high` (빨강) |
| 1.3초 ≤ TTC < 2초 | `caution` (주황) |

2번 코어는 검증된 범퍼 거리 프로필이 있을 때만 경고용 `closing_speed_mps`를 주고, 카메라
광축 깊이 같은 실제 영상 입력에는 진단용 `diagnostic_closing_speed_mps`만 준다.
`use_diagnostic_speed`를 켜면 경고용이 없을 때 진단용으로 계산하고 `speed_source`에
`diagnostic`을 남겨 추정값임을 구분한다.
영상 추정은 image_expansion 또는 box_expansion으로 기록하며 위험 등급은 비워 둔다.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .risk_stub import RiskLevel

SpeedSource = Literal["warning", "diagnostic", "image_expansion", "box_expansion"]


@dataclass(frozen=True)
class TtcConfig:
    high_s: float = 1.3
    caution_s: float = 2.0
    use_diagnostic_speed: bool = False
    diagnostic_continuity: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.high_s < self.caution_s:
            raise ValueError("TTC thresholds must satisfy 0 < high_s < caution_s")


@dataclass(frozen=True)
class TtcResult:
    ttc_s: float | None
    risk: RiskLevel | None
    reason: str | None
    speed_source: SpeedSource | None
    distance_m: float | None
    closing_speed_mps: float | None


def assess_ttc(
    *,
    in_path: bool | None,
    distance_m: float | None,
    closing_speed_mps: float | None,
    diagnostic_closing_speed_mps: float | None = None,
    image_ttc_s: float | None = None,
    image_method: Literal["image_expansion", "box_expansion"] = "image_expansion",
    unavailable_reason: str | None = None,
    config: TtcConfig = TtcConfig(),
) -> TtcResult:
    """한 객체의 TTC와 위험 단계를 정한다. 계산할 수 없으면 `reason`에 사유를 남긴다.

    `unavailable_reason`은 거리·속도가 없을 때 2번이 준 사유(`speed_status`,
    `distance_reason` 등)로, 그대로 기록한다.
    """
    if in_path is not True:
        return TtcResult(None, None, "not_in_path", None, distance_m, None)

    speed, source = closing_speed_mps, "warning"
    if speed is None and config.use_diagnostic_speed:
        speed, source = diagnostic_closing_speed_mps, "diagnostic"
    if (
        speed is None
        and config.use_diagnostic_speed
        and config.diagnostic_continuity
        and image_ttc_s is not None
        and isfinite(image_ttc_s)
        and image_ttc_s > 0
    ):
        # Apparent expansion gives no metric distance or validated collision warning.
        return TtcResult(image_ttc_s, None, None, image_method, distance_m, None)
    if speed is None:
        return TtcResult(
            None, None, unavailable_reason or "no_speed", None, distance_m, None
        )
    if distance_m is None:
        return TtcResult(
            None, None, unavailable_reason or "no_distance", source, None, speed
        )
    if speed <= 0:
        return TtcResult(None, None, "not_closing", source, distance_m, speed)

    ttc_s = distance_m / speed
    if ttc_s < config.high_s:
        risk = "high"
    elif ttc_s < config.caution_s:
        risk = "caution"
    else:
        risk = None
    return TtcResult(ttc_s, risk, None, source, distance_m, speed)
