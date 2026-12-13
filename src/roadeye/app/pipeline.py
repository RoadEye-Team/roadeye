"""한 프레임을 탐지 → 경로 → 판정 → 추적·위험도 순서로 처리해 결과 레코드를 만든다.

2번 모드(`role2`)에서는 경로 판정 결과와 탐지를 2번 모듈에 넘겨 `track_id`·거리·속도를
받고 TTC로 위험 단계를 정한다. 아니면 앱 추적기(ByteTrack)와 `risk` 자리를 쓴다.
"""

import logging
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from roadeye.detection.verified import VerifiedNightDetector

from .judge import JudgeConfig, display_level, judge_in_path
from .path_stub import PathProvider, PathResult, unavailable_path
from .risk_stub import RiskEstimator
from .role2 import empty_fields
from .source import FrameIdentity

log = logging.getLogger(__name__)


class Detector(Protocol):
    def detect(self, frame: NDArray[np.uint8]) -> list[dict]: ...


class Tracker(Protocol):
    def assign(self, detections: list[dict]) -> list[int | None]: ...


class FrameProcessor:
    """프레임마다 contract.md 필드와 통합 추가 필드를 담은 레코드를 만든다.

    탐지기 예외는 실행을 멈추지 않는다. 해당 프레임을 `detector_status="error"`,
    `detections=[]`로 기록하고 다음 프레임으로 넘어간다. 경로 모듈 예외는 경로 실패로
    기록한다(전체 녹색).
    """

    def __init__(
        self,
        detector: Detector,
        path: PathProvider,
        judge: JudgeConfig,
        risk: RiskEstimator,
        tracker: Tracker | None = None,
        clock: Callable[[], float] = time.perf_counter,
        role2=None,
    ):
        self.detector = detector
        self.path = path
        self.judge = judge
        self.risk = risk
        self.tracker = tracker
        self._clock = clock
        # 2번 모드: roadeye.app.role2.Role2Tracking. 있으면 tracker·risk 대신 쓴다.
        self.role2 = role2

    def process(self, identity: FrameIdentity, frame: NDArray[np.uint8]) -> dict:
        started = self._clock()
        height, width = frame.shape[:2]
        record: dict = {
            "video_id": identity["video_id"],
            "frame_index": identity["frame_index"],
            "timestamp_ms": identity["timestamp_ms"],
            "img_w": width,
            "img_h": height,
            "detector_status": "ok",
        }

        try:
            if isinstance(self.detector, VerifiedNightDetector):
                boxes, record["night_verification"] = self.detector.detect_frame(
                    frame,
                    timestamp_ms=identity["timestamp_ms"],
                    video_id=identity["video_id"],
                    frame_index=identity["frame_index"],
                )
            else:
                boxes = self.detector.detect(frame)
            detections = [dict(d) for d in boxes]
        except Exception as error:  # noqa: BLE001 - 계약상 처리 방식은 호출자가 정한다
            log.warning(
                "detector failed on %s frame %d: %r",
                identity["video_id"],
                identity["frame_index"],
                error,
            )
            record["detector_status"] = "error"
            record["detector_error"] = f"{type(error).__name__}: {error}"
            detections = []

        try:
            path = self.path.estimate(
                frame, identity["frame_index"], identity["timestamp_ms"]
            )
        except Exception as error:  # noqa: BLE001 - 경로를 모르는 프레임으로 기록하고 계속
            log.warning(
                "path failed on %s frame %d: %r",
                identity["video_id"],
                identity["frame_index"],
                error,
            )
            path = unavailable_path(f"path_error: {type(error).__name__}")
        record["path"] = path

        polygon = _polygon(path)
        judged = [
            judge_in_path(obj["bbox_xyxy"], polygon, (height, width), self.judge)
            for obj in detections
        ]
        if self.role2 is not None:
            self._apply_role2(record, identity, detections, judged, frame)
            record["detections"] = detections
            record["proc_ms"] = round((self._clock() - started) * 1000, 2)
            return record

        # 빈 프레임도 추적기에 넘겨야 사라진 객체의 추적이 만료된다
        track_ids = (
            self.tracker.assign(detections)
            if self.tracker is not None
            else [None] * len(detections)
        )
        for obj, track_id, (in_path, reason) in zip(
            detections, track_ids, judged, strict=True
        ):
            ttc_s, risk = None, None
            # 경로 안(기본 사다리꼴로 대신 판정한 경우 포함)으로 확인된 객체만 위험도를
            # 계산한다. 잘린 박스·경로 밖·경로 판정 불가 객체는 뺀다.
            if track_id is not None and in_path is True:
                ttc_s, risk = self.risk.update(
                    track_id,
                    identity["timestamp_ms"],
                    obj["bbox_xyxy"],
                    (height, width),
                )
            # 2번 모드와 같은 필드 구성을 유지한다. 앱 추적 모드에는 거리·속도가 없다.
            obj.update(empty_fields("tracker_without_ttc"))
            obj.update(
                track_id=track_id,
                in_path=in_path,
                in_path_reason=reason,
                risk=risk,
                ttc_s=ttc_s,
                display=display_level(in_path, risk),
            )
        record["tracking_status"] = "app_tracker" if self.tracker else "off"
        record["detections"] = detections
        record["proc_ms"] = round((self._clock() - started) * 1000, 2)
        return record

    def _apply_role2(self, record, identity, detections, judged, frame) -> None:
        """2번 추적·속도와 TTC 판정을 붙인다. 2번 처리 실패는 기록하고 계속한다."""
        in_path = [inside for inside, _ in judged]
        try:
            fields, status = self.role2.process(
                identity, detections, in_path, frame.shape[:2], source_image=frame
            )
            record["tracking_status"] = status
        except Exception as error:  # noqa: BLE001 - 추적 실패도 프레임 기록은 남긴다
            log.warning(
                "tracking failed on %s frame %d: %r",
                identity["video_id"],
                identity["frame_index"],
                error,
            )
            record["tracking_status"] = "error"
            record["tracking_error"] = f"{type(error).__name__}: {error}"
            fields = [empty_fields("tracking_error") for _ in detections]
        for obj, (inside, reason), extra in zip(
            detections, judged, fields, strict=True
        ):
            obj.update(in_path=inside, in_path_reason=reason, **extra)
            obj["display"] = display_level(inside, obj.get("risk"))


def _polygon(path: PathResult):
    """판정에 쓸 다각형. 경로 모듈이 실패했으면 대신 넣은 기본 사다리꼴을 쓴다."""
    if path.get("status") == "ok":
        polygon = path.get("path_polygon")
    else:
        polygon = path.get("fallback_polygon")
    if not polygon or len(polygon) < 3:
        return None
    return polygon
