"""2번 추적·상대접근속도 모듈(`roadeye.tracking.FrameDelivery`)과 1번 거리 응답을 연결한다.

12/9 합의대로 2번 모드에서는 2번이 발급한 `track_id`를 화면·저장·문제 사례에 그대로 쓰고
앱의 ByteTrack은 실행하지 않는다. 같은 프레임의 객체는 프레임 키와 탐지 인덱스·토큰으로,
여러 프레임에 걸친 객체는 2번 `track_id`로 잇는다.

거리는 1번 담당이다. 1번 실행기가 저장소에 들어오기 전까지는 `DistanceSource`로 임시 거리를
넣는다. `NoDistance`는 거리를 보내지 않고(2번이 거리 누락으로 확정), `ReplayDistance`는
1번이 저장한 거리 응답(JSONL)을 프레임 번호로 다시 넣는다.
"""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from roadeye.tracking import FrameContext, FrameDelivery, optical_distance_batch
from roadeye.tracking.contract import Observation

from .source import FrameIdentity
from .ttc import TtcConfig, assess_ttc

log = logging.getLogger(__name__)
RUN_ID = "roadeye-app"
DETECTION_FIELDS = ("class_id", "class_name", "confidence", "bbox_xyxy")


class DistanceSource(Protocol):
    """1번 거리 실행기 자리. 한 프레임 요청에 대한 응답 전체를 돌려준다."""

    method_id: str
    calibration_id: str

    def measure(self, context: FrameContext, detections: list[dict]) -> dict | None:
        """`{"distances": [...]}` 형식의 1번 응답. 기한 안에 응답이 없으면 None."""
        ...


class NoDistance:
    """거리 입력이 없다. 2번은 모든 객체를 거리 누락으로 확정하고 TTC는 판정 불가다."""

    method_id = "none"
    calibration_id = "none"

    def measure(self, context: FrameContext, detections: list[dict]) -> dict | None:
        return None


class ReplayDistance:
    """1번이 저장한 거리 응답 JSONL을 같은 영상·프레임 번호로 다시 넣는 임시 입력.

    저장된 응답의 탐지 순서·클래스가 지금 탐지와 같을 때만 쓴다. 토큰은 실행마다 달라지므로
    탐지 인덱스로 맞춘 뒤 지금 프레임의 토큰으로 바꿔 넣는다. 맞지 않는 프레임은 응답 없음으로
    처리한다.
    """

    def __init__(self, path: Path, *, method_id: str, calibration_id: str):
        self.method_id = method_id
        self.calibration_id = calibration_id
        self._replies: dict[tuple[str, int], dict] = {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    reply = json.loads(line)
                    self._replies[(reply["video_id"], reply["frame_index"])] = reply

    def measure(self, context: FrameContext, detections: list[dict]) -> dict | None:
        reply = self._replies.get((context.video_id, context.frame_index))
        if reply is None or len(reply["distances"]) != len(detections):
            return None
        by_index = {row["detection_index"]: row for row in reply["distances"]}
        rows = []
        for det in detections:
            row = by_index.get(det["detection_index"])
            if row is None or row["class_id"] != det["class_id"]:
                return None
            rows.append({**row, "detection_token": det["detection_token"]})
        # 거리 정의·단위는 저장된 응답 그대로 넘겨 2번이 검사하게 한다.
        return {
            **reply,
            "timestamp_ms": context.timestamp_ms,
            "distances": rows,
        }


class Role2Tracking:
    """입력 하나(영상·이미지)마다 2번 `FrameDelivery`를 하나 두고 프레임을 확정·조회한다."""

    def __init__(self, distance: DistanceSource, ttc: TtcConfig | None = None):
        self.distance = distance
        self.ttc = ttc or TtcConfig()
        self._delivery: FrameDelivery | None = None
        self._video_id: str | None = None

    def reset(self) -> None:
        """새 입력을 시작한다. 2번의 ID와 속도 이력은 입력 사이에 이어지지 않는다."""
        self._delivery = None
        self._video_id = None

    def process(
        self,
        identity: FrameIdentity,
        detections: list[dict],
        in_path: Sequence[bool | None],
        image_hw: tuple[int, int],
    ) -> list[dict]:
        """탐지마다 2번 결과(`track_id`, 거리, 속도)와 TTC 판정을 담은 필드를 돌려준다."""
        height, width = image_hw
        if self._delivery is None or self._video_id != identity["video_id"]:
            self._video_id = identity["video_id"]
            self._delivery = FrameDelivery(
                RUN_ID, identity["video_id"], 0, image_size_px=(width, height)
            )
        context = FrameContext(
            RUN_ID,
            identity["video_id"],
            0,
            identity["frame_index"],
            identity["timestamp_ms"],
        )
        requests = []
        for index, det in enumerate(detections):
            request = {key: det[key] for key in DETECTION_FIELDS}
            request["detection_index"] = index
            request["detection_token"] = Observation.capture(
                context, index, request
            ).detection_token
            requests.append(request)
        # 경로 판정을 2번에 함께 넘겨 2번의 임계 비교(threshold_*)에도 쓰이게 한다.
        routes = [
            {
                "detection_token": request["detection_token"],
                "state": "in_path" if inside else "out_of_path",
            }
            for request, inside in zip(requests, in_path, strict=True)
            if inside is not None
        ]
        response = self.distance.measure(context, requests)
        batch = (
            None
            if response is None
            else optical_distance_batch(
                context,
                requests,
                response,
                method_id=self.distance.method_id,
                calibration_id=self.distance.calibration_id,
            )
        )
        self._delivery.accept(context, requests, batch, routes)
        view = (
            self._delivery.view(context, context.timestamp_ms)
            if context.timestamp_ms is not None
            else {"state": "clock_unavailable", "objects": []}
        )
        rows = {row["detection_index"]: row for row in view["objects"]}
        return [
            self._fields(rows.get(index), inside, view["state"])
            for index, inside in enumerate(in_path)
        ]

    def _fields(self, row: dict | None, in_path: bool | None, state: str) -> dict:
        if row is None:
            # 시각이 없거나(이미지 등) 2번이 이 탐지를 조회 결과에 넣지 않은 경우
            result = assess_ttc(
                in_path=in_path,
                distance_m=None,
                closing_speed_mps=None,
                unavailable_reason=f"tracking_{state}",
                config=self.ttc,
            )
            return {
                "track_id": None,
                "distance_m": None,
                "speed_status": None,
                "closing_speed_mps": None,
                "diagnostic_closing_speed_mps": None,
                **_ttc_fields(result),
            }
        distance = row.get("distance")
        distance_m = None if distance is None else distance.get("distance_m")
        reason = row.get("distance_reason") if distance_m is None else None
        result = assess_ttc(
            in_path=in_path,
            distance_m=distance_m,
            closing_speed_mps=row.get("closing_speed_mps"),
            diagnostic_closing_speed_mps=row.get("diagnostic_closing_speed_mps"),
            unavailable_reason=reason or row.get("speed_status"),
            config=self.ttc,
        )
        return {
            "track_id": row["track_id"],
            "distance_m": distance_m,
            "speed_status": row.get("speed_status"),
            "closing_speed_mps": row.get("closing_speed_mps"),
            "diagnostic_closing_speed_mps": row.get("diagnostic_closing_speed_mps"),
            **_ttc_fields(result),
        }


def _ttc_fields(result) -> dict:
    return {
        "ttc_s": result.ttc_s,
        "risk": result.risk,
        "ttc_reason": result.reason,
        "ttc_speed_source": result.speed_source,
    }
