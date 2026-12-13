"""2번 추적·상대접근속도 모듈(`roadeye.tracking.FrameDelivery`)과 1번 거리 응답을 연결한다.

12/9 합의대로 2번 모드에서는 2번이 발급한 `track_id`를 화면·저장·문제 사례에 그대로 쓰고
앱의 ByteTrack은 실행하지 않는다. 같은 프레임의 객체는 프레임 키와 탐지 인덱스·토큰으로,
여러 프레임에 걸친 객체는 2번 `track_id`로 잇는다.

거리는 1번 담당이고 `DistanceSource`로 받는다. `Role1Distance`는 1번 거리 실행기로 현재 박스에서
계산하고, `NoDistance`는 거리를 보내지 않으며(2번이 거리 누락으로 확정), `ReplayDistance`는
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
# 거리 설정의 원본 크기보다 영상이 이만큼(px) 큰 것은 인코딩 패딩으로 보고 허용한다.
SIZE_PADDING_PX = 1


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


class Role1Distance:
    """1번 거리 실행기(`roadeye.distance.HeightPriorDistance`)로 현재 프레임 박스의 거리를 계산한다.

    카메라 설정 TOML의 `image_width`·`image_height`를 `image_size`로 노출한다. 1번 실행기는
    원본 좌표 범위를 벗어난 박스를 무효로 처리하므로, 다른 크기의 영상에 쓰면 거리가 모두
    비게 된다. `Role2Tracking`이 프레임 크기와 대조해 다르면 거리를 보내지 않고, 경로 안 객체의
    `ttc_reason`을 `distance_size_mismatch`로 남긴다(추적 ID는 그대로 준다).
    """

    def __init__(self, config: Path):
        import hashlib
        import tomllib

        from roadeye.distance import HeightPriorDistance

        # 파일을 한 번만 읽고, 그 바이트로 실행기·크기 검사·실행 기록 해시를 모두 만든다.
        # 다시 읽으면 그 사이에 파일이 바뀔 때 서로 다른 설정이 섞인다.
        data = Path(config).read_bytes()
        self.config_sha256 = hashlib.sha256(data).hexdigest()
        try:
            settings = tomllib.loads(data.decode("utf-8"))
            priors = settings["height_priors_m"]
            # HeightPriorDistance.from_config와 같은 키 검사 (클래스 ID 10진수)
            if not isinstance(priors, dict) or any(
                not key.isascii() or not key.isdecimal() or str(int(key)) != key
                for key in priors
            ):
                raise ValueError("height_priors_m keys must be decimal class IDs")
            self._runner = HeightPriorDistance(
                calibration_id=settings["calibration_id"],
                width=settings["image_width"],
                height=settings["image_height"],
                fy_px=settings["fy_px"],
                height_priors_m={int(key): value for key, value in priors.items()},
                boundary_guard_px=settings.get("boundary_guard_px", 1),
            )
        except (KeyError, ValueError) as error:
            raise ValueError(f"{config}: invalid distance config: {error}") from error
        # 실행기가 검증을 통과한 값과 같은 값이다.
        self.image_size = (settings["image_width"], settings["image_height"])
        self.method_id = self._runner.method_id
        self.calibration_id = self._runner.calibration_id

    def measure(self, context: FrameContext, detections: list[dict]) -> dict | None:
        return self._runner.measure(context, detections)


class ReplayDistance:
    """1번이 저장한 거리 응답을 같은 영상·프레임 번호로 다시 넣는 임시 입력.

    거리 응답(`distances`)과 그 응답을 만든 탐지 요청(`requests`, 박스 좌표 포함)을 함께 읽는다.
    저장된 탐지와 지금 탐지가 인덱스마다 같은 클래스이고 박스가 충분히 겹칠(IoU ≥
    `min_iou`) 때만 그 프레임을 재생한다. 같은 클래스 객체의 순서가 바뀌면 박스가 맞지 않아
    거절되므로 다른 객체의 거리가 붙지 않는다. 토큰은 실행마다 달라지므로 대응을 확인한 뒤 지금
    프레임의 토큰으로 바꿔 넣는다. 맞지 않는 프레임은 응답 없음(None)으로 처리한다.
    """

    def __init__(
        self,
        distances: Path,
        requests: Path,
        *,
        method_id: str,
        calibration_id: str,
        min_iou: float = 0.5,
    ):
        self.method_id = method_id
        self.calibration_id = calibration_id
        self.min_iou = min_iou
        self._replies = _read_frames(distances)
        self._requests = _read_frames(requests)

    def measure(self, context: FrameContext, detections: list[dict]) -> dict | None:
        key = (context.video_id, context.frame_index)
        reply, request = self._replies.get(key), self._requests.get(key)
        if reply is None or request is None:
            return None
        saved = request["detections"]
        if len(reply["distances"]) != len(detections) or len(saved) != len(detections):
            return None
        by_index = {row["detection_index"]: row for row in reply["distances"]}
        rows = []
        for index, det in enumerate(detections):
            row = by_index.get(det["detection_index"])
            if (
                row is None
                or row["class_id"] != det["class_id"]
                or saved[index]["class_id"] != det["class_id"]
                or _iou(saved[index]["bbox_xyxy"], det["bbox_xyxy"]) < self.min_iou
            ):
                return None
            # 저장 당시 실행의 문맥 필드는 빼고 지금 요청에 맞춘다 (요청에 detection_id 없음).
            row = {
                key: value
                for key, value in row.items()
                if key not in ("run_id", "segment_id", "video_id", "frame_index")
            }
            rows.append(
                {**row, "detection_token": det["detection_token"], "detection_id": None}
            )
        # 거리 정의·단위는 저장된 응답 그대로 넘겨 2번이 검사하게 하고, 실행·구간·프레임
        # 문맥은 지금 프레임 값으로 둔다.
        header = {
            key: value
            for key, value in reply.items()
            if key not in ("run_id", "segment_id", "distances")
        }
        return {
            **header,
            "video_id": context.video_id,
            "frame_index": context.frame_index,
            "timestamp_ms": context.timestamp_ms,
            "distances": rows,
        }


def _read_frames(path: Path) -> dict[tuple[str, int], dict]:
    frames = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                frames[(row["video_id"], row["frame_index"])] = row
    return frames


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Role2Tracking:
    """입력 하나(영상·이미지)마다 2번 `FrameDelivery`를 하나 두고 프레임을 확정·조회한다."""

    def __init__(self, distance: DistanceSource, ttc: TtcConfig | None = None):
        self.distance = distance
        self.ttc = ttc or TtcConfig(
            use_diagnostic_speed=True, diagnostic_continuity=True
        )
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
        *,
        source_image=None,
    ) -> tuple[list[dict], str]:
        """탐지마다 2번 결과(`track_id`, 거리, 속도)와 TTC 판정 필드, 프레임 추적 상태를 준다.

        추적 상태는 2번이 이 프레임의 ID를 줬으면 `ok`, 못 줬으면 2번 조회 상태
        (`clock_unavailable`: 촬영시각 없음 등)다. 2번은 촬영시각으로 ID와 속도를 이으므로
        시각이 없는 프레임(정지 이미지, 시각을 못 얻은 영상 프레임)은 `track_id`가 null이다.
        """
        size_mismatch = self._size_mismatch(image_hw)
        if self._delivery is None or self._video_id != identity["video_id"]:
            self._video_id = identity["video_id"]
            if size_mismatch:
                log.warning(
                    "%s: distance config is for %dx%d frames, got %dx%d; "
                    "distances are not sent (ttc_reason: distance_size_mismatch)",
                    identity["video_id"],
                    *self.distance.image_size,
                    image_hw[1],
                    image_hw[0],
                )
            # 박스 하단 이동률(image_size_px)은 TTC에 쓰지 않으므로 계산하지 않는다.
            self._delivery = FrameDelivery(RUN_ID, identity["video_id"], 0)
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
        # 크기가 다른 영상에 그 카메라 설정의 거리를 붙이지 않는다. 추적 ID는 그대로 준다.
        response = None if size_mismatch else self.distance.measure(context, requests)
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
        self._delivery.accept(
            context,
            requests,
            batch,
            routes,
            source_image=source_image if self.ttc.diagnostic_continuity else None,
        )
        view = (
            self._delivery.view(context, context.timestamp_ms)
            if context.timestamp_ms is not None
            else {"state": "clock_unavailable", "objects": []}
        )
        rows = {row["detection_index"]: row for row in view["objects"]}
        fields = [
            self._fields(rows.get(index), inside, view["state"])
            for index, inside in enumerate(in_path)
        ]
        if size_mismatch:
            for item, inside in zip(fields, in_path, strict=True):
                if inside is True and item["ttc_s"] is None:
                    item["ttc_reason"] = "distance_size_mismatch"
        status = (
            "ok" if view["state"] in ("observed", "no_observations") else view["state"]
        )
        return fields, status

    def _size_mismatch(self, image_hw: tuple[int, int]) -> bool:
        """거리 설정의 원본 크기와 프레임 크기가 다른지. 설정에 크기가 없으면 대조하지 않는다.

        인코더가 홀수 크기를 짝수로 맞춘 1 px 패딩은 허용한다 (KITTI 1242x375 → MP4 1242x376).
        """
        expected = getattr(self.distance, "image_size", None)
        if expected is None:
            return False
        frame_size = (image_hw[1], image_hw[0])
        return any(
            not 0 <= got - want <= SIZE_PADDING_PX
            for got, want in zip(frame_size, expected, strict=True)
        )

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
            image_ttc_s=(row.get("image_expansion") or {}).get("ttc_s"),
            image_method=(row.get("image_expansion") or {}).get(
                "method", "image_expansion"
            ),
            unavailable_reason=reason or row.get("speed_status"),
            config=self.ttc,
        )
        return {
            "track_id": row["track_id"],
            **(
                {
                    "diagnostic_history": row.get("diagnostic_history"),
                    **(
                        {"image_expansion": row["image_expansion"]}
                        if "image_expansion" in row
                        else {}
                    ),
                    "image_ttc_status": row.get("image_ttc_status"),
                    "association": row["association"],
                    "association_reasons": row["reasons"],
                }
                if self.ttc.diagnostic_continuity
                else {}
            ),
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


def empty_fields(reason: str) -> dict:
    """TTC 필드를 모두 null로 채운다. 모드·오류와 상관없이 JSONL 필드 구성을 같게 둔다."""
    return {
        "track_id": None,
        "distance_m": None,
        "speed_status": None,
        "closing_speed_mps": None,
        "diagnostic_closing_speed_mps": None,
        "ttc_s": None,
        "risk": None,
        "ttc_reason": reason,
        "ttc_speed_source": None,
    }
