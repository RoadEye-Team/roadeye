"""통합 영상에서 문제 사례를 모아 캡처와 목록(cases.jsonl)으로 남긴다.

4차 회의 진행 순서 2단계("통합 영상에서 문제 사례 수집")의 4번 담당 기능이다.
프레임 기록(record)과 그 프레임을 그린 화면(canvas)만 보고 판단하므로 탐지·경로·
추적 모듈과 독립적이다.

| 종류 | 기준 | 캡처 |
| --- | --- | --- |
| `path_unavailable` | 경로 상태가 ok가 아닌 연속 구간 | 구간 첫 프레임 |
| `detector_error` | 탐지 예외로 `detector_status: error`인 연속 구간 | 구간 첫 프레임 |
| `tracking_error` | 2번 추적 처리 예외로 `tracking_status: error`인 연속 구간. 이 구간의 ID 누락은 탐지 끊김과 구분해 본다 | 구간 첫 프레임 |
| `detection_gap` | 추적 ID가 한 프레임 이상 사라졌다가 같은 ID로 다시 나타남. 구간은 마지막으로 보인 프레임~다시 보인 프레임 | 다시 나타난 프레임. 경로 밖 객체는 목록에만 남김 |
| `risk_warning` | 위험도 표시(주의·위험)가 켜진 연속 구간 | 구간 첫 프레임 |

`risk_warning`의 `detail`에는 구간 첫 프레임의 등급·TTC·속도 출처(`warning`/`diagnostic`)를 남긴다. 같은 종류의 캡처는 `max_captures` 장까지만 저장하고 목록에는 모두 남긴다.

사례는 끝나는 즉시 `cases.jsonl`에 한 줄씩 쓰므로 목록은 사례가 끝난 순서다. 긴 영상에서도
메모리에는 열린 구간과 최근 추적 ID만 남는다. 이 기능은 부가 기록이라 캡처나 목록 쓰기가
실패해도 경고만 남기고 결과 영상·프레임 JSONL 처리는 계속한다.
"""

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .writer import JsonlWriter, write_image

log = logging.getLogger(__name__)
RISK_DISPLAYS = ("caution", "danger")
# 이 프레임 수보다 오래 보이지 않은 추적 ID는 잊는다. 추적기는 놓친 객체를 약 1초만
# 유지하므로 그 뒤 같은 ID가 다시 나오지 않는다. 넉넉하게 잡아 메모리만 제한한다.
STALE_TRACK_FRAMES = 300


@dataclass
class _Segment:
    kind: str
    start: dict
    end: dict
    capture: str | None
    detail: dict = field(default_factory=dict)


def _stamp(record: dict) -> dict:
    return {
        "frame_index": record["frame_index"],
        "timestamp_ms": record["timestamp_ms"],
    }


class CaseCollector:
    """한 입력(영상 또는 이미지)의 문제 사례를 모은다.

    `observe`를 프레임 순서대로 부르고 마지막에 `close`를 부른다. `close`는 열린 구간을
    닫아 기록하고 종류별 개수를 반환한다.
    """

    def __init__(self, out_dir: Path, video_id: str, *, max_captures: int = 30):
        if max_captures < 0:
            raise ValueError("max_captures must be non-negative")
        self.out_dir = out_dir
        self.video_id = video_id
        self.max_captures = max_captures
        self._jsonl: JsonlWriter | None = None
        try:
            self._jsonl = JsonlWriter(out_dir / "cases.jsonl")
        except OSError as error:
            log.warning("%s: cannot open case list: %s", video_id, error)
        self._counts: Counter[str] = Counter()
        self._open: dict[str, _Segment] = {}
        self._captured: Counter[str] = Counter()
        # (종류, 프레임 번호) → 저장한 캡처. 같은 프레임을 두 번 저장·계산하지 않는다.
        self._captures: dict[tuple[str, int], str] = {}
        # track_id → 마지막으로 보인 프레임 기록
        self._last_seen: dict[int, dict] = {}

    def observe(self, record: dict, canvas: NDArray[np.uint8]) -> None:
        path_ok = (record.get("path") or {}).get("status") == "ok"
        self._segment(
            "path_unavailable", not path_ok, record, canvas, self._path_detail
        )
        self._segment(
            "detector_error",
            record.get("detector_status") == "error",
            record,
            canvas,
            lambda r: {},
        )
        self._segment(
            "tracking_error",
            record.get("tracking_status") == "error",
            record,
            canvas,
            lambda r: {"error": r.get("tracking_error")},
        )
        risky = [d for d in record["detections"] if d.get("display") in RISK_DISPLAYS]
        self._segment("risk_warning", bool(risky), record, canvas, self._risk_detail)
        self._gaps(record, canvas)
        self._forget_stale_tracks(record["frame_index"])

    def close(self) -> dict[str, int]:
        for kind in list(self._open):
            self._emit(self._open.pop(kind))
        if self._jsonl is not None:
            try:
                self._jsonl.close()
            except OSError as error:
                log.warning("%s: cannot close case list: %s", self.video_id, error)
            self._jsonl = None
        return dict(self._counts)

    def _emit(self, case: _Segment) -> None:
        self._counts[case.kind] += 1
        if self._jsonl is None:
            return
        try:
            self._jsonl.write(
                {
                    "kind": case.kind,
                    "video_id": self.video_id,
                    "start_frame": case.start["frame_index"],
                    "start_ms": case.start["timestamp_ms"],
                    "end_frame": case.end["frame_index"],
                    "end_ms": case.end["timestamp_ms"],
                    "frames": case.end["frame_index"] - case.start["frame_index"] + 1,
                    "capture": case.capture,
                    "detail": case.detail,
                }
            )
        except OSError as error:
            # 목록 쓰기가 실패하면 이후 줄은 쓰지 않고 개수만 센다.
            log.warning("%s: cannot write case list: %s", self.video_id, error)
            self._jsonl = None

    def _segment(self, kind, active, record, canvas, detail) -> None:
        if active:
            if kind in self._open:
                self._open[kind].end = _stamp(record)
            else:
                self._open[kind] = _Segment(
                    kind,
                    _stamp(record),
                    _stamp(record),
                    self._capture(kind, record, canvas),
                    detail(record),
                )
        elif kind in self._open:
            self._emit(self._open.pop(kind))

    def _gaps(self, record: dict, canvas: NDArray[np.uint8]) -> None:
        for obj in record["detections"]:
            track_id = obj.get("track_id")
            if track_id is None:
                continue
            last = self._last_seen.get(track_id)
            if last is not None:
                missing = record["frame_index"] - last["frame_index"] - 1
                if missing > 0:
                    # 경로 밖 객체(맞은편·옆 차로의 먼 차 등)의 깜빡임은 목록에만
                    # 남기고, 경고와 관련된 경로 안·경로 불명 객체만 캡처한다.
                    relevant = obj.get("in_path") is not False
                    capture = (
                        self._capture("detection_gap", record, canvas)
                        if relevant
                        else None
                    )
                    # 구간은 마지막으로 보인 프레임부터 다시 보인 프레임까지
                    self._emit(
                        _Segment(
                            "detection_gap",
                            last,
                            _stamp(record),
                            capture,
                            {
                                "track_id": track_id,
                                "class_name": obj["class_name"],
                                "missing_frames": missing,
                                "in_path": obj.get("in_path"),
                            },
                        )
                    )
            self._last_seen[track_id] = _stamp(record)

    def _forget_stale_tracks(self, frame_index: int) -> None:
        if frame_index % STALE_TRACK_FRAMES:
            return
        oldest = frame_index - STALE_TRACK_FRAMES
        self._last_seen = {
            track_id: seen
            for track_id, seen in self._last_seen.items()
            if seen["frame_index"] >= oldest
        }

    def _capture(self, kind: str, record: dict, canvas) -> str | None:
        key = (kind, record["frame_index"])
        if key in self._captures:
            return self._captures[key]
        if self._captured[kind] >= self.max_captures:
            return None
        name = f"cases/{kind}_{record['frame_index']:06d}.jpg"
        try:
            write_image(self.out_dir / name, canvas)
        except OSError as error:
            log.warning(
                "%s: cannot write case capture %s: %s", self.video_id, name, error
            )
            return None
        self._captured[kind] += 1
        self._captures[key] = name
        return name

    @staticmethod
    def _path_detail(record: dict) -> dict:
        path = record.get("path") or {}
        # fallback: 이 구간을 기본 사다리꼴로 대신 판정했는지
        return {
            "reason": path.get("reason"),
            "fallback": bool(path.get("fallback_polygon")),
        }

    @staticmethod
    def _risk_detail(record: dict) -> dict:
        # 구간 첫 프레임의 경고 근거. speed_source가 diagnostic이면 진단용 속도로 계산한
        # 추정값이라 경고용(warning) 속도와 구분해 평가한다.
        risky = [d for d in record["detections"] if d.get("display") in RISK_DISPLAYS]
        return {
            "track_ids": [d.get("track_id") for d in risky],
            "risks": [d.get("risk") for d in risky],
            "ttc_s": [d.get("ttc_s") for d in risky],
            "speed_sources": [d.get("ttc_speed_source") for d in risky],
        }
