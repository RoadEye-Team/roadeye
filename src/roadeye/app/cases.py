"""통합 영상에서 문제 사례를 모아 캡처와 목록(cases.jsonl)으로 남긴다.

4차 회의 진행 순서 2단계("통합 영상에서 문제 사례 수집")의 4번 담당 기능이다.
프레임 기록(record)과 그 프레임을 그린 화면(canvas)만 보고 판단하므로 탐지·경로·
추적 모듈과 독립적이다.

| 종류 | 기준 | 캡처 |
| --- | --- | --- |
| `path_unavailable` | 경로 상태가 ok가 아닌 연속 구간 | 구간 첫 프레임 |
| `detector_error` | 탐지 예외로 `detector_status: error`인 연속 구간 | 구간 첫 프레임 |
| `detection_gap` | 추적 ID가 한 프레임 이상 사라졌다가 같은 ID로 다시 나타남. 구간은 마지막으로 보인 프레임~다시 보인 프레임 | 다시 나타난 프레임. 경로 밖 객체는 목록에만 남김 |
| `risk_warning` | 위험도 표시(주의·위험)가 켜진 연속 구간 | 구간 첫 프레임 |

`risk_warning`은 위험도 모듈이 연결되면 동작한다. 지금은 위험도가 항상 null이라 생기지
않는다. 같은 종류의 캡처는 `max_captures` 장까지만 저장하고 목록에는 모두 남긴다.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .writer import JsonlWriter, write_image

RISK_DISPLAYS = ("caution", "danger")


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
    닫고 `cases.jsonl`을 쓴 뒤 종류별 개수를 반환한다.
    """

    def __init__(self, out_dir: Path, video_id: str, *, max_captures: int = 30):
        if max_captures < 0:
            raise ValueError("max_captures must be non-negative")
        self.out_dir = out_dir
        self.video_id = video_id
        self.max_captures = max_captures
        self._cases: list[_Segment] = []
        self._open: dict[str, _Segment] = {}
        self._captured: Counter[str] = Counter()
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
        risky = [d for d in record["detections"] if d.get("display") in RISK_DISPLAYS]
        self._segment("risk_warning", bool(risky), record, canvas, self._risk_detail)
        self._gaps(record, canvas)

    def close(self) -> dict[str, int]:
        for kind in list(self._open):
            self._close(kind)
        self._cases.sort(key=lambda c: (c.start["frame_index"], c.kind))
        with JsonlWriter(self.out_dir / "cases.jsonl") as jsonl:
            for case in self._cases:
                jsonl.write(
                    {
                        "kind": case.kind,
                        "video_id": self.video_id,
                        "start_frame": case.start["frame_index"],
                        "start_ms": case.start["timestamp_ms"],
                        "end_frame": case.end["frame_index"],
                        "end_ms": case.end["timestamp_ms"],
                        "frames": case.end["frame_index"]
                        - case.start["frame_index"]
                        + 1,
                        "capture": case.capture,
                        "detail": case.detail,
                    }
                )
        return dict(Counter(case.kind for case in self._cases))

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
            self._close(kind)

    def _close(self, kind: str) -> None:
        self._cases.append(self._open.pop(kind))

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
                    self._cases.append(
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

    def _capture(self, kind: str, record: dict, canvas) -> str | None:
        if self._captured[kind] >= self.max_captures:
            return None
        self._captured[kind] += 1
        name = f"cases/{kind}_{record['frame_index']:06d}.jpg"
        write_image(self.out_dir / name, canvas)
        return name

    @staticmethod
    def _path_detail(record: dict) -> dict:
        return {"reason": (record.get("path") or {}).get("reason")}

    @staticmethod
    def _risk_detail(record: dict) -> dict:
        return {
            "track_ids": [
                d.get("track_id")
                for d in record["detections"]
                if d.get("display") in RISK_DISPLAYS
            ]
        }
