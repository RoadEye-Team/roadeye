"""프레임 단위 탐지 목록에 ByteTrack으로 추적 ID를 붙인다.

탐지기는 프레임마다 독립 결과를 돌려주므로 같은 객체의 ID는 통합에서 만든다.
위험도 계산은 같은 객체의 연속 관측이 필요하다. Ultralytics에 들어 있는
BYTETracker를 써서 의존성을 늘리지 않는다.
"""

from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

# Ultralytics cfg/trackers/bytetrack.yaml 기본값. 배포 탐지 conf는 0.15라서
# 0.15~0.25 박스는 기존 추적을 잇는 데만 쓰이고 새 ID를 만들지 않는다(track_id=None).
BYTETRACK_DEFAULTS = {
    "tracker_type": "bytetrack",
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "match_thresh": 0.8,
    "fuse_score": True,
}


class _Boxes:
    """BYTETracker.update가 읽는 속성(conf, cls, xyxy, xywh)만 가진 탐지 묶음."""

    def __init__(self, detections: list[dict]):
        rows = [d["bbox_xyxy"] for d in detections]
        self.xyxy = np.asarray(rows, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray([d["confidence"] for d in detections], dtype=np.float32)
        self.cls = np.asarray([d["class_id"] for d in detections], dtype=np.float32)
        xywh = self.xyxy.copy()
        xywh[:, 2:] -= xywh[:, :2]
        xywh[:, :2] += xywh[:, 2:] / 2
        self.xywh = xywh

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        picked = _Boxes([])
        picked.xyxy = self.xyxy[index]
        picked.conf = self.conf[index]
        picked.cls = self.cls[index]
        picked.xywh = self.xywh[index]
        return picked


class ObjectTracker:
    """영상 하나에 하나씩 만든다. 다른 영상에서 ID와 이력을 이어 쓰지 않는다.

    `track_buffer`(놓친 객체를 유지하는 프레임 수)는 fps에 맞춰 `lost_seconds`초로
    정한다. 고정 30프레임이면 15fps 블랙박스에서는 2초가 되어 ID가 엉뚱하게 이어진다.
    """

    def __init__(
        self, frame_rate: float = 30.0, lost_seconds: float = 1.0, **overrides
    ):
        settings = {
            **BYTETRACK_DEFAULTS,
            "track_buffer": max(1, round(frame_rate * lost_seconds)),
            **overrides,
        }
        self._args = SimpleNamespace(**settings)
        self._tracker = BYTETracker(self._args)

    @property
    def track_buffer(self) -> int:
        return self._args.track_buffer

    def assign(self, detections: list[dict]) -> list[int | None]:
        """탐지 순서대로 추적 ID를 돌려준다. 추적에 연결되지 않은 탐지는 None."""
        ids: list[int | None] = [None] * len(detections)
        tracks = self._tracker.update(_Boxes(detections))
        # 각 행: x1, y1, x2, y2, track_id, score, cls, 입력 탐지 인덱스
        for row in np.asarray(tracks).reshape(-1, 8):
            index = int(row[7])
            if 0 <= index < len(ids):
                ids[index] = int(row[4])
        return ids
