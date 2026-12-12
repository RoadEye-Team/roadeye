"""이미지·영상·폴더·카메라 입력을 BGR 프레임과 프레임 식별 정보로 읽는다.

식별 정보는 contract.md의 통합 프레임 규격을 따른다.
- `video_id`: 입력 파일명(확장자 포함) 또는 `camera:<장치번호>`
- `frame_index`: 첫 프레임이 0
- `timestamp_ms`: 영상은 OpenCV `CAP_PROP_POS_MSEC`에서 첫 프레임 값을 뺀 값.
  얻지 못했거나 지금까지 기록한 가장 늦은 시각보다 진행하지 않으면 None. 이미지는 None.
  카메라는 첫 수신 기준의 단조 시계 상대 시각을 쓴다.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns
from typing import Literal, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv"})
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
TIME_SOURCE = "opencv CAP_PROP_POS_MSEC, origin = first decoded frame"
CAMERA_FPS = 15
CAMERA_TIME_SOURCE = "monotonic clock at frame receipt, origin = first camera frame"

EndReason = Literal["end_of_stream", "end_unverified", "read_stopped", "open_failed"]


class FrameIdentity(TypedDict):
    video_id: str
    frame_index: int
    timestamp_ms: float | None


@dataclass
class SourceStats:
    """한 입력을 다 읽은 뒤 실행 기록에 남길 정보."""

    kind: Literal["video", "image"]
    path: str
    frames_read: int = 0
    declared_frames: int | None = None
    fps: float | None = None
    null_timestamps: int = 0
    end_reason: EndReason | None = None
    error: str | None = None
    extra: dict = field(default_factory=dict)


def list_inputs(path: Path) -> list[Path]:
    """파일은 그대로, 폴더는 바로 아래의 영상·이미지 파일을 이름순으로 돌려준다."""
    if path.is_file():
        if path.suffix.lower() not in VIDEO_SUFFIXES | IMAGE_SUFFIXES:
            raise ValueError(f"unsupported input type: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"input not found: {path}")
    files = sorted(
        p
        for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES | IMAGE_SUFFIXES
    )
    if not files:
        raise ValueError(f"no video or image files in {path}")
    return files


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def read_image(
    path: Path, stats: SourceStats
) -> Iterator[tuple[FrameIdentity, NDArray[np.uint8]]]:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        stats.end_reason = "open_failed"
        stats.error = f"cannot read image: {path}"
        return
    stats.frames_read = 1
    stats.null_timestamps = 1
    stats.end_reason = "end_of_stream"
    yield FrameIdentity(video_id=path.name, frame_index=0, timestamp_ms=None), frame


def read_video(
    path: Path, stats: SourceStats, capture_factory=cv2.VideoCapture
) -> Iterator[tuple[FrameIdentity, NDArray[np.uint8]]]:
    """영상 프레임을 순서대로 읽는다. 열기·읽기 실패는 예외 대신 stats에 남긴다."""
    capture = capture_factory(str(path))
    try:
        if not capture.isOpened():
            stats.end_reason = "open_failed"
            stats.error = f"cannot open video: {path}"
            return
        declared = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        stats.declared_frames = int(declared) if declared and declared > 0 else None
        fps = capture.get(cv2.CAP_PROP_FPS)
        stats.fps = float(fps) if fps and math.isfinite(fps) and fps > 0 else None
        origin_ms = None
        last_ms = None
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                stats.end_reason = _end_reason(frame_index, stats.declared_frames)
                if stats.end_reason == "read_stopped":
                    stats.error = (
                        f"read stopped at frame {frame_index}, "
                        f"declared {stats.declared_frames}"
                    )
                return
            decoder_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if frame_index == 0 and math.isfinite(decoder_ms) and decoder_ms >= 0:
                origin_ms = decoder_ms
            timestamp_ms = None
            if (
                origin_ms is not None
                and math.isfinite(decoder_ms)
                and (last_ms is None or decoder_ms > last_ms)
            ):
                timestamp_ms = decoder_ms - origin_ms
                last_ms = decoder_ms
            if timestamp_ms is None:
                stats.null_timestamps += 1
            stats.frames_read = frame_index + 1
            yield (
                FrameIdentity(
                    video_id=path.name,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                ),
                frame,
            )
            frame_index += 1
    finally:
        capture.release()


def read_camera(index: int) -> Iterator[tuple[FrameIdentity, NDArray[np.uint8]]]:
    """AVFoundation 라이브 입력에서 필요한 시점에 새 프레임을 읽는다."""
    capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    try:
        if not capture.isOpened():
            raise OSError(
                f"cannot open camera {index} via AVFoundation; "
                "check the device index, connection and macOS camera permission"
            )
        origin_ns = None
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise OSError(f"camera {index} stopped delivering frames")
            now_ns = monotonic_ns()
            if origin_ns is None:
                origin_ns = now_ns
            yield (
                FrameIdentity(
                    video_id=f"camera:{index}",
                    frame_index=frame_index,
                    timestamp_ms=(now_ns - origin_ns) / 1_000_000,
                ),
                frame,
            )
            frame_index += 1
    finally:
        capture.release()


def _end_reason(frames_read: int, declared: int | None) -> EndReason:
    # CAP_PROP_FRAME_COUNT는 컨테이너 정보로 추정한 값이라 실제와 다를 수 있다.
    if declared is None:
        return "end_unverified"
    if frames_read >= declared:
        return "end_of_stream"
    return "read_stopped"
