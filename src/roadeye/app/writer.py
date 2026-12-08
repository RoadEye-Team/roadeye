"""프레임별 JSONL, 결과 영상·이미지, 실행 기록(run.json)을 저장한다."""

import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8", newline="\n")

    def write(self, record: dict) -> None:
        # NaN·Infinity는 JSON 규격이 아니므로 거부한다.
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False))
        self._file.write("\n")

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class VideoOverlayWriter:
    """첫 프레임 크기로 MP4를 연다. 재생 fps는 원본 fps(없으면 15)를 쓴다."""

    def __init__(self, path: Path, fps: float | None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fps = fps or 15.0
        self._writer = None

    def write(self, frame: NDArray[np.uint8]) -> None:
        if self._writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self.path), fourcc, self.fps, (width, height)
            )
            if not self._writer.isOpened():
                raise OSError(f"cannot open video writer: {self.path}")
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def write_image(path: Path, frame: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"cannot write image: {path}")


def environment() -> dict:
    versions = {}
    for name in ("opencv-python", "ultralytics", "torch", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "packages": versions,
    }


def write_run(path: Path, run: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
