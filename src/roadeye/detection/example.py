"""이미지 한 장 또는 로컬 영상 파일을 순서대로 탐지한다."""

import argparse
import json
import math
from contextlib import closing
from pathlib import Path

import cv2

from .config import load_config
from .detector import ObjectDetector


def video_frames(path: Path):
    """프레임과 디코더 기준 상대 시각을 순서대로 읽는다."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"cannot open video: {path}")
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_index = 0
        origin_ms = None
        last_ms = None
        while True:
            ok, frame = capture.read()
            if not ok:
                if frame_index > 0 and frame_index == expected:
                    return
                raise OSError(
                    f"{path}: read stopped at frame {frame_index}, "
                    f"declared frame count {expected:g}; cannot confirm end of video"
                )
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
            yield (
                {
                    "video_id": path.name,
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                },
                frame,
            )
            frame_index += 1
    finally:
        capture.release()


def detect_video(path: Path, detector: ObjectDetector) -> None:
    with closing(video_frames(path)) as frames:
        for identity, frame in frames:
            print(json.dumps({**identity, "detections": detector.detect(frame)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/detection.toml"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--video", type=Path)
    args = parser.parse_args()
    detector = ObjectDetector(load_config(args.config))
    if args.video is not None:
        detect_video(args.video, detector)
    else:
        frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f"cannot read image: {args.image}")
        print(json.dumps(detector.detect(frame)))


if __name__ == "__main__":
    main()
