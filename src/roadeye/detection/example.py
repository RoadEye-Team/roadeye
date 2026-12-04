"""이미지 한 장 또는 로컬 영상 파일을 순서대로 탐지한다."""

import argparse
import json
from pathlib import Path

import cv2

from .config import load_config
from .detector import ObjectDetector


def detect_video(path: Path, detector: ObjectDetector) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"cannot open video: {path}")
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                if frame_index > 0 and frame_index == expected:
                    return
                raise OSError(
                    f"{path}: read stopped at frame {frame_index}, "
                    f"declared frame count {expected:g}; cannot confirm end of video"
                )
            print(
                json.dumps(
                    {"frame_index": frame_index, "detections": detector.detect(frame)}
                )
            )
            frame_index += 1
    finally:
        capture.release()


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
