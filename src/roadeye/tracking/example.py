"""Track one video segment from live detections or the detector's saved JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from contextlib import closing, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roadeye.detection.example import FrameDetector

from . import FrameContext, SegmentTracker, TrackedFrame


def video_records(path: Path, detector: FrameDetector) -> Iterator[dict]:
    from roadeye.detection.example import video_frames

    with closing(video_frames(path)) as frames:
        for context, frame_bgr in frames:
            yield {**context, "detections": detector.detect(frame_bgr)}


def track_records(
    records: Iterable[dict], run_id: str, segment_id: int = 0
) -> Iterator[TrackedFrame]:
    """Consume one ordered segment, retaining empty frames and original box order."""
    tracker = None
    for row in records:
        context = FrameContext(
            run_id, row["video_id"], segment_id, row["frame_index"], row["timestamp_ms"]
        )
        if tracker is None:
            tracker = SegmentTracker(*context.scope)
        yield tracker.update(context, row["detections"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--jsonl", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/detection-candidate-night-v2.json")
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda:0"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--segment-id", type=int, default=0)
    args = parser.parse_args()

    output = sys.stdout

    def emit(records):
        for frame in track_records(records, args.run_id, args.segment_id):
            print(
                json.dumps(asdict(frame), ensure_ascii=False, allow_nan=False),
                file=output,
            )

    if args.jsonl is not None:
        with args.jsonl.open(encoding="utf-8") as stream:
            emit(map(json.loads, stream))
    else:
        with redirect_stdout(sys.stderr):
            from roadeye.detection.candidate import load_detector

            detector = load_detector(args.config, device=args.device)
            with closing(video_records(args.video, detector)) as records:
                emit(records)


if __name__ == "__main__":
    main()
