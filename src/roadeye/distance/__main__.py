"""Add Role 1 optical-depth estimates to detection JSONL."""

import argparse
import json
import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from .runner import HeightPriorDistance, _finite_number


def _estimate_lines(path: Path, source: HeightPriorDistance) -> list[str]:
    lines = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                frame = json.loads(line)
                if not isinstance(frame, dict):
                    raise TypeError("expected a frame object")
                video_id = frame.get("video_id")
                frame_index = frame.get("frame_index")
                timestamp = frame.get("timestamp_ms")
                detections = frame.get("detections")
                if not isinstance(video_id, str) or not video_id.strip():
                    raise ValueError("video_id must be non-empty")
                if type(frame_index) is not int or frame_index < 0:
                    raise ValueError("frame_index must be a nonnegative integer")
                if timestamp is not None and (
                    not _finite_number(timestamp) or timestamp < 0
                ):
                    raise ValueError("timestamp_ms must be nonnegative or null")
                if not isinstance(detections, list) or not all(
                    isinstance(detection, dict) for detection in detections
                ):
                    raise ValueError("detections must be an array of objects")
                key = (video_id, frame_index)
                if key in seen:
                    raise ValueError("repeated video_id and frame_index")
                seen.add(key)
                result = source.estimate_frame(
                    video_id=video_id,
                    frame_index=frame_index,
                    timestamp_ms=timestamp,
                    detections=detections,
                )
                lines.append(json.dumps(result, ensure_ascii=False, allow_nan=False))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not lines:
        raise ValueError(f"{path}: expected at least one frame")
    return lines


def _write_output(path: Path, lines: Iterable[str]) -> None:
    with TemporaryDirectory(dir=path.parent, prefix=".roadeye-distance-") as directory:
        temporary = Path(directory) / "result.jsonl"
        with temporary.open("x", encoding="utf-8", newline="\n") as output:
            for line in lines:
                output.write(line + "\n")
            output.flush()
            os.fsync(output.fileno())
        # Windows rename refuses an existing destination; POSIX rename replaces it.
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Camera profile TOML"
    )
    parser.add_argument(
        "--detections", type=Path, required=True, help="Detection JSONL"
    )
    parser.add_argument("--out", type=Path, required=True, help="New distance JSONL")
    args = parser.parse_args()
    try:
        source = HeightPriorDistance.from_config(args.config)
        lines = _estimate_lines(args.detections, source)
        _write_output(args.out, lines)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
