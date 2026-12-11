"""Add Role 1 optical-depth estimates to detection JSONL."""

import argparse
import ctypes
import errno
import json
import os
import shutil
import sys
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp

from .runner import HeightPriorDistance, _finite_number

_DARWIN_RENAME_EXCL = 0x00000004
_LINUX_RENAME_NOREPLACE = 1
_LINUX_AT_FDCWD = -100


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


def _try_exclusive_rename(source: Path, destination: Path) -> bool:
    if sys.platform not in {"darwin", "linux"}:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        arguments = (old, new, ctypes.c_uint(_DARWIN_RENAME_EXCL))
    else:
        rename = getattr(libc, "renameat2", None)
        arguments = (
            _LINUX_AT_FDCWD,
            old,
            _LINUX_AT_FDCWD,
            new,
            ctypes.c_uint(_LINUX_RENAME_NOREPLACE),
        )
    if rename is None:
        return False
    if rename(*arguments) == 0:
        return True
    code = ctypes.get_errno()
    if code in {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
        return False
    raise OSError(code, os.strerror(code), destination)


def _publish_output(source: Path, destination: Path) -> None:
    # Windows rename refuses an existing destination; POSIX rename replaces it.
    if os.name == "nt":
        source.rename(destination)
        return
    if _try_exclusive_rename(source, destination):
        return
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in {
            errno.ENOTSUP,
            errno.EOPNOTSUPP,
            errno.ENOSYS,
            errno.EPERM,
        }:
            raise
        raise OSError(
            error.errno,
            "output volume must support exclusive rename or hard links",
            destination,
        ) from error


def _write_output(path: Path, lines: Iterable[str]) -> None:
    directory = Path(mkdtemp(dir=path.parent, prefix=".roadeye-distance-"))
    try:
        temporary = directory / "result.jsonl"
        with temporary.open("x", encoding="utf-8", newline="\n") as output:
            for line in lines:
                output.write(line + "\n")
            output.flush()
            os.fsync(output.fileno())
        _publish_output(temporary, path)
    finally:
        try:
            shutil.rmtree(directory)
        except OSError as error:
            with suppress(OSError):
                print(
                    f"warning: could not remove {directory}: {error}", file=sys.stderr
                )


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
