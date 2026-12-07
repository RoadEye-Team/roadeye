"""AI Hub ZIP/TAR 안의 분할 ZIP을 원본 변경·전체 압축 해제 없이 읽습니다."""

from __future__ import annotations

import bisect
import io
import re
import tarfile
import zipfile
from contextlib import contextmanager
from pathlib import Path


class PartReader(io.RawIOBase):
    """한 비압축 TAR 안에 있는 ZIP 조각들을 연속 seek 가능한 파일로 읽기."""

    def __init__(self, path: Path, parts: list[tuple[int, int]]):
        super().__init__()
        self._fp = path.open("rb")
        self.parts = parts
        self.starts = []
        size = 0
        for offset, length in parts:
            self.starts.append(size)
            size += length
        self.size = size
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        position = (
            offset
            if whence == io.SEEK_SET
            else (
                self.pos + offset
                if whence == io.SEEK_CUR
                else self.size + offset
                if whence == io.SEEK_END
                else None
            )
        )
        if position is None or position < 0:
            raise ValueError("Invalid seek")
        self.pos = position
        return self.pos

    def read(self, size=-1):
        self._checkClosed()
        if self.pos >= self.size or size == 0:
            return b""
        remaining = (
            self.size - self.pos if size < 0 else min(size, self.size - self.pos)
        )
        chunks = []
        while remaining:
            index = bisect.bisect_right(self.starts, self.pos) - 1
            offset, length = self.parts[index]
            within = self.pos - self.starts[index]
            amount = min(remaining, length - within)
            self._fp.seek(offset + within)
            data = self._fp.read(amount)
            if len(data) != amount:
                raise EOFError("Incomplete archive part")
            chunks.append(data)
            self.pos += amount
            remaining -= amount
        return b"".join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self):
        if not self.closed:
            self._fp.close()
        super().close()


@contextmanager
def open_zip(path: str | Path, contains: str | None = None):
    """ZIP 자체 또는 비압축 TAR 안의 단일 ZIP 그룹을 엽니다.

    part0, part1처럼 조각 번호인 경우와 part1073741824처럼
    바이트 오프셋인 경우를 모두 확인합니다. TAR 내 여러 ZIP은
    contains로 정확히 하나를 선택해야 합니다.
    """
    path = Path(path)
    # TAR 안 ZIP의 중앙 디렉터리 때문에 TAR 자체도 is_zipfile=True가 될 수 있습니다.
    if zipfile.is_zipfile(path) and not tarfile.is_tarfile(path):
        with zipfile.ZipFile(path) as archive:
            yield archive
        return
    groups = {}
    # offset_data로 직접 접근하므로 gzip TAR는 의도적으로 지원하지 않습니다.
    with tarfile.open(path, "r:") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            match = re.fullmatch(r"(.*\.zip)\.part(\d+)", member.name)
            if match:
                base, number = match.group(1), int(match.group(2))
            elif member.name.endswith(".zip"):
                base, number = member.name, 0
            else:
                continue
            if contains and contains not in base:
                continue
            groups.setdefault(base, []).append(
                (number, member.offset_data, member.size)
            )
    if len(groups) != 1:
        raise ValueError(f"Expected one ZIP group; found {list(groups)}")
    members = sorted(next(iter(groups.values())))
    numbers = [item[0] for item in members]
    offsets, total = [], 0
    for _, _, length in members:
        offsets.append(total)
        total += length
    if numbers != list(range(len(members))) and numbers != offsets:
        raise ValueError(f"Missing or inconsistent part numbers: {numbers}")
    with (
        PartReader(path, [(offset, length) for _, offset, length in members]) as reader,
        zipfile.ZipFile(reader) as archive,
    ):
        yield archive
