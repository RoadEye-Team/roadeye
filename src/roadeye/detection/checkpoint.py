"""검증된 체크포인트 복사본을 모델이 사용하는 동안 보관한다."""

import hashlib
import os
import shutil
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import mkdtemp

from filelock import FileLock, Timeout


def _snapshot_root() -> Path:
    return Path.home() / ".roadeye" / "snapshots"


def _lock(path: Path) -> FileLock:
    # 소유 프로세스가 종료되면 운영체제가 잠금을 해제한다.
    return FileLock(path, thread_local=False, fallback_to_soft=False)


def _reclaim_unused(root: Path) -> None:
    # 호출자가 등록 잠금을 보유한다. 생성·해제 중인 디렉터리와 경합하지 않는다.
    for directory in root.glob("load-*"):
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            with _lock(directory / "owner.lock").acquire(timeout=0):
                pass
        except Timeout:
            continue
        shutil.rmtree(directory)


@contextmanager
def _snapshot_path() -> Iterator[Path]:
    root = _snapshot_root()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    creator_pid = os.getpid()
    registry = _lock(root / "registry.lock")
    with registry:
        _reclaim_unused(root)
        directory = Path(mkdtemp(prefix="load-", dir=root))
        owner = _lock(directory / "owner.lock")
        owner.acquire()
    try:
        yield directory / "checkpoint.pt"
    finally:
        if os.getpid() == creator_pid:
            with registry:
                owner.release()
                shutil.rmtree(directory)


@contextmanager
def verified_checkpoint(path: Path, expected: str) -> Iterator[Path]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with ExitStack() as lifetime:
        with path.open("rb") as source:
            # 첫 번째 검사에서 실제로 해시한 바이트 수가 복사 예산이다.
            digest = hashlib.sha256()
            size = 0
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {path.name}")

            snapshot = lifetime.enter_context(_snapshot_path())
            source.seek(0)
            digest = hashlib.sha256()
            remaining = size
            with snapshot.open("xb") as target:
                while remaining:
                    chunk = source.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise ValueError(f"checkpoint truncated: {path.name}")
                    digest.update(chunk)
                    target.write(chunk)
                    remaining -= len(chunk)
                if source.read(1) or digest.hexdigest() != expected:
                    raise ValueError(f"checkpoint changed during copy: {path.name}")
        yield snapshot
