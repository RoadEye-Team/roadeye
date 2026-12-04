"""검증된 체크포인트 복사본을 모델이 사용하는 동안 보관한다."""

import hashlib
import logging
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import mkdtemp

from filelock import FileLock, Timeout


def _snapshot_root() -> Path:
    return Path.home() / ".roadeye" / "snapshots"


def _check_macos_acl(path: Path) -> None:
    # macOS ACL은 POSIX mode와 별도로 디렉터리 변경을 허용할 수 있다.
    listing = subprocess.check_output(
        ["/bin/ls", "-Bdlen", str(path)],
        env={**os.environ, "LC_ALL": "C"},
    )
    read_only = {
        b"list",
        b"search",
        b"readattr",
        b"readextattr",
        b"readsecurity",
        b"read",
        b"execute",
        b"synchronize",
    }
    for line in listing.splitlines()[1:]:
        _, allow, rights = line.partition(b" allow ")
        if allow and not set(rights.split(b",")) <= read_only:
            raise PermissionError(f"unsafe snapshot path ACL: {path}")


def _prepare_snapshot_root(root: Path) -> None:
    if not root.is_absolute() or ".." in root.parts:
        raise PermissionError(f"invalid snapshot root: {root}")
    # 위에서 아래로 확인한 경로에서만 하위 디렉터리를 만들거나 열어 본다.
    for path in (*reversed(root.parents), root):
        if path in (root.parent, root):
            path.mkdir(mode=0o700, exist_ok=True)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise PermissionError(f"snapshot path must be a directory: {path}")
        if os.name == "posix":
            uid = os.geteuid()
            writable = info.st_mode & 0o022
            # sticky 디렉터리에서는 소유자만 자기 항목을 교체할 수 있다.
            sticky_ancestor = path != root and info.st_mode & stat.S_ISVTX
            if (
                info.st_uid not in (0, uid)
                or (writable and not sticky_ancestor)
                or (path == root and (info.st_uid != uid or info.st_mode & 0o077))
            ):
                raise PermissionError(
                    f"unsafe snapshot path owner or permissions: {path}"
                )
            if sys.platform == "darwin":
                _check_macos_acl(path)


def _lock(path: Path) -> FileLock:
    # 소유 프로세스가 종료되면 운영체제가 잠금을 해제한다.
    return FileLock(path, thread_local=False, fallback_to_soft=False)


def _reclaim_unused(root: Path) -> None:
    # 호출자가 등록 잠금을 보유한다. 생성·해제 중인 디렉터리와 경합하지 않는다.
    for directory in root.glob("load-*"):
        try:
            if not stat.S_ISDIR(directory.lstat().st_mode):
                continue
            with _lock(directory / "owner.lock").acquire(timeout=0):
                pass
            shutil.rmtree(directory)
        except Timeout:
            continue
        except FileNotFoundError:
            # 이미 사라진 항목은 다음 항목의 회수에 영향을 주지 않는다.
            continue
        except OSError as error:
            logging.getLogger(__name__).warning(
                "Could not reclaim %s: %s", directory, error
            )


@contextmanager
def _snapshot_path() -> Iterator[Path]:
    root = _snapshot_root()
    _prepare_snapshot_root(root)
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
            try:
                # 소유 잠금을 먼저 놓으면 등록 잠금이 사용 중이어도 다음 로드가 회수할 수 있다.
                owner.release()
                with registry.acquire(timeout=0):
                    if directory.exists():
                        shutil.rmtree(directory)
            except Exception as error:
                # 이 경로는 예외 처리와 weakref finalizer 양쪽에서 실행된다.
                logging.getLogger(__name__).warning(
                    "Could not clean up snapshot %s: %s",
                    directory,
                    error,
                    exc_info=True,
                )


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
