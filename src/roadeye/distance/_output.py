"""Store complete distance responses without replacing an existing result."""

import ctypes
import errno
import os
import secrets
import sys
from collections.abc import Iterable
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TextIO

_DARWIN_RENAME_EXCL = 0x00000004
_LINUX_RENAME_NOREPLACE = 1
_DARWIN_ACL_TYPE_EXTENDED = 0x100
_STAGING_PREFIX = ".roadeye-distance-"
_STAGED_FILE = "result.jsonl"


def _write_and_sync(output: TextIO, lines: Iterable[str]) -> None:
    output.writelines(line + "\n" for line in lines)
    output.flush()
    os.fsync(output.fileno())


def _warn_cleanup(path: Path, error: OSError) -> None:
    with suppress(OSError):
        print(
            f"warning: could not clean temporary output {path}: {error}",
            file=sys.stderr,
        )


def _require_private_staging(fd: int, path: Path) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError(f"output staging directory is not private: {path}")
    if sys.platform != "darwin":
        return

    # macOS extended ACLs can grant additional access beyond the mode bits.
    libc = ctypes.CDLL(None, use_errno=True)
    get_acl = libc.acl_get_fd_np
    get_acl.argtypes = (ctypes.c_int, ctypes.c_int)
    get_acl.restype = ctypes.c_void_p
    acl = get_acl(fd, _DARWIN_ACL_TYPE_EXTENDED)
    if acl:
        libc.acl_free(ctypes.c_void_p(acl))
        raise PermissionError(f"output staging directory inherited an ACL: {path}")
    code = ctypes.get_errno()
    if code not in {errno.ENOENT, errno.ENOTSUP, errno.EOPNOTSUPP}:
        raise OSError(code, os.strerror(code), path)


def _try_exclusive_rename(
    source_fd: int, destination_fd: int, destination: Path
) -> bool:
    if sys.platform not in {"darwin", "linux"}:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = getattr(libc, "renameatx_np", None)
        flags = _DARWIN_RENAME_EXCL
    else:
        rename = getattr(libc, "renameat2", None)
        flags = _LINUX_RENAME_NOREPLACE
    if rename is None:
        return False
    if (
        rename(
            source_fd,
            os.fsencode(_STAGED_FILE),
            destination_fd,
            os.fsencode(destination.name),
            ctypes.c_uint(flags),
        )
        == 0
    ):
        return True
    code = ctypes.get_errno()
    if code in {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}:
        return False
    raise OSError(code, os.strerror(code), destination)


def _publish_output(source_fd: int, destination_fd: int, destination: Path) -> None:
    if _try_exclusive_rename(source_fd, destination_fd, destination):
        return
    try:
        os.link(
            _STAGED_FILE,
            destination.name,
            src_dir_fd=source_fd,
            dst_dir_fd=destination_fd,
        )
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


def _cleanup_staging(
    parent_fd: int, staging_fd: int, staging: Path, created_file: bool
) -> None:
    try:
        if created_file:
            with suppress(FileNotFoundError):
                os.unlink(_STAGED_FILE, dir_fd=staging_fd)
        current = os.stat(staging.name, dir_fd=parent_fd, follow_symlinks=False)
        if not os.path.samestat(current, os.fstat(staging_fd)):
            raise OSError("staging directory moved before cleanup")
        os.rmdir(staging.name, dir_fd=parent_fd)
    except OSError as error:
        _warn_cleanup(staging, error)


def write_output(path: Path, lines: Iterable[str]) -> None:
    if os.name == "nt":
        from ._output_windows import write_output_windows

        write_output_windows(path, lines)
        return

    with ExitStack() as handles:
        parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        handles.callback(os.close, parent_fd)
        staging = path.parent / f"{_STAGING_PREFIX}{secrets.token_hex(16)}"
        os.mkdir(staging.name, mode=0o700, dir_fd=parent_fd)
        staging_fd = os.open(
            staging.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd
        )
        handles.callback(os.close, staging_fd)
        created_file = False
        try:
            _require_private_staging(staging_fd, staging)
            fd = os.open(
                _STAGED_FILE,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o666,
                dir_fd=staging_fd,
            )
            created_file = True
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as output:
                _write_and_sync(output, lines)
            _publish_output(staging_fd, parent_fd, path)
        finally:
            _cleanup_staging(parent_fd, staging_fd, staging, created_file)
