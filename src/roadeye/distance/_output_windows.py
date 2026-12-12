"""Write and publish a Windows file using the same exclusive handle."""

import ctypes
import msvcrt
import os
import secrets
from collections.abc import Iterable
from ctypes import wintypes
from pathlib import Path

from ._output import _STAGING_PREFIX, _warn_cleanup, _write_and_sync

_GENERIC_WRITE = 0x40000000
_DELETE = 0x00010000
_CREATE_NEW = 1
_FILE_ATTRIBUTE_NORMAL = 0x80
_FILE_RENAME_INFO = 3
_FILE_DISPOSITION_INFO = 4
_INVALID_HANDLE = ctypes.c_void_p(-1).value


def _rename_info(path: Path) -> ctypes.Structure:
    encoded = os.fspath(path).encode("utf-16-le", errors="surrogatepass")

    class FileRenameInfo(ctypes.Structure):
        _fields_ = [
            ("flags", wintypes.DWORD),
            ("root_directory", wintypes.HANDLE),
            ("file_name_length", wintypes.DWORD),
            ("file_name", wintypes.WCHAR * (len(encoded) // 2 + 1)),
        ]

    info = FileRenameInfo(file_name_length=len(encoded))
    ctypes.memmove(
        ctypes.addressof(info) + FileRenameInfo.file_name.offset, encoded, len(encoded)
    )
    return info


def write_output_windows(path: Path, lines: Iterable[str]) -> None:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel.CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    set_info = kernel.SetFileInformationByHandle
    set_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    set_info.restype = wintypes.BOOL
    close_handle = kernel.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    destination = path.absolute()
    staging = destination.parent / f"{_STAGING_PREFIX}{secrets.token_hex(16)}.tmp"
    handle = create_file(
        os.fspath(staging),
        _GENERIC_WRITE | _DELETE,
        0,
        None,
        _CREATE_NEW,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())

    fd = None
    rename_started = False
    published = False
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
        with os.fdopen(
            fd, "w", encoding="utf-8", newline="\n", closefd=False
        ) as output:
            _write_and_sync(output, lines)
            info = _rename_info(destination)
            rename_started = True
            if not set_info(
                handle, _FILE_RENAME_INFO, ctypes.byref(info), ctypes.sizeof(info)
            ):
                rename_started = False
                raise ctypes.WinError(ctypes.get_last_error())
            published = True
    except OSError as error:
        if not published:
            raise
        _warn_cleanup(staging, error)
    finally:
        # If interrupted inside the rename call, leave the result at whichever
        # name the OS kept. Its handle may already name the finished output.
        if not rename_started:
            delete_file = ctypes.c_ubyte(1)
            if not set_info(
                handle, _FILE_DISPOSITION_INFO, ctypes.byref(delete_file), 1
            ):
                _warn_cleanup(staging, ctypes.WinError(ctypes.get_last_error()))
        try:
            if fd is not None:
                os.close(fd)
            elif not close_handle(handle):
                raise ctypes.WinError(ctypes.get_last_error())
        except OSError as error:
            _warn_cleanup(staging, error)
