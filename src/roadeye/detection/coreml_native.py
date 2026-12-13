"""Native FP32 Core ML inference and its optional, process-isolated backend."""

import ctypes
import hashlib
import math
import mmap
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from weakref import finalize

import numpy as np

RECALL_HEIGHTS = (736, 768, 992, 1024)


def read_regular_asset(path, limit):
    def open_asset(name, flags):
        # On macOS a special file can block during open, before fstat runs.
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=open_asset) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected a regular Core ML asset: {path}")
        if info.st_size > limit:
            raise ValueError(f"Core ML asset exceeds {limit} bytes: {path}")
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError(f"Core ML asset changed size during verification: {path}")
        return data


class CoreMLModel:
    def __init__(self, bridge, path, shape, compute_units):
        self.bridge = bridge
        self.shape = shape
        error = ctypes.create_string_buffer(1024)
        self.handle = bridge.roadeye_open(bytes(path), compute_units, error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode())
        self._release = finalize(self, bridge.roadeye_close, self.handle)

    def predict(self, array):
        output = np.empty(self.shape, dtype=np.float32)
        error = ctypes.create_string_buffer(1024)
        ok = self.bridge.roadeye_predict(
            self.handle,
            array.ctypes.data,
            array.size,
            output.ctypes.data,
            output.size,
            error,
            len(error),
        )
        if not ok:
            raise RuntimeError(error.value.decode())
        return output

    def close(self):
        self._release()


def load_bridge(path):
    # Load the exact verified bytes into dyld even if the installation is replaced.
    binary = read_regular_asset(path, 1024 * 1024)
    if (
        hashlib.sha256(binary).hexdigest()
        != "8df628a9d66cd1e263c646d1597b25c2e91f9cc323acf7bc1bf01416c9094a66"
    ):
        raise ValueError("Core ML bridge checksum mismatch")
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "coreml_bridge.dylib"
        snapshot.write_bytes(binary)
        lib = ctypes.CDLL(str(snapshot))
    lib.roadeye_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.roadeye_open.restype = ctypes.c_void_p
    lib.roadeye_predict.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.roadeye_predict.restype = ctypes.c_int
    lib.roadeye_close.argtypes = [ctypes.c_void_p]
    lib.roadeye_close.restype = None
    return lib


# The 1280 auxiliary and night verifier models share this worker protocol.
# A Python thread cannot safely interrupt a native prediction in progress.
AUX_PREDICT_TIMEOUT = 1.0


def _stop_worker(process, channel, shared):
    if process.poll() is None:
        process.kill()
    process.wait(timeout=1)
    channel.close()
    shared.close()


class IsolatedCoreMLModel:
    def __init__(self, bridge_path, package, input_shape, output_shape, units):
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.input_bytes = math.prod(self.input_shape) * 4
        size = self.input_bytes + math.prod(output_shape) * 4
        parent, child = socket.socketpair()
        try:
            with child, TemporaryFile() as store:
                store.truncate(size)
                shared = mmap.mmap(store.fileno(), size)
                try:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-I",
                            __file__,
                            str(bridge_path),
                            str(package),
                            ",".join(map(str, input_shape)),
                            ",".join(map(str, output_shape)),
                            str(units),
                            str(child.fileno()),
                            str(store.fileno()),
                        ],
                        pass_fds=(child.fileno(), store.fileno()),
                    )
                except BaseException:
                    shared.close()
                    raise
        except BaseException:
            parent.close()
            raise
        self._release = finalize(self, _stop_worker, process, parent, shared)
        self.process = process
        self.closed = False
        self.channel = parent
        self.shared = shared
        try:
            parent.settimeout(90)
            parent.sendall(b"S")  # Ownership and the startup deadline are now in place.
            if parent.recv(1) != b"R":
                raise RuntimeError("Core ML auxiliary model failed to initialize")
            parent.settimeout(AUX_PREDICT_TIMEOUT)
        except BaseException:
            self.close()
            raise

    def predict(self, array):
        if self.closed:
            raise RuntimeError("Core ML auxiliary worker is unavailable")
        if array.shape != self.input_shape or array.dtype != np.float32:
            raise ValueError("Unexpected auxiliary input")
        np.ndarray(self.input_shape, np.float32, buffer=self.shared)[:] = array
        try:
            self.channel.sendall(b"P")
            status = self.channel.recv(1)
            if status == b"E":
                raise ValueError("Auxiliary Core ML prediction failed")
            if status != b"R":
                raise ConnectionError("Auxiliary Core ML worker exited")
        except (OSError, KeyboardInterrupt):
            # Discard this channel: a late result must never serve the next frame.
            self.close()
            raise
        return np.ndarray(
            self.output_shape, np.float32, buffer=self.shared, offset=self.input_bytes
        ).copy()

    @property
    def cleanup_pending(self) -> bool:
        """A closed worker can still own resources after an interrupted wait."""
        return self._release.alive

    def close(self):
        self.closed = True
        if self.cleanup_pending:
            # Keep the GC fallback armed until every handle is actually released.
            # An interrupt or wait timeout can then be retried by close or by GC.
            _stop_worker(self.process, self.channel, self.shared)
            self._release.detach()


def _serve(bridge_path, package, inputs, shape, units, channel_fd, store_fd):
    input_shape = tuple(map(int, inputs.split(",")))
    output_shape = tuple(map(int, shape.split(",")))
    with (
        socket.socket(fileno=int(channel_fd)) as channel,
        mmap.mmap(int(store_fd), 0) as shared,
    ):
        os.close(int(store_fd))
        # If construction was interrupted before ownership transferred, the peer
        # closes without releasing this gate. Never enter native startup then.
        if channel.recv(1) != b"S":
            return
        model = CoreMLModel(
            load_bridge(Path(bridge_path)), Path(package), output_shape, int(units)
        )
        try:
            # Core ML may specialize on its first input; use the startup deadline.
            model.predict(np.zeros(input_shape, dtype=np.float32))
            channel.sendall(b"R")
            while channel.recv(1) == b"P":
                try:
                    prediction = model.predict(
                        np.ndarray(input_shape, np.float32, buffer=shared)
                    )
                except RuntimeError:
                    channel.sendall(b"E")
                    continue
                np.ndarray(
                    output_shape,
                    np.float32,
                    buffer=shared,
                    offset=math.prod(input_shape) * 4,
                )[:] = prediction
                channel.sendall(b"R")
        finally:
            model.close()


if __name__ == "__main__":
    _serve(*sys.argv[1:])
