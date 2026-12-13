"""Run ONNX Runtime Core ML in a child so a native crash can fall back to CPU."""

import math
import socket
import subprocess
import sys
from weakref import finalize

import numpy as np

_STARTUP_TIMEOUT = 120
_PREDICTION_TIMEOUT = 30
_FLOAT_SIZE = np.dtype(np.float32).itemsize


class OnnxCoreMLError(RuntimeError):
    pass


def _stop_worker(connection, reader, process):
    reader.close()
    connection.close()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class OnnxCoreMLWorker:
    def __init__(self, weights, output_shapes):
        if sys.platform != "darwin":
            raise OnnxCoreMLError("ONNX Runtime Core ML requires macOS")

        connection, child = socket.socketpair()
        try:
            with child:
                process = subprocess.Popen(
                    [sys.executable, "-B", "-m", __name__, str(child.fileno()), str(weights)],
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                )
        except BaseException:
            connection.close()
            raise

        self._connection = connection
        self._reader = connection.makefile("rb")
        self._process = process
        self._output_shapes = tuple(output_shapes.values())
        self.close = finalize(self, _stop_worker, connection, self._reader, process)
        try:
            connection.settimeout(_STARTUP_TIMEOUT)
            self._read_status()
            connection.settimeout(_PREDICTION_TIMEOUT)
        except BaseException:
            self.close()
            raise

    def _read(self, size):
        data = self._reader.read(size)
        if len(data) != size:
            raise OnnxCoreMLError(
                f"ONNX Runtime Core ML process closed its connection (exit {self._process.poll()})"
            )
        return data

    def _read_status(self):
        status = self._read(1)
        if status == b"\x01":
            raise OnnxCoreMLError(self._reader.readline(4096).decode("utf-8", errors="replace").strip())
        if status != b"\x00":
            raise OnnxCoreMLError("Unexpected response from ONNX Runtime Core ML process")

    def predict(self, image):
        self._connection.sendall(memoryview(image).cast("B"))
        self._read_status()
        return [
            np.frombuffer(self._read(math.prod(shape) * _FLOAT_SIZE), dtype=np.float32).reshape(shape)
            for shape in self._output_shapes
        ]


def _serve(socket_fd, weights):
    from pathlib import Path

    from .detector import INPUT_HEIGHT, INPUT_WIDTH, OUTPUT_SHAPES, _open_onnx_session

    shape = (1, 3, INPUT_HEIGHT, INPUT_WIDTH)
    size = math.prod(shape) * _FLOAT_SIZE
    with socket.socket(fileno=socket_fd) as connection, connection.makefile("rb") as reader:
        try:
            session, input_name = _open_onnx_session(Path(weights), "coreml")
            session.disable_fallback()
            connection.sendall(b"\x00")
            while len(data := reader.read(size)) == size:
                image = np.frombuffer(data, dtype=np.float32).reshape(shape)
                outputs = session.run(list(OUTPUT_SHAPES), {input_name: image})
                buffers = []
                for output, expected_shape in zip(outputs, OUTPUT_SHAPES.values(), strict=True):
                    if output.shape != expected_shape or output.dtype != np.float32:
                        raise ValueError("Unexpected ONNX Runtime Core ML output shape or dtype")
                    buffers.append(output.tobytes())
                connection.sendall(b"\x00")
                for buffer in buffers:
                    connection.sendall(buffer)
        except Exception as error:  # ONNX Runtime raises several native exception types.
            message = f"{type(error).__name__}: {error}".replace("\n", " ")
            try:
                connection.sendall(b"\x01" + message.encode("utf-8")[:4094] + b"\n")
            except OSError:
                pass


if __name__ == "__main__":
    _serve(int(sys.argv[1]), sys.argv[2])
