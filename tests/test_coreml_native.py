import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from roadeye.detection.coreml_native import IsolatedCoreMLModel, read_regular_asset


class AuxiliaryModelTest(unittest.TestCase):
    def test_asset_size_checked_before_read(self):
        with tempfile.TemporaryDirectory() as d:
            asset = Path(d) / "Manifest.json"
            asset.write_bytes(b"1234")
            self.assertEqual(read_regular_asset(asset, 4), b"1234")
            with self.assertRaisesRegex(ValueError, "exceeds 3 bytes"):
                read_regular_asset(asset, 3)

    def test_worker_exits_before_opening_model_if_parent_abandons_startup(self):
        from roadeye.detection import coreml_native

        parent, child = socket.socketpair()
        with parent, child, tempfile.TemporaryFile() as store:
            store.truncate(4)
            with subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    coreml_native.__file__,
                    "absent-bridge",
                    "absent-model",
                    "1",
                    "1",
                    "2",
                    str(child.fileno()),
                    str(store.fileno()),
                ],
                pass_fds=(child.fileno(), store.fileno()),
            ) as worker:
                parent.close()
                try:
                    self.assertEqual(worker.wait(timeout=5), 0)
                finally:
                    if worker.poll() is None:
                        worker.kill()

    def test_close_can_reap_worker_after_interrupted_shutdown(self):
        from weakref import finalize

        from roadeye.detection.coreml_native import _stop_worker

        model = IsolatedCoreMLModel.__new__(IsolatedCoreMLModel)
        model.process, model.channel, model.shared = Mock(), Mock(), Mock()
        model.process.poll.return_value = None
        model.process.wait.side_effect = [KeyboardInterrupt, 0]
        model._release = finalize(
            model, _stop_worker, model.process, model.channel, model.shared
        )
        with self.assertRaises(KeyboardInterrupt):
            model.close()
        self.assertTrue(model._release.alive)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            model.predict(None)
        model.close()
        model.close()
        self.assertFalse(model._release.alive)
        self.assertEqual(model.process.wait.call_count, 2)
        model.channel.close.assert_called_once()
        model.shared.close.assert_called_once()

    def test_unresponsive_worker_is_reaped_and_cannot_supply_a_late_result(self):
        # Real subprocess and socket, with no hardware or native model required.
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "worker.py"
            script.write_text(
                "import socket, sys\n"
                "with socket.socket(fileno=int(sys.argv[-2])) as s:\n"
                "    s.sendall(b'R')\n"
                "    while s.recv(1): pass\n"
            )
            with (
                patch("roadeye.detection.coreml_native.__file__", str(script)),
                patch("roadeye.detection.coreml_native.AUX_PREDICT_TIMEOUT", 0.05),
            ):
                model = IsolatedCoreMLModel(Path(d), Path(d), (1, 3, 1, 1280), (1,), 2)
            try:
                frame = np.zeros(model.input_shape, dtype=np.float32)
                with self.assertRaises(socket.timeout):
                    model.predict(frame)
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    model.predict(frame)
            finally:
                model.close()
