import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
                model = IsolatedCoreMLModel(Path(d), Path(d), 1, (1,), 2)
            try:
                frame = np.zeros(model.input_shape, dtype=np.float32)
                with self.assertRaises(socket.timeout):
                    model.predict(frame)
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    model.predict(frame)
            finally:
                model.close()
