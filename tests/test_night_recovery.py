import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import night_mac


class NightRecoveryTest(unittest.TestCase):
    def test_published_result_skips_training_inputs_and_cuda(self):
        cells = json.loads(Path("notebooks/night-v12.ipynb").read_bytes())["cells"]
        self.assertNotIn("torch", "".join(cells[1]["source"]))
        guard = next(
            "".join(c["source"])
            for c in cells
            if "if result is None:" in "".join(c["source"])
        )
        exec(guard, {"result": {"archive": "final.zip"}})  # noqa: S102 - 저장소의 노트북 셀

    def test_case_decoder_reads_verified_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            movie = root / night_mac.VIDEO
            movie.write_bytes(b"original")
            manifest = root / "manifest.csv"
            manifest.write_text(
                "filename,sha256\n"
                + movie.name
                + ","
                + hashlib.sha256(b"original").hexdigest()
                + "\n"
            )
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()

            def decode(path):
                movie.write_bytes(b"replacement")
                yield {}, path.read_bytes()

            with patch.object(night_mac, "video_frames", decode):
                self.assertEqual(
                    list(night_mac.verified_video_frames(manifest, digest)),
                    [({}, b"original")],
                )
                with self.assertRaisesRegex(ValueError, "video checksum"):
                    list(night_mac.verified_video_frames(manifest, digest))
                manifest.write_text(
                    manifest.read_text().replace(
                        hashlib.sha256(b"original").hexdigest(),
                        hashlib.sha256(b"replacement").hexdigest(),
                    )
                )
                with self.assertRaisesRegex(ValueError, "manifest"):
                    list(night_mac.verified_video_frames(manifest, digest))
