import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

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

    def test_latency_pass_reads_pinned_manifest_and_private_video(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "a.mp4"
            video.write_bytes(b"original")
            manifest = root / "manifest.csv"
            manifest.write_text(
                "filename,sha256\na.mp4,"
                + hashlib.sha256(video.read_bytes()).hexdigest()
                + "\n"
            )
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            original = manifest.read_bytes()

            def frames(snapshot):
                video.write_bytes(b"replacement")
                manifest.write_text("changed")
                yield snapshot.read_bytes(), (snapshot.parent / "a.mp4").read_bytes()

            with patch.object(night_mac, "development_frames", frames):
                self.assertEqual(
                    list(night_mac.verified_development_frames(manifest, digest)),
                    [(original, b"original")],
                )
                with self.assertRaisesRegex(ValueError, "manifest"):
                    list(night_mac.verified_development_frames(manifest, digest))
                manifest.write_bytes(original)
                with self.assertRaisesRegex(ValueError, "video checksum"):
                    list(night_mac.verified_development_frames(manifest, digest))

    def test_image_manifest_is_parsed_from_the_verified_read(self):
        raw = b"sample_id,split,light_condition\nfixed,val,night\n"
        manifest = Mock()
        manifest.read_bytes.side_effect = [raw, raw.replace(b"fixed", b"other")]
        self.assertEqual(
            night_mac.verified_image_rows(manifest, hashlib.sha256(raw).hexdigest())[0][
                "sample_id"
            ],
            "fixed",
        )
        manifest.read_bytes.assert_called_once()

    def test_interrupted_training_waits_for_child(self):
        import subprocess

        from roadeye.detection import colab_process

        child = Mock()
        child.wait.side_effect = [
            KeyboardInterrupt(),
            subprocess.TimeoutExpired("train", 30),
            -9,
        ]
        with (
            patch.object(colab_process.subprocess, "Popen", return_value=child),
            self.assertRaises(KeyboardInterrupt),
        ):
            colab_process.run_logged(["train"], None, None)
        child.terminate.assert_called_once()
        child.kill.assert_called_once()
        self.assertEqual(child.wait.call_count, 3)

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
