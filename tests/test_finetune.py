import hashlib
import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from filelock import FileLock

from roadeye.detection import finetune as f
from roadeye.detection import finetune_recovery as recovery


class FinetuneRecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "backups" / "run-1"
        weights = {
            file.name: hashlib.sha256(file.name.encode()).hexdigest()
            for file in f.CHECKPOINTS
        }
        self.record = {
            "run_id": self.root.name,
            "release": "v1.1",
            "started_at": "first start",
            "source": {"commit": "test", "dirty": False},
            "environment": {"ultralytics": f.ultralytics.__version__, "device": "mps"},
            "manifest_sha256": "manifest",
            "initial_weights_sha256": "initial",
            "training": {"epochs": 2, "patience": 1},
            "classes": ["vehicle"],
            "status": "running",
            "completed_epochs": 2,
            "checkpoint_sha256": weights,
        }

    def archive(self, segment, name, **changes):
        archive = self.root / segment / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        record = {**self.record, **changes}
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("run.json", json.dumps(record))
            for file in f.CHECKPOINTS:
                bundle.writestr(file.as_posix(), file.name.encode())
            bundle.writestr("train/args.yaml", "epochs: 2")
            bundle.writestr("train/results.png", b"plot")
            header = "epoch," + ",".join(f"metrics/{k}(B)" for k in f.METRICS)
            rows = [f"{i},0,0,0,0" for i in range(1, record["completed_epochs"] + 1)]
            bundle.writestr("train/results.csv", "\n".join([header, *rows]))
        return archive

    def test_terminal_backup_restores_settings_csv_and_weights(self):
        latest = self.archive("first", "latest.zip")
        output = self.root.parent / "local"
        record = f.restore_run(latest, output, self.record)
        self.assertEqual(record["completed_epochs"], 2)
        self.assertTrue(all((output / file).is_file() for file in f.RESUME_FILES))
        self.assertEqual(f.stopping_status(2, record["training"], 1), "completed")
        self.assertIsNone(f.stopping_status(1, record["training"], 1))
        self.assertEqual(
            f.stopping_status(2, {"epochs": 3, "patience": 1}, 1), "early_stopped"
        )

    def test_nonterminal_backup_revision_compatibility(self):
        documented_commits = (
            "e4748b29058dbf0bb7ee5994d0cda91de83e0a86",
            "721c7324292819f736669b73385045be6d3dbf8e",
        )
        for commit in documented_commits:
            with self.subTest(commit=commit):
                latest = self.archive(
                    "legacy",
                    "latest.zip",
                    completed_epochs=1,
                    source={"commit": commit, "dirty": False},
                )
                record = f.restore_run(latest, self.root.parent / "work", self.record)
                self.assertEqual(record["completed_epochs"], 1)
        for source in (
            {"commit": "unknown", "dirty": False},
            {"commit": documented_commits[0], "dirty": True},
        ):
            latest = self.archive(
                "legacy", "latest.zip", completed_epochs=1, source=source
            )
            with self.assertRaisesRegex(ValueError, "incompatible"):
                f.restore_run(latest, self.root.parent / "work", self.record)

    def colab_runner(self):
        work = self.root.parent.parent
        (work / "slow_cleanup.py").write_text(
            "import signal, time\n"
            "from pathlib import Path\n"
            "def finish(*_):\n"
            "    time.sleep(0.6)\n"
            "    Path('status').write_text('interrupted')\n"
            "    print('cleanup done', flush=True)\n"
            "    raise SystemExit\n"
            "signal.signal(signal.SIGTERM, finish)\n"
            "print('ready', flush=True)\n"
            "time.sleep(5)\n"
        )
        notebook = (
            Path(__file__).resolve().parents[1] / "notebooks/issue-18-colab.ipynb"
        )
        cells = json.loads(notebook.read_text())["cells"]
        runner_cell = next(
            c
            for c in cells
            if any(line.startswith("def run_module(") for line in c["source"])
        )
        scope = {"subprocess": subprocess, "sys": sys, "repo": work, "result_zip": True}
        code = compile("".join(runner_cell["source"]), str(notebook), "exec")
        exec(code, scope)  # noqa: S102 - 저장소에 포함된 노트북 셀을 그대로 검증한다.
        return scope["run_module"], work

    @unittest.skipUnless(os.name == "posix", "Colab uses POSIX signals")
    def test_colab_interrupt_waits_for_child_cleanup(self):
        run_module, work = self.colab_runner()
        # 자식이 신호 처리를 준비하고 첫 줄을 출력한 시점에 셀을 중단한다.
        with (
            patch("builtins.print", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            run_module("slow_cleanup", log=work / "train.log")
        self.assertEqual((work / "status").read_text(), "interrupted")
        self.assertIn("cleanup done", (work / "train.log").read_text())

    @unittest.skipUnless(os.name == "posix", "Colab uses POSIX signals")
    def test_colab_log_failure_stops_child_and_preserves_write_error(self):
        run_module, work = self.colab_runner()
        log = MagicMock()
        stream = log.open.return_value.__enter__.return_value
        failure = OSError("Drive write failed")
        stream.write.side_effect = failure
        log.open.return_value.__exit__.side_effect = OSError("Drive close failed")
        with self.assertRaises(OSError) as caught:
            run_module("slow_cleanup", log=log)
        self.assertIs(caught.exception, failure)
        stream.write.assert_called_once_with("ready\n")
        self.assertEqual((work / "status").read_text(), "interrupted")

    @unittest.skipUnless(os.name == "posix", "Colab uses POSIX signals")
    def test_colab_console_failure_stops_child(self):
        run_module, work = self.colab_runner()
        failure = BrokenPipeError("console disconnected")
        with (
            patch("builtins.print", side_effect=failure),
            self.assertRaises(BrokenPipeError) as caught,
        ):
            run_module("slow_cleanup", log=work / "train.log")
        self.assertIs(caught.exception, failure)
        self.assertEqual((work / "status").read_text(), "interrupted")

    def test_colab_probe_uses_all_segments_before_requesting_training(self):
        old = self.archive("first", "latest.zip", completed_epochs=1)
        args = ["probe", "--backup-root", str(self.root.parent), "--resume", str(old)]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()) as output:
            recovery.main()
            self.assertEqual(
                json.loads(output.getvalue()),
                {"run_id": self.root.name, "archive": None},
            )
            self.archive("second", "latest.zip", completed_epochs=2)
            with self.assertRaisesRegex(ValueError, "stale"):
                recovery.main()
            final = self.archive("second", "final.zip", status="completed")
            with redirect_stdout(io.StringIO()) as published:
                recovery.main()
        self.assertEqual(
            Path(json.loads(published.getvalue())["archive"]), final.resolve()
        )
        self.assertEqual(
            json.loads(final.with_name("status.json").read_text()),
            recovery.read_record(final),
        )

    def test_stale_backup_rejected_after_child_epoch(self):
        old = self.archive("first", "latest.zip", completed_epochs=1)
        current = self.archive("second", "latest.zip")
        with self.assertRaisesRegex(ValueError, "stale"):
            f.check_latest(self.root, old)
        f.check_latest(self.root, current)

    def test_retry_repairs_published_status_and_returns_exact_archive(self):
        old = self.archive("first", "latest.zip", completed_epochs=1)
        final = self.archive("child", "final.zip", status="completed")
        status = final.with_name("status.json")
        status.write_text('{"status":"failed"}')
        before = final.read_bytes()
        receipt = self.root.parent / "result.json"
        output = self.root.parent.parent / "work" / self.root.name
        args = [
            "finetune",
            "--dataset",
            "unused",
            "--intake",
            "unused",
            "--resume",
            str(old),
            "--backup-root",
            str(self.root.parent),
            "--output",
            str(output),
            "--result-file",
            str(receipt),
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(
                f, "run_training", side_effect=AssertionError("unexpected training")
            ),
        ):
            f.main()
        self.assertEqual(json.loads(status.read_text()), f.read_record(final))
        self.assertEqual(
            json.loads(receipt.read_text())["archive"], str(final.resolve())
        )
        self.assertEqual(final.read_bytes(), before)

    def test_corrupt_or_ambiguous_finals_do_not_repair_status(self):
        latest = self.archive("original", "latest.zip")
        final = self.archive(
            "child",
            "final.zip",
            status="completed",
            checkpoint_sha256={"best.pt": "wrong"},
        )
        with self.assertRaisesRegex(ValueError, "checksum"):
            f.existing_result(self.root, latest)
        self.assertFalse(final.with_name("status.json").exists())
        self.archive("another", "final.zip", status="completed")
        with self.assertRaisesRegex(ValueError, "multiple final"):
            f.existing_result(self.root, latest)

    def test_competing_writer_cannot_enter_training(self):
        self.root.mkdir(parents=True)
        output = self.root.parent.parent / "work" / self.root.name
        args = [
            "finetune",
            "--dataset",
            "unused",
            "--intake",
            "unused",
            "--backup-root",
            str(self.root.parent),
            "--output",
            str(output),
        ]
        with (
            FileLock(self.root / ".writer.lock"),
            patch.object(sys, "argv", args),
            self.assertRaises(SystemExit) as caught,
        ):
            f.main()
        self.assertEqual(caught.exception.code, 1)
        self.assertFalse(output.exists())
