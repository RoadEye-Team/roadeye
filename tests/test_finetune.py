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

from filelock import FileLock, Timeout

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

    def archive(self, segment, name, *, last=b"last.pt", **changes):
        archive = self.root / segment / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        record = {**self.record, **changes}
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("run.json", json.dumps(record))
            for file in f.CHECKPOINTS:
                data = last if file.name == "last.pt" else file.name.encode()
                bundle.writestr(file.as_posix(), data)
            bundle.writestr("train/args.yaml", "epochs: 2")
            bundle.writestr("train/results.png", b"plot")
            header = "epoch," + ",".join(f"metrics/{k}(B)" for k in f.METRICS)
            rows = [f"{i},0,0,0,0" for i in range(1, record["completed_epochs"] + 1)]
            bundle.writestr("train/results.csv", "\n".join([header, *rows]))
        return archive

    def test_night_recovery_checks_release_and_manifest_before_repair(self):
        for release, digest in (
            ("v1.1", None),
            ("v1.1", f.night_addon.MANIFEST_SHA256),
            (f.night_addon.RELEASE, None),
            (f.night_addon.RELEASE, "other"),
        ):
            for name in ("latest.zip", "final.zip"):
                with self.subTest(release=release, digest=digest, name=name):
                    archive = self.archive(
                        "segment",
                        name,
                        release=release,
                        addition_manifest_sha256=digest,
                        status="running" if name == "latest.zip" else "early_stopped",
                    )
                    with (
                        self.assertRaises(ValueError),
                        recovery.checked_run(
                            self.root, archive, f.sha256(archive), require_night=True
                        ),
                    ):
                        self.fail("accepted unrelated training")
                    self.assertFalse(archive.with_name("status.json").exists())

    def resume_args(self, path, digest, *, probe=False):
        args = ["runner", "--backup-root", str(self.root.parent), "--resume", str(path)]
        if digest is not None:
            args.extend(["--resume-sha256", digest])
        if not probe:
            output = self.root.parent.parent / "work" / self.root.name
            args.extend(
                ["--dataset", "unused", "--intake", "unused", "--output", str(output)]
            )
        return args

    def test_published_digest_matches_complete_zip(self):
        output = self.root.parent.parent / "local"
        output.mkdir()
        hashes = output.with_name("private")
        hashes.mkdir()
        self.root.mkdir(parents=True)
        archive = self.root / "latest.zip"
        for epoch in (1, 2):
            (output / "run.json").write_text(json.dumps({"completed_epochs": epoch}))
            with redirect_stdout(io.StringIO()) as console:
                checksum = f.archive_run(output, archive, hashes, epoch)
            self.assertEqual(checksum, f.sha256(archive))
            self.assertEqual(
                (hashes / f"{epoch:04d}-latest.zip.sha256").read_text().strip(),
                checksum,
            )
            self.assertIn(f"{archive} SHA-256: {checksum}", console.getvalue())
            self.assertEqual(f.read_record(archive)["completed_epochs"], epoch)
        with patch.object(os, "fsync", side_effect=OSError), self.assertRaises(OSError):
            f.archive_run(output, archive, hashes, 3)
        self.assertEqual(f.sha256(archive), checksum)
        final = archive.with_name("final.zip")
        with (
            patch("builtins.print", side_effect=BrokenPipeError),
            self.assertRaises(BrokenPipeError),
        ):
            f.archive_run(output, final, hashes, 2)
        self.assertEqual(
            (hashes / "0002-final.zip.sha256").read_text().strip(), f.sha256(final)
        )

    def test_backup_snapshot_is_created_under_run_lock(self):
        latest = self.archive("first", "latest.zip")
        checksum = f.sha256(latest)
        verify = recovery.verified_checkpoint

        def snapshot(path, digest):
            with (
                self.assertRaises(Timeout),
                FileLock(self.root / ".writer.lock", timeout=0),
            ):
                self.fail("a writer could replace the selected backup")
            return verify(path, digest)

        with (
            patch.object(
                recovery, "verified_checkpoint", side_effect=snapshot
            ) as check,
            recovery.checked_run(self.root, latest, checksum) as (copy, final),
        ):
            self.assertIsNone(final)
            self.assertEqual(f.sha256(copy), checksum)
        check.assert_called_once()

    def test_resume_requires_external_digest_before_reading_zip(self):
        for runner in (f, recovery):
            for digest in (None, "", "bad"):
                args = self.resume_args(
                    self.root / "missing.zip", digest, probe=runner is recovery
                )
                with (
                    self.subTest(runner=runner, digest=digest),
                    patch.object(sys, "argv", args),
                    patch.object(sys, "stderr", io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    runner.main()
                self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.root.exists())

    def test_self_consistent_replacement_rejected_before_use(self):
        for name, status in (("latest.zip", "running"), ("final.zip", "completed")):
            archive = self.archive("first", name, status=status)
            original = f.sha256(archive)
            forged = b"replacement"
            hashes = {
                **self.record["checkpoint_sha256"],
                "last.pt": hashlib.sha256(forged).hexdigest(),
            }
            self.archive(
                "first", name, status=status, last=forged, checkpoint_sha256=hashes
            )
            for runner in (f, recovery):
                args = self.resume_args(archive, original, probe=runner is recovery)
                with (
                    self.subTest(name=name, runner=runner),
                    patch.object(sys, "argv", args),
                    patch.object(f, "YOLO") as model,
                    self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
                ):
                    runner.main()
                model.assert_not_called()
                self.assertFalse(archive.with_name("status.json").exists())

    def test_replacement_after_verification_cannot_change_restored_weights(self):
        latest = self.archive("first", "latest.zip")
        digest = f.sha256(latest)

        def restore(parser, args, output, backup, snapshot):
            self.assertNotEqual(snapshot, latest)
            latest.write_bytes(b"replaced")
            f.restore_run(snapshot, output, self.record)
            self.assertEqual(
                (output / "train/weights/last.pt").read_bytes(), b"last.pt"
            )
            return backup / "final.zip", digest

        with (
            patch.object(sys, "argv", self.resume_args(latest, digest.upper())),
            patch.object(f, "run_training", side_effect=restore) as training,
            redirect_stdout(io.StringIO()),
        ):
            f.main()
        training.assert_called_once()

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
            "561331093d10d121fc12eaca600392a7397db8a4",
            "06379dca8986a0425b84cfbf680ddba909d3a6a3",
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

    def test_original_night_checkpoint_resumes_only_as_the_pinned_addition(self):
        expected = {
            **self.record,
            "release": f.night_addon.RELEASE,
            "addition_manifest_sha256": f.night_addon.MANIFEST_SHA256,
        }
        source = {"commit": "3419107644e553a2b749a23e46735923745f3ee6", "dirty": False}
        latest = self.archive(
            "night",
            "latest.zip",
            **{**expected, "source": source, "completed_epochs": 1},
        )
        restored = f.restore_run(latest, self.root.parent / "work", expected)
        self.assertEqual(restored["completed_epochs"], 1)
        with self.assertRaises(ValueError):
            f.restore_run(latest, self.root.parent / "wrong", self.record)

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
    def test_colab_console_failure_preserves_child_cleanup_log(self):
        run_module, work = self.colab_runner()
        failure = BrokenPipeError("console disconnected")
        with (
            patch("builtins.print", side_effect=failure),
            self.assertRaises(BrokenPipeError) as caught,
        ):
            run_module("slow_cleanup", log=work / "train.log")
        self.assertIs(caught.exception, failure)
        self.assertEqual((work / "status").read_text(), "interrupted")
        self.assertIn("cleanup done", (work / "train.log").read_text())

    @unittest.skipUnless(os.name == "posix", "Colab uses POSIX signals")
    def test_colab_console_failure_keeps_burst_and_split_utf8(self):
        run_module, work = self.colab_runner()
        (work / "burst.py").write_text(
            "import os, signal, time\n"
            "tail = '완료\\n'.encode()\n"
            "def finish(*_):\n"
            "    os.write(1, tail[1:])\n"
            "    raise SystemExit\n"
            "signal.signal(signal.SIGTERM, finish)\n"
            "os.write(1, b'ready\\nsecond\\r\\n' + tail[:1])\n"
            "time.sleep(5)\n"
        )
        log = work / "train.log"
        with (
            patch("builtins.print", side_effect=BrokenPipeError),
            self.assertRaises(BrokenPipeError),
        ):
            run_module("burst", log=log)
        self.assertEqual(log.read_text(), "ready\nsecond\n완료\n")

    @unittest.skipUnless(os.name == "posix", "Colab uses POSIX signals")
    def test_colab_tail_write_failure_preserves_console_error(self):
        run_module, work = self.colab_runner()
        log = MagicMock()
        stream = log.open.return_value.__enter__.return_value
        stream.write.side_effect = [None, OSError("Drive disconnected")]
        failure = BrokenPipeError("console disconnected")
        with (
            patch("builtins.print", side_effect=failure),
            self.assertRaises(BrokenPipeError) as caught,
        ):
            run_module("slow_cleanup", log=log)
        self.assertIs(caught.exception, failure)
        self.assertEqual(stream.write.call_count, 2)
        self.assertEqual((work / "status").read_text(), "interrupted")

    def test_colab_timeout_kills_and_reaps_child_without_masking_error(self):
        run_module, work = self.colab_runner()
        failure = BrokenPipeError("console disconnected")
        with (
            patch.object(subprocess, "Popen") as popen,
            patch("builtins.print", side_effect=failure),
            self.assertRaises(BrokenPipeError) as caught,
        ):
            child = popen.return_value.__enter__.return_value
            child.stdout = io.BytesIO(b"ready\n")
            child.poll.return_value = None
            child.communicate.side_effect = subprocess.TimeoutExpired(
                "runner", 30, output=b"stopping\n"
            )
            run_module("slow_cleanup", log=work / "train.log")
        self.assertIs(caught.exception, failure)
        child.terminate.assert_called_once_with()
        child.communicate.assert_called_once_with(timeout=30)
        child.kill.assert_called_once_with()
        child.wait.assert_called_once_with()
        self.assertIn("stopping", (work / "train.log").read_text())

    def test_colab_probe_uses_all_segments_before_requesting_training(self):
        old = self.archive("first", "latest.zip", completed_epochs=1)
        args = self.resume_args(old, f.sha256(old), probe=True)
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
            with self.assertRaisesRegex(ValueError, "own trusted --resume-sha256"):
                recovery.main()
            self.assertFalse(final.with_name("status.json").exists())
        with (
            patch.object(
                sys, "argv", self.resume_args(final, f.sha256(final), probe=True)
            ),
            redirect_stdout(io.StringIO()) as published,
        ):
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
            f.check_latest(self.root, old, old)
        f.check_latest(self.root, current, current)

    def test_retry_repairs_published_status_and_returns_exact_archive(self):
        self.archive("first", "latest.zip", completed_epochs=1)
        final = self.archive("child", "final.zip", status="completed")
        status = final.with_name("status.json")
        status.write_text('{"status":"failed"}')
        before = final.read_bytes()
        receipt = self.root.parent / "result.json"
        args = self.resume_args(final, f.sha256(final)) + [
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
        self.assertEqual(
            json.loads(receipt.read_text())["archive_sha256"], f.sha256(final)
        )

    def test_corrupt_or_ambiguous_finals_do_not_repair_status(self):
        self.archive("original", "latest.zip")
        final = self.archive(
            "child",
            "final.zip",
            status="completed",
            checkpoint_sha256={"best.pt": "wrong"},
        )
        with self.assertRaisesRegex(ValueError, "checksum"):
            f.existing_result(self.root, final, final)
        self.assertFalse(final.with_name("status.json").exists())
        self.archive("another", "final.zip", status="completed")
        with self.assertRaisesRegex(ValueError, "multiple final"):
            f.existing_result(self.root, final, final)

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
