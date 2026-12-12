import csv
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from ultralytics.utils import YAML

from roadeye.detection import checkpoint, dataset_intake, smoke_train
from roadeye.detection.config import load_config
from roadeye.detection.dataset_intake import RELEASE_VERSION, sha256


class TrainingInputTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = base / "source"
        self.snapshot = base / "snapshot"
        self.names = ["vehicle", "pedestrian", "motorcycle", "bicycle"]
        data = {
            "path": str(self.root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": dict(enumerate(self.names)),
        }
        rows = []
        for split in ("train", "val", "test"):
            image = self.root / "images" / split / "sample.png"
            label = self.root / "labels" / split / "sample.txt"
            image.parent.mkdir(parents=True)
            label.parent.mkdir(parents=True)
            image.write_bytes(split.encode())
            label.write_text("0 0.5 0.5 0.1 0.1\n")
            rows.append(
                {
                    "split": split,
                    "exported_image": image.relative_to(self.root).as_posix(),
                    "sha256": sha256(image),
                    "exported_label": label.relative_to(self.root).as_posix(),
                    "exported_label_sha256": sha256(label),
                }
            )
        self.manifest = self.root / "manifest.csv"
        with self.manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        YAML.save(self.root / "data.yaml", data)
        self.report = {
            "release": RELEASE_VERSION,
            "errors": [],
            "manifest_sha256": sha256(self.manifest),
            "image_counts": dict.fromkeys(("train", "val", "test"), 1),
            "dataset_yaml": json.loads(json.dumps(data)),
        }
        self.enterContext(
            patch.object(dataset_intake, "MANIFEST_SHA256", sha256(self.manifest))
        )

    def prepare(self):
        return smoke_train.prepare_training_data(
            self.root, self.report, self.names, self.snapshot
        )

    def test_snapshot_contains_only_verified_training_pairs(self):
        (self.root / "images/train/extra.png").write_bytes(b"extra")
        (self.root / "labels/train.cache").write_bytes(b"old label cache")
        _, counts = self.prepare()
        self.assertEqual(counts, {"train": 1, "val": 1})
        files = {
            path.relative_to(self.snapshot).as_posix()
            for path in self.snapshot.rglob("*")
            if path.is_file()
        }
        self.assertEqual(
            files,
            {
                "images/train/sample.png",
                "labels/train/sample.txt",
                "images/val/sample.png",
                "labels/val/sample.txt",
            },
        )
        (self.root / "labels/train/sample.txt").write_text("1 0.5 0.5 0.1 0.1\n")
        self.assertEqual(
            (self.snapshot / "labels/train/sample.txt").read_text(),
            "0 0.5 0.5 0.1 0.1\n",
        )

    def test_changed_valid_label_is_rejected(self):
        (self.root / "labels/train/sample.txt").write_text("1 0.5 0.5 0.1 0.1\n")
        with self.assertRaisesRegex(ValueError, "labels/train/sample.txt"):
            self.prepare()

    def test_changed_validation_image_is_rejected(self):
        (self.root / "images/val/sample.png").write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "images/val/sample.png"):
            self.prepare()

    def test_report_cannot_redirect_validation_to_test(self):
        self.report["dataset_yaml"]["val"] = "images/test"
        with self.assertRaisesRegex(ValueError, "intake report"):
            self.prepare()

    def test_report_cannot_approve_another_manifest(self):
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        self.report["manifest_sha256"] = sha256(self.manifest)
        with self.assertRaisesRegex(ValueError, "fixed v1.1"):
            self.prepare()

    def test_trainer_uses_verified_checkpoint_until_training_finishes(self):
        base = self.root.parent
        weights = base / "yolo11n.pt"
        weights.write_bytes(b"initial weights")
        config = replace(
            load_config(Path(__file__).resolve().parents[1] / "configs/detection.toml"),
            weights=weights,
            weights_sha256=sha256(weights),
        )
        intake = base / "intake.json"
        intake.write_text(json.dumps(self.report))
        args = [
            "smoke_train",
            "--dataset",
            str(self.root),
            "--intake",
            str(intake),
            "--output",
            str(base / "run"),
            "--device",
            "mps",
        ]
        self.enterContext(patch.object(sys, "argv", args))
        self.enterContext(patch.object(smoke_train, "load_config", return_value=config))
        self.enterContext(
            patch.object(
                smoke_train.torch.backends.mps, "is_available", return_value=True
            )
        )
        self.enterContext(
            patch.object(
                checkpoint, "_snapshot_root", return_value=base / ".roadeye/snapshots"
            )
        )
        model = Mock()
        loader = self.enterContext(
            patch.object(smoke_train, "YOLO", return_value=model)
        )

        def check_training_inputs(**options):
            snapshot = Path(loader.call_args.args[0])
            self.assertNotEqual(snapshot, weights)
            self.assertEqual(sha256(snapshot), config.weights_sha256)
            yaml = YAML.load(options["data"])
            self.assertNotEqual(Path(yaml["path"]), self.root)
            self.assertTrue((Path(yaml["path"]) / yaml["val"] / "sample.png").is_file())
            self.assertNotIn("test", yaml)
            raise RuntimeError("training interrupted")

        model.train.side_effect = check_training_inputs
        with self.assertRaisesRegex(RuntimeError, "training interrupted"):
            smoke_train.main()
        self.assertFalse(Path(loader.call_args.args[0]).exists())
