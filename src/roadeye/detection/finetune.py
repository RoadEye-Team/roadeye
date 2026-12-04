"""고정 v1.1 train/val로 YOLO11n F1을 학습하고 체크포인트를 백업한다."""

import argparse
import hashlib
import json
import math
import platform
import shutil
import signal
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

import cv2
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import YAML

from .checkpoint import verified_checkpoint
from .config import load_config
from .dataset_intake import MANIFEST_SHA256, RELEASE_VERSION, csv_rows, sha256
from .model import validate_model_names
from .smoke_train import prepare_training_data

OFFICIAL_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
METRICS = ("precision", "recall", "mAP50", "mAP50-95")
CHECKPOINTS = tuple(Path("train/weights") / name for name in ("best.pt", "last.pt"))
RESUME_FILES = (*CHECKPOINTS, Path("train/results.csv"))


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def archive_run(output: Path, archive: Path) -> None:
    temporary = archive.with_suffix(".tmp")
    with ZipFile(temporary, "w") as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(output))
    temporary.replace(archive)


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }


def epoch_metrics(path: Path, completed: int) -> dict[str, float]:
    rows = csv_rows(path.read_bytes())
    if [int(row["epoch"]) for row in rows] != list(range(1, completed + 1)):
        raise RuntimeError("training CSV and completed epochs differ")
    metrics = {key: float(rows[-1][f"metrics/{key}(B)"]) for key in METRICS}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError("non-finite validation metrics")
    return metrics


def restore_run(archive: Path, output: Path, expected: dict) -> dict:
    """동일 실험의 완성된 epoch 백업에서만 재개 파일을 복원한다."""
    with ZipFile(archive) as bundle:
        record = json.loads(bundle.read("run.json"))
        for key in (
            "run_id",
            "release",
            "manifest_sha256",
            "initial_weights_sha256",
            "training",
            "classes",
        ):
            if record[key] != expected[key]:
                raise ValueError(f"resume backup differs in {key}")
        if (
            record["status"] != "running"
            or record["environment"]["ultralytics"] != ultralytics.__version__
            or record["source"] != expected["source"]
            or record["source"]["dirty"]
            or not 0 < record["completed_epochs"] < expected["training"]["epochs"]
        ):
            raise ValueError(
                "resume requires an incomplete epoch backup from the same clean revision and Ultralytics version"
            )
        if (archive.parent / "final.zip").exists():
            raise ValueError("a final archive already exists for this backup")
        restored = {file: bundle.read(file.as_posix()) for file in RESUME_FILES}
        for file in CHECKPOINTS:
            if (
                hashlib.sha256(restored[file]).hexdigest()
                != record["checkpoint_sha256"][file.name]
            ):
                raise ValueError(f"resume checksum mismatch: {file.name}")
        for file, data in restored.items():
            path = output / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    epoch_metrics(output / "train/results.csv", record["completed_epochs"])
    return record


def class_metrics(metrics, names: dict[int, str]) -> list[dict]:
    indices = [int(index) for index in metrics.ap_class_index]
    if indices != list(names):
        raise RuntimeError("validation metrics do not cover the four project classes")
    return [
        {
            "class_id": index,
            "class_name": names[index],
            **dict(zip(METRICS, map(float, metrics.class_result(index)), strict=True)),
        }
        for index in indices
    ]


def interrupt(signum, _frame) -> None:
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/detection.toml"))
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory named for the run ID"
    )
    parser.add_argument(
        "--backup-root",
        type=Path,
        required=True,
        help="persistent parent directory for run backups",
    )
    parser.add_argument(
        "--resume", type=Path, help="trusted latest.zip from an incomplete run"
    )
    parser.add_argument("--device", choices=("cuda:0", "mps"), default="cuda:0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (
        min(args.epochs, args.patience, args.batch) < 1
        or min(args.workers, args.seed) < 0
    ):
        parser.error(
            "epochs, patience and batch must be positive; workers and seed must be nonnegative"
        )

    config = load_config(args.config)
    if (
        config.model_kind != "coco"
        or config.weights.name != "yolo11n.pt"
        or config.weights_sha256 != OFFICIAL_SHA256
    ):
        parser.error("use the official COCO yolo11n.pt and its SHA-256")
    if config.mapping is None or config.mapping.version != RELEASE_VERSION:
        parser.error("use the approved v1.1 class mapping")
    if not config.weights.is_file():
        parser.error(f"missing initial weights: {config.weights}")
    intake_bytes = args.intake.read_bytes()
    report = json.loads(intake_bytes)
    dataset = args.dataset.resolve(strict=True)
    if not (dataset / "manifest.csv").is_file():
        parser.error(f"missing dataset manifest: {dataset}")

    if args.device == "cuda:0":
        if not torch.cuda.is_available():
            parser.exit(1, "CUDA GPU unavailable in this runtime.\n")
        gpu = torch.cuda.get_device_name(0)
        workers = args.workers
    else:
        if not torch.backends.mps.is_available():
            parser.exit(1, "MPS unavailable on this Mac.\n")
        gpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        workers = 0  # macOS의 spawn worker에서 -m 진입점을 다시 불러오는 문제를 피한다.

    output = args.output.resolve()
    backup_root = args.backup_root.resolve()
    if backup_root.is_relative_to(output) or output.is_relative_to(backup_root):
        parser.error("output and persistent backup root must be separate")
    names = dict(enumerate(config.mapping.project_names))
    options = {
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": config.imgsz,
        "batch": args.batch,
        "workers": workers,
        "seed": args.seed,
        "deterministic": True,
        "cache": False,
        "val": True,
        "split": "val",
        "plots": True,
        "save": True,
    }
    record = {
        "run_id": output.name,
        "source": git_state(),
        "release": RELEASE_VERSION,
        "manifest_sha256": MANIFEST_SHA256,
        "initial_weights_sha256": OFFICIAL_SHA256,
        "intake_sha256": hashlib.sha256(intake_bytes).hexdigest(),
        "classes": list(names.values()),
        "training": options,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torchvision": version("torchvision"),
            "ultralytics": ultralytics.__version__,
            "numpy": version("numpy"),
            "opencv": cv2.__version__,
            "device": args.device,
            "gpu": gpu,
            "cuda": torch.version.cuda,
        },
        "completed_epochs": 0,
        "status": "preparing",
        "started_at": datetime.now(UTC).isoformat(),
    }
    output.mkdir(parents=True, exist_ok=False)
    backup = backup_root / output.name / uuid4().hex[:12]
    backup.mkdir(parents=True, exist_ok=False)
    (output / "intake.json").write_bytes(intake_bytes)
    print(f"Run {output.name}, backup: {backup}", flush=True)
    previous_seconds = 0.0
    start = time.monotonic()

    def save_status(status: str) -> None:
        record["status"] = status
        record["elapsed_seconds"] = round(
            previous_seconds + time.monotonic() - start, 2
        )
        write_json(output / "run.json", record)
        write_json(backup / "status.json", record)

    def check_training(trainer) -> None:
        if trainer.device.type != args.device.split(":")[0]:
            raise RuntimeError(f"unexpected training device: {trainer.device}")
        if trainer.data["names"] != names:
            raise RuntimeError("training class IDs do not match v1.1")
        loaded = {
            "train": len(trainer.train_loader.dataset),
            "val": len(trainer.test_loader.dataset),
        }
        if loaded != image_counts:
            raise RuntimeError(f"training loader counts differ from intake: {loaded}")
        record["images"] = loaded
        save_status("running")

    def save_epoch(trainer) -> None:
        epoch = trainer.epoch + 1
        if trainer.best_fitness == trainer.fitness:
            record["best_epoch"] = epoch
        record.update(
            completed_epochs=epoch,
            last_epoch_val_metrics=epoch_metrics(trainer.csv, epoch),
            effective_batch=trainer.batch_size,
            checkpoint_sha256={
                file.name: sha256(output / file) for file in CHECKPOINTS
            },
        )
        save_status("running")
        archive_run(output, backup / "latest.zip")
        print(f"Epoch {epoch}: backup saved", flush=True)

    signal.signal(signal.SIGTERM, interrupt)
    try:
        save_status("preparing")
        with (
            TemporaryDirectory(dir=output.parent, prefix="roadeye-f1-") as directory,
            verified_checkpoint(config.weights, OFFICIAL_SHA256) as checkpoint,
        ):
            snapshot = Path(directory)
            model = YOLO(checkpoint)
            if model.task != "detect":
                raise ValueError("initial checkpoint is not a detection model")
            validate_model_names(config, model.names)
            if shutil.disk_usage(snapshot).free < 2 * 1024**3 + sum(
                (dataset / row["exported_image"]).stat().st_size
                for row in csv_rows((dataset / "manifest.csv").read_bytes())
                if row["split"] in ("train", "val")
            ):
                raise OSError(
                    "insufficient free space for the verified training copy and outputs"
                )
            data, image_counts = prepare_training_data(
                dataset, report, list(names.values()), snapshot
            )
            data.pop("test")
            YAML.save(output / "data.yaml", data)
            runtime_yaml = snapshot / "data.yaml"
            YAML.save(runtime_yaml, {**data, "path": str(snapshot)})
            training_dir = output / "train"
            launch = {
                "data": str(runtime_yaml),
                "device": args.device,
                "save_dir": str(training_dir),
            }
            if args.resume:
                saved = restore_run(args.resume, output, record)
                for key in (
                    "completed_epochs",
                    "best_epoch",
                    "checkpoint_sha256",
                    "last_epoch_val_metrics",
                    "effective_batch",
                ):
                    record[key] = saved[key]
                previous_seconds = saved["elapsed_seconds"]
                record["started_at"] = saved["started_at"]
                record["resumed_from"] = {
                    "archive": args.resume.name,
                    "segment": args.resume.parent.name,
                    "completed_epochs": saved["completed_epochs"],
                    "environment": saved["environment"],
                }
                last = output / CHECKPOINTS[1]
                model = YOLO(last)
                checkpoint = model.ckpt
                if (
                    checkpoint.get("epoch") != record["completed_epochs"] - 1
                    or not checkpoint.get("optimizer")
                    or checkpoint.get("ema") is None
                    or not checkpoint.get("stopper")
                    or model.names != names
                ):
                    raise ValueError(
                        "last.pt lacks the expected epoch, optimizer, EMA or class data"
                    )
                launch.update(resume=str(last))
            else:
                launch.update(options)
            model.add_callback("on_train_start", check_training)
            model.add_callback("on_model_save", save_epoch)
            metrics = model.train(**launch)

        completed = record["completed_epochs"]
        trainer = model.trainer
        early = (
            completed < args.epochs
            and completed - trainer.stopper.best_epoch >= args.patience
        )
        if completed != trainer.epoch + 1 or (completed != args.epochs and not early):
            raise RuntimeError(
                "training ended without a complete run or confirmed early stopping"
            )
        if model.names != names or YOLO(output / CHECKPOINTS[1]).names != names:
            raise RuntimeError("saved weights do not match the project classes")
        if not (training_dir / "results.png").is_file():
            raise RuntimeError("training curve was not saved")
        record["best_val_classes"] = class_metrics(metrics, names)
        record["checkpoint_sha256"] = {
            file.name: sha256(output / file) for file in CHECKPOINTS
        }
        final_status = "early_stopped" if early else "completed"
        record.update(
            status=final_status,
            elapsed_seconds=round(previous_seconds + time.monotonic() - start, 2),
            finished_at=datetime.now(UTC).isoformat(),
        )
        write_json(output / "run.json", record)
        archive_run(output, backup / "final.zip")
        write_json(backup / "status.json", record)
    except (Exception, KeyboardInterrupt) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        save_status("interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        raise
    print(f"best.pt SHA-256: {record['checkpoint_sha256']['best.pt']}")
    print(backup / "final.zip")


if __name__ == "__main__":
    main()
