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
from filelock import FileLock, Timeout
from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.utils.plotting import plot_results
from ultralytics.utils.torch_utils import strip_optimizer

from .checkpoint import verified_checkpoint
from .config import load_config
from .dataset_intake import MANIFEST_SHA256, RELEASE_VERSION, csv_rows, sha256
from .model import validate_model_names
from .smoke_train import prepare_training_data

OFFICIAL_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
METRICS = ("precision", "recall", "mAP50", "mAP50-95")
CHECKPOINTS = tuple(Path("train/weights") / name for name in ("best.pt", "last.pt"))
RESUME_FILES = (*CHECKPOINTS, Path("train/results.csv"), Path("train/args.yaml"))
# 인수인계에 고정된 기존 F1 커밋은 추가 학습 없이 후처리할 때만 허용한다.
ORIGINAL_F1_COMMIT = "e4748b29058dbf0bb7ee5994d0cda91de83e0a86"
RUN_KEYS = (
    "run_id",
    "release",
    "manifest_sha256",
    "initial_weights_sha256",
    "training",
    "classes",
)


def read_record(archive: Path) -> dict:
    with ZipFile(archive) as bundle:
        return json.loads(bundle.read("run.json"))


def check_run(record: dict, expected: dict) -> None:
    for key in RUN_KEYS:
        if record[key] != expected[key]:
            raise ValueError(f"resume backup differs in {key}")


def existing_result(run_root: Path, resume: Path | None) -> Path | None:
    """공개된 결과를 검증한 뒤 같은 실행의 완료 상태를 복구한다."""
    finals = list(run_root.glob("*/final.zip"))
    if not finals:
        return None
    if len(finals) != 1:
        raise ValueError(f"multiple final archives for {run_root.name}: {finals}")
    final = finals[0]
    if resume is None:
        raise ValueError(f"run already finished: {final}")
    source = read_record(resume)
    with ZipFile(final) as bundle:
        record = json.loads(bundle.read("run.json"))
        check_run(record, source)
        if (
            record["run_id"] != run_root.name
            or record["started_at"] != source["started_at"]
            or record["status"] not in {"completed", "early_stopped"}
        ):
            raise ValueError(f"final archive does not complete this run: {final}")
        for file in CHECKPOINTS:
            if (
                hashlib.sha256(bundle.read(file.as_posix())).hexdigest()
                != record["checkpoint_sha256"][file.name]
            ):
                raise ValueError(f"final checksum mismatch: {file.name}")
        for file in ("train/results.csv", "train/results.png", "train/args.yaml"):
            bundle.getinfo(file)
        corrupt = bundle.testzip()
        if corrupt:
            raise ValueError(f"corrupt final archive member: {corrupt}")
    status = final.with_name("status.json")
    try:
        current = json.loads(status.read_bytes())
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        current = None
    if current != record:
        write_json(status, record)
    return final


def check_latest(run_root: Path, resume: Path | None) -> None:
    latest = list(run_root.glob("*/latest.zip"))
    if resume is None:
        if latest:
            raise ValueError(f"run already has a backup; use --resume: {latest}")
        return
    if resume.with_name("final.zip").exists():
        raise ValueError(
            "use the original --backup-root to recover the published final archive"
        )
    source = read_record(resume)
    if source["run_id"] != run_root.name or source["status"] != "running":
        raise ValueError("expected a running epoch backup for the requested run ID")
    for archive in latest:
        if archive.resolve() == resume.resolve():
            continue
        other = read_record(archive)
        check_run(other, source)
        if (
            other["started_at"] != source["started_at"]
            or other["completed_epochs"] > source["completed_epochs"]
            or (
                other["completed_epochs"] == source["completed_epochs"]
                and other["checkpoint_sha256"] != source["checkpoint_sha256"]
            )
        ):
            raise ValueError(f"stale or conflicting backup; check {archive}")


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
        check_run(record, expected)
        if (
            record["status"] != "running"
            or record["environment"]["ultralytics"] != ultralytics.__version__
            or record["environment"]["device"] != expected["environment"]["device"]
            or record["source"]["dirty"]
            or expected["source"]["dirty"]
            or (
                record["source"] != expected["source"]
                and record["source"]["commit"] != ORIGINAL_F1_COMMIT
            )
            or not 0 < record["completed_epochs"] <= expected["training"]["epochs"]
        ):
            raise ValueError("incompatible epoch backup, device or source revision")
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


def stopping_status(completed: int, options: dict, best_epoch: int) -> str | None:
    if completed == options["epochs"]:
        return "completed"
    if completed - best_epoch >= options["patience"]:
        return "early_stopped"
    return None


def finish_checkpoint(output: Path, launch: dict, record: dict, checkpoint: dict):
    """학습이 끝난 백업에서 최종 검증과 추론용 가중치, 학습 곡선을 복구한다."""
    best, last = (output / file for file in CHECKPOINTS)
    stripped = strip_optimizer(last)
    if not stripped or not strip_optimizer(
        best, updates={"train_results": stripped["train_results"]}
    ):
        raise ValueError("unable to finalize saved checkpoints")
    metrics = YOLO(best).val(
        **launch,
        imgsz=record["training"]["imgsz"],
        batch=2 * record["effective_batch"],
        workers=record["training"]["workers"],
        split="val",
        rect=True,
        plots=True,
        quantize=record.get(
            "validation_quantize", 16 if checkpoint.get("scaler") else None
        ),
    )
    plot_results(file=output / "train/results.csv")
    return metrics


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
        "--resume",
        type=Path,
        help="trusted epoch backup, or final.zip for status repair",
    )
    parser.add_argument(
        "--result-file",
        type=Path,
        help="write the published archive path as JSON on success",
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

    output = args.output.resolve()
    backup_root = args.backup_root.resolve()
    if backup_root.is_relative_to(output) or output.is_relative_to(backup_root):
        parser.error("output and persistent backup root must be separate")
    run_root = backup_root / output.name
    run_root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(run_root / ".writer.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        parser.exit(1, f"Another writer is active for {run_root}.\n")
    try:
        final = existing_result(run_root, args.resume)
        if final is None:
            check_latest(run_root, args.resume)
            final = run_training(parser, args, output, run_root / uuid4().hex[:12])
        if args.result_file:
            with args.result_file.open("x", encoding="utf-8") as receipt:
                json.dump({"run_id": run_root.name, "archive": str(final)}, receipt)
        print(final, flush=True)
    finally:
        lock.release()


def run_training(parser, args, output: Path, backup: Path) -> Path:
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
            validation_quantize=trainer.validator.args.quantize,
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
            terminal_status = None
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
                    "source": saved["source"],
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
                completed = record["completed_epochs"]
                terminal_status = stopping_status(
                    completed, options, checkpoint["stopper"]["best_epoch"]
                )
                if terminal_status:
                    if saved["images"] != image_counts:
                        raise ValueError(
                            "backup image counts differ from the verified dataset"
                        )
                    record["images"] = image_counts
                    if "validation_quantize" in saved:
                        record["validation_quantize"] = saved["validation_quantize"]
                    record["finalized_by"] = {
                        "source": record["source"],
                        "environment": record["environment"],
                    }
                    record["source"] = saved["source"]
                    record["environment"] = saved["environment"]
                    metrics = finish_checkpoint(output, launch, record, checkpoint)
                else:
                    if record["source"] != saved["source"]:
                        raise ValueError(
                            "resuming training requires the same clean revision"
                        )
                    launch.update(resume=str(last))
            else:
                launch.update(options)
            if terminal_status is None:
                model.add_callback("on_train_start", check_training)
                model.add_callback("on_model_save", save_epoch)
                metrics = model.train(**launch)
                trainer = model.trainer
                completed = record["completed_epochs"]
                if completed != trainer.epoch + 1:
                    raise RuntimeError("reported epoch differs from the last backup")
                terminal_status = stopping_status(
                    completed, options, trainer.stopper.best_epoch
                )
                if terminal_status is None:
                    raise RuntimeError(
                        "training ended before the scheduled or early stop"
                    )

        if any(YOLO(output / file).names != names for file in CHECKPOINTS):
            raise RuntimeError("saved weights do not match the project classes")
        if not (training_dir / "results.png").is_file():
            raise RuntimeError("training curve was not saved")
        record["best_val_classes"] = class_metrics(metrics, names)
        record["checkpoint_sha256"] = {
            file.name: sha256(output / file) for file in CHECKPOINTS
        }
        record.update(
            status=terminal_status,
            elapsed_seconds=round(previous_seconds + time.monotonic() - start, 2),
            finished_at=datetime.now(UTC).isoformat(),
        )
        write_json(output / "run.json", record)
        archive_run(output, backup / "final.zip")
    except (Exception, KeyboardInterrupt) as error:
        if not (backup / "final.zip").is_file():
            record["error"] = f"{type(error).__name__}: {error}"
            save_status(
                "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            )
        raise
    write_json(backup / "status.json", record)
    print(f"best.pt SHA-256: {record['checkpoint_sha256']['best.pt']}")
    return backup / "final.zip"


if __name__ == "__main__":
    main()
