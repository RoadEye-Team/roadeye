"""v1.1과 선택한 야간 추가분으로 YOLO11n을 학습하고 체크포인트를 백업한다."""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from uuid import uuid4
from zipfile import ZipFile

import cv2
import torch
import ultralytics
from filelock import Timeout
from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.utils.plotting import plot_results
from ultralytics.utils.torch_utils import strip_optimizer

from . import night_addon
from .checkpoint import verified_checkpoint
from .config import load_config
from .dataset_intake import MANIFEST_SHA256, RELEASE_VERSION, csv_rows, sha256
from .finetune_recovery import (
    CHECKPOINTS,
    archive_digest,
    check_latest,  # noqa: F401 - 기존 복구 API
    check_run,
    checked_run,
    existing_result,  # noqa: F401 - 기존 복구 API
    read_record,  # noqa: F401 - 기존 복구 API
    write_json,
)
from .model import validate_model_names
from .smoke_train import prepare_training_data

OFFICIAL_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
METRICS = ("precision", "recall", "mAP50", "mAP50-95")
RESUME_FILES = (*CHECKPOINTS, Path("train/results.csv"), Path("train/args.yaml"))
# 이전 노트북 배포본은 같은 학습 옵션과 체크포인트 형식을 사용한다.
COMPATIBLE_F1_COMMITS = {
    "e4748b29058dbf0bb7ee5994d0cda91de83e0a86",
    "721c7324292819f736669b73385045be6d3dbf8e",
    "561331093d10d121fc12eaca600392a7397db8a4",
    "06379dca8986a0425b84cfbf680ddba909d3a6a3",
}


def archive_run(output: Path, archive: Path, digest_dir: Path, epoch: int) -> str:
    temporary = archive.with_suffix(".tmp")
    # 공유 저장소에 올리기 전, 로컬에서 생성한 바이트로 복구용 해시를 계산한다.
    with TemporaryFile(dir=output.parent) as local:
        with ZipFile(local, "w") as bundle:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(output))
        local.seek(0)
        digest = hashlib.sha256()
        with temporary.open("xb") as target:
            while block := local.read(1024 * 1024):
                digest.update(block)
                target.write(block)
    checksum = digest.hexdigest()
    # 이전 epoch의 해시는 유지한다. 기록이 실패하면 기존 ZIP을 교체하지 않는다.
    digest_file = digest_dir / f"{epoch:04d}-{archive.name}.sha256"
    with digest_file.open("x", encoding="ascii") as saved:
        saved.write(checksum + "\n")
        saved.flush()
        os.fsync(saved.fileno())
    temporary.replace(archive)
    print(f"{archive} SHA-256: {checksum}", flush=True)
    return checksum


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
        compatible = (
            {"3419107644e553a2b749a23e46735923745f3ee6"}
            if expected["release"] == night_addon.RELEASE
            else COMPATIBLE_F1_COMMITS
        )
        if (
            record["status"] != "running"
            or record["environment"]["ultralytics"] != ultralytics.__version__
            or record["environment"]["device"] != expected["environment"]["device"]
            or record["source"]["dirty"]
            or expected["source"]["dirty"]
            or (
                record["source"] != expected["source"]
                and record["source"]["commit"] not in compatible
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
        "--digest-root",
        type=Path,
        help="private persistent hash directory, separate from backups (default: beside output)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="trusted epoch backup, or final.zip for status repair",
    )
    parser.add_argument(
        "--resume-sha256",
        type=archive_digest,
        help="ZIP SHA-256 saved independently by the producer (required with --resume)",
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
    parser.add_argument(
        "--night-addon",
        type=Path,
        help="verified v1.2 training addition directory",
    )
    args = parser.parse_args()
    if bool(args.resume) != bool(args.resume_sha256):
        parser.error("--resume and --resume-sha256 must be supplied together")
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
    try:
        checksum = args.resume_sha256
        with checked_run(
            run_root, args.resume, checksum, require_night=bool(args.night_addon)
        ) as (snapshot, final):
            if final is None:
                final, checksum = run_training(
                    parser, args, output, run_root / uuid4().hex[:12], snapshot
                )
            if args.result_file:
                with args.result_file.open("x", encoding="utf-8") as receipt:
                    json.dump(
                        {
                            "run_id": run_root.name,
                            "archive": str(final),
                            "archive_sha256": checksum,
                        },
                        receipt,
                    )
            print(final, flush=True)
    except Timeout as error:
        if Path(error.lock_file) != run_root / ".writer.lock":
            raise
        parser.exit(1, f"Another writer is active for {run_root}.\n")


def run_training(
    parser, args, output: Path, backup: Path, resume_snapshot: Path | None
) -> tuple[Path, str]:
    digest_root = (args.digest_root or output.parent / "roadeye-sha256").resolve()
    for other in (output, args.backup_root.resolve()):
        if digest_root.is_relative_to(other) or other.is_relative_to(digest_root):
            parser.error("--digest-root must be separate from output and --backup-root")
    digest_dir = digest_root / output.name / backup.name
    if digest_dir.resolve() != digest_dir:
        parser.error("unexpected link under --digest-root")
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
        "release": night_addon.RELEASE if args.night_addon else RELEASE_VERSION,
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
    if args.night_addon:
        record["addition_manifest_sha256"] = night_addon.MANIFEST_SHA256
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    digest_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    backup.mkdir(parents=True, exist_ok=False)
    (output / "intake.json").write_bytes(intake_bytes)
    print(f"Run {output.name}, backup: {backup}", flush=True)
    print(f"Private ZIP hashes: {digest_dir}", flush=True)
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
        archive_run(output, backup / "latest.zip", digest_dir, epoch)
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
            if args.night_addon:
                image_counts["train"] += night_addon.add_training_inputs(
                    args.night_addon, snapshot, names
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
            if resume_snapshot is not None:
                saved = restore_run(resume_snapshot, output, record)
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
                record["initial_source"] = saved.get("initial_source", saved["source"])
                record["resumed_from"] = {
                    "archive": args.resume.name,
                    "archive_sha256": args.resume_sha256,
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
        checksum = archive_run(output, backup / "final.zip", digest_dir, completed)
    except (Exception, KeyboardInterrupt) as error:
        if not (backup / "final.zip").is_file():
            record["error"] = f"{type(error).__name__}: {error}"
            save_status(
                "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            )
        raise
    write_json(backup / "status.json", record)
    print(f"best.pt SHA-256: {record['checkpoint_sha256']['best.pt']}")
    return backup / "final.zip", checksum


if __name__ == "__main__":
    main()
