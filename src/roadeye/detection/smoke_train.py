"""검수된 train/val로 YOLO11n을 예비 학습하고 실행 증거를 저장한다."""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import YAML

from .checkpoint import verified_checkpoint
from .config import load_config
from .dataset_intake import (
    MANIFEST_SHA256,
    RELEASE_VERSION,
    csv_rows,
    dataset_yaml,
    sha256,
)


def prepare_training_data(
    root: Path, report: dict, project_names: list[str], snapshot: Path
) -> tuple[dict, dict[str, int]]:
    """고정 manifest에서 학습에 쓸 파일만 복사하고 복사본의 해시를 확인한다."""
    manifest = (root / "manifest.csv").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("manifest differs from the fixed v1.1 export")

    names = {str(i): name for i, name in enumerate(project_names)}
    data = dataset_yaml(root, names)
    rows = csv_rows(manifest)
    counts = Counter(row["split"] for row in rows)
    if (
        report["release"] != RELEASE_VERSION
        or report["errors"] != []
        or report["manifest_sha256"] != MANIFEST_SHA256
        or report["image_counts"] != counts
        or report["dataset_yaml"] != {**data, "names": names}
    ):
        raise ValueError("intake report and training inputs do not match")

    training_counts = {split: counts[split] for split in ("train", "val")}
    for split in training_counts:
        for directory in ("images", "labels"):
            (snapshot / directory / split).mkdir(parents=True)
    for row in rows:
        if row["split"] not in training_counts:
            continue
        for filename, checksum in (
            (row["exported_image"], row["sha256"]),
            (row["exported_label"], row["exported_label_sha256"]),
        ):
            target = snapshot / filename
            shutil.copyfile(root / filename, target)
            if sha256(target) != checksum:
                raise ValueError(f"training input checksum mismatch: {filename}")

    return data, training_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/detection.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "mps"), default="cuda:0")
    parser.add_argument("--epochs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 0:
        parser.error("--batch must be positive and --workers cannot be negative")

    if args.device == "cuda:0":
        if not torch.cuda.is_available():
            parser.exit(1, "CUDA GPU unavailable in this runtime.\n")
        gpu = torch.cuda.get_device_name(0)
    else:
        if not torch.backends.mps.is_available():
            parser.exit(1, "MPS unavailable on this Mac.\n")
        gpu = platform.machine()

    config = load_config(args.config)
    if config.model_kind != "coco" or config.weights.name != "yolo11n.pt":
        parser.error("use the original COCO yolo11n.pt configuration")
    if config.mapping is None or config.mapping.version != RELEASE_VERSION:
        parser.error("use the approved v1.1 class mapping")

    intake_bytes = args.intake.read_bytes()
    report = json.loads(intake_bytes)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # macOS spawn workers cannot safely import the -m module as a script.
    workers = args.workers if args.device == "cuda:0" else 0
    with (
        TemporaryDirectory(dir=output.parent, prefix="roadeye-train-") as directory,
        verified_checkpoint(config.weights, config.weights_sha256) as checkpoint,
    ):
        snapshot = Path(directory)
        data, image_counts = prepare_training_data(
            args.dataset.resolve(), report, config.mapping.project_names, snapshot
        )
        output.mkdir(exist_ok=False)
        YAML.save(output / "data.yaml", data)
        runtime_yaml = snapshot / "data.yaml"
        YAML.save(
            runtime_yaml,
            {
                "path": str(snapshot),
                "train": data["train"],
                "val": data["val"],
                "names": data["names"],
            },
        )
        (output / "intake.json").write_bytes(intake_bytes)
        start = time.monotonic()
        model = YOLO(str(checkpoint), task="detect")
        model.train(
            data=str(runtime_yaml),
            device=args.device,
            epochs=args.epochs,
            imgsz=config.imgsz,
            batch=args.batch,
            workers=workers,
            seed=0,
            deterministic=True,
            cache=False,
            val=True,
            split="val",
            plots=False,
            save=True,
            project=str(output),
            name="train",
            exist_ok=False,
        )

    train = output / "train"
    with (train / "results.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        rows = [{key.strip(): value for key, value in row.items()} for row in reader]
    if [int(row["epoch"]) for row in rows] != list(range(1, args.epochs + 1)):
        raise RuntimeError("training log does not contain all requested epochs")
    metric_names = ("precision", "recall", "mAP50", "mAP50-95")
    metrics = {key: float(rows[-1][f"metrics/{key}(B)"]) for key in metric_names}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError("non-finite validation metrics")

    result = {
        "release": report["release"],
        "manifest_sha256": report["manifest_sha256"],
        "initial_weights_sha256": config.weights_sha256,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "device": args.device,
        "gpu": gpu,
        "cuda": torch.version.cuda,
        "training": {
            "epochs": args.epochs,
            "imgsz": config.imgsz,
            "batch": args.batch,
            "workers": workers,
            "seed": 0,
            "images": image_counts,
        },
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "last_epoch_val_metrics": metrics,
        "checkpoint_sha256": {
            name: sha256(train / "weights" / name) for name in ("best.pt", "last.pt")
        },
    }
    path = output / "run.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("best.pt SHA-256:", result["checkpoint_sha256"]["best.pt"])
    print(path)


if __name__ == "__main__":
    main()
