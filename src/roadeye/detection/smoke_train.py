"""검수된 train/val로 YOLO11n을 예비 학습하고 실행 증거를 저장한다."""

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import YAML

from .config import load_config
from .dataset_intake import RELEASE_VERSION, sha256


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
    if sha256(config.weights) != config.weights_sha256:
        parser.error("initial weights checksum mismatch")

    report = json.loads(args.intake.read_bytes())
    data = report["dataset_yaml"]
    root = args.dataset.resolve()
    if (
        report["release"] != RELEASE_VERSION
        or report["errors"]
        or Path(data["path"]) != root
        or report["manifest_sha256"] != sha256(root / "manifest.csv")
        or report["image_counts"] != {"train": 1960, "val": 520, "test": 520}
        or config.mapping is None
        or config.mapping.version != RELEASE_VERSION
        or list(data["names"].values()) != config.mapping.project_names
    ):
        parser.error("intake report and training inputs do not match")
    data["names"] = {int(key): value for key, value in data["names"].items()}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime_yaml = output / "data.yaml"
    YAML.save(runtime_yaml, data)
    (output / "intake.json").write_bytes(args.intake.read_bytes())

    start = time.monotonic()
    model = YOLO(str(config.weights), task="detect")
    # macOS spawn workers cannot safely import the -m module as a script.
    workers = args.workers if args.device == "cuda:0" else 0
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
            "images": {
                split: report["image_counts"][split] for split in ("train", "val")
            },
        },
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "last_epoch_val_metrics": metrics,
        "checkpoint_sha256": {
            name: sha256(train / "weights" / name) for name in ("best.pt", "last.pt")
        },
    }
    path = output / "run.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
