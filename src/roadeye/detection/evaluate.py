"""고정 v1.1 검증분 또는 시험분을 기존 프레임 탐지기로 평가한다."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

import cv2

from .config import MultiPassConfig, load_config
from .contract import Detection
from .dataset_intake import (
    RELEASE_VERSION,
    YoloBox,
    read_sample,
    sha256,
    verified_manifest,
)
from .detector import INFERENCE_MAX_DET, ObjectDetector
from .evaluation import AP_MAX_DETS, MATCH_IOU, coco_index, evaluate_split

# 고정 v1.1 manifest의 val PNG·TXT를 검증해 재생성한 COCO 정답 (UTF-8, LF).
VAL_GROUND_TRUTH_SHA256 = (
    "4bb4de0d2b35b746e8204282076d44830f7cb33d6aae1c09111fcab2ad63aecb"
)


def verified_val_export(folder: Path) -> bytes:
    """v1.1 검증 정답의 해시를 확인하고 대조에 사용한 바이트를 반환한다."""
    path = folder / "ground_truth.coco.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != VAL_GROUND_TRUTH_SHA256:
        raise ValueError(f"{path}: differs from the fixed v1.1 val ground truth")
    return raw


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def image_map(rows: list[dict], split: str) -> list[dict]:
    """고정 manifest의 1부터 시작하는 행 번호를 분할과 무관한 COCO ID로 쓴다."""
    result = []
    seen = set()
    for image_id, row in enumerate(rows, 1):
        sample_id = row["sample_id"]
        if not sample_id or sample_id in seen:
            raise ValueError(f"missing or duplicate sample_id: {sample_id!r}")
        seen.add(sample_id)
        if row["split"] == split:
            result.append(
                {
                    "id": image_id,
                    "sample_id": sample_id,
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "file_name": row["exported_image"],
                    "label_file": row["exported_label"],
                    "split": split,
                    "source_video_id": row["source_video_id"],
                    "scene_group": row["scene_group"],
                    "sequence_frame_number": int(row["sequence_frame_number"]),
                    "light_condition": row["light_condition"],
                }
            )
    if not result:
        raise ValueError(f"no manifest images in {split}")
    return result


def annotation(image: dict, box: YoloBox, annotation_id: int) -> dict:
    cid, cx, cy, bw, bh = box
    w, h = image["width"], image["height"]
    x1, y1 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
    x2, y2 = min(w, (cx + bw / 2) * w), min(h, (cy + bh / 2) * h)
    return {
        "id": annotation_id,
        "image_id": image["id"],
        "category_id": int(cid),
        "bbox": [x1, y1, x2 - x1, y2 - y1],
        "area": (x2 - x1) * (y2 - y1),
        "iscrowd": 0,
    }


def coco_prediction(image_id: int, detection: Detection) -> dict:
    x1, y1, x2, y2 = detection["bbox_xyxy"]
    return {
        "image_id": image_id,
        "category_id": detection["class_id"],
        "score": detection["confidence"],
        "bbox": [x1, y1, x2 - x1, y2 - y1],
    }


def collect_predictions(root, rows, images, names, detector, floor, output):
    annotations, predictions = [], []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for image in images:
            key = {"image_id": image["id"], "sample_id": image["sample_id"]}
            try:
                frame, boxes = read_sample(root, rows[image["id"] - 1], names)
                detections = detector.detect(frame, conf=floor)
                for box in boxes:
                    annotations.append(annotation(image, box, len(annotations) + 1))
                predictions.extend(
                    coco_prediction(image["id"], obj) for obj in detections
                )
                record = {**key, "status": "ok", "detections": detections}
            except Exception as exc:
                stream.write(
                    json.dumps({**key, "status": "error", "error": str(exc)}) + "\n"
                )
                raise RuntimeError(f"{image['sample_id']}: {exc}") from exc
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    return annotations, predictions


def save_figures(output, dataset, rows, names, gt, diagnostics, errors):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6, 5), layout="constrained")
    axes = figure.subplots()
    for name, precision in diagnostics["pr50"].items():
        axes.step(diagnostics["recall"], precision, where="post", label=name)
    axes.set(
        xlabel="Recall",
        ylabel="Interpolated precision",
        title="COCO PR at IoU 0.50",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    if diagnostics["pr50"]:
        axes.legend()
    figure.savefig(output / "pr50.png", dpi=140)

    by_image = defaultdict(list)
    for image_id, outcome, ann in errors:
        by_image[image_id].append((outcome, ann))
    sampled_light = set()
    for image_id in sorted(by_image):
        image = gt.imgs[image_id]
        light = image["light_condition"]
        if light in sampled_light:
            continue
        sampled_light.add(light)
        frame, _ = read_sample(dataset, rows[image_id - 1], names)
        for outcome, ann in by_image[image_id]:
            x, y, w, h = ann["bbox"]
            color = (60, 60, 240) if outcome == "fp" else (0, 220, 240)
            cv2.rectangle(
                frame, (round(x), round(y)), (round(x + w), round(y + h)), color, 2
            )
            label = f"{outcome.upper()} {gt.cats[ann['category_id']]['name']}"
            cv2.putText(
                frame,
                label,
                (round(x), max(15, round(y) - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        path = output / f"error-{light}-{image['sample_id']}.jpg"
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"cannot write {path}")


def code_version():
    directory = Path(__file__).resolve().parent
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "git_head": revision,
        "source_sha256": {p.name: sha256(p) for p in sorted(directory.glob("*.py"))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/detection.toml"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--figures",
        action="store_true",
        help="PR 곡선과 조명별 오류 사례 이미지를 저장한다.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if not config.mapping or config.mapping.version != RELEASE_VERSION:
        parser.error("use the v1.1 class mapping")
    operating_conf = (
        config.operating_conf if isinstance(config, MultiPassConfig) else config.conf
    )
    minimum = (
        min(operating_conf.values())
        if isinstance(operating_conf, dict)
        else operating_conf
    )
    if not 0 <= args.ap_conf <= minimum:
        parser.error("--ap-conf must be between zero and the operating confidence")
    intake = args.intake.read_bytes()
    report = json.loads(intake)
    data, rows = verified_manifest(args.dataset, report, config.mapping.project_names)
    images = image_map(rows, args.split)
    names = {str(cid): name for cid, name in data["names"].items()}
    categories = [
        {"id": cid, "name": name} for cid, name in sorted(data["names"].items())
    ]
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    model = ObjectDetector(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = Path(
        mkdtemp(prefix=f".{args.output.name}.partial-", dir=args.output.parent)
    )
    print(f"Working directory: {output}", file=sys.stderr)
    write_csv(
        output / "image_ids.csv",
        [
            {"image_id": i["id"], **{k: v for k, v in i.items() if k != "id"}}
            for i in images
        ],
    )
    annotations, predictions = collect_predictions(
        args.dataset, rows, images, names, model, args.ap_conf, output
    )
    gt = coco_index(images, categories, annotations)
    write_json(output / "ground_truth.coco.json", gt.dataset)
    write_json(output / "predictions.coco.json", predictions)
    metrics, diagnostics, errors = evaluate_split(
        gt, predictions, operating_conf, collect_errors=args.figures
    )
    totals = {str(c["class_id"]): c["gt"] for c in metrics["all"]["classes"]}
    if (
        totals != report["class_box_counts"][args.split]
        or metrics["all"]["scenes"] != report["scene_counts"][args.split]
    ):
        raise ValueError("GT or scene counts differ from intake")
    write_json(output / "diagnostics.json", diagnostics)
    labels = diagnostics["labels"]
    write_csv(
        output / "confusion.csv",
        [
            {"ground_truth": name, **dict(zip(labels, row, strict=True))}
            for name, row in zip(
                labels, diagnostics["confusion_gt_by_prediction"], strict=True
            )
        ],
    )
    packages = [
        "ultralytics",
        "torch",
        "torchvision",
        "opencv-python",
        "numpy",
        "pycocotools",
    ]
    if args.figures:
        save_figures(output, args.dataset, rows, names, gt, diagnostics, errors)
        packages.append("matplotlib")
    write_json(output / "metrics.json", metrics)
    write_csv(
        output / "metrics.csv",
        [
            {
                "group": group,
                "images": result["images"],
                "scenes": result["scenes"],
                "map50": result["map50"],
                "map50_95": result["map50_95"],
                **item,
            }
            for group, result in metrics.items()
            for item in result["classes"]
        ],
    )
    write_json(
        output / "run.json",
        {
            "command": ["python", "-m", "roadeye.detection.evaluate", *sys.argv[1:]],
            "code": code_version(),
            "release": RELEASE_VERSION,
            "split": args.split,
            "manifest_sha256": report["manifest_sha256"],
            "intake_sha256": hashlib.sha256(intake).hexdigest(),
            "config": {**asdict(config), "weights": config.weights.name},
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {p: version(p) for p in packages},
            "evaluation": {
                "ap_conf": args.ap_conf,
                "precision": "FP32",
                "inference_max_det": INFERENCE_MAX_DET,
                "ap_max_dets": AP_MAX_DETS,
                "ap_iou": [round(0.5 + i * 0.05, 2) for i in range(10)],
                "area": "all",
                "operating_match_iou": MATCH_IOU,
                "operating_max_det": INFERENCE_MAX_DET,
            },
            "processed": len(images),
            "detections": len(predictions),
            "predictions_sha256": sha256(output / "predictions.jsonl"),
        },
    )
    output.rename(args.output)
    print(args.output / "run.json")


if __name__ == "__main__":
    main()
