"""고정 검증 예측에서 야간 모델 비교표와 박스 하단 오차를 재생성한다."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from roadeye.detection.dataset_intake import sha256
from roadeye.detection.evaluate import coco_prediction, verified_val_export, write_csv
from roadeye.detection.evaluation import (
    _evaluate,
    coco_index,
    evaluate_split,
    operating_matches,
    result_index,
)
from roadeye.detection.selection_evidence import RECORDS

LOGS = RECORDS.parent / "night-selection"
IMAGE_IDS_SHA = "c8af90038087bfbcd73064f7c9cb66f7b74ad889a4d5f59b2aa440b4ae105056"


def read_run(folder: Path, record: Path):
    """원본 JSONL을 저장소의 실행 해시와 대조한 뒤 그 바이트로만 계산한다."""
    run = json.loads(record.read_bytes())
    gt = coco_index(**json.loads(verified_val_export(folder)))
    if sha256(folder / "image_ids.csv") != IMAGE_IDS_SHA:
        raise ValueError(f"{folder}: unexpected image list")
    raw = (folder / "predictions.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != run["predictions_sha256"]:
        raise ValueError(f"{folder}: unexpected predictions")
    records = [json.loads(line) for line in raw.splitlines()]
    detections = []
    for row, image in zip(records, gt.dataset["images"], strict=True):
        if (row["image_id"], row["sample_id"], row["status"]) != (
            image["id"],
            image["sample_id"],
            "ok",
        ):
            raise ValueError(f"{folder}: inconsistent image {image['id']}")
        detections.extend(
            coco_prediction(image["id"], obj) for obj in row["detections"]
        )
    if len(detections) != run["detections"] or run["split"] != "val":
        raise ValueError(f"{folder}: inconsistent run")
    return gt, detections, run


def bottom_offset(truth, predicted):
    """COCO xywh로부터 하단 중심의 예측−정답 (dx, dy)를 원본 px로 계산한다."""
    x, y, w, h = truth
    px, py, pw, ph = predicted
    return px + pw / 2 - (x + w / 2), py + ph - (y + h)


def summarize(gt, predictions, model, setting, config):
    conf = config["conf"]
    metrics, _, _ = evaluate_split(gt, predictions, conf, collect_errors=False)
    dt = result_index(gt, [d for d in predictions if d["score"] > conf])
    matching = _evaluate(gt, dt, sorted(gt.imgs), operating=True)
    errors = defaultdict(list)
    counts = defaultdict(Counter)
    matches = {}
    for image_id, truth, pred in operating_matches(matching):
        image = gt.imgs[image_id]
        obj = gt.anns[truth] if truth else dt.anns[pred]
        cid = obj["category_id"]
        outcome = "tp" if truth and pred else ("fn" if truth else "fp")
        counts[image["scene_group"], cid][outcome] += 1
        if outcome == "tp":
            matches[truth] = pred
            offset = bottom_offset(obj["bbox"], dt.anns[pred]["bbox"])
            for group in ("all", image["light_condition"]):
                errors[group, cid].append(offset)

    identity = dict(
        split="val",
        model=model,
        setting=setting,
        imgsz=config["imgsz"],
        nms=config["nms_iou"],
        conf=conf,
    )
    rows = []
    for group, result in metrics.items():
        for item in result["classes"]:
            offsets = errors[group, item["class_id"]]
            if len(offsets) != item["tp"]:
                raise ValueError("bottom error denominator differs from TP")
            dx, dy = np.array(offsets).reshape(-1, 2).T
            rows.append(
                {
                    **identity,
                    "group": group,
                    "images": result["images"],
                    "scenes": result["scenes"],
                    "map50": result["map50"],
                    "map50_95": result["map50_95"],
                    **item,
                    "fp_per_image": item["fp"] / result["images"],
                    "bottom_mae_x_px": np.abs(dx).mean() if offsets else None,
                    "bottom_mae_y_px": np.abs(dy).mean() if offsets else None,
                    "bottom_distance_p95_px": np.percentile(np.hypot(dx, dy), 95)
                    if offsets
                    else None,
                }
            )
    scenes = []
    by_scene = defaultdict(list)
    for image in gt.imgs.values():
        by_scene[image["scene_group"]].append(image)
    for scene, images in sorted(by_scene.items()):
        for cid, category in gt.cats.items():
            c = counts[scene, cid]
            support = c["tp"] + c["fn"]
            scenes.append(
                {
                    **identity,
                    "group": images[0]["light_condition"],
                    "scene_group": scene,
                    "source_video_id": images[0]["source_video_id"],
                    "images": len(images),
                    "class_name": category["name"],
                    "gt": support,
                    "tp": c["tp"],
                    "fp": c["fp"],
                    "fn": c["fn"],
                    "recall": c["tp"] / support if support else None,
                    "fp_per_image": c["fp"] / len(images),
                }
            )
    return rows, scenes, dt, matches


def table(path, rows):
    write_csv(
        path, [{k: "N/A" if v is None else v for k, v in r.items()} for r in rows]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="#19 실행 폴더")
    parser.add_argument("output", type=Path, help="새 출력 폴더")
    args = parser.parse_args()
    rows, scenes = [], []
    for model, setting, name in (
        ("B0", "common", "b0"),
        ("F1", "common", "f1"),
        ("F1", "operating", "final"),
    ):
        gt, predictions, run = read_run(
            args.previous / name, RECORDS / f"{name}-run.json"
        )
        result, by_scene, _, _ = summarize(
            gt, predictions, model, setting, run["config"]
        )
        rows.extend(result)
        scenes.extend(by_scene)
    args.output.mkdir(exist_ok=False, parents=True)
    table(args.output / "metrics.csv", rows)
    table(args.output / "scenes.csv", scenes)


if __name__ == "__main__":
    main()
