"""고정 검증 예측에서 야간 모델 비교표와 박스 하단 오차를 재생성한다."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from roadeye.detection import night_addon
from roadeye.detection.dataset_intake import sha256
from roadeye.detection.evaluate import (
    coco_prediction,
    verified_val_export,
    write_csv,
    write_json,
)
from roadeye.detection.evaluation import (
    _evaluate,
    coco_index,
    evaluate_split,
    operating_matches,
    result_index,
)
from roadeye.detection.selection_evidence import PREDICTIONS_SHA256, RECORDS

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
    key = "f1-nms60" if folder.name == "final" else folder.name
    if (
        key in PREDICTIONS_SHA256
        and run["predictions_sha256"] != PREDICTIONS_SHA256[key]
    ):
        raise ValueError(f"{folder}: predictions differ from #19")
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


def check_candidate(run, setting):
    reference = "f1" if setting == "common" else "final"
    previous = json.loads((RECORDS / f"{reference}-run.json").read_bytes())
    for key in (
        "release",
        "manifest_sha256",
        "split",
        "processed",
        "evaluation",
        "packages",
    ):
        if run[key] != previous[key]:
            raise ValueError(f"candidate differs in {key}")
    for key in ("detector.py", "evaluation.py"):
        if run["code"]["source_sha256"][key] != previous["code"]["source_sha256"][key]:
            raise ValueError(f"candidate differs in {key}")
    training = json.loads((LOGS / "training.json").read_bytes())
    night_addon.check_addition(training)
    if (
        training["release"] != night_addon.RELEASE
        or training["manifest_sha256"] != previous["manifest_sha256"]
        or training["status"] not in {"completed", "early_stopped"}
    ):
        raise ValueError("expected completed v1.2 night training")
    expected = {
        **previous["config"],
        "weights": "f2-best.pt",
        "weights_sha256": training["checkpoint_sha256"]["best.pt"],
    }
    if (
        run["config"] != expected
        or expected["weights_sha256"] == previous["config"]["weights_sha256"]
    ):
        raise ValueError("candidate checkpoint or settings differ")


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

    identity = {
        "split": "val",
        "model": model,
        "setting": setting,
        "imgsz": config["imgsz"],
        "nms": config["nms_iou"],
        "conf": conf,
    }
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


def case_keys(gt, first, second):
    """장면·클래스마다 TP가 늘거나 줄어든 첫 프레임과 변화 프레임 수를 남긴다."""
    images = sorted(
        (img for img in gt.imgs.values() if img["light_condition"] == "night"),
        key=lambda i: (i["scene_group"], i["sequence_frame_number"], i["sample_id"]),
    )
    counts = Counter()
    selected = {}
    for image in images:
        change = Counter()
        for obj in gt.imgToAnns[image["id"]]:
            change[obj["category_id"]] += (obj["id"] in second) - (obj["id"] in first)
        for cid, category in gt.cats.items():
            direction = (
                "gain" if change[cid] > 0 else ("loss" if change[cid] < 0 else "tie")
            )
            key = image["scene_group"], category["name"], direction
            counts[key] += 1
            selected.setdefault(key, image["id"])
    rows = []
    for scene in sorted({i["scene_group"] for i in images}):
        for category in gt.cats.values():
            for direction in ("gain", "loss", "tie"):
                key = scene, category["name"], direction
                example = selected.get(key) if direction != "tie" else None
                rows.append(
                    {
                        "scene_group": scene,
                        "class_name": category["name"],
                        "direction": direction,
                        "frames": counts[key],
                        "image_id": example,
                        "sample_id": gt.imgs[example]["sample_id"] if example else None,
                    }
                )
    return rows


def box_record(a):
    x, y, w, h = a["bbox"]
    obj = {"class_id": a["category_id"], "bbox_xyxy": [x, y, x + w, y + h]}
    if "score" in a:
        obj.update(pred_id=a["id"], confidence=a["score"])
    else:
        obj.update(gt_id=a["id"])
    return obj


def draw_samples(gt, operating, dataset, out):
    from roadeye.detection.dataset_intake import MANIFEST_SHA256, csv_rows, read_sample
    from scripts.issue_19.draw_cases import NAMES, panel

    manifest = (dataset / "manifest.csv").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("unexpected manifest")
    rows = {r["sample_id"]: r for r in csv_rows(manifest) if r["split"] == "val"}
    names = {str(i): v for i, v in enumerate(NAMES)}
    keys = case_keys(gt, operating["F1"][1], operating["F2"][1])
    table(out / "case-counts.csv", keys)
    samples = sorted({r["image_id"] for r in keys if r["image_id"] is not None})
    cases = []
    overlays = out / "overlays"
    overlays.mkdir()
    for idx in samples:
        img = gt.imgs[idx]
        sample = img["sample_id"]
        frame, _ = read_sample(dataset, rows[sample], names)
        truth = [box_record(a) for a in gt.imgToAnns[idx]]
        boxes = {"GT": truth}
        for model, (dt, matches) in operating.items():
            boxes[model] = [box_record(a) for a in dt.imgToAnns[idx]]
            for obj in truth:
                obj[model + "_pred_id"] = matches.get(obj["gt_id"])
        cases.append({**img, "boxes": boxes})
        drawing = np.hstack(
            [panel(frame, k + "  |  " + sample, v) for k, v in boxes.items()]
        )
        if not cv2.imwrite(str(overlays / (sample + ".png")), drawing):
            raise OSError(sample)
    write_json(out / "cases.json", cases)


def differences(rows):
    keys = ("setting", "group", "class_id")
    baseline = {
        tuple(row[k] for k in keys): row for row in rows if row["model"] == "F1"
    }
    results = []
    for row in rows:
        if row["model"] != "F2":
            continue
        base = baseline[tuple(row[k] for k in keys)]
        change = {
            k: row[k]
            for k in (
                "split",
                "setting",
                "conf",
                "nms",
                "group",
                "images",
                "scenes",
                "class_name",
                "gt_images",
                "gt_scenes",
                "gt",
            )
        }
        for k in ("tp", "fp", "fn", "fp_per_image"):
            change[k + "_delta"] = row[k] - base[k]
        for k in ("precision", "recall", "ap50", "ap50_95", "map50", "map50_95"):
            change[k + "_pp"] = (
                None if row[k] is None or base[k] is None else (row[k] - base[k]) * 100
            )
        results.append(change)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="#19 실행 폴더")
    parser.add_argument("output", type=Path, help="새 출력 폴더")
    parser.add_argument(
        "--candidate", type=Path, help="f2-common과 f2-operating 결과 상위 폴더"
    )
    parser.add_argument("--dataset", type=Path, help="원본 사례를 그릴 v1.1 루트")
    args = parser.parse_args()
    if bool(args.candidate) != bool(args.dataset):
        parser.error("--candidate and --dataset must be supplied together")
    operating = {}
    rows, scenes = [], []
    runs = [
        ("B0", "common", "b0"),
        ("F1", "common", "f1"),
        ("F1", "operating", "final"),
    ]
    if args.candidate:
        runs.extend(
            [("F2", "common", "f2-common"), ("F2", "operating", "f2-operating")]
        )
    for model, setting, name in runs:
        root, logs = (
            (args.candidate, LOGS) if model == "F2" else (args.previous, RECORDS)
        )
        gt, predictions, run = read_run(root / name, logs / f"{name}-run.json")
        if model == "F2":
            check_candidate(run, setting)
        result, by_scene, dt, matches = summarize(
            gt, predictions, model, setting, run["config"]
        )
        if setting == "operating":
            operating[model] = dt, matches
        rows.extend(result)
        scenes.extend(by_scene)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "results"
        out.mkdir()
        table(out / "metrics.csv", rows)
        table(out / "scenes.csv", scenes)
        if args.candidate:
            table(out / "changes.csv", differences(rows))
            draw_samples(gt, operating, args.dataset, out)
        out.rename(args.output)


if __name__ == "__main__":
    main()
