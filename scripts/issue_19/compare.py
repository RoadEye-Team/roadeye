"""고정 v1.1 검증 실행에서 공통 비교표·운영점·장면별 오류 수를 재생성한다."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from pycocotools.coco import COCO

from roadeye.detection.config import load_config
from roadeye.detection.dataset_intake import MANIFEST_SHA256, RELEASE_VERSION, sha256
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

THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
COMMON_CONF = 0.25
METRICS = ("precision", "recall", "ap50", "ap50_95")


def load(folder, filename):
    return json.loads((folder / filename).read_text())


def counts(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def operating_rows(gt, detections, conf):
    op = result_index(gt, [obj for obj in detections if obj["score"] > conf])
    matching = _evaluate(gt, op, sorted(gt.imgs), operating=True)
    totals = defaultdict(Counter)
    for image_id, gt_id, dt_id in operating_matches(matching):
        ann = gt.anns[gt_id] if gt_id else op.anns[dt_id]
        outcome = "tp" if gt_id and dt_id else ("fp" if dt_id else "fn")
        totals[gt.imgs[image_id]["scene_group"], ann["category_id"]][outcome] += 1
    by_class = defaultdict(Counter)
    scenes = []
    for (scene, cid), values in sorted(totals.items()):
        by_class[cid].update(values)
        scenes.append(
            {
                "scene_group": scene,
                "class": gt.cats[cid]["name"],
                **counts(values["tp"], values["fp"], values["fn"]),
            }
        )
    return {
        gt.cats[cid]["name"]: counts(v["tp"], v["fp"], v["fn"])
        for cid, v in sorted(by_class.items())
    }, scenes


def check_inputs(folder, common, ref, expected, nms):
    run = load(folder, "run.json")
    for key in (
        "release",
        "split",
        "manifest_sha256",
        "intake_sha256",
        "evaluation",
        "packages",
        "python",
        "platform",
        "processed",
    ):
        if run[key] != ref[key]:
            raise ValueError(f"{folder}: incompatible {key}")
    if folder != common:
        verified_val_export(folder)
        if sha256(folder / "image_ids.csv") != sha256(common / "image_ids.csv"):
            raise ValueError(f"{folder}: incompatible image_ids.csv")
    for name in ("detector.py", "evaluate.py", "evaluation.py"):
        if run["code"]["source_sha256"][name] != ref["code"]["source_sha256"][name]:
            raise ValueError(f"{folder}: incompatible {name}")
    cfg = run["config"]
    fixed = {
        "device": "cpu",
        "imgsz": 640,
        "conf": COMMON_CONF,
        "nms_iou": nms,
        "model_kind": expected.model_kind,
        "weights_sha256": expected.weights_sha256,
    }
    if any(cfg[key] != value for key, value in fixed.items()):
        raise ValueError(f"{folder}: unexpected comparison config")
    if cfg["mapping"] != asdict(expected.mapping):
        raise ValueError(f"{folder}: unexpected project mapping")
    if (
        run["split"],
        run["processed"],
        run["release"],
        run["manifest_sha256"],
        run["evaluation"]["ap_conf"],
    ) != ("val", 520, RELEASE_VERSION, MANIFEST_SHA256, 0.001):
        raise ValueError(f"{folder}: unexpected evaluation inputs")
    return run


def verified_predictions(folder: Path, run: dict, gt: COCO) -> list[dict]:
    """실행 해시를 대조한 원본에서 AP와 운영점에 공통으로 쓸 예측을 복원한다."""
    raw = (folder / "predictions.jsonl").read_bytes()
    if run["predictions_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"{folder}: invalid raw predictions")
    remaining = set(gt.imgs)
    predictions = []
    for line in raw.splitlines():
        record = json.loads(line)
        image_id = record["image_id"]
        if (
            image_id not in remaining
            or record["sample_id"] != gt.imgs[image_id]["sample_id"]
            or record["status"] != "ok"
        ):
            raise ValueError(
                f"{folder}: unexpected prediction record for image {image_id}"
            )
        remaining.remove(image_id)
        predictions.extend(
            coco_prediction(image_id, obj) for obj in record["detections"]
        )
    if (
        remaining
        or len(gt.imgs) != run["processed"]
        or len(predictions) != run["detections"]
    ):
        raise ValueError(f"{folder}: prediction counts differ from the validation run")
    return predictions


def comparison(b0, f1):
    rows = []
    for group, base in b0.items():
        trained = f1[group]
        for m in ("map50", "map50_95"):
            a, b = base[m], trained[m]
            rows.append(
                {
                    "group": group,
                    "class": "all",
                    "metric": m,
                    "images": base["images"],
                    "scenes": base["scenes"],
                    "gt": base["gt"],
                    "B0": a,
                    "F1": b,
                    "delta_pp": (b - a) * 100,
                }
            )
        for first, second in zip(base["classes"], trained["classes"], strict=True):
            if (
                first["class_name"] != second["class_name"]
                or first["gt"] != second["gt"]
            ):
                raise ValueError("class or support mismatch")
            for m in METRICS:
                a, b = first[m], second[m]
                rows.append(
                    {
                        "group": group,
                        "class": first["class_name"],
                        "metric": m,
                        "images": first["gt_images"],
                        "scenes": first["gt_scenes"],
                        "gt": first["gt"],
                        "B0": a,
                        "F1": b,
                        "delta_pp": (b - a) * 100
                        if a is not None and b is not None
                        else None,
                    }
                )
    return rows


def choose_model(metrics, mac):
    def ranking(name):
        common = metrics[name]["all"]
        pedestrian = next(
            c for c in common["classes"] if c["class_name"] == "pedestrian"
        )
        return common["map50_95"], pedestrian["recall"], -mac["summary"][name]["p95_ms"]

    return max(metrics, key=ranking)


def choose_operating_point(grid, winner):
    reference = next(
        row
        for row in grid
        if (row["model"], row["nms"], row["conf"]) == (winner, 0.70, COMMON_CONF)
    )
    eligible = [
        r
        for r in grid
        if r["model"] == winner
        and r["pedestrian_recall"] >= reference["pedestrian_recall"]
    ]
    return min(
        eligible,
        key=lambda r: (
            -r["macro_f1"],
            r["fp"],
            abs(r["nms"] - 0.7),
            r["nms"],
            r["conf"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="b0, f1, f1-nms60, f1-nms80 평가 폴더의 상위 경로"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.root / "b0"
    ref = load(base, "run.json")
    gt = coco_index(**json.loads(verified_val_export(base)))
    grid, class_grid, scene_rows = [], [], []
    configs = Path(__file__).resolve().parents[2] / "configs"
    expected_configs = {
        "B0": load_config(configs / "detection.toml"),
        "F1": load_config(configs / "detection-f1-common.toml"),
    }
    metrics = {}
    candidates = []
    mac = load(args.root, "mac.json")
    for name, cfg in expected_configs.items():
        if mac["configs"][name] != {**asdict(cfg), "weights": cfg.weights.name}:
            raise ValueError(f"{name}: unexpected benchmark config")
        folder = args.root / name.lower()
        run = check_inputs(folder, base, ref, cfg, 0.70)
        detections = verified_predictions(folder, run, gt)
        metrics[name], _, _ = evaluate_split(
            gt, detections, COMMON_CONF, collect_errors=False
        )
        candidates.append((name, 0.70, detections))
    winner = choose_model(metrics, mac)
    for nms in (0.60, 0.80):
        folder = args.root / f"{winner.lower()}-nms{round(nms * 100)}"
        run = check_inputs(folder, base, ref, expected_configs[winner], nms)
        detections = verified_predictions(folder, run, gt)
        candidates.append((winner, nms, detections))
    for name, nms, detections in candidates:
        for conf in THRESHOLDS:
            key = {"model": name, "nms": nms, "conf": conf}
            by_class, scenes = operating_rows(gt, detections, conf)
            if nms == 0.70 and conf == COMMON_CONF:
                scene_rows.extend({**key, **s} for s in scenes)
            class_grid.extend({**key, "class": c, **v} for c, v in by_class.items())
            tp, fp, fn = (
                sum(v[k] for v in by_class.values()) for k in ("tp", "fp", "fn")
            )
            macro_f1 = sum(
                2 * v["tp"] / (2 * v["tp"] + v["fp"] + v["fn"])
                for v in by_class.values()
            ) / len(gt.cats)
            grid.append(
                {
                    **key,
                    **counts(tp, fp, fn),
                    "macro_f1": macro_f1,
                    "pedestrian_recall": by_class["pedestrian"]["recall"],
                }
            )
    selected = choose_operating_point(grid, winner)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(
        args.output / "comparison.csv",
        comparison(metrics["B0"], metrics["F1"]),
    )
    write_csv(args.output / "thresholds.csv", grid)
    write_csv(args.output / "threshold-classes.csv", class_grid)
    write_csv(args.output / "scenes.csv", scene_rows)
    write_json(args.output / "selected.json", selected)


if __name__ == "__main__":
    main()
