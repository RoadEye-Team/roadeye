"""프로젝트 4종의 COCO bbox AP와 고정 운영점의 P/R을 집계한다."""

from collections import Counter

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .detector import INFERENCE_MAX_DET

AP_MAX_DETS = [1, 10, 100]
MATCH_IOU = 0.5


def coco_index(
    images: list[dict], categories: list[dict], annotations: list[dict]
) -> COCO:
    coco = COCO()
    coco.dataset = {
        "images": images,
        "categories": categories,
        "annotations": annotations,
    }
    coco.createIndex()
    return coco


def result_index(gt: COCO, detections: list[dict]) -> COCO:
    if detections:
        # loadRes assigns annotation IDs in place; each index owns its records.
        return gt.loadRes([dict(d) for d in detections])
    return coco_index(gt.dataset["images"], gt.dataset["categories"], [])


def _evaluate(gt, dt, ids, *, operating=False, use_categories=True):
    evaluator = COCOeval(gt, dt, "bbox")
    p = evaluator.params
    p.imgIds = ids
    p.areaRng = [p.areaRng[p.areaRngLbl.index("all")]]
    p.areaRngLbl = ["all"]
    p.useCats = int(use_categories)
    if operating:
        p.iouThrs = np.array([MATCH_IOU])
        p.maxDets = [INFERENCE_MAX_DET]
    else:
        p.maxDets = AP_MAX_DETS.copy()
    evaluator.evaluate()
    if not operating:
        evaluator.accumulate()
    return evaluator


def _mean_valid(values):
    values = np.asarray(values)
    valid = values[values >= 0]
    return float(valid.mean()) if valid.size else None


def operating_matches(evaluator: COCOeval):
    """COCOeval의 ignore 처리 후 (image_id, GT ID, 예측 ID)를 반환한다. 0은 미매칭."""
    for record in evaluator.evalImgs:
        if record is None:
            continue
        image_id = int(record["image_id"])
        for dt_id, gt_id, ignore in zip(
            record["dtIds"], record["dtMatches"][0], record["dtIgnore"][0], strict=True
        ):
            if not ignore:
                yield image_id, int(gt_id), dt_id
        for gt_id, dt_id, ignore in zip(
            record["gtIds"], record["gtMatches"][0], record["gtIgnore"], strict=True
        ):
            if not dt_id and not ignore:
                yield image_id, gt_id, 0


def evaluate_split(
    gt: COCO,
    detections: list[dict],
    operating_conf: float | dict[int, float],
    *,
    collect_errors: bool = True,
) -> tuple[dict, dict, list]:
    """전체·조명별 AP, 운영점 집계 및 진단용 PR/혼동행렬/오류 박스를 만든다."""
    dt = result_index(gt, detections)
    thresholds = (
        operating_conf
        if isinstance(operating_conf, dict)
        else dict.fromkeys(gt.cats, operating_conf)
    )
    op = result_index(
        gt, [d for d in detections if d["score"] > thresholds[d["category_id"]]]
    )
    ids = sorted(gt.imgs)
    operating = _evaluate(gt, op, ids, operating=True)
    counts = Counter()
    errors = []
    for image_id, gt_id, dt_id in operating_matches(operating):
        annotation = gt.anns[gt_id] if gt_id else op.anns[dt_id]
        outcome = "tp" if gt_id and dt_id else ("fp" if dt_id else "fn")
        counts[image_id, annotation["category_id"], outcome] += 1
        if collect_errors and outcome != "tp":
            errors.append((image_id, outcome, annotation))

    groups = {"all": ids}
    for image_id in ids:
        groups.setdefault(gt.imgs[image_id]["light_condition"], []).append(image_id)

    results = {}
    curves = {}
    for group, members in groups.items():
        ap = _evaluate(gt, dt, members)
        # precision axes: IoU, recall, category, area range, maxDets.
        precision = ap.eval["precision"][:, :, :, 0, -1]
        classes = []
        for k, cid in enumerate(ap.params.catIds):
            name = gt.cats[cid]["name"]
            tp, fp, fn = (
                sum(counts[i, cid, key] for i in members) for key in ("tp", "fp", "fn")
            )
            support = [
                gt.imgs[i]
                for i in members
                if counts[i, cid, "tp"] + counts[i, cid, "fn"]
            ]
            classes.append(
                {
                    "class_id": int(cid),
                    "class_name": name,
                    "gt_images": len(support),
                    "gt_scenes": len({img["scene_group"] for img in support}),
                    "gt": tp + fn,
                    "predictions": tp + fp,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / (tp + fn) if tp + fn else None,
                    "ap50": _mean_valid(precision[0, :, k]),
                    "ap50_95": _mean_valid(precision[:, :, k]),
                }
            )
            if group == "all" and support:
                curves[name] = precision[0, :, k].tolist()
        results[group] = {
            "images": len(members),
            "scenes": len({gt.imgs[i]["scene_group"] for i in members}),
            "gt": sum(item["gt"] for item in classes),
            "map50": _mean_valid(precision[0]),
            "map50_95": _mean_valid(precision),
            "classes": classes,
        }
    # Diagnostic cross-class matches use the same COCO matching with category filtering disabled.
    any_class = _evaluate(gt, op, ids, operating=True, use_categories=False)
    labels = [gt.cats[cid]["name"] for cid in sorted(gt.cats)] + ["background"]
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for _, gt_id, dt_id in operating_matches(any_class):
        target = gt.anns[gt_id]["category_id"] if gt_id else -1
        predicted = op.anns[dt_id]["category_id"] if dt_id else -1
        matrix[target, predicted] += 1
    diagnostics = {
        "recall": ap.params.recThrs.tolist(),
        "pr50": curves,
        "labels": labels,
        "confusion_gt_by_prediction": matrix.tolist(),
    }
    return results, diagnostics, errors
