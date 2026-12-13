"""Re-run the report's fixed still-image comparison using original PNGs and JSON."""
import argparse
import csv
from dataclasses import replace
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluate_video import MODELS, ROOT, sha256
from roadeye.lane.config import load_config
from roadeye.lane.estimator import PathEstimator

sys.path.insert(0, str(ROOT / "scripts"))
from prepare_lane_colab import lane_targets


def sample_x(segments, rows):
    result = np.full(len(rows), np.nan)
    for points in segments:
        points = np.asarray(points, dtype=float)
        if len(points) < 2:
            continue
        points = points[np.argsort(points[:, 1])]
        valid = (rows >= points[0, 1]) & (rows <= points[-1, 1])
        result[valid] = np.interp(rows[valid], points[:, 1], points[:, 0])
    return result


def score(ground_truth, observed, height, width):
    rows = np.arange(round(.6 * height), height)
    left = sample_x(ground_truth[1], rows)
    right = sample_x(ground_truth[2], rows)
    labeled = np.isfinite(left + right) & (left < right)
    result = dict(gt_rows=int(labeled.sum()), paired_rows=0, iou=None,
                  left_mae_px=None, right_mae_px=None, left_mae_pct_w=None,
                  right_mae_pct_w=None, predicted=bool(observed))
    if labeled.sum() < 24:
        return result
    if observed is None:
        result["iou"] = 0.0
        return result
    pred_left, pred_right = (sample_x([observed[side]], rows) for side in ("left", "right"))
    overlap = labeled & np.isfinite(pred_left + pred_right) & (pred_left < pred_right)
    intersection_per_row = (np.minimum(pred_right[overlap], right[overlap])
                            - np.maximum(pred_left[overlap], left[overlap]))
    intersection = np.maximum(intersection_per_row, 0).sum()
    union = ((right[labeled] - left[labeled]).sum()
             + (pred_right[overlap] - pred_left[overlap]).sum() - intersection)
    result.update(iou=float(intersection / union), paired_rows=int(overlap.sum()))
    if overlap.any():
        for side, delta in (("left", pred_left - left), ("right", pred_right - right)):
            error = float(np.abs(delta[overlap]).mean())
            result[f"{side}_mae_px"] = error
            result[f"{side}_mae_pct_w"] = 100 * error / width
    return result


def read_samples(root, reference, limit):
    with (root / "manifest.jsonl").open() as stream:
        manifest = {row["image"]["sha256"]: row for row in map(json.loads, stream)
                    if isinstance(row.get("image"), dict) and row.get("label")}
    with reference.open(newline="", encoding="utf-8") as stream:
        fixed = [row for row in csv.DictReader(stream) if row["model"] == "public"]
    samples = []
    for row in fixed[:limit]:
        record = manifest[row["id"]]
        image_path = root / record["image"]["path"]
        if sha256(image_path) != row["id"]:
            raise ValueError(f"Image hash mismatch: {image_path}")
        label = json.loads((root / record["label"]["path"]).read_text())
        image = next(item for item in label["images"] if item["filename"] == image_path.name)
        width, height = record["width"], record["height"]
        _, _, truth = lane_targets(label, image, width, height)
        gt_count = score(truth, None, height, width)["gt_rows"]
        if gt_count != int(row["gt_rows"]):
            raise ValueError(f"Ground-truth row count mismatch: {image_path}")
        samples.append((row["id"], row["environment"], image_path, truth))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/validation/V1")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    report = Path(__file__).resolve().parents[1] / "scores"
    config = load_config(ROOT / "configs/lane.toml")
    weights = json.loads((report / "still.json").read_text())["onnx_sha256"]
    samples = read_samples(args.data, report / "still-frames.csv", args.limit)
    rows = []
    for key, filename in MODELS.items():
        name = key.upper() if key.startswith("v") else key
        path = ROOT / "weights" / filename
        if sha256(path) != weights[name]:
            raise ValueError(f"Model hash mismatch: {path}")
        estimator = PathEstimator(replace(config, weights=path, device="cpu", coreml_weights=None))
        for image_id, environment, image_path, truth in samples:
            frame = cv2.imread(str(image_path))
            if frame is None:
                raise RuntimeError(f"Cannot read {image_path}")
            height, width = frame.shape[:2]
            observed = estimator.estimate_path(frame)["ego_lane"]
            rows.append(dict(model=name, id=image_id, environment=environment,
                             **score(truth, observed, height, width)))
        del estimator
        print(name, len(samples), "images", flush=True)
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
