"""검증 사례의 정답과 공통 운영점 예측을 같은 원본 PNG에 겹쳐 그린다."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from roadeye.detection.benchmark import development_frames
from roadeye.detection.dataset_intake import MANIFEST_SHA256, sha256
from roadeye.detection.evaluate import verified_val_export, write_json
from roadeye.detection.selection_evidence import recorded_mac, verified_prediction_bytes

SAMPLES = (
    "aihub597__bb_3_160511_pedestrian_118_008__070",
    "aihub597__bb_1_190614_bike_116_258__112",
    "aihub597__bb_1_210701_two-wheeled-vehicle_247_22003__088",
    "aihub597__bb_3_170907_bike_123_211__081",
    "aihub597__bb_1_210604_bike_156_038__106",
    "aihub597__bb_3_150306_bike_149_223__040",
)
COLORS = [(255, 200, 70), (20, 145, 255), (210, 70, 245), (90, 240, 130)]
NAMES = ("vehicle", "pedestrian", "motorcycle", "bicycle")


def panel(frame, title, objects):
    height, width = frame.shape[:2]
    img = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    img = cv2.copyMakeBorder(img, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(29, 32, 36))
    cv2.putText(
        img,
        title,
        (9, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for obj in objects:
        cid = obj["class_id"]
        x1, y1, x2, y2 = np.rint(
            np.array(obj["bbox_xyxy"])
            * [640 / width, 360 / height, 640 / width, 360 / height]
        ).astype(int)
        y1 += 28
        y2 += 28
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[cid], 2)
        cv2.circle(img, ((x1 + x2) // 2, y2), 3, COLORS[cid], -1)
        score = obj.get("confidence")
        label = NAMES[cid] if score is None else f"{NAMES[cid]} {score:.2f}"
        loc = (min(x1, 535), max(42, y1 - 3))
        for color, thickness in [((0, 0, 0), 3), (COLORS[cid], 1)]:
            cv2.putText(
                img,
                label,
                loc,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="공통 평가의 b0, f1 폴더 상위 경로")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--videos",
        type=Path,
        help="개발 영상 manifest. 이슈 19에서 기록한 74번 프레임 예측을 그린다.",
    )
    args = parser.parse_args()
    gt = json.loads(verified_val_export(args.root / "b0"))
    if args.videos:
        bench = recorded_mac(Path(__file__).resolve().parents[2])
        if sha256(args.videos) != bench["manifest_sha256"]:
            raise ValueError("benchmark and video manifest differ")
    manifest = args.dataset / "manifest.csv"
    if sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("unexpected dataset manifest")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        hashes = {
            row["sample_id"]: row["sha256"]
            for row in csv.DictReader(stream)
            if row["split"] == "val"
        }
    items = {row["sample_id"]: row for row in gt["images"]}
    predictions = {}
    for name in ("b0", "f1"):
        folder = args.root / name
        run = json.loads((folder / "run.json").read_bytes())
        predictions[name] = {
            r["sample_id"]: [obj for obj in r["detections"] if obj["confidence"] > 0.25]
            for line in verified_prediction_bytes(folder, run).splitlines()
            if (r := json.loads(line))["sample_id"] in SAMPLES
        }
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    diagrams = []
    for sample in SAMPLES:
        image = items[sample]
        if image["split"] != "val":
            raise ValueError(sample)
        path = args.dataset / image["file_name"]
        if sha256(path) != hashes[sample]:
            raise ValueError(f"{sample}: unexpected image hash")
        frame = cv2.imread(str(path))
        if frame is None or frame.shape[:2] != (image["height"], image["width"]):
            raise ValueError(sample)
        truth = []
        for a in gt["annotations"]:
            if a["image_id"] == image["id"]:
                x, y, w, h = a["bbox"]
                truth.append(
                    {
                        "gt_id": a["id"],
                        "class_id": a["category_id"],
                        "bbox_xyxy": [x, y, x + w, y + h],
                    }
                )
        boxes = {
            "GT": truth,
            "B0": predictions["b0"][sample],
            "F1": predictions["f1"][sample],
        }
        record = {
            k: image[k]
            for k in (
                "sample_id",
                "source_video_id",
                "scene_group",
                "sequence_frame_number",
                "light_condition",
            )
        }
        records.append({**record, "boxes": boxes})
        drawing = np.hstack([panel(frame, k, v) for k, v in boxes.items()])
        drawing = cv2.copyMakeBorder(
            drawing, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(29, 32, 36)
        )
        title = (
            f"v1.1 val   {sample}   |   source {image['source_video_id']}"
            f"   |   JSON seq {image['sequence_frame_number']}"
        )
        cv2.putText(
            drawing,
            title,
            (9, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
        if sample in (SAMPLES[0], SAMPLES[1], SAMPLES[-1]):
            blank = np.full_like(frame, 32)
            diagrams.append(
                np.hstack(
                    [
                        panel(blank, f"{k}   {sample}", values)
                        for k, values in boxes.items()
                    ]
                )
            )
        if not cv2.imwrite(str(args.output / f"{sample}.jpg"), drawing):
            raise OSError("failed to save comparison")
    if not cv2.imwrite(str(args.output / "box-comparison.png"), np.vstack(diagrams)):
        raise OSError("failed to save box diagram")
    write_json(
        args.output / "cases.json",
        {
            "release": "aihub597-road-objects-v1.1",
            "conf": 0.25,
            "nms_iou": 0.70,
            "cases": records,
        },
    )

    if args.videos:
        frames = {
            (r["video_id"], r["frame_index"], r["model"]): r for r in bench["frames"]
        }
        for identity, frame in development_frames(args.videos):
            if identity["frame_index"] != 74:
                continue
            video = identity["video_id"]
            panels = []
            for name in ("B0", "F1"):
                row = frames[video, 74, name]
                title = f"{name} {video}  #74  {row['timestamp_ms']:.2f} ms"
                panels.append(panel(frame, title, row["detections"]))
            if not cv2.imwrite(str(args.output / f"{video}-74.jpg"), np.hstack(panels)):
                raise OSError("failed to save video comparison")


if __name__ == "__main__":
    main()
