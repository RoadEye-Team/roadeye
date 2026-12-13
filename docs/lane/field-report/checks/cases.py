"""Draw selected V2 and V3 paths from the paired original-frame-rate app logs."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from roadeye.app.cli import load_app_config
from roadeye.app.judge import judge_in_path

REPORT = Path(__file__).resolve().parents[1]
CASES = {"day_5": (2598, 3498, 4364), "night_6": (33250, 39704), "rain_5": (6995, 9760)}


def load_frames(runs, name):
    return [list(map(json.loads, (runs / variant / f"{name}.mp4" / "frames.jsonl").open()))
            for variant in ("existing", "trained")]


def polygon_width(polygon, y):
    if not polygon:
        return None
    hits = [x0 + (x1 - x0) * (y - y0) / (y1 - y0)
            for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1])
            if y0 != y1 and min(y0, y1) <= y <= max(y0, y1)]
    return round(max(hits) - min(hits)) if hits else None


def describe(row):
    path = row["path"]
    change = path["lane_change"]
    return dict(status=path["status"], observation=path["observation"], reason=path["reason"],
                change_state=change["state"], event=change.get("event"),
                path_width_at_85pct_px=polygon_width(path["path_polygon"], row["img_h"] * .85))


def panel(frame, row, model):
    canvas = frame.copy()
    path = row["path"]
    if polygon := path["path_polygon"]:
        points = np.rint(polygon).astype(np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [points], (38, 182, 83))
        cv2.addWeighted(overlay, .27, canvas, .73, 0, dst=canvas)
    if ego := path["ego_lane"]:
        for side, color in (("left", (11, 224, 253)), ("right", (242, 225, 49))):
            points = np.rint(ego[side]).astype(np.int32)
            cv2.polylines(canvas, [points], False, color, 4, cv2.LINE_AA)
    y = round(.85 * row["img_h"])
    cv2.line(canvas, (0, y), (row["img_w"] - 1, y), (210, 210, 210), 1)
    canvas = cv2.resize(canvas, (600, 338), interpolation=cv2.INTER_AREA)
    banner = np.full((36, 600, 3), (48, 37, 24), dtype=np.uint8)
    text = f"{model}  {row['timestamp_ms']/1000:.3f}s  {path['observation']}"
    cv2.putText(banner, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([banner, canvas])


def judge_day5(frames, config):
    judge, polygon_ratio = config
    counts = Counter()
    for row in frames:
        height, width = row["img_h"], row["img_w"]
        static = [(x * width, y * height) for x, y in polygon_ratio]
        path = row["path"]
        selected = path["path_polygon"] or path["fallback_polygon"]
        for det in row["detections"]:
            bbox = det["bbox_xyxy"]
            toggled, _ = judge_in_path(bbox, static, (height, width), judge)
            actual, reason = judge_in_path(bbox, selected, (height, width), judge)
            counts["boxes"] += 1
            counts["recomputed_matches"] += (actual, reason) == (det["in_path"], det["in_path_reason"])
            counts["fallback_boxes"] += bool(path["fallback_polygon"])
            counts["out_to_in"] += toggled is False and actual is True
            counts["in_to_out"] += toggled is True and actual is False
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/lane-model-ab"))
    parser.add_argument("--videos", type=Path, default=Path("test-videos"))
    parser.add_argument("--app-config", type=Path, default=Path("configs/app.toml"))
    args = parser.parse_args()
    app_config = load_app_config(args.app_config)
    results = {}
    for name, times in CASES.items():
        v2, v3 = load_frames(args.runs, name)
        assert [(r["frame_index"], r["timestamp_ms"]) for r in v2] == [
            (r["frame_index"], r["timestamp_ms"]) for r in v3]
        wanted = [min(v3, key=lambda r: abs(r["timestamp_ms"] - t))["frame_index"] for t in times]
        stream = cv2.VideoCapture(str(args.videos / f"{name}.mp4"))
        snapshots = {}
        try:
            for i in range(max(wanted) + 1):
                if not stream.grab():
                    raise RuntimeError(f"Cannot read frame {i} of {name}")
                if i in wanted:
                    ok, image = stream.retrieve()
                    if not ok:
                        raise RuntimeError(f"Cannot decode frame {i} of {name}")
                    snapshots[i] = image
        finally:
            stream.release()
        matrix = [
            np.hstack([panel(snapshots[i], row, model)
                       for row, model in ((v2[i], "V2"), (v3[i], "V3"))])
            for i in wanted
        ]
        image_path = REPORT / "figures" / f"case-{name}.jpg"
        if not cv2.imwrite(str(image_path), np.vstack(matrix), [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise RuntimeError(f"Cannot write {image_path}")
        results[name] = [dict(frame=i, timestamp_ms=v3[i]["timestamp_ms"],
                              v2=describe(v2[i]), v3=describe(v3[i])) for i in wanted]
        if name == "day_5":
            results["day_5_v3_app"] = judge_day5(v3, app_config)
    (REPORT / "scores" / "cases.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
