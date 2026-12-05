"""고정 B0·F1으로 개발 영상과 실제 PNG를 검증하고 재현 자료를 저장한다."""

import argparse
import csv
import json
import platform
import subprocess
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from roadeye.detection.benchmark import WARMUP, development_frames
from roadeye.detection.config import load_config
from roadeye.detection.dataset_intake import sha256
from roadeye.detection.detector import ObjectDetector
from roadeye.detection.evaluate import write_csv, write_json
from roadeye.detection.example import video_frames
from roadeye.detection.selection_evidence import recorded_mac
from scripts.issue_19.draw_cases import NAMES, panel

CONFIGS = {
    "B0": Path("configs/detection.toml"),
    "F1": Path("configs/detection-final.toml"),
}


def stats(samples):
    return {
        "frames": len(samples),
        "mean_ms": float(np.mean(samples)),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }


def checked_call(detector, frame):
    original = frame.copy()
    start = perf_counter_ns()
    objects = detector.detect(frame)
    elapsed = (perf_counter_ns() - start) / 1e6
    if not np.array_equal(frame, original):
        raise ValueError("detect modified the input")
    h, w = frame.shape[:2]
    for obj in objects:
        cid = obj["class_id"]
        x1, y1, x2, y2 = obj["bbox_xyxy"]
        if not (
            0 <= cid < 4
            and obj["class_name"] == NAMES[cid]
            and 0 <= obj["confidence"] <= 1
            and 0 <= x1 < x2 <= w
            and 0 <= y1 < y2 <= h
        ):
            raise ValueError(f"invalid detection: {obj}")
    return objects, elapsed


def image_check(path, detector, dest):
    frame = cv2.imread(str(path))
    if frame is None:
        raise OSError(path)
    samples = []
    for label, image in (
        ("original", frame),
        ("resized", cv2.resize(frame, (960, 540))),
    ):
        objects, _ = checked_call(detector, image)
        samples.append(
            {"input": label, "shape": list(image.shape), "detections": objects}
        )
        if not cv2.imwrite(
            str(dest / f"image-{label}.jpg"), panel(image, label, objects)
        ):
            raise OSError("image overlay write failed")
    write_json(
        dest / "image.json",
        {"sample_id": path.stem, "png_sha256": sha256(path), "samples": samples},
    )


def check_video(path, row, detector, model, dest):
    folder = dest / path.stem
    folder.mkdir()
    count = empty = 0
    class_counts = Counter()
    timings = []
    io_rows = []
    expected = int(row["decoded_frame_count"])
    fps = float(row["fps"])
    start = perf_counter_ns()
    writer = cv2.VideoWriter(
        str(folder / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 388)
    )
    try:
        if not writer.isOpened():
            raise OSError(f"{path.name}: cannot open preview writer")
        with (
            closing(video_frames(path)) as frames,
            (folder / "frames.jsonl").open("x") as stream,
        ):
            previous = perf_counter_ns()
            for identity, frame in frames:
                if frame.shape[:2] != (int(row["height"]), int(row["width"])):
                    raise ValueError(f"{identity}: unexpected frame shape")
                if identity["timestamp_ms"] is None:
                    raise ValueError(
                        f"{identity}: development clip has no relative timestamp"
                    )
                objects, ms = checked_call(detector, frame)
                timings.append(ms)
                record = {
                    **identity,
                    "source_video_id": row["source_video_id"],
                    "scene_group": row["scene_group"],
                    **model,
                    "detect_ms": ms,
                    "detections": objects,
                }
                print(json.dumps(record, allow_nan=False), file=stream)
                title = f"{model['model']} {path.name} #{count} {identity['timestamp_ms']:.0f} ms"
                overlay = panel(frame, title, objects)
                writer.write(overlay)
                if count in (0, 74, 149) and not cv2.imwrite(
                    str(folder / f"{count:03}.jpg"), overlay
                ):
                    raise OSError(f"{identity}: overlay write failed")
                count += 1
                empty += not objects
                class_counts.update(o["class_name"] for o in objects)
                now = perf_counter_ns()
                io_rows.append(
                    {**identity, "detect_ms": ms, "io_ms": (now - previous) / 1e6}
                )
                previous = now
    finally:
        writer.release()
    seconds = (perf_counter_ns() - start) / 1e9
    if count != expected:
        raise ValueError(f"{path.name}: processed {count}/{expected}")
    write_csv(folder / "latency.csv", io_rows)
    preview = cv2.VideoCapture(str(folder / "preview.mp4"))
    try:
        written = 0
        while preview.grab():
            written += 1
        if written != expected or not np.isclose(preview.get(cv2.CAP_PROP_FPS), fps):
            raise OSError(f"{path.name}: preview verification failed")
    finally:
        preview.release()
    return {
        "video_id": path.name,
        "source_video_id": row["source_video_id"],
        "scene_group": row["scene_group"],
        "input_sha256": row["sha256"],
        "expected": expected,
        "processed": count,
        "preview_frames": written,
        "empty_frames": empty,
        "detections": dict(class_counts),
        "detect": stats(timings),
        "io_frame": stats([r["io_ms"] for r in io_rows]),
        "io_seconds": seconds,
        "io_fps": count / seconds,
        "encoded_fps": fps,
        "eof": True,
        "jsonl_sha256": sha256(folder / "frames.jsonl"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "image", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    baseline = recorded_mac(Path.cwd())
    if sha256(args.manifest) != baseline["manifest_sha256"]:
        raise ValueError("expected the four #19 development clips")
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if sha256(args.manifest.parent / row["filename"]) != row["sha256"]:
            raise ValueError(f"unexpected input: {row['filename']}")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "manifest_sha256": baseline["manifest_sha256"],
        "platform": platform.platform(),
        "python": platform.python_version(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "packages": {p: version(p) for p in baseline["packages"]},
        "warmup": WARMUP,
        "precision": "FP32",
        "models": {},
        "videos": {},
        "timestamp_source": "OpenCV CAP_PROP_POS_MSEC after read, relative to first decoded frame",
    }
    for name, path in CONFIGS.items():
        config = load_config(path)
        if config.device != "cpu":
            raise ValueError("synchronous CPU benchmark requires device=cpu")
        detector = ObjectDetector(config)
        dest = args.output / name
        dest.mkdir()
        model = {
            "model": name,
            "config": str(path),
            "config_sha256": sha256(path),
            "weights_sha256": config.weights_sha256,
            "model_kind": config.model_kind,
        }
        report["models"][name] = {
            **asdict(config),
            **model,
            "weights": config.weights.name,
        }
        with closing(development_frames(args.manifest)) as frames:
            _, warmup = next(frames)
        for _ in range(WARMUP):
            detector.detect(warmup)
        if name == "F1":
            times = []
            for identity, frame in development_frames(args.manifest):
                _, ms = checked_call(detector, frame)
                times.append({**identity, "detect_ms": ms})
            write_csv(dest / "latency-48.csv", times)
            report["deployment_48"] = stats([r["detect_ms"] for r in times])
        image_check(args.image, detector, dest)
        report["videos"][name] = [
            check_video(
                args.manifest.parent / row["filename"], row, detector, model, dest
            )
            for row in rows
        ]
    report["torch_threads"] = torch.get_num_threads()
    write_json(args.output / "run.json", report)


if __name__ == "__main__":
    main()
