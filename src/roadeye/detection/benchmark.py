"""개발 영상의 동일 프레임에서 두 CPU 탐지기의 호출 지연을 비교한다."""

import argparse
import csv
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from .config import load_config
from .dataset_intake import sha256
from .detector import ObjectDetector
from .evaluate import write_json

FRAME_INDICES = (0, 15, 30, 45, 60, 74, 75, 90, 105, 120, 135, 149)
WARMUP = 5


def development_frames(manifest: Path):
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = manifest.parent / row["filename"]
            if (
                row["split"] != "train"
                or path.name in seen
                or sha256(path) != row["sha256"]
            ):
                raise ValueError(f"unexpected development video: {path.name}")
            seen.add(path.name)
            cap = cv2.VideoCapture(str(path))
            try:
                for index in range(FRAME_INDICES[-1] + 1):
                    ok, frame = cap.read()
                    if not ok:
                        raise OSError(f"{path.name}: cannot decode frame {index}")
                    if index in FRAME_INDICES:
                        yield (
                            {
                                "video_id": path.name,
                                "source_video_id": row["source_video_id"],
                                "frame_index": index,
                                "timestamp_ms": cap.get(cv2.CAP_PROP_POS_MSEC),
                            },
                            frame,
                        )
            finally:
                cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0", required=True, type=Path)
    parser.add_argument("--f1", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configs = {"B0": load_config(args.b0), "F1": load_config(args.f1)}
    b0, f1 = configs.values()
    if (b0.model_kind, f1.model_kind) != ("coco", "finetuned"):
        parser.error("expected B0 COCO and F1 finetuned models")
    common = ("device", "imgsz", "conf", "nms_iou")
    if b0.device != "cpu" or any(getattr(b0, k) != getattr(f1, k) for k in common):
        parser.error("use the same CPU, input size, confidence and NMS settings")
    records = []
    detectors = {k: ObjectDetector(c) for k, c in configs.items()}
    for index, (identity, frame) in enumerate(development_frames(args.manifest)):
        original = frame.copy()
        if index == 0:
            for detector in detectors.values():
                for _ in range(WARMUP):
                    detector.detect(frame)
        order = list(detectors) if index % 2 == 0 else list(reversed(detectors))
        for name in order:
            start = perf_counter_ns()
            detections = detectors[name].detect(frame)
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            if not np.array_equal(frame, original):
                raise ValueError(f"{name}: input frame modified")
            records.append(
                {**identity, "model": name, "ms": elapsed_ms, "detections": detections}
            )
    if not records:
        raise ValueError("empty video manifest")
    summary = {}
    for name in detectors:
        times = [r["ms"] for r in records if r["model"] == name]
        summary[name] = {
            "frames": len(times),
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "platform": platform.platform(),
            "cpu": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if platform.system() == "Darwin"
            else platform.processor(),
            "python": platform.python_version(),
            "packages": {
                p: version(p)
                for p in (
                    "torch",
                    "torchvision",
                    "opencv-python",
                    "numpy",
                    "ultralytics",
                )
            },
            "torch_threads": torch.get_num_threads(),
            "device": "cpu",
            "precision": "FP32",
            "fallback": False,
            "clock": "perf_counter_ns; synchronous CPU detect(frame) only",
            "timestamp_source": "OpenCV CAP_PROP_POS_MSEC after sequential read",
            "warmup_per_model": WARMUP,
            "manifest_sha256": sha256(args.manifest),
            "configs": {
                k: {**asdict(c), "weights": c.weights.name} for k, c in configs.items()
            },
            "summary": summary,
            "frames": records,
        },
    )


if __name__ == "__main__":
    main()
