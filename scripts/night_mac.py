"""고정 운영점에서 Mac 한 장 계약, 개발 영상 호출 시간과 #20 야간 사례를 비교한다."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from contextlib import closing, contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from roadeye.detection.benchmark import WARMUP, development_frames
from roadeye.detection.config import load_config
from roadeye.detection.dataset_intake import (
    MANIFEST_SHA256,
    csv_rows,
    read_sample,
    sha256,
)
from roadeye.detection.detector import ObjectDetector
from roadeye.detection.evaluate import write_csv, write_json
from roadeye.detection.example import video_frames
from roadeye.detection.selection_evidence import RECORDS, recorded_mac
from scripts.issue_20.verify import checked_call, stats
from scripts.night_selection import LOGS, check_candidate

VIDEO = "bb_1_180414_pedestrian_117_200.mp4"
INDICES = (94, 95, 96, 97, 100)


@contextmanager
def verified_videos(manifest, expected_digest):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("unexpected video manifest")
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "manifest.csv"
        for row in csv_rows(raw):
            relative = Path(row["filename"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unexpected video path")
            target = snapshot.parent / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(manifest.parent / relative, target)
            if sha256(target) != row["sha256"]:
                raise ValueError("video checksum differs from the manifest")
        snapshot.write_bytes(raw)
        yield snapshot


def verified_development_frames(manifest, expected_digest):
    with verified_videos(manifest, expected_digest) as snapshot:
        yield from development_frames(snapshot)


def verified_video_frames(manifest, expected_digest):
    with verified_videos(manifest, expected_digest) as snapshot:
        (row,) = (
            r
            for r in csv_rows(snapshot.read_bytes())
            if Path(r["filename"]).name == VIDEO
        )
        yield from video_frames(snapshot.parent / row["filename"])


def verified_image_rows(manifest, expected_digest=MANIFEST_SHA256):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("unexpected image manifest")
    return csv_rows(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline = recorded_mac(Path("."))
    if sha256(args.manifest) != baseline["manifest_sha256"]:
        raise ValueError("unexpected video manifest")
    manifest = args.dataset / "manifest.csv"
    row = next(
        r
        for r in verified_image_rows(manifest)
        if r["split"] == "val" and r["light_condition"] == "night"
    )
    report = {
        "platform": platform.platform(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in baseline["packages"]},
        "video_manifest_sha256": baseline["manifest_sha256"],
        "sample_id": row["sample_id"],
        "png_sha256": row["sha256"],
        "precision": "CPU FP32",
        "warmup_per_model": WARMUP,
        "models": {},
        "video_cases": [],
    }
    detectors = {}
    for model, path, evidence in (
        ("F1", Path("configs/detection-final.toml"), RECORDS / "final-run.json"),
        ("F2", args.candidate, LOGS / "f2-operating-run.json"),
    ):
        run = json.loads(evidence.read_bytes())
        if model == "F2":
            check_candidate(run, "operating")
        config = load_config(path)
        if {**asdict(config), "weights": config.weights.name} != run["config"]:
            raise ValueError(f"{model}: unexpected operating config")
        detectors[model] = detector = ObjectDetector(config)
        names = {str(i): v for i, v in enumerate(config.mapping.project_names)}
        png, _ = read_sample(args.dataset, row, names)
        objects, _ = checked_call(detector, png)
        report["models"][model] = {
            "config_sha256": sha256(path),
            "weights_sha256": config.weights_sha256,
            "png_detections": objects,
        }

    measurements = []
    for i, (identity, frame) in enumerate(
        verified_development_frames(args.manifest, baseline["manifest_sha256"])
    ):
        order = list(detectors) if i % 2 == 0 else list(reversed(detectors))
        if i == 0:
            for _ in range(WARMUP):
                for detector in detectors.values():
                    checked_call(detector, frame)
        for model in order:
            _, elapsed = checked_call(detectors[model], frame)
            measurements.append({**identity, "model": model, "detect_ms": elapsed})
    report["torch_threads"] = torch.get_num_threads()
    for model, info in report["models"].items():
        info.update(
            stats([m["detect_ms"] for m in measurements if m["model"] == model])
        )

    with closing(
        verified_video_frames(args.manifest, baseline["manifest_sha256"])
    ) as frames:
        for identity, frame in frames:
            if identity["frame_index"] not in INDICES:
                continue
            objects = {m: checked_call(d, frame)[0] for m, d in detectors.items()}
            report["video_cases"].append({**identity, **objects})
            if identity["frame_index"] == INDICES[-1]:
                break
    if len(report["video_cases"]) != len(INDICES):
        raise ValueError("missing video cases")
    args.output.mkdir(parents=True)
    write_csv(args.output / "latency.csv", measurements)
    write_json(args.output / "mac.json", report)


if __name__ == "__main__":
    main()
