"""고정 val 운영 호출과 AP 예측의 클래스별 필터 결과, 동일 Mac 지연을 대조한다."""

import argparse
import hashlib
import json
import platform
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import cv2

from roadeye.detection.benchmark import WARMUP
from roadeye.detection.config import MultiPassConfig, load_config
from roadeye.detection.dataset_intake import (
    read_sample,
    sha256,
)
from roadeye.detection.detector import ObjectDetector
from roadeye.detection.evaluate import verified_val_export, write_json
from roadeye.detection.selection_evidence import recorded_mac
from scripts.issue_20.verify import checked_call, stats
from scripts.night_mac import (
    INDICES,
    verified_development_frames,
    verified_image_rows,
    verified_video_frames,
)

CANDIDATE = Path("configs/detection-night-multiscale.toml")


def verify(dataset, evaluation, manifest):
    config = load_config(CANDIDATE)
    if not isinstance(config, MultiPassConfig):
        raise TypeError("expected the multiscale configuration")
    run = json.loads((evaluation / "run.json").read_bytes())
    if (
        run["config"] != {**asdict(config), "weights": config.weights.name}
        or run["split"] != "val"
    ):
        raise ValueError("evaluation and detector settings differ")
    predictions = (evaluation / "predictions.jsonl").read_bytes()
    prediction_digest = hashlib.sha256(predictions).hexdigest()
    recorded = json.loads(
        Path(
            "docs/object-detection/handoffs/logs/night-multiscale/run.json"
        ).read_bytes()
    )
    if (
        prediction_digest != run["predictions_sha256"]
        or prediction_digest != recorded["predictions_sha256"]
    ):
        raise ValueError("prediction hash differs from the evaluation record")
    gt = json.loads(verified_val_export(evaluation))
    rows = {
        r["sample_id"]: r
        for r in verified_image_rows(dataset / "manifest.csv")
        if r["split"] == "val"
    }
    names = dict(enumerate(config.mapping.project_names))
    classes = {str(k): v for k, v in names.items()}
    detectors = {
        "F1": ObjectDetector(load_config(Path("configs/detection-final.toml"))),
        "multiscale": ObjectDetector(config),
    }
    checked = []
    thresholds = config.operating_conf
    for image, line in zip(gt["images"], predictions.splitlines(), strict=True):
        record = json.loads(line)
        if (
            record["sample_id"] != image["sample_id"]
            or record["image_id"] != image["id"]
            or record["status"] != "ok"
        ):
            raise ValueError("unexpected prediction identity")
        frame, _ = read_sample(dataset, rows[image["sample_id"]], classes)
        actual, _ = checked_call(detectors["multiscale"], frame)
        expected = [
            d
            for d in record["detections"]
            if d["confidence"] > thresholds[d["class_id"]]
        ]
        if actual != expected:
            raise ValueError(f"operating call differs on {image['sample_id']}")
        checked.append(len(actual))
    video_digest = recorded_mac(Path("."))["manifest_sha256"]
    if sha256(manifest) != video_digest:
        raise ValueError("unexpected development videos")
    times = {k: [] for k in detectors}
    for i, (_, frame) in enumerate(verified_development_frames(manifest, video_digest)):
        if i == 0:
            for _ in range(WARMUP):
                for detector in detectors.values():
                    checked_call(detector, frame)
        for name in list(detectors) if i % 2 == 0 else list(reversed(detectors)):
            _, ms = checked_call(detectors[name], frame)
            times[name].append(ms)
    video = []
    with closing(verified_video_frames(manifest, video_digest)) as frames:
        for ident, frame in frames:
            if ident["frame_index"] in INDICES:
                video.append(
                    {
                        **ident,
                        **{
                            name: checked_call(detector, frame)[0]
                            for name, detector in detectors.items()
                        },
                    }
                )
            if ident["frame_index"] == max(INDICES):
                break
    if [case["frame_index"] for case in video] != list(INDICES):
        raise ValueError("missing video cases")
    return {
        "val_images": len(checked),
        "matched_detections": sum(checked),
        "config_sha256": sha256(CANDIDATE),
        "model_sha256": config.weights_sha256,
        "predictions_sha256": prediction_digest,
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "warmup_per_model": WARMUP,
        "video_manifest_sha256": video_digest,
        "latency": {k: stats(v) for k, v in times.items()},
        "timestamp_source": "OpenCV POS_MSEC relative to the first decoded frame",
        "video_cases": video,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "evaluation", "video_manifest", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    write_json(args.output, verify(args.dataset, args.evaluation, args.video_manifest))
