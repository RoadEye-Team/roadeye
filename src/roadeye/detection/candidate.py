"""Load an evaluated RoadEye inference profile using team ObjectDetector components."""

import hashlib
import json
from contextlib import ExitStack, contextmanager
from io import BytesIO
from numbers import Real
from pathlib import Path

import numpy as np

from .config import load_config
from .contract import make_detection, validate_frame
from .detector import INFERENCE_MAX_DET, ObjectDetector
from .lighting import frame_probability


def load_components(directory: Path, models, *, device: str | None):
    configs = {
        name: load_config(directory / location, device=device)
        for name, location in models.items()
    }
    detectors = {}
    try:
        for name, config in configs.items():
            detectors[name] = ObjectDetector(config)
    except BaseException:
        detectors.clear()
        raise
    return detectors


class ProfileDetector:
    def __init__(self, path: Path, *, device: str | None = None, profile=None):
        if profile is None:
            profile = json.loads(path.read_bytes())
        if profile["schema"] != 1:
            raise ValueError("unknown detection profile schema")
        models = profile["models"]
        self.rules = profile["classes"]
        expected = ["vehicle", "pedestrian", "motorcycle", "bicycle"]
        if [rule["name"] for rule in self.rules] != expected:
            raise ValueError("profile must include the four project classes in order")
        for class_rule in self.rules:
            for rule in (class_rule["day"], class_rule["night"]):
                sources = rule["sources"]
                if not sources or any(name not in models for name in sources):
                    raise ValueError("unknown detector in class rule")
                mode = rule["mode"]
                if {"single": 1, "merge": 2, "size": 3, "cascade": 3}.get(mode) != len(
                    sources
                ):
                    raise ValueError("invalid detector count for class rule")
                scores = [rule["threshold"], *rule["weights"]]
                if len(rule["weights"]) != 4 or not all(0 <= x <= 1 for x in scores):
                    raise ValueError("invalid threshold or fusion weight")
        illumination = profile["illumination"]
        parameters = (path.parent / illumination["file"]).read_bytes()
        if hashlib.sha256(parameters).hexdigest() != illumination["sha256"]:
            raise ValueError("illumination parameter digest mismatch")
        with np.load(BytesIO(parameters), allow_pickle=False) as state:
            self.lighting = {name: state[name] for name in state.files}

        self.detectors = load_components(path.parent, models, device=device)

    def detect(self, frame, *, conf=None):
        validate_frame(frame)
        if conf is not None and (
            isinstance(conf, bool) or not isinstance(conf, Real) or not 0 <= conf <= 1
        ):
            raise ValueError("conf must be within [0, 1]")
        night = frame_probability(frame, self.lighting) >= 0.5
        mode_name = "night" if night else "day"
        return self.candidates(frame, mode_name, conf)[:INFERENCE_MAX_DET]

    def candidates(self, frame, mode_name, conf):
        """Sorted fused proposals before the final detector's capacity limit."""
        from .fusion import combine, scaled_pairs

        rules = [class_rule[mode_name] for class_rule in self.rules]
        active = {source for rule in rules for source in rule["sources"]}
        raw = {}
        for name in sorted(active):
            detector = self.detectors[name]
            objects = detector.detect(frame, conf=0.001)
            raw[name] = [
                [*obj["bbox_xyxy"], obj["confidence"], obj["class_id"]]
                for obj in objects
            ]
        # Size-based and direct rules can request the very same source pair.
        pairs = {}

        def merged(left, right, weights):
            key = (left, right, tuple(weights))
            if key not in pairs:
                pairs[key] = combine(raw[left], raw[right], weights)
            return pairs[key]

        computed = {}
        output = []
        for class_id, rule in enumerate(rules):
            sources = rule["sources"]
            mode = rule["mode"]
            weights = rule["weights"]
            key = (mode, tuple(sources), tuple(weights))
            if key not in computed:
                boxes = raw[sources[0]]
                if mode == "size":
                    boxes = scaled_pairs(
                        merged(sources[0], sources[1], weights),
                        merged(sources[0], sources[2], weights),
                        frame.shape[1],
                        frame.shape[0],
                    )
                elif mode in ("merge", "cascade"):
                    boxes = merged(sources[0], sources[1], weights)
                    if mode == "cascade":
                        boxes = combine(boxes, raw[sources[2]], [0.55] * 4)
                computed[key] = boxes
            cut = conf if conf is not None else rule["threshold"]
            for x, y, u, v, score, category in computed[key]:
                if int(category) == class_id and float(score) > cut:
                    output.append(
                        (
                            float(score),
                            class_id,
                            self.rules[class_id]["name"],
                            [x, y, u, v],
                        )
                    )
        output.sort(key=lambda item: -item[0])
        return [
            make_detection(class_id, name, score, coords)
            for score, class_id, name, coords in output
        ]


def load_detector(path: Path, *, device: str | None = None):
    """Load the packaged profile or an existing single-model TOML configuration."""
    if path.suffix.lower() == ".json":
        settings = json.loads(path.read_text(encoding="utf-8"))
        if settings.get("schema") == 4:
            from .night_recall import NightRecallDetector

            if settings != {"schema": 4, "base": "detection-candidate-night-v2.json"}:
                raise ValueError("unknown night recall profile")
            phase2 = load_detector(path.parent / settings["base"], device=device)
            return NightRecallDetector(phase2, path.parent, device=device)
        if settings.get("schema") == 3:
            profile = settings.get("profile")
            if "profile" in settings:
                if (
                    set(settings) != {"schema", "base", "profile"}
                    or settings["base"] != "detection-night-recall-1280.json"
                    or profile not in ("fast", "verified")
                ):
                    raise ValueError("unknown Core ML profile")
            elif set(settings) != {"schema", "base"} or settings["base"] not in (
                "detection-candidate-night-v2.json",
                "detection-night-recall-1280.json",
            ):
                raise ValueError("unknown Core ML profile")
            if device not in (None, "mps"):
                raise ValueError("Core ML phase 2 requires MPS for unsupported shapes")
            from .coreml import CoreMLDetector

            if settings["base"] == "detection-night-recall-1280.json":
                recall_settings = json.loads(
                    (path.parent / settings["base"]).read_bytes()
                )
                if recall_settings != {
                    "schema": 4,
                    "base": "detection-candidate-night-v2.json",
                }:
                    raise ValueError("unknown night recall profile")
                base = path.parent / recall_settings["base"]
                if profile == "verified":
                    from .verified import VerifiedNightDetector

                    return VerifiedNightDetector(base)
                return CoreMLDetector(
                    base, night_recall=True, fast_recall=profile == "fast"
                )
            return CoreMLDetector(path.parent / settings["base"])
        if settings.get("schema") == 2:
            from .night_motorcycle import NightMotorcycleDetector

            return NightMotorcycleDetector(
                path, settings, ProfileDetector, device=device
            )
        return ProfileDetector(path, device=device, profile=settings)
    return ObjectDetector(load_config(path, device=device))


@contextmanager
def open_detector(path: Path, *, device: str | None = None):
    """Own a CLI detector and restore process thread settings after inference."""
    with ExitStack() as stack:
        detector = load_detector(path, device=device)
        if hasattr(detector, "close"):
            stack.callback(detector.close)
            import cv2
            import torch

            stack.callback(cv2.setNumThreads, cv2.getNumThreads())
            stack.callback(torch.set_num_threads, torch.get_num_threads())
            cv2.setNumThreads(1)
            torch.set_num_threads(1)
        yield detector
