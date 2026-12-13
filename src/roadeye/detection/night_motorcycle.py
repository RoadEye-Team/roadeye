"""Refine motorcycle detections on frames that the packaged lighting model marks as night."""

import hashlib
import json
from numbers import Real
from pathlib import Path

from .candidate import load_components
from .contract import make_detection, validate_frame
from .detector import INFERENCE_MAX_DET
from .fusion import combine
from .lighting import frame_probability


class NightMotorcycleDetector:
    def __init__(
        self, path: Path, settings, base_factory, *, device: str | None = None
    ):
        models = settings["models"]
        self.layers = settings["layers"]
        self.threshold = settings["threshold"]
        if not self.layers or not 0 <= self.threshold <= 1:
            raise ValueError("invalid motorcycle profile")
        sources = [layer["source"] for layer in self.layers]
        if len(set(sources)) != len(sources) or set(sources) - {"phase1"} != set(
            models
        ):
            raise ValueError("motorcycle sources do not match model definitions")
        if (
            any(not 0 < layer["weight"] <= 1 for layer in self.layers)
            or self.layers[0]["weight"] != 1
        ):
            raise ValueError("invalid motorcycle fusion weights")

        settings_path = path.parent / settings["base"]
        profile_bytes = settings_path.read_bytes()
        if hashlib.sha256(profile_bytes).hexdigest() != settings["base_sha256"]:
            raise ValueError("base profile digest mismatch")
        self.base = base_factory(
            settings_path, profile=json.loads(profile_bytes), device=device
        )
        try:
            self.models = load_components(path.parent, models, device=device)
        except BaseException:
            del self.base
            raise

    def detect(self, frame, *, conf=None):
        validate_frame(frame)
        if conf is not None and (
            isinstance(conf, bool) or not isinstance(conf, Real) or not 0 <= conf <= 1
        ):
            raise ValueError("conf must be within [0, 1]")
        if frame_probability(frame, self.base.lighting) < 0.5:
            return self.base.detect(frame, conf=conf)

        return self.prepare(frame, night=True)(conf)

    def prepare(self, frame, *, night):
        """Fuse one frame once, then select operating and low-score boxes separately."""
        mode = "night" if night else "day"
        initial = self.base.candidates(frame, mode, 0.0)
        merged = None

        def select(conf=None):
            nonlocal merged
            if not night:
                return [
                    obj
                    for obj in initial
                    if obj["confidence"]
                    > (
                        self.base.rules[obj["class_id"]]["day"]["threshold"]
                        if conf is None
                        else conf
                    )
                ][:INFERENCE_MAX_DET]

            # Retain the original top-300 ordering before applying each cutoff.
            result = []
            overflow = []
            for rank, obj in enumerate(initial):
                category = obj["class_id"]
                if category == 2:
                    continue
                cut = (
                    self.base.rules[category]["night"]["threshold"]
                    if conf is None
                    else conf
                )
                if obj["confidence"] > cut:
                    if rank < INFERENCE_MAX_DET:
                        result.append(obj)
                    else:
                        overflow.append(obj)
            if len(result) == INFERENCE_MAX_DET:
                return result
            if merged is None:
                merged = self._motorcycles(frame, initial)
            cut = self.threshold if conf is None else conf
            for x, y, right, bottom, score, _ in merged:
                if score > cut:
                    result.append(
                        make_detection(
                            2, "motorcycle", float(score), [x, y, right, bottom]
                        )
                    )
                    if len(result) == INFERENCE_MAX_DET:
                        break
            result.extend(overflow[: INFERENCE_MAX_DET - len(result)])
            return sorted(result, key=lambda obj: -obj["confidence"])

        return select

    def _motorcycles(self, frame, initial):
        merged = None
        for layer in self.layers:
            name = layer["source"]
            proposals = (
                initial
                if name == "phase1"
                else self.models[name].detect(frame, conf=0.001)
            )
            boxes = [
                [*obj["bbox_xyxy"], obj["confidence"], 2]
                for obj in proposals
                if obj["class_id"] == 2
            ]
            merged = (
                boxes
                if merged is None
                else combine(merged, boxes, [layer["weight"]] * 4)
            )
        return merged
