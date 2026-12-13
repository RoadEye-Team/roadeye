"""RoadEye phase 2 with the evaluated 1280-pixel night recall supplement."""

import logging
from dataclasses import replace
from numbers import Real

import torch

from .config import load_config
from .contract import validate_frame
from .detector import INFERENCE_MAX_DET, ObjectDetector
from .lighting import NIGHT_RECALL_THRESHOLD, frame_probability

log = logging.getLogger(__name__)

# Effective, calibrated strict floors by class and proposal source (tie order).
COCO_BICYCLE_FLOOR = 0.005
RULES = (
    (1, (("raw", 0.037), ("coco", 0.037))),
    (2, (("quality", 0.033),)),
    (3, (("coco", COCO_BICYCLE_FLOOR), ("quality", 0.003))),
)


def overlaps(box, other, threshold=0.55):
    left, top, right, bottom = box
    x, y, u, v = other
    intersection = max(0, min(right, u) - max(left, x)) * max(
        0, min(bottom, v) - max(top, y)
    )
    union = (right - left) * (bottom - top) + (u - x) * (v - y) - intersection
    return intersection >= threshold * union


def supplement(primary, streams, scales):
    output = list(primary)
    quota = (INFERENCE_MAX_DET - len(primary)) // len(RULES)
    for category, sources in RULES:
        boxes = [obj["bbox_xyxy"] for obj in primary if obj["class_id"] == category]
        candidates = (
            obj
            for name, floor in sources
            for obj in streams[name]
            if obj["class_id"] == category and obj["confidence"] > floor
        )
        added = 0
        for obj in sorted(candidates, key=lambda obj: -obj["confidence"]):
            if added >= quota:
                break
            if any(overlaps(obj["bbox_xyxy"], box) for box in boxes):
                continue
            boxes.append(obj["bbox_xyxy"])
            output.append(dict(obj, confidence=obj["confidence"] * scales[category]))
            added += 1
    return sorted(output, key=lambda obj: -obj["confidence"])


class NightRecallDetector:
    def __init__(self, phase2, directory, *, device):
        self.phase2 = phase2
        # The measured profile used CPU for phase 2 and MPS for the 1280 passes.
        # An explicit device override applies to all passes.
        aux_device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.aux = {}
        for name, filename, floor in (
            ("coco", "candidate-coco26m_960.toml", COCO_BICYCLE_FLOOR),
            ("quality", "candidate-quality1_768.toml", 0.001),
        ):
            config = load_config(directory / filename, device=aux_device)
            self.aux[name] = ObjectDetector(
                replace(config, imgsz=1280, conf=floor, class_conf={}),
                project_classes=(1, 2, 3),
            )

    @staticmethod
    def _optional_stream(name, predict, *args):
        try:
            return predict(*args)
        except Exception as error:  # noqa: BLE001 — isolate optional detectors
            # The primary detections and other streams remain usable for this frame.
            log.warning(
                "Skipping night recall stream %s for this frame: %r", name, error
            )
            return []

    def detect(
        self, frame, *, conf=None, start_aux=None, probability=None, schedule=None
    ):
        """With conf, additionally filter the emitted operating scores."""
        validate_frame(frame)
        if conf is not None and (
            isinstance(conf, bool) or not isinstance(conf, Real) or not 0 <= conf <= 1
        ):
            raise ValueError("conf must be within [0, 1]")
        if probability is None:
            probability = frame_probability(frame, self.phase2.base.lighting)
        select = self.phase2.prepare(frame, night=probability >= 0.5)
        primary = select()
        has_room = len(primary) <= INFERENCE_MAX_DET - len(RULES)
        eligible = probability >= NIGHT_RECALL_THRESHOLD and has_room
        if not eligible and schedule is not None:
            schedule.reset()
        if eligible:
            run_aux = schedule is None or schedule.due(frame.shape, probability)
            if run_aux and start_aux is not None:
                start_aux()
            streams = {"raw": self._optional_stream("raw", select, 0.001)}
            for name, detector in self.aux.items():
                streams[name] = (
                    self._optional_stream(name, detector.detect, frame)
                    if run_aux
                    else []
                )
            mode = "night" if probability >= 0.5 else "day"
            scales = [rule[mode]["threshold"] for rule in self.phase2.base.rules]
            if mode == "night":
                scales[2] = self.phase2.threshold
            primary = supplement(primary, streams, scales)
        if conf is None:
            return primary
        return [obj for obj in primary if obj["confidence"] > conf]


class ScheduledRecall:
    """Per-video cadence for the two 1280 passes. Never reuse previous boxes."""

    def __init__(self, detector, interval):
        if not isinstance(getattr(detector, "recall", detector), NightRecallDetector):
            raise TypeError("Auxiliary options require a night recall profile")
        if type(interval) is not int:
            raise TypeError("auxiliary interval must be an integer")
        if interval < 1:
            raise ValueError("auxiliary interval must be a positive integer")
        self.detector = detector
        self.interval = interval
        self.reset()

    def reset(self):
        self.previous = None
        self.remaining = 0

    def due(self, shape, probability):
        key = (shape, probability >= 0.5)
        if self.previous != key or self.remaining == 0:
            self.previous = key
            self.remaining = self.interval - 1
            return True
        self.remaining -= 1
        return False

    def detect(self, frame):
        try:
            return self.detector.detect(frame, schedule=self)
        except BaseException:
            self.reset()
            raise
