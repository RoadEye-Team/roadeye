"""Night-only filtering of RoadEye detector outputs, before tracking.

One instance per video. Feed monotonically increasing timestamps in ms for
video, or None for independent stills. No app or camera settings are changed.
"""

import hashlib
import json
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2
import numpy as np

from .contract import validate_frame
from .coreml import _verified_package
from .coreml_native import (
    CoreMLModel,
    IsolatedCoreMLModel,
    load_bridge,
    read_regular_asset,
)

BATCH = 4
PIXELS = 3 * 128 * 128


@contextmanager
def open_night_verifier(directory, bridge_path, *, manifest_sha256, isolated=False):
    """Use one trusted verifier bundle per stream. No PyTorch inference fallback."""
    directory = Path(directory)
    manifest = read_regular_asset(directory / "files.json", 64 * 1024)
    if hashlib.sha256(manifest).hexdigest() != manifest_sha256:
        raise ValueError("Night verifier manifest checksum mismatch")
    hashes = json.loads(manifest)
    bridge = None if isolated else load_bridge(Path(bridge_path))
    with ExitStack() as stack:

        def load(name):
            with _verified_package(directory / f"{name}.mlpackage", hashes) as snapshot:
                if isolated:
                    model = IsolatedCoreMLModel(
                        bridge_path, snapshot, (BATCH, PIXELS + 3), (BATCH, 8), 2
                    )
                else:
                    model = CoreMLModel(bridge, snapshot, (BATCH, 8), 2)
                stack.callback(model.close)
                return model

        yield NightVerifier(load("fp16"), load("fp32"))


def area(box):
    x, y, r, b = box
    return max(r - x, 0) * max(b - y, 0)


def intersect(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    v = intersect(a, b)
    return v / max(area(a) + area(b) - v, 1e-7)


def lower_vehicle(box, vehicles):
    x, y, r, b = box
    for car in vehicles:
        left, t, u, v = car
        if (
            (v - t) > 1.40 * (b - y)
            and r - x <= 1.15 * (u - left)
            and (y + b) / 2 >= (t + v) / 2
            and intersect(box, car) > 0.70 * area(box)
            and abs(v - b) < 0.18 * (v - t)
        ):
            return True
    return False


def patch(frame, box):
    x, y, r, b = box
    w, h = r - x, b - y
    H, W = frame.shape[:2]
    crop = frame[
        max(0, int(y - 0.14 * h)) : min(H, math.ceil(b + 0.14 * h)),
        max(0, int(x - 0.14 * w)) : min(W, math.ceil(r + 0.14 * w)),
    ]
    tile = np.full((128, 128, 3), 114, np.uint8)
    if crop.size:
        scale = 128 / max(crop.shape[:2])
        a, c = [max(1, round(s * scale)) for s in crop.shape[:2]]
        j, k = (128 - a) // 2, (128 - c) // 2
        tile[j : j + a, k : k + c] = cv2.resize(crop, (c, a))[:, :, ::-1]
    return tile


def reason(c, p, b, margin, under, shape):
    """Static eligibility. Scores here are PR #67 post-fusion scores."""
    if c == 0:
        return None
    if p < 0.005:
        return "rounds_to_zero"
    x, y, r, v = b
    if c in (2, 3) and (r - x) * (v - y) > 0.32 * shape[0] * shape[1] and margin < 0:
        return "oversized_weak"
    if under and c in (2, 3) and p < 0.82 and (v - y) < 2.2 * (r - x):
        return "vehicle_lower_edge"
    if c == 1 and (r - x) > 0.88 * (v - y) and margin < -0.5 and p < 0.65:
        return "wide_person"
    if p < (0, 0.018, 0.016, 0.007)[c] and margin < -0.25:
        return "weak_candidate"
    if margin < (-1, -1.45, -1.8, -1.3)[c] and p < (0, 0.35, 0.04, 0.30)[c]:
        return "appearance"
    return None


def motion_matches(box, vehicle, old, car):
    # Compare the candidate's movement against the bottom of the same vehicle.
    def offset(o, v):
        return (
            (o[0] + o[2] - v[0] - v[2]) / (2 * (v[2] - v[0])),
            (o[3] - v[3]) / (v[3] - v[1]),
        )

    return (
        iou(vehicle, car) > 0.55
        and iou(box, old) > 0.25
        and math.dist(offset(box, vehicle), offset(old, car)) < 0.09
    )


def orange_surface(frame, box):
    x, y, r, b = map(int, box)
    region = frame[y:b, x:r]
    if not region.size:
        return False
    h, s, v = cv2.split(cv2.cvtColor(cv2.resize(region, (32, 32)), cv2.COLOR_BGR2HSV))
    return np.mean((h <= 21) & (s >= 105) & (v >= 85)) > 0.12


def _near_boundary(d, row):
    """Use FP32 near a decision threshold so rounding rarely flips a decision."""
    c, p = d["class_id"], d["confidence"]
    score = row[c - 1]
    # These raw linear margins are not confidence percentages.
    tol = 0.03
    if p < 0.09 and abs(score - 3) <= tol:
        return True
    if p < (0, 0.018, 0.016, 0.007)[c] and abs(score + 0.25) <= tol:
        return True
    if p < (0, 0.35, 0.04, 0.30)[c] and abs(score - (-1, -1.45, -1.8, -1.3)[c]) <= tol:
        return True
    if c == 1:
        return p < 0.65 and abs(score + 0.5) <= tol
    if abs(score) <= tol or (0.12 < p < 0.82 and abs(score - 1.5) <= tol):
        return True
    return c == 3 and p < 0.1 and any(abs(row[3] - t) <= tol for t in (-1, 0.5, 1.5))


def _predict(model, frame, boxes, ids):
    """Pack planar RGB and three regression features for the single-input bridge."""
    predictions = {}
    for start in range(0, len(ids), BATCH):
        batch = ids[start : start + BATCH]
        inputs = np.zeros((BATCH, PIXELS + 3), dtype=np.float32)
        for row, i in zip(inputs, batch):
            d = boxes[i]
            b = d["bbox_xyxy"]
            w, h = b[2] - b[0], b[3] - b[1]
            row[:PIXELS].reshape(3, 128, 128)[:] = patch(frame, b).transpose(2, 0, 1)
            if d["class_id"] == 3:
                row[PIXELS:] = (
                    math.log(w / h),
                    0.2 * math.log(w / 100),
                    0.1 * math.log(d["confidence"] / 0.05),
                )
        values = model.predict(inputs)
        if values.shape != (BATCH, 8) or not np.isfinite(values).all():
            raise ValueError("Invalid night verifier output")
        predictions.update(zip(batch, values.tolist()))
    return predictions


def _eligible_bike(frame, d, cars, old_cars):
    p, b = d["confidence"], d["bbox_xyxy"]
    w, h = b[2] - b[0], b[3] - b[1]
    if p < 0.005:
        if p < (0.001 if h >= 140 else 0.002) or w > h or min(w, h) < 32:
            return False
    elif w >= 0.8 * h:
        return False
    return (
        area(b) <= 0.32 * frame.shape[0] * frame.shape[1]
        and not lower_vehicle(b, cars + old_cars)
        and not any(
            intersect(b, car) > 0.65 * area(b) and area(b) < 0.65 * area(car)
            for car in cars
        )
        and not orange_surface(frame, b)
    )


def _refine(frame, b, offsets):
    x, y, r, v = b
    w, h = r - x, v - y
    if max(w, h) >= 100:
        return b
    dx, dy, dw, dh = (max(-0.35, min(0.35, 0.25 * t)) for t in offsets)
    cx, cy = (x + r) / 2 + dx * w, (y + v) / 2 + dy * h
    rx, ry = math.exp(dw) * w / 2, math.exp(dh) * h / 2
    a = [
        max(0.0, cx - rx),
        max(0.0, cy - ry),
        min(float(frame.shape[1]), cx + rx),
        min(float(frame.shape[0]), cy + ry),
    ]
    return a if area(a) > 0 else b


class NightVerifier:
    """Share one feature pass across all classes and box refinement."""

    def __init__(self, model, reference=None):
        self.model = model
        self.reference = reference
        self.reset()

    def reset(self):
        self.last = None
        self.attached = []
        self.cars = []
        self.previous = []
        self.history = []

    def apply(self, frame, boxes, timestamp_ms=None):
        """Return accepted detections and a separate rejection audit. Keep original scores."""
        try:
            return self._apply(frame, boxes, timestamp_ms)
        except BaseException:
            # A failed or interrupted frame breaks consecutive evidence, even within 250 ms.
            self.reset()
            raise

    def _apply(self, frame, boxes, ts):
        validate_frame(frame)
        if ts is None or self.last is None or not 0 < ts - self.last <= 250:
            self.reset()
        # Snapshot coordinates for history. Callers may reuse the detection lists.
        cars = [tuple(d["bbox_xyxy"]) for d in boxes if d["class_id"] == 0]
        # Include recoverable low-score crops in the same pass as ordinary ones.
        ids = [
            i
            for i, d in enumerate(boxes)
            if d["class_id"]
            and (
                d["confidence"] >= 0.005
                or (d["class_id"] == 3 and _eligible_bike(frame, d, cars, self.cars))
            )
        ]
        predictions = _predict(self.model, frame, boxes, ids)
        if self.reference is not None:
            uncertain = [i for i in ids if _near_boundary(boxes[i], predictions[i])]
            predictions.update(_predict(self.reference, frame, boxes, uncertain))
        margins = {i: row[boxes[i]["class_id"] - 1] for i, row in predictions.items()}
        decisions = [None] * len(boxes)
        current = []
        attached = []
        for i, d in enumerate(boxes):
            c, p, b = d["class_id"], d["confidence"], d["bbox_xyxy"]
            if not c:
                continue
            score = margins.get(i)
            prior = [old for k, old in self.previous if k == c and iou(old, b) > 0.35]
            matched = [car for car in cars if lower_vehicle(b, [car])]
            under = bool(matched)
            why = reason(c, p, b, score, under, frame.shape)
            if why == "vehicle_lower_edge" and prior and score > 1.5 and p > 0.12:
                why = None
            if why is None and c in (2, 3) and p < 0.38:
                # Ignore one missing vehicle detection when its rear is still visible.
                if not prior and lower_vehicle(b, self.cars):
                    why = "recent_vehicle"
                for car in cars:
                    if intersect(car, b) < 0.65 * area(b) or area(b) > 0.65 * area(car):
                        continue
                    attached.append((c, tuple(b), car))
                    if (not prior and (p < 0.10 or score < 0)) or any(
                        k == c and motion_matches(b, car, old, v)
                        for k, old, v in self.attached
                    ):
                        why = "vehicle_part"
                        break
            if why is None:
                x, y, r, v = b
                if (
                    p < 0.09
                    and r - x > 0.7 * (v - y)
                    and orange_surface(frame, b)
                    and score < 3
                ):
                    why = "reflective_surface"
            if why is None:
                current.append((c, tuple(b)))
                if ts is not None and p < (0, 0.09, 0.15, 0.05)[c] and not prior:
                    why = "pending_repeat"
            decisions[i] = why

        bike_ids = [
            i
            for i in ids
            if boxes[i]["class_id"] == 3
            and (
                decisions[i] is None
                or decisions[i] == "rounds_to_zero"
                or (
                    decisions[i] in ("weak_candidate", "appearance")
                    and _eligible_bike(frame, boxes[i], cars, self.cars)
                )
            )
        ]
        refined = self._bicycles(frame, ts, boxes, bike_ids, predictions, decisions)
        self.last = ts
        keep = [refined.get(i, d) for i, d in enumerate(boxes) if decisions[i] is None]
        audit = [
            dict(d, reason=decisions[i], appearance=margins.get(i))
            for i, d in enumerate(boxes)
            if decisions[i] is not None
        ]
        self.cars = cars
        self.attached = attached
        self.previous = current
        return keep, audit

    def _bicycles(self, frame, ts, boxes, eligible, predictions, decisions):
        current = []
        selected = []
        refined = {}
        for i in sorted(eligible, key=lambda i: -boxes[i]["confidence"]):
            d = boxes[i]
            p, b = d["confidence"], d["bbox_xyxy"]
            w, h = b[2] - b[0], b[3] - b[1]
            margin = predictions[i][3]
            recovering = decisions[i] is not None
            if recovering and (
                (p < 0.005 and margin < 1.5) or (p < 0.02 and margin < -1)
            ):
                continue
            if (p < 0.1 and w >= 0.75 * h and margin < 0.5) or (
                p < 0.05 and w > 1.5 * h
            ):
                decisions[i] = "bike_weak_shape"
                continue
            a = _refine(frame, b, predictions[i][4:])
            if any(iou(a, z) > 0.55 for z in selected):
                decisions[i] = "bike_duplicate"
                continue
            count = 1 + max(
                (n for old, n in self.history if iou(old, b) > 0.35), default=0
            )
            current.append((tuple(b), min(count, 3)))
            if recovering and ts is not None and count < 3:
                decisions[i] = "bike_pending_repeat"
                continue
            selected.append(a)
            decisions[i] = None
            if a != b:
                refined[i] = dict(d, bbox_xyxy=a)
        self.history = current
        return refined
