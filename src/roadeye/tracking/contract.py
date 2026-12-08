"""Immutable frame keys, observations and token-based distance/route joins."""

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass

from roadeye.detection.contract import Detection, make_detection

BUMPER_RANGE = "front_bumper_longitudinal"
OPTICAL_Z = "camera_optical_z"
CLASS_NAMES = ("vehicle", "pedestrian", "motorcycle", "bicycle")


def number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class FrameContext:
    run_id: str
    video_id: str
    segment_id: int
    frame_index: int
    timestamp_ms: float | None

    def __post_init__(self):
        if not all(type(v) is str and v.strip() for v in self.scope[:2]):
            raise ValueError("invalid run_id or video_id")
        if any(
            type(v) is not int or v < 0 for v in (self.segment_id, self.frame_index)
        ):
            raise ValueError("invalid segment_id or frame_index")
        ms = self.timestamp_ms
        if ms is not None and (not number(ms) or ms < 0):
            raise ValueError("invalid timestamp_ms")

    @property
    def scope(self) -> tuple[str, str, int]:
        return self.run_id, self.video_id, self.segment_id


@dataclass(frozen=True)
class Observation:
    detection_index: int
    detection_token: str
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    @classmethod
    def capture(
        cls, context: FrameContext, index: int, obj: Detection
    ) -> "Observation":
        if not isinstance(obj, dict):
            raise TypeError("invalid detection")
        cid, name = obj.get("class_id"), obj.get("class_name")
        score, box = obj.get("confidence"), obj.get("bbox_xyxy")
        if (
            type(cid) is not int
            or not 0 <= cid < len(CLASS_NAMES)
            or name != CLASS_NAMES[cid]
        ):
            raise ValueError("invalid project class")
        if type(box) is not list or not number(score) or not all(map(number, box)):
            raise ValueError("expected JSON detection values")
        make_detection(cid, name, score, box)
        # Hash the wire numbers as supplied, including integer vs float spelling.
        wire = [
            *context.scope,
            context.frame_index,
            context.timestamp_ms,
            index,
            cid,
            score,
            box,
        ]
        token = hashlib.sha256(
            json.dumps(
                wire, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        return cls(index, token, cid, name, score, tuple(box))


@dataclass(frozen=True)
class Assignment:
    observation: Observation
    track_id: int
    association: str
    # Geometry/time permission only. A missing distance must also clear a speed window.
    reuse_speed_history: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class TrackEvent:
    kind: str
    track_id: int
    last_seen_index: int
    last_seen_ms: float | None


@dataclass(frozen=True)
class TrackedFrame:
    context: FrameContext
    objects: tuple[Assignment, ...]
    events: tuple[TrackEvent, ...]

    def join(
        self,
        distances: dict | None = None,
        routes: list[dict] | None = None,
        *,
        include_optical_z: bool = False,
    ) -> list[dict]:
        """Return new rows in detector order. Reject malformed responses with ValueError or TypeError.

        A missing/unusable measurement yields distance=None only for that object.
        Optical depth is opt-in for evaluation. Provenance survives a rejected measurement.
        Route producers may echo the token alone or also its original index.
        """
        scope = asdict(self.context)
        distance_rows = {}
        if distances is not None:
            if not isinstance(distances, dict):
                raise ValueError("bad_batch")
            _check_context(distances, scope, required=True)
            if distances.get("source") not in (
                "measured",
                "synthetic",
                "predicted",
                "ground_truth",
            ) or not all(
                type(distances.get(k)) is str and distances[k].strip()
                for k in ("method_id", "calibration_id")
            ):
                raise ValueError("bad_provenance")
            distance_rows = self._response_rows(
                distances.get("objects"), scope, require_index=True
            )
        route_rows = self._response_rows(
            routes if routes is not None else [], scope, require_index=False
        )
        joined = []
        for assignment in self.objects:
            obs = assignment.observation
            token = obs.detection_token
            distance = None
            provenance = None
            distance_reason = None
            if token in distance_rows:
                row = distance_rows[token]
                provenance = {
                    **{
                        k: distances[k]
                        for k in ("source", "method_id", "calibration_id")
                    },
                    "range_ref": row.get("range_ref"),
                    "measurement_kind": row.get("measurement_kind"),
                }
                if isinstance(row.get("reason"), str):
                    distance_reason = row["reason"]
                distance = _distance_record(
                    scope, obs, row, distances, include_optical_z
                )
            joined.append(
                {
                    **scope,
                    **asdict(obs),
                    "bbox_xyxy": list(obs.bbox_xyxy),
                    "track_id": assignment.track_id,
                    "association": assignment.association,
                    "reasons": list(assignment.reasons),
                    "reuse_speed_history": assignment.reuse_speed_history
                    and distance is not None,
                    "distance": distance,
                    "distance_reason": distance_reason,
                    "range_provenance": deepcopy(provenance),
                    "route": deepcopy(route_rows.get(token)),
                }
            )
        return joined

    def _response_rows(self, rows, scope, *, require_index):
        if type(rows) is not list:
            raise ValueError("bad_batch")
        allowed = {a.observation.detection_token: a for a in self.objects}
        by_token = {}
        indices = set()
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError("bad_batch")
            _check_context(row, scope, required=False)
            idx = row.get("detection_index")
            if require_index or "detection_index" in row:
                if (
                    type(idx) is not int
                    or not 0 <= idx < len(self.objects)
                    or idx in indices
                ):
                    raise ValueError("bad_index")
                indices.add(idx)
            token = row.get("detection_token")
            if type(token) is not str or token not in allowed or token in by_token:
                raise ValueError("bad_token")
            assignment = allowed[token]
            if idx is not None and idx != assignment.observation.detection_index:
                raise ValueError("bad_token")
            if "track_id" in row and (
                type(row["track_id"]) is not int
                or row["track_id"] != assignment.track_id
            ):
                raise ValueError("bad_track_id")
            by_token[token] = row
        return by_token


def _check_context(row, scope, *, required):
    for key, expected in scope.items():
        if required or key in row:
            value = row.get(key)
            if key not in row or isinstance(value, bool) or value != expected:
                raise ValueError("frame_mismatch")
            if key in ("segment_id", "frame_index") and type(value) is not int:
                raise ValueError("frame_mismatch")


def _distance_record(scope, observation, row, batch, include_optical_z):
    ms = row.get("measured_timestamp_ms")
    value = row.get("distance_m")
    if (
        row.get("range_ref")
        not in ((BUMPER_RANGE, OPTICAL_Z) if include_optical_z else (BUMPER_RANGE,))
        or batch["source"] == "predicted"
        or any(
            row.get(k, batch[k]) != batch[k]
            for k in ("source", "method_id", "calibration_id")
        )
        or any(
            record.get(k, expected) != expected
            for record in (row, batch)
            for k, expected in (
                ("unit", "m"),
                ("distance_unit", "m"),
                ("error_unit", "m"),
                ("timestamp_unit", "ms"),
            )
        )
        or row.get("quality") != "ok"
        or row.get("measurement_kind") != "observed"
        or not number(value)
        or value <= 0
        or not number(ms)
        or ms != scope["timestamp_ms"]
    ):
        return None
    error = row.get("error_m")
    return {
        **scope,
        "detection_index": observation.detection_index,
        "detection_token": observation.detection_token,
        "distance_m": value,
        "error_m": error if number(error) and error >= 0 else None,
        "range_ref": row["range_ref"],
        **{k: batch[k] for k in ("source", "method_id", "calibration_id")},
    }
