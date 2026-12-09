"""Adapt the role-1 box-height runner's optical depths to the tracking contract."""

from dataclasses import asdict

from .contract import OPTICAL_Z, FrameContext, Observation, _check_context, number

_DEFINITION = "camera_optical_axis_depth_at_object_bottom_center_approximation"


def optical_distance_batch(
    context: FrameContext,
    detections: list,
    response: dict,
    *,
    method_id: str,
    calibration_id: str,
) -> dict:
    """Bind a complete runner reply to the original request, including run/segment via tokens."""
    scope = asdict(context)
    if not isinstance(response, dict):
        raise TypeError("bad_batch")
    _check_context(response, scope, required=False)
    if not {"video_id", "frame_index", "timestamp_ms"} <= response.keys():
        raise ValueError("frame_mismatch")
    if (
        response.get("unit") != "m"
        or response.get("distance_definition") != _DEFINITION
    ):
        raise ValueError("unknown optical distance definition or unit")
    rows = response.get("distances")
    if type(rows) is not list or len(rows) != len(detections):
        raise ValueError("incomplete runner response")
    objects = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("bad runner row")
        _check_context(row, scope, required=False)
        index = row.get("detection_index")
        if type(index) is not int or not 0 <= index < len(rows) or index in objects:
            raise ValueError("bad_index")
        original = detections[index]
        obs = Observation.capture(context, index, original)
        sent_index = original.get("detection_index", index)
        if type(sent_index) is not int or index != sent_index:
            raise ValueError("bad_index")
        if (
            row.get("detection_token") != obs.detection_token
            or original.get("detection_token", obs.detection_token)
            != obs.detection_token
            or type(row.get("class_id")) is not int
            or row["class_id"] != obs.class_id
            or row.get("detection_id") != original.get("detection_id")
        ):
            raise ValueError("bad_token")
        value, reason = row.get("distance_m"), row.get("reason")
        valid = row.get("valid")
        if not {"distance_m", "reason"} <= row.keys() or not (
            (valid is True and number(value) and value > 0 and reason is None)
            or (
                valid is False
                and value is None
                and isinstance(reason, str)
                and reason.strip()
            )
        ):
            raise ValueError("invalid runner measurement")
        objects[index] = {
            "detection_index": index,
            "detection_token": obs.detection_token,
            "range_ref": OPTICAL_Z,
            "measurement_kind": "observed",
            "quality": "ok" if valid else "invalid",
            "reason": reason,
            "distance_m": value,
            "measured_timestamp_ms": context.timestamp_ms,
            "error_m": None,
        }
    return {
        **scope,
        "method_id": method_id,
        "calibration_id": calibration_id,
        "source": "measured",
        "unit": "m",
        "objects": [objects[i] for i in range(len(rows))],
    }
