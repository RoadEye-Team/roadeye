"""Diagnostic video overlay in the original image coordinate system."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import LaneConfig
from .contract import LaneChangeEvent, PathResult, Polyline

if TYPE_CHECKING:
    from .example import PathDetection

PANEL_WIDTH = 560
RAW = (238, 104, 231)
MEASURED = (250, 237, 75)
TRACK = (255, 142, 75)
HELD = (65, 169, 255)
EGO = (80, 234, 255)
TARGET = (255, 152, 217)
BEFORE = (223, 226, 237)
FINAL = (90, 225, 130)
TEXT = (217, 226, 235)


@dataclass(frozen=True)
class PreviewFrame:
    name: str
    index: int
    count: int
    timestamp_ms: int
    fps: float
    lane_ms: float
    object_ms: float | None
    lane_device: str
    object_device: str
    encoder: str
    last_event: LaneChangeEvent | None
    event_count: int


def _format(value: float | None, digits: int = 0) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def _stroke(frame, polyline: Polyline, color, width=2, *, closed=False):
    if len(polyline) >= 2:
        cv2.polylines(
            frame, [np.rint(polyline).astype(np.int32)], closed, color, width, cv2.LINE_AA,
        )


def _put(frame, label, position, color=TEXT, size=0.52, *, shadow=False):
    if shadow:
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, size, (9, 14, 20), 4, cv2.LINE_AA)
    cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def max_outline_shift(before: Polyline, after: Polyline) -> float | None:
    """Compare the two outlines at the same image rows, including all knots."""
    if before == after:
        return 0.0
    left_right = []
    for outline in (before, after):
        points = np.asarray(outline, dtype=np.float64)
        turn = int(np.argmax(points[:, 1])) + 1
        left_right.append((points[:turn], points[turn:][::-1]))
    shifts = []
    for original, smooth in zip(*left_right, strict=True):
        if min(len(original), len(smooth)) < 2:
            return None
        rows = np.union1d(original[:, 1], smooth[:, 1])
        x0 = np.interp(rows, original[:, 1], original[:, 0])
        x1 = np.interp(rows, smooth[:, 1], smooth[:, 0])
        shifts.append(float(np.max(np.abs(x1 - x0))))
    return max(shifts)


def render_diagnostics(
    frame: NDArray[np.uint8],
    result: PathResult,
    diagnostics: dict,
    info: PreviewFrame,
    config: LaneConfig,
    detections: list["PathDetection"] | None,
) -> NDArray[np.uint8]:
    height, width = frame.shape[:2]
    road = frame.copy()
    polygon = result["path_polygon"]
    held = result.get("observation") == "held"
    path_color = HELD if held else FINAL
    if polygon:
        tinted = road.copy()
        cv2.fillPoly(tinted, [np.rint(polygon).astype(np.int32)], path_color)
        cv2.addWeighted(tinted, 0.20, road, 0.80, 0, road)
        _stroke(road, polygon, path_color, 3, closed=True)
    _stroke(road, diagnostics.get("before_outline") or [], BEFORE, 1, closed=True)

    ref_y = height * config.reference_y_ratio
    ego_x = width * config.ego_x_ratio
    row = round(ref_y)
    cv2.line(road, (0, row), (width - 1, row), (111, 121, 139), 1, cv2.LINE_AA)
    cv2.drawMarker(road, (round(ego_x), row), EGO, cv2.MARKER_CROSS, 23, 2, cv2.LINE_AA)

    tracks = diagnostics.get("tracks", [])
    measures = diagnostics.get("measurements", [])
    raw = diagnostics.get("raw_lanes", [])
    for lane in measures:
        _stroke(road, lane, MEASURED, 2)
    for lane in raw:
        for x, y in lane:
            cv2.circle(road, (round(x), round(y)), 3, RAW, -1, cv2.LINE_AA)
    for index, lane in enumerate(result["lanes"]):
        track = tracks[index] if index < len(tracks) else None
        color = HELD if track and track["age_ms"] else TRACK
        _stroke(road, lane, color, 2)
        if track and lane:
            x, y = lane[-1]
            _put(road, f"T{track['id']}", (round(x) + 4, round(y) - 4), color, shadow=True)

    for edge in (diagnostics.get("source_lane") or {}).values():
        _stroke(road, edge, TRACK, 2)
    for edge in (result["ego_lane"] or {}).values():
        _stroke(road, edge, EGO, 3)
    target = diagnostics.get("target_lane")
    change = result.get("lane_change")
    direction = change["direction"] if change else None
    if target and direction:
        _stroke(road, target[direction], TARGET, 3)
        _stroke(road, target["right" if direction == "left" else "left"], TARGET, 2)

    for detection in detections or ():
        x1, y1, x2, y2 = (round(value) for value in detection["bbox_xyxy"])
        anchor = (round((detection["bbox_xyxy"][0] + detection["bbox_xyxy"][2]) / 2), y2)
        inside = detection["in_path"]
        color = FINAL if inside else (180, 194, 209) if inside is False else HELD
        state = "IN" if inside else "OUT" if inside is False else "N/A"
        cv2.rectangle(road, (x1, y1), (x2, y2), color, 2)
        cv2.drawMarker(road, anchor, color, cv2.MARKER_DIAMOND, 12, 2, cv2.LINE_AA)
        _put(road, f"{detection['class_name']} #{detection['class_id']}  "
             f"{detection['confidence']:.2f}  {state}", (x1, max(18, y1 - 7)),
             color, shadow=True)
        _put(road, f"({x1},{y1}) ({x2},{y2})", (x1, min(height - 6, y2 + 17)),
             color, 0.44, shadow=True)

    panel = np.full((height, PANEL_WIDTH, 3), (24, 21, 18), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, height - 1), (89, 76, 62), 2)
    lines: list[tuple[str, tuple[int, int, int]]] = []

    def line(label, color=TEXT):
        lines.append((label, color))

    def heading(label):
        line(f"  {label}", (255, 195, 140))

    line(f"{info.name}     {width} x {height}", BEFORE)
    line(f"Frame {info.index + 1:,} / {info.count:,}    t={info.timestamp_ms / 1000:.3f} s    {info.fps:.2f} fps")
    line(f"Lane {info.lane_device} {info.lane_ms:.1f} ms  |  Objects {info.object_device} {_format(info.object_ms, 1)} ms")
    processing_ms = info.lane_ms + (info.object_ms or 0)
    line(f"Inference {processing_ms:.1f} ms ({_format(1000 / processing_ms if processing_ms else None, 1)} fps)  |  {info.encoder}")
    heading("PATH")
    line(f"{result['status'].upper()} / {result.get('observation', '--').upper()}     {result['reason'] or ''}", path_color if polygon else HELD)
    line(f"Observation age {_format(result.get('observation_age_ms'))} ms  /  hold {diagnostics.get('hold_ms', '--')} ms")
    line(f"Raw {len(raw)} lanes / {sum(map(len, raw))} points   |   Fitted {diagnostics.get('fitted_count', '--')}")
    line(f"Measured {len(measures)}   |   Confirmed tracks {len(tracks)} / {diagnostics.get('track_count', '--')}")
    shape = np.asarray(polygon or [], dtype=np.float32)
    area = cv2.contourArea(shape) if polygon else None
    span = float(np.ptp(shape[:, 1])) if polygon else None
    line(f"Outline {len(shape)} vertices  |  Area {_format(area)} px2  |  Span {_format(span)} px")
    before = diagnostics.get("before_outline")
    shift = max_outline_shift(before, polygon) if before and polygon else None
    line(f"Outline max lateral shift {_format(shift, 2)} px  |  Scan row {ref_y:.1f} px")
    edges = []
    for edge in (result["ego_lane"] or {}).values():
        x, y = np.asarray(edge).T
        edges.append(float(np.interp(ref_y, y, x)) if y[0] <= ref_y <= y[-1] else None)
    left, right = edges if len(edges) == 2 else (None, None)
    lane_width = right - left if right is not None and left is not None else None
    offset = (ego_x - left) / lane_width if lane_width and left is not None else None
    line(f"Ego x {ego_x:.1f}  |  Left {_format(left, 1)}  /  Right {_format(right, 1)} px")
    line(f"Width {_format(lane_width, 1)} px  |  Nominal {_format(diagnostics.get('nominal_width_px'), 1)} px  |  Offset {_format(offset, 3)}")
    heading("LANE CHANGE")
    state = change["state"] if change else "off"
    line(f"{state.upper()}   {direction or '--'}  |  Expanded path {'yes' if diagnostics.get('expanded_path') else 'no'}")
    line(f"Maneuver {_format(diagnostics.get('maneuver_ms'))} ms  |  Settling {_format(diagnostics.get('settling_ms'))} ms")
    line(f"Observed approach {diagnostics.get('observed_approach', '--')}  |  Confirmed events {info.event_count}")
    event = info.last_event
    if event:
        line(f"{event['direction'].upper()}  cross {event['transition_ms']} / confirm {event['confirmed_ms']} ms"
             f"  (+{event['confirmed_ms'] - event['transition_ms']})", FINAL)
    else:
        line("Last confirmation --")
    heading("TEMPORAL TRACKS")
    line(f"Ego IDs {diagnostics.get('ego_ids') or '--'}   |   Pending {diagnostics.get('pending_pair') or '--'} x {diagnostics.get('pending_frames', 0)}")
    line(" ID        Age ms            vx px/s          Gain          Hits")
    for track in tracks:
        line(f"T{track['id']:<4}      {track['age_ms']:>4}             {track['lateral_px_s']:>7.1f}          "
             f"{_format(track['gain'], 2):>5}         {track['observations']}",
             HELD if track["age_ms"] else TRACK)
    heading("OBJECTS")
    if detections is not None:
        in_count = sum(item["in_path"] is True for item in detections)
        out_count = sum(item["in_path"] is False for item in detections)
        line(f"{len(detections)} detected    IN {in_count}    OUT {out_count}    N/A {len(detections) - in_count - out_count}")
    else:
        line("Detector off")
    heading("OVERLAY LEGEND")
    line("Raw model points", RAW)
    line("Current observation curves", MEASURED)
    line("Tracked curves / change source", TRACK)
    line("Predicted curves / held path", HELD)
    line("Ego boundaries / reference cross", EGO)
    line("Target / shared boundary", TARGET)
    line("Before outline smoothing", BEFORE)
    line("Final observed drivable path", FINAL)
    step = min(27, (height - 28) / (len(lines) + 1))
    font = min(0.51, step / 38)
    for index, (label, color) in enumerate(lines):
        _put(panel, label, (18, round(16 + (index + 1) * step)), color, font)
    return np.concatenate((road, panel), axis=1)
