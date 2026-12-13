"""경로 다각형과 판정 결과를 원본 프레임의 복사본에 그린다."""

import cv2
import numpy as np
from numpy.typing import NDArray

from .judge import Display

# OpenCV BGR. 경로 밖 회색, 경로 안 녹색 (contract.md),
# 주의 주황, 높음 빨강 (4·5차 회의 결정), 경로 판정 불가 회색 (12/9 팀 합의)
COLORS: dict[Display, tuple[int, int, int]] = {
    "out_of_path": (160, 160, 160),
    "path_unknown": (120, 120, 120),
    "in_path": (0, 200, 0),
    "caution": (0, 140, 255),
    "danger": (0, 0, 255),
}
PATH_FILL = (0, 160, 0)
# 차선을 못 찾아 대신 쓴 기본 사다리꼴. 실제 경로와 구분되게 채우지 않고 선만 그린다.
FALLBACK_LINE = (0, 220, 220)
LANE_COLOR = (255, 160, 0)  # 검출 차선, 파랑 계열 (경로 모듈 미리보기와 같은 계열)
LANE_CHANGE_LINE = (0, 150, 255)
LANE_CHANGE_BANNER = (0, 85, 175)
PATH_ALPHA = 0.25


def render_frame(
    frame: NDArray[np.uint8], record: dict, *, show_track_id: bool = True
) -> NDArray[np.uint8]:
    """입력 프레임은 바꾸지 않고 그림을 그린 새 배열을 반환한다."""
    canvas = frame.copy()
    path = record.get("path") or {}
    # 경로 모듈이 찾은 차선. 경로가 왜 그렇게 나왔는지 확인할 수 있게 얇게 그린다.
    for lane in path.get("lanes") or []:
        if len(lane) >= 2:
            points = np.round(np.asarray(lane, dtype=np.float64)).astype(np.int32)
            cv2.polylines(canvas, [points], False, LANE_COLOR, 1, cv2.LINE_AA)
    polygon = path.get("path_polygon")
    if polygon:
        points = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [points], PATH_FILL)
        cv2.addWeighted(overlay, PATH_ALPHA, canvas, 1 - PATH_ALPHA, 0, dst=canvas)
        cv2.polylines(canvas, [points], True, PATH_FILL, 2, cv2.LINE_AA)
        transition = path.get("path_transition")
        if (
            transition
            and transition["direction"] in ("left", "right")
            and path.get("ego_lane")
        ):
            _draw_transition_center(canvas, path["ego_lane"])
    fallback = path.get("fallback_polygon")
    if fallback:
        points = np.round(np.asarray(fallback, dtype=np.float64)).astype(np.int32)
        cv2.polylines(canvas, [points], True, FALLBACK_LINE, 2, cv2.LINE_AA)

    thickness = max(2, round(min(frame.shape[:2]) / 360))
    scale = max(0.5, min(frame.shape[:2]) / 1080)
    for obj in record["detections"]:
        color = COLORS[obj.get("display", "in_path")]
        x1, y1, x2, y2 = (round(v) for v in obj["bbox_xyxy"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        class_initial = obj["class_name"][:1].upper()
        label = f"{class_initial}: {obj['confidence']:.0%}"
        if show_track_id and obj.get("track_id") is not None:
            label = f"#{obj['track_id']} {label}"
        if obj.get("display") == "path_unknown":
            label += " path?"
        ttc = _ttc_text(obj)
        if ttc:
            label = f"{ttc}\n{label}"
        _label(canvas, label, (x1, y1), color, scale)

    status = _status_text(record)
    _label(canvas, status, (8, int(32 * scale) + 8), (40, 40, 40), scale)
    change_text = _lane_change_text(path)
    if change_text is not None:
        _label(canvas, change_text, (8, int(64 * scale) + 8), LANE_CHANGE_BANNER, scale)
    return canvas


def draw_camera_status(
    canvas: NDArray[np.uint8],
    *,
    path_mode: str,
    path_status: str,
    target_fps: int,
    actual_fps: float | None,
    processing_ms: float,
) -> None:
    """카메라 미리보기의 좌측 하단에 상태와 프레임 예산을 표시한다."""
    if path_mode == "lane":
        path_text = "LANE OK" if path_status == "ok" else "LANE UNAVAILABLE"
    else:
        path_text = "STATIC" if path_mode == "static" else "PATH OFF"
    budget_ms = 1000 / target_fps
    headroom = round(100 * (1 - processing_ms / budget_ms))
    budget_text = (
        f"HEADROOM {headroom}%" if headroom >= 0 else f"OVER BUDGET {-headroom}%"
    )
    actual_text = "--" if actual_fps is None else f"{actual_fps:.1f}"
    text = (
        f"{path_text} | {actual_text}/{target_fps} FPS | "
        f"{processing_ms:.0f}/{budget_ms:.0f} ms | {budget_text}"
    )
    height, width = canvas.shape[:2]
    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)
    scale = min(max(0.5, min(height, width) / 1080), max(1, width - 20) / text_width)
    _label(canvas, text, (8, height - 8), (40, 40, 40), scale)


def _draw_transition_center(canvas, lane):
    # The two interpolated boundaries share the same sample heights.
    center = (np.asarray(lane["left"]) + np.asarray(lane["right"])) / 2
    first, last = center[0, 1], center[-1, 1]
    pixels = max(12, round(canvas.shape[0] * 0.022))
    rows = np.arange(first, last, pixels)
    for start in rows[::2]:
        segment = np.linspace(start, min(start + pixels, last), 4)
        columns = np.interp(segment, center[:, 1], center[:, 0])
        points = np.rint(np.column_stack((columns, segment))).astype(np.int32)
        cv2.polylines(canvas, [points], False, LANE_CHANGE_LINE, 2, cv2.LINE_AA)


def _lane_change_text(path: dict) -> str | None:
    change = path.get("lane_change") or {}
    state, direction = change.get("state"), change.get("direction")
    event = change.get("event")
    if event is None and direction in ("left", "right"):
        if state == "approaching":
            return f"APPROACHING {direction.upper()} BOUNDARY"
        if state in ("changing", "settling"):
            return f"LANE CHANGE {direction.upper()} IN PROGRESS"
    event = event or change.get("recent_event")
    if event:
        return f"LANE CHANGE {event['direction'].upper()} CONFIRMED"
    transition = path.get("path_transition")
    if transition and transition["direction"] in ("left", "right"):
        return f"PATH SHIFTING {transition['direction'].upper()}"
    return None


def _ttc_text(obj: dict) -> str:
    """경로 안 객체의 TTC를 숫자, 관측 대기, 계산 불가로 표시한다."""
    if obj.get("ttc_s") is not None:
        return f"TTC: {obj['ttc_s']:.1f}s"
    reason = obj.get("ttc_reason")
    if obj.get("in_path") is not True or reason == "tracker_without_ttc":
        return ""
    image_status = obj.get("image_ttc_status")
    if reason in (
        "stale",
        "inconsistent_range",
        "distance_size_mismatch",
        "not_closing",
    ):
        return "TTC: N/A"
    if image_status in ("receding", "no_measurable_closure"):
        return "TTC: N/A"
    if (
        reason in ("warming_up", "no_previous_observation")
        or image_status == "no_previous_observation"
    ):
        return "TTC: ..."
    return "TTC: N/A"


def _status_text(record: dict) -> str:
    path = record.get("path") or {}
    parts = [f"frame {record['frame_index']}"]
    if record.get("timestamp_ms") is not None:
        parts.append(f"{record['timestamp_ms'] / 1000:.2f}s")
    if path.get("status") != "ok":
        if path.get("fallback_polygon"):
            parts.append(f"lane unavailable ({path.get('reason')}): fallback trapezoid")
        else:
            parts.append(f"path unknown ({path.get('reason')}): not judged")
    if record.get("detector_status") == "error":
        parts.append("DETECTOR ERROR")
    if record.get("tracking_status") == "error":
        parts.append("TRACKING ERROR")
    return " | ".join(parts)


def _label(canvas, text, origin, color, scale):
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = text.splitlines() or [""]
    sizes = [cv2.getTextSize(line, font, scale, 1) for line in lines]
    width = max(size[0][0] for size in sizes)
    line_heights = [size[0][1] + size[1] + 2 for size in sizes]
    height = sum(line_heights)
    x, y = origin
    # 화면 오른쪽·위쪽 밖으로 나가는 라벨은 안쪽으로 당긴다
    x = max(0, min(x, canvas.shape[1] - width - 4))
    y = max(y, height + 2)
    top = y - height - 4
    cv2.rectangle(canvas, (x, top), (x + width + 4, y), color, -1)
    offset = 0
    for line, ((_, line_height), base), spacing in zip(lines, sizes, line_heights):
        baseline = top + offset + line_height + 1
        cv2.putText(
            canvas,
            line,
            (x + 2, baseline),
            font,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        offset += spacing
