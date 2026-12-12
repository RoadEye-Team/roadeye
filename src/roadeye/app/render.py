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
        label = f"{class_initial} {obj['confidence']:.0%}"
        if show_track_id and obj.get("track_id") is not None:
            label = f"#{obj['track_id']} {label}"
        if obj.get("display") == "path_unknown":
            label += " path?"
        ttc = _ttc_text(obj).strip()
        if ttc:
            label = f"{label}\n{ttc}"
        _label(canvas, label, (x1, y1), color, scale)

    status = _status_text(record)
    _label(canvas, status, (8, int(32 * scale) + 8), (40, 40, 40), scale)
    change_text = _lane_change_text(path)
    if change_text is not None:
        _label(canvas, change_text, (8, int(64 * scale) + 8), LANE_CHANGE_BANNER, scale)
    return canvas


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


# TTC가 없어도 화면에 표시하지 않는 사유. 측정이 실패한 것이 아니라 계산할 대상이나
# 입력이 원래 없는 경우다. 사유는 frames.jsonl의 `ttc_reason`에 그대로 남는다.
TTC_SILENT_REASONS = frozenset(
    {
        "not_in_path",  # 경로 밖
        "not_closing",  # 가까워지지 않음(같은 속도이거나 멀어짐). 위험이 아니다
        "tracker_without_ttc",  # TTC를 쓰지 않는 모드(앱 추적·추적 끔)
        "no_distance",  # 거리 입력 없음(--distance none)
        "missing_range",  # 2번: 이 객체에 거리 응답이 없음
        "no_speed",
        "estimate_only",  # 2번: 검증된 거리 프로필이 없어 경고용 속도를 주지 않음
    }
)
# 추적을 막 시작해 속도를 아직 못 낸 상태. 곧 나올 수 있으므로 대기로 표시한다.
TTC_PENDING_REASONS = frozenset({"warming_up"})


def _ttc_text(obj: dict) -> str:
    """경로 안 객체의 TTC 표시.

    값이 있으면 `TTC 1.1s`(진단용 속도는 `TTC~1.1s`), 추적 시작 직후는 `TTC...`(OpenCV 글꼴은 ASCII만 그린다),
    측정했지만 쓸 수 없는 경우(만료, 거리 불일치, 속도 변화 등)는 `TTC?`다.
    `TTC_SILENT_REASONS`는 표시하지 않는다.
    """
    if obj.get("ttc_s") is not None:
        if obj.get("ttc_speed_source") == "image_expansion":
            return f" TTC(img)~{obj['ttc_s']:.1f}s"
        approx = "~" if obj.get("ttc_speed_source") == "diagnostic" else " "
        return f" TTC{approx}{obj['ttc_s']:.1f}s"
    reason = obj.get("ttc_reason")
    if obj.get("in_path") is not True or not reason or reason in TTC_SILENT_REASONS:
        return ""
    if reason in TTC_PENDING_REASONS:
        return " TTC..."
    return " TTC?"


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
