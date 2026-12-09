"""로컬 MP4를 열어 차선과 주행 경로를 표시한다."""

import argparse
import json
import math
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from ..detection.contract import Detection
from .config import load_config
from .contract import PathResult, Polyline
from .estimator import PathEstimator, VideoPathEstimator

if TYPE_CHECKING:
    from ..detection.detector import ObjectDetector

WINDOW_NAME = "RoadEye Lane Preview"


class PathDetection(Detection):
    in_path: bool | None


def associate_detections(
    detections: list[Detection], path: PathResult
) -> list[PathDetection]:
    """원본 박스의 하단 중앙점을 기준으로 경로 안팎을 기록한다."""
    polygon = path["path_polygon"]
    if polygon is None:
        return [{**detection, "in_path": None} for detection in detections]
    contour = np.asarray(polygon, dtype=np.float32)
    results: list[PathDetection] = []
    for detection in detections:
        x1, _, x2, y2 = detection["bbox_xyxy"]
        inside = cv2.pointPolygonTest(contour, ((x1 + x2) / 2, y2), False) >= 0
        results.append({**detection, "in_path": inside})
    return results


def _drawing_points(points: Polyline, frame: NDArray[np.uint8]) -> NDArray[np.int32]:
    height, width = frame.shape[:2]
    return np.rint(points).clip(0, [width - 1, height - 1]).astype(np.int32)


def render_path(
    frame: NDArray[np.uint8],
    result: PathResult,
    *,
    detections: Sequence[PathDetection] = (),
) -> NDArray[np.uint8]:
    """원본을 보존하고 경로 및 검출 상태를 그린 새 프레임을 반환한다."""
    overlay = frame.copy()
    if result["path_polygon"] is not None:
        points = _drawing_points(result["path_polygon"], frame)
        cv2.fillPoly(overlay, [points], (65, 220, 90))
        cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, overlay)
        cv2.polylines(overlay, [points], True, (65, 220, 90), 2, cv2.LINE_AA)

    for lane in result["lanes"]:
        cv2.polylines(
            overlay,
            [_drawing_points(lane, frame)],
            False,
            (255, 185, 50),
            2,
            cv2.LINE_AA,
        )
    if result["ego_lane"] is not None:
        for lane in result["ego_lane"].values():
            cv2.polylines(
                overlay,
                [_drawing_points(lane, frame)],
                False,
                (50, 235, 255),
                3,
                cv2.LINE_AA,
            )
    label = (
        "Path OK"
        if result["status"] == "ok"
        else f"Path unavailable: {result['reason']}"
    )
    cv2.putText(overlay, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(
        overlay, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1
    )
    if (change := result.get("lane_change")) is not None:
        state = change["state"]
        direction = change["direction"]
        change_label = f"Lane change: {state}" + (
            f" ({direction})" if direction else ""
        )
        cv2.putText(
            overlay,
            change_label,
            (16, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 0, 0),
            4,
        )
        cv2.putText(
            overlay,
            change_label,
            (16, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            1,
        )
    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection["bbox_xyxy"])
        color = (128, 128, 128) if detection["in_path"] is False else (65, 220, 90)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
    return overlay


def preview_video(
    path: Path,
    estimator: PathEstimator | VideoPathEstimator,
    *,
    display: bool = True,
    output_video: Path | None = None,
    output_jsonl: Path | None = None,
    detector: "ObjectDetector | None" = None,
) -> None:
    """영상을 순서대로 처리한다. q, Esc 또는 창 닫기로 미리보기를 종료한다."""
    paths = [item.resolve() for item in (path, output_video, output_jsonl) if item]
    if len(paths) != len(set(paths)):
        raise ValueError("input video and output paths must be distinct")

    with ExitStack() as cleanup:
        capture = cv2.VideoCapture(str(path))
        cleanup.callback(capture.release)
        if not capture.isOpened():
            raise OSError(f"cannot open video: {path}")
        ok, frame = capture.read()
        if not ok:
            raise OSError(f"cannot read first frame: {path}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        has_fps = math.isfinite(fps) and fps > 0
        interval_ms = 1000 / fps if has_fps else 1000 / 30
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        start_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
        frame_index = 0

        writer = None
        if output_video is not None:
            if not has_fps:
                raise OSError(f"cannot determine video frame rate: {path}")
            writer = cv2.VideoWriter(
                str(output_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (frame.shape[1], frame.shape[0]),
            )
            cleanup.callback(writer.release)
            if not writer.isOpened():
                raise OSError(f"cannot open output video: {output_video}")
        records = (
            cleanup.enter_context(output_jsonl.open("w", encoding="utf-8"))
            if output_jsonl is not None
            else None
        )
        if display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cleanup.callback(cv2.destroyAllWindows)
        if isinstance(estimator, VideoPathEstimator):
            estimator.reset()

        while ok:
            started = time.monotonic()
            elapsed_ms = capture.get(cv2.CAP_PROP_POS_MSEC) - start_ms
            timestamp_ms = 0 if frame_index == 0 else None
            if math.isfinite(elapsed_ms) and elapsed_ms > 0:
                timestamp_ms = round(elapsed_ms)
            if isinstance(estimator, VideoPathEstimator):
                result = estimator.update(
                    frame, frame_index=frame_index, timestamp_ms=timestamp_ms
                )
            else:
                result = estimator.estimate_path(frame)
            detections = (
                associate_detections(detector.detect(frame), result)
                if detector is not None
                else None
            )
            if records is not None:
                record = {
                    "video_id": path.name,
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "path": result,
                }
                if detections is not None:
                    record["detections"] = detections
                records.write(json.dumps(record) + "\n")
            if display or writer is not None:
                overlay = render_path(frame, result, detections=detections or ())
            if writer is not None:
                writer.write(overlay)
            if display:
                cv2.imshow(WINDOW_NAME, overlay)
                wait_ms = max(
                    1, round(interval_ms - (time.monotonic() - started) * 1000)
                )
                if cv2.waitKey(wait_ms) & 0xFF in (27, ord("q")):
                    return
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        return
                except cv2.error:
                    return
            frame_index += 1
            ok, frame = capture.read()
        if frame_count > frame_index:
            raise OSError(
                f"{path}: decoding stopped at {frame_index}/{frame_count:g} frames"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="입력 MP4 경로")
    parser.add_argument("--config", type=Path, default=Path("configs/lane.toml"))
    parser.add_argument(
        "--device", choices=("auto", "cpu", "coreml"), help="ONNX 모델 실행 장치"
    )
    parser.add_argument(
        "--weights", type=Path, help="TOML의 모델 경로 대신 쓸 ONNX 파일"
    )
    parser.add_argument("--output-video", type=Path, help="오버레이 MP4 저장 경로")
    parser.add_argument("--output-jsonl", type=Path, help="프레임별 JSONL 저장 경로")
    parser.add_argument(
        "--detection-config", type=Path, help="차로 인식과 함께 실행할 객체 탐지 설정 파일"
    )
    parser.add_argument(
        "--lane-change",
        choices=("keep", "auto"),
        default="keep",
        help="auto를 선택하면 영상에서 차로 변경을 추정",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="미리보기 창 없이 실행합니다. --output-video 또는 --output-jsonl이 필요합니다.",
    )
    args = parser.parse_args()
    if args.no_display and args.output_video is None and args.output_jsonl is None:
        parser.error("--no-display requires --output-video or --output-jsonl")

    config = load_config(args.config)
    if args.device is not None:
        config = replace(config, device=args.device)
    if args.weights is not None:
        config = replace(config, weights=args.weights)
    detector = None
    if args.detection_config is not None:
        from ..detection.config import load_config as load_detection_config
        from ..detection.detector import ObjectDetector

        detector = ObjectDetector(load_detection_config(args.detection_config))
    preview_video(
        args.video,
        VideoPathEstimator(config)
        if args.lane_change == "auto"
        else PathEstimator(config),
        display=not args.no_display,
        output_video=args.output_video,
        output_jsonl=args.output_jsonl,
        detector=detector,
    )


if __name__ == "__main__":
    main()
