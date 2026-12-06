"""로컬 MP4를 열어 차선과 주행 경로를 표시한다."""

import argparse
import json
import math
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import load_config
from .contract import PathResult, Polyline
from .estimator import PathEstimator

WINDOW_NAME = "RoadEye Lane Preview"


def _drawing_points(points: Polyline, frame: NDArray[np.uint8]) -> NDArray[np.int32]:
    height, width = frame.shape[:2]
    return np.rint(points).clip(0, [width - 1, height - 1]).astype(np.int32)


def render_path(frame: NDArray[np.uint8], result: PathResult) -> NDArray[np.uint8]:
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
    return overlay


def preview_video(
    path: Path,
    estimator: PathEstimator,
    *,
    display: bool = True,
    output_video: Path | None = None,
    output_jsonl: Path | None = None,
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

        while ok:
            started = time.monotonic()
            result = estimator.estimate_path(frame)
            if records is not None:
                elapsed_ms = capture.get(cv2.CAP_PROP_POS_MSEC) - start_ms
                timestamp_ms = 0 if frame_index == 0 else None
                if math.isfinite(elapsed_ms) and elapsed_ms > 0:
                    timestamp_ms = round(elapsed_ms)
                records.write(
                    json.dumps(
                        {
                            "video_id": path.name,
                            "frame_index": frame_index,
                            "timestamp_ms": timestamp_ms,
                            "path": result,
                        }
                    )
                    + "\n"
                )
            if display or writer is not None:
                overlay = render_path(frame, result)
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
        "--weights", type=Path, help="TOML의 모델 경로 대신 쓸 ONNX 파일"
    )
    parser.add_argument("--output-video", type=Path, help="오버레이 MP4 저장 경로")
    parser.add_argument("--output-jsonl", type=Path, help="프레임별 JSONL 저장 경로")
    parser.add_argument(
        "--no-display", action="store_true", help="창을 열지 않고 파일로 저장"
    )
    args = parser.parse_args()
    if args.no_display and args.output_video is None and args.output_jsonl is None:
        parser.error("--no-display requires --output-video or --output-jsonl")

    config = load_config(args.config)
    if args.weights is not None:
        config = replace(config, weights=args.weights)
    preview_video(
        args.video,
        PathEstimator(config),
        display=not args.no_display,
        output_video=args.output_video,
        output_jsonl=args.output_jsonl,
    )


if __name__ == "__main__":
    main()
