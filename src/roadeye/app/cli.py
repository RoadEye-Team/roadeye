"""영상·이미지 또는 폴더를 입력받아 탐지·경로 판정 결과를 화면에 표시하고 저장한다.

python -m roadeye.app --input <파일|폴더> --out runs/app/<이름>
"""

import argparse
import hashlib
import logging
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import cv2

from .cases import CaseCollector
from .judge import JudgeConfig
from .lane_path import LANE_DEVICES, LanePath
from .path_stub import FallbackPath, NoPath, PathProvider, StaticPath
from .pipeline import Detector, FrameProcessor
from .render import render_frame
from .risk_stub import NoRisk
from .source import (
    TIME_SOURCE,
    SourceStats,
    is_video,
    list_inputs,
    read_image,
    read_video,
)
from .writer import (
    JsonlWriter,
    VideoOverlayWriter,
    environment,
    write_image,
    write_run,
)

log = logging.getLogger("roadeye.app")
WINDOW = "RoadEye"
# 표시 창의 최대 폭. 원본 1920px을 그대로 띄우면 Windows 배율(125~150%)에서
# 창이 화면보다 커져 일부만 보인다. 저장 파일은 원본 크기 그대로 둔다.
SHOW_MAX_WIDTH_PX = 1280
DEFAULT_DETECTION_CONFIG = Path("configs/detection-candidate-night-v2.json")
# 문제 사례 종류마다 저장할 캡처 수의 상한. 목록(cases.jsonl)에는 모두 남는다.
CASE_CAPTURES = 30
# 이미 만든 표시 창. 창이 없을 때 getWindowProperty를 부르면 Qt 백엔드에서
# 예외가 나므로 조회하지 않고 직접 기억한다.
_windows: set[str] = set()


def _show(canvas) -> None:
    """화면에 맞게 줄여 표시한다. 창 크기는 사용자가 마우스로 바꿀 수 있다."""
    if WINDOW not in _windows:
        _windows.add(WINDOW)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        height, width = canvas.shape[:2]
        scale = min(1.0, SHOW_MAX_WIDTH_PX / width)
        cv2.resizeWindow(WINDOW, round(width * scale), round(height * scale))
    cv2.imshow(WINDOW, canvas)


def load_app_config(path: Path) -> tuple[JudgeConfig, list[list[float]]]:
    with path.open("rb") as file:
        data = tomllib.load(file)
    judge = JudgeConfig(**data.get("judge", {}))
    polygon = data.get("path_stub", {}).get("polygon_ratio")
    if polygon is None:
        raise ValueError(f"{path}: [path_stub] polygon_ratio is required")
    return judge, polygon


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="영상·이미지 파일 또는 폴더"
    )
    parser.add_argument("--out", type=Path, required=True, help="결과를 쓸 새 폴더")
    parser.add_argument(
        "--detection-config",
        type=Path,
        # 팀 최신 모델(2차, #37)을 기본으로 쓴다. 시연·평가에서 옵션을 빠뜨려
        # 기본 YOLO로 돌리는 일을 막는다.
        default=DEFAULT_DETECTION_CONFIG,
        help="탐지 설정 (기본: 2차 detection-candidate-night-v2.json). "
        "B0 detection.toml, F1 detection-final.toml",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda:0"),
        help="탐지 설정의 추론 장치를 바꿀 때 지정",
    )
    parser.add_argument("--app-config", type=Path, default=Path("configs/app.toml"))
    parser.add_argument(
        "--path",
        choices=["static", "lane", "none"],
        default="static",
        help="static: 설정의 고정 경로, lane: 경로 인식 모듈, "
        "none: 경로 판정 불가(회색) 표시 확인용",
    )
    parser.add_argument(
        "--lane-config",
        type=Path,
        default=Path("configs/lane.toml"),
        help="--path lane에서 쓸 경로 모듈 설정 (ONNX 위치 포함)",
    )
    parser.add_argument(
        "--lane-device",
        choices=LANE_DEVICES,
        help="경로 모듈 설정의 추론 장치를 바꿀 때 지정",
    )
    parser.add_argument("--no-track", action="store_true", help="추적 ID를 붙이지 않음")
    parser.add_argument(
        "--no-cases",
        action="store_true",
        help="문제 사례(경로 실패·탐지 오류·탐지 끊김) 캡처와 cases.jsonl을 만들지 않음",
    )
    parser.add_argument(
        "--show", action="store_true", help="처리 중 화면 표시 (q/Esc 종료)"
    )
    return parser.parse_args(argv)


def run(
    args: argparse.Namespace,
    detector: Detector | None = None,
    tracker_factory: Callable[[float], object] | None = None,
) -> dict:
    """입력을 모두 처리하고 run.json에 쓸 기록을 반환한다."""
    inputs = list_inputs(args.input)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"output folder is not empty: {args.out}")
    judge, polygon_ratio = load_app_config(args.app_config)
    path = _make_path(args, polygon_ratio)
    if tracker_factory is None and not args.no_track:
        from .tracker import ObjectTracker

        tracker_factory = ObjectTracker

    run_record = {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "environment": environment(),
        "detection_config": str(args.detection_config),
        "judge": asdict(judge),
        "path_provider": (
            f"{type(path.primary).__name__}+fallback"
            if isinstance(path, FallbackPath)
            else type(path).__name__
        ),
        "path_config": _path_record(path, args),
        "tracker": None if tracker_factory is None else "bytetrack",
        "risk_provider": "NoRisk",
        "timestamp_source": TIME_SOURCE,
        "detector_error_policy": "log, record detector_status=error with detections=[], continue",
        "inputs": [],
    }
    stopped = False
    output_ready = False
    # 중간에 예외나 Ctrl+C로 멈춰도 run.json을 남겨, 결과 폴더가 완료된 실행인지
    # 알 수 있게 한다. 완료되지 않은 입력은 inputs에 들어가지 않는다.
    run_record["status"] = "running"
    try:
        with ExitStack() as resources:
            if detector is None:
                # TOML(B0·F1 단일 모델)과 2차 JSON 프로필을 모두 읽는 탐지 담당 로더
                from roadeye.detection.candidate import open_detector

                detector = resources.enter_context(
                    open_detector(args.detection_config, device=args.device)
                )
            args.out.mkdir(parents=True, exist_ok=True)
            output_ready = True
            for source in inputs:
                if stopped:
                    break
                summary, stopped = _process_source(
                    source, args, detector, path, judge, tracker_factory
                )
                run_record["inputs"].append(summary)
        run_record["status"] = "stopped_by_user" if stopped else "completed"
    except BaseException as error:
        run_record["status"] = "failed"
        run_record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if args.show:
            cv2.destroyAllWindows()
            _windows.clear()
        if output_ready:
            run_record["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
            run_record["stopped_by_user"] = stopped
            write_run(args.out / "run.json", run_record)
    return run_record


def _make_path(args: argparse.Namespace, polygon_ratio) -> PathProvider:
    if args.path == "none":
        return NoPath()
    if args.path == "lane":
        lane = LanePath(args.lane_config, device=getattr(args, "lane_device", None))
        # 차선을 못 찾은 프레임은 기본 사다리꼴로 대신 판정한다 (12/9 팀 합의)
        return FallbackPath(lane, StaticPath(polygon_ratio))
    return StaticPath(polygon_ratio)


def _sha256(path: Path) -> str | None:
    """모델 파일 식별용 해시. 파일 이름만으로는 공개 모델과 추가 학습 모델을 구분할 수 없다."""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _path_record(path: PathProvider, args: argparse.Namespace) -> dict | None:
    if not isinstance(path, FallbackPath) or not isinstance(path.primary, LanePath):
        return None
    lane = path.primary
    return {
        "lane_config": str(args.lane_config),
        "weights": lane.weights.name,
        "weights_sha256": _sha256(lane.weights),
        "device": lane.config.device,
        "margin_ratio": lane.config.margin_ratio,
        "fallback": "app.toml path_stub polygon_ratio when lane status is unavailable",
    }


def _process_source(source, args, detector, path, judge, tracker_factory):
    video = is_video(source)
    stats = SourceStats(kind="video" if video else "image", path=str(source))
    out_dir = args.out / source.name
    frames: Iterator = read_video(source, stats) if video else read_image(source, stats)

    tracker = None
    overlay = None
    collector = (
        None
        if getattr(args, "no_cases", False)
        else CaseCollector(out_dir, source.name, max_captures=CASE_CAPTURES)
    )
    case_counts: dict[str, int] | None = None
    path.reset(video=video)
    processor = FrameProcessor(detector, path, judge, NoRisk(), None)
    errors = 0
    proc_total_ms = 0.0
    stopped = False
    started = time.perf_counter()
    with closing(frames), JsonlWriter(out_dir / "frames.jsonl") as jsonl:
        try:
            for identity, frame in frames:
                if tracker is None and tracker_factory is not None:
                    tracker = tracker_factory(stats.fps or 30.0)
                    processor.tracker = tracker
                record = processor.process(identity, frame)
                errors += record["detector_status"] == "error"
                proc_total_ms += record["proc_ms"]
                jsonl.write(record)
                canvas = render_frame(frame, record)
                if collector is not None:
                    collector.observe(record, canvas)
                if video:
                    if overlay is None:
                        overlay = VideoOverlayWriter(out_dir / "overlay.mp4", stats.fps)
                    overlay.write(canvas)
                else:
                    write_image(out_dir / f"overlay{source.suffix.lower()}", canvas)
                if args.show:
                    _show(canvas)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        stopped = True
                        break
        finally:
            if overlay is not None:
                overlay.close()
            # 중단돼도 그때까지 모은 사례 목록은 남긴다
            if collector is not None:
                case_counts = collector.close()
    elapsed = time.perf_counter() - started
    if stats.error:
        log.error("%s: %s", source, stats.error)
    return {
        **asdict(stats),
        "video_id": source.name,
        "output_dir": str(out_dir),
        "detector_errors": errors,
        # 문제 사례 종류별 개수 (cases.jsonl). --no-cases면 null
        "cases": case_counts,
        "elapsed_s": round(elapsed, 3),
        # 읽기·탐지·경로·추적·판정·그리기·저장을 모두 포함한 벽시계 처리율
        "processing_fps": round(stats.frames_read / elapsed, 2)
        if elapsed > 0
        else None,
        # 프레임별 proc_ms(탐지~판정, 읽기·그리기·저장 제외)의 평균
        "mean_proc_ms": round(proc_total_ms / stats.frames_read, 2)
        if stats.frames_read
        else None,
    }, stopped


def main(argv=None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    record = run(args)
    for item in record["inputs"]:
        log.info(
            "%s: %d frames, %s fps, detector errors %d, end %s",
            item["video_id"],
            item["frames_read"],
            item["processing_fps"],
            item["detector_errors"],
            item["end_reason"],
        )
    log.info("run record: %s", args.out / "run.json")
