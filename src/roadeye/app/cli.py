"""파일을 분석해 결과를 저장하거나 카메라를 분석해 화면에 표시한다.

python -m roadeye.app --input <파일|폴더> --out runs/app/<이름>
python -m roadeye.app --camera [장치번호]
"""

import argparse
import hashlib
import logging
import time
import tomllib
from collections import deque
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
from .render import draw_camera_status, render_frame
from .risk_stub import NoRisk
from .role2 import NoDistance, ReplayDistance, Role1Distance, Role2Tracking
from .source import (
    CAMERA_FPS,
    CAMERA_TIME_SOURCE,
    TIME_SOURCE,
    SourceStats,
    is_video,
    list_inputs,
    read_camera,
    read_image,
    read_video,
)
from .ttc import TtcConfig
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
CAMERA_DETECTION_CONFIG = Path("configs/detection-final.toml")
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
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="영상·이미지 파일 또는 폴더")
    inputs.add_argument(
        "--camera",
        type=int,
        nargs="?",
        const=0,
        default=argparse.SUPPRESS,
        metavar="INDEX",
        help="macOS 카메라 번호 (생략 시 0). 분석 결과를 화면에만 표시",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=argparse.SUPPRESS,
        help=f"카메라 모드의 목표 처리 FPS (기본 {CAMERA_FPS})",
    )
    parser.add_argument("--out", type=Path, help="파일 입력 결과를 쓸 새 폴더")
    parser.add_argument(
        "--detection-config",
        type=Path,
        help="탐지 설정 (파일 기본: 2차 detection-candidate-night-v2.json, "
        "카메라 기본: F1 detection-final.toml). B0 detection.toml",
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
        help="--path lane에서 쓸 경로 모듈 설정 (모델 위치 포함)",
    )
    parser.add_argument(
        "--lane-device",
        choices=LANE_DEVICES,
        help="auto: 컴파일된 모델 우선, cpu/coreml: ONNX Runtime 실행 장치",
    )
    parser.add_argument(
        "--tracker",
        choices=["role2", "bytetrack"],
        default="role2",
        help="role2: 2번 추적·접근속도 모듈과 TTC 판정 (기본), "
        "bytetrack: 앱 자체 추적만 (TTC 없음)",
    )
    parser.add_argument("--no-track", action="store_true", help="추적 ID를 붙이지 않음")
    parser.add_argument(
        "--distance",
        choices=["none", "role1", "replay"],
        default="none",
        help="1번 거리 입력. none: 거리 없이 영상으로 진단 TTC 계산, "
        "role1: 1번 거리 실행기로 현재 박스에서 계산 (--distance-config), "
        "replay: 1번이 저장한 거리 응답 JSONL (--distance-replay)",
    )
    parser.add_argument(
        "--distance-config",
        type=Path,
        help="1번 거리 실행기의 카메라 설정 TOML. 입력 영상과 같은 크기여야 한다 "
        "(예: configs/distance-kitti-0011.toml, configs/distance-blackbox-1080p-assumed.toml)",
    )
    parser.add_argument(
        "--distance-replay",
        type=Path,
        help="1번 거리 응답 JSONL (detector_distances.jsonl)",
    )
    parser.add_argument(
        "--distance-replay-requests",
        type=Path,
        help="그 응답을 만든 탐지 요청 JSONL (박스로 탐지 대응을 확인)",
    )
    parser.add_argument(
        "--distance-method",
        default="role1_bbox_height_v1",
        help="replay 거리 응답의 방법 ID (2번 기록용)",
    )
    parser.add_argument(
        "--distance-calibration",
        default="unknown",
        help="replay 거리 응답의 카메라 보정 ID (예: kitti_tracking_0011_p2)",
    )
    parser.add_argument(
        "--ttc-diagnostic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="경고용 속도가 없으면 2번 진단용 속도로 TTC를 계산",
    )
    parser.add_argument(
        "--ttc-diagnostic-continuity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="경로 안 모든 클래스에 영상·박스 팽창 기반 진단 TTC 사용 (기본 켜짐)",
    )
    parser.add_argument(
        "--no-cases",
        action="store_true",
        help="문제 사례(경로 실패·탐지 오류·탐지 끊김) 캡처와 cases.jsonl을 만들지 않음",
    )
    parser.add_argument(
        "--show", action="store_true", help="처리 중 화면 표시 (q/Esc 종료)"
    )
    args = parser.parse_args(argv)
    camera = getattr(args, "camera", None)
    if camera is None:
        if hasattr(args, "fps"):
            parser.error("--fps requires --camera")
        if args.out is None:
            parser.error("the following arguments are required: --out")
    elif camera < 0:
        parser.error("--camera requires a non-negative device index")
    elif args.out is not None:
        parser.error("--out cannot be used with --camera")
    else:
        args.fps = getattr(args, "fps", CAMERA_FPS)
        if args.fps < 1:
            parser.error("--fps requires a positive integer")
    if args.detection_config is None:
        args.detection_config = (
            DEFAULT_DETECTION_CONFIG if camera is None else CAMERA_DETECTION_CONFIG
        )
    return args


def run(
    args: argparse.Namespace,
    detector: Detector | None = None,
    tracker_factory: Callable[[float], object] | None = None,
) -> dict:
    """입력을 처리하고 실행 기록을 반환한다. 파일 모드는 run.json에도 쓴다."""
    camera = getattr(args, "camera", None)
    if camera is None:
        inputs = list_inputs(args.input)
        if args.out.exists() and any(args.out.iterdir()):
            raise FileExistsError(f"output folder is not empty: {args.out}")
    judge, polygon_ratio = load_app_config(args.app_config)
    path = _make_path(args, polygon_ratio)
    # 호출자가 추적기를 넘기면(테스트) 앱 추적 모드로 동작한다.
    mode = (
        "bytetrack"
        if tracker_factory is not None
        else getattr(args, "tracker", "role2")
    )
    role2 = _make_role2(args) if mode == "role2" else None
    if mode == "bytetrack" and tracker_factory is None:
        from .tracker import ObjectTracker

        tracker_factory = ObjectTracker
    if mode != "bytetrack":
        tracker_factory = None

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
        "tracker": mode,
        "risk_provider": "ttc" if role2 is not None else "NoRisk",
        "ttc": _ttc_record(role2, args),
        "timestamp_source": TIME_SOURCE if camera is None else CAMERA_TIME_SOURCE,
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
            if camera is not None:
                summary = _process_camera(
                    camera, args, detector, path, judge, tracker_factory, role2
                )
                run_record["inputs"].append(summary)
                stopped = True
            else:
                args.out.mkdir(parents=True, exist_ok=True)
                output_ready = True
                for source in inputs:
                    if stopped:
                        break
                    summary, stopped = _process_source(
                        source, args, detector, path, judge, tracker_factory, role2
                    )
                    run_record["inputs"].append(summary)
        run_record["status"] = "stopped_by_user" if stopped else "completed"
    except BaseException as error:
        run_record["status"] = "failed"
        run_record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if args.show or (camera is not None and WINDOW in _windows):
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
    coreml_weights = getattr(lane.config, "coreml_weights", None)
    return {
        "lane_config": str(args.lane_config),
        "weights": lane.weights.name,
        "weights_sha256": _sha256(lane.weights),
        "coreml_weights": str(coreml_weights) if coreml_weights is not None else None,
        "device": lane.config.device,
        "margin_ratio": lane.config.margin_ratio,
        "fallback": "app.toml path_stub polygon_ratio when lane status is unavailable",
    }


def _make_role2(args: argparse.Namespace) -> Role2Tracking:
    kind = getattr(args, "distance", "none")
    if kind == "role1":
        if args.distance_config is None:
            raise ValueError("--distance role1 needs --distance-config")
        distance = Role1Distance(args.distance_config)
    elif kind == "replay":
        if args.distance_replay is None or args.distance_replay_requests is None:
            raise ValueError(
                "--distance replay needs --distance-replay and --distance-replay-requests"
            )
        distance = ReplayDistance(
            args.distance_replay,
            args.distance_replay_requests,
            method_id=args.distance_method,
            calibration_id=args.distance_calibration,
        )
    else:
        distance = NoDistance()
    ttc = TtcConfig(
        use_diagnostic_speed=getattr(args, "ttc_diagnostic", True),
        diagnostic_continuity=getattr(args, "ttc_diagnostic_continuity", True),
    )
    return Role2Tracking(distance, ttc)


def _ttc_record(role2: Role2Tracking | None, args: argparse.Namespace) -> dict | None:
    if role2 is None:
        return None
    distance = role2.distance
    return {
        **asdict(role2.ttc),
        "distance_source": type(distance).__name__,
        "distance_method": distance.method_id,
        "distance_calibration": distance.calibration_id,
        # 해시는 파일을 다시 읽지 않고 실행기를 만든 바이트에서 구한 값을 쓴다.
        "distance_config": {
            "path": str(args.distance_config),
            "sha256": distance.config_sha256,
        }
        if isinstance(distance, Role1Distance)
        else None,
        "policy": "in_path only; ttc = distance / closing speed; "
        "metric high < high_s, caution < caution_s; image/box expansion diagnostic only",
    }


def _process_camera(camera, args, detector, path, judge, tracker_factory, role2):
    path.reset(video=True)
    if role2 is not None:
        role2.reset()
    fps = getattr(args, "fps", CAMERA_FPS)
    tracker = tracker_factory(fps) if tracker_factory is not None else None
    processor = FrameProcessor(detector, path, judge, NoRisk(), tracker, role2=role2)
    frame_interval = 1 / fps
    recent_frames: deque[tuple[float, float]] = deque()
    count = 0
    errors = 0
    started = time.monotonic()
    next_frame_at = started
    log.info("camera:%d: live preview at %d FPS (q/Esc to quit)", camera, fps)
    with closing(read_camera(camera)) as frames:
        for identity, frame in frames:
            remaining = next_frame_at - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            # 밀린 주기를 연속 실행하지 않고 실제 시작 시각에서 다시 센다.
            frame_started = time.monotonic()
            next_frame_at = frame_started + frame_interval
            record = processor.process(identity, frame)
            count += 1
            errors += record["detector_status"] == "error"
            canvas = render_frame(frame, record, show_track_id=not args.no_track)
            rendered_at = time.monotonic()
            recent_frames.append((rendered_at, (rendered_at - frame_started) * 1000))
            # 저속에서도 간격을 계산할 수 있도록 마지막 두 관측은 남긴다.
            while len(recent_frames) > 2 and rendered_at - recent_frames[0][0] > 1:
                recent_frames.popleft()
            span = rendered_at - recent_frames[0][0]
            draw_camera_status(
                canvas,
                path_mode=args.path,
                path_status=record["path"]["status"],
                target_fps=fps,
                actual_fps=(len(recent_frames) - 1) / span if span > 0 else None,
                processing_ms=sum(ms for _, ms in recent_frames) / len(recent_frames),
            )
            _show(canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    elapsed = time.monotonic() - started
    return {
        "video_id": f"camera:{camera}",
        "frames_read": count,
        "fps": fps,
        "processing_fps": round(count / elapsed, 2) if elapsed > 0 else None,
        "detector_errors": errors,
        "end_reason": "stopped_by_user",
    }


def _process_source(source, args, detector, path, judge, tracker_factory, role2=None):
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
    if role2 is not None:
        role2.reset()
    processor = FrameProcessor(detector, path, judge, NoRisk(), None, role2=role2)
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
                canvas = render_frame(
                    frame, record, show_track_id=not getattr(args, "no_track", False)
                )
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
    camera_mode = hasattr(args, "camera")
    try:
        record = run(args)
    except KeyboardInterrupt:
        if not camera_mode:
            raise
        return
    except (OSError, cv2.error) as error:
        if not camera_mode:
            raise
        log.error("%s", error)
        raise SystemExit(1) from None
    for item in record["inputs"]:
        log.info(
            "%s: %d frames, %s fps, detector errors %d, end %s",
            item["video_id"],
            item["frames_read"],
            item["processing_fps"],
            item["detector_errors"],
            item["end_reason"],
        )
    if not camera_mode:
        log.info("run record: %s", args.out / "run.json")
