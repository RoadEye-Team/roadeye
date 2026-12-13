"""UFLDv2 CULane 추론, 전처리와 차선 좌표 복원."""

import logging
from pathlib import Path
from threading import Lock
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from ..detection.contract import validate_frame
from .contract import Polyline
from .coreml import CoreMLLaneError, CoreMLLaneModel
from .onnx_coreml import OnnxCoreMLError, OnnxCoreMLWorker

INPUT_WIDTH = 1600
INPUT_HEIGHT = 320
RESIZED_HEIGHT = int(INPUT_HEIGHT / 0.6)
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OUTPUT_SHAPES = {
    "loc_row": (1, 200, 72, 4),
    "loc_col": (1, 100, 81, 4),
    "exist_row": (1, 2, 72, 4),
    "exist_col": (1, 2, 81, 4),
}
LOG = logging.getLogger(__name__)


class _InvalidLaneOutput(ValueError):
    pass


def _preprocess(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        rgb, (INPUT_WIDTH, RESIZED_HEIGHT), interpolation=cv2.INTER_LINEAR
    )
    cropped = resized[-INPUT_HEIGHT:].astype(np.float32) / 255.0
    return np.ascontiguousarray(
        ((cropped - RGB_MEAN) / RGB_STD).transpose(2, 0, 1)[None]
    )


def _decode_anchors(
    locations: NDArray[np.float32],
    existence: NDArray[np.float32],
    slots: tuple[int, ...],
    min_fraction: float,
    *,
    max_fraction: float = 1.0,
) -> list[tuple[NDArray[np.intp], NDArray[np.float64]]]:
    grid_size, anchor_count, _ = locations.shape
    decoded = []
    for slot in slots:
        anchors = np.flatnonzero(existence[1, :, slot] > existence[0, :, slot])
        if not anchor_count * min_fraction < len(anchors) <= anchor_count * max_fraction:
            continue

        # 공식 데모와 같이 점수가 가장 높은 bin과 양옆 bin을 사용한다.
        # 위치는 bin의 softmax 가중 평균으로 구한다.
        logits = locations[:, :, slot].T[anchors]
        peaks = logits.argmax(axis=1)
        bins = peaks[:, None] + np.arange(-1, 2)
        in_grid = (bins >= 0) & (bins < grid_size)
        scores = np.take_along_axis(logits, bins.clip(0, grid_size - 1), axis=1)
        scores = np.where(in_grid, scores, -np.inf)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        coordinates = (weights * bins).sum(axis=1) / weights.sum(axis=1)
        decoded.append((anchors, ((coordinates + 0.5) / (grid_size - 1)).clip(0, 1)))
    return decoded


def _decode(
    outputs: list[NDArray[np.float32]], height: int, width: int,
    *, weak_candidates: list[Polyline] | None = None,
) -> list[Polyline]:
    if len(outputs) != len(OUTPUT_SHAPES):
        raise _InvalidLaneOutput(f"Expected {len(OUTPUT_SHAPES)} UFLDv2 outputs")
    for (name, shape), output in zip(OUTPUT_SHAPES.items(), outputs, strict=True):
        if output.shape != shape or not np.isfinite(output).all():
            raise _InvalidLaneOutput(
                f"Invalid UFLDv2 output {name}. Expected shape {shape} and finite values."
            )
    loc_row, loc_col, exist_row, exist_col = (output[0] for output in outputs)

    # 앵커가 이미 원본 이미지 전체의 정규화 좌표를 가리킨다.
    row_anchors = np.linspace(0.42, 1.0, loc_row.shape[1])
    col_anchors = np.linspace(0.0, 1.0, loc_col.shape[1])
    lanes: list[Polyline] = []
    for locations, existence, slots, grid, minimum, weak_minimum, by_row in (
        (loc_row, exist_row, (1, 2), row_anchors, 0.50, 0.40, True),
        (loc_col, exist_col, (0, 3), col_anchors, 0.25, 0.18, False),
    ):
        strong = _decode_anchors(locations, existence, slots, minimum)
        lanes.extend(_project_anchors(strong, grid, height, width, by_row=by_row))
        if weak_candidates is not None:
            weak = _decode_anchors(
                locations, existence, slots, weak_minimum, max_fraction=minimum
            )
            weak_candidates.extend(_project_anchors(weak, grid, height, width, by_row=by_row))
    return lanes


def _project_anchors(
    decoded: list[tuple[NDArray[np.intp], NDArray[np.float64]]],
    grid: NDArray[np.float64],
    height: int,
    width: int,
    *,
    by_row: bool,
) -> list[Polyline]:
    if by_row:
        return [
            np.column_stack((x * width, grid[anchors] * height)).tolist()
            for anchors, x in decoded
        ]
    lanes = []
    for anchors, y in decoded:
        points = np.column_stack((grid[anchors] * width, y * height))
        lanes.append(points[np.argsort(points[:, 1], kind="stable")].tolist())
    return lanes


def _open_onnx_session(weights, device):
    if not weights.is_file():
        raise FileNotFoundError(f"UFLDv2 CULane ONNX model not found: {weights}")

    import onnxruntime as ort

    coreml = "CoreMLExecutionProvider"
    has_coreml = coreml in ort.get_available_providers()
    if device == "coreml" and not has_coreml:
        raise RuntimeError("Core ML is unavailable in the installed ONNX Runtime")
    providers: list[str | tuple[str, dict[str, str]]] = ["CPUExecutionProvider"]
    if device != "cpu" and has_coreml:
        providers.insert(
            0,
            (
                coreml,
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "RequireStaticInputShapes": "1",
                },
            ),
        )
    try:
        session = ort.InferenceSession(str(weights), providers=providers)
    except (ort.capi.onnxruntime_pybind11_state.Fail, RuntimeError) as error:
        if device != "auto" or not has_coreml:
            raise
        LOG.warning("ONNX Runtime Core ML unavailable, using CPU: %s", error)
        session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
    active_providers = session.get_providers()
    if device == "coreml" and coreml not in active_providers:
        raise RuntimeError("ONNX Runtime could not initialize Core ML")
    inputs = session.get_inputs()
    if (
        len(inputs) != 1
        or inputs[0].shape != [1, 3, INPUT_HEIGHT, INPUT_WIDTH]
        or inputs[0].type != "tensor(float)"
    ):
        raise ValueError("expected a float32 UFLDv2 CULane input of [1, 3, 320, 1600]")
    if not OUTPUT_SHAPES.keys() <= {item.name for item in session.get_outputs()}:
        raise ValueError(f"expected UFLDv2 outputs {', '.join(OUTPUT_SHAPES)}")
    LOG.info("Lane inference using ONNX Runtime (%s): %s", ", ".join(active_providers), weights)
    return session, inputs[0].name


class LaneDetector:
    def __init__(
        self,
        weights: Path,
        *,
        device: Literal["auto", "cpu", "coreml"] = "auto",
        coreml_weights: Path | None = None,
    ):
        self._weights = weights
        self._onnx_device = device
        self._backend_lock = Lock()
        self._compiled = None
        self._onnx_coreml = None
        self._try_onnx_coreml = False
        self._session = None
        self._onnx_error: str | None = None
        if device == "auto" and coreml_weights is not None:
            self._onnx_device = "cpu"
            self._try_onnx_coreml = True
            try:
                self._compiled = CoreMLLaneModel(
                    coreml_weights, (1, 3, INPUT_HEIGHT, INPUT_WIDTH), OUTPUT_SHAPES
                )
            except CoreMLLaneError as error:
                LOG.warning("Compiled lane model unavailable, trying ONNX Runtime Core ML: %s", error)
            else:
                LOG.info("Lane inference using compiled Core ML: %s", coreml_weights)
                return
        self._open_onnx_fallback()

    def _load_onnx(self) -> None:
        session, self._input_name = _open_onnx_session(self._weights, self._onnx_device)
        self._session = session

    def _open_onnx_fallback(self) -> None:
        if self._try_onnx_coreml:
            self._try_onnx_coreml = False
            try:
                self._onnx_coreml = OnnxCoreMLWorker(self._weights, OUTPUT_SHAPES)
            except (OnnxCoreMLError, OSError) as error:
                LOG.warning("ONNX Runtime Core ML unavailable, switching to CPU: %s", error)
            else:
                LOG.info("Lane inference using isolated ONNX Runtime Core ML: %s", self._weights)
                return
        self._load_onnx()

    def _ensure_onnx(self) -> None:
        if self._onnx_error is not None:
            raise RuntimeError(self._onnx_error)
        if self._onnx_coreml is None and self._session is None:
            try:
                self._open_onnx_fallback()
            except Exception as error:  # noqa: BLE001 - ONNX Runtime has several error types
                self._onnx_error = f"Cannot initialize ONNX lane fallback: {error}"
                raise RuntimeError(self._onnx_error) from error

    def detect(
        self, frame: NDArray[np.uint8], *, weak_candidates: list[Polyline] | None = None
    ) -> list[Polyline]:
        """정상 차선을 반환하고, 요청 시 같은 추론에서 약한 후보도 기록한다."""
        validate_frame(frame)
        image = _preprocess(frame)
        with self._backend_lock:
            if self._compiled is not None:
                try:
                    return _decode(
                        self._compiled.predict(image),
                        *frame.shape[:2],
                        weak_candidates=weak_candidates,
                    )
                except (CoreMLLaneError, _InvalidLaneOutput) as error:
                    LOG.warning(
                        "Compiled lane prediction failed, trying ONNX Runtime Core ML: %s", error
                    )
                    self._compiled = None

            self._ensure_onnx()
            if self._onnx_coreml is not None:
                try:
                    return _decode(
                        self._onnx_coreml.predict(image),
                        *frame.shape[:2],
                        weak_candidates=weak_candidates,
                    )
                except (OnnxCoreMLError, OSError, _InvalidLaneOutput) as error:
                    LOG.warning("ONNX Runtime Core ML prediction failed, switching to CPU: %s", error)
                    self._onnx_coreml.close()
                    self._onnx_coreml = None
                self._ensure_onnx()
        outputs = self._session.run(list(OUTPUT_SHAPES), {self._input_name: image})
        return _decode(outputs, *frame.shape[:2], weak_candidates=weak_candidates)
