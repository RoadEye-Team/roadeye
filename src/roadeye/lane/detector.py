"""UFLDv2 CULane ONNX 모델의 전처리와 차선 좌표 복원."""

import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from ..detection.contract import validate_frame
from .contract import Polyline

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
    slots: tuple[int, int],
    min_fraction: float,
) -> list[tuple[NDArray[np.intp], NDArray[np.float64]]]:
    grid_size, anchor_count, _ = locations.shape
    decoded = []
    for slot in slots:
        anchors = np.flatnonzero(existence[1, :, slot] > existence[0, :, slot])
        if len(anchors) <= anchor_count * min_fraction:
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
    outputs: list[NDArray[np.float32]], height: int, width: int
) -> list[Polyline]:
    for (name, shape), output in zip(OUTPUT_SHAPES.items(), outputs, strict=True):
        if output.shape != shape or not np.isfinite(output).all():
            raise ValueError(
                f"Invalid UFLDv2 output {name}. Expected shape {shape} and finite values."
            )
    loc_row, loc_col, exist_row, exist_col = (output[0] for output in outputs)

    # 앵커가 이미 원본 이미지 전체의 정규화 좌표를 가리킨다.
    row_anchors = np.linspace(0.42, 1.0, loc_row.shape[1])
    col_anchors = np.linspace(0.0, 1.0, loc_col.shape[1])
    lanes = [
        np.column_stack((x * width, row_anchors[anchors] * height)).tolist()
        for anchors, x in _decode_anchors(loc_row, exist_row, (1, 2), 0.5)
    ]
    for anchors, y in _decode_anchors(loc_col, exist_col, (0, 3), 0.25):
        points = np.column_stack((col_anchors[anchors] * width, y * height))
        lanes.append(points[np.argsort(points[:, 1], kind="stable")].tolist())
    return lanes


class LaneDetector:
    def __init__(
        self, weights: Path, *, device: Literal["auto", "cpu", "coreml"] = "auto"
    ):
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
            self._session = ort.InferenceSession(str(weights), providers=providers)
        except (ort.capi.onnxruntime_pybind11_state.Fail, RuntimeError) as error:
            if device != "auto" or not has_coreml:
                raise
            logging.getLogger(__name__).warning(
                "Core ML unavailable, using CPU: %s", error
            )
            self._session = ort.InferenceSession(
                str(weights), providers=["CPUExecutionProvider"]
            )
        if device == "coreml" and coreml not in self._session.get_providers():
            raise RuntimeError("ONNX Runtime could not initialize Core ML")
        inputs = self._session.get_inputs()
        if (
            len(inputs) != 1
            or inputs[0].shape != [1, 3, INPUT_HEIGHT, INPUT_WIDTH]
            or inputs[0].type != "tensor(float)"
        ):
            raise ValueError(
                "expected a float32 UFLDv2 CULane input of [1, 3, 320, 1600]"
            )
        self._input_name = inputs[0].name
        if not OUTPUT_SHAPES.keys() <= {
            item.name for item in self._session.get_outputs()
        }:
            raise ValueError(f"expected UFLDv2 outputs {', '.join(OUTPUT_SHAPES)}")

    def detect(self, frame: NDArray[np.uint8]) -> list[Polyline]:
        """원본 BGR 프레임을 보존하고 원본 픽셀 좌표의 차선을 반환한다."""
        validate_frame(frame)
        outputs = self._session.run(
            list(OUTPUT_SHAPES), {self._input_name: _preprocess(frame)}
        )
        return _decode(outputs, *frame.shape[:2])
