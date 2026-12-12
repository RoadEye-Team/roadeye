"""통합 프로그램에 전달하는 프레임 및 객체 형식."""

import math
from collections.abc import Sequence
from numbers import Integral, Real
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


class Detection(TypedDict):
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


def validate_frame(frame: NDArray[np.uint8]) -> None:
    """원본 BGR 프레임의 형식만 검사한다. 채널 의미는 호출자가 보장한다."""
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise TypeError("frame must be a uint8 numpy array")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must have non-empty shape (H, W, 3)")


def make_detection(
    class_id: int, class_name: str, confidence: float, bbox_xyxy: Sequence[float]
) -> Detection:
    """원본 픽셀 좌표와 프로젝트 클래스를 받아 JSON 호환 객체를 만든다."""
    if isinstance(class_id, bool) or not isinstance(class_id, Integral) or class_id < 0:
        raise ValueError("class_id must be a non-negative integer")
    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("class_name must be non-empty")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, Real)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence must be within [0, 1]")
    if len(bbox_xyxy) != 4 or any(
        isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
        for v in bbox_xyxy
    ):
        raise ValueError("bbox_xyxy must contain four finite pixel coordinates")
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        raise ValueError("bbox_xyxy must be non-negative with positive area")
    return Detection(
        class_id=int(class_id),
        class_name=class_name,
        confidence=float(confidence),
        bbox_xyxy=[x1, y1, x2, y2],
    )
