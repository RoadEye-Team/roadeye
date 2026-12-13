"""3번 경로 인식 모듈(`roadeye.lane`)을 통합의 `PathProvider`로 감싼다.

영상은 `IntegratedVideoPathEstimator`로 경로를 안정화하고 차로 변경까지 추적하고,
이미지는 `PathEstimator.estimate_path`로 한 장씩 계산한다. 반환값 `PathResult`는
원본 픽셀 좌표이며 0.5차로 여유도 경로 모듈이 넣으므로 그대로 판정에 쓴다.

`roadeye.lane`은 `--path lane`을 고를 때만 불러온다. 경로 모듈이 설치되지 않은
환경에서도 `--path static|none`은 그대로 동작한다.
"""

import dataclasses
import importlib
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .path_stub import PathResult

LANE_DEVICES = ("auto", "cpu", "coreml")


def _import_lane(name: str) -> Any:
    try:
        return importlib.import_module(f"roadeye.lane.{name}")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "경로 인식 모듈(roadeye.lane)을 찾을 수 없습니다. lane-inference가 병합된 "
            "dev에서 `python -m pip install -e '.[lane]'`를 실행했는지 확인하세요."
        ) from error


class LanePath:
    """경로 모듈의 영상·이미지 추정기를 입력 종류에 맞게 호출한다.

    생성할 때 설정을 읽고 영상용 추정기를 만든다. 모델 파일이 없으면 경로 모듈이
    `FileNotFoundError`를 내므로, 첫 프레임 전에 원인과 함께 실행을 멈춘다.
    이미지용 추정기는 이미지가 처음 들어올 때 만든다.
    """

    def __init__(self, config_path: Path, *, device: str | None = None):
        config_module = _import_lane("config")
        estimator_module = _import_lane("estimator")
        integrated_module = _import_lane("integrated")
        config = config_module.load_config(config_path)
        if device is not None:
            if device not in LANE_DEVICES:
                raise ValueError(f"lane device must be one of {LANE_DEVICES}")
            config = dataclasses.replace(config, device=device)
        self.config = config
        self._estimators = estimator_module
        self._video = integrated_module.IntegratedVideoPathEstimator(config)
        self._image = None
        self._is_video = True

    @property
    def weights(self) -> Path:
        return Path(self.config.weights)

    def reset(self, *, video: bool = True) -> None:
        """새 입력을 시작한다. 영상이면 차로 변경 추적 상태를 지운다."""
        self._is_video = video
        if video:
            self._video.reset()
        elif self._image is None:
            self._image = self._estimators.PathEstimator(
                self.config, detector=self._video.detector
            )

    def estimate(
        self, frame: NDArray[np.uint8], frame_index: int, timestamp_ms: float | None
    ) -> PathResult:
        if not self._is_video:
            return self._image.estimate_path(frame)
        # 경로 모듈의 시각 인자는 정수 ms다. 시각을 모르면 None을 그대로 넘겨
        # 경로 모듈이 차로 변경 판정을 보류하게 한다.
        stamp = None if timestamp_ms is None else round(timestamp_ms)
        return self._video.update(frame, frame_index=frame_index, timestamp_ms=stamp)
