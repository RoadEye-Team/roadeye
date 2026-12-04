"""가중치 로딩 시 모델의 출력 클래스와 설정을 대조한다."""

import hashlib
import weakref
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from ultralytics import YOLO
from ultralytics.utils import ROOT, YAML

from .config import DetectionConfig


def validate_model_names(config: DetectionConfig, names: dict[int, str]) -> None:
    if config.model_kind == "coco":
        expected = YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"]
        if config.mapping and config.mapping.coco_to_project.keys() - set(
            names.values()
        ):
            raise ValueError("COCO mapping contains a source missing from model.names")
    else:
        if config.mapping is None:
            raise ValueError("finetuned requires an approved mapping")
        expected = dict(enumerate(config.mapping.project_names))
    if names != expected:
        raise ValueError(
            f"model.names does not match the {config.model_kind} class IDs and names"
        )


def load_model(config: DetectionConfig) -> YOLO:
    """지정된 로컬 파일과 장치를 사용한다. 로딩 또는 장치 오류는 호출자에게 전달한다."""
    if not config.weights.is_file():
        raise FileNotFoundError(config.weights)
    # Ultralytics는 파일 경로를 다시 연다. 원본이 교체되어도 검증한 바이트를 읽도록 한다.
    with ExitStack() as cleanup:
        directory = cleanup.enter_context(TemporaryDirectory(prefix="roadeye-weights-"))
        snapshot = Path(directory) / config.weights.name
        digest = hashlib.sha256()
        with config.weights.open("rb") as source, snapshot.open("xb") as target:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() != config.weights_sha256:
            raise ValueError(f"SHA-256 mismatch for {config.weights.name}")

        model = YOLO(snapshot)
        if model.task != "detect":
            raise ValueError(f"expected a detection model, got {model.task}")
        validate_model_names(config, model.names)
        model = model.to(config.device)
        # 모델이 나중에 ckpt_path를 다시 열 수 있도록 수명을 맞춘다.
        weakref.finalize(model, cleanup.pop_all().close)
        return model
