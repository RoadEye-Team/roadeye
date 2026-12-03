"""가중치와 클래스 검사를 실제 모델로 실행하고 환경을 JSON으로 출력한다."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import cv2
import torch

from .config import load_config
from .model import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda:0"))
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config.device = args.device
    model = load_model(config)
    with config.weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torchvision": version("torchvision"),
                "ultralytics": version("ultralytics"),
                "numpy": version("numpy"),
                "opencv": cv2.__version__,
                "mps_available": torch.backends.mps.is_available(),
                "cuda_available": torch.cuda.is_available(),
                "device": str(model.device),
                "weights": config.weights.name,
                "sha256": digest,
                "model_kind": config.model_kind,
                "task": model.task,
                "class_count": len(model.names),
                "mapping_version": config.mapping.version if config.mapping else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
