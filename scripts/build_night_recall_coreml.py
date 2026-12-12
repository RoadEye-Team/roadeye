"""Build the fixed-shape Core ML auxiliary packages from the installed RoadEye weights."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
import numpy as np
import torch

from roadeye.detection.config import load_config
from roadeye.detection.coreml_native import RECALL_HEIGHTS
from roadeye.detection.model import load_model


class Predictions(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        result = self.model(images)
        return result[0] if isinstance(result, (list, tuple)) else result


def build(configs, destination, *, fast=False):
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    digests = {}
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "night-recall-1280"
        staging.mkdir()
        for name, config_name in (
            ("coco", "candidate-coco26m_960.toml"),
            ("quality", "candidate-quality1_768.toml"),
        ):
            config = load_config(configs / config_name, device="cpu")
            shapes = [(height, 1280) for height in RECALL_HEIGHTS]
            if fast and name == "coco":
                # A 1000x580 frame also needs the 960 base model at height 576.
                shapes.append((576, 960))
            for height, width in shapes:
                precision = (
                    ct.precision.FLOAT16
                    if fast and name == "coco" and width == 1280
                    else ct.precision.FLOAT32
                )
                model = load_model(config).model.eval().float().fuse(verbose=False)
                network = Predictions(model).eval()
                images = torch.zeros(1, 3, height, width)
                with torch.no_grad():
                    network(images)
                    traced = torch.jit.trace(network, images, check_trace=False)
                package = ct.convert(
                    traced,
                    convert_to="mlprogram",
                    compute_precision=precision,
                    inputs=[
                        ct.TensorType(
                            name="images", shape=images.shape, dtype=np.float32
                        )
                    ],
                    outputs=[ct.TensorType(name="predictions", dtype=np.float32)],
                    minimum_deployment_target=ct.target.macOS15,
                    skip_model_load=True,
                )
                prefix = name if width == 1280 else "coco26m_960"
                path = staging / f"{prefix}-{height}.mlpackage"
                package.save(str(path))
                for item in sorted(path.rglob("*")):
                    if item.is_file():
                        digests[str(item.relative_to(staging))] = hashlib.sha256(
                            item.read_bytes()
                        ).hexdigest()
        manifest = (json.dumps(digests, indent=2) + "\n").encode()
        (staging / "files.json").write_bytes(manifest)
        key = (
            "ROADEYE_FAST_RECALL_MANIFEST_SHA256"
            if fast
            else "ROADEYE_RECALL_MANIFEST_SHA256"
        )
        # Never publish a build before its independent digest reaches stdout.
        print(f"export {key}={hashlib.sha256(manifest).hexdigest()}", flush=True)
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use FP16 compute only for YOLO26m 1280, keeping FP32 inputs and outputs.",
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    folder = "night-recall-1280-fast" if args.fast else "night-recall-1280-v2"
    destination = args.out or Path("weights/coreml/compiled_models") / folder
    build(args.configs, destination, fast=args.fast)
