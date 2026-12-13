"""Export the trained night verifier to FP16 and FP32 RoadEye Core ML packages."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
import numpy as np
import torch
from torchvision.models import resnet18

RESNET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
BATCH = 4
PIXELS = 3 * 128 * 128


def coefficients(path, shape):
    values = np.load(path, allow_pickle=False)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid verifier coefficients in {path}")
    return values


class VerifierGraph(torch.nn.Module):
    """Three common margins, a bicycle margin and four bicycle box deltas."""

    def __init__(self, source):
        super().__init__()
        path = source / "resnet18.pth"
        if hashlib.sha256(path.read_bytes()).hexdigest() != RESNET_SHA256:
            raise ValueError("Unexpected ResNet18 weights")
        self.net = resnet18(weights=None)
        self.net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.net.fc = torch.nn.Identity()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        heads = coefficients(source / "heads.npy", (3, 513))
        bike = coefficients(source / "bike.npy", (513,))
        reg = coefficients(source / "reg.npy", (4, 516))
        # Columns: geometry (3), normalized embedding (512), bias (1).
        # The regression head was trained with embeddings scaled by three.
        matrix = np.zeros((8, 516), dtype=np.float32)
        matrix[:3, 3:] = heads
        matrix[3, 3:] = bike
        matrix[4:] = reg
        matrix[4:, 3:-1] *= 3
        self.register_buffer("weight", torch.from_numpy(matrix[:, :-1].copy()))
        self.register_buffer("bias", torch.from_numpy(matrix[:, -1].copy()))

    def forward(self, images):
        rgb = images[:, :PIXELS].reshape(BATCH, 3, 128, 128)
        features = self.net((rgb / 255.0 - self.mean) / self.std)
        norm = torch.sqrt((features * features).sum(dim=1, keepdim=True)).clamp_min(
            1e-6
        )
        inputs = torch.cat((images[:, PIXELS:], features / norm), dim=1)
        return torch.nn.functional.linear(inputs, self.weight, self.bias)


def build(source, destination):
    """Build a fast package and a reference package for borderline crops."""
    if destination.exists():
        raise FileExistsError(destination)
    model = VerifierGraph(source).eval()
    example = torch.zeros((BATCH, PIXELS + 3))
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "night-verifier"
        staging.mkdir()
        digests = {}
        for name, precision in (
            ("fp16", ct.precision.FLOAT16),
            ("fp32", ct.precision.FLOAT32),
        ):
            package = ct.convert(
                traced,
                convert_to="mlprogram",
                compute_precision=precision,
                inputs=[
                    ct.TensorType(name="images", shape=example.shape, dtype=np.float32)
                ],
                outputs=[ct.TensorType(name="predictions", dtype=np.float32)],
                minimum_deployment_target=ct.target.macOS15,
                skip_model_load=True,
            )
            path = staging / f"{name}.mlpackage"
            package.save(str(path))
            for f in sorted(path.rglob("*")):
                if f.is_file():
                    digests[str(f.relative_to(staging))] = hashlib.sha256(
                        f.read_bytes()
                    ).hexdigest()
        manifest = (json.dumps(digests, indent=2) + "\n").encode()
        (staging / "files.json").write_bytes(manifest)
        print(
            "Verifier manifest SHA256", hashlib.sha256(manifest).hexdigest(), flush=True
        )
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    build(args.source, args.out)
