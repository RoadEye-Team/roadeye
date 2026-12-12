"""FP32 Core ML components for the two validated phase-2 letterbox shapes."""

import hashlib
import json
import os
import platform
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from roadeye.detection.candidate import load_detector
from roadeye.detection.contract import validate_frame
from roadeye.detection.coreml_native import (
    RECALL_HEIGHTS,
    CoreMLModel,
    IsolatedCoreMLModel,
    load_bridge,
    read_regular_asset,
)
from roadeye.detection.detector import INFERENCE_MAX_DET
from roadeye.detection.lighting import frame_probability

LEGACY_RECALL_MANIFEST_SHA256 = (
    "b0fe61bfdfbc88f318b256f7bba5061f7e75152a7f080327a5af5bf899e3441d"
)

TEAM_RECALL_MANIFEST_SHA256 = (
    "64c0cde5b20741dd5109b3faaa109ca371b9e6499c1f3c8c95470f45b30b0d58"
)

MODEL_ORDER = (
    "coco26m_960",
    "quality1_768",
    "motorbest_768",
    "full1_640",
    "F1_640",
    "v15_640",
)


class CoreMLDetector:
    """Preserves the six-model profile. Uncovered input shapes use its original implementation."""

    def __init__(self, config, assets=None, *, night_recall=False):
        config = Path(config).resolve()
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("This profile requires Apple Silicon macOS")
        assets = Path(assets or config.parent.parent / "weights/coreml/compiled_models")
        manifest_data = (assets / "manifest.json").read_bytes()
        if (
            hashlib.sha256(manifest_data).hexdigest()
            != "b0bf85985009b70185b3a3d59a2a41e74495dda21474811975a4f61e9cc3c000"
        ):
            raise ValueError("Unexpected Core ML model manifest")
        manifest = json.loads(manifest_data)
        for rel, digest in manifest["files"].items():
            if hashlib.sha256((assets / rel).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Core ML asset checksum mismatch: {rel}")
        for filename, digest in manifest["configs"].items():
            if (
                hashlib.sha256((config.parent / filename).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(f"RoadEye configuration checksum mismatch: {filename}")
        if config.name != "detection-candidate-night-v2.json":
            raise ValueError("Expected RoadEye phase 2 configuration")
        self.engine = load_detector(config, device="mps")
        self.recall = None
        self.bridge = load_bridge(assets.parent / "coreml_bridge.dylib")
        self.components = self.engine.base.detectors | self.engine.models
        day_sources = {
            source
            for rule in self.engine.base.rules
            for source in rule["day"]["sources"]
        }
        self.day_models = tuple(name for name in MODEL_ORDER if name in day_sources)
        self.models = {}
        self.pads = {}
        self.lock = Lock()
        self.pending = {}
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=manifest["workers"])
        try:
            for name, spec in manifest["models"].items():
                detector = self.components[name]
                size = detector._imgsz
                stride = int(detector._model.model.stride.max())
                self.pads[size] = LetterBox((size, size), auto=True, stride=stride)
                for variant, shape in (
                    (spec, manifest["padded_shapes"][str(size)]),
                    (
                        manifest["additional_models"][name],
                        manifest["additional_models"][name]["input_hw"],
                    ),
                ):
                    key = (name, *shape)
                    self.models[key] = CoreMLModel(
                        self.bridge,
                        assets / variant["file"],
                        tuple(variant["output_shape"]),
                        variant["units"],
                    )
                detector.detect = self._dispatch(name, detector.detect)
            if night_recall:
                expanded = assets / "night-recall-1280-v2"
                recall_assets = (
                    expanded if expanded.exists() else assets / "night-recall-1280"
                )
                self._load_night_recall(config.parent, recall_assets)
            self._warm_models()
        except BaseException:
            self.close()
            raise

    def _load_night_recall(self, configs, assets):
        from .night_recall import NightRecallDetector

        try:
            manifest_data = read_regular_asset(assets / "files.json", 64 * 1024)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                "Build the 1280 Core ML assets with scripts/build_night_recall_coreml.py"
            ) from error
        expanded = assets.name == "night-recall-1280-v2"
        expected = os.environ.get(
            "ROADEYE_RECALL_MANIFEST_SHA256",
            TEAM_RECALL_MANIFEST_SHA256 if expanded else LEGACY_RECALL_MANIFEST_SHA256,
        )
        if hashlib.sha256(manifest_data).hexdigest() != expected:
            raise ValueError("Unexpected night recall Core ML model manifest")
        hashes = json.loads(manifest_data)
        self.recall = NightRecallDetector(self.engine, configs, device="mps")
        self.components.update(self.recall.aux)
        self.pads[1280] = LetterBox((1280, 1280), auto=True, stride=32)
        for name, detector in self.recall.aux.items():
            for height in RECALL_HEIGHTS if expanded else (736, 992):
                package = assets / f"{name}-{height}.mlpackage"
                anchors = sum(
                    (height // stride) * (1280 // stride) for stride in (8, 16, 32)
                )
                shape = (1, 4 + len(detector._model.names), anchors)
                # Compile the verified bytes, including only the expected package members.
                with TemporaryDirectory() as tmp:
                    snapshot = Path(tmp) / package.name
                    for rel, limit in (
                        ("Manifest.json", 64 * 1024),
                        ("Data/com.apple.CoreML/model.mlmodel", 16 * 1024**2),
                        ("Data/com.apple.CoreML/weights/weight.bin", 128 * 1024**2),
                    ):
                        data = read_regular_asset(package / rel, limit)
                        if hashlib.sha256(data).hexdigest() != hashes.get(
                            f"{package.name}/{rel}"
                        ):
                            raise ValueError(
                                f"Core ML asset checksum mismatch: {package.name}/{rel}"
                            )
                        member = snapshot / rel
                        member.parent.mkdir(parents=True, exist_ok=True)
                        member.write_bytes(data)
                    self.models[name, height, 1280] = IsolatedCoreMLModel(
                        assets.parent.parent / "coreml_bridge.dylib",
                        snapshot,
                        height,
                        shape,
                        2,
                    )
            detector.detect = self._dispatch(name, detector.detect, expected_conf=None)

    def _warm_models(self):
        # Run each exact input shape before the camera starts delivering frames.
        for name, height, width in self.models:
            tensor = np.zeros((1, 3, height, width), dtype=np.float32)
            self.pool.submit(self._component, name, tensor, (height, width, 3)).result()

    def _dispatch(self, name, original, *, expected_conf=0.001):
        def detect(frame, *, conf=None):
            if name in self.pending:
                if conf != expected_conf:
                    raise ValueError("Unexpected component prediction floor")
                return self.pending[name].result()
            return original(frame, conf=conf)

        return detect

    @torch.inference_mode()
    def _component(self, name, tensor, frame_shape):
        detector = self.components[name]
        scores = torch.from_numpy(self.models[name, *tensor.shape[2:]].predict(tensor))
        boxes = non_max_suppression(
            scores,
            detector._conf if self.recall and name in self.recall.aux else 0.001,
            detector._iou,
            list(detector._classes),
            False,
            max_det=INFERENCE_MAX_DET,
            end2end=bool(getattr(detector._model.model, "end2end", False)),
        )[0]
        if len(boxes) == 0:
            return []
        boxes[:, :4] = scale_boxes(tensor.shape[2:], boxes[:, :4], frame_shape)
        data = boxes.numpy()
        if not np.isfinite(data).all() or np.any((data[:, 4] < 0) | (data[:, 4] > 1)):
            raise ValueError("Invalid model output")
        coords = np.clip(
            data[:, :4],
            0,
            [frame_shape[1], frame_shape[0], frame_shape[1], frame_shape[0]],
        )
        keep = (coords[:, 2] > coords[:, 0]) & (coords[:, 3] > coords[:, 1])
        # The original night specialist layer consumes motorcycle rows only, after per-model NMS.
        motorcycle_only = name in self.engine.models
        if motorcycle_only:
            keep &= np.isin(
                data[:, 5],
                [cid for cid, pair in detector._classes.items() if pair[0] == 2],
            )
        records = []
        for source, score, bbox in zip(
            data[keep, 5].tolist(), data[keep, 4].tolist(), coords[keep].tolist()
        ):
            class_id, class_name = detector._classes[source]
            records.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": score,
                    "bbox_xyxy": bbox,
                }
            )
        return records if motorcycle_only else detector._suppress_merged(records)

    @torch.inference_mode()
    def detect(self, frame, *, conf=None):
        validate_frame(frame)
        with self.lock:
            if self.closed:
                raise RuntimeError("Detector has been closed")
            # A prior cleanup wait may have been interrupted. Drain it before
            # dispatch can see the new frame, including on the MPS fallback path.
            if self.pending:
                self._drain_pending()
            probability = frame_probability(frame, self.engine.base.lighting)
            active = MODEL_ORDER if probability >= 0.5 else self.day_models
            pipeline = self.recall or self.engine
            auxiliary = (
                tuple(self.recall.aux) if self.recall and probability >= 0.10 else ()
            )
            tensors = {}

            def tensor_for(name):
                size = self.components[name]._imgsz
                if size not in tensors:
                    padded = self.pads[size](image=frame)
                    if (name, *padded.shape[:2]) not in self.models:
                        return None
                    array = np.ascontiguousarray(
                        padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
                    )
                    np.divide(array, 255.0, out=array)
                    tensors[size] = array
                tensor = tensors[size]
                return tensor if (name, *tensor.shape[2:]) in self.models else None

            def submit(name, tensor):
                self.pending[name] = self.pool.submit(
                    self._component, name, tensor, frame.shape
                )

            def start_aux():
                # Called only after fusion has confirmed room for supplements.
                # An uncovered auxiliary shape uses its original MPS dispatch.
                for name in auxiliary:
                    try:
                        tensor = tensor_for(name)
                        if tensor is not None:
                            submit(name, tensor)
                    except Exception as error:  # noqa: BLE001 — optional stream boundary
                        # Let the stream's regular error handler preserve other detections.
                        failure = Future()
                        failure.set_exception(error)
                        self.pending[name] = failure

            if any(tensor_for(name) is None for name in active):
                return pipeline.detect(frame, conf=conf)
            try:
                for name in active:
                    submit(name, tensors[self.components[name]._imgsz])
                if auxiliary:
                    return pipeline.detect(frame, conf=conf, start_aux=start_aux)
                return pipeline.detect(frame, conf=conf)
            finally:
                self._drain_pending()

    def _drain_pending(self):
        wait(self.pending.values())
        self.pending.clear()

    def close(self):
        with self.lock:
            self.closed = True
            if self.engine is None:
                return
            # Keep owned resources until their cleanup has succeeded. A caller
            # interrupted here can retry close(), while detect() stays disabled.
            self.pool.shutdown(wait=True)
            for model in self.models.values():
                model.close()
            self.models.clear()
            for component in self.components.values():
                component.__dict__.pop("detect", None)
            self.components.clear()
            self.pending.clear()
            self.recall = None
            self.engine = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
