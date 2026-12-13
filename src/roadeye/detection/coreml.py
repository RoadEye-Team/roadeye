"""Core ML components for verified phase-2 letterbox shapes."""

import hashlib
import json
import logging
import os
import platform
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import cv2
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
from roadeye.detection.lighting import NIGHT_RECALL_THRESHOLD, frame_probability

log = logging.getLogger(__name__)

FAST_RECALL_MANIFEST_SHA256 = (
    "d037ebb10f1a47cb8c58beab6f603b96ca04de26ffbbcd840526c4f1d8a2b1d6"
)
LEGACY_RECALL_MANIFEST_SHA256 = (
    "b0fe61bfdfbc88f318b256f7bba5061f7e75152a7f080327a5af5bf899e3441d"
)

TEAM_RECALL_MANIFEST_SHA256 = (
    "64c0cde5b20741dd5109b3faaa109ca371b9e6499c1f3c8c95470f45b30b0d58"
)

COCO_576_HASHES = {
    "coco26m_960-576.mlpackage/Data/com.apple.CoreML/model.mlmodel": "bdd6a4c7bbd20bf830cb9aa9a6d5f7a0682da0525c2ad93be1daf24653bc771d",
    "coco26m_960-576.mlpackage/Data/com.apple.CoreML/weights/weight.bin": "ade4162681a379db72d8781660dc6fec1907f2d7a57a88d49ce2c8d67cb2c55a",
    "coco26m_960-576.mlpackage/Manifest.json": "1b866191b3647340174da1d3893ca7bf44ccc3bdcf0f6c70732a8d2540e9acc8",
}

MODEL_ORDER = (
    "coco26m_960",
    "quality1_768",
    "motorbest_768",
    "full1_640",
    "F1_640",
    "v15_640",
)


@contextmanager
def _verified_package(package, hashes):
    # Core ML sees only the verified bytes, even if installed files change.
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / package.name
        for rel, limit in (
            ("Manifest.json", 64 * 1024),
            ("Data/com.apple.CoreML/model.mlmodel", 16 * 1024**2),
            ("Data/com.apple.CoreML/weights/weight.bin", 128 * 1024**2),
        ):
            data = read_regular_asset(package / rel, limit)
            key = f"{package.name}/{rel}"
            if hashlib.sha256(data).hexdigest() != hashes.get(key):
                raise ValueError(f"Core ML asset checksum mismatch: {key}")
            member = snapshot / rel
            member.parent.mkdir(parents=True, exist_ok=True)
            member.write_bytes(data)
        yield snapshot


class CoreMLDetector:
    """Preserves the six-model profile. Uncovered input shapes use its original implementation."""

    fast_recall = False

    def __init__(self, config, assets=None, *, night_recall=False, fast_recall=False):
        if fast_recall and not night_recall:
            raise ValueError("Fast Core ML requires the 1280 night recall profile")
        self.fast_recall = fast_recall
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
            self._base_960_units = manifest["models"]["coco26m_960"]["units"]
            if night_recall:
                expanded = assets / "night-recall-1280-v2"
                recall_assets = (
                    expanded if expanded.exists() else assets / "night-recall-1280"
                )
                if fast_recall:
                    recall_assets = assets / "night-recall-1280-fast"
                self._load_night_recall(config.parent, recall_assets)
            self._warm_models()
            self._load_optional_base_576(assets)
        except BaseException:
            self.close()
            raise

    def _load_optional_base_576(self, assets):
        # The fast bundle owns its 576 model. Only older installs need this
        # separate extension, and the normal shape fallback works without it.
        key = ("coco26m_960", 576, 960)
        if key in self.models:
            return
        try:
            if (assets / "coco26m_960-576.mlpackage").exists():
                self._load_base_576(assets, COCO_576_HASHES)
                self._warm_model(*key)
        except (OSError, ValueError, RuntimeError) as error:
            if key in self.models:
                self.models[key].close()
                del self.models[key]
            log.warning("Skipping optional 576x960 Core ML package: %s", error)

    def _load_base_576(self, assets, hashes):
        # 1000x580 maps to 576x960 for the primary YOLO26m model.
        with _verified_package(
            assets / "coco26m_960-576.mlpackage", hashes
        ) as snapshot:
            self.models["coco26m_960", 576, 960] = CoreMLModel(
                self.bridge, snapshot, (1, 84, 11340), self._base_960_units
            )

    def _load_night_recall(self, configs, assets):
        from .night_recall import NightRecallDetector

        fast = self.fast_recall
        try:
            manifest_data = read_regular_asset(assets / "files.json", 64 * 1024)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                "Build the 1280 Core ML assets with scripts/build_night_recall_coreml.py"
                + (" --fast" if fast else "")
            ) from error
        expanded = assets.name == "night-recall-1280-v2"
        expected = os.environ.get(
            "ROADEYE_RECALL_MANIFEST_SHA256",
            TEAM_RECALL_MANIFEST_SHA256 if expanded else LEGACY_RECALL_MANIFEST_SHA256,
        )
        if fast:
            expected = os.environ.get(
                "ROADEYE_FAST_RECALL_MANIFEST_SHA256", FAST_RECALL_MANIFEST_SHA256
            )
        if hashlib.sha256(manifest_data).hexdigest() != expected:
            raise ValueError("Unexpected night recall Core ML model manifest")
        hashes = json.loads(manifest_data)
        if fast and "coco26m_960-576.mlpackage/Manifest.json" in hashes:
            self._load_base_576(assets, hashes)
        self.recall = NightRecallDetector(self.engine, configs, device="mps")
        self.components.update(self.recall.aux)
        self.pads[1280] = LetterBox((1280, 1280), auto=True, stride=32)
        for name, detector in self.recall.aux.items():
            for height in RECALL_HEIGHTS if expanded or fast else (736, 992):
                package = assets / f"{name}-{height}.mlpackage"
                anchors = sum(
                    (height // stride) * (1280 // stride) for stride in (8, 16, 32)
                )
                shape = (1, 4 + len(detector._model.names), anchors)
                with _verified_package(package, hashes) as snapshot:
                    self.models[name, height, 1280] = IsolatedCoreMLModel(
                        assets.parent.parent / "coreml_bridge.dylib",
                        snapshot,
                        (1, 3, height, 1280),
                        shape,
                        2,
                    )
            detector.detect = self._dispatch(name, detector.detect, expected_conf=None)

    def _warm_models(self):
        # Run each exact input shape before the camera starts delivering frames.
        for key in self.models:
            self._warm_model(*key)

    def _warm_model(self, name, height, width):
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
        model = self.models[name, *tensor.shape[2:]]
        try:
            scores = torch.from_numpy(model.predict(tensor))
        finally:
            if isinstance(model, IsolatedCoreMLModel) and model.closed:
                log.warning(
                    "Core ML worker %s %sx%s closed; later frames use MPS for this stream and shape until the detector is reopened",
                    name,
                    *tensor.shape[2:],
                )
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

    def detect(self, frame, *, conf=None, schedule=None):
        boxes, _ = self.detect_with_lighting(frame, conf=conf, schedule=schedule)
        return boxes

    @torch.inference_mode()
    def detect_with_lighting(self, frame, *, conf=None, schedule=None):
        """Return detections and the same lighting probability used for routing."""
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
            auxiliary = (
                tuple(self.recall.aux)
                if self.recall and probability >= NIGHT_RECALL_THRESHOLD
                else ()
            )
            tensors = {}

            def tensor_for(name):
                size = self.components[name]._imgsz
                if size not in tensors:
                    padded = self.pads[size](image=frame)
                    if (name, *padded.shape[:2]) not in self.models:
                        return None
                    # Convert BGR to planar RGB directly. Keep FP32 division
                    # to avoid the rounding change from a reciprocal multiply.
                    array = cv2.dnn.blobFromImage(padded, swapRB=True)
                    np.divide(array, 255.0, out=array)
                    tensors[size] = array
                tensor = tensors[size]
                return tensor if (name, *tensor.shape[2:]) in self.models else None

            def submit(name, tensor):
                # submit() can enqueue work before it returns the Future. If
                # interrupted during handoff, never let an untracked task
                # touch the model or its shared request/response buffers.
                gate = Lock()
                registered = False

                def run():
                    with gate:
                        if not registered:
                            return []
                    return self._component(name, tensor, frame.shape)

                with gate:
                    self.pending[name] = self.pool.submit(run)
                    registered = True

            def start_aux():
                # Standard mode waits for fusion to confirm available slots.
                # Missing or closed workers use the original MPS dispatch.
                # Keep closed workers owned so close() can retry cleanup.
                for name in auxiliary:
                    try:
                        tensor = tensor_for(name)
                        if tensor is None:
                            continue
                        model = self.models[name, *tensor.shape[2:]]
                        if isinstance(model, IsolatedCoreMLModel) and model.closed:
                            continue
                        submit(name, tensor)
                    except Exception as error:  # noqa: BLE001 — optional stream boundary
                        # Let the stream's regular error handler preserve other detections.
                        failure = Future()
                        failure.set_exception(error)
                        self.pending[name] = failure

            supported = all(tensor_for(name) is not None for name in active)
            try:
                if supported:
                    for name in active:
                        submit(name, tensors[self.components[name]._imgsz])
                if self.recall is not None:
                    launch = start_aux if supported and auxiliary else None
                    # Fast mode overlaps the full-rate 1280 passes with base
                    # work. Fusion still decides whether to use the results.
                    # An explicit cadence must never submit a skipped frame.
                    if self.fast_recall and launch is not None and schedule is None:
                        launch()
                        launch = None
                    boxes = self.recall.detect(
                        frame,
                        conf=conf,
                        probability=probability,
                        schedule=schedule,
                        start_aux=launch,
                    )
                else:
                    boxes = self.engine.detect(frame, conf=conf)
                return boxes, probability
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
