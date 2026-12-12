"""FP32 Core ML components for the two validated phase-2 letterbox shapes."""

import ctypes
import hashlib
import json
import os
import platform
import stat
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from weakref import finalize

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from roadeye.detection.candidate import load_detector
from roadeye.detection.contract import validate_frame
from roadeye.detection.detector import INFERENCE_MAX_DET
from roadeye.detection.lighting import frame_probability

TEAM_RECALL_MANIFEST_SHA256 = (
    "b0fe61bfdfbc88f318b256f7bba5061f7e75152a7f080327a5af5bf899e3441d"
)

MODEL_ORDER = (
    "coco26m_960",
    "quality1_768",
    "motorbest_768",
    "full1_640",
    "F1_640",
    "v15_640",
)


def _read_regular_asset(path):
    def open_asset(name, flags):
        # On macOS a special file can block during open, before fstat runs.
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=open_asset) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected a regular Core ML asset: {path}")
        return stream.read(info.st_size)


class CoreMLModel:
    def __init__(self, bridge, path, shape, compute_units):
        self.bridge = bridge
        self.shape = shape
        error = ctypes.create_string_buffer(1024)
        self.handle = bridge.roadeye_open(bytes(path), compute_units, error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode())
        self._release = finalize(self, bridge.roadeye_close, self.handle)

    def predict(self, array):
        output = np.empty(self.shape, dtype=np.float32)
        error = ctypes.create_string_buffer(1024)
        ok = self.bridge.roadeye_predict(
            self.handle,
            array.ctypes.data,
            array.size,
            output.ctypes.data,
            output.size,
            error,
            len(error),
        )
        if not ok:
            raise RuntimeError(error.value.decode())
        return torch.from_numpy(output)

    def close(self):
        self._release()


def load_bridge(path):
    # Load the exact verified bytes into dyld even if the installation is replaced.
    binary = path.read_bytes()
    if (
        hashlib.sha256(binary).hexdigest()
        != "8df628a9d66cd1e263c646d1597b25c2e91f9cc323acf7bc1bf01416c9094a66"
    ):
        raise ValueError("Core ML bridge checksum mismatch")
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "coreml_bridge.dylib"
        snapshot.write_bytes(binary)
        lib = ctypes.CDLL(str(snapshot))
    lib.roadeye_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.roadeye_open.restype = ctypes.c_void_p
    lib.roadeye_predict.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.roadeye_predict.restype = ctypes.c_int
    lib.roadeye_close.argtypes = [ctypes.c_void_p]
    lib.roadeye_close.restype = None
    return lib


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
                self._load_night_recall(config.parent, assets / "night-recall-1280")
            self._warm_models()
        except BaseException:
            self.close()
            raise

    def _load_night_recall(self, configs, assets):
        from .night_recall import NightRecallDetector

        try:
            manifest_data = _read_regular_asset(assets / "files.json")
        except FileNotFoundError as error:
            raise FileNotFoundError(
                "Build the 1280 Core ML assets with scripts/build_night_recall_coreml.py"
            ) from error
        expected = os.environ.get(
            "ROADEYE_RECALL_MANIFEST_SHA256", TEAM_RECALL_MANIFEST_SHA256
        )
        if hashlib.sha256(manifest_data).hexdigest() != expected:
            raise ValueError("Unexpected night recall Core ML model manifest")
        hashes = json.loads(manifest_data)
        self.recall = NightRecallDetector(self.engine, configs, device="mps")
        self.components.update(self.recall.aux)
        self.pads[1280] = LetterBox((1280, 1280), auto=True, stride=32)
        for name, detector in self.recall.aux.items():
            for height in (736, 992):
                package = assets / f"{name}-{height}.mlpackage"
                anchors = sum(
                    (height // stride) * (1280 // stride) for stride in (8, 16, 32)
                )
                shape = (1, 4 + len(detector._model.names), anchors)
                # Compile the verified bytes, including only the expected package members.
                with TemporaryDirectory() as tmp:
                    snapshot = Path(tmp) / package.name
                    for rel in (
                        "Manifest.json",
                        "Data/com.apple.CoreML/model.mlmodel",
                        "Data/com.apple.CoreML/weights/weight.bin",
                    ):
                        data = _read_regular_asset(package / rel)
                        if hashlib.sha256(data).hexdigest() != hashes.get(
                            f"{package.name}/{rel}"
                        ):
                            raise ValueError(
                                f"Core ML asset checksum mismatch: {package.name}/{rel}"
                            )
                        member = snapshot / rel
                        member.parent.mkdir(parents=True, exist_ok=True)
                        member.write_bytes(data)
                    self.models[name, height, 1280] = CoreMLModel(
                        self.bridge, snapshot, shape, 2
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
        scores = self.models[name, *tensor.shape[2:]].predict(tensor)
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
            for name in active + auxiliary:
                size = self.components[name]._imgsz
                if size in tensors:
                    continue
                pad = self.pads[size]
                padded = pad(image=frame)
                if (name, *padded.shape[:2]) not in self.models:
                    return pipeline.detect(frame, conf=conf)
                array = np.ascontiguousarray(
                    padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
                )
                np.divide(array, 255.0, out=array)
                tensors[size] = array

            def submit(names):
                for name in names:
                    tensor = tensors[self.components[name]._imgsz]
                    self.pending[name] = self.pool.submit(
                        self._component, name, tensor, frame.shape
                    )

            try:
                submit(active)
                if auxiliary:
                    return pipeline.detect(
                        frame, conf=conf, start_aux=lambda: submit(auxiliary)
                    )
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
