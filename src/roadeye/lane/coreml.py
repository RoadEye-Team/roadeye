"""Native Core ML predictor for the compiled UFLDv2 model on Apple Silicon."""

import platform
import sys
from pathlib import Path
from threading import Lock

import numpy as np

FLOAT_BYTES = np.dtype(np.float32).itemsize


class CoreMLLaneError(RuntimeError):
    """The native lane model could not be loaded or run."""


def _require(result, error, action):
    if result is None:
        detail = error.localizedDescription() if error is not None else "no result"
        raise CoreMLLaneError(f"{action}: {detail}")
    return result


class CoreMLLaneModel:
    def __init__(
        self, path: Path, input_shape: tuple[int, ...], output_shapes: dict[str, tuple[int, ...]]
    ):
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise CoreMLLaneError("Compiled lane models require Apple Silicon macOS")
        try:
            is_directory = path.is_dir()
        except OSError as error:
            raise CoreMLLaneError(
                f"Cannot access compiled lane model {path}: {error}"
            ) from error
        if not is_directory:
            raise CoreMLLaneError(f"Compiled lane model directory not found: {path}")
        try:
            import CoreML
            import objc
            from Foundation import NSURL
        except (ImportError, OSError) as error:
            raise CoreMLLaneError(
                "Install the RoadEye lane extra to use Core ML"
            ) from error

        self._objc = objc
        self._output_shapes = output_shapes
        self._lock = Lock()
        try:
            with objc.autorelease_pool():
                self._float32 = CoreML.MLMultiArrayDataTypeFloat32
                config = CoreML.MLModelConfiguration.alloc().init()
                config.setComputeUnits_(CoreML.MLComputeUnitsAll)
                url = NSURL.fileURLWithPath_isDirectory_(str(path.resolve()), True)
                model, error = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(
                    url, config, None
                )
                self._model = _require(model, error, f"Cannot load {path}")
                array, error = CoreML.MLMultiArray.alloc().initWithShape_dataType_error_(
                    input_shape, self._float32, None
                )
                array = _require(array, error, "Cannot allocate Core ML input")
                strides = tuple(int(stride) * FLOAT_BYTES for stride in array.strides())
                span = FLOAT_BYTES + sum(
                    (dim - 1) * stride
                    for dim, stride in zip(input_shape, strides, strict=True)
                )
                self._input = np.ndarray(
                    input_shape,
                    np.float32,
                    buffer=array.dataPointer().as_buffer(span),
                    strides=strides,
                )
                features = {
                    "images": CoreML.MLFeatureValue.featureValueWithMultiArray_(array)
                }
                provider = CoreML.MLDictionaryFeatureProvider.alloc()
                provider, error = provider.initWithDictionary_error_(features, None)
                self._input_provider = _require(provider, error, "Cannot set Core ML input")
        except (objc.error, AttributeError, OSError, TypeError, ValueError) as error:
            raise CoreMLLaneError(
                f"Cannot prepare compiled lane model {path}: {error}"
            ) from error

    def predict(self, image):
        try:
            with self._lock, self._objc.autorelease_pool():
                np.copyto(self._input, image)
                result, error = self._model.predictionFromFeatures_error_(
                    self._input_provider, None
                )
                result = _require(result, error, "Compiled lane prediction failed")
                return [
                    self._output(result, name, shape)
                    for name, shape in self._output_shapes.items()
                ]
        except (self._objc.error, AttributeError, OSError, TypeError, ValueError) as error:
            raise CoreMLLaneError(f"Compiled lane prediction failed: {error}") from error

    def _output(self, result, name, shape):
        feature = result.featureValueForName_(name)
        array = feature.multiArrayValue() if feature is not None else None
        if (
            array is None
            or tuple(array.shape()) != shape
            or array.dataType() != self._float32
        ):
            raise CoreMLLaneError(
                f"Expected a float32 Core ML output {name} of shape {shape}"
            )

        data = None

        def read(buffer, _size):
            nonlocal data
            # PyObjC converts this const buffer to Python-owned bytes for the callback.
            data = buffer

        array.getBytesWithHandler_(read)
        if data is None:
            raise CoreMLLaneError(f"Cannot read Core ML output {name}")
        strides = tuple(int(stride) * FLOAT_BYTES for stride in array.strides())
        return np.ndarray(shape, np.float32, buffer=data, strides=strides)
