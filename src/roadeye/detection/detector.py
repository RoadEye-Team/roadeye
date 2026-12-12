"""전체 BGR 프레임을 프로젝트 클래스의 원본 픽셀 박스로 변환한다."""

from collections import Counter
from numbers import Real

import numpy as np
import torch
from numpy.typing import NDArray
from torchvision.ops import nms

from .config import DetectionConfig
from .contract import Detection, make_detection, validate_frame
from .model import load_model

INFERENCE_MAX_DET = 300


class ObjectDetector:
    def __init__(
        self, config: DetectionConfig, *, project_classes: tuple[int, ...] | None = None
    ):
        mapping = config.mapping
        if mapping is None:
            raise ValueError("detection requires a project class mapping")
        self._model = load_model(config)
        self._device = config.device
        self._imgsz = config.imgsz
        self._conf = config.conf
        self._inference_floor = config.inference_floor
        self._iou = config.nms_iou

        names = self._model.names
        self._source_ids = frozenset(names)
        self._classes: dict[int, tuple[int, str]] = {}
        self._class_conf = dict(config.class_conf)
        for source_id, name in names.items():
            if config.model_kind == "coco":
                if name not in mapping.coco_to_project:
                    continue
                name = mapping.coco_to_project[name]
                project_id = mapping.project_names.index(name)
            else:
                project_id = source_id
            if project_classes is None or project_id in project_classes:
                self._classes[source_id] = (project_id, name)
        counts = Counter(class_id for class_id, _ in self._classes.values())
        self._merged_ids = [class_id for class_id, count in counts.items() if count > 1]

    def detect(
        self, frame: NDArray[np.uint8], *, conf: float | None = None
    ) -> list[Detection]:
        """원본 좌표의 객체 목록을 반환한다. conf를 지정하면 모든 클래스에 그 값을 쓴다."""
        validate_frame(frame)
        threshold = self._inference_floor if conf is None else conf
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not 0 <= threshold <= 1
        ):
            raise ValueError("conf must be within [0, 1]")
        (result,) = self._model.predict(
            source=frame,
            imgsz=self._imgsz,
            device=self._device,
            conf=float(threshold),
            iou=self._iou,
            classes=list(self._classes),
            max_det=INFERENCE_MAX_DET,
            quantize=32,
            agnostic_nms=False,
            verbose=False,
            save=False,
        )
        height, width = frame.shape[:2]
        if result.orig_shape != (height, width) or result.boxes is None:
            raise ValueError("expected detection boxes in the original frame geometry")
        boxes = result.boxes.cpu().numpy()
        records = []
        for source_id, score, coords in zip(
            boxes.cls, boxes.conf, boxes.xyxy, strict=True
        ):
            if source_id not in self._source_ids:
                raise ValueError(f"unexpected model class ID: {source_id}")
            if source_id not in self._classes:
                continue
            if not np.isfinite(coords).all():
                raise ValueError("model returned non-finite box coordinates")
            x1, y1, x2, y2 = np.clip(coords, 0, [width, height, width, height])
            if x1 >= x2 or y1 >= y2:
                continue
            class_id, name = self._classes[source_id]
            if (
                conf is None
                and self._class_conf
                and float(score) <= self._class_conf.get(name, self._conf)
            ):
                continue
            records.append(make_detection(class_id, name, score, [x1, y1, x2, y2]))
        return self._suppress_merged(records)

    def _suppress_merged(self, records: list[Detection]) -> list[Detection]:
        # 모델 NMS는 car, bus, truck을 서로 다른 클래스로 처리한다.
        removed = set()
        for class_id in self._merged_ids:
            indices = [
                i for i, obj in enumerate(records) if obj["class_id"] == class_id
            ]
            if len(indices) < 2:
                continue
            boxes = torch.tensor([records[i]["bbox_xyxy"] for i in indices])
            scores = torch.tensor([records[i]["confidence"] for i in indices])
            kept = nms(boxes, scores, self._iou).tolist()
            removed.update(set(indices) - {indices[j] for j in kept})
        return [obj for i, obj in enumerate(records) if i not in removed]
