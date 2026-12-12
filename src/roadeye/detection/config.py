"""모델과 프로젝트 클래스 설정. 매핑이 없는 COCO 모델은 로딩만 허용한다."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ClassMapping:
    version: str
    project_names: list[str]
    coco_to_project: dict[str, str]


@dataclass
class DetectionConfig:
    weights: Path
    weights_sha256: str
    model_kind: str
    device: str
    imgsz: int
    conf: float
    nms_iou: float
    mapping: ClassMapping | None
    class_conf: dict[str, float] = field(default_factory=dict)

    @property
    def inference_floor(self) -> float:
        if not self.class_conf or self.mapping is None:
            return self.conf
        return min(
            self.class_conf.get(name, self.conf) for name in self.mapping.project_names
        )


def _required_keys(
    table: dict, required: set[str], optional: tuple[str, ...] = ()
) -> None:
    missing = required.difference(table)
    unknown = table.keys() - required - set(optional)
    if missing or unknown:
        raise ValueError(
            f"missing fields: {sorted(missing)}, unknown fields: {sorted(unknown)}"
        )


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _read_mapping(table: dict, kind: str) -> ClassMapping:
    if not isinstance(table, dict):
        raise TypeError("mapping must be a table")
    required = {"version", "project_names"}
    if kind == "coco":
        required.add("coco_to_project")
    _required_keys(table, required)
    names = table["project_names"]
    if not _name(table["version"]):
        raise ValueError("mapping.version must be a non-empty string")
    if (
        not isinstance(names, list)
        or len(names) != 4
        or not all(map(_name, names))
        or len(set(names)) != 4
    ):
        raise ValueError(
            "mapping.project_names must contain four unique names in data.yaml order"
        )
    sources = table.get("coco_to_project", {})
    if kind == "coco" and (
        not isinstance(sources, dict)
        or not all(_name(k) and _name(v) for k, v in sources.items())
        or set(sources.values()) != set(names)
    ):
        raise ValueError("mapping.coco_to_project must cover all four project names")
    return ClassMapping(table["version"], names, sources)


def load_config(path: Path, *, device: str | None = None) -> DetectionConfig:
    """TOML 설정을 읽고 장비별 상대 경로를 설정 파일 기준으로 해석한다."""
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    _required_keys(
        data,
        {
            "weights",
            "weights_sha256",
            "model_kind",
            "device",
            "imgsz",
            "conf",
            "nms_iou",
        },
        ("mapping", "class_conf"),
    )
    if not _name(data["weights"]) or Path(data["weights"]).suffix != ".pt":
        raise ValueError("weights must be a .pt file path")
    digest = data["weights_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("weights_sha256 must contain 64 hexadecimal characters")
    kind = data["model_kind"]
    if kind not in ("coco", "finetuned"):
        raise ValueError("model_kind must be coco or finetuned")
    available_devices = ("cpu", "mps", "cuda:0")
    if data["device"] not in available_devices or (
        device is not None and device not in available_devices
    ):
        raise ValueError("device must be cpu, mps or cuda:0")
    if type(data["imgsz"]) is not int or data["imgsz"] <= 0:
        raise ValueError("imgsz must be a positive integer")
    for key in ("conf", "nms_iou"):
        if type(data[key]) not in (int, float) or not 0 <= data[key] <= 1:
            raise ValueError(f"{key} must be within [0, 1]")
    mapping = _read_mapping(data["mapping"], kind) if "mapping" in data else None
    if kind == "finetuned" and mapping is None:
        raise ValueError("finetuned requires an approved mapping")
    class_conf = data.get("class_conf", {})
    if not isinstance(class_conf, dict):
        raise TypeError("class_conf must be a table")
    for name, value in class_conf.items():
        if mapping is None or name not in mapping.project_names:
            raise ValueError(f"unknown project class in class_conf: {name}")
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError(f"class_conf.{name} must be within [0, 1]")
    return DetectionConfig(
        (path.parent / data["weights"]).resolve(),
        digest.lower(),
        kind,
        data["device"] if device is None else device,
        data["imgsz"],
        float(data["conf"]),
        float(data["nms_iou"]),
        mapping,
        {name: float(value) for name, value in class_conf.items()},
    )
