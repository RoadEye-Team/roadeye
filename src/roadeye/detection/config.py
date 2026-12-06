"""모델과 프로젝트 클래스 설정. 매핑이 없는 COCO 모델은 로딩만 허용한다."""

import re
import tomllib
from dataclasses import dataclass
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


@dataclass
class InferencePass:
    imgsz: int
    flip_horizontal: bool
    class_conf: dict[str, float]


@dataclass
class MultiPassConfig(DetectionConfig):
    passes: list[InferencePass]

    def validate_passes(self) -> None:
        if (
            self.model_kind != "finetuned"
            or not isinstance(self.passes, list)
            or not self.passes
        ):
            raise ValueError("passes requires a finetuned model and at least one pass")
        seen = set()
        for item in self.passes:
            if not isinstance(item, InferencePass):
                raise TypeError("expected an InferencePass")
            if (
                type(item.imgsz) is not int
                or item.imgsz <= 0
                or type(item.flip_horizontal) is not bool
            ):
                raise ValueError("invalid pass geometry")
            thresholds = item.class_conf
            if (
                not isinstance(thresholds, dict)
                or not thresholds
                or seen.intersection(thresholds)
            ):
                raise ValueError(
                    "each pass must own a non-empty, disjoint set of classes"
                )
            if any(
                type(v) not in (float, int) or not 0 <= v <= 1
                for v in thresholds.values()
            ):
                raise ValueError("pass confidence must be within [0, 1]")
            seen.update(thresholds)
        if self.mapping is None or seen != set(self.mapping.project_names):
            raise ValueError("passes must cover the project classes exactly once")

    @property
    def operating_conf(self) -> dict[int, float]:
        return {
            self.mapping.project_names.index(name): threshold
            for item in self.passes
            for name, threshold in item.class_conf.items()
        }


def _read_passes(raw, config: DetectionConfig) -> MultiPassConfig:
    if not isinstance(raw, list):
        raise TypeError("passes must be a list")
    passes = []
    for table in raw:
        if not isinstance(table, dict):
            raise TypeError("each pass must be a table")
        _required_keys(table, {"class_conf"}, ("imgsz", "flip_horizontal"))
        passes.append(
            InferencePass(
                table.get("imgsz", config.imgsz),
                table.get("flip_horizontal", False),
                table["class_conf"],
            )
        )
    profile = MultiPassConfig(**vars(config), passes=passes)
    profile.validate_passes()
    return profile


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


def load_config(path: Path) -> DetectionConfig:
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
        ("mapping", "passes"),
    )
    if not _name(data["weights"]) or Path(data["weights"]).suffix != ".pt":
        raise ValueError("weights must be a .pt file path")
    digest = data["weights_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("weights_sha256 must contain 64 hexadecimal characters")
    kind = data["model_kind"]
    if kind not in ("coco", "finetuned"):
        raise ValueError("model_kind must be coco or finetuned")
    if data["device"] not in ("cpu", "mps", "cuda:0"):
        raise ValueError("device must be cpu, mps or cuda:0")
    if type(data["imgsz"]) is not int or data["imgsz"] <= 0:
        raise ValueError("imgsz must be a positive integer")
    for key in ("conf", "nms_iou"):
        if type(data[key]) not in (int, float) or not 0 <= data[key] <= 1:
            raise ValueError(f"{key} must be within [0, 1]")
    mapping = _read_mapping(data["mapping"], kind) if "mapping" in data else None
    if kind == "finetuned" and mapping is None:
        raise ValueError("finetuned requires an approved mapping")
    config = DetectionConfig(
        (path.parent / data["weights"]).resolve(),
        digest.lower(),
        kind,
        data["device"],
        data["imgsz"],
        float(data["conf"]),
        float(data["nms_iou"]),
        mapping,
    )
    if "passes" in data:
        return _read_passes(data["passes"], config)
    return config
