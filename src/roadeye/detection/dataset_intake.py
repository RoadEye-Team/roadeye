"""고정 v1.1 전달본과 생성한 YOLO 데이터의 무결성을 확인한다."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils import YAML

RELEASE_VERSION = "aihub597-road-objects-v1.1"
SPEC_SHA256 = "8f24ac6c117fc8df93829e54ed5ff5c5235314086e7618398f99cb1f314b23db"
MANIFEST_SHA256 = "6763cea94e2e0428131268292c0f08692953f28eebc4f52da5be022babbdf502"
RELEASE = "release_v1_1"
SPLITS = ("train", "val", "test")
YoloBox = tuple[str, float, float, float, float]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def read_release(archive: Path) -> tuple[dict, list[dict[str, str]], dict, dict]:
    """패키지와 선택 목록, 그룹, 클래스의 고정 해시를 검증한다."""
    with ZipFile(archive) as bundle:
        checksums = json.loads(bundle.read("PACKAGE_SHA256.json"))
        names = [entry.filename for entry in bundle.infolist() if not entry.is_dir()]
        if len(checksums) != 82 or sorted(names) != sorted(
            [*checksums, "PACKAGE_SHA256.json"]
        ):
            raise ValueError("unexpected handoff package file list")
        for name, digest in checksums.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != digest:
                raise ValueError(f"handoff package checksum mismatch: {name}")

        raw_spec = bundle.read(f"{RELEASE}/manifests/release_spec.json")
        spec = json.loads(raw_spec)
        if (
            hashlib.sha256(raw_spec).hexdigest() != SPEC_SHA256
            or spec["release"] != RELEASE_VERSION
        ):
            raise ValueError("unexpected v1.1 release specification")
        parts = {}
        for key, name in {
            "selection": "manifests/selection.csv",
            "groups": "scene_groups.json",
            "classes": "classes.json",
        }.items():
            data = bundle.read(f"{RELEASE}/{name}")
            if hashlib.sha256(data).hexdigest() != spec[f"{key}_sha256"]:
                raise ValueError(f"release specification checksum mismatch: {name}")
            parts[key] = data

        reference = json.loads(bundle.read(f"{RELEASE}/validation.json"))
    return spec, csv_rows(parts["selection"]), json.loads(parts["classes"]), reference


def dataset_yaml(root: Path, class_names: dict[str, str]) -> dict:
    """클래스와 분리를 확인하고 실행 환경의 절대 루트를 사용한다."""
    config = YAML.load(root / "data.yaml")
    expected_splits = {split: f"images/{split}" for split in SPLITS}
    parsed_names = config.get("names")
    if (
        not isinstance(parsed_names, dict)
        or {str(key): value for key, value in parsed_names.items()} != class_names
        or any(config.get(key) != value for key, value in expected_splits.items())
    ):
        raise ValueError("data.yaml split paths or class order differ from v1.1")
    return {
        "path": str(root.resolve()),
        **expected_splits,
        "names": {int(key): value for key, value in class_names.items()},
    }


def verified_manifest(
    root: Path, report: dict, project_names: list[str]
) -> tuple[dict, list[dict[str, str]]]:
    """인수 보고서·실행 경로·클래스·고정 manifest가 일치하는지 확인한다."""
    manifest = (root / "manifest.csv").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("manifest differs from the fixed v1.1 export")
    names = {str(i): name for i, name in enumerate(project_names)}
    data = dataset_yaml(root, names)
    rows = csv_rows(manifest)
    if (
        report["release"] != RELEASE_VERSION
        or report["errors"] != []
        or report["manifest_sha256"] != MANIFEST_SHA256
        or report["image_counts"] != Counter(row["split"] for row in rows)
        or report["dataset_yaml"] != {**data, "names": names}
    ):
        raise ValueError("intake report and dataset inputs do not match")
    return data, rows


def label_boxes(path: Path, classes: dict[str, str]) -> list[YoloBox]:
    """YOLO 라벨을 읽고 유한 좌표와 정규화된 박스 범위를 검증한다."""
    return _parse_boxes(path.name, path.read_bytes(), classes)


def _parse_boxes(name: str, content: bytes, classes: dict[str, str]) -> list[YoloBox]:
    boxes = []
    for number, line in enumerate(content.decode("utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) != 5 or fields[0] not in classes:
            raise ValueError(f"{name}:{number}: invalid YOLO class or row format")
        try:
            cx, cy, width, height = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(f"{name}:{number}: invalid YOLO coordinate") from error
        # 전달본은 반올림한 소수로 표현되므로 경계에 작은 허용 오차를 둔다.
        if (
            not all(math.isfinite(value) for value in (cx, cy, width, height))
            or not (0 < width <= 1 and 0 < height <= 1)
            or min(cx - width / 2, cy - height / 2) < -1e-9
            or max(cx + width / 2, cy + height / 2) > 1 + 1e-9
        ):
            raise ValueError(f"{name}:{number}: invalid normalized YOLO box")
        boxes.append((fields[0], cx, cy, width, height))
    if not boxes:
        raise ValueError(f"{name}: missing target boxes")
    return boxes


def read_sample(
    root: Path, row: dict[str, str], classes: dict[str, str]
) -> tuple[NDArray[np.uint8], list[YoloBox]]:
    """선택 항목의 이미지·라벨 경로, 해시, 크기와 라벨 형식을 확인한다."""
    sample_id, split = row["sample_id"], row["split"]
    image_name = f"images/{split}/{sample_id}.png"
    label_name = f"labels/{split}/{sample_id}.txt"
    if (row["exported_image"], row["exported_label"]) != (image_name, label_name):
        raise ValueError(
            "manifest image or label path differs from sample ID and split"
        )
    image, label = root / image_name, root / label_name
    png = image.read_bytes()
    if hashlib.sha256(png).hexdigest() != row["sha256"]:
        raise ValueError("PNG checksum differs from fixed selection")
    frame = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (int(row["height"]), int(row["width"])):
        raise ValueError("PNG could not be loaded at its manifest dimensions")
    content = label.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["exported_label_sha256"]:
        raise ValueError("YOLO TXT checksum differs from manifest")
    boxes = _parse_boxes(label.name, content, classes)
    if len(boxes) != int(row["exported_boxes"]):
        raise ValueError("YOLO box count differs from manifest")
    return frame, boxes


def check_sample(
    root: Path, row: dict[str, str], classes: dict[str, str]
) -> list[YoloBox]:
    _, boxes = read_sample(root, row, classes)
    return boxes


def intake(root: Path, archive: Path) -> dict:
    """검사 결과와 sample_id별 오류를 반환한다. 입력 파일은 수정하지 않는다."""
    spec, selection, classes, reference = read_release(archive)
    names = classes["names"]
    config = dataset_yaml(root, names)
    for filename, checksum in {
        "release_spec.json": SPEC_SHA256,
        "scene_groups.json": spec["groups_sha256"],
        "classes.json": spec["classes_sha256"],
    }.items():
        if sha256(root / filename) != checksum:
            raise ValueError(
                f"generated dataset metadata checksum mismatch: {filename}"
            )

    manifest = (root / "manifest.csv").read_bytes()
    manifest_checksum = hashlib.sha256(manifest).hexdigest()
    rows = csv_rows(manifest)
    selected = {row["sample_id"]: row for row in selection}
    if len(rows) != spec["frames"] or Counter(
        row["sample_id"] for row in rows
    ) != Counter(selected.keys()):
        raise ValueError("missing or duplicate sample IDs in manifest")

    errors = []
    files = set()
    image_counts = Counter()
    box_counts = {split: Counter() for split in SPLITS}
    split_membership = defaultdict(set)
    video_ids = defaultdict(set)
    scene_ids = defaultdict(set)
    for row in rows:
        sample_id = row["sample_id"]
        try:
            fixed = selected[sample_id]
            if any(row.get(key) != value for key, value in fixed.items()):
                raise ValueError("manifest fields differ from the fixed selection")
            split = row["split"]
            for key in ("scene_group", "source_video_id", "sha256"):
                split_membership[key, row[key]].add(split)
            video_ids[split].add(row["source_video_id"])
            scene_ids[split].add(row["scene_group"])
            files.update((row["exported_image"], row["exported_label"]))
            boxes = check_sample(root, row, names)
            image_counts[split] += 1
            box_counts[split].update(box[0] for box in boxes)
        except (OSError, ValueError, KeyError, cv2.error) as error:
            errors.append({"sample_id": sample_id, "error": str(error)})

    found = {
        path.relative_to(root).as_posix()
        for directory, formats in (("images", IMG_FORMATS), ("labels", {"txt"}))
        for path in (root / directory).rglob("*")
        if path.is_file() and path.suffix[1:].lower() in formats
    }
    if files != found:
        errors.append(
            {
                "missing_files": sorted(files - found),
                "extra_files": sorted(found - files),
            }
        )
    if manifest_checksum != MANIFEST_SHA256:
        errors.append(
            {"error": "manifest differs from the source-verified v1.1 export"}
        )
    overlaps = Counter(
        key for (key, _), splits in split_membership.items() if len(splits) > 1
    )
    if overlaps:
        errors.append({"split_overlaps": overlaps})
    if (
        image_counts != spec["split_counts"]
        or box_counts != reference["class_box_counts"]
    ):
        errors.append({"error": "image or class totals differ from v1.1 reference"})

    return {
        "release": spec["release"],
        "package_sha256": sha256(archive),
        "manifest_sha256": manifest_checksum,
        "dataset_yaml": config,
        "image_counts": image_counts,
        "class_box_counts": box_counts,
        "scene_counts": {split: len(scene_ids[split]) for split in SPLITS},
        "source_video_ids": {split: sorted(video_ids[split]) for split in SPLITS},
        "split_overlaps": dict.fromkeys(("scene_group", "source_video_id", "sha256"), 0)
        | overlaps,
        "errors": errors,
    }


def draw_train_samples(root: Path, sample_ids: Iterable[str], output: Path) -> None:
    """학습 이미지에서 원본 픽셀 위치에 정답 박스를 그린다."""
    rows = csv_rows((root / "manifest.csv").read_bytes())
    train = {row["sample_id"]: row for row in rows if row["split"] == "train"}
    names = json.loads((root / "classes.json").read_bytes())["names"]
    colors = ((0, 235, 255), (75, 240, 50), (240, 180, 40), (185, 75, 255))
    for sample_id in sample_ids:
        if sample_id not in train:
            raise ValueError(f"{sample_id}: expected a train sample ID")
        row = train[sample_id]
        frame = cv2.imread(str(root / row["exported_image"]), cv2.IMREAD_COLOR)
        height, width = frame.shape[:2]
        for class_id, cx, cy, bw, bh in label_boxes(
            root / row["exported_label"], names
        ):
            x1, x2 = (round((cx + sign * bw / 2) * width) for sign in (-1, 1))
            y1, y2 = (round((cy + sign * bh / 2) * height) for sign in (-1, 1))
            color = colors[int(class_id)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                names[class_id],
                (x1, max(y1 - 3, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        if not cv2.imwrite(str(output / f"{sample_id}.png"), frame):
            raise OSError(f"could not save overlay: {sample_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--handoff-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    try:
        report = intake(args.dataset.resolve(), args.handoff_zip)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        report = {"release": RELEASE_VERSION, "errors": [{"error": str(error)}]}
    path = args.output / "intake.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if report["errors"]:
        parser.exit(1, f"Dataset intake failed. See {path}\n")
    try:
        draw_train_samples(args.dataset, args.sample_id, args.output)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Could not render train overlays: {error}\n")
    print(path)


if __name__ == "__main__":
    main()
