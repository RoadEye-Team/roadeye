"""생성된 파일을 원본 JSON과 독립적으로 역변환 비교합니다. 모델 학습은 하지 않습니다."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from archive_io import open_zip
from PIL import Image
from release_sources import resolve_sources


def run(args):
    root = args.dataset
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    classes = json.loads((root / "classes.json").read_text())
    mapping = classes["observed_source_mapping"]
    counts = defaultdict(Counter)
    images = Counter()
    scene_splits = defaultdict(set)
    video_splits = defaultdict(set)
    hash_splits = defaultdict(set)
    support = defaultdict(lambda: defaultdict(set))
    box_count = 0
    max_error = 0.0
    expected_images = set()
    expected_labels = set()
    source_paths = resolve_sources(
        args, {r["source_category"] for r in rows}, images=False
    )
    with ExitStack() as stack:
        sources = {
            name: stack.enter_context(open_zip(path))
            for name, path in source_paths.items()
        }
        for r in rows:
            image_path = root / r["exported_image"]
            label_path = root / r["exported_label"]
            expected_images.add(image_path)
            expected_labels.add(label_path)
            with Image.open(image_path) as im:
                im.load()
                w, h = im.size
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest != r["sha256"]:
                raise AssertionError("Image bytes differ from source audit")
            text = label_path.read_text()
            doc = json.loads(sources[r["source_category"]].read(r["label_entry"]))
            if (
                hashlib.sha256(label_path.read_bytes()).hexdigest()
                != r["exported_label_sha256"]
            ):
                raise AssertionError("Label checksum differs")
            expected = []
            for obj in doc["objects"]:
                if obj["category"] in mapping:
                    item = (mapping[obj["category"]], *obj["bbox"])
                    if item not in expected:
                        expected.append(item)
            lines = text.splitlines()
            if len(expected) != len(lines):
                raise AssertionError("Target box count differs")
            for line, truth in zip(lines, expected):
                tokens = line.split()
                if len(tokens) != 5:
                    raise AssertionError("Not five YOLO fields")
                cls = int(tokens[0])
                cx, cy, bw, bh = map(float, tokens[1:])
                if (
                    cls != truth[0]
                    or min(bw, bh) <= 0
                    or min(cx, cy, bw, bh) < 0
                    or max(cx, cy, bw, bh) > 1
                ):
                    raise AssertionError("Invalid class or normalized coordinates")
                recovered = ((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h)
                err = max(abs(a - b) for a, b in zip(recovered, truth[1:]))
                max_error = max(max_error, err)
                if err > 1e-5:
                    raise AssertionError("Inverse coordinate mismatch")
                counts[r["split"]][str(cls)] += 1
                support[r["split"]][str(cls)].add(r["scene_group"])
                box_count += 1
            images[r["split"]] += 1
            scene_splits[r["scene_group"]].add(r["split"])
            video_splits[r["source_video_id"]].add(r["split"])
            hash_splits[digest].add(r["split"])
    if set((root / "images").glob("*/*.png")) != expected_images:
        raise AssertionError("Unexpected/missing image file")
    if set((root / "labels").glob("*/*.txt")) != expected_labels:
        raise AssertionError("Unexpected/missing label file")
    if len(hash_splits) != len(rows):
        raise AssertionError("Repeated identical image")
    if any(
        len(s) != 1
        for d in (scene_splits, video_splits, hash_splits)
        for s in d.values()
    ):
        raise AssertionError("Split leakage")
    result = {
        "images_verified": len(rows),
        "boxes_verified": box_count,
        "max_inverse_coordinate_error_pixels": max_error,
        "image_counts": dict(images),
        "class_box_counts": {s: dict(c) for s, c in counts.items()},
        "class_scene_support": {
            s: {c: len(g) for c, g in cs.items()} for s, cs in support.items()
        },
        "overlapping_scene_groups": 0,
        "overlapping_video_ids": 0,
        "overlapping_exact_image_hashes": 0,
        "all_pngs_match_source_hash": True,
        "all_yolo_labels_match_source_geometry": True,
        "ultralytics_loader_executed": False,
        "model_trained": False,
        "limitation": "No claim that all visually similar scenes were found or that every original semantic label is correct.",
    }
    (root / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--source-map", type=Path)
    for name in ("crosswalk-labels", "pilot-labels"):
        p.add_argument("--" + name, type=Path)
    run(p.parse_args())
