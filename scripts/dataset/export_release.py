"""고정된 선택 목록으로 원본 PNG와 4클래스 YOLO 정답을 재현합니다.

전체 압축 해제 없이 선택된 이미지만 원본 바이트 그대로 저장합니다.
정답/이미지 해시, 장면 분리, 좌표 범위를 확인하고 불일치 시 중단합니다.
"""

import argparse
import csv
import hashlib
import io
import json
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from archive_io import open_zip
from PIL import Image
from prepare_starter import convert_box, save_csv
from release_sources import resolve_sources


def canonical_sha(doc):
    return hashlib.sha256(
        json.dumps(
            doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def validated_boxes(doc, size, classes):
    if (doc["width"], doc["height"]) != tuple(size):
        raise ValueError("JSON and actual PNG dimensions differ")
    mapping = classes["observed_source_mapping"]
    ignore = set(classes["explicitly_ignored_non_target_categories"])
    lines = []
    seen = set()
    duplicates = 0
    for obj in doc["objects"]:
        cat = obj["category"]
        if cat not in mapping and cat not in ignore:
            raise ValueError("Unknown category: " + cat)
        coords = convert_box(
            obj["bbox"], *size
        )  # 비목표 클래스도 좌표 이상이면 보류 정책 유지
        if cat in ignore:
            continue
        key = (mapping[cat], *obj["bbox"])
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        lines.append(str(mapping[cat]) + " " + " ".join(f"{v:.10f}" for v in coords))
    if not lines:
        raise ValueError("Release contains a frame without any target annotation")
    return lines, duplicates


def check_selection(rows, groups):
    by_group = {g["group_id"]: g for g in groups["groups"]}
    seen_ids = set()
    seen_hashes = {}
    seen_videos = {}
    for r in rows:
        if r["split"] not in ("train", "val", "test"):
            raise ValueError("Invalid split")
        if r["sample_id"] in seen_ids:
            raise ValueError("Duplicate sample ID")
        seen_ids.add(r["sample_id"])
        if not all(c.isascii() and (c.isalnum() or c in "_-") for c in r["sample_id"]):
            raise ValueError("Unsafe sample ID")
        group = by_group[r["scene_group"]]
        if (
            group["split"] != r["split"]
            or r["source_video_id"] != group["representative"]
        ):
            raise ValueError(
                "Selection does not follow the locked group/representative"
            )
        if (
            r["source_video_id"] in seen_videos
            and seen_videos[r["source_video_id"]] != r["split"]
        ):
            raise ValueError("Video appears across splits")
        seen_videos[r["source_video_id"]] = r["split"]
        if r["sha256"] in seen_hashes:
            raise ValueError("Identical image bytes repeated in release")
        seen_hashes[r["sha256"]] = r["split"]
    if {r["split"] for r in rows} != {"train", "val", "test"}:
        raise ValueError("Missing split")


def write_yaml(output, names):
    text = "path: " + json.dumps(str(output.resolve()), ensure_ascii=False) + "\n"
    text += "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
    for key, name in sorted(names.items(), key=lambda kv: int(kv[0])):
        text += f"  {key}: {name}\n"
    (output / "data.yaml").write_text(text, encoding="utf-8")


def run(args):
    selection_bytes = args.selection.read_bytes()
    spec = json.loads(args.spec.read_text())
    if hashlib.sha256(selection_bytes).hexdigest() != spec["selection_sha256"]:
        raise ValueError("Selection manifest differs from the frozen release spec")
    if hashlib.sha256(args.groups.read_bytes()).hexdigest() != spec["groups_sha256"]:
        raise ValueError("Group rules differ from the frozen release spec")
    if hashlib.sha256(args.classes.read_bytes()).hexdigest() != spec["classes_sha256"]:
        raise ValueError("Class rules differ from the frozen release spec")
    with args.selection.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = json.loads(args.groups.read_text())
    classes = json.loads(args.classes.read_text())
    check_selection(rows, groups)
    sources = resolve_sources(args, {r["source_category"] for r in rows})
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    required = sum(int(r["size_bytes"]) for r in rows)
    existing_parent = args.output.parent.resolve()
    while not existing_parent.exists():
        existing_parent = existing_parent.parent
    if shutil.disk_usage(existing_parent).free < required + 2 * 1024**3:
        raise OSError("Insufficient free space for selected PNGs plus 2 GiB margin")
    args.output.mkdir(parents=True)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (args.output / kind / split).mkdir(parents=True)
    exported = []
    class_counts = defaultdict(Counter)
    duplicates = 0
    with ExitStack() as stack:
        opened = {
            key: (stack.enter_context(open_zip(i)), stack.enter_context(open_zip(l)))
            for key, (i, l) in sources.items()
        }
        for index, r in enumerate(rows, 1):
            iz, lz = opened[r["source_category"]]
            data = iz.read(r["image_entry"])
            doc = json.loads(lz.read(r["label_entry"]))
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError("PNG checksum differs: " + r["sample_id"])
            if canonical_sha(doc) != r["label_sha256"]:
                raise ValueError("Label content differs: " + r["sample_id"])
            if doc["video_file_name"] != r["source_video_id"] or doc[
                "sequence_frame_number"
            ] != int(r["sequence_frame_number"]):
                raise ValueError("Label ID differs")
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                size = im.size
            lines, dups = validated_boxes(doc, size, classes)
            duplicates += dups
            image_rel = f"images/{r['split']}/{r['sample_id']}.png"
            label_rel = f"labels/{r['split']}/{r['sample_id']}.txt"
            (args.output / image_rel).write_bytes(data)
            label_data = ("\n".join(lines) + "\n").encode()
            (args.output / label_rel).write_bytes(label_data)
            for line in lines:
                class_counts[r["split"]][line.split()[0]] += 1
            exported.append(
                {
                    **r,
                    "exported_image": image_rel,
                    "exported_label": label_rel,
                    "exported_label_sha256": hashlib.sha256(label_data).hexdigest(),
                    "exported_boxes": len(lines),
                    "exact_duplicate_boxes_removed": dups,
                }
            )
            if index % 100 == 0:
                print(f"Exported {index}/{len(rows)}", flush=True)
    write_yaml(args.output, classes["names"])
    save_csv(args.output / "manifest.csv", exported)
    for path, name in [
        (args.spec, "release_spec.json"),
        (args.groups, "scene_groups.json"),
        (args.classes, "classes.json"),
    ]:
        shutil.copyfile(path, args.output / name)
    summary = {
        "release": spec["release"],
        "image_count": len(rows),
        "split_images": dict(Counter(r["split"] for r in rows)),
        "split_groups": {
            s: len({r["scene_group"] for r in rows if r["split"] == s})
            for s in ("train", "val", "test")
        },
        "class_box_counts": {s: dict(c) for s, c in class_counts.items()},
        "exact_duplicate_boxes_removed": duplicates,
        "original_png_bytes": required,
        "images_resized_or_reencoded": False,
        "model_trained": False,
    }
    (args.output / "export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "spec", "groups", "classes", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--source-map", type=Path)
    for name in (
        "crosswalk-images",
        "crosswalk-labels",
        "pilot-images",
        "pilot-labels",
    ):
        p.add_argument("--" + name, type=Path)
    run(p.parse_args())
