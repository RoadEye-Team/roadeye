"""AI Hub 597 실물 데이터 검수와 재현 가능한 96장 YOLO 점검 묶음 생성.

원본은 읽기 전용으로 열고, 출력 폴더가 이미 존재하면 중단합니다.
의존성: Python 3.10 이상, Pillow. 모델 학습은 수행하지 않습니다.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath

from archive_io import open_zip
from PIL import Image


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read_jsons(archive):
    result = {}
    for name in archive.namelist():
        if name.endswith(".json"):
            if name in result:
                raise ValueError(f"Duplicate ZIP entry: {name}")
            result[name] = json.loads(archive.read(name))
    return result


def convert_box(box, width, height):
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("bbox must have four xywh values")
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in box
    ):
        raise ValueError("bbox must contain finite numeric values")
    x, y, w, h = box
    if width <= 0 or height <= 0 or w <= 0 or h <= 0:
        raise ValueError("Non-positive image or box dimensions")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError("bbox outside image: no automatic clipping")
    return ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"Cannot write empty manifest: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    groups = json.loads(Path(args.groups).read_text(encoding="utf-8"))
    config = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    mapping = config["observed_source_mapping"]
    by_video = {}
    for group in groups["groups"]:
        if group["split"] not in ("train", "val"):
            raise ValueError("This starter accepts only train/val, never final test")
        if group["representative"] not in group["members"]:
            raise ValueError("Representative missing from its group")
        for video in group["members"]:
            if video in by_video:
                raise ValueError(f"Video assigned twice: {video}")
            by_video[video] = group
    for video in by_video:
        if not all(c.isalnum() or c in "_-" for c in video):
            raise ValueError("Unsafe video ID")
    source_paths = {
        name: Path(getattr(args, name)).resolve()
        for name in ("images", "image_labels", "videos", "video_labels")
    }
    source_records = {
        name: {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for name, p in source_paths.items()
    }
    before_stats = {
        name: (p.stat().st_size, p.stat().st_mtime_ns)
        for name, p in source_paths.items()
    }
    print("Source SHA-256 recorded", flush=True)
    with open_zip(source_paths["image_labels"]) as archive:
        labels = read_jsons(archive)
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Image-label CRC failed: {bad}")
    with open_zip(source_paths["video_labels"]) as archive:
        video_jsons = read_jsons(archive)
        if archive.testzip():
            raise ValueError("Video-label CRC failed")
    metadata = {}
    for name, document in video_jsons.items():
        video = document["video"]["video_name"]
        if video in metadata:
            raise ValueError(f"Duplicate video metadata: {video}")
        metadata[video] = document["video"]
    with open_zip(source_paths["videos"]) as archive:
        video_entries = [n for n in archive.namelist() if n.lower().endswith(".mp4")]
        if archive.testzip():
            raise ValueError("Video CRC failed")
    video_ids = {PurePosixPath(n).stem for n in video_entries}
    label_video_ids = {d["video_file_name"] for d in labels.values()}
    if (
        set(metadata) != video_ids
        or label_video_ids != video_ids
        or set(by_video) != video_ids
    ):
        raise ValueError("Video files, metadata, labels and scene groups differ")
    categorized = collections.defaultdict(list)
    for name, document in labels.items():
        categorized[document["video_file_name"]].append((name, document))
    selected_names = set()
    for group in groups["groups"]:
        documents = sorted(
            categorized[group["representative"]],
            key=lambda item: item[1]["sequence_frame_number"],
        )
        count = min(groups["sample_per_representative"], len(documents))
        if count < 2:
            raise ValueError("Not enough representative images")
        for i in range(count):
            selected_names.add(
                documents[round(i * (len(documents) - 1) / (count - 1))][0]
            )
    rows, errors = [], []
    categories, image_sizes = collections.Counter(), collections.Counter()
    hashes = collections.defaultdict(list)
    frame_ids = set()
    output.mkdir(parents=True)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (output / "sample_96" / kind / split).mkdir(parents=True)
    with open_zip(source_paths["images"]) as archive:
        entries = [n for n in archive.namelist() if n.lower().endswith(".png")]
        if len(entries) != len(set(entries)):
            raise ValueError("Duplicate image ZIP names")
        expected = {str(PurePosixPath(name).with_suffix(".png")) for name in labels}
        if expected != set(entries):
            raise ValueError(
                f"Image/label mismatch: missing={len(expected - set(entries))}, extra={len(set(entries) - expected)}"
            )
        for index, (name, document) in enumerate(sorted(labels.items()), start=1):
            image_name = str(PurePosixPath(name).with_suffix(".png"))
            data = archive.read(image_name)  # ZIP CRC is checked here.
            digest = hashlib.sha256(data).hexdigest()
            hashes[digest].append(image_name)
            with Image.open(io.BytesIO(data)) as image:
                size = image.size
                image.verify()  # PNG chunk integrity.
            with Image.open(io.BytesIO(data)) as image:
                image.load()  # Decode all pixels, not just the header.
            video = document["video_file_name"]
            sequence = document["sequence_frame_number"]
            identifier = (video, sequence)
            if identifier in frame_ids:
                errors.append({"file": name, "reason": "duplicate video/sequence ID"})
            frame_ids.add(identifier)
            if (
                PurePosixPath(image_name).name != document["file_name"]
                or PurePosixPath(image_name).parent.name != video
            ):
                errors.append({"file": name, "reason": "filename/video mismatch"})
            if size != (document["width"], document["height"]):
                errors.append(
                    {"file": name, "reason": "image dimensions differ from JSON"}
                )
            image_sizes[f"{size[0]}x{size[1]}"] += 1
            local_categories = collections.Counter()
            yolo = []
            for obj_index, obj in enumerate(document["objects"]):
                category = obj["category"]
                categories[category] += 1
                local_categories[category] += 1
                try:
                    if category not in mapping:
                        raise ValueError(f"Unknown category: {category}")
                    coords = convert_box(obj["bbox"], *size)
                    yolo.append(
                        str(mapping[category])
                        + " "
                        + " ".join(f"{v:.10f}" for v in coords)
                    )
                except ValueError as error:
                    errors.append(
                        {"file": name, "object_index": obj_index, "reason": str(error)}
                    )
            group = by_video[video]
            uid = "aihub597__" + video + "__" + PurePosixPath(image_name).stem
            if any(
                c
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                for c in uid
            ):
                raise ValueError("Unsafe sample ID")
            selected = name in selected_names
            row = {
                "image_id": uid,
                "dataset_id": 597,
                "source_video_id": video,
                "scene_group": group["group_id"],
                "development_group_split": group["split"],
                "source_official_split": "Training",
                "sample_selected": int(selected),
                "image_archive_member": image_name,
                "label_archive_member": name,
                "annotation_sequence_number": sequence,
                "original_video_frame_index": "",
                "timestamp_seconds": "",
                "width": size[0],
                "height": size[1],
                "source_filming_way": metadata[video]["filming_way"],
                "source_video_point_of_view": metadata[video]["video_point_of_view"],
                "vehicle_boxes": local_categories["vehicle"],
                "pedestrian_boxes": local_categories["pedestrian"],
                "sha256": digest,
            }
            rows.append(row)
            if selected and not errors:
                (
                    output / "sample_96" / "images" / group["split"] / (uid + ".png")
                ).write_bytes(data)
                (
                    output / "sample_96" / "labels" / group["split"] / (uid + ".txt")
                ).write_text("\n".join(yolo) + ("\n" if yolo else ""), encoding="utf-8")
            if index % 100 == 0:
                print(f"Audited {index}/{len(labels)} images", flush=True)
    if errors:
        (output / "errors.json").write_text(
            json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise ValueError(
            f"{len(errors)} problems found; partial output must not be used"
        )
    sample_rows = [r for r in rows if r["sample_selected"]]
    train_groups = {
        r["scene_group"] for r in sample_rows if r["development_group_split"] == "train"
    }
    val_groups = {
        r["scene_group"] for r in sample_rows if r["development_group_split"] == "val"
    }
    if train_groups & val_groups:
        raise ValueError("Scene group leakage")
    split_hashes = {
        split: {
            r["sha256"] for r in sample_rows if r["development_group_split"] == split
        }
        for split in ("train", "val")
    }
    if split_hashes["train"] & split_hashes["val"]:
        raise ValueError("Exact image duplicate across splits")
    video_rows = []
    for video in sorted(video_ids):
        matching = [r for r in rows if r["source_video_id"] == video]
        sequences = {r["annotation_sequence_number"] for r in matching}
        video_rows.append(
            {
                "source_video_id": video,
                "scene_group": by_video[video]["group_id"],
                "development_group_split": by_video[video]["split"],
                "is_representative": int(video == by_video[video]["representative"]),
                "images": len(matching),
                "vehicle_boxes": sum(r["vehicle_boxes"] for r in matching),
                "pedestrian_boxes": sum(r["pedestrian_boxes"] for r in matching),
                "source_filming_way": metadata[video]["filming_way"],
                "source_video_point_of_view": metadata[video]["video_point_of_view"],
                "sequence_min": min(sequences),
                "sequence_max": max(sequences),
                "sequence_missing_within_range": len(
                    set(range(min(sequences), max(sequences) + 1)) - sequences
                ),
            }
        )
    summary = {
        "version": "starter-v0.1",
        "status": "data_preparation_checks_passed",
        "source_images": len(rows),
        "source_image_jsons": len(labels),
        "source_videos": len(video_entries),
        "source_video_jsons": len(video_jsons),
        "source_boxes": dict(categories),
        "source_image_sizes": dict(image_sizes),
        "source_validation_errors": errors,
        "all_image_zip_crc_png_integrity_and_decode_checked": True,
        "video_zip_crc_checked": True,
        "video_decoding_and_timestamp_alignment_verified": False,
        "visually_grouped_scene_count": len(groups["groups"]),
        "scene_grouping_method": groups["review_method"],
        "exact_duplicate_image_groups": [v for v in hashes.values() if len(v) > 1],
        "sample_images": len(sample_rows),
        "sample_splits": dict(
            collections.Counter(r["development_group_split"] for r in sample_rows)
        ),
        "sample_boxes_by_split": {
            split: {
                name: sum(
                    r[name + "_boxes"]
                    for r in sample_rows
                    if r["development_group_split"] == split
                )
                for name in ("vehicle", "pedestrian")
            }
            for split in ("train", "val")
        },
        "sample_scene_group_overlap": sorted(train_groups & val_groups),
        "sample_exact_image_hash_overlap": sorted(
            split_hashes["train"] & split_hashes["val"]
        ),
        "reserved_classes_without_examples": ["motorcycle", "bicycle"],
        "training_executed": False,
        "final_test_set_created": False,
        "source_archives": source_records,
        "notes": [
            "The 96-image split is for pipeline checks, not a reliable benchmark.",
            "Groups are manually reviewed suspected common-scene variants; do not split their members.",
            "Annotation sequence numbers are not assumed to be original MP4 frame indices.",
            "All received files are in official Training; other official splits were not inspected.",
        ],
    }
    for name, path in source_paths.items():
        if (path.stat().st_size, path.stat().st_mtime_ns) != before_stats[name]:
            raise ValueError(f"Source archive changed during reading: {path}")
    summary["source_stat_unchanged_during_run"] = True
    save_csv(output / "image_manifest.csv", rows)
    save_csv(output / "sample_manifest.csv", sample_rows)
    save_csv(output / "video_manifest.csv", video_rows)
    (output / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "class_mapping.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "scene_groups.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    yaml_lines = [
        "# Development smoke check only; no final test split.",
        "path: " + json.dumps(str(output / "sample_96"), ensure_ascii=False),
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    yaml_lines.extend(
        "  " + key + ": " + value for key, value in config["names"].items()
    )
    (output / "sample_96" / "data.yaml").write_text(
        "\n".join(yaml_lines) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("source_archives", "exact_duplicate_image_groups")
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "images",
        "image-labels",
        "videos",
        "video-labels",
        "groups",
        "classes",
        "output",
    ):
        parser.add_argument("--" + name, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
