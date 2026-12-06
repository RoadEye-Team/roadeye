"""Build reviewed sidecar targets and report label conversion risks without rewriting TARs."""

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from scripts.prepare_lane_colab import (
    COL,
    LANE_IDS,
    ROW,
    InvalidSample,
    intersections,
    lane_parts,
    lane_targets_v1,
    stable_key,
)

SLOTS = ("outer_left", "ego_left", "ego_right", "outer_right")
COLORS = ("#38aeff", "#36f074", "#ffdb36", "#ff69c3")
LaneSource = Path | ZipFile


def open_source(path: Path):
    """Read an extracted dataset folder or its original ZIP."""
    return nullcontext(path) if path.is_dir() else ZipFile(path)


def manifest_paths(source: LaneSource) -> list[str]:
    if isinstance(source, Path):
        return sorted(
            p.relative_to(source).as_posix()
            for split in ("training", "validation")
            for p in (source / split).glob("*/manifest.jsonl")
        )
    return sorted(p for p in source.namelist() if p.endswith("/manifest.jsonl"))


def open_member(source: LaneSource, name: str):
    return (source / name).open("rb") if isinstance(source, Path) else source.open(name)


def read_member(source: LaneSource, name: str) -> bytes:
    with open_member(source, name) as stream:
        return stream.read()


def matched_entries(source: LaneSource) -> dict[str, list[dict]]:
    result = {}
    for path in manifest_paths(source):
        pack = str(Path(path).parent)
        with open_member(source, path) as stream:
            entries = [json.loads(line) for line in stream]
        result[pack] = [
            row for row in entries
            if isinstance(row.get("image"), dict)
            and row.get("label") and not row.get("review_reason")
        ]
    return result


def read_label(source: LaneSource, pack: str, entry: dict) -> tuple[dict, dict]:
    raw = read_member(source, f"{pack}/{entry['label']['path']}")
    if hashlib.sha256(raw).hexdigest() != entry["label"]["sha256"]:
        raise ValueError(f"Original label SHA-256 mismatch: {entry['label']['path']}")
    data = json.loads(raw)
    filename = Path(entry["image"]["path"]).name
    images = [image for image in data["images"] if image["filename"] == filename]
    if len(images) != 1:
        raise ValueError(f"Image metadata is not unique: {filename}")
    image = images[0]
    if (image["width"], image["height"]) != (entry["width"], entry["height"]):
        raise ValueError(f"Label dimensions differ from the manifest: {filename}")
    return data, image


def raw_lanes(data: dict, image: dict) -> dict[str, list[np.ndarray]]:
    categories = {
        str(cat["id"]) for cat in data["categories"]
        if str(cat["id"]) in {str(value) for value in LANE_IDS}
        and cat.get("supercategory") == "roadlane"
    }
    return {
        str(a["id"]): segments
        for a in data["annotations"]
        if str(a.get("image_id")) == str(image["id"])
        and str(a.get("category_id")) in categories
        and (segments := lane_parts(a))
    }


def make_sidecar(annotations: dict, review: dict, width: int, height: int) -> dict:
    """Build location and presence arrays, with -1 reserved for unknown presence."""
    ids = review["slots"]
    if len(ids) != len(SLOTS) or len(set(filter(None, ids))) != sum(bool(i) for i in ids):
        raise ValueError("Expected four slots with unique annotation IDs.")
    absent = set(review.get("confirmed_absent_slots", []))
    if absent - set(SLOTS) or any(name in absent and i for name, i in zip(SLOTS, ids)):
        raise ValueError("Confirmed absence cannot overlap a reviewed boundary.")
    lanes = [annotations[i] if i is not None else [] for i in ids]
    target = {
        "annotation_ids": ids,
        "confirmed_absent_slots": sorted(absent),
        "lanes": [[part.round(2).tolist() for part in lane] for lane in lanes],
        "note": review["note"],
    }
    for name, values, axis, bins, span in (
        ("row", ROW, 1, 200, height - 1),
        ("col", COL, 0, 100, width - 1),
    ):
        points = np.stack(
            [intersections(lane, values * span, axis, (width, height)) for lane in lanes],
            axis=1,
        )
        seen = points >= 0
        location = np.clip(
            np.rint(points / ((width, height)[1 - axis] - 1) * (bins - 1)), 0, bins - 1
        )
        presence = np.where(seen, 1, -1)
        for slot in absent:
            presence[:, SLOTS.index(slot)] = 0
        target[name] = np.where(seen, location, -1).astype(int).tolist()
        target[f"{name}_presence"] = presence.tolist()
    return target


def preview(image: Image.Image, prefix: str, note: str, previous: list, pilot: list) -> Image.Image:
    width, height = image.size
    panel = image.resize((480, 300))
    canvas = Image.new("RGB", (960, 353), "#16202b")
    draw = ImageDraw.Draw(canvas)
    for index, (title, lanes) in enumerate((("Current TAR label", previous), ("Reviewed pilot", pilot))):
        overlay = panel.copy()
        lines = ImageDraw.Draw(overlay)
        for color, segments in zip(COLORS, lanes, strict=True):
            for segment in segments:
                xy = [(x * 480 / width, y * 300 / height) for x, y in segment]
                lines.line(xy, fill=color, width=3)
        canvas.paste(overlay, (480 * index, 29))
        draw.text((480 * index + 12, 8), f"{prefix} | {title}", fill="white")
    draw.text((12, 334), note, fill="#e6ebf2")
    return canvas


def stratified_sample(entries: list[dict], size: int) -> list[dict]:
    groups = defaultdict(list)
    for entry in entries:
        path = Path(entry["image"]["path"])
        condition = path.stem.split("_")
        groups[(path.parent.parent.name, condition[1])].append(entry)
    groups = [
        sorted(rows, key=lambda row: stable_key(row["image"]["sha256"]))
        for _, rows in sorted(groups.items(), key=lambda item: stable_key("/".join(item[0])))
    ]
    selected = []
    while len(selected) < size and groups:
        selected.extend(bucket.pop(0) for bucket in groups[:size - len(selected)])
        groups = [bucket for bucket in groups if bucket]
    return selected


def audit_sample(archive: LaneSource, entries: dict, exclude: set, size: int) -> tuple[dict, list]:
    report, queue = {}, []
    for pack, options in entries.items():
        count = Counter()
        for entry in stratified_sample(
            [row for row in options if row["image"]["sha256"] not in exclude], size
        ):
            count["reviewed_by_script"] += 1
            flags = []
            data, image = read_label(archive, pack, entry)
            width, height = image["width"], image["height"]
            originals = raw_lanes(data, image)
            all_rows = [
                intersections(parts, ROW * (height - 1), 1, (width, height))
                for parts in originals.values()
            ]
            observable = sum(np.count_nonzero(a >= 0) >= 6 for a in all_rows)
            try:
                current, _, slots = lane_targets_v1(data, image, width, height)
            except InvalidSample as error:
                flags.append(f"v1_rejected:{error}")
            else:
                if bool(slots[1]) != bool(slots[2]):
                    flags.append("only_one_ego_slot")
                if observable > sum(bool(slot) for slot in slots):
                    flags.append("more_visible_source_lines_than_retained_slots")
                row = np.asarray(current)
                for left, right in ((0, 1), (2, 3)):
                    common = (row[:, left] >= 0) & (row[:, right] >= 0) & (ROW >= 0.72)
                    if common.sum() >= 8 and np.median(row[common, right] - row[common, left]) <= 8:
                        flags.append("close_adjacent_slots_flag")
                        break
            count.update(flags)
            queue.append({
                "id": entry["image"]["sha256"],
                "source": f"{pack}/{entry['image']['path']}",
                "label": f"{pack}/{entry['label']['path']}",
                "flags": flags,
            })
        report[pack] = dict(count)
    return report, queue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", "--source-zip", type=Path, default=Path("../train-assets"),
        help="Extracted dataset folder or ZIP, relative to the working directory.",
    )
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-per-pack", type=int, default=32)
    args = parser.parse_args()

    review = json.loads(args.review.read_text())
    args.output.mkdir(exist_ok=True, parents=True)
    pictures, records, comparison = [], [], []
    with open_source(args.source) as archive:
        entries = matched_entries(archive)
        for prefix, decision in review.items():
            matches = [
                (pack, entry) for pack, rows in entries.items() if pack.startswith("validation/")
                for entry in rows if entry["image"]["sha256"].startswith(prefix)
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one validation frame for {prefix}, found {len(matches)}")
            pack, entry = matches[0]
            data, image = read_label(archive, pack, entry)
            width, height = image["width"], image["height"]
            _, _, before = lane_targets_v1(data, image, width, height)
            target = make_sidecar(raw_lanes(data, image), decision, width, height)
            identifier = entry["image"]["sha256"]
            target.update(id=identifier, source=f"{pack}/{entry['image']['path']}")
            records.append(target)
            raw = read_member(archive, target["source"])
            if hashlib.sha256(raw).hexdigest() != identifier:
                raise ValueError(f"Original image SHA-256 mismatch: {prefix}")
            with Image.open(io.BytesIO(raw)) as frame:
                pictures.append(preview(frame.convert("RGB"), prefix, decision["note"], before, target["lanes"]))
            comparison.append({
                "frame": prefix,
                "old_slots": [name for name, lane in zip(SLOTS, before) if lane],
                "pilot_slots": [name for name, lane in zip(SLOTS, target["lanes"]) if lane],
                "pilot_row_positive": np.count_nonzero(np.asarray(target["row_presence"]) == 1, axis=0).tolist(),
            })
        flags, queue = audit_sample(
            archive, entries, {row["id"] for row in records}, args.sample_per_pack
        )

    with (args.output / "reviewed-labels-v2.jsonl").open("w") as file:
        for record in records:
            file.write(json.dumps(record, separators=(",", ":")) + "\n")
    (args.output / "audit-results.json").write_text(
        json.dumps({"reviewed_frames": comparison, "screening_flags": flags}, indent=2) + "\n"
    )
    priority = {"only_one_ego_slot", "close_adjacent_slots_flag"}
    queue.sort(key=lambda row: (
        -len(priority.intersection(row["flags"])),
        -len(row["flags"]),
        row["source"],
    ))
    with (args.output / "review-queue.jsonl").open("w") as file:
        for row in queue:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    combined = Image.new("RGB", (pictures[0].width, sum(image.height for image in pictures)))
    for index, image in enumerate(pictures):
        combined.paste(image, (0, index * image.height))
    combined.save(args.output / "v1-v2.png")
    print(f"Generated {len(records)} reviewed sidecar records and screened "
          f"{sum(c['reviewed_by_script'] for c in flags.values())} more frames in {args.output}")


if __name__ == "__main__":
    main()
