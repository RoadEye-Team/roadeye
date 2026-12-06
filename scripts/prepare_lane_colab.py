"""Pack extracted AI Hub lane frames into resumable Colab TAR shards."""

import argparse
import hashlib
import io
import itertools
import json
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

FORMAT_VERSION = 1
LANE_IDS = set(range(370, 376))
ROW = np.linspace(0.42, 1, 72)
COL = np.linspace(0, 1, 81)
SEED = 71258
ManifestEntry = tuple[Path, dict[str, Any]]


class InvalidSample(ValueError):
    pass


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stable_key(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def intersections(
    parts: list[np.ndarray],
    anchors: np.ndarray,
    axis: int,
    bounds: tuple[int, int],
) -> np.ndarray:
    """Interpolate within segments, keeping unobserved anchors and gaps empty."""
    result = np.full(len(anchors), -1.0)
    ambiguous = np.zeros(len(anchors), dtype=bool)
    for part in parts:
        for start, end in itertools.pairwise(part):
            low, high = sorted((start[axis], end[axis]))
            if low == high:
                continue
            indices = np.flatnonzero((anchors >= low) & (anchors <= high))
            other = 1 - axis
            values = start[other] + (anchors[indices] - start[axis]) * (
                (end[other] - start[other]) / (end[axis] - start[axis])
            )
            in_bounds = (values >= 0) & (values < bounds[other])
            indices, values = indices[in_bounds], values[in_bounds]
            previous = result[indices]
            ambiguous[indices] |= (previous >= 0) & (abs(previous - values) > 2)
            result[indices] = values
    result[ambiguous] = -1
    return result


def lane_parts(annotation: dict[str, Any]) -> list[np.ndarray]:
    parts = []
    for points in annotation.get("polyline") or []:
        try:
            arr = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if arr.ndim == 1 and arr.size >= 4 and arr.size % 2 == 0 and np.isfinite(arr).all():
            parts.append(arr.reshape(-1, 2))
    return parts


def lane_targets(
    data: dict[str, Any], image: dict[str, Any], width: int, height: int
) -> tuple[list, list, list]:
    categories = {
        str(c["id"]) for c in data["categories"]
        if str(c["id"]).isdigit() and int(c["id"]) in LANE_IDS
        and c.get("supercategory") == "roadlane"
    }
    lanes = []
    bounds = (width, height)
    for annotation in data["annotations"]:
        if str(annotation.get("image_id")) != str(image["id"]):
            continue
        if str(annotation.get("category_id")) not in categories:
            continue
        parts = lane_parts(annotation)
        if parts:
            at_ref = intersections(parts, np.array([0.85 * height]), 1, bounds)[0]
            if at_ref >= 0:
                lanes.append((float(at_ref), parts))
    if not lanes:
        raise InvalidSample("no_lane_at_reference")
    lanes.sort(key=lambda lane: lane[0])
    left = [lane[1] for lane in lanes if lane[0] < width / 2]
    right = [lane[1] for lane in lanes if lane[0] > width / 2]
    slots = ([[], []] + left)[-2:]
    slots += (right[:2] + [[], []])[:2]
    rows = np.stack([intersections(p, ROW * (height - 1), 1, bounds) for p in slots], axis=1)
    cols = np.stack([intersections(p, COL * (width - 1), 0, bounds) for p in slots], axis=1)
    for i, j in itertools.combinations(range(4), 2):
        common = (rows[:, i] >= 0) & (rows[:, j] >= 0)
        if np.any(rows[common, i] > rows[common, j] + 2):
            raise InvalidSample("crossing_slots")
    if not (rows[:, 1:3] >= 0).any():
        raise InvalidSample("no_ego_row_anchor")
    row_bins = np.where(rows < 0, -1, np.rint(rows / (width - 1) * 199))
    col_bins = np.where(cols < 0, -1, np.rint(cols / (height - 1) * 99))
    return (
        row_bins.astype(int).tolist(),
        col_bins.astype(int).tolist(),
        [[part.round(2).tolist() for part in slot] for slot in slots],
    )


def inspect(entry: ManifestEntry) -> dict[str, Any]:
    pack, row = entry
    if row.get("review") or not row.get("width") or not row.get("height"):
        raise InvalidSample("manifest_review")
    path = pack / row["image"]["path"]
    label = pack / row["label"]["path"]
    try:
        data = json.loads(label.read_bytes())
        matches = [img for img in data["images"] if img["filename"] == path.name]
        if len(matches) != 1:
            raise InvalidSample("image_filename")
        image = matches[0]
        width, height = int(row["width"]), int(row["height"])
        if (image["sensor"], int(image["width"]), int(image["height"])) != ("C", width, height):
            raise InvalidSample("camera_or_dimensions")
        with path.open("rb") as stream:
            header = stream.read(24)
        if (not header.startswith(b"\x89PNG\r\n\x1a\n") or
            int.from_bytes(header[16:20], "big") != width or
            int.from_bytes(header[20:24], "big") != height):
            raise InvalidSample("png_dimensions")
        row_bins, col_bins, lanes = lane_targets(data, image, width, height)
    except (OSError, KeyError, TypeError) as error:
        raise InvalidSample("invalid_label_or_image") from error
    return {
        "id": row["image"]["sha256"],
        "path": str(path),
        "source": f"{pack.name}/{row['image']['path']}",
        "width": width, "height": height,
        "group": [image[k] for k in ("road", "time", "weather", "flow")],
        "row": row_bins, "col": col_bins, "lanes": lanes,
    }


def checked(
    entry: ManifestEntry,
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    try:
        return inspect(entry), None
    except (InvalidSample, json.JSONDecodeError) as error:
        return None, {
            "source": f"{entry[0].name}/{entry[1]['image']['path']}",
            "reason": str(error),
        }


def stratified(samples: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for sample in samples:
        groups[tuple(sample["group"])].append(sample)
    quotas = {key: len(group) * count // len(samples) for key, group in groups.items()}
    remainders = sorted(groups, key=lambda key: (-(len(groups[key]) * count % len(samples)), key))
    for key in remainders[:count - sum(quotas.values())]:
        quotas[key] += 1
    return [
        sample for key, group in sorted(groups.items())
        for sample in sorted(group, key=lambda s: stable_key(s["id"]))[:quotas[key]]
    ]


def append_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    archive.addfile(entry, io.BytesIO(data))


def encode(sample: dict[str, Any], split: str) -> tuple[bytes, bytes]:
    path = Path(sample["path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sample["id"]:
        raise RuntimeError(f"Source changed: {path}")
    if split == "training":
        with Image.open(io.BytesIO(raw)) as image:
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=95, subsampling=0)
            raw = buffer.getvalue()
    mask = np.zeros((sample["height"], sample["width"]), dtype=np.uint8)
    for value, lane in enumerate(sample["lanes"], 1):
        for part in lane:
            cv2.polylines(mask, [np.rint(np.clip(part, -1e5, 1e5)).astype(np.int32)],
                          False, value, 8)
    ok, png = cv2.imencode(".png", mask)
    if not ok:
        raise RuntimeError(f"Mask encoding failed: {path}")
    return raw, png.tobytes()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    staging.replace(path)


def write_shard(
    output: Path,
    split: str,
    number: int,
    samples: list[dict[str, Any]],
    pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    name = f"{split}-{number:03}.tar"
    path = output / name
    receipt = path.with_suffix(".receipt.json")
    identity = hashlib.sha256(
        json.dumps([FORMAT_VERSION, [(s["id"], s["source"], s["row"], s["col"]) for s in samples]]).encode()
    ).hexdigest()
    if path.is_file() and receipt.is_file():
        record = json.loads(receipt.read_text())
        if (
            record["identity"] == identity
            and path.stat().st_size == record["bytes"]
            and digest(path) == record["sha256"]
        ):
            print(f"{name}: 기존 묶음 해시 확인 완료", flush=True)
            return record
    staging = path.with_suffix(".tmp")
    suffix = "jpg" if split == "training" else "png"
    with tarfile.open(staging, "w") as archive:
        for start in range(0, len(samples), 32):
            batch = samples[start:start+32]
            encoded = pool.map(lambda sample: encode(sample, split), batch)
            for sample, (raw, mask) in zip(batch, encoded, strict=True):
                append_bytes(archive, f"images/{sample['id']}.{suffix}", raw)
                append_bytes(archive, f"masks/{sample['id']}.png", mask)
        rows = [
            {k: v for k, v in sample.items() if k != "path"}
            | {"member": f"images/{sample['id']}.{suffix}"}
            for sample in samples
        ]
        index = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
        append_bytes(archive, "labels.jsonl", index.encode())
    staging.replace(path)
    record = {"file": name, "samples": len(samples), "bytes": path.stat().st_size,
              "sha256": digest(path), "identity": identity}
    atomic_json(receipt, record)
    print(f"{name}: {len(samples)} frames, {record['bytes'] / 2**30:.2f} GiB", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Build a small test dataset in a separate output folder.")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents or output in source.parents:
        parser.error("Output and source must be separate directories.")
    if args.workers < 1 or (args.limit is not None and args.limit < 2):
        parser.error("Workers must be positive and --limit must be at least 2.")
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    report, selected, exclusions = {}, {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        for split in ("training", "validation"):
            entries = []
            source_skips = Counter()
            manifests = sorted((source / split).glob("*/manifest.jsonl"))
            if not manifests:
                parser.error(f"No manifests in {source / split}")
            for manifest in manifests:
                with manifest.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if isinstance(row.get("image"), dict) and row.get("label"):
                            entries.append((manifest.parent, row))
                        elif row.get("reason"):
                            source_skips[row["reason"]] += 1
            candidates = len(entries)
            if args.limit:
                entries = sorted(entries, key=lambda e: stable_key(e[1]["image"]["sha256"]))[:args.limit]
            seen, conflicts, skipped = {}, set(), Counter()
            for start in range(0, len(entries), 256):
                for item, error in pool.map(checked, entries[start:start+256]):
                    if error:
                        skipped[error["reason"]] += 1
                        exclusions.append(error | {"split": split})
                        continue
                    key = item["id"]
                    if key in seen:
                        prior = seen[key]
                        reason = "duplicate_image"
                        if (item["row"], item["col"]) != (prior["row"], prior["col"]):
                            if key not in conflicts:
                                exclusions.append({"source": prior["source"], "split": split,
                                                   "reason": "conflicting_duplicate"})
                                skipped["conflicting_duplicate"] += 1
                            conflicts.add(key)
                            reason = "conflicting_duplicate"
                        skipped[reason] += 1
                        exclusions.append({"source": item["source"], "split": split, "reason": reason})
                    else:
                        seen[key] = item
            for key in conflicts:
                seen.pop(key)
            if split == "validation":
                train_ids = {sample["id"] for sample in selected["training"]}
                for key in sorted(train_ids & seen.keys()):
                    item = seen.pop(key)
                    skipped["split_duplicate"] += 1
                    exclusions.append({"source": item["source"], "split": split,
                                       "reason": "split_duplicate"})
                target = len(entries) // 2
                if len(seen) < target:
                    parser.error(
                        f"Validation needs {target} eligible frames for the half split; "
                        f"only {len(seen)} passed."
                    )
                kept = stratified(list(seen.values()), target)
            else:
                kept = list(seen.values())
            if not kept:
                parser.error(f"No eligible images in {split}")
            selected[split] = sorted(kept, key=lambda item: stable_key(item["id"]))
            report[split] = {"matched_candidates": candidates, "inspected": len(entries),
                             "eligible": len(seen), "selected": len(kept), "excluded": dict(skipped),
                             "source_manifest_exclusions": dict(source_skips),
                             "groups": dict(Counter("/".join(row["group"]) for row in kept))}
            print(f"{split}: {len(seen)} eligible, {len(kept)} selected, exclusions {dict(skipped)}", flush=True)
        index = {"version": FORMAT_VERSION, "selection_seed": SEED, "splits": {}}
        for split, samples in selected.items():
            size = 4500 if split == "training" else 1100
            index["splits"][split] = [
                write_shard(output, split, i // size + 1, samples[i:i+size], pool)
                for i in range(0, len(samples), size)
            ]
    with (output / "exclusions.jsonl").open("w") as stream:
        for row in exclusions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    atomic_json(output / "report.json", report)
    atomic_json(output / "dataset.json", index)
    print(f"Dataset index: {output / 'dataset.json'}", flush=True)


if __name__ == "__main__":
    main()
