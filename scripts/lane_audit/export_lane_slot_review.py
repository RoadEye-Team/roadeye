"""Export before/after slot assignments for the same image IDs."""

import argparse
import hashlib
import html
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .lane_label_pilot import (
    COLORS, SLOTS, manifest_paths, open_member, open_source, raw_lanes, read_label,
    read_member,
)
from scripts.prepare_lane_colab import InvalidSample, lane_targets, lane_targets_v1


def convert(fn, data: dict, image: dict, original: dict) -> dict:
    try:
        _, _, lanes = fn(data, image, image["width"], image["height"])
    except InvalidSample as error:
        return {"ids": [None] * 4, "error": str(error)}
    rounded = {key: [part.round(2).tolist() for part in parts]
               for key, parts in original.items()}
    ids = [next(key for key, parts in rounded.items() if parts == lane) if lane else None
           for lane in lanes]
    return {"ids": ids, "error": None}


def comparison(frame: Image.Image, original: dict, before: dict, after: dict) -> Image.Image:
    width, height = frame.size
    panel_width = 560
    scale = panel_width / width
    panel_height = round(height * scale)
    panel = frame.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (4 * panel_width + 24, panel_height + 58), "#152033")
    text = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    configurations = [
        ("Source image", []),
        ("Original annotations", [(key, "#5be5ed") for key in original]),
        ("Before | v1", list(zip(before["ids"], COLORS, strict=True))),
        ("After | v2", list(zip(after["ids"], COLORS, strict=True))),
    ]
    for index, (title, markers) in enumerate(configurations):
        part = panel.copy()
        draw = ImageDraw.Draw(part)
        for identifier, color in markers:
            if identifier is None:
                continue
            for segment in original[identifier]:
                points = [(x * scale, y * scale) for x, y in segment]
                draw.line(points, fill="#141920", width=5)
                draw.line(points, fill=color, width=3)
        if index == 1:
            labels = []
            for identifier, color in markers:
                end = max((p for segment in original[identifier] for p in segment),
                          key=lambda point: point[1])
                labels.append((end[0] * scale, end[1] * scale, identifier, color))
            boxes = []
            for x, y, identifier, color in sorted(labels, key=lambda item: -item[1]):
                x = min(panel_width - 64, max(2, x + 3))
                y = min(panel_height - 19, max(2, y - 14))
                while any(abs(x - left) < 60 and abs(y - top) < 18
                          for left, top in boxes) and y > 18:
                    y -= 18
                boxes.append((x, y))
                draw.rectangle((x, y, x + 59, y + 17), fill="#111927")
                draw.text((x + 3, y), identifier[-6:], fill=color, font=font)
        x0 = index * (panel_width + 8)
        text.text((x0 + 9, 7), title, fill="white", font=font)
        canvas.paste(part, (x0, 29))
        if index >= 2:
            state = before if index == 2 else after
            for slot, (identifier, color) in enumerate(markers):
                value = f"{SLOTS[slot].replace('_', ' ')}: {identifier[-6:] if identifier else '—'}"
                text.text((x0 + slot * 137 + 4, panel_height + 36), value,
                          fill=color, font=ImageFont.load_default(size=13))
            if state["error"]:
                text.rectangle((x0, panel_height + 31, x0 + panel_width, panel_height + 57),
                               fill="#152033")
                text.text((x0 + 8, panel_height + 37), state["error"],
                          fill="#ffb183", font=font)
    return canvas


def card(row: dict) -> str:
    identifier = row["id"][:8]
    ref = html.escape(row["preview"])
    name = f"{row['number']:03d} · {identifier} · {row['split']}"
    hint = " · 직접 확인" if row["expected"] is not None else ""
    diff = "변경" if row["v1"] != row["v2"] else "동일"
    return (
        f'<article id="{identifier}" data-reviewed="{int(bool(hint))}">'
        f'<h3>{name} · {diff}{hint}</h3>'
        f'<p><small>{html.escape(row["source"])}</small></p>'
        f'<a href="{ref}" target="_blank"><img src="{ref}" loading="lazy" alt="{name}"></a>'
        '</article>'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", "--source-zip", type=Path, default=Path("../train-assets"),
        help="Extracted dataset folder or ZIP, relative to the working directory.",
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    expectations = json.loads(args.review.read_text())
    root = args.output
    root.mkdir(exist_ok=False, parents=True)
    (root / "images").mkdir()
    results = []
    totals = Counter()
    with open_source(args.source) as archive:
        metadata = {}
        for path in manifest_paths(archive):
            with open_member(archive, path) as stream:
                for entry in map(json.loads, stream):
                    if isinstance(entry.get("image"), dict) and entry.get("label"):
                        metadata[str(Path(path).parent / entry["image"]["path"])] = entry
        for view in manifest["samples"]:
            entry = metadata[view["source"]]
            pack = "/".join(view["source"].split("/")[:2])
            data, info = read_label(archive, pack, entry)
            original = raw_lanes(data, info)
            before = convert(lane_targets_v1, data, info, original)
            after = convert(lane_targets, data, info, original)
            raw = read_member(archive, view["source"])
            identifier = hashlib.sha256(raw).hexdigest()
            if identifier != view["id"]:
                raise ValueError(f"Original image changed: {view['source']}")
            rel = f"images/{view['number']:03d}-{identifier[:8]}.jpg"
            with Image.open(io.BytesIO(raw)) as frame:
                comparison(frame.convert("RGB"), original, before, after).save(root / rel, quality=91)
            expected = expectations.get(identifier[:8])
            passed = {}
            for tag, values in (("v1", before), ("v2", after)):
                totals[f"{tag}_rejected"] += values["error"] is not None
                totals[f"{tag}_both_ego"] += all(values["ids"][1:3])
                if expected is not None:
                    actual = [identifier[-6:] if identifier else None for identifier in values["ids"]]
                    checks = [actual[int(slot)] in target if isinstance(target, list)
                              else actual[int(slot)] == target for slot, target in expected.items()]
                    passed[tag] = all(checks)
                    totals[f"{tag}_checked_frames"] += int(passed[tag])
                    totals[f"{tag}_checked_slots"] += sum(checks)
            totals["changed_slots"] += before["ids"] != after["ids"]
            results.append(view | {"preview":rel, "v1":before, "v2":after,
                                   "expected":expected, "checks":passed})
    if set(expectations) != {r["id"][:8] for r in results if r["expected"] is not None}:
        raise ValueError("Some reviewed frames were missing from the comparison.")
    (root / "manifest.json").write_text(json.dumps(
        {"seed":manifest["seed"], "totals":dict(totals), "samples":results},
        indent=2, ensure_ascii=False) + "\n")
    content = "".join(card(row) for row in results)
    page = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>차선 변환 전후 비교</title>
<style>body{background:#101723;color:#ebf1ff;margin:auto;max-width:1750px;padding:22px;font:15px/1.5 system-ui,sans-serif}
a{color:#9ce4ff}article{background:#192438;padding:16px;margin:20px 0;border-radius:8px} h3,p{margin:0 0 6px}
small{color:#aebbce;overflow-wrap:anywhere}img{width:100%;display:block}
body:has(#reviewed:checked) article[data-reviewed="0"]{display:none}</style>
<h1>차선 슬롯 변환 전후 비교</h1>
<p>같은 프레임 100장의 변환 전후를 비교합니다. 왼쪽부터 원본 이미지, 원본 주석, 기존 슬롯 배정, 수정 슬롯 배정입니다.</p>
<p>프레임 ID는 원본 PNG의 SHA-256 앞 8자리입니다. 차선 아래 번호는 원본 주석 ID의 끝 6자리입니다. 이미지를 눌러 크게 볼 수 있습니다.</p>
<label><input id="reviewed" type="checkbox"> 직접 확인한 22장만 표시</label> · <a href="manifest.json">슬롯 ID와 집계</a>
""" + content + "</html>\n"
    (root / "index.html").write_text(page)
    print(dict(totals))


if __name__ == "__main__":
    main()
