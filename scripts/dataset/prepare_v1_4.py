"""기존 v1.1 폴더와 누적 보강분을 연결해 YOLO 설정과 주야간 검증 목록을 생성합니다."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError(f"목록이 배포 명세와 일치하지 않습니다: {path}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def prepare(base: Path, addon: Path) -> Path:
    addon = addon.expanduser().resolve()
    base = base.expanduser().resolve()
    info = json.loads((addon / "release_summary.json").read_text(encoding="utf-8"))
    existing = read_rows(base / "manifest.csv", info["base_manifest_sha256"])
    additions = read_rows(
        addon / "manifest_additions.csv", info["additions_manifest_sha256"]
    )
    tags = read_rows(addon / "review_tags_v1_4.csv", info["tags_sha256"])
    omit_context = {r["sample_id"] for r in tags if r["focus"] == "vehicle_context"}
    if sha256(base / "classes.json") != info["base_classes_sha256"]:
        raise ValueError("기존 폴더의 클래스 정의를 확인해 주세요.")
    class_names = json.loads((base / "classes.json").read_text(encoding="utf-8"))[
        "names"
    ]
    lists = {
        name: []
        for name in (
            "train",
            "val",
            "test",
            "val_day",
            "val_night",
            "train_focus",
            "train_v1_3",
        )
    }
    manifest = io.StringIO(newline="")
    writer = csv.DictWriter(
        manifest, fieldnames=[*existing[0], "absolute_image", "absolute_label"]
    )
    writer.writeheader()
    prior_ids = {
        r["sample_id"] for r in additions[: info["included_from_v1_2_and_v1_3"]]
    }
    for root, rows in [(base, existing), (addon, additions)]:
        for row in rows:
            image = root / row["exported_image"]
            label = root / row["exported_label"]
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError(
                    f"이미지와 라벨을 모두 풀어 주세요: {row['sample_id']}"
                )
            if (
                sha256(image) != row["sha256"]
                or sha256(label) != row["exported_label_sha256"]
            ):
                raise ValueError(f"파일 손상: {row['sample_id']}")
            split = row["split"]
            lists[split].append(str(image))
            if split == "train" and row["sample_id"] not in omit_context:
                lists["train_focus"].append(str(image))
            if split == "train" and (root == base or row["sample_id"] in prior_ids):
                lists["train_v1_3"].append(str(image))
            if split == "val":
                lists["val_" + row["light_condition"]].append(str(image))
            writer.writerow(
                {**row, "absolute_image": str(image), "absolute_label": str(label)}
            )
    for split, count in info["split_counts"].items():
        if len(lists[split]) != count:
            raise ValueError(f"{split} 수량 불일치")
    if (
        len(lists["train_focus"]) != info["focused_train"]
        or len(lists["train_v1_3"]) != 2445
    ):
        raise ValueError("비교 목록 크기 오류")
    location_key = hashlib.sha256(
        os.fsencode(base) + b"\0" + os.fsencode(addon)
    ).hexdigest()[:12]
    out = addon / ("ready_" + location_key)
    files = {name + ".txt": "\n".join(lines) + "\n" for name, lines in lists.items()}
    files["manifest.csv"] = manifest.getvalue()
    for config, val_list, train_list in [
        ("data_v1_4", "val", "train"),
        ("data_focus", "val", "train_focus"),
        ("data_v1_3", "val", "train_v1_3"),
        ("val_day", "val_day", "train"),
        ("val_night", "val_night", "train"),
    ]:
        content = [
            f"path: {json.dumps(str(out), ensure_ascii=False)}",
            f"train: {train_list}.txt",
            f"val: {val_list}.txt",
            "test: test.txt",
            "names:",
        ]
        content.extend(f"  {key}: {name}" for key, name in class_names.items())
        files[config + ".yaml"] = "\n".join(content) + "\n"
    if not out.exists():
        with TemporaryDirectory(dir=addon) as staging:
            ready = Path(staging) / "ready"
            ready.mkdir()
            for name, text in files.items():
                (ready / name).write_bytes(text.encode("utf-8"))
            try:
                ready.rename(out)
            except OSError:
                if not out.is_dir():
                    raise
    for name, text in files.items():
        if (out / name).read_bytes() != text.encode("utf-8"):
            raise ValueError(
                f"기존 설정 파일이 다릅니다. 폴더를 별도로 보관한 후 다시 실행해 주세요: {out / name}"
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, type=Path, help="기존 v1.1 manifest.csv가 있는 폴더"
    )
    parser.add_argument(
        "--addon", required=True, type=Path, help="압축을 푼 release_v1_4 폴더"
    )
    args = parser.parse_args()
    try:
        result = prepare(args.base, args.addon)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"학습 설정: {result / 'data_v1_4.yaml'}")
    print(f"선택 비교 설정: {result / 'data_focus.yaml'}, {result / 'data_v1_3.yaml'}")
    print(
        f"주간·야간 검증 설정: {result / 'val_day.yaml'}, {result / 'val_night.yaml'}"
    )
