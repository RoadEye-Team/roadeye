"""고정 v1.1 학습 사본에 검토된 v1.2 train 88쌍을 추가한다."""

import hashlib
from pathlib import Path

RELEASE = "aihub597-road-objects-v1.2-night"
MANIFEST_SHA256 = "3b1f155cc156e408b1e424b3910755fa3ffce7c81b8b622be37bcaae5241eaab"


def check_addition(record: dict) -> None:
    expected = MANIFEST_SHA256 if record.get("release") == RELEASE else None
    if record.get("addition_manifest_sha256") != expected:
        raise ValueError("unexpected addition_manifest_sha256")


def add_training_inputs(addon: Path, snapshot: Path, names: dict[int, str]) -> int:
    from .dataset_intake import csv_rows, read_sample

    manifest = (addon / "manifest_additions.csv").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("unexpected v1.2 night manifest")
    rows = csv_rows(manifest)
    for row in rows:
        if (row["split"], row["light_condition"]) != ("train", "night"):
            raise ValueError("expected a training-only night addition")
        for field, checksum in (
            ("exported_image", "sha256"),
            ("exported_label", "exported_label_sha256"),
        ):
            relative = Path(row[field])
            data = (addon / relative).read_bytes()
            if hashlib.sha256(data).hexdigest() != row[checksum]:
                raise ValueError(f"v1.2 checksum mismatch: {relative}")
            with (snapshot / relative).open("xb") as dest:
                dest.write(data)
        # YOLO가 읽을 사본의 크기·좌표·개수와 클래스 ID도 확인한다.
        read_sample(snapshot, row, {str(key): value for key, value in names.items()})
    return len(rows)
