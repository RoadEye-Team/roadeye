"""여러 원본 ZIP의 라벨 혼동과 누락을 실제 작은 PNG로 검사합니다."""

import argparse
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from export_release import canonical_sha
from export_release import run as export
from PIL import Image
from prepare_starter import save_csv
from validate_release import run as validate


class MultiSourceTests(unittest.TestCase):
    def test_source_routing_and_independent_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            names = ["vehicle", "pedestrian", "two-wheeled-vehicle", "bike"]
            classes = {
                "names": dict(
                    enumerate(["vehicle", "pedestrian", "motorcycle", "bicycle"])
                ),
                "observed_source_mapping": dict(zip(names, range(4))),
                "explicitly_ignored_non_target_categories": [],
            }
            rows, groups, sources = [], [], {}
            for i, name in enumerate(names):
                vid = f"v{i}"
                split = ["train", "train", "val", "test"][i]
                buffer = io.BytesIO()
                Image.new("RGB", (40, 20), (40 * i, 30, 90)).save(buffer, format="PNG")
                raw = buffer.getvalue()
                doc = {
                    "width": 40,
                    "height": 20,
                    "video_file_name": vid,
                    "sequence_frame_number": 1,
                    "objects": [{"category": name, "bbox": [i, 2, 8 + i, 10]}],
                }
                for kind, data in [
                    ("images", raw),
                    ("labels", json.dumps(doc).encode()),
                ]:
                    path = root / f"{i}_{kind}.zip"
                    with zipfile.ZipFile(path, "w") as z:
                        z.writestr(
                            "same_member." + ("png" if kind == "images" else "json"),
                            data,
                        )
                    sources.setdefault(name, {})[kind] = path.name
                groups.append(
                    {
                        "group_id": vid,
                        "representative": vid,
                        "members": [vid],
                        "split": split,
                    }
                )
                rows.append(
                    {
                        "sample_id": vid,
                        "scene_group": vid,
                        "source_video_id": vid,
                        "split": split,
                        "source_category": name,
                        "sequence_frame_number": 1,
                        "size_bytes": len(raw),
                        "image_entry": "same_member.png",
                        "label_entry": "same_member.json",
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "label_sha256": canonical_sha(doc),
                    }
                )
            for n, d in [
                ("classes", classes),
                ("groups", {"groups": groups}),
                ("sources", sources),
            ]:
                (root / (n + ".json")).write_text(json.dumps(d))
            save_csv(root / "selection.csv", rows)
            spec = {
                "release": "synthetic-multisource",
                **{
                    key: hashlib.sha256((root / filename).read_bytes()).hexdigest()
                    for key, filename in [
                        ("classes_sha256", "classes.json"),
                        ("groups_sha256", "groups.json"),
                        ("selection_sha256", "selection.csv"),
                    ]
                },
            }
            (root / "spec.json").write_text(json.dumps(spec))
            args = argparse.Namespace(
                source_map=root / "sources.json",
                selection=root / "selection.csv",
                spec=root / "spec.json",
                classes=root / "classes.json",
                groups=root / "groups.json",
                output=root / "dataset",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                export(args)
                validate(
                    argparse.Namespace(source_map=args.source_map, dataset=args.output)
                )
            result = json.loads((args.output / "validation.json").read_text())
            self.assertEqual(result["images_verified"], 4)
            self.assertEqual(result["boxes_verified"], 4)
            self.assertEqual(result["class_box_counts"]["val"], {"2": 1})
            self.assertEqual(result["class_box_counts"]["test"], {"3": 1})
            # A wrong source label archive must not silently yield valid-looking labels.
            sources["bike"]["labels"] = sources["vehicle"]["labels"]
            args.source_map.write_text(json.dumps(sources))
            args.output = root / "wrong-source"
            with (
                self.assertRaises(ValueError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                export(args)
            # A missing selected source is rejected before creating output.
            del sources["bike"]
            args.source_map.write_text(json.dumps(sources))
            args.output = root / "missing-source"
            with self.assertRaises(ValueError):
                export(args)
            self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
