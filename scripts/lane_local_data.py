"""Compact in-memory and prepared indexes for direct-image lane training."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

if __package__:
    from .prepare_lane_colab import LABEL_CONVERSION_VERSION, select_samples
else:
    from prepare_lane_colab import LABEL_CONVERSION_VERSION, select_samples


class IndexedLaneImages(Dataset):
    def __init__(self, index):
        self.frames = index["frames"]
        self.row = index["row"]
        self.col = index["col"]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        _, path, width, height = self.frames[index]
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Cannot read image at expected resolution: {path}")
        resized = cv2.resize(image, (1600, int(320 / 0.6)), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized[-320:], cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb), self.row[index], self.col[index]

    def signature(self):
        digest = hashlib.sha256()
        for frame, row, col in zip(self.frames, self.row.numpy(), self.col.numpy(), strict=True):
            digest.update(frame[0].encode("ascii"))
            digest.update(row.tobytes())
            digest.update(col.tobytes())
        return digest.hexdigest()


def build_index(source, workers, limit, check_stop):
    with ThreadPoolExecutor(workers) as pool:
        selected, report, _ = select_samples(source, pool, limit, compact=True, check_stop=check_stop)
    indexed = {}
    for split, samples in selected.items():
        indexed[split] = {
            "frames": [(s["id"], s["path"], s["width"], s["height"]) for s in samples],
            "row": torch.from_numpy(np.stack([s["row"] for s in samples])),
            "col": torch.from_numpy(np.stack([s["col"] for s in samples])),
        }
    return indexed, report


def source_snapshot(root, limit, check_stop):
    """Detect manifest or source-file changes before reusing prepared labels."""
    digest = hashlib.sha256(repr((1, LABEL_CONVERSION_VERSION, str(root), limit)).encode())
    for split in ("training", "validation"):
        for manifest in sorted((root / split).glob("*/manifest.jsonl")):
            digest.update(str(manifest).encode())
            with manifest.open("rb") as stream:
                for number, line in enumerate(stream):
                    if number % 2048 == 0:
                        check_stop()
                    digest.update(line)
                    record = json.loads(line)
                    if not isinstance(record.get("image"), dict) or not record.get("label"):
                        continue
                    for kind in ("image", "label"):
                        try:
                            file = (manifest.parent / record[kind]["path"]).stat()
                        except FileNotFoundError:
                            digest.update(b"missing\n")
                        else:
                            digest.update(f"{file.st_size}:{file.st_mtime_ns}:{file.st_ctime_ns}\n".encode())
    return digest.hexdigest()


def init_loader_worker(_worker_id):
    cv2.setNumThreads(1)
