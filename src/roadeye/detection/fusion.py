"""Merge predictions from an in-domain detector and an auxiliary detector, by project class."""

import numpy as np
import torch
from torchvision.ops import batched_nms


def combine(first, second, mix):
    """Inputs and outputs are rows of x1, y1, x2, y2, confidence and project class ID."""
    a = np.asarray(first, dtype=np.float32).reshape(-1, 6).copy()
    b = np.asarray(second, dtype=np.float32).reshape(-1, 6).copy()
    weights = np.asarray(mix, dtype=np.float32)
    if len(b):
        b[:, 4] *= weights[b[:, 5].astype(int)]
    if len(a) and len(b):
        lo = np.maximum(a[:, None, :2], b[None, :, :2])
        hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
        inter = np.maximum(0, hi - lo).prod(axis=2)
        areas_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
        areas_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
        iou = inter / np.maximum(areas_a[:, None] + areas_b[None, :] - inter, 1.0e-6)
        iou *= a[:, None, 5] == b[None, :, 5]
        # Fuse mutual nearest neighbors only. Unmatched boxes remain available.
        partner = iou.argmax(axis=1)
        indices = np.arange(len(a))
        pairs = indices[
            (iou[indices, partner] >= 0.5) & (iou.argmax(axis=0)[partner] == indices)
        ]
        j = partner[pairs]
        left = a[pairs, 4].copy()
        right = b[j, 4].copy()
        a[pairs, :4] = (a[pairs, :4] * left[:, None] + b[j, :4] * right[:, None]) / (
            left + right
        )[:, None]
        a[pairs, 4] = np.maximum(left, right) + 0.4 * np.minimum(left, right) * (
            1 - np.maximum(left, right)
        )
        b = np.delete(b, j, axis=0)
    merged = np.concatenate([a, b])
    if len(merged) == 0:
        return merged
    chosen = batched_nms(
        torch.from_numpy(merged[:, :4].copy()),
        torch.from_numpy(merged[:, 4].copy()),
        torch.from_numpy(merged[:, 5].astype(np.int64)),
        0.6,
    )
    return merged[chosen.numpy()[:300]]


def scaled(first, detail, large, mix, width, height, boundary=48):
    small_predictions = combine(first, detail, mix)
    large_predictions = combine(first, large, mix)
    ratio = 640 / max(width, height)
    data = np.concatenate(
        [
            small_predictions[
                (small_predictions[:, 3] - small_predictions[:, 1]) * ratio < boundary
            ],
            large_predictions[
                (large_predictions[:, 3] - large_predictions[:, 1]) * ratio >= boundary
            ],
        ]
    )
    if not len(data):
        return data
    ix = batched_nms(
        torch.from_numpy(data[:, :4].copy()),
        torch.from_numpy(data[:, 4].copy()),
        torch.from_numpy(data[:, 5].astype(np.int64)),
        0.55,
    )
    return data[ix.numpy()[:300]]
