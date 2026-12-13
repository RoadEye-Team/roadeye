"""Merge predictions from an in-domain detector and an auxiliary detector, by project class."""

import numpy as np
import torch
from torchvision.ops import batched_nms


def _class_iou(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.maximum(0, hi - lo).prod(axis=2)
    areas_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    areas_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    iou = inter / np.maximum(areas_a[:, None] + areas_b[None, :] - inter, 1.0e-6)
    iou *= a[:, None, 5] == b[None, :, 5]
    return iou


def _pairs(a, b):
    iou = _class_iou(a, b)
    partner = iou.argmax(axis=1)
    indices = np.arange(len(a))
    pairs = indices[
        (iou[indices, partner] >= 0.5) & (iou.argmax(axis=0)[partner] == indices)
    ]
    return pairs, partner[pairs]


def combine(first, second, mix):
    """Fuse mutual nearest neighbors. Keep unmatched proposals for class selection."""
    a = np.asarray(first, dtype=np.float32).reshape(-1, 6).copy()
    b = np.asarray(second, dtype=np.float32).reshape(-1, 6).copy()
    weights = np.asarray(mix, dtype=np.float32)
    if len(b):
        b[:, 4] *= weights[b[:, 5].astype(int)]
    if len(a) and len(b):
        pairs, j = _pairs(a, b)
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
    return merged[chosen.numpy()]


def scaled(first, detail, large, mix, width, height, boundary=48):
    return scaled_pairs(
        combine(first, detail, mix), combine(first, large, mix), width, height, boundary
    )


def scaled_pairs(detail_boxes, large_boxes, width, height, boundary=48):
    """Select by size after merging each source pair once."""

    def small(boxes):
        return (boxes[:, 3] - boxes[:, 1]) * (640 / max(width, height)) < boundary

    use_detail, use_large = small(detail_boxes), ~small(large_boxes)
    data = np.concatenate([detail_boxes[use_detail], large_boxes[use_large]])
    if (~use_detail).any() and (~use_large).any():
        # Both estimates can cross the boundary in the rejected direction.
        # Recover only corroborated objects absent from the accepted proposals.
        i, j = _pairs(detail_boxes, large_boxes)
        missed = ~use_detail[i] & ~use_large[j]
        d, g = detail_boxes[i[missed]], large_boxes[j[missed]]
        recovered = np.where(d[:, 4:5] > g[:, 4:5], d, g)
        if len(data) and len(recovered):
            recovered = recovered[_class_iou(recovered, data).max(axis=1) < 0.5]
        data = np.concatenate([data, recovered])
    if not len(data):
        return data
    ix = batched_nms(
        torch.from_numpy(data[:, :4].copy()),
        torch.from_numpy(data[:, 4].copy()),
        torch.from_numpy(data[:, 5].astype(np.int64)),
        0.55,
    )
    return data[ix.numpy()]
