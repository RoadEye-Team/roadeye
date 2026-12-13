"""Estimate scene lighting from image content, without recording time or input metadata."""

import cv2
import numpy as np

NIGHT_RECALL_THRESHOLD = 0.10


def feat(gray):
    g = (
        cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 255
    )
    fields = [g, g[:18], g[18:38], g[38:]]
    return np.array(
        [
            v
            for a in fields
            for v in (
                a.mean(),
                a.std(),
                *np.quantile(a, [0.15, 0.5, 0.85]),
                (a > 0.75).mean(),
            )
        ],
        np.float32,
    )


def probability(feature, params):
    z = ((feature - params["mean"]) / params["scale"]) @ params["coef"] + params["bias"]
    return 1 / (1 + np.exp(-np.clip(z, -20, 20)))


def frame_probability(image, params):
    return float(probability(feat(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)), params))
