"""검증 비교표에서 야간 운영점과 원본을 제외한 박스 도식을 그린다."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from scripts.issue_19.draw_cases import NAMES, panel


def recalls(folder):
    with (folder / "metrics.csv").open(encoding="utf-8-sig") as stream:
        rows = {
            (r["model"], r["group"], r["class_name"]): r
            for r in csv.DictReader(stream)
            if r["setting"] == "operating"
        }
    colors = {"F1": "#365480", "F2": "#00846d"}
    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.subplots_adjust(left=0.145, right=0.64, top=0.78, bottom=0.15)
    ax.set(xlim=(0, 100), ylim=(3.5, -0.5), xlabel="Night recall (%)")
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e2e8ef")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=9)
    xs = [1.11, 1.31, 1.53]
    for x, title in zip(
        xs, ("Night TP / GT", "Night FP", "Day recall Δ (pp)"), strict=True
    ):
        ax.text(
            x,
            -0.66,
            title,
            transform=ax.get_yaxis_transform(),
            ha="center",
            weight="bold",
        )
    labels = []
    for i, name in enumerate(NAMES):
        support = int(rows["F1", "night", name]["gt_scenes"])
        labels.append(
            f"{name.capitalize()}\n{support} GT scene{'s' if support != 1 else ''}"
        )
        for model, offset in (("F1", -0.18), ("F2", 0.18)):
            row = rows[model, "night", name]
            pct = float(row["recall"]) * 100
            y = i + offset
            ax.barh(
                y,
                pct,
                height=0.27,
                color=colors[model],
                label=model if i == 0 else None,
            )
            ax.text(
                pct - 1.2 if pct > 88 else pct + 1.2,
                y,
                f"{pct:.1f}",
                ha="right" if pct > 88 else "left",
                va="center",
                color="white" if pct > 88 else colors[model],
            )
            for x, value in zip(
                xs[:2], (f"{row['tp']} / {row['gt']}", row["fp"]), strict=True
            ):
                ax.text(
                    x,
                    y,
                    value,
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    va="center",
                    color=colors[model],
                )
        delta = 100 * (
            float(rows["F2", "day", name]["recall"])
            - float(rows["F1", "day", name]["recall"])
        )
        ax.text(
            xs[2],
            i,
            f"{delta:+.2f}",
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
        )
    ax.set_yticks(range(4), labels)
    fig.text(0.045, 0.92, "Night detection  |  v1.1 validation", size=17, weight="bold")
    fig.text(
        0.045,
        0.85,
        "160 night + 360 day images   ·   conf 0.15   /   NMS 0.60   /   match 0.50",
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.03), ncol=2, frameon=False)
    fig.savefig(folder / "recall.png", dpi=150)
    plt.close(fig)


def diagrams(folder):
    examples = json.loads((folder / "cases.json").read_bytes())
    out = folder / "diagrams"
    out.mkdir(exist_ok=True)
    for case in examples:
        background = np.full(
            (case["height"], case["width"], 3), (56, 43, 35), dtype=np.uint8
        )
        image = np.hstack(
            [
                panel(
                    background,
                    f"{model}  |  {case['source_video_id']}  #{case['sequence_frame_number']}",
                    boxes,
                )
                for model, boxes in case["boxes"].items()
            ]
        )
        if not cv2.imwrite(str(out / f"{case['id']}.png"), image):
            raise OSError(case["sample_id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    recalls(args.comparison)
    diagrams(args.comparison)
