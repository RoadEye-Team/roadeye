"""Render the charts from the report's JSON and CSV files."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

REPORT = Path(__file__).resolve().parents[1]
SCORES = REPORT / "scores"
FIGURES = REPORT / "figures"
MODELS = ("public", "v2", "v3")
NAMES = ("공개 UFLDv2", "V2", "V3")
COLORS = ("#7988A1", "#3564A8", "#087D6C")
font = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
if font.exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({"font.size": 11, "text.color": "#16283C", "axes.labelcolor": "#16283C",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "axes.unicode_minus": False, "pdf.fonttype": 42})


def read(name):
    return json.loads((SCORES / name).read_text())


def save(fig, filename):
    fig.savefig(FIGURES / f"{filename}.png", dpi=180, facecolor="white")
    plt.close(fig)


def percentage_bars(ax, keys, labels, values, limits=(0, 1.12)):
    positions = np.arange(len(keys))
    for i, (name, color, model) in enumerate(zip(NAMES, COLORS, MODELS, strict=True)):
        scores = [values(model, key) for key in keys]
        bars = ax.bar(positions + (i - 1) * .25, scores, .23, label=name, color=color)
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in scores], padding=4, fontsize=9)
    ax.set_xticks(positions, labels)
    ax.set_ylim(*limits)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.22)


def still():
    scores = read("still.json")["scores"]
    keys = ("all", "day", "night", "rain")
    labels = [f"{label}\n{scores['public'][key]['valid']}장"
              for key, label in zip(keys, ("전체", "주간", "비우천 야간", "우천"), strict=True)]
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    percentage_bars(ax, keys, labels,
                    lambda model, key: scores["V" + model[1:] if model.startswith("v") else model][key]["mean_iou"])
    fig.suptitle("자차로 영역 일치도", fontsize=15, fontweight="bold")
    ax.set_ylabel("평균 IoU")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    save(fig, "still-iou")


def heights():
    data = read("stage-results.json")
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    observed = np.array(data["models"]["Baseline"]["observed"])
    for name, color, record in zip(NAMES, COLORS, data["models"].values(), strict=True):
        hits = np.array(record["hits"])
        ratio = np.divide(hits, observed, where=observed > 0, out=np.full(len(hits), np.nan))
        ax.plot(data["heights"], ratio, label=name, color=color, marker="o", linewidth=2)
    ax.axvline(85, color="#A0ADBD", linewidth=1, linestyle="--")
    ax.set_xticks(data["heights"], [f"{row}%\n{n}장" for row, n in zip(data["heights"], observed, strict=True)])
    ax.set(xlabel="영상의 위에서부터 잰 높이", ylabel="좌우 경계 적중률", ylim=(0, 1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, ncol=3)
    save(fig, "boundary-height")


def learning():
    data = read("loss.json")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True, layout="constrained")
    for ax, name in zip(axes, ("v2", "v3"), strict=True):
        record = data[name]
        for key, label, color in (("validation", "검증 손실", COLORS[2]),
                                  ("training", "학습 손실", COLORS[1])):
            ax.plot(range(len(record[key])), record[key], label=label, color=color, marker="o")
        ax.set(title=name.upper(), xlabel="Epoch", xticks=range(len(record["validation"])))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("손실")
    axes[0].legend(frameon=False)
    save(fig, "learning-curves")


def video():
    data = read("video-10fps.json")
    stats = data["summary"]
    keys = ("all", "day", "night", "rain", "autobahn")
    labels = [f"{name}\n{stats['v3'][key]['frames']:,}프레임" for key, name in
              zip(keys, ("전체", "주간", "야간", "우천", "Autobahn"), strict=True)]
    fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
    percentage_bars(ax, keys, labels, lambda model, key: (
        (stats[model][key]["observed"] + stats[model][key]["held"]) / stats[model][key]["frames"]))
    fig.suptitle("21편 주행 영상의 경로 출력률", fontsize=15, fontweight="bold")
    ax.set_ylabel("관측과 보류 합계 / 전체 프레임")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    save(fig, "video-path")

    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    positions = np.arange(3)
    for i, (effect, label, color) in enumerate((
        ("tp", "정탐", "#087D6C"), ("fn", "미탐", "#A05261"), ("fp", "미매칭 확정", "#667A96")
    )):
        bar = ax.bar(positions + (i - 1) * .23, [stats[m]["all"][effect] for m in MODELS],
                     .21, color=color, label=label)
        ax.bar_label(bar, padding=3)
    ax.set_xticks(positions, NAMES)
    ax.set(title=f"수동 주석 {data['ground_truth']}건과 확정 이벤트의 일대일 채점", ylabel="이벤트 수")
    ax.set_ylim(0, max(stats[m]["all"]["fn"] for m in MODELS) + 5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, ncol=3)
    save(fig, "lane-change")



def native_ab():
    data = read("native-ab.json")["results"]
    # Night totals are derived from the same original-frame-rate clip table.
    with (SCORES / "native-ab-clips.csv").open(newline="", encoding="utf-8") as stream:
        clips = list(csv.DictReader(stream))
    fig, (paths, events) = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    positions = np.arange(2)
    for index, model in enumerate(("V2", "V3")):
        record = data[model]
        night = [row for row in clips if row["model"] == model and row["clip"].startswith("night")]
        coverage = [(record["observed"] + record["held"]) / record["frames"],
                    1 - sum(int(row["unavailable"]) for row in night) / sum(int(row["frames"]) for row in night)]
        offset = (index - .5) * .32
        bars = paths.bar(positions + offset, coverage, .28, label=model, color=COLORS[index + 1])
        paths.bar_label(bars, labels=[f"{value:.1%}" for value in coverage], padding=4)
        counts = [record["tp"], record["fn"], record["fp"]]
        bars = events.bar(np.arange(3) + offset, counts, .28, label=model, color=COLORS[index + 1])
        events.bar_label(bars, padding=4)
    paths.set_title("경로 출력률")
    paths.set_xticks(positions, ["전체 9편\n9,978프레임", "야간 2편\n1,593프레임"])
    paths.set_ylim(0, 1)
    paths.yaxis.set_major_formatter(PercentFormatter(1))
    events.set_title("차로 변경 16건 채점")
    events.set_xticks(np.arange(3), ["정탐", "미탐", "미매칭 확정"])
    events.set_ylim(0, 10)
    events.set_ylabel("이벤트 수")
    for ax in (paths, events):
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, ncol=2)
    save(fig, "native-video-ab")


def benchmark():
    data = read("benchmark.json")["backends"]
    keys = ("compiled", "ort-coreml", "ort-cpu")
    fig, ax = plt.subplots(figsize=(8.5, 3.2), layout="constrained")
    bars = ax.barh([2, 1, 0], [data[k]["pipeline_fps"] for k in keys], color=COLORS[::-1])
    ax.bar_label(bars, labels=[f"{data[k]['pipeline_fps']:.2f} FPS" for k in keys], padding=5)
    ax.set_yticks([2, 1, 0], ["컴파일 Core ML", "ONNX Runtime Core ML", "ONNX Runtime CPU"])
    ax.set(xlim=(0, 90), xlabel="초당 처리 프레임", title="V3 차선 단독 처리 속도")
    ax.grid(axis="x", alpha=.22)
    save(fig, "lane-speed")


if __name__ == "__main__":
    still()
    heights()
    learning()
    benchmark()
    native_ab()
    if (SCORES / "video-10fps.json").is_file():
        video()
