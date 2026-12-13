"""Cross-check the aggregate report against its frame and event tables."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from math import isclose

SCORES = Path(__file__).resolve().parents[1] / "scores"


def read(name):
    return json.loads((SCORES / name).read_text())


def records(name):
    with (SCORES / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify_stills():
    table = records("still-frames.csv")
    scores = read("still.json")["scores"]
    assert len(table) == 726
    for model, groups in scores.items():
        for environment, stats in groups.items():
            rows = [row for row in table if row["model"] == model
                    and (environment == "all" or row["environment"] == environment)]
            assert len({row["id"] for row in rows}) == stats["n"]
            valid = [row for row in rows if row["iou"]]
            assert len(valid) == stats["valid"]
            assert isclose(mean(float(row["iou"]) for row in valid), stats["mean_iou"])
            assert sum(row["predicted"] == "False" for row in valid) == stats["missing"]


def verify_video():
    table = records("video-10fps-events.csv")
    report = read("video-10fps.json")
    assert report["complete_clips"] == 21 and report["ground_truth"] == 22
    clocks = {}
    for model, groups in report["summary"].items():
        rows = [row for row in table if row["model"] == model]
        videos = report["videos"][model]
        score = groups["all"]
        counts = Counter(row["status"] for row in rows)
        assert counts["TP"] + counts["FN"] == 22
        assert all(counts[key] == score[key.lower()] for key in ("TP", "FP", "FN"))
        assert all(sum(video["counts"][state] for video in videos) == score[state]
                   for state in ("observed", "held", "unavailable"))
        assert sum(score[s] for s in ("observed", "held", "unavailable")) == score["frames"] == 8596
        clocks[model] = [(v["clip"], v["frames"], v["clock_sha256"]) for v in videos]
        assert isclose(score["f1"], 2 * counts["TP"] / (2 * counts["TP"] + counts["FP"] + counts["FN"]))
    assert clocks["public"] == clocks["v2"] == clocks["v3"]


if __name__ == "__main__":
    verify_stills()
    verify_video()
    print("정지영상 242장과 주행 영상 21편 집계 일치")
