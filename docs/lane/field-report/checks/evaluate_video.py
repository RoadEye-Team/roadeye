"""Score RoadEye lane changes and path availability on the annotated clips."""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
from time import perf_counter

import cv2
import onnxruntime

from roadeye.lane.config import load_config
from roadeye.lane.integrated import IntegratedVideoPathEstimator

CHECKS = Path(__file__).resolve().parent
ROOT = CHECKS.parents[3]
MODELS = {
    "public": "ufldv2_culane_res18.onnx",
    "v2": "old_roadeye-lane.onnx",
    "v3": "roadeye-lane.onnx",
}
STATES = ("observed", "held", "unavailable")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_labels(path):
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| `"):
            continue
        columns = [cell.strip() for cell in line.split("|")[1:-1]]
        clip = columns[0].strip("`")
        events = labels.setdefault(clip, [])
        if len(columns) == 5:
            continue
        crossing = columns[5]
        times = [round(float(value) * 1000) for value in re.findall(r"([\d.]+)s", crossing)]
        low, high = (times[0] - 200, times[0] + 200) if len(times) == 1 else (min(times), max(times))
        direction = {"좌 → 우": "right", "우 → 좌": "left"}[columns[3]]
        events.append(dict(label=f"{Path(clip).stem}-{len(events) + 1}", direction=direction,
                           crossing_text=crossing, crossing_from_ms=low, crossing_to_ms=high))
    return labels


def match(events, labels, after=2500, before=0):
    events = sorted(events, key=lambda event: event["confirmed_ms"])
    labels = sorted(labels, key=lambda label: label["crossing_from_ms"])

    @lru_cache(None)
    def best(i, j):
        if i == len(labels) or j == len(events):
            return 0, 0, ()
        label, event = labels[i], events[j]
        stamp = event["confirmed_ms"]
        start, end = label["crossing_from_ms"], label["crossing_to_ms"]
        choices = [best(i + 1, j), best(i, j + 1)]
        if label["direction"] == event["direction"] and start - before <= stamp <= end + after:
            count, cost, pairs = best(i + 1, j + 1)
            choices.append((count + 1, cost - abs(2 * stamp - start - end), ((i, j),) + pairs))
        return max(choices)

    _, _, pairs = best(0, 0)
    assignments = dict(pairs)
    for index, label in enumerate(labels):
        event = events[assignments[index]] if index in assignments else {}
        stamp = event.get("confirmed_ms")
        middle = (label["crossing_from_ms"] + label["crossing_to_ms"]) / 2
        yield dict(**label, status="TP" if event else "FN", confirmed_ms=stamp,
                   transition_ms=event.get("transition_ms"), delay_ms=None if stamp is None else stamp - middle)
    for index, event in enumerate(events):
        if index not in assignments.values():
            yield dict(label=None, direction=event["direction"], crossing_text=None,
                       crossing_from_ms=None, crossing_to_ms=None, status="FP",
                       confirmed_ms=event["confirmed_ms"], transition_ms=event["transition_ms"], delay_ms=None)


def inspect_clip(path, runner, rate, trace):
    runner.reset()
    stream = cv2.VideoCapture(str(path))
    if not stream.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = stream.get(cv2.CAP_PROP_FPS)
    expected = round(stream.get(cv2.CAP_PROP_FRAME_COUNT))
    origin = None
    last_pts = -1.0
    count = index = 0
    states = Counter()
    events = []
    gap_start = None
    max_gap = 0
    clock = hashlib.sha256()
    try:
        while stream.grab():
            pts = stream.get(cv2.CAP_PROP_POS_MSEC)
            if origin is None:
                origin = pts
            pts -= origin
            if not math.isfinite(pts) or pts <= last_pts:
                raise RuntimeError(f"Invalid timestamp at {path.name} frame {index}: {pts}")
            last_pts = pts
            frame_index = index
            index += 1
            if rate and pts + 500 / fps < 1000 * count / rate:
                continue
            ok, frame = stream.retrieve()
            if not ok:
                raise RuntimeError(f"Decode failed at {path.name} frame {frame_index}")
            stamp = round(pts)
            result = runner.update(frame, frame_index=frame_index, timestamp_ms=stamp)
            state = result.get("observation") if result["path_polygon"] else "unavailable"
            if state not in STATES:
                raise ValueError(f"Unexpected path state {state!r} in {path.name}")
            states[state] += 1
            count += 1
            if (event := result["lane_change"].get("event")) is not None:
                events.append(event)
            if state == "unavailable":
                if gap_start is None:
                    gap_start = stamp
                max_gap = max(max_gap, stamp - gap_start + round(1000 / (rate or fps)))
            else:
                gap_start = None
            row = f"{frame_index},{stamp}"
            clock.update((row + "\n").encode())
            change = result["lane_change"]
            trace.writerow([path.name, frame_index, stamp, state, result["reason"],
                            result.get("observation_age_ms"), change["state"], change["direction"],
                            event["confirmed_ms"] if event else None])
    finally:
        stream.release()
    if not count or abs(index - expected) > 1:
        raise RuntimeError(f"Unexpected frame count for {path.name}: {index}/{expected}")
    return dict(clip=path.name, input_fps=fps, source_frames=index, frames=count,
                duration_ms=round(last_pts + 1000 / fps), clock_sha256=clock.hexdigest(),
                counts={state: states[state] for state in STATES}, events=events, max_gap_ms=max_gap)


def group(clip):
    return next((prefix for prefix in ("day", "night", "rain", "autobahn") if clip.startswith(prefix)), "other")


def summarize(runs, labels, after=2500, before=0):
    all_matches = {key: [dict(clip=clip["clip"], **row) for clip in videos
                         for row in match(clip["events"], labels[clip["clip"]], after, before)]
                   for key, videos in runs.items()}
    common = set.intersection(*({r["label"] for r in rows if r["status"] == "TP"}
                                for rows in all_matches.values()))
    summary = {}
    for model, videos in runs.items():
        rows = all_matches[model]
        stats = {}
        for subset in ("all", "day", "night", "rain", "autobahn", "other"):
            selected = [video for video in videos if subset == "all" or group(video["clip"]) == subset]
            names = {video["clip"] for video in selected}
            selected_rows = [row for row in rows if row["clip"] in names]
            counts = Counter(row["status"] for row in selected_rows)
            tp, fp, fn = (counts[key] for key in ("TP", "FP", "FN"))
            states = {state: sum(video["counts"][state] for video in selected) for state in STATES}
            stats[subset] = dict(tp=tp, fp=fp, fn=fn, frames=sum(states.values()), **states)
        scores = stats["all"]
        tp, fp, fn = (scores[key] for key in ("tp", "fp", "fn"))
        minutes = sum(v["duration_ms"] for v in videos if not labels[v["clip"]]) / 60000
        fp_nochange = sum(row["status"] == "FP" and not labels[row["clip"]] for row in rows)
        scores.update(precision=tp / (tp + fp) if tp + fp else None,
                      recall=tp / (tp + fn) if tp + fn else None,
                      f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                      delay_ms=median(r["delay_ms"] for r in rows if r["status"] == "TP") if tp else None,
                      common_delay_ms=median(r["delay_ms"] for r in rows if r["label"] in common) if common else None,
                      nochange_minutes=minutes, fp_nochange=fp_nochange,
                      fp_per_nochange_min=fp_nochange / minutes if minutes else None,
                      max_gap_ms=max(v["max_gap_ms"] for v in videos))
        summary[model] = stats
    return summary, all_matches, sorted(common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=ROOT / "test-videos")
    parser.add_argument("--labels", type=Path, default=CHECKS / "lane-change-labels.md")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("coreml", "cpu"), default="coreml")
    parser.add_argument("--rate", type=int, default=10, help="0 uses the original frame rate")
    parser.add_argument("--select", nargs="+", help="Optional video stems")
    args = parser.parse_args()
    if args.rate < 0:
        parser.error("--rate must be nonnegative")
    labels = read_labels(args.labels)
    if args.select:
        labels = {name: events for name, events in labels.items() if Path(name).stem in args.select}
        if len(labels) != len(set(args.select)):
            parser.error("--select contains an unknown clip")
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    config_path = ROOT / "configs/lane.toml"
    config = load_config(config_path)
    metadata = dict(
        source_head=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        lane_config_sha256=sha256(config_path), annotation_sha256=sha256(args.labels),
        runner_sha256=sha256(Path(__file__)), weight_sha256={k: sha256(ROOT/"weights"/f) for k, f in MODELS.items()},
        input_sha256={name: sha256(args.videos/name) for name in labels},
        rate=args.rate, platform=platform.platform(), python=platform.python_version(),
        ort=onnxruntime.__version__, opencv=cv2.__version__, device=args.device,
    )
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    runs = {}
    for model, file in MODELS.items():
        runner = IntegratedVideoPathEstimator(replace(config, weights=ROOT/"weights"/file,
                                                       device=args.device, coreml_weights=None))
        videos = runs[model] = []
        with (args.out / f"trace-{model}.csv").open("w", newline="") as trace_file:
            trace = csv.writer(trace_file)
            trace.writerow(["clip", "frame_index", "timestamp_ms", "observation", "reason",
                            "observation_age_ms", "lane_change_state", "direction", "confirmed_ms"])
            for name in labels:
                start = perf_counter()
                record = inspect_clip(args.videos / name, runner, args.rate, trace)
                videos.append(record)
                print(model, len(videos), "/", len(labels), name, record["frames"],
                      f"{perf_counter() - start:.1f}s", flush=True)
        del runner
    signatures = [[(v["clip"], v["frames"], v["clock_sha256"]) for v in videos] for videos in runs.values()]
    if not all(signature == signatures[0] for signature in signatures):
        raise RuntimeError("Frame clocks differ across models")
    summary, matches, common = summarize(runs, labels)
    sensitivity = {f"{before}/{after}": summarize(runs, labels, after, before)[0]
                   for before in (0, 200) for after in (1500, 2000, 2500)}
    output = dict(complete_clips=len(labels), ground_truth=sum(map(len, labels.values())),
                  summary=summary, common_tp=common, videos=runs, sensitivity=sensitivity)
    (args.out / "video.json").write_text(json.dumps(output, indent=2) + "\n")
    rows = [dict(model=model, **row) for model, matches_for_model in matches.items() for row in matches_for_model]
    with (args.out / "events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
