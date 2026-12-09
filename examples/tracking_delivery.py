"""Replay complete application views from synthetic ranges or the Role 1 handoff."""

import argparse
import json
from dataclasses import asdict, replace
from zipfile import ZipFile

from roadeye.tracking import (
    FrameContext,
    FrameDelivery,
    ValidatedProfile,
    optical_distance_batch,
)
from roadeye.tracking.contract import Observation


def controlled_views(step_cm):
    # Only this synthetic fixture plays the part of a validated bumper sensor.
    profile = ValidatedProfile("example-only", "synthetic", 0, 100, 0.1, 0, 45, 100)
    scope = (f"controlled-{step_cm}cm", "constant-motion", 0)
    delivery = FrameDelivery(*scope, profile=profile, image_size_px=(100, 100))
    for index in range(7):
        ctx = FrameContext(*scope, index, index * 100)
        det = {
            "class_id": 0,
            "class_name": "vehicle",
            "confidence": 0.9,
            "bbox_xyxy": [10, 20 + index, 30, 40 + index],
        }
        token = Observation.capture(ctx, 0, det).detection_token
        batch = {
            **asdict(ctx),
            "method_id": profile.method_id,
            "calibration_id": profile.calibration_id,
            "source": "measured",
            "objects": [
                {
                    "detection_index": 0,
                    "detection_token": token,
                    "range_ref": "front_bumper_longitudinal",
                    "distance_m": (1900 - index * step_cm) / 100,
                    "measured_timestamp_ms": ctx.timestamp_ms,
                    "error_m": 0.1,
                    "quality": "ok",
                    "measurement_kind": "observed",
                }
            ],
        }
        routes = [{"detection_token": token, "state": "in_path"}]
        delivery.accept(ctx, [det], batch, routes)
        yield delivery.view(ctx, ctx.timestamp_ms)


def camera_views(archive):
    root = "RoadEye_TTC_Role1_Final_Handoff/integration_0011/"
    scope = ("role1-kitti-0011-validation", "front_approach.mp4", 0)
    delivery = FrameDelivery(*scope, image_size_px=(1242, 375))
    with (
        ZipFile(archive) as handoff,
        handoff.open(root + "data/camera_roi_detections.jsonl") as frames,
        handoff.open(root + "results/camera_roi/detector_distances.jsonl") as replies,
    ):
        for frame, reply in zip(
            map(json.loads, frames), map(json.loads, replies), strict=True
        ):
            ctx = FrameContext(
                scope[0],
                frame["video_id"],
                0,
                frame["frame_index"],
                frame["timestamp_ms"],
            )
            detections = frame["detections"]
            for index, det in enumerate(detections):
                # These are the original request keys echoed by the recorded reply.
                det.update(
                    detection_index=index,
                    detection_token=Observation.capture(
                        ctx, index, det
                    ).detection_token,
                )
            batch = optical_distance_batch(
                ctx,
                detections,
                reply,
                method_id="role1_bbox_height_v1",
                calibration_id="kitti_tracking_0011_p2",
            )
            delivery.accept(ctx, detections, batch)
            if ctx.frame_index == 7:
                yield delivery.view(ctx, round(ctx.timestamp_ms))
                yield delivery.view(
                    replace(ctx, timestamp_ms=round(ctx.timestamp_ms)), ctx.timestamp_ms
                )
            yield delivery.view(ctx, ctx.timestamp_ms)
            if ctx.frame_index == 5:
                yield delivery.view(ctx, ctx.timestamp_ms + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role1-zip", help="RoadEye_TTC_Role1_Final_Handoff.zip")
    archive = parser.parse_args().role1_zip
    if archive:
        views = camera_views(archive)
    else:
        views = (view for step in (1, 100) for view in controlled_views(step))
    for view in views:
        print(json.dumps(view, allow_nan=False))


if __name__ == "__main__":
    main()
