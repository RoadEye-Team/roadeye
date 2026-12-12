import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from roadeye.app.cases import STALE_TRACK_FRAMES, CaseCollector

CANVAS = np.zeros((20, 30, 3), dtype=np.uint8)


def record(index, *, path_ok=True, error=False, objects=()):
    """objects: (track_id, display) 목록"""
    return {
        "video_id": "clip.mp4",
        "frame_index": index,
        "timestamp_ms": index * 40.0,
        "detector_status": "error" if error else "ok",
        "path": {
            "status": "ok" if path_ok else "unavailable",
            "reason": None if path_ok else "no_lane_detected",
        },
        "detections": [
            {
                "class_name": "vehicle",
                "track_id": track_id,
                "in_path": display != "out_of_path",
                "display": display,
            }
            for track_id, display in objects
        ],
    }


class CaseCollectorTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def collect(self, records, **kwargs):
        collector = CaseCollector(self.out, "clip.mp4", **kwargs)
        for item in records:
            collector.observe(item, CANVAS)
        counts = collector.close()
        rows = [
            json.loads(line)
            for line in (self.out / "cases.jsonl").read_text("utf-8").splitlines()
        ]
        return counts, rows

    def test_clean_video_has_empty_case_list(self):
        counts, rows = self.collect(
            [record(i, objects=[(1, "in_path")]) for i in range(5)]
        )
        self.assertEqual((counts, rows), ({}, []))
        self.assertFalse((self.out / "cases").exists())

    def test_path_failure_becomes_one_segment_with_first_frame_capture(self):
        records = [record(i, path_ok=i not in (2, 3, 4)) for i in range(7)]
        counts, rows = self.collect(records)
        self.assertEqual(counts, {"path_unavailable": 1})
        case = rows[0]
        self.assertEqual(
            (case["start_frame"], case["end_frame"], case["frames"]), (2, 4, 3)
        )
        self.assertEqual((case["start_ms"], case["end_ms"]), (80.0, 160.0))
        self.assertEqual(
            case["detail"], {"reason": "no_lane_detected", "fallback": False}
        )
        self.assertEqual(case["capture"], "cases/path_unavailable_000002.jpg")
        self.assertTrue((self.out / case["capture"]).is_file())

    def test_segment_still_open_at_end_is_closed(self):
        counts, rows = self.collect(
            [record(0), record(1, error=True), record(2, error=True)]
        )
        self.assertEqual(counts, {"detector_error": 1})
        self.assertEqual((rows[0]["start_frame"], rows[0]["end_frame"]), (1, 2))

    def test_track_that_disappears_and_returns_is_a_detection_gap(self):
        records = [
            record(0, objects=[(7, "in_path"), (8, "out_of_path")]),
            record(1, objects=[(8, "out_of_path")]),
            record(2, objects=[(8, "out_of_path")]),
            record(3, objects=[(7, "in_path"), (8, "out_of_path")]),
        ]
        counts, rows = self.collect(records)
        self.assertEqual(counts, {"detection_gap": 1})
        gap = rows[0]
        self.assertEqual((gap["start_frame"], gap["end_frame"]), (0, 3))
        self.assertEqual(gap["detail"]["track_id"], 7)
        self.assertEqual(gap["detail"]["missing_frames"], 2)
        self.assertEqual(gap["capture"], "cases/detection_gap_000003.jpg")

    def test_out_of_path_gap_is_listed_without_capture(self):
        records = [
            record(0, objects=[(5, "out_of_path")]),
            record(1),
            record(2, objects=[(5, "out_of_path")]),
        ]
        counts, rows = self.collect(records)
        self.assertEqual(counts, {"detection_gap": 1})
        self.assertIsNone(rows[0]["capture"])
        self.assertFalse(rows[0]["detail"]["in_path"])
        self.assertFalse((self.out / "cases").exists())

    def test_risk_warning_segment_from_display(self):
        records = [
            record(0, objects=[(1, "in_path")]),
            record(1, objects=[(1, "caution")]),
            record(2, objects=[(1, "danger")]),
            record(3, objects=[(1, "in_path")]),
        ]
        counts, rows = self.collect(records)
        self.assertEqual(counts, {"risk_warning": 1})
        self.assertEqual((rows[0]["start_frame"], rows[0]["end_frame"]), (1, 2))
        self.assertEqual(rows[0]["detail"]["track_ids"], [1])
        self.assertEqual(rows[0]["detail"]["speed_sources"], [None])

    def test_risk_warning_keeps_speed_source(self):
        warn = record(0, objects=[(3, "danger")])
        warn["detections"][0].update(
            risk="high", ttc_s=1.1, ttc_speed_source="diagnostic"
        )
        _counts, rows = self.collect([warn, record(1)])
        self.assertEqual(
            rows[0]["detail"],
            {
                "track_ids": [3],
                "risks": ["high"],
                "ttc_s": [1.1],
                "speed_sources": ["diagnostic"],
            },
        )

    def test_tracking_error_is_its_own_segment(self):
        broken = record(1)
        broken.update(tracking_status="error", tracking_error="ValueError: bad_token")
        counts, rows = self.collect([record(0), broken, record(2)])
        self.assertEqual(counts, {"tracking_error": 1})
        self.assertEqual(rows[0]["detail"], {"error": "ValueError: bad_token"})

    def test_capture_limit_keeps_all_cases_in_list(self):
        records = [record(i, error=i % 2 == 1) for i in range(8)]
        counts, rows = self.collect(records, max_captures=2)
        self.assertEqual(counts, {"detector_error": 4})
        self.assertEqual(
            [r["capture"] is not None for r in rows], [True, True, False, False]
        )
        self.assertEqual(len(list((self.out / "cases").iterdir())), 2)

    def test_two_gaps_in_same_frame_share_one_capture(self):
        # ID 1·2가 같은 프레임에 다시 나타나도 사진 1장, 상한도 1장만 차감
        records = [
            record(0, objects=[(1, "in_path"), (2, "in_path")]),
            record(1),
            record(2, objects=[(1, "in_path"), (2, "in_path")]),
            record(3),
            record(4, objects=[(1, "in_path")]),
        ]
        counts, rows = self.collect(records, max_captures=2)
        self.assertEqual(counts, {"detection_gap": 3})
        self.assertEqual(
            [r["capture"] for r in rows],
            [
                "cases/detection_gap_000002.jpg",
                "cases/detection_gap_000002.jpg",
                "cases/detection_gap_000004.jpg",
            ],
        )

    def test_capture_write_failure_does_not_stop_collection(self):
        records = [record(0), record(1, error=True), record(2)]
        with (
            patch("roadeye.app.cases.write_image", side_effect=OSError("disk full")),
            self.assertLogs("roadeye.app.cases", "WARNING"),
        ):
            counts, rows = self.collect(records)
        self.assertEqual(counts, {"detector_error": 1})
        self.assertIsNone(rows[0]["capture"])

    def test_long_unseen_tracks_are_forgotten(self):
        collector = CaseCollector(self.out, "clip.mp4")
        collector.observe(record(0, objects=[(9, "in_path")]), CANVAS)
        collector.observe(record(STALE_TRACK_FRAMES * 2), CANVAS)
        self.assertEqual(collector._last_seen, {})
        collector.observe(
            record(STALE_TRACK_FRAMES * 2 + 1, objects=[(9, "in_path")]), CANVAS
        )
        self.assertEqual(collector.close(), {})


if __name__ == "__main__":
    unittest.main()
