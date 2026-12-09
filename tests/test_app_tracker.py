import unittest

from roadeye.app.tracker import ObjectTracker


def detection(bbox, confidence=0.9, class_id=0):
    return {
        "class_id": class_id,
        "class_name": "vehicle",
        "confidence": confidence,
        "bbox_xyxy": [float(v) for v in bbox],
    }


class TrackerTests(unittest.TestCase):
    def test_same_object_keeps_id_across_frames(self):
        tracker = ObjectTracker(frame_rate=15)
        ids = []
        for step in range(6):
            left = detection([100 + step * 4, 200, 180 + step * 4, 260])
            right = detection([600 - step * 3, 220, 700 - step * 3, 300])
            ids.append(tracker.assign([left, right]))
        # 첫 관측 뒤로는 두 객체가 서로 다른 고정 ID를 유지한다
        settled = ids[2:]
        self.assertTrue(
            all(row[0] is not None and row[1] is not None for row in settled)
        )
        self.assertEqual(len({row[0] for row in settled}), 1)
        self.assertEqual(len({row[1] for row in settled}), 1)
        self.assertNotEqual(settled[0][0], settled[0][1])

    def test_ids_follow_detection_order(self):
        tracker = ObjectTracker(frame_rate=15)
        a = detection([100, 200, 180, 260])
        b = detection([600, 220, 700, 300])
        for _ in range(3):
            first = tracker.assign([a, b])
        swapped = tracker.assign([b, a])
        self.assertEqual(swapped, [first[1], first[0]])

    def test_empty_and_low_confidence_frames(self):
        tracker = ObjectTracker(frame_rate=15)
        self.assertEqual(tracker.assign([]), [])
        # new_track_thresh(0.25)보다 낮은 박스는 새 추적을 만들지 않는다
        self.assertEqual(tracker.assign([detection([10, 10, 50, 50], 0.15)]), [None])

    def test_track_buffer_follows_fps(self):
        self.assertEqual(ObjectTracker(frame_rate=15).track_buffer, 15)
        self.assertEqual(ObjectTracker(frame_rate=30, lost_seconds=2).track_buffer, 60)
        self.assertEqual(ObjectTracker(frame_rate=15, track_buffer=5).track_buffer, 5)


if __name__ == "__main__":
    unittest.main()
