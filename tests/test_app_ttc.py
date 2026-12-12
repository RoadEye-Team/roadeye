import unittest

from roadeye.app.ttc import TtcConfig, assess_ttc


def ttc(**kwargs):
    values = {"in_path": True, "distance_m": 20.0, "closing_speed_mps": None}
    values.update(kwargs)
    return assess_ttc(**values)


class TtcPolicyTests(unittest.TestCase):
    def test_thresholds_follow_team_agreement(self):
        # 20 m에서 접근속도별 TTC: 25 m/s → 0.8 s, 10 → 2.0, 15.4 → 1.299, 15.38 → 1.300
        self.assertEqual(ttc(closing_speed_mps=25.0).risk, "high")
        self.assertEqual(ttc(closing_speed_mps=20 / 1.29).risk, "high")
        self.assertEqual(ttc(closing_speed_mps=20 / 1.3).risk, "caution")
        self.assertEqual(ttc(closing_speed_mps=20 / 1.99).risk, "caution")
        # 2초는 주황이 아니다 (1.3초 이상 2초 미만)
        result = ttc(closing_speed_mps=10.0)
        self.assertAlmostEqual(result.ttc_s, 2.0)
        self.assertIsNone(result.risk)
        self.assertIsNone(result.reason)
        self.assertEqual(result.speed_source, "warning")

    def test_only_objects_in_path_are_assessed(self):
        for in_path in (False, None):
            result = ttc(in_path=in_path, closing_speed_mps=25.0)
            self.assertEqual((result.risk, result.ttc_s), (None, None))
            self.assertEqual(result.reason, "not_in_path")

    def test_missing_speed_keeps_green_and_records_reason(self):
        result = ttc(unavailable_reason="warming_up")
        self.assertEqual((result.ttc_s, result.risk), (None, None))
        self.assertEqual(result.reason, "warming_up")
        self.assertEqual(ttc().reason, "no_speed")

    def test_missing_distance(self):
        result = ttc(distance_m=None, closing_speed_mps=5.0)
        self.assertEqual(
            (result.ttc_s, result.risk, result.reason), (None, None, "no_distance")
        )

    def test_receding_or_steady_is_not_a_risk(self):
        for speed in (0.0, -3.0):
            result = ttc(closing_speed_mps=speed)
            self.assertEqual((result.ttc_s, result.risk), (None, None))
            self.assertEqual(result.reason, "not_closing")

    def test_diagnostic_speed_only_when_enabled(self):
        # 실제 영상: 경고용 속도는 null, 진단용만 있음
        off = ttc(closing_speed_mps=None, diagnostic_closing_speed_mps=25.0)
        self.assertEqual((off.risk, off.reason), (None, "no_speed"))
        on = ttc(
            closing_speed_mps=None,
            diagnostic_closing_speed_mps=25.0,
            config=TtcConfig(use_diagnostic_speed=True),
        )
        self.assertEqual((on.risk, on.speed_source), ("high", "diagnostic"))
        self.assertAlmostEqual(on.ttc_s, 0.8)

    def test_warning_speed_preferred_over_diagnostic(self):
        result = ttc(
            closing_speed_mps=5.0,
            diagnostic_closing_speed_mps=25.0,
            config=TtcConfig(use_diagnostic_speed=True),
        )
        self.assertEqual(result.speed_source, "warning")
        self.assertAlmostEqual(result.ttc_s, 4.0)

    def test_thresholds_validated(self):
        with self.assertRaises(ValueError):
            TtcConfig(high_s=2.0, caution_s=1.3)


class TtcLabelTests(unittest.TestCase):
    def test_no_track_renders_ttc_above_class_and_confidence(self):
        from unittest.mock import patch

        import numpy as np

        from roadeye.app.render import render_frame

        obj = dict(
            class_name="vehicle",
            confidence=0.93,
            track_id=7,
            bbox_xyxy=[30, 60, 90, 90],
            ttc_s=1.4,
        )
        record = {"frame_index": 0, "detections": [obj, {**obj, "ttc_s": None}]}
        with patch("roadeye.app.render._label") as draw:
            render_frame(
                np.zeros((100, 200, 3), dtype=np.uint8), record, show_track_id=False
            )
        self.assertEqual(draw.call_args_list[0].args[1], "TTC: 1.4s\nV: 93%")
        self.assertEqual(draw.call_args_list[1].args[1], "V: 93%")

    def test_image_estimates_use_existing_label_formats(self):
        from roadeye.app.render import _ttc_text

        obj = {"in_path": True, "ttc_reason": "missing_range"}
        for source in ("image_expansion", "box_expansion"):
            self.assertEqual(
                _ttc_text({**obj, "ttc_speed_source": source, "ttc_s": 1.42}),
                "TTC: 1.4s",
            )
        for status, expected in (
            ("no_previous_observation", "TTC: ..."),
            ("unverified_match", "TTC: N/A"),
            ("receding", "TTC: N/A"),
            ("no_measurable_closure", "TTC: N/A"),
        ):
            with self.subTest(status=status):
                self.assertEqual(
                    _ttc_text({**obj, "image_ttc_status": status}), expected
                )

    def test_metric_and_image_status_together(self):
        from roadeye.app.render import _ttc_text

        for reason, image_status, expected in (
            ("warming_up", "unresolved_motion", "TTC: ..."),
            ("warming_up", "receding", "TTC: N/A"),
            ("distance_size_mismatch", "no_previous_observation", "TTC: N/A"),
            ("stale", "no_previous_observation", "TTC: N/A"),
        ):
            with self.subTest(reason=reason, image_status=image_status):
                obj = dict(
                    in_path=True, ttc_reason=reason, image_ttc_status=image_status
                )
                self.assertEqual(_ttc_text(obj), expected)

    def test_labels(self):
        from roadeye.app.render import _ttc_text

        self.assertEqual(
            _ttc_text({"ttc_s": 1.14, "ttc_speed_source": "warning"}), "TTC: 1.1s"
        )
        self.assertEqual(
            _ttc_text({"ttc_s": 1.14, "ttc_speed_source": "diagnostic"}),
            "TTC: 1.1s",
        )

        def label(reason, in_path=True):
            return _ttc_text({"in_path": in_path, "ttc_s": None, "ttc_reason": reason})

        # 추적 시작 직후는 대기, 측정했지만 쓸 수 없으면 N/A
        self.assertEqual(label("warming_up"), "TTC: ...")
        for reason in (
            "stale",
            "inconsistent_range",
            "distance_size_mismatch",
            "tracking_clock_unavailable",
        ):
            self.assertEqual(label(reason), "TTC: N/A", reason)
        # 접근하지 않거나 계산에 필요한 입력이 없으면 N/A
        for reason in ("not_closing", "no_distance", "missing_range", "estimate_only"):
            self.assertEqual(label(reason), "TTC: N/A", reason)
        # 경로 밖이면 사유와 상관없이 표시 없음
        self.assertEqual(label("stale", in_path=False), "")
        self.assertEqual(
            _ttc_text({"in_path": False, "ttc_s": None, "ttc_reason": "not_in_path"}),
            "",
        )
        self.assertEqual(_ttc_text({"in_path": True, "ttc_s": None}), "TTC: N/A")
        # TTC를 쓰지 않는 모드는 판정 대기(TTC?)로 표시하지 않는다
        self.assertEqual(
            _ttc_text(
                {"in_path": True, "ttc_s": None, "ttc_reason": "tracker_without_ttc"}
            ),
            "",
        )


if __name__ == "__main__":
    unittest.main()
