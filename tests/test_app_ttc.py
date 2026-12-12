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
    def test_labels(self):
        from roadeye.app.render import _ttc_text

        self.assertEqual(
            _ttc_text({"ttc_s": 1.14, "ttc_speed_source": "warning"}), " TTC 1.1s"
        )
        self.assertEqual(
            _ttc_text({"ttc_s": 1.14, "ttc_speed_source": "diagnostic"}),
            " TTC~1.1s",
        )

        def label(reason, in_path=True):
            return _ttc_text({"in_path": in_path, "ttc_s": None, "ttc_reason": reason})

        for reason in ("warming_up", "missing_range", "inconsistent_range"):
            self.assertEqual(label(reason), " TTC: insufficient motion data")
        for reason in ("stale", "tracking_clock_unavailable"):
            self.assertEqual(label(reason), " TTC: no valid time")
        self.assertEqual(label("not_closing"), " TTC inf (no closure)")
        self.assertEqual(label("no_previous_observation"), " TTC: first sample")
        self.assertEqual(label("unverified_match"), " TTC: no visual match")
        self.assertEqual(label("stale", in_path=False), "")
        # TTC를 쓰지 않는 모드는 판정 대기(TTC?)로 표시하지 않는다
        self.assertEqual(
            _ttc_text(
                {"in_path": True, "ttc_s": None, "ttc_reason": "tracker_without_ttc"}
            ),
            "",
        )


if __name__ == "__main__":
    unittest.main()
