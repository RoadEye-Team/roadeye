import unittest

from scripts.issue_19.compare import choose_model, choose_operating_point


class SelectionTests(unittest.TestCase):
    def test_common_metric_then_pedestrian_recall_then_latency(self):
        def result(ap, recall):
            return {
                "all": {
                    "map50_95": ap,
                    "classes": [{"class_name": "pedestrian", "recall": recall}],
                }
            }

        mac = {"summary": {"B0": {"p95_ms": 20}, "F1": {"p95_ms": 18}}}
        for second, winner in [
            (result(0.3, 0.1), "F1"),
            (result(0.1, 0.8), "B0"),
            (result(0.2, 0.3), "B0"),
            (result(0.2, 0.4), "F1"),
        ]:
            with self.subTest(second=second):
                self.assertEqual(
                    choose_model({"B0": result(0.2, 0.4), "F1": second}, mac), winner
                )

    def test_operating_point_preserves_selected_models_reference_recall(self):
        reference = {
            "model": "B0",
            "nms": 0.7,
            "conf": 0.25,
            "macro_f1": 0.50,
            "fp": 100,
            "pedestrian_recall": 0.4,
        }
        better = {**reference, "conf": 0.15, "macro_f1": 0.55}
        rows = [
            reference,
            better,
            {**better, "conf": 0.2, "fp": 110},
            {**better, "conf": 0.3, "macro_f1": 0.60, "pedestrian_recall": 0.3},
            {**reference, "model": "F1", "macro_f1": 0.95},
        ]
        self.assertEqual(choose_operating_point(rows, "B0"), better)
