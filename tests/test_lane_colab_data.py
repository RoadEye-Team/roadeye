import unittest

import numpy as np

from scripts.prepare_lane_colab import assign_lane_slots, intersections, lane_targets, stratified


class ColabLaneDataTest(unittest.TestCase):
    def test_interpolation_keeps_unobserved_gap(self):
        segments = [
            np.array([[20, 20], [30, 30]]),
            np.array([[40, 40], [50, 50]]),
        ]
        anchors = np.array([25, 35, 45])
        np.testing.assert_array_equal(
            intersections(segments, anchors, axis=1, bounds=(100, 100)),
            [25, -1, 45],
        )

    def test_two_inner_slots_are_in_roadeye_order(self):
        annotation = {"category_id": 371, "image_id": "frame"}
        data = {
            "categories": [{"id": 371, "supercategory": "roadlane"}],
            "annotations": [
                annotation | {"polyline": [[80, 95, 80, 45]]},
                annotation | {"polyline": [[20, 95, 20, 45]]},
            ],
        }
        row, col, slots = lane_targets(data, {"id": "frame"}, width=100, height=100)
        self.assertEqual(np.asarray(row).shape, (72, 4))
        self.assertEqual(np.asarray(col).shape, (81, 4))
        self.assertEqual(slots[0], [])
        self.assertEqual(slots[1][0][0][0], 20)
        self.assertEqual(slots[2][0][0][0], 80)
        self.assertEqual(slots[3], [])

    def test_stratified_half_is_independent_of_input_order(self):
        records = [
            {"id": f"sample-{i}", "group": ["night" if i < 4 else "light"]}
            for i in range(10)
        ]
        chosen = stratified(records, 5)
        self.assertEqual(chosen, stratified(list(reversed(records)), 5))
        self.assertEqual(sum(row["group"] == ["night"] for row in chosen), 2)

    def test_short_ego_and_outer_boundaries_do_not_need_to_reach_bottom(self):
        outer_left = [np.array([[390, 530], [30, 800]])]
        ego_left = [np.array([[495, 540], [425, 695]])]
        ego_right = [np.array([[550, 530], [720, 970]])]
        adjacent_stroke = [np.array([[559, 530], [750, 970]])]
        outer_right = [np.array([[600, 530], [980, 790]])]
        slots = assign_lane_slots(
            [outer_left, ego_left, ego_right, adjacent_stroke, outer_right],
            (1000, 1000),
        )
        for actual, expected in zip(
            slots, (outer_left, ego_left, ego_right, outer_right), strict=True
        ):
            self.assertIs(actual, expected)
