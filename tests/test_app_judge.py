import unittest

import numpy as np

from roadeye.app.judge import (
    JudgeConfig,
    display_level,
    is_edge_cut,
    judge_in_path,
    point_in_polygon,
)
from roadeye.app.path_stub import NoPath, StaticPath

# 1920x1080 프레임의 사다리꼴 경로 (아래 576~1344, 위 883~1037)
POLYGON = [[576, 1080], [883, 670], [1037, 670], [1344, 1080]]
HW = (1080, 1920)


class PointInPolygonTests(unittest.TestCase):
    def test_inside_outside_and_boundary(self):
        self.assertTrue(point_in_polygon(960, 900, POLYGON))
        self.assertFalse(point_in_polygon(300, 900, POLYGON))
        self.assertFalse(point_in_polygon(960, 600, POLYGON))
        # 아래 변, 꼭짓점, 기울어진 변 위의 점은 경로 안으로 본다
        self.assertTrue(point_in_polygon(960, 1080, POLYGON))
        self.assertTrue(point_in_polygon(576, 1080, POLYGON))
        self.assertTrue(point_in_polygon(729.5, 875, POLYGON))

    def test_vertex_order_does_not_matter(self):
        reversed_polygon = list(reversed(POLYGON))
        for x, y in [(960, 900), (300, 900), (729.5, 875)]:
            self.assertEqual(
                point_in_polygon(x, y, POLYGON),
                point_in_polygon(x, y, reversed_polygon),
            )


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.config = JudgeConfig()

    def test_bottom_center_decides(self):
        # 박스 대부분이 경로 밖이어도 하단 중앙점이 안이면 경로 안
        self.assertEqual(
            judge_in_path([700, 700, 1000, 950], POLYGON, HW, self.config),
            (True, "inside"),
        )
        # 박스 위쪽이 경로에 걸쳐도 하단 중앙점이 밖이면 경로 밖
        self.assertEqual(
            judge_in_path([200, 600, 600, 900], POLYGON, HW, self.config),
            (False, "outside"),
        )

    def test_edge_cut_box_is_out_of_path(self):
        # 오른쪽 끝에 잘린 추월 차량: 하단 중앙점이 경로 안이어도 경로 밖
        bbox = [790, 700, 1885, 1075]
        self.assertTrue(point_in_polygon((790 + 1885) / 2, 1075, POLYGON))
        self.assertEqual(
            judge_in_path(bbox, POLYGON, HW, self.config), (False, "edge_cut")
        )
        self.assertTrue(is_edge_cut([10, 0, 500, 10], 1920, 40))
        self.assertTrue(is_edge_cut([1000, 0, 1880, 10], 1920, 40))
        self.assertFalse(is_edge_cut([41, 0, 1879, 10], 1920, 40))

    def test_box_touching_both_edges_is_not_cut(self):
        # 화면 폭을 다 덮는 바로 앞 객체는 잘린 옆 차로 객체가 아니다
        bbox = [5, 500, 1915, 1070]
        self.assertFalse(is_edge_cut(bbox, 1920, 40))
        self.assertEqual(
            judge_in_path(bbox, POLYGON, HW, self.config), (True, "inside")
        )

    def test_min_height(self):
        config = JudgeConfig(min_box_height_px=30)
        self.assertEqual(
            judge_in_path([950, 880, 970, 900], POLYGON, HW, config),
            (False, "too_small"),
        )
        self.assertEqual(
            judge_in_path([950, 870, 970, 900], POLYGON, HW, config), (True, "inside")
        )

    def test_hood_line_moves_reference_point(self):
        # 보닛 아래(경로 밖 폭)까지 내려온 박스는 보닛선 높이에서 판정한다
        polygon = [[900, 1000], [900, 600], [1020, 600], [1020, 1000]]
        bbox = [920, 700, 1000, 1070]
        self.assertEqual(
            judge_in_path(bbox, polygon, HW, self.config), (False, "outside")
        )
        hood = JudgeConfig(hood_y_ratio=0.9)
        self.assertEqual(judge_in_path(bbox, polygon, HW, hood), (True, "inside"))

    def test_path_unavailable(self):
        self.assertEqual(
            judge_in_path([10, 10, 50, 50], None, HW, self.config),
            (None, "path_unavailable"),
        )

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            JudgeConfig(edge_margin_px=-1)
        with self.assertRaises(ValueError):
            JudgeConfig(hood_y_ratio=1.5)


class DisplayTests(unittest.TestCase):
    def test_colors(self):
        self.assertEqual(display_level(False, None), "out_of_path")
        self.assertEqual(display_level(True, None), "in_path")
        self.assertEqual(display_level(True, "low"), "in_path")
        self.assertEqual(display_level(True, "caution"), "caution")
        self.assertEqual(display_level(True, "high"), "danger")
        # 판정할 경로가 없으면 회색 "경로 판정 불가"이고 위험 색도 덮어쓰지 않는다
        self.assertEqual(display_level(None, None), "path_unknown")
        self.assertEqual(display_level(None, "high"), "path_unknown")
        # 경로 밖 객체에는 위험 색을 덮어쓰지 않는다
        self.assertEqual(display_level(False, "high"), "out_of_path")


class PathStubTests(unittest.TestCase):
    def test_static_path_scales_to_frame(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        path = StaticPath([[0.25, 1.0], [0.5, 0.5], [0.75, 1.0]])
        result = path.estimate(frame, 0, 0.0)
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["reason"])
        self.assertEqual(result["path_polygon"], [[50, 100], [100, 50], [150, 100]])

    def test_static_path_validation(self):
        with self.assertRaises(ValueError):
            StaticPath([[0, 0], [1, 1]])
        with self.assertRaises(ValueError):
            StaticPath([[0, 0], [1, 1], [1.2, 0]])

    def test_no_path(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        result = NoPath().estimate(frame, 0, None)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["path_polygon"])


if __name__ == "__main__":
    unittest.main()
