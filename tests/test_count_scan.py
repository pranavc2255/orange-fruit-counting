import unittest

import numpy as np

from tools.count_scan import Scan, assign, triangulate


class ScanTests(unittest.TestCase):
    def test_revisit_after_gap_and_cooccurring_neighbor(self):
        manager = Scan()
        K = np.array([[500., 0, 200], [0, 500, 100], [0, 0, 1]])
        def frame(i, camera_x, centers):
            P = K @ np.column_stack((np.eye(3), [-camera_x, 0., 0.]))
            boxes = []
            for x in centers:
                u = 200 + 500 * (x - camera_x) / 5
                boxes.append([u-12, 88, u+12, 112])
            return [d["id"] for d in manager.update(i, np.array(boxes).reshape(-1, 4), P)]
        for i in range(7):
            self.assertEqual(frame(i, .04*i, [0, .4]), [1, 2])
        for i in range(7, 11):
            frame(i, .1, [])
        self.assertEqual(frame(11, -.35, [.4, 0]), [2, 1])
        self.assertEqual(manager.relocalized, 2)

    def test_fixed_camera_cannot_triangulate(self):
        p = np.eye(3, 4)
        self.assertIsNone(triangulate([(p, np.array([4., 5.]), np.ones(2))] * 4))

    def test_assignment_prioritizes_two_distinct_matches(self):
        self.assertEqual(set(assign(np.array([[.99, .2], [.3, 0.]]))), {(0, 1), (1, 0)})
        self.assertEqual(assign(np.zeros((3, 0))), [])
