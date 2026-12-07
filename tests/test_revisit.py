import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

from tools import revisit


def textured_image():
    rng = np.random.default_rng(413)
    image = np.full((360, 480, 3), 30, dtype=np.uint8)
    for x, y in rng.integers([15, 15], [465, 345], size=(380, 2)):
        color = tuple(map(int, rng.integers(65, 255, size=3)))
        cv.circle(image, (int(x), int(y)), int(rng.integers(2, 9)), color, -1)
    cv.putText(image, "M6 sample", (80, 190), cv.FONT_HERSHEY_SIMPLEX,
               1.6, (230, 230, 230), 2, cv.LINE_AA)
    return image


def projective_fixture():
    image = textured_image()
    matrix = np.array([[0.99, 0.022, 10.0], [-0.015, 1.01, 5.0], [0.00006, -0.00004, 1.0]])
    return image, cv.warpPerspective(image, matrix, (480, 360)), matrix


class RevisitTests(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(1)
        cv.ocl.setUseOpenCL(False)
        cv.setRNGSeed(0)

    def test_sampling_grid_cap_and_low_fps(self):
        self.assertEqual(revisit.sample_indices(301, 10, 5, 8), [0, 50, 100, 150, 200, 250, 300])
        self.assertEqual(revisit.sample_indices(301, 10, 5, 4), [0, 100, 200, 300])
        self.assertEqual(revisit.sample_indices(30, 1, 2.5, 3), [0, 15, 29])
        self.assertEqual(revisit.sample_indices(4, 0.1, 0.5, 8), [0, 1, 2, 3])
        self.assertEqual(revisit.sample_indices(1, 30, 5, 8), [0])

    def test_orb_and_sift_recover_known_projective_mapping(self):
        image_a, image_b, expected = projective_fixture()
        probes = np.array([[90, 85], [390, 80], [240, 175], [90, 285], [390, 285]])
        for feature in ("orb", "sift"):
            with self.subTest(feature=feature):
                if feature == "orb":
                    detector, norm = cv.ORB_create(nfeatures=800), cv.NORM_HAMMING
                else:
                    if not hasattr(cv, "SIFT_create"):
                        self.skipTest("OpenCV build lacks SIFT")
                    detector, norm = cv.SIFT_create(nfeatures=800), cv.NORM_L2
                a = revisit.extract(0, image_a, detector, 800)
                b = revisit.extract(300, image_b, detector, 800)
                report = revisit.evaluate_pair(a, b, 10, cv.BFMatcher(norm)).report
                self.assertEqual(report["status"], "candidate", report)
                self.assertTrue(report["near_same_view"], report)
                self.assertGreater(min(report["inlier_coverage"]), 0.12)
                np.testing.assert_allclose(
                    revisit.project(probes, np.array(report["homography_source_to_target"])),
                    revisit.project(probes, expected),
                    atol=1.2,
                )

    def test_blank_and_ambiguous_descriptors_are_rejected(self):
        detector = cv.ORB_create()
        blank = revisit.extract(0, np.zeros((240, 320, 3), dtype=np.uint8), detector, 500)
        self.assertEqual(revisit.evaluate_pair(blank, blank, 1, cv.BFMatcher(cv.NORM_HAMMING))
                         .report["reason"], "insufficient_descriptors")
        keypoints = tuple(cv.KeyPoint(float(i), float(i), 1) for i in range(20))
        repeated = np.zeros((20, 32), dtype=np.uint8)
        a = revisit.Frame(0, (320, 240), keypoints, repeated)
        b = revisit.Frame(30, a.size, keypoints, repeated.copy())
        report = revisit.evaluate_pair(a, b, 1, cv.BFMatcher(cv.NORM_HAMMING)).report
        self.assertEqual(report["mutual_matches"], 0)
        self.assertEqual(report["reason"], "insufficient_distinct_matches")

    def controlled_pair(self, points, shift):
        descriptors = np.random.default_rng(675).integers(0, 256, size=(len(points), 32), dtype="uint8")
        a, b = (
            revisit.Frame(index, (480, 360),
                          tuple(cv.KeyPoint(float(x), float(y), 1) for x, y in locations),
                          descriptors.copy())
            for index, locations in ((0, points), (30, points + shift))
        )
        return revisit.evaluate_pair(a, b, 1, cv.BFMatcher(cv.NORM_HAMMING))

    def test_clustered_matches_fail_coverage(self):
        points = np.array([(x, y) for x in range(100, 130, 5) for y in range(100, 130, 5)])
        report = self.controlled_pair(points, [12, 9]).report
        self.assertEqual(report["inliers"], len(points))
        self.assertEqual(report["reason"], "low_inlier_coverage")

    def test_ransac_rejects_geometrically_inconsistent_mutual_matches(self):
        points = np.array([(x, y) for x in range(60, 420, 60) for y in range(60, 300, 45)])
        shift = np.tile([12, 9], (len(points), 1))
        shift[::4] = [-20, 50]
        report = self.controlled_pair(points, shift).report
        self.assertEqual(report["status"], "candidate")
        self.assertEqual(report["mutual_matches"], len(points))
        self.assertEqual(report["inliers"], len(points) - len(shift[::4]))
        self.assertLess(report["median_symmetric_error_px"], 0.01)

    def test_detection_matches_require_mutual_separation_and_local_support(self):
        points = np.array([(x, y) for x in range(60, 420, 60) for y in range(60, 300, 45)])
        pair = self.controlled_pair(points, [12, 9])
        self.assertTrue(pair.report["near_same_view"], pair.report)
        scale = np.array([479, 359])
        detections = {
            0: {k: np.array(p) / scale for k, p in {
                "good": [120, 120], "duplicate": [210, 140], "edge": [10, 10],
                "distant": [170, 260], "competing": [126, 120],
            }.items()},
            30: {k: np.array(p) / scale for k, p in {
                "good": [132, 129], "tie_a": [221, 149], "tie_b": [223, 149],
                "distant": [205, 269],
            }.items()},
        }
        association = revisit.associate([0, 30], pair, detections, 8, 30, 25)
        self.assertEqual(association["status"], "evaluated")
        [match] = association["correspondences"]
        self.assertEqual((match["source_id"], match["target_id"]), ("good", "good"))
        self.assertLess(match["symmetric_distance_px"], 0.01)
        reasons = {(r["frame_index"], r["detection_id"]): r["reason"]
                   for r in association["unmatched"]}
        self.assertEqual(reasons[(0, "duplicate")], "ambiguous_nearest_detection")
        self.assertEqual(reasons[(0, "edge")], "outside_inlier_support")
        self.assertEqual(reasons[(0, "distant")], "projected_distance_too_large")
        self.assertEqual(reasons[(0, "competing")], "no_unambiguous_mutual_match")

    def test_accepted_visual_pair_can_fail_detection_geometry_gate(self):
        points = np.array([(x, y) for x in range(60, 340, 50) for y in range(60, 300, 45)])
        pair = self.controlled_pair(points, [100, 0])
        self.assertEqual(pair.report["status"], "candidate")
        self.assertFalse(pair.report["near_same_view"])
        detections = {0: {"a": [0.5, 0.5]}, 30: {"b": [0.7, 0.5]}}
        result = revisit.associate([0, 30], pair, detections, 8, 30, 25)
        self.assertEqual(result["reason"], "geometry_not_near_same_view")
        self.assertEqual(result["correspondences"], [])
        self.assertEqual(revisit.associate([0, 30], None, detections, 8, 30, 25)["reason"],
                         "frame_not_available_in_sample")
        self.assertEqual(revisit.associate([0, 30], None, detections, 8, 20, 25)["reason"],
                         "gap_below_minimum")

    def test_box_csv_validation(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "detections.csv"
            header = "frame_index,detection_id,x1,y1,x2,y2\n"
            path.write_text(header + "0,apple,0.1,0.2,0.3,0.4\n")
            result = revisit.load_detections(path, [0, 30])
            np.testing.assert_allclose(result[0]["apple"], [0.2, 0.3])
            self.assertEqual(result[30], {})
            for row, reason in (
                ("0,apple,0.3,0.2,0.1,0.4\n", "positive width"),
                ("30,apple,nan,0.2,0.3,0.4\n", "finite"),
                ("3,apple,0.1,0.2,0.3,0.4\n", "outside --pair"),
                ("0,apple,0.1,0.2,0.3,0.4\n" * 2, "duplicate"),
            ):
                with self.subTest(row=row):
                    path.write_text(header + row)
                    with self.assertRaisesRegex(ValueError, reason):
                        revisit.load_detections(path, [0, 30])

    def test_cli_reports_reviewable_revisit_and_reproducible_association(self):
        image_a, image_b, matrix = projective_fixture()
        with TemporaryDirectory() as root:
            root = Path(root)
            video = root / "tour.avi"
            writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 1, (480, 360))
            if not writer.isOpened():
                self.skipTest("OpenCV build lacks an MJPEG video writer")
            try:
                for i in range(31):
                    image = {0: image_a, 25: image_b}.get(i)
                    writer.write(np.zeros_like(image_a) if image is None else image)
            finally:
                writer.release()
            a = np.array([[230, 170]])
            b = revisit.project(a, matrix)
            csv_path = root / "centers.csv"
            lines = ["frame_index,cx,cy"]
            for i, p in ((0, a[0]), (25, b[0])):
                x, y = p / [479, 359]
                lines.append(f"{i},{x},{y}")
            csv_path.write_text("\n".join(lines) + "\n")
            cli = Path(revisit.__file__).resolve()

            first, second = root / "first", root / "second"
            for directory in (first, second):
                completed = subprocess.run(
                    [sys.executable, str(cli), str(video), "--output-dir", str(directory),
                     "--pair", "0", "25", "--detections", str(csv_path), "--previews", "1",
                     "--max-side", "400"],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((first / "report.json").read_text())
            self.assertEqual(report, json.loads((second / "report.json").read_text()))
            self.assertEqual(report["schema_version"], 1)
            self.assertEqual([s["frame_index"] for s in report["samples"]], list(range(0, 31, 5)))
            self.assertEqual(report["samples"][0]["working_size"], [400, 300])
            self.assertEqual(report["summary"]["candidate_pairs"], 1)
            self.assertEqual(report["summary"]["pair_outcomes"]["insufficient_descriptors"], 2)
            for entry in report["pairs"]:
                self.assertGreaterEqual(entry["gap_seconds"], 25)
            [preview] = report["previews"]
            self.assertEqual(preview["frames"], [0, 25])
            self.assertIsNotNone(cv.imread(str(first / preview["file"])))
            [match] = report["association"]["correspondences"]
            self.assertEqual((match["source_id"], match["target_id"]), ("2", "3"))
            self.assertLess(match["symmetric_distance_px"], 2)


if __name__ == "__main__":
    unittest.main()
