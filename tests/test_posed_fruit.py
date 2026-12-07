import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

from tools import posed_fruit as posed


def camera_record(camera_id=4, model=1, size=(96, 64)):
    params = (80.0, 82.0, 48.0, 32.0) if model != 0 else (80.0, 48.0, 32.0)
    return struct.pack("<IiQQ" + "d" * len(params), camera_id, model, *size, *params)


def image_record(image_id, name, points=(), camera_id=4,
                 pose=(1, 0, 0, 0, 1, 2, 3)):
    return (struct.pack("<I7dI", image_id, *pose, camera_id) + name.encode() + b"\0"
            + struct.pack("<Q", len(points))
            + b"".join(struct.pack("<ddQ", *point) for point in points))


def records(*items):
    return struct.pack("<Q", len(items)) + b"".join(items)


def rectangle(x1, y1, x2, y2):
    return np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=np.float32)


def observation(index, image_id, landmarks=(), polygon=None):
    return posed.Observation(index, image_id, 0, 0.9, polygon, dict.fromkeys(landmarks))


class ParsingTests(unittest.TestCase):
    def test_camera_and_image_parsing_and_pose(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            cameras_path = path / "cameras.bin"
            cameras_path.write_bytes(records(camera_record(), camera_record(7, 0)))
            cameras = posed.read_cameras(cameras_path)
            self.assertEqual(cameras[4], posed.Camera("PINHOLE", 96, 64, (80, 82, 48, 32)))
            self.assertEqual(cameras[7], posed.Camera("SIMPLE_PINHOLE", 96, 64, (80, 48, 32)))

            images_path = path / "images.bin"
            half = 2 ** -0.5
            images_path.write_bytes(records(
                image_record(400, "z.jpg"),
                image_record(15, "nested/é.jpg", [(10.5, 22.5, 2**63 + 7), (1.5, 2.5, 2**64 - 1)],
                             pose=(half, 0, 0, half, 1, 2, 3)),
            ))
            first, second = posed.read_images(images_path, cameras)
            self.assertEqual((first.name, second.image_id), ("nested/é.jpg", 400))
            np.testing.assert_allclose(first.pose()["camera_center_world"], [-2, 1, -3])
            with images_path.open("rb") as stream:
                stream.seek(first.feature_offset)
                features = np.fromfile(stream, dtype=posed.FEATURE, count=first.feature_count)
            self.assertEqual(features["id"].tolist(), [2**63 + 7, 2**64 - 1])
            np.testing.assert_array_equal(features["xy"][0], [10.5, 22.5])
        self.assertEqual(posed.sample_indices(10, 4), [0, 3, 6, 9])
        self.assertEqual(posed.sample_indices(10, 1), [4])
        self.assertEqual(posed.sample_indices(2, 36), [0, 1])

    def test_bad_binary_content(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.bin"
            path.write_bytes(records(camera_record(model=2)))
            with self.assertRaisesRegex(ValueError, "expected undistorted"):
                posed.read_cameras(path)
            path.write_bytes(records(camera_record())[:-1])
            with self.assertRaisesRegex(ValueError, "truncated"):
                posed.read_cameras(path)
            cameras = {4: posed.Camera("PINHOLE", 96, 64, (80, 82, 48, 32))}
            valid = image_record(2, "frame.png", [(4, 5, 11)])
            for data, error in [
                (struct.pack("<Q", 2**64 - 1), "truncated"),
                (records(valid[:-1]), "truncated"),
                (records(image_record(2, "frame.png")[:-8] + struct.pack("<Q", 2**64 - 1)), "truncated"),
                (records(image_record(2, "frame.png", camera_id=6)), "Invalid or duplicate"),
                (records(image_record(2, "../other.png")), "Invalid or duplicate"),
                (records(valid, valid), "Invalid or duplicate"),
                (records(valid) + b"x", "unexpected bytes"),
            ]:
                with self.subTest(error=error, length=len(data)):
                    path.write_bytes(data)
                    with self.assertRaisesRegex(ValueError, error):
                        posed.read_images(path, cameras)


class AssociationTests(unittest.TestCase):
    def test_landmark_assignment_requires_unique_interior_and_id(self):
        items = [observation(0, 1, polygon=rectangle(0, 0, 20, 20)),
                 observation(1, 1, polygon=rectangle(12, 0, 30, 20))]
        features = np.array([
            ((6.5, 6.5), 1), ((24.5, 6.5), 2), ((16.5, 5.5), 3),
            ((11.75, 5.5), 4), ((4.5, 0.5), 5), ((35.5, 5.5), 6),
            ((5.5, 7.5), 7), ((25.5, 7.5), 7), ((5.5, 7.5), 2**64 - 1),
            ((float("nan"), 0), 8), ((200, 0), 9),
        ], dtype=posed.FEATURE)
        stats = posed.assign_landmarks(features, items, 96, 64)
        self.assertEqual([item.landmarks for item in items], [{1: [6, 6]}, {2: [24, 6]}])
        self.assertEqual(stats, {
            "features": 11, "without_3d_id": 1, "duplicate_id_features": 2,
            "invalid_position_features": 2, "outside_polygons": 1,
            "near_polygon_boundary": 1, "ambiguous_polygon": 2, "assigned_landmarks": 2,
        })

    def test_pair_thresholds_and_competing_observations(self):
        cases = [
            ([observation(0, 1, [1, 2]), observation(1, 2, [1, 2])],
             ["insufficient_shared_landmarks"]),
            ([observation(0, 1, range(1, 11)), observation(1, 2, [1, 2, 3])],
             ["low_landmark_overlap"]),
            ([observation(0, 1, range(1, 7)), observation(1, 2, [1, 2, 3]),
              observation(2, 2, [4, 5, 6])],
             ["ambiguous_alternative", "ambiguous_alternative"]),
            ([observation(0, 1, range(1, 6)), observation(1, 2, [1, 2, 3]),
              observation(2, 2, [4, 5])],
             ["ambiguous_alternative", "insufficient_shared_landmarks"]),
        ]
        for items, statuses in cases:
            with self.subTest(statuses=statuses):
                edges = posed.pair_evidence(items)
                self.assertEqual([edge["pair_status"] for edge in edges], statuses)
                self.assertEqual(posed.cluster(items, edges), ([], []))
        self.assertEqual(edges[0]["strongest_alternatives"][0],
                         {"observation_id": 2, "shared_count": 2})

    def test_transitive_group_records_edge_and_group_support(self):
        items = [observation(0, 1, [1, 2, 3]), observation(1, 2, range(1, 7)),
                 observation(2, 3, [4, 5, 6]), observation(3, 4)]
        edges = posed.pair_evidence(items)
        groups, conflicts = posed.cluster(items, edges)
        self.assertEqual(conflicts, [])
        self.assertEqual([edge["group_status"] for edge in edges], ["included", "included"])
        self.assertEqual(groups, [{
            "group_id": 1, "observations": [0, 1, 2], "view_count": 3, "edge_ids": [0, 1],
            "shared_landmark_ids": list(range(1, 7)), "common_to_all_views_landmark_ids": [],
            "minimum_edge_shared_count": 3, "minimum_edge_jaccard": 0.5,
        }])

    def test_transitive_frame_conflict_is_withheld(self):
        items = [observation(0, 1, range(1, 4)), observation(1, 2, range(1, 7)),
                 observation(2, 3, range(3, 11)), observation(3, 1, range(7, 11)),
                 observation(4, 1, [11, 12, 13]), observation(5, 4, [11, 12, 13])]
        edges = posed.pair_evidence(items)
        groups, conflicts = posed.cluster(items, edges)
        self.assertEqual([group["observations"] for group in groups], [[4, 5]])
        self.assertEqual(conflicts, [{
            "observations": [0, 1, 2, 3], "proposed_edge_ids": [0, 2, 3],
            "repeated_image_ids": [1], "veto_edge_ids": [],
        }])
        self.assertEqual([edge["group_status"] for edge in edges], [
            "withheld_conflicting_component", None, "withheld_conflicting_component",
            "withheld_conflicting_component", "included",
        ])

    def test_rejected_pair_cannot_be_joined_through_another_view(self):
        items = [observation(0, 1, [1, 2, 3, 4, 5, 11, 12, 13]),
                 observation(1, 2, range(1, 11)), observation(2, 3, range(6, 14))]
        edges = posed.pair_evidence(items)
        self.assertEqual([edge["pair_status"] for edge in edges],
                         ["proposed", "low_landmark_overlap", "proposed"])
        groups, conflicts = posed.cluster(items, edges)
        self.assertEqual(groups, [])
        self.assertEqual(conflicts[0]["veto_edge_ids"], [1])


class SyntheticSceneTests(unittest.TestCase):
    def test_cpu_pipeline_writes_group_crops_and_unmatched_observations(self):
        class Boxes(SimpleNamespace):
            def __len__(self):
                return len(self.cls)

        class Segmenter:
            def predict(self, pixels, **kwargs):
                calls.append(kwargs)
                self.assert_image(pixels)
                boxes = Boxes(cls=np.array([0, 0, 1, 0]), conf=np.array([.9, .8, .9, .1]))
                return [SimpleNamespace(boxes=boxes, masks=SimpleNamespace(xy=[
                    rectangle(3, 3, 35, 35), rectangle(45, 3, 75, 35),
                    rectangle(3, 3, 35, 35), rectangle(3, 3, 35, 35)
                ]))]

            @staticmethod
            def assert_image(pixels):
                if pixels.shape != (64, 96, 3):
                    raise AssertionError(f"Unexpected inference image shape {pixels.shape}")

        calls = []
        with TemporaryDirectory() as folder:
            base = Path(folder)
            scene = base / "orange_tennis_f2"
            sparse = scene / "sparse" / "0"
            sparse.mkdir(parents=True)
            images = scene / "images"
            images.mkdir()
            (sparse / "cameras.bin").write_bytes(records(camera_record()))
            # The middle registered image is unsampled and the extra PNG is unregistered.
            for name in ("a.png", "y.png", "unregistered.png"):
                self.assertTrue(cv.imwrite(str(images / name), np.full((64, 96, 3), 90, dtype=np.uint8)))
            points = [(8.5, 8.5, 1), (15.5, 10.5, 2), (20.5, 20.5, 3)]
            (sparse / "images.bin").write_bytes(records(
                image_record(9, "y.png", points + [(52.5, 10.5, 5)]),
                image_record(3, "middle.png"),
                image_record(12, "a.png", points + [(52.5, 10.5, 4)]),
            ))
            model = base / "local.pt"
            model.touch()
            args = argparse.Namespace(scene=scene, model=model, output=base / "output",
                                      device="cpu", conf=0.4, max_images=2)
            counts = posed.run(args, model_factory=lambda _: Segmenter())
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(call["device"] == "cpu" and call["classes"] == [0] for call in calls))
            self.assertEqual(counts["candidate_multi_view_groups"], 1)
            self.assertEqual(counts["unmatched_singleton_observations"], 2)
            self.assertEqual(counts["registered_images"], 3)
            report = json.loads((args.output / "summary.json").read_text())
            self.assertEqual([sample["filename"] for sample in report["samples"]], ["a.png", "y.png"])
            self.assertEqual(report["unmatched_observation_ids"], [1, 3])
            self.assertEqual(report["edges"][0]["shared_landmark_ids"], [1, 2, 3])
            group, = report["candidate_groups"]
            self.assertEqual(group["observations"], [0, 2])
            self.assertEqual(group["common_to_all_views_landmark_ids"], [1, 2, 3])
            self.assertEqual(group["crop_observations"], [0, 2])
            crop = cv.imread(str(args.output / group["crop"]))
            self.assertEqual(crop.shape, (282, 600, 3))
            with self.assertRaises(FileExistsError):
                posed.run(args, model_factory=lambda _: self.fail("nonfresh output should fail early"))
            args.output = base / "another-output"
            self.assertTrue(cv.imwrite(str(images / "a.png"), np.zeros((63, 96, 3), dtype=np.uint8)))
            with self.assertRaisesRegex(ValueError, "expected undistorted size"):
                posed.run(args, model_factory=lambda _: Segmenter())
            self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
