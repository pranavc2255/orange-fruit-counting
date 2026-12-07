import csv
import json
import tempfile
import unittest
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from tools.track_video import parse_args, source_timestamp, track_video


ROOT = Path(__file__).resolve().parents[1]
FRUIT = [8, 20, 26, 36, 0.9, 0]
TRUNK = [30, 20, 60, 60, 0.8, 1]


class Boxes:
    def __init__(self, rows, is_track=False):
        self.rows = rows
        self.is_track = is_track
        self.data = Mock()
        self.data.cpu.return_value.tolist.return_value = rows

    def __len__(self):
        return len(self.rows)


class TrackingTests(unittest.TestCase):
    def test_source_timestamps_and_fallback(self):
        self.assertEqual(source_timestamp(10, 1100, 10, None), (1.1, "decoder"))
        self.assertEqual(source_timestamp(11, 1250, 10, 1.1), (1.25, "decoder"))
        self.assertEqual(source_timestamp(12, 1250, 10, 1.25), (1.35, "fps_estimate"))
        self.assertEqual(source_timestamp(10, 0, 10, None), (1.0, "fps_estimate"))
        self.assertEqual(source_timestamp(0, 0, 10, None), (0.0, "decoder"))

    def test_clip_outputs_and_track_aggregation(self):
        fixtures = [
            ([FRUIT, FRUIT, TRUNK], [[8, 20, 26, 36, 7, 0.9, 0]]),
            ([TRUNK], None),
            ([FRUIT, FRUIT], [[8, 20, 26, 36, 7, 0.7, 0], [35, 20, 55, 35, 9, 0.6, 0]]),
        ]
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            directory = Path(temporary)
            source = directory / "source.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 96))
            try:
                self.assertTrue(writer.isOpened())
                for index in range(6):
                    writer.write(np.full((96, 320, 3), index * 20, dtype=np.uint8))
            finally:
                writer.release()
            model_file = directory / "local.pt"
            model_file.touch()
            base_args = [
                "--model", str(model_file), "--source", str(source), "--conf", "0.2", "--device", "cpu",
            ]
            output = directory / "clip"
            args = parse_args(base_args + [
                "--output", str(output), "--tracker", "bytetrack", "--start-frame", "2", "--frames", "3",
            ])

            model = Mock()
            device = Mock()
            device.__str__ = Mock(return_value="cuda:0")
            model.predictor = SimpleNamespace(trackers=[SimpleNamespace(args=SimpleNamespace(match_thresh=0.8, device=device))])
            remaining = iter(fixtures)

            def model_track(**options):
                self.assertTrue(options["persist"])
                self.assertEqual(options["tracker"], f"{args.tracker}.yaml")
                self.assertEqual(options["classes"], [0])
                self.assertEqual(options["device"], "cpu")
                self.assertEqual(options["imgsz"], 640)
                before, after = next(remaining)
                event, callback = model.add_callback.call_args.args
                self.assertEqual(event, "on_predict_postprocess_end")
                callback(SimpleNamespace(results=[SimpleNamespace(boxes=Boxes(before))]))
                boxes = Boxes(after, is_track=True) if after is not None else Boxes(before)
                return [SimpleNamespace(boxes=boxes)]

            model.track.side_effect = model_track
            summary = track_video(args, cv2, lambda _: model, "fake")
            self.assertEqual(summary, json.loads((output / "summary.json").read_text()))
            self.assertEqual(summary["stop_reason"], "frame_limit")
            self.assertEqual(summary["frames_processed"], 3)
            self.assertEqual(summary["diagnostic_track_id_count"], 2)
            self.assertEqual(summary["tracker_settings"], {"match_thresh": 0.8, "device": "cuda:0"})
            self.assertEqual(summary["visible_fruit_per_frame"], {"min": 0, "max": 2, "mean": 4 / 3})
            for call, intensity in zip(model.track.call_args_list, (40, 60, 80)):
                self.assertAlmostEqual(call.kwargs["source"].mean(), intensity, delta=5)

            def read_csv(name):
                with (output / name).open(newline="") as handle:
                    return list(csv.DictReader(handle))

            frames = read_csv("frames.csv")
            self.assertEqual([row["frame_index"] for row in frames], ["2", "3", "4"])
            for row, expected in zip(frames, (0.2, 0.3, 0.4)):
                self.assertAlmostEqual(float(row["timestamp_seconds"]), expected)
            self.assertEqual([row["visible_fruit"] for row in frames], ["2", "0", "2"])
            self.assertEqual([row["tracked_fruit"] for row in frames], ["1", "0", "2"])
            self.assertEqual([row["track_ids"] for row in frames], ["7", "", "7 9"])
            history = read_csv("track_history.csv")
            self.assertEqual([(row["frame_index"], row["track_id"]) for row in history],
                             [("2", "7"), ("4", "7"), ("4", "9")])
            first, second = read_csv("tracks.csv")
            self.assertEqual((first["track_id"], first["first_frame"], first["last_frame"],
                              first["observations"]), ("7", "2", "4", "2"))
            self.assertAlmostEqual(float(first["first_timestamp_seconds"]), 0.2)
            self.assertAlmostEqual(float(first["last_timestamp_seconds"]), 0.4)
            self.assertAlmostEqual(float(first["mean_confidence"]), 0.8)
            self.assertEqual((second["track_id"], second["observations"]), ("9", "1"))

            capture = cv2.VideoCapture(str(output / "annotated.mp4"))
            try:
                for _ in frames:
                    ok, image = capture.read()
                    self.assertTrue(ok)
                    self.assertGreater(image.max(), 150)
                self.assertFalse(capture.read()[0])
            finally:
                capture.release()

            remaining = cycle(fixtures)
            args = parse_args(base_args + ["--output", str(directory / "full"), "--tracker", "botsort"])
            summary = track_video(args, cv2, lambda _: model, "fake")
            self.assertEqual(summary["stop_reason"], "source_read_ended")
            self.assertEqual((summary["first_frame"], summary["last_frame"]), (0, 5))
