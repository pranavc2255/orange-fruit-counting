import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.score_scan import score


LEFT = [0, 0, 6, 6]
RIGHT = [20, 0, 26, 6]
MISSED = [40, 0, 46, 6]


def gt(frame, identity, left=1, width=6, active=1, category=1, visibility=1):
    return f"{frame},{identity},{left},1,{width},6,{active},{category},{visibility}\n"


class ScanScoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        (self.directory / "gt").mkdir()
        self.predictions = self.directory / "predictions.json"
        self.reference = self.directory / "gt" / "gt.txt"
        self.seqinfo = self.directory / "seqinfo.ini"

    def write_scan(self, observations, counted_ids, gt_rows, name="fixture"):
        self.seqinfo.write_text(
            f"[Sequence]\nname={name}\nseqLength={len(observations)}\nimExt=.jpg\n"
        )
        self.reference.write_text("".join(gt_rows))
        data = {
            "frames": [
                {
                    "name": f"frame-{i:04d}.jpg",
                    "observations": [{"id": track_id, "box": box} for track_id, box in rows],
                }
                for i, rows in enumerate(observations, 1)
            ],
            "counted_ids": counted_ids,
        }
        self.predictions.write_text(json.dumps(data))
        return data

    def score(self):
        result = score(self.predictions, self.directory)
        error = result["signed_count_error"]
        self.assertEqual(error, result["predicted_count"] - result["visible_reference_count"])
        self.assertEqual(abs(error), result["absolute_count_error"])
        self.assertEqual(
            error,
            result["extra_confirmed_tracks"] + result["unmatched_confirmed_tracks"]
            + result["ambiguous_confirmed_tracks"] - result["unrepresented_reference_ids"],
        )
        return result

    def cli(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "score_scan.py"
        return subprocess.run(
            [sys.executable, "-B", str(script), str(self.predictions), str(self.directory)],
            capture_output=True, text=True,
        )

    def test_complete_scan_cli_and_mot_coordinates(self):
        data = self.write_scan(
            [[(51, LEFT), (52, RIGHT)], [(51, LEFT)], [(51, LEFT)]],
            [51, 52],
            [gt(1, 2), gt(1, 9, left=21), gt(2, 3, active=0),
             gt(2, 4, category=2), gt(2, 5, visibility=0), gt(3, 2, visibility=0.3)],
        )
        data["frames"].reverse()
        self.predictions.write_text(json.dumps(data))
        before = self.predictions.read_bytes()
        result = self.score()
        process = self.cli()
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout), result)
        self.assertEqual(self.predictions.read_bytes(), before)
        self.assertEqual(result["frames"], 3)
        self.assertEqual(result["visible_reference_count"], 2)
        self.assertEqual(result["signed_count_error"], 0)
        self.assertEqual(result["unrepresented_reference_ids"], 0)
        self.assertEqual(result["detection_metrics"], {
            "iou_threshold": 0.5, "reference_boxes": 3, "detections": 4, "matched": 3,
            "false_positives": 1, "false_negatives": 0, "precision": 0.75,
            "recall": 1.0, "f1": 6 / 7, "mean_matched_iou": 1.0,
        })
        self.assertNotIn("published_catalog_count", result)

    def test_majority_includes_unmatched_observations_and_identity_ties(self):
        self.write_scan(
            [[(10, LEFT), (11, RIGHT), (12, MISSED)], [(10, RIGHT), (11, MISSED)]],
            [10, 11, 12], [gt(1, 1), gt(1, 2, left=21), gt(2, 2, left=21)],
        )
        result = self.score()
        self.assertEqual(result["ambiguous_confirmed_tracks"], 2)
        self.assertEqual(result["unmatched_confirmed_tracks"], 1)
        self.assertEqual(result["unrepresented_reference_ids"], 2)
        self.assertEqual(result["signed_count_error"], 1)

    def test_unconfirmed_detection_and_fragmentation_can_cancel_count_error(self):
        self.write_scan(
            [[(10, LEFT), (0, RIGHT)], [(11, LEFT)]], [10, 11],
            [gt(1, 7), gt(1, 9, left=21), gt(2, 7)], name="V09",
        )
        result = self.score()
        self.assertEqual(result["extra_confirmed_tracks"], 1)
        self.assertEqual(result["unrepresented_reference_ids"], 1)
        self.assertEqual(result["signed_count_error"], 0)
        self.assertEqual(result["detection_metrics"]["recall"], 1.0)
        self.assertEqual(result["visible_reference_count"], 2)
        self.assertEqual(result["published_catalog_count"], 16)

    def test_empty_complete_prediction_and_empty_reference(self):
        self.write_scan([[], []], [], [gt(2, 7)])
        result = self.score()
        self.assertEqual(result["signed_count_error"], -1)
        self.assertEqual(result["unrepresented_reference_ids"], 1)
        self.assertEqual(result["detection_metrics"]["false_negatives"], 1)
        self.assertEqual(result["detection_metrics"]["recall"], 0)
        self.assertIsNone(result["detection_metrics"]["precision"])
        self.assertIsNone(result["detection_metrics"]["mean_matched_iou"])

        self.reference.write_text("")
        result = self.score()
        self.assertEqual(result["visible_reference_count"], 0)
        self.assertEqual(result["signed_count_error"], 0)
        self.assertIsNone(result["detection_metrics"]["recall"])

    def test_matching_maximizes_cardinality_before_iou_and_includes_half(self):
        # Track 10 can match either reference. Taking its perfect match would
        # leave track 11 unmatched. Both alternate matches have IoU exactly 0.5.
        self.write_scan(
            [[(10, LEFT), (11, [-2, 0, 4, 6])]], [10, 11],
            [gt(1, 1), gt(1, 2, left=3)],
        )
        result = self.score()
        self.assertEqual(result["detection_metrics"]["matched"], 2)
        self.assertEqual(result["detection_metrics"]["mean_matched_iou"], 0.5)
        self.assertEqual(result["unrepresented_reference_ids"], 0)

    def test_matching_maximizes_iou_at_equal_cardinality(self):
        self.write_scan(
            [[(10, [2, 0, 8, 6]), (11, LEFT), (12, [30, 0, 32, 6])]], [10, 11, 12],
            [gt(1, 1), gt(1, 2, left=3), gt(1, 3, left=31)],
        )
        result = self.score()
        self.assertEqual(result["detection_metrics"]["matched"], 2)
        self.assertEqual(result["detection_metrics"]["mean_matched_iou"], 1.0)
        self.assertEqual(result["unmatched_confirmed_tracks"], 1)

    def test_rejects_invalid_predictions(self):
        cases = [
            ("missing", lambda p: p["frames"].pop()),
            ("duplicate frame", lambda p: p["frames"].append(p["frames"][0])),
            ("unexpected frame", lambda p: p["frames"][0].update(name="frame-0000.jpg")),
            ("unexpected frame", lambda p: p["frames"][0].update(name="frame-1.jpg")),
            ("observations list", lambda p: p["frames"][0].update(observations={})),
            ("observation object", lambda p: p["frames"][0]["observations"].append(None)),
            ("duplicate ID", lambda p: p["frames"][0]["observations"].append({"id": 10, "box": RIGHT})),
            ("duplicate counted ID", lambda p: p["counted_ids"].append(10)),
            ("has no observations", lambda p: p["counted_ids"].append(99)),
            ("positive integer", lambda p: p["counted_ids"].append(0)),
        ]
        for invalid_id in (None, True, 10.0, "10"):
            cases.append(("integer ID", lambda p, value=invalid_id:
                          p["frames"][0]["observations"][0].update(id=value)))
        for invalid_box in ([1, 2, 3], [0, 0, 0, 6], [0, 0, float("inf"), 6], [0, True, 6, 6]):
            cases.append(("box coordinates", lambda p, value=invalid_box:
                          p["frames"][0]["observations"][0].update(box=value)))
        for message, mutate in cases:
            with self.subTest(message=message, mutate=mutate):
                data = self.write_scan([[(10, LEFT)], []], [10], [])
                mutate(data)
                self.predictions.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, message):
                    self.score()

        process = self.cli()
        self.assertNotEqual(process.returncode, 0)
        self.assertEqual(process.stdout, "")
        self.assertIn("box coordinates", process.stderr)

    def test_rejects_invalid_reference_rows(self):
        self.write_scan([[], []], [], [])
        for rows, message in [
            ([gt(1, 1), gt(1, 1, active=0)], "duplicate reference ID"),
            ([gt(0, 1)], "frame, ID, or visibility"),
            ([gt(3, 1)], "frame, ID, or visibility"),
            ([gt(1, 0)], "frame, ID, or visibility"),
            ([gt(1, 1, visibility="nan")], "frame, ID, or visibility"),
            ([gt(1, 1, width=-1)], "box coordinates"),
            (["1,1,1,1,1,1,1,1\n"], "9 MOT columns"),
        ]:
            with self.subTest(rows=rows):
                self.reference.write_text("".join(rows))
                with self.assertRaisesRegex(ValueError, message):
                    self.score()

    def test_seqinfo_controls_extension_and_frame_range(self):
        data = self.write_scan([[]], [], [])
        self.seqinfo.write_text("[Sequence]\nseqLength=1\nimExt=.png\n")
        with self.assertRaisesRegex(ValueError, "unexpected frame"):
            self.score()
        data["frames"][0]["name"] = "frame-0001.png"
        self.predictions.write_text(json.dumps(data))
        self.assertEqual(self.score()["frames"], 1)
        self.seqinfo.write_text("[Sequence]\nseqLength=0\n")
        with self.assertRaisesRegex(ValueError, "positive seqLength"):
            self.score()
