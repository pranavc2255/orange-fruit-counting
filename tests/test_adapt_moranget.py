import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from adapt_moranget import SOURCE, verify_dataset


class PrepareMOrangeTTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / SOURCE
        self.output = self.root / "data/derived/adapted"
        gt = (
            "1,1,-4,11,30,100,1,1,0.5\n"   # Clip left and bottom.
            "1,2,96,1,20,10,1,1,1\n"     # Clip right, with MOT origin at y=1.
            "1,3,101,1,20,10,1,1,1\n"    # Falls entirely outside.
            "1,4,1,1,5,5,0,1,1\n"        # Inactive.
            "1,5,1,1,5,5,1,2,1\n"        # Wrong class.
            "1,6,1,1,5,5,1,1,0\n"        # Invisible.
            "2,1,1,1,5,5,1,1,1\n"        # Unsampled annotated frame.
        )
        for scene in ("V04", "V05", "V07", "V11"):
            sequence = self.source / scene
            (sequence / "gt").mkdir(parents=True)
            (sequence / "images").mkdir()
            (sequence / "gt/gt.txt").write_text(gt)
            (sequence / "seqinfo.ini").write_text("[Sequence]\nseqLength=16\nimWidth=400\nimHeight=400\n")
            for frame in (1, 9):
                Image.new("RGB", (100, 60)).save(sequence / "images" / f"frame-{frame:04d}.jpg")
        (self.source / "V01").symlink_to("absent-test-scene")

    def prepare(self):
        return subprocess.run(
            [sys.executable, TOOLS / "adapt_moranget.py", "prepare",
             "--root", self.root, "--output", self.output],
            text=True, capture_output=True,
        )

    def test_clips_visible_fruit_and_keeps_scene_membership(self):
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        sorted_rows = [json.loads(line) for line in (self.output / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual([(row["scene"], row["frame"]) for row in sorted_rows],
                         [(scene, frame) for scene in ("V04", "V05", "V07", "V11") for frame in (1, 9)])
        self.assertEqual([row["scene"] for row in sorted_rows if row["split"] == "val"], ["V11", "V11"])
        sample = self.output / "val/labels/V11-frame-0001.txt"
        boxes = [list(map(float, row.split())) for row in sample.read_text().splitlines()]
        self.assertEqual(len(boxes), 2)
        for box, expected in zip(boxes, ([0, 0.125, 35/60, 0.25, 50/60], [0, 0.975, 5/60, 0.05, 10/60])):
            for value, target in zip(box, expected, strict=True):
                self.assertAlmostEqual(value, target)
        self.assertEqual((self.output / "val/labels/V11-frame-0009.txt").read_text(), "")
        verify_dataset(self.output / "data.yaml")
        sample.write_text("")
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            verify_dataset(self.output / "data.yaml")

    def test_partial_stride_is_atomic_and_missing_seqinfo_uses_available_frames(self):
        sequence = self.source / "V11"
        (sequence / "images/frame-0009.jpg").unlink()
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing [9]", result.stderr)
        self.assertFalse(self.output.exists())
        (sequence / "seqinfo.ini").unlink()
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list((self.output / "val/images").iterdir())), 1)
        self.assertNotEqual(self.prepare().returncode, 0)

    def test_missing_development_scene_without_seqinfo_fails(self):
        (self.source / "V07").rename(self.source / "unused")
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("V07", result.stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
