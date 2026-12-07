import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from citdet_field import calibrated_count, score_field


class FieldCalibrationTest(unittest.TestCase):
    def test_heldout_references_cannot_change_calibration(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for variant in ("baseline", "adapted"):
                (folder / variant).mkdir()
            rows = []
            for i in range(186):
                tree = f"test-tree-{i:03d}"
                names = ["front.jpeg", "back.jpeg"]
                count = i % 9
                pred = {"frames": [{"name": n, "observations": []} for n in names],
                        "counted_ids": list(range(1, count+1)), "confidence": .4}
                pred["frames"][0]["observations"] = [{"id": j} for j in pred["counted_ids"]]
                for variant, size in (("baseline", 640), ("adapted", 1280)):
                    pred.update(model_sha256=variant, image_size=size)
                    (folder / variant / (tree + ".json")).write_text(json.dumps(pred))
                rows.append(dict(tree=tree, block=(2, 5, 7)[i % 3] if i >= 111 else 1,
                                 split="test" if i >= 111 else "development",
                                 technician_count=2*count+3, images=sorted(names)))
            manifest = folder / "field.json"
            manifest.write_text(json.dumps(rows))
            first = score_field(manifest, folder)
            for row in rows[111:]:
                row["technician_count"] += 100
            manifest.write_text(json.dumps(rows))
            second = score_field(manifest, folder)
            self.assertEqual(first["calibration"], second["calibration"])
            self.assertEqual(calibrated_count(7, first["calibration"]), 17)
            self.assertEqual(first["held_out_metrics"]["calibrated"]["mean_absolute_error"], 0)
            self.assertEqual(second["held_out_metrics"]["calibrated"]["mean_absolute_error"], 100)
