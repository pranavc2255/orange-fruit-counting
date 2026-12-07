import json
from pathlib import Path
import tempfile
import unittest

from tools.score_tracks import score


class ReviewTests(unittest.TestCase):
    def test_missing_observation_and_changed_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run/"summary.json").write_text(json.dumps(dict(source="a.mp4", source_size=[200,200],tracker="test")))
            (run/"frames.csv").write_text("frame_index\n0\n1\n2\n")
            (run/"track_history.csv").write_text("frame_index,x1,y1,x2,y2,track_id\n0,10,10,30,30,4\n2,10,10,30,30,7\n")
            (run/"detections.csv").write_text("frame_index,x1,y1,x2,y2\n0,10,10,30,30\n2,10,10,30,30\n")
            ref = dict(review_size=[100,100],clips=[dict(source="a.mp4",roi=[0,0,20,20],
                       frames={str(i):{"A":[10,10]} for i in range(3)})])
            result = json.loads(json.dumps(score(run,ref)))
            self.assertEqual((result["missed"],result["changed_ids"],result["comparable_id_pairs"]), (1,1,1))
            self.assertAlmostEqual(result["reviewed_roi_mae"], 1/3)
