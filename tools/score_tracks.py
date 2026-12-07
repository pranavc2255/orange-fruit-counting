"""Compare track boxes with sparse reviewed fruit identities and fully reviewed ROIs."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read_frames(path):
    frames = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            frames[int(row["frame_index"])].append(row)
    return frames


def match(points, boxes):
    # A reference point must fall inside a detection. Minimize normalized center distance.
    costs = np.full((len(points), len(boxes)), 1e5)
    for i, (x,y) in enumerate(points):
        for j,(x1,y1,x2,y2) in enumerate(boxes):
            if x1 <= x <= x2 and y1 <= y <= y2:
                costs[i,j] = np.hypot((x-(x1+x2)/2)/max(x2-x1,1), (y-(y1+y2)/2)/max(y2-y1,1))
    return {i:j for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j] < 1}


def score(run, review):
    summary = json.loads((run/"summary.json").read_text())
    clip = next(c for c in review["clips"] if c["source"] == Path(summary["source"]).name)
    left,top,right,bottom = clip["roi"]
    def inside(point):
        x,y = point
        return bool(left<=x<=right and top<=y<=bottom)
    sx,sy = np.array(review["review_size"])/np.array(summary["source_size"])
    def boxes(rows):
        return [[float(row[k])*scale for k,scale in zip(("x1","y1","x2","y2"),(sx,sy,sx,sy))] for row in rows]
    tracks, detections = read_frames(run/"track_history.csv"), read_frames(run/"detections.csv")
    frames = read_frames(run/"frames.csv")
    previous = {}
    matches = switches = comparisons = absolute_error = 0
    observations = []
    for f,points in clip["frames"].items():
        frame = int(f)
        if frame not in frames:
            raise ValueError(f"Missing reviewed frame {frame}")
        track_rows = tracks[frame]
        found = match(list(points.values()), boxes(track_rows))
        assigned = {}
        for i, ref in enumerate(points):
            tid = track_rows[found[i]]["track_id"] if i in found else None
            assigned[ref] = tid
            if tid is not None:
                matches += 1
                if ref in previous:
                    comparisons += 1
                    switches += int(tid != previous[ref])
                previous[ref] = tid
        observed = sum(inside(((x1+x2)/2,(y1+y2)/2)) for x1,y1,x2,y2 in boxes(detections[frame]))
        truth = sum(inside(pt) for pt in points.values())
        absolute_error += abs(observed-truth)
        observations.append(dict(frame=frame, ids=assigned, roi_count=observed, roi_reference=truth))
    total = sum(len(v) for v in clip["frames"].values())
    return dict(source=clip["source"], tracker=summary["tracker"], observations=observations,
                anchor_observations=total, matched=matches, missed=total-matches,
                comparable_id_pairs=comparisons, changed_ids=switches,
                reviewed_roi_mae=absolute_error/len(observations))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    print(json.dumps(score(args.run,json.loads(args.reference.read_text())), indent=2))
