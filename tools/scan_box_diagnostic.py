"""Measure geometric association using the visible reference boxes with identities removed."""
import argparse
import json
from pathlib import Path

import numpy as np

from count_scan import Geometry, Scan
from score_scan import read_references, read_sequence, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence", type=Path)
    p.add_argument("output", type=Path, help="fresh diagnostic prediction JSON")
    args = p.parse_args()
    _, names = read_sequence(args.sequence)
    geometry = Geometry(args.sequence / "geom", names)
    references = read_references(args.sequence / "gt/gt.txt", len(names))
    scan, frames = Scan(), []
    for index, (name, number) in enumerate(names.items()):
        # Spatial sort removes the original identity-based MOT row ordering.
        boxes = np.array(sorted(references[number].values()), dtype=float).reshape(-1, 4)
        projection, motion = geometry.frame(name)
        observations = scan.update(index, boxes, projection, motion)
        frames.append({"name": name, "observations": observations})
    with args.output.open("x") as out:
        json.dump({"frames": frames, "counted_ids": [t.id for t in scan.tracks if t.hits >= 3],
                   "input": "reference_boxes_without_identities"}, out, separators=(",", ":"))
    print(json.dumps(score(args.output, args.sequence), indent=2))


if __name__ == "__main__":
    main()
