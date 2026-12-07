"""Render a completed scan beside its independent MOrangeT reference identities."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from score_scan import read_predictions, read_references, read_sequence


def pane(image, boxes, scale, label, secondary, width, height, color):
    panel = np.full((height+66, width, 3), 245, np.uint8)
    panel[66:] = cv.resize(image, (width, height), interpolation=cv.INTER_AREA)
    cv.putText(panel, label, (10, 25), cv.FONT_HERSHEY_SIMPLEX, .6, (36, 36, 36), 2, cv.LINE_AA)
    cv.putText(panel, secondary, (10, 49), cv.FONT_HERSHEY_SIMPLEX, .53, (63, 63, 63), 1, cv.LINE_AA)
    for id_, box in boxes.items():
        x1, y1, x2, y2 = np.rint(np.asarray(box) * scale).astype(int)
        y1 += 66
        y2 += 66
        cv.rectangle(panel, (x1,y1), (x2,y2), color, 2)
        text = str(id_)
        cv.putText(panel, text, (x1, max(77, y1-3)), cv.FONT_HERSHEY_SIMPLEX, .43, (0,0,0), 3, cv.LINE_AA)
        cv.putText(panel, text, (x1, max(77, y1-3)), cv.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1, cv.LINE_AA)
    return panel


def main():
    import configparser
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("video", type=Path)
    args = p.parse_args()
    if args.video.exists():
        raise FileExistsError(args.video)
    config = configparser.ConfigParser()
    config.read(args.sequence / "seqinfo.ini")
    scene, names = read_sequence(args.sequence)
    frames, _, counted = read_predictions(args.predictions, names)
    refs = read_references(args.sequence / "gt/gt.txt", len(names))
    minimum = json.loads(args.predictions.read_text())["minimum_views"]
    writer = None
    hits, visible, confirmed = Counter(), set(), set()
    try:
        for name, index in names.items():
            pixels = cv.imread(str(args.sequence / "images" / name), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
            if pixels is None:
                raise ValueError(f"Unreadable {name}")
            w = 420
            h = 2 * round(w * pixels.shape[0] / pixels.shape[1] / 2)
            scale = np.array([w / pixels.shape[1], h / pixels.shape[0]] * 2)
            hits.update(frames[index].keys())
            confirmed.update(i for i in frames[index] if hits[i] >= minimum)
            visible.update(refs[index])
            label = f"{scene}   Frame {index} of {len(names)}"
            left = pane(pixels, refs[index], scale, "Reference fruit identities", f"{label}   Seen {len(visible)}",
                        w, h, (72, 201, 76))
            right = pane(pixels, {i:b for i,b in frames[index].items() if i in confirmed}, scale,
                         "Predicted fruit identities", f"{label}   Confirmed {len(confirmed)}", w, h, (10,155,245))
            if writer is None:
                writer = cv.VideoWriter(str(args.video), cv.VideoWriter_fourcc(*"mp4v"),
                                        config.getfloat("Sequence","frameRate"), (2*w,h+66))
                if not writer.isOpened():
                    raise OSError(f"Could not open video writer for {args.video}")
            writer.write(np.hstack([left,right]))
        if counted != confirmed:
            raise ValueError("Displayed confirmed IDs disagree with the saved scan count")
    finally:
        if writer:
            writer.release()


if __name__ == "__main__":
    main()
