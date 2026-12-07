"""Score a complete MOrangeT scan from saved zero-based xyxy track observations.

Detection metrics use every observation. Each counted track votes for a single
reference only when matches to that reference exceed half its observations.
Signed count error is extra tracks plus unmatched and ambiguous tracks minus
unrepresented references. All count errors use the visible reference count.
"""

import argparse
from collections import Counter, defaultdict
import configparser
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment


IOU_THRESHOLD = 0.5
# Santos et al., Table 1, https://arxiv.org/html/2312.16724v1#S3.T1
CATALOG_COUNTS = {
    "V01": 110, "V02": 46, "V03": 90, "V04": 105,
    "V05": 148, "V06": 122, "V07": 154, "V08": 192,
    "V09": 16, "V10": 13, "V11": 87, "V12": 115,
}


def read_sequence(directory):
    path = directory / "seqinfo.ini"
    config = configparser.ConfigParser(interpolation=None)
    with path.open(encoding="utf-8-sig") as stream:
        config.read_file(stream)
    if not config.has_section("Sequence") or not config.has_option("Sequence", "seqLength"):
        raise ValueError(f"{path}: expected [Sequence] with seqLength")
    sequence = config["Sequence"]
    length = sequence.getint("seqLength")
    extension = sequence.get("imExt", ".jpg")
    if length < 1 or not re.fullmatch(r"\.[A-Za-z0-9]+", extension):
        raise ValueError(f"{path}: expected a positive seqLength and a valid imExt")
    names = {f"frame-{i:04d}{extension}": i for i in range(1, length + 1)}
    return sequence.get("name", directory.name), names


def checked_box(box, context):
    try:
        x1, y1, x2, y2 = map(float, box)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{context}: expected four finite box coordinates") from exc
    width, height = x2 - x1, y2 - y1
    area = width * height
    if (not all(map(math.isfinite, (x1, y1, x2, y2, area)))
            or width <= 0 or height <= 0 or area <= 0):
        raise ValueError(f"{context}: expected finite box coordinates and positive finite area")
    return x1, y1, x2, y2


def read_predictions(path, expected_names):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if (not isinstance(data, dict) or not isinstance(data.get("frames"), list)
            or not isinstance(data.get("counted_ids"), list)):
        raise ValueError("predictions must contain frames and counted_ids lists")

    frames = {}
    observation_counts = Counter()
    for index, frame in enumerate(data["frames"]):
        context = f"frames[{index}]"
        if not isinstance(frame, dict) or not isinstance(frame.get("name"), str):
            raise ValueError(f"{context}: expected a frame object with a name")
        name = frame["name"]
        if name not in expected_names:
            raise ValueError(f"{context}: unexpected frame {name!r}")
        number = expected_names[name]
        if number in frames:
            raise ValueError(f"{context}: duplicate frame {name!r}")
        if not isinstance(frame.get("observations"), list):
            raise ValueError(f"{name}: expected an observations list")
        observations = frames[number] = {}
        for index, observation in enumerate(frame["observations"]):
            context = f"{name} observations[{index}]"
            if not isinstance(observation, dict):
                raise ValueError(f"{context}: expected an observation object")
            track_id = observation.get("id")
            if type(track_id) is not int:
                raise ValueError(f"{context}: expected an integer ID")
            if track_id in observations:
                raise ValueError(f"{context}: duplicate ID {track_id} in frame")
            box = observation.get("box")
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(value) not in (int, float) for value in box)):
                raise ValueError(f"{context}: expected four numeric box coordinates")
            observations[track_id] = checked_box(box, context)
            observation_counts[track_id] += 1

    if len(frames) != len(expected_names):
        missing = [name for name, number in expected_names.items() if number not in frames]
        raise ValueError(f"missing {len(missing)} sequence frame(s), beginning with {missing[0]}")

    counted_ids = set()
    for index, track_id in enumerate(data["counted_ids"]):
        context = f"counted_ids[{index}]"
        if type(track_id) is not int or track_id <= 0:
            raise ValueError(f"{context}: expected a positive integer ID")
        if track_id in counted_ids:
            raise ValueError(f"{context}: duplicate counted ID {track_id}")
        if track_id not in observation_counts:
            raise ValueError(f"{context}: counted ID {track_id} has no observations")
        counted_ids.add(track_id)
    return frames, observation_counts, counted_ids


def read_references(path, length):
    frames = defaultdict(dict)
    seen = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        for row in rows:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            context = f"{path}:{rows.line_num}"
            if len(row) != 9:
                raise ValueError(f"{context}: expected 9 MOT columns")
            try:
                frame, ref_id = map(int, row[:2])
                left, top, width, height = map(float, row[2:6])
                active, category = map(int, row[6:8])
                visibility = float(row[8])
            except ValueError as exc:
                raise ValueError(f"{context}: invalid MOT field") from exc
            if not 1 <= frame <= length or ref_id <= 0 or not 0 <= visibility <= 1:
                raise ValueError(f"{context}: invalid MOT frame, ID, or visibility")
            if ref_id in seen[frame]:
                raise ValueError(f"{context}: duplicate reference ID {ref_id} in frame {frame}")
            seen[frame].add(ref_id)
            # MOT origins are one-based. Width and height are extents.
            x1, y1 = left - 1, top - 1
            box = checked_box((x1, y1, x1 + width, y1 + height), context)
            if active and category == 1 and visibility > 0:
                frames[frame][ref_id] = box
    return frames


def match_frame(observations, references):
    if not observations or not references:
        return
    track_ids, ref_ids = sorted(observations), sorted(references)
    tracks = np.array([observations[track_id] for track_id in track_ids])[:, None, :]
    refs = np.array([references[ref_id] for ref_id in ref_ids])[None, :, :]
    # Clamp disjoint intersections before subtracting the endpoints.
    left_top = np.maximum(tracks[..., :2], refs[..., :2])
    right_bottom = np.minimum(tracks[..., 2:], refs[..., 2:])
    intersection = np.prod(np.maximum(right_bottom, left_top) - left_top, axis=-1)
    track_area = np.prod(tracks[..., 2:] - tracks[..., :2], axis=-1)
    ref_area = np.prod(refs[..., 2:] - refs[..., :2], axis=-1)
    scale = np.maximum(track_area, ref_area)
    iou = (intersection / scale) / (1 + (np.minimum(track_area, ref_area) - intersection) / scale)
    eligible = iou >= IOU_THRESHOLD
    # Each eligible pair adds a bonus larger than the maximum total IoU.
    # Zero-weight ineligible pairs can fill unused slots in the assignment.
    bonus = min(len(track_ids), len(ref_ids)) + 1
    weights = np.where(eligible, bonus + iou, 0)
    track_indices, ref_indices = linear_sum_assignment(weights, maximize=True)
    for i, j in zip(track_indices, ref_indices):
        if eligible[i, j]:
            yield track_ids[i], ref_ids[j], float(iou[i, j])


def score(predictions_path, sequence_directory):
    sequence, names = read_sequence(sequence_directory)
    frames, observation_counts, counted_ids = read_predictions(predictions_path, names)
    references = read_references(sequence_directory / "gt" / "gt.txt", len(names))
    reference_ids = {ref_id for rows in references.values() for ref_id in rows}
    reference_boxes = sum(map(len, references.values()))
    detections = sum(observation_counts.values())

    votes = {track_id: Counter() for track_id in counted_ids}
    matches = 0
    iou_sum = 0.0
    for number in names.values():
        for track_id, ref_id, iou in match_frame(frames[number], references.get(number, {})):
            matches += 1
            iou_sum += iou
            if track_id in votes:
                votes[track_id][ref_id] += 1

    represented = Counter()
    unmatched = ambiguous = 0
    for track_id, track_votes in votes.items():
        if not track_votes:
            unmatched += 1
            continue
        ref_id, observations = track_votes.most_common(1)[0]
        if 2 * observations > observation_counts[track_id]:
            represented[ref_id] += 1
        else:
            ambiguous += 1

    unrepresented = len(reference_ids) - len(represented)
    extra = sum(count - 1 for count in represented.values())
    error = extra + unmatched + ambiguous - unrepresented
    report = {
        "sequence": sequence,
        "frames": len(names),
        "predicted_count": len(counted_ids),
        "visible_reference_count": len(reference_ids),
        "signed_count_error": error,
        "absolute_count_error": abs(error),
        "unrepresented_reference_ids": unrepresented,
        "extra_confirmed_tracks": extra,
        "unmatched_confirmed_tracks": unmatched,
        "ambiguous_confirmed_tracks": ambiguous,
        "detection_metrics": {
            "iou_threshold": IOU_THRESHOLD,
            "reference_boxes": reference_boxes,
            "detections": detections,
            "matched": matches,
            "false_positives": detections - matches,
            "false_negatives": reference_boxes - matches,
            "precision": matches / detections if detections else None,
            "recall": matches / reference_boxes if reference_boxes else None,
            "f1": 2 * matches / (detections + reference_boxes) if detections + reference_boxes else None,
            "mean_matched_iou": iou_sum / matches if matches else None,
        },
    }
    catalog_count = CATALOG_COUNTS.get(sequence)
    if catalog_count is not None and catalog_count != len(reference_ids):
        report["published_catalog_count"] = catalog_count
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("sequence_directory", type=Path)
    args = parser.parse_args()
    try:
        report = score(args.predictions, args.sequence_directory)
    except (ValueError, OSError, configparser.Error, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
