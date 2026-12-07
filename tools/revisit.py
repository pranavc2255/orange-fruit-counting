"""Find visually similar, distant frames in a conventional perspective tour video.

Frame indices are zero-based, and times use the decoder's nominal FPS. Use a
constant-frame-rate video for reliable time gaps. Stitched equirectangular
footage needs a perspective conversion before using this tool.
"""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np


RATIO = 0.75
REPROJECTION_PX = 3.0
RANSAC_ITERATIONS = 1500
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.35
MIN_COVERAGE = 0.06
NEAR_MIN_INLIERS = 16
NEAR_MIN_RATIO = 0.55
NEAR_MIN_COVERAGE = 0.12
NEAR_MAX_MEDIAN_PX = 1.5
NEAR_MAX_CORNER_SHIFT = 0.15
DETECTION_MARGIN_PX = 4.0
MAX_DETECTIONS_PER_FRAME = 256


@dataclass
class Frame:
    index: int
    size: tuple
    keypoints: tuple
    descriptors: np.ndarray | None


@dataclass
class Pair:
    source: Frame
    target: Frame
    report: dict
    inliers: tuple = ()
    matrix: np.ndarray | None = None
    inverse: np.ndarray | None = None
    hulls: tuple = ()


def sample_indices(frame_count, fps, step, limit):
    """Use a time grid, or spread the capped samples over the full video."""
    last = frame_count - 1
    last_time = last / fps
    if last_time >= step * limit:
        count = min(frame_count, limit)
        return [math.floor(i * last / (count - 1) + 0.5) for i in range(count)]
    return sorted({
        min(last, math.floor(i * step * fps + 0.5))
        for i in range(math.floor(last_time / step) + 1)
    })


def read_frame(video, index, max_side):
    # Check the nominal frame positions reported by the decoder.
    if video.get(cv.CAP_PROP_POS_FRAMES) != index and not video.set(cv.CAP_PROP_POS_FRAMES, index):
        return None
    if video.get(cv.CAP_PROP_POS_FRAMES) != index:
        return None
    ok, image = video.read()
    if not ok or video.get(cv.CAP_PROP_POS_FRAMES) != index + 1:
        return None
    h, w = image.shape[:2]
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        image = cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                          interpolation=cv.INTER_AREA)
    return image


def extract(index, image, detector, limit):
    size = image.shape[1], image.shape[0]
    # Both extractors need room for descriptor support. Very small frames
    # cannot provide useful coverage and some ORB pyramid levels may fail.
    if min(size) < 32:
        return Frame(index, size, (), None)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if len(keypoints) > limit:  # SIFT may exceed nfeatures for tied responses.
        best = sorted(range(len(keypoints)), key=lambda i: -keypoints[i].response)[:limit]
        keypoints = tuple(keypoints[i] for i in best)
        descriptors = descriptors[best]
    return Frame(index, size, keypoints, descriptors)


def ratio_matches(query, train, matcher):
    return {
        first.queryIdx: first
        for first, second in matcher.knnMatch(query, train, k=2)
        if first.distance < RATIO * second.distance
    }


def mutual_matches(source, target, matcher):
    if (source.descriptors is None or target.descriptors is None
            or min(len(source.descriptors), len(target.descriptors)) < 2):
        return {}
    forward = ratio_matches(source.descriptors, target.descriptors, matcher)
    reverse = ratio_matches(target.descriptors, source.descriptors, matcher)
    return {
        i: match for i, match in forward.items()
        if match.trainIdx in reverse and reverse[match.trainIdx].trainIdx == i
    }


def distinct_matches(matches, source, target):
    """Count at most one match per pixel location in each frame."""
    used_source, used_target = set(), set()
    for match in sorted(matches.values(), key=lambda m: (m.distance, m.queryIdx, m.trainIdx)):
        a = tuple(round(x) for x in source.keypoints[match.queryIdx].pt)
        b = tuple(round(x) for x in target.keypoints[match.trainIdx].pt)
        if a not in used_source and b not in used_target:
            used_source.add(a)
            used_target.add(b)
            yield match


def project(points, matrix):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return homogeneous[:, :2] / homogeneous[:, 2:]


def corners(size):
    w, h = size
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)


def has_no_horizon(matrix, size):
    denominators = corners(size) @ matrix[2, :2] + matrix[2, 2]
    return bool(np.all(denominators > 0) or np.all(denominators < 0))


def symmetric_error(a, b, matrix, inverse):
    forward = np.linalg.norm(project(a, matrix) - b, axis=1)
    backward = np.linalg.norm(project(b, inverse) - a, axis=1)
    return np.maximum(forward, backward)


def evaluate_pair(source, target, fps, matcher):
    report = {
        "frames": [source.index, target.index],
        "gap_seconds": (target.index - source.index) / fps,
        "mutual_matches": 0,
        "distinct_matches": 0,
        "inliers": 0,
        "inlier_ratio": None,
        "inlier_coverage": None,
        "median_symmetric_error_px": None,
        "homography_source_to_target": None,
        "max_corner_shift_fraction": None,
        "status": "rejected",
        "reason": "insufficient_descriptors",
        "near_same_view": False,
    }
    pair = Pair(source, target, report)
    if min(len(source.keypoints), len(target.keypoints)) < 2:
        return pair
    mutual = mutual_matches(source, target, matcher)
    matches = list(distinct_matches(mutual, source, target))
    report.update(mutual_matches=len(mutual), distinct_matches=len(matches),
                  reason="insufficient_distinct_matches")
    if len(matches) < MIN_INLIERS:
        return pair

    a = np.float32([source.keypoints[m.queryIdx].pt for m in matches])
    b = np.float32([target.keypoints[m.trainIdx].pt for m in matches])
    matrix, mask = cv.findHomography(a, b, cv.RANSAC, REPROJECTION_PX,
                                     maxIters=RANSAC_ITERATIONS, confidence=0.995)
    report["reason"] = "invalid_homography"
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return pair
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return pair
    if (not np.isfinite(inverse).all() or not has_no_horizon(matrix, source.size)
            or not has_no_horizon(inverse, target.size)):
        return pair

    errors = symmetric_error(a, b, matrix, inverse)
    good = mask.ravel().astype(bool) & (errors <= REPROJECTION_PX)
    count = int(good.sum())
    hulls = cv.convexHull(a[good]), cv.convexHull(b[good])
    coverage = [
        float(cv.contourArea(hull) / ((w - 1) * (h - 1))) if hull is not None else 0.0
        for hull, (w, h) in zip(hulls, (source.size, target.size))
    ]
    report.update(inliers=count, inlier_ratio=count / len(matches), inlier_coverage=coverage,
                  median_symmetric_error_px=float(np.median(errors[good])) if count else None)
    if count < MIN_INLIERS:
        report["reason"] = "insufficient_inliers"
    elif report["inlier_ratio"] < MIN_INLIER_RATIO:
        report["reason"] = "low_inlier_ratio"
    elif min(coverage) < MIN_COVERAGE:
        report["reason"] = "low_inlier_coverage"
    else:
        report.update(status="candidate", reason=None, homography_source_to_target=matrix.tolist())
        pair.inliers = tuple(match for match, keep in zip(matches, good) if keep)
        pair.matrix, pair.inverse, pair.hulls = matrix, inverse, hulls
        shifts = []
        for src, dst, transform in ((source, target, matrix), (target, source, inverse)):
            dst_corners = corners(dst.size)
            delta = project(corners(src.size), transform) - dst_corners
            shifts.append(float(np.linalg.norm(delta, axis=1).max() / math.hypot(*dst_corners[2])))
        shift = max(shifts)
        report["max_corner_shift_fraction"] = shift if math.isfinite(shift) else None
        report["near_same_view"] = (
            count >= NEAR_MIN_INLIERS and report["inlier_ratio"] >= NEAR_MIN_RATIO
            and min(coverage) >= NEAR_MIN_COVERAGE
            and report["median_symmetric_error_px"] <= NEAR_MAX_MEDIAN_PX
            and shift <= NEAR_MAX_CORNER_SHIFT
        )
    return pair


def load_detections(path, indices):
    """Read centers or corner boxes in full-frame normalized coordinates."""
    detections = {index: {} for index in indices}
    centers = ("cx", "cy")
    boxes = ("x1", "y1", "x2", "y2")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        header = rows.fieldnames or ()
        fields = set(header)
        if ("frame_index" not in fields or len(fields) != len(header)
                or (fields - {"frame_index", "detection_id"}) not in (set(centers), set(boxes))):
            raise ValueError("CSV requires frame_index, optional detection_id, and cx,cy or x1,y1,x2,y2")
        columns = centers if set(centers) <= fields else boxes
        for row in rows:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("wrong number of columns")
                index = int(row["frame_index"])
                if index not in detections:
                    raise ValueError("frame_index is outside --pair")
                detection_id = row.get("detection_id", str(rows.line_num)).strip()
                if not detection_id or detection_id in detections[index]:
                    raise ValueError("empty or duplicate detection_id within frame")
                values = [float(row[column]) for column in columns]
                if not all(0 <= value <= 1 for value in values):
                    raise ValueError("coordinates must be finite and within [0,1]")
                if columns == boxes:
                    x1, y1, x2, y2 = values
                    if x1 >= x2 or y1 >= y2:
                        raise ValueError("box must have positive width and height")
                    values = [(x1 + x2) / 2, (y1 + y2) / 2]
                if len(detections[index]) >= MAX_DETECTIONS_PER_FRAME:
                    raise ValueError(f"too many detections in frame {index} (limit {MAX_DETECTIONS_PER_FRAME})")
                detections[index][detection_id] = values
            except ValueError as exc:
                raise ValueError(f"{path}, CSV line {rows.line_num}: {exc}") from exc
    return detections


def inside_hull(points, hull):
    return np.array([cv.pointPolygonTest(hull, tuple(p), False) >= 0
                     if np.isfinite(p).all() else False for p in points], dtype=bool)


def associate(indices, pair, detections, max_distance, gap, min_gap):
    result = {"frames": list(indices), "status": "rejected", "reason": None,
              "detection_counts": [len(detections[i]) for i in indices],
              "correspondences": [], "unmatched": []}
    if gap < min_gap:
        result["reason"] = "gap_below_minimum"
    elif pair is None:
        result["reason"] = "frame_not_available_in_sample"
    elif pair.report["status"] != "candidate":
        result["reason"] = pair.report["reason"]
    elif not pair.report["near_same_view"]:
        result["reason"] = "geometry_not_near_same_view"
    elif not all(result["detection_counts"]):
        result["reason"] = "missing_detections_in_one_or_both_frames"
    if result["reason"]:
        return result

    result["status"] = "evaluated"
    a, b = (np.array(list(detections[f.index].values())) * (np.array(f.size) - 1)
            for f in (pair.source, pair.target))
    projected_a, projected_b = project(a, pair.matrix), project(b, pair.inverse)
    supported_a = inside_hull(a, pair.hulls[0]) & inside_hull(projected_a, pair.hulls[1])
    supported_b = inside_hull(b, pair.hulls[1]) & inside_hull(projected_b, pair.hulls[0])
    forward = np.linalg.norm(projected_a[:, None] - b[None, :], axis=2)
    backward = np.linalg.norm(a[:, None] - projected_b[None, :], axis=2)
    distances = np.maximum(forward, backward)
    distances[~np.isfinite(distances)] = np.inf
    a_ids, b_ids = (list(detections[i]) for i in indices)

    def choices(costs, supported, counterpart_support):
        selections = []
        for valid, row in zip(supported, costs):
            order = np.argsort(row, kind="stable")
            best = int(order[0])
            distance = row[best]
            if not valid:
                reason = "outside_inlier_support"
            elif not np.isfinite(distance) or not counterpart_support[best]:
                reason = "no_supported_counterpart"
            elif distance > max_distance:
                reason = "projected_distance_too_large"
            elif len(order) > 1 and row[order[1]] - distance < DETECTION_MARGIN_PX:
                reason = "ambiguous_nearest_detection"
            else:
                reason = None
            selections.append((best, float(distance) if np.isfinite(distance) else None, reason))
        return selections

    ab = choices(distances, supported_a, supported_b)
    ba = choices(distances.T, supported_b, supported_a)
    for side, (own, other, own_ids, other_ids) in enumerate(((ab, ba, a_ids, b_ids),
                                                           (ba, ab, b_ids, a_ids))):
        for i, (j, distance, reason) in enumerate(own):
            if reason is None and (other[j][0] != i or other[j][2] is not None):
                reason = "no_unambiguous_mutual_match"
            if reason:
                result["unmatched"].append({
                    "frame_index": indices[side], "detection_id": own_ids[i], "reason": reason,
                    "nearest_detection_id": other_ids[j] if distance is not None else None,
                    "nearest_symmetric_distance_px": distance,
                })
            elif side == 0:
                result["correspondences"].append({
                    "source_id": a_ids[i], "target_id": b_ids[j],
                    "source_center_px": a[i].tolist(), "target_center_px": b[j].tolist(),
                    "projected_target_px": projected_a[i].tolist(),
                    "projected_source_px": projected_b[j].tolist(),
                    "forward_distance_px": float(forward[i, j]),
                    "backward_distance_px": float(backward[i, j]),
                    "symmetric_distance_px": distance,
                })
    return result


def write_preview(video, pair, max_side, output, fps):
    a, b = (read_frame(video, frame.index, max_side) for frame in (pair.source, pair.target))
    if a is None or b is None:
        return {"frames": pair.report["frames"], "file": None, "reason": "preview_decode_failed"}
    # Spread the displayed lines over the sorted inlier list.
    step = math.ceil(len(pair.inliers) / 40)
    view = cv.drawMatches(a, pair.source.keypoints, b, pair.target.keypoints,
                          pair.inliers[::step], None, matchColor=(0, 220, 120),
                          flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    view = cv.copyMakeBorder(view, 30, 0, 0, 0, cv.BORDER_CONSTANT)
    for frame, x in ((pair.source, 4), (pair.target, a.shape[1] + 4)):
        label = f"Frame {frame.index} at {frame.index / fps:.2f}s"
        cv.putText(view, label, (x, 20), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA)
    filename = f"match-{pair.source.index}-{pair.target.index}.jpg"
    if not cv.imwrite(str(output / filename), view):
        raise OSError(f"could not write preview {filename}")
    return {"frames": pair.report["frames"], "file": filename,
            "inliers_drawn": len(pair.inliers[::step])}


def preview_rank(pair, requested):
    report = pair.report
    return (report["frames"] != requested, -report["inliers"],
            -min(report["inlier_coverage"]), report["median_symmetric_error_px"],
            report["frames"])


def analyze(video, args, detections):
    frame_count = video.get(cv.CAP_PROP_FRAME_COUNT)
    fps = video.get(cv.CAP_PROP_FPS)
    if (not math.isfinite(frame_count) or frame_count < 1 or not math.isfinite(fps)
            or fps <= 0 or not math.isfinite(frame_count / fps)):
        raise ValueError("video must report a positive frame count and nominal FPS")
    frame_count = int(frame_count)
    if args.pair and args.pair[1] >= frame_count:
        raise ValueError("--pair frame index is beyond the reported frame count")

    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(0)
    if args.feature == "sift":
        if not hasattr(cv, "SIFT_create"):
            raise ValueError("this OpenCV build does not provide SIFT")
        detector = cv.SIFT_create(nfeatures=args.max_features)
        matcher = cv.BFMatcher(cv.NORM_L2)
    else:
        detector = cv.ORB_create(nfeatures=args.max_features)
        matcher = cv.BFMatcher(cv.NORM_HAMMING)

    sampled, frames = [], []
    indices = sample_indices(frame_count, fps, args.sample_step, args.max_samples)
    for index in indices:
        row = {"frame_index": index, "time_seconds": index / fps}
        image = read_frame(video, index, args.max_side)
        if image is None:
            row.update(status="decode_failed", working_size=None, keypoints=None)
        else:
            frame = extract(index, image, detector, args.max_features)
            frames.append(frame)
            row.update(status="decoded", working_size=list(frame.size), keypoints=len(frame.keypoints))
        sampled.append(row)

    pairs, preview_pairs = [], []
    requested_pair = None
    for a, b in combinations(frames, 2):
        if (b.index - a.index) / fps < args.min_gap:
            continue
        pair = evaluate_pair(a, b, fps, matcher)
        pairs.append(pair.report)
        if pair.report["frames"] == args.pair:
            requested_pair = pair
        if pair.report["status"] == "candidate" and args.previews:
            preview_pairs.append(pair)
            preview_pairs.sort(key=lambda item: preview_rank(item, args.pair))
            del preview_pairs[args.previews:]

    association = None
    if detections is not None:
        gap = (args.pair[1] - args.pair[0]) / fps
        association = associate(args.pair, requested_pair, detections,
                                args.detection_distance, gap, args.min_gap)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    previews = [write_preview(video, pair, args.max_side, args.output_dir, fps)
                for pair in preview_pairs]
    statuses = Counter(p["reason"] or p["status"] for p in pairs)
    return {
        "schema_version": 1,
        "video": {"path": str(args.video), "nominal_fps": fps, "reported_frame_count": frame_count,
                  "time_basis": "zero_based_frame_index_divided_by_nominal_fps"},
        "settings": {
            "opencv_version": cv.__version__, "video_backend": video.getBackendName(), "rng_seed": 0,
            "feature": args.feature, "sample_step_seconds": args.sample_step,
            "min_gap_seconds": args.min_gap, "max_samples": args.max_samples,
            "max_working_side_px": args.max_side, "max_features_per_frame": args.max_features,
            "max_previews": args.previews, "descriptor_ratio": RATIO,
            "ransac_iterations": RANSAC_ITERATIONS, "reprojection_threshold_px": REPROJECTION_PX,
            "min_inliers": MIN_INLIERS, "min_inlier_ratio": MIN_INLIER_RATIO,
            "min_inlier_coverage": MIN_COVERAGE,
            "near_min_inliers": NEAR_MIN_INLIERS, "near_min_inlier_ratio": NEAR_MIN_RATIO,
            "near_min_inlier_coverage": NEAR_MIN_COVERAGE,
            "near_max_median_error_px": NEAR_MAX_MEDIAN_PX,
            "near_max_corner_shift_fraction": NEAR_MAX_CORNER_SHIFT,
            "detection_max_symmetric_distance_px": args.detection_distance,
            "detection_min_nearest_margin_px": DETECTION_MARGIN_PX,
            "detection_csv": str(args.detections) if args.detections else None,
            "requested_pair": args.pair,
        },
        "summary": {
            "sampled_frames": len(sampled), "decoded_frames": len(frames),
            "evaluated_pairs": len(pairs), "candidate_pairs": statuses["candidate"],
            "pairs_below_min_gap": math.comb(len(frames), 2) - len(pairs),
            "pair_outcomes": dict(statuses),
        },
        "samples": sampled,
        "pairs": pairs,
        "previews": previews,
        "association": association,
    }


def bounded_number(convert, minimum, maximum):
    def parse(value):
        number = convert(value)
        if not minimum <= number <= maximum or not math.isfinite(number):
            raise argparse.ArgumentTypeError(f"expected a number in [{minimum}, {maximum}]")
        return number
    return parse


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Run again with the same sampling settings, --pair A B, and --detections CSV\n"
            "to evaluate one sampled pair (A < B). Provide CSV columns frame_index and\n"
            "either cx,cy or x1,y1,x2,y2, plus optional detection_id. Coordinates use\n"
            "the full view in [0,1]. A box contributes its center. Output is report.json\n"
            "and up to --previews JPEGs with geometric inliers. Distances and matrices\n"
            "use resized working-frame pixels. Results are visual feasibility evidence."
        ),
    )
    parser.add_argument("video", type=Path, help="one perspective tour video")
    parser.add_argument("--output-dir", type=Path, required=True, help="new report directory")
    parser.add_argument("--feature", choices=("orb", "sift"), default="orb", help="default: orb")
    parser.add_argument("--sample-step", type=bounded_number(float, 0.1, math.inf), default=5.0,
                        help="nominal time spacing in seconds (default: 5); if capped, span the video")
    parser.add_argument("--min-gap", type=bounded_number(float, 0.001, math.inf), default=25.0,
                        help="minimum nominal time gap in seconds (default: 25)")
    parser.add_argument("--max-samples", type=bounded_number(int, 2, 80), default=48,
                        help="maximum sampled frames, 2 to 80 (default: 48)")
    parser.add_argument("--max-side", type=bounded_number(int, 128, 1280), default=960,
                        help="maximum working image side in pixels, 128 to 1280 (default: 960)")
    parser.add_argument("--max-features", type=bounded_number(int, MIN_INLIERS, 2000), default=800,
                        help="maximum descriptors per frame, 12 to 2000 (default: 800)")
    parser.add_argument("--previews", type=bounded_number(int, 0, 8), default=4,
                        help="maximum preview JPEGs, 0 to 8 (default: 4)")
    parser.add_argument("--pair", type=int, nargs=2, metavar=("SOURCE", "TARGET"),
                        help="two sampled frame indices in increasing order; prioritize this preview")
    parser.add_argument("--detections", type=Path, help="optional CSV containing detections for --pair")
    parser.add_argument("--detection-distance", type=bounded_number(float, 0.1, 12), default=8.0,
                        help="maximum bidirectional detection distance in working pixels (default: 8)")
    args = parser.parse_args()
    if args.pair and not 0 <= args.pair[0] < args.pair[1]:
        parser.error("--pair requires two nonnegative frame indices in increasing order")
    if args.detections and not args.pair:
        parser.error("--detections requires --pair")

    video = None
    try:
        if args.output_dir.exists():
            raise ValueError("--output-dir already exists; choose a new directory")
        detections = load_detections(args.detections, args.pair) if args.detections else None
        video = cv.VideoCapture(str(args.video))
        if not video.isOpened():
            raise ValueError(f"could not open video: {args.video}")
        report = analyze(video, args, detections)
        output = args.output_dir / "report.json"
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, csv.Error, cv.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    finally:
        if video is not None:
            video.release()
    print(output)


if __name__ == "__main__":
    main()
