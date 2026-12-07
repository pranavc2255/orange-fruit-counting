"""Count observed fruit across one scan from RGB views and optional COLMAP poses."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

try:
    from . import posed_fruit, revisit
except ImportError:
    import posed_fruit
    import revisit


@dataclass
class Track:
    id: int
    hits: int = 0
    last_frame: int = -1
    last_box: np.ndarray | None = None
    rays: list = field(default_factory=list)
    xyz: np.ndarray | None = None


def measurements(boxes):
    return (boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]


def assign(quality):
    """Maximize the number of eligible links, then their total quality."""
    valid = quality > 0
    cost = np.where(valid, min(quality.shape) + 1 + quality, 0)
    return [(i, j) for i, j in zip(*linear_sum_assignment(-cost)) if valid[i, j]]


def affinity(expected, dimensions, boxes, radius):
    centers, sizes = measurements(boxes)
    scale = np.maximum(1, (dimensions + sizes) / 2)
    distance = np.linalg.norm((centers - expected) / scale, axis=1)
    ratio = np.maximum(dimensions / sizes, sizes / dimensions).max(axis=1)
    return np.where((distance < radius) & (ratio < 2.0), 1 - distance / radius, 0)


def camera_projection(image, camera):
    w, x, y, z = image.qvec
    rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
    f, *rest = camera.params
    fy, cx, cy = rest if camera.model == "PINHOLE" else (f, *rest)
    intrinsics = np.array([[f, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
    return intrinsics @ np.column_stack((rotation, image.tvec))


def triangulate(rays):
    """Reject behind-camera or low-parallax fits and check pixel residuals."""
    mats = np.array([r[0] for r in rays])
    centers = np.array([r[1] for r in rays])
    scales = np.array([r[2] for r in rays])
    eq = mats[:, :2, :] - centers[:, :, None] * mats[:, 2:3, :]
    _, _, vh = np.linalg.svd(eq.reshape(-1, 4), full_matrices=False)
    if abs(vh[-1, 3]) < 1e-9:
        return None
    point = vh[-1] / vh[-1, 3]
    projected = mats @ point
    if np.any(projected[:, 2] <= 0):
        return None
    err = np.linalg.norm((projected[:, :2] / projected[:, 2:] - centers) / scales, axis=1)
    camera_centers = np.array([-np.linalg.solve(m[:, :3], m[:, 3]) for m in mats])
    directions = point[:3] - camera_centers
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    if (directions @ directions.T).min() > np.cos(np.deg2rad(1.5)) or np.quantile(err, .8) > .35:
        return None
    return point


def feature_motion(old, new):
    if old is None or new is None:
        return None
    ids, left, right = np.intersect1d(old["id"], new["id"], return_indices=True)
    keep = ids != posed_fruit.INVALID_ID
    if keep.sum() < 4:
        return None
    a, b = old["xy"][left[keep]] - .5, new["xy"][right[keep]] - .5
    return cKDTree(a), b - a


class Scan:
    def __init__(self):
        self.tracks = []
        self.relocalized = 0

    def update(self, index, boxes, projection, motion=None, sparse_candidates=None):
        centers, sizes = measurements(boxes)
        scores = np.zeros((len(self.tracks), len(boxes)))
        for i, track in enumerate(self.tracks):
            center, size = measurements(track.last_box[None, :])
            gap = index - track.last_frame
            if sparse_candidates is not None:
                for pred_center, pred_size in sparse_candidates.get(track.id, []):
                    scores[i] = np.maximum(scores[i], affinity(pred_center, pred_size, boxes, .45))
            else:
                if gap <= 2:
                    pred = center[0].copy()
                    if motion is not None and gap == 1:
                        tree, shifts = motion
                        dist, idx = tree.query(pred, k=min(12, len(shifts)))
                        if np.median(dist) < max(80., 3 * size.max()):
                            pred += np.median(shifts[idx], axis=0)
                    scores[i] = affinity(pred, size[0], boxes, .65 if gap == 1 else .45)
                if track.xyz is not None and projection is not None:
                    q = projection @ track.xyz
                    if q[2] > 0:
                        last_p = track.rays[-1][0]
                        old_z = (last_p @ track.xyz)[2]
                        old_size = track.rays[-1][2]
                        scores[i] = np.maximum(scores[i], affinity(q[:2] / q[2], old_size * old_z / q[2], boxes, .48))
        assigned = {j: self.tracks[i] for i, j in assign(scores)}
        observations = []
        for j, box in enumerate(boxes):
            track = assigned.get(j)
            if track is None:
                track = Track(len(self.tracks) + 1)
                self.tracks.append(track)
            elif index - track.last_frame > 2:
                self.relocalized += 1
            track.hits += 1
            track.last_frame, track.last_box = index, box.copy()
            if projection is not None:
                track.rays.append((projection, centers[j], sizes[j]))
                # Preserve a long baseline together with recent views.
                if len(track.rays) > 24:
                    track.rays.pop(1 + track.hits % 12)
                if len(track.rays) >= 3 and (track.hits <= 6 or track.hits % 4 == 0):
                    track.xyz = triangulate(track.rays)
            observations.append({"id": track.id, "box": box.tolist()})
        return observations


def sparse_links(history, image, index, sift):
    """Map earlier observations into this view only inside a supported overlap."""
    h, w = image.shape[:2]
    scale = min(1., 800 / max(h, w))
    thumb = cv.resize(image, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)
    current = revisit.extract(index, thumb, sift, 1200)
    factor = np.array([current.size[0] / w, current.size[1] / h])
    candidates = defaultdict(list)
    for previous, old_factor, observations in history:
        pair = revisit.evaluate_pair(previous, current, 1, cv.BFMatcher(cv.NORM_L2))
        if pair.matrix is None:
            continue
        for item in observations:
            box = np.asarray(item["box"]).reshape(2, 2) * old_factor
            center = box.mean(axis=0)
            if cv.pointPolygonTest(pair.hulls[0], tuple(center), False) < 0:
                continue
            corners = np.array([box[0], [box[1, 0], box[0, 1]], box[1], [box[0, 0], box[1, 1]]])
            mapped = revisit.project(corners, pair.matrix) / factor
            candidates[item["id"]].append((mapped.mean(axis=0), np.ptp(mapped, axis=0)))
    return current, factor, candidates


class Geometry:
    def __init__(self, directory, names):
        self.cameras = posed_fruit.read_cameras(directory / "cameras.bin")
        self.binary = directory / "images.bin"
        registered = posed_fruit.read_images(self.binary, self.cameras)
        self.registered = {im.name: im for im in registered}
        if set(names) != set(self.registered):
            raise ValueError("COLMAP names must match every input image exactly")
        self.previous = None

    def frame(self, name, shape=None):
        im = self.registered[name]
        cam = self.cameras[im.camera_id]
        if shape is not None and shape != (cam.height, cam.width):
            raise ValueError(f"{name}: pixel dimensions {shape} differ from COLMAP {(cam.height, cam.width)}")
        with self.binary.open("rb") as f:
            f.seek(im.feature_offset)
            features = np.fromfile(f, dtype=posed_fruit.FEATURE, count=im.feature_count)
        motion = feature_motion(self.previous, features)
        self.previous = features
        return camera_projection(im, cam), motion


def run(images, model, device, geometry=None, min_views=None, img_size=640, confidence=.4):
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise ValueError(f"No image frames in {images}")
    if not geometry and len(files) > 60:
        raise ValueError("Provide COLMAP geometry for dense scans with more than 60 views")
    min_views = min_views if min_views is not None else (3 if geometry else 1)
    if min_views < 1:
        raise ValueError("Minimum views must be positive")
    scan, history, frames = Scan(), [], []
    sift = cv.SIFT_create(nfeatures=1200) if not geometry else None
    poses = Geometry(geometry, [p.name for p in files]) if geometry else None
    for index, path in enumerate(files):
        flags = cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION if geometry else cv.IMREAD_COLOR
        image = cv.imread(str(path), flags)
        if image is None:
            raise ValueError(f"Unreadable frame {path}")
        result, = model.predict(image, classes=[0], conf=confidence, imgsz=img_size, device=device, verbose=False, save=False)
        boxes = result.boxes.xyxy.cpu().numpy().astype(float)
        projection = motion = candidates = None
        if geometry:
            projection, motion = poses.frame(path.name, image.shape[:2])
        else:
            descriptor, factor, candidates = sparse_links(history, image, index, sift)
        observations = scan.update(index, boxes, projection, motion, candidates)
        if not geometry:
            history.append((descriptor, factor, observations))
        frames.append({"name": path.name, "observations": observations})
    return {"frames": frames, "counted_ids": [t.id for t in scan.tracks if t.hits >= min_views],
            "minimum_views": min_views, "tracks_by_view_count": dict(Counter(t.hits for t in scan.tracks)),
            "peak_single_view": max(len(f["observations"]) for f in frames),
            "reassociation_after_two_frames": scan.relocalized,
            "mode": "posed_sequence" if geometry else "sparse_photos"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("--geometry", type=Path, help="directory with PINHOLE COLMAP cameras.bin and images.bin")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--min-views", type=int)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=.4)
    args = p.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(args.model.resolve(strict=True)))
    if model.task not in ("detect", "segment") or model.names != {0: "fruit"}:
        p.error("Expected a single-class fruit detector or segmenter")
    if not 0 < args.conf < 1 or args.imgsz < 32:
        p.error("Expected confidence between 0 and 1 and image size >= 32")
    result = run(args.images, model, args.device, args.geometry, args.min_views, args.imgsz, args.conf)
    result.update(model=str(args.model.resolve()), confidence=args.conf, image_size=args.imgsz)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
    print(f"{len(result['counted_ids'])} estimated distinct observed fruit across {len(result['frames'])} frames")


if __name__ == "__main__":
    main()
