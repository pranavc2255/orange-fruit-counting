"""Propose observed-fruit groups from an undistorted COLMAP sparse reconstruction."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations
import json
import math
import os
from pathlib import Path
import struct

import cv2 as cv
import numpy as np


CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4)}
FEATURE = np.dtype([("xy", "<f8", (2,)), ("id", "<u8")])
INVALID_ID = np.iinfo(np.uint64).max
POLYGON_MARGIN = 1.0
MIN_SHARED = 3
MIN_FRACTION = 0.50
MIN_JACCARD = 0.35
MIN_LEAD = 2
MIN_RATIO = 1.5
MAX_CROP_GROUPS = 5
MAX_CROP_VIEWS = 4


@dataclass(frozen=True)
class Camera:
    model: str
    width: int
    height: int
    params: tuple


@dataclass(frozen=True)
class Image:
    image_id: int
    camera_id: int
    name: str
    qvec: tuple
    tvec: tuple
    feature_offset: int
    feature_count: int

    def pose(self):
        w, x, y, z = np.asarray(self.qvec) / math.hypot(*self.qvec)
        rotation = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
        ])
        return {
            "world_to_camera_qwxyz": self.qvec,
            "world_to_camera_translation": self.tvec,
            "camera_center_world": (-rotation.T @ self.tvec).tolist(),
        }


@dataclass
class Observation:
    observation_id: int
    image_id: int
    detection_index: int
    confidence: float
    polygon: np.ndarray | None = None
    landmarks: dict = field(default_factory=dict)


class ColmapBinary:
    """Bounds-check variable-length fields before reading or seeking."""

    def __init__(self, stream):
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size

    def require(self, count):
        if count > self.size - self.stream.tell():
            raise ValueError(f"{self.stream.name}: truncated COLMAP record at byte {self.stream.tell()}")

    def unpack(self, layout):
        record = struct.Struct("<" + layout)
        self.require(record.size)
        data = self.stream.read(record.size)
        if len(data) != record.size:
            raise ValueError(f"{self.stream.name}: truncated COLMAP record")
        return record.unpack(data)

    def name(self):
        # A relative filename can include directories, within the usual OS path limit.
        data = bytearray()
        for _ in range(4096):
            value, = self.unpack("B")
            if value == 0:
                return data.decode("utf-8")
            data.append(value)
        raise ValueError(f"{self.stream.name}: unterminated or overlong image name")

    def finish(self):
        if self.stream.tell() != self.size:
            raise ValueError(f"{self.stream.name}: unexpected bytes after COLMAP records")


def read_cameras(path):
    cameras = {}
    with path.open("rb") as stream:
        reader = ColmapBinary(stream)
        count, = reader.unpack("Q")
        reader.require(count * 48)  # Smallest supported camera record.
        for _ in range(count):
            camera_id, model_id, width, height = reader.unpack("IiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Camera {camera_id}: expected undistorted SIMPLE_PINHOLE or PINHOLE (model {model_id})")
            name, param_count = CAMERA_MODELS[model_id]
            params = reader.unpack("d" * param_count)
            if (camera_id in cameras or not width or not height
                    or not all(map(math.isfinite, params)) or min(params[:-2]) <= 0):
                raise ValueError(f"Invalid or duplicate camera {camera_id}")
            cameras[camera_id] = Camera(name, width, height, params)
        reader.finish()
    return cameras


def read_images(path, cameras):
    images = {}
    names = set()
    with path.open("rb") as stream:
        reader = ColmapBinary(stream)
        count, = reader.unpack("Q")
        reader.require(count * 73)  # Fixed pose, at least one name byte, point count.
        for _ in range(count):
            image_id, *pose, camera_id = reader.unpack("I7dI")
            name = reader.name()
            points, = reader.unpack("Q")
            path_parts = name.split("/")
            if (image_id in images or name in names or camera_id not in cameras
                    or any(part in ("", ".", "..") for part in path_parts) or "\\" in name):
                raise ValueError(f"Invalid or duplicate image entry {image_id}: {name!r}")
            qvec, tvec = tuple(pose[:4]), tuple(pose[4:])
            if not all(map(math.isfinite, pose)) or not math.isclose(math.hypot(*qvec), 1, abs_tol=1e-5):
                raise ValueError(f"{name}: invalid COLMAP pose")
            size = points * FEATURE.itemsize
            reader.require(size)
            images[image_id] = Image(image_id, camera_id, name, qvec, tvec, stream.tell(), points)
            names.add(name)
            stream.seek(size, os.SEEK_CUR)
        reader.finish()
    return sorted(images.values(), key=lambda image: image.name)


def sample_indices(total, limit):
    count = min(total, limit)
    if count == 0:
        return []
    if count == 1:
        return [(total - 1) // 2]
    span = count - 1
    return [(i * (total - 1) + span // 2) // span for i in range(count)]


def load_image(root, image, camera):
    path = (root / image.name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{image.name}: resolves outside the scene images directory")
    pixels = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    expected = (camera.height, camera.width)
    if pixels is None or pixels.shape[:2] != expected:
        size = "unreadable" if pixels is None else str(pixels.shape[:2][::-1])
        raise ValueError(f"{image.name}: expected undistorted size {expected[::-1]}, got {size}")
    return pixels


def detect(model, pixels, image_id, first_id, device, conf):
    result, = model.predict(pixels, device=device, conf=conf, classes=[0], imgsz=640,
                            verbose=False, save=False)
    if result.boxes is None or not len(result.boxes):
        return []
    classes = result.boxes.cls.tolist()
    scores = result.boxes.conf.tolist()
    polygons = result.masks.xy if result.masks is not None else [None] * len(classes)
    if len(polygons) != len(classes):
        raise ValueError(f"Image {image_id}: model returned misaligned masks and boxes")
    observations = []
    for index, (class_id, score, polygon) in enumerate(zip(classes, scores, polygons)):
        if class_id != 0 or score < conf:
            continue
        if polygon is not None:
            polygon = np.asarray(polygon, dtype=np.float32)
            if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                    or not np.isfinite(polygon).all() or cv.contourArea(polygon) <= 0):
                polygon = None
        observations.append(Observation(first_id + len(observations), image_id, index, score, polygon))
    return observations


def assign_landmarks(features, observations, width, height):
    """Keep each reconstructed ID at most once per frame and only in a clear interior."""
    linked = features["id"] != INVALID_ID
    registered = features[linked]
    xy = registered["xy"]
    in_frame = ((xy >= (0, 0)) & (xy < (width, height))).all(axis=1)
    ids = registered["id"]
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    unique = counts[inverse] == 1
    candidates = in_frame & unique
    xy = xy[candidates] - 0.5  # COLMAP corner origin to OpenCV pixel centers.
    ids = ids[candidates]
    nearby = np.zeros(len(ids), dtype=np.int32)
    owner = np.full(len(ids), -1, dtype=np.int32)
    for index, observation in enumerate(observations):
        contour = observation.polygon
        if contour is None:
            continue
        lower = contour.min(axis=0) - POLYGON_MARGIN
        upper = contour.max(axis=0) + POLYGON_MARGIN
        for location in np.flatnonzero(((xy >= lower) & (xy <= upper)).all(axis=1)):
            distance = cv.pointPolygonTest(contour, tuple(xy[location]), True)
            if distance >= -POLYGON_MARGIN:
                nearby[location] += 1
                if distance > POLYGON_MARGIN:
                    owner[location] = index
    assigned = (nearby == 1) & (owner >= 0)
    for i in np.flatnonzero(assigned):
        observations[owner[i]].landmarks[int(ids[i])] = xy[i].tolist()
    return {
        "features": len(features),
        "without_3d_id": int((~linked).sum()),
        "duplicate_id_features": int((~unique).sum()),
        "invalid_position_features": int((unique & ~in_frame).sum()),
        "outside_polygons": int((nearby == 0).sum()),
        "near_polygon_boundary": int(((nearby == 1) & (owner < 0)).sum()),
        "ambiguous_polygon": int((nearby > 1).sum()),
        "assigned_landmarks": int(assigned.sum()),
    }


def pair_evidence(observations):
    by_id = {item.observation_id: item for item in observations}
    tracks = defaultdict(list)
    for item in observations:
        for landmark in item.landmarks:
            tracks[landmark].append(item.observation_id)
    shared = defaultdict(list)
    for landmark, ids in tracks.items():
        for a, b in combinations(sorted(ids), 2):
            if by_id[a].image_id != by_id[b].image_id:
                shared[a, b].append(landmark)
    rivals = defaultdict(list)
    for (a, b), ids in shared.items():
        rivals[a, by_id[b].image_id].append((len(ids), b))
        rivals[b, by_id[a].image_id].append((len(ids), a))
    for choices in rivals.values():
        choices.sort(reverse=True)

    edges = []
    for (a, b), ids in sorted(shared.items()):
        count = len(ids)
        frame_a, frame_b = by_id[a].image_id, by_id[b].image_id
        size_a, size_b = len(by_id[a].landmarks), len(by_id[b].landmarks)
        fractions = (count / size_a, count / size_b)
        jaccard = count / (size_a + size_b - count)
        alternatives = [
            next((choice for choice in rivals[own, frame] if choice[1] != match), (0, None))
            for own, frame, match in [(a, frame_b, b), (b, frame_a, a)]
        ]
        if count < MIN_SHARED:
            status = "insufficient_shared_landmarks"
        elif any(count - other < MIN_LEAD or count < MIN_RATIO * other for other, _ in alternatives):
            status = "ambiguous_alternative"
        elif min(fractions) < MIN_FRACTION or jaccard < MIN_JACCARD:
            status = "low_landmark_overlap"
        else:
            status = "proposed"
        edges.append({
            "edge_id": len(edges),
            "observations": [a, b],
            "image_ids": [frame_a, frame_b],
            "shared_landmark_ids": sorted(ids),
            "shared_count": count,
            "landmark_counts": [size_a, size_b],
            "shared_fractions": fractions,
            "jaccard": jaccard,
            "strongest_alternatives": [
                {"observation_id": alternate, "shared_count": other} for other, alternate in alternatives
            ],
            "pair_status": status,
            "group_status": None,
        })
    return edges


def cluster(observations, edges):
    """Admit a component only when its transitive links leave no explicit conflict."""
    neighbors = {item.observation_id: [] for item in observations}
    by_id = {item.observation_id: item for item in observations}
    vetoes = defaultdict(list)
    for edge in edges:
        a, b = edge["observations"]
        if edge["pair_status"] == "proposed":
            neighbors[a].append(edge)
            neighbors[b].append(edge)
        elif edge["shared_count"] >= MIN_SHARED:
            vetoes[a].append(edge)

    groups, conflicts = [], []
    visited = set()
    for start in neighbors:
        if start in visited:
            continue
        members, links, pending = {start}, set(), [start]
        while pending:
            current = pending.pop()
            for edge in neighbors[current]:
                links.add(edge["edge_id"])
                for item in edge["observations"]:
                    if item not in members:
                        members.add(item)
                        pending.append(item)
        visited.update(members)
        if not links:
            continue
        image_counts = Counter(by_id[item].image_id for item in members)
        repeated_images = sorted(image for image, count in image_counts.items() if count > 1)
        blocked_edges = sorted(
            edge["edge_id"] for item in members for edge in vetoes[item]
            if edge["observations"][1] in members
        )
        link_ids = sorted(links)
        if repeated_images or blocked_edges:
            for i in link_ids:
                edges[i]["group_status"] = "withheld_conflicting_component"
            conflicts.append({
                "observations": sorted(members),
                "proposed_edge_ids": link_ids,
                "repeated_image_ids": repeated_images,
                "veto_edge_ids": blocked_edges,
            })
            continue
        for i in link_ids:
            edges[i]["group_status"] = "included"
        landmark_ids = sorted({point for i in link_ids for point in edges[i]["shared_landmark_ids"]})
        common_ids = set.intersection(*(set(by_id[item].landmarks) for item in sorted(members)))
        groups.append({
            "observations": sorted(members),
            "view_count": len(members),
            "edge_ids": link_ids,
            "shared_landmark_ids": landmark_ids,
            "common_to_all_views_landmark_ids": sorted(common_ids),
            "minimum_edge_shared_count": min(edges[i]["shared_count"] for i in link_ids),
            "minimum_edge_jaccard": min(edges[i]["jaccard"] for i in link_ids),
        })
    groups.sort(key=lambda group: (-len(group["common_to_all_views_landmark_ids"]),
                                   -group["minimum_edge_shared_count"],
                                   -group["minimum_edge_jaccard"],
                                   -group["view_count"], group["observations"]))
    for i, group in enumerate(groups, 1):
        group["group_id"] = i
    return groups, conflicts


def save_crops(output, root, groups, edges, observations, images, cameras):
    if not groups:
        return
    by_id = {item.observation_id: item for item in observations}
    folder = output / "crops"
    folder.mkdir()
    rank = {im.image_id: i for i, im in enumerate(sorted(images.values(), key=lambda im: im.name))}
    def span(group):
        positions = [rank[by_id[o].image_id] for o in group["observations"]]
        return max(positions) - min(positions)
    selected_groups = {g["group_id"]: g for g in groups[:MAX_CROP_GROUPS]}
    for group in sorted(groups, key=span, reverse=True)[:MAX_CROP_GROUPS]:
        selected_groups[group["group_id"]] = group
    for group in selected_groups.values():
        members = group["observations"]
        crop_members = [members[i] for i in sample_indices(len(members), MAX_CROP_VIEWS)]
        previews = []
        for member in crop_members:
            item = by_id[member]
            image = images[item.image_id]
            pixels = load_image(root, image, cameras[image.camera_id])
            x, y, w, h = cv.boundingRect(item.polygon)
            pad = max(8, round(0.2 * max(w, h)))
            left, top = max(0, x - pad), max(0, y - pad)
            patch = pixels[top:y + h + pad, left:x + w + pad].copy()
            origin = np.array([left, top])
            shared = {
                point for i in group["edge_ids"] if item.observation_id in edges[i]["observations"]
                for point in edges[i]["shared_landmark_ids"]
            }
            cv.polylines(patch, [np.rint(item.polygon - origin).astype(np.int32)],
                         True, (255, 220, 40), 2)
            for point in sorted(shared):
                location = tuple(np.rint(item.landmarks[point] - origin).astype(int))
                cv.circle(patch, location, 3, (0, 245, 255), -1, cv.LINE_AA)
            height, width = patch.shape[:2]
            scale = min(280 / width, 250 / height)
            resized = cv.resize(patch, (max(1, round(width * scale)), max(1, round(height * scale))),
                                interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
            tile = np.full((282, 300, 3), 24, dtype=np.uint8)
            h, w = resized.shape[:2]
            left, top = (300 - w) // 2, (258 - h) // 2
            tile[top:top+h, left:left+w] = resized
            cv.putText(tile, f"Image {image.image_id} / observation {item.observation_id}", (8, 273),
                       cv.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv.LINE_AA)
            previews.append(tile)
        path = folder / f"group-{group['group_id']:03d}.jpg"
        if not cv.imwrite(str(path), np.hstack(previews)):
            raise OSError(f"Could not write {path}")
        group["crop"] = path.relative_to(output).as_posix()
        group["crop_observations"] = crop_members


def local_model(path):
    from ultralytics import YOLO

    model = YOLO(str(path))
    if model.task != "segment" or model.names != {0: "fruit"}:
        raise ValueError(f"Expected a single-class fruit segmenter, found {model.task!r}, {model.names}")
    return model


def run(args, model_factory=local_model):
    if args.max_images < 1 or not 0 <= args.conf <= 1:
        raise ValueError("Expected --max-images >= 1 and 0 <= --conf <= 1")
    scene = args.scene.resolve(strict=True)
    root = (scene / "images").resolve(strict=True)
    sparse = scene / "sparse" / "0"
    model_path = args.model.resolve(strict=True)
    output = args.output.resolve()
    if not root.is_dir() or not model_path.is_file() or model_path.suffix.lower() != ".pt":
        raise ValueError("Expected an images directory and a local .pt checkpoint")
    if output.is_relative_to(scene) or output.is_relative_to(root) or output.is_relative_to(sparse.resolve()):
        raise ValueError("--output must be outside the source scene")
    if output.exists() or args.output.is_symlink():
        raise FileExistsError(f"--output must be fresh: {args.output}")
    cameras = read_cameras(sparse / "cameras.bin")
    images_path = sparse / "images.bin"
    registered = read_images(images_path, cameras)
    if not registered:
        raise ValueError("No registered images in images.bin")

    model = model_factory(model_path)
    samples, observations = [], []
    images = {}
    with images_path.open("rb") as stream:
        for rank in sample_indices(len(registered), args.max_images):
            image = registered[rank]
            images[image.image_id] = image
            camera = cameras[image.camera_id]
            pixels = load_image(root, image, camera)
            items = detect(model, pixels, image.image_id, len(observations), args.device, args.conf)
            stream.seek(image.feature_offset)
            features = np.fromfile(stream, dtype=FEATURE, count=image.feature_count)
            if len(features) != image.feature_count:
                raise ValueError(f"{image.name}: truncated feature records")
            feature_stats = assign_landmarks(features, items, camera.width, camera.height)
            samples.append({
                "filename_rank": rank, "image_id": image.image_id, "filename": image.name,
                "camera_id": image.camera_id, "pose": image.pose(), "features": feature_stats,
                "observations": [item.observation_id for item in items],
            })
            observations.extend(items)

    edges = pair_evidence(observations)
    groups, conflicts = cluster(observations, edges)
    membership = {item: group["group_id"] for group in groups for item in group["observations"]}
    singletons = [item for item in observations if item.observation_id not in membership]
    counts = {
        "registered_images": len(registered),
        "sampled_images": len(samples),
        "observations": len(observations),
        "observations_without_valid_polygon": sum(item.polygon is None for item in observations),
        "observations_in_candidate_groups": len(membership),
        "candidate_multi_view_groups": len(groups),
        "unmatched_singleton_observations": len(singletons),
        "unmatched_without_assigned_landmarks": sum(not item.landmarks for item in singletons),
        "withheld_conflicting_components": len(conflicts),
        "unmatched_in_conflicting_components": sum(len(component["observations"]) for component in conflicts),
        "edges_by_pair_status": dict(Counter(edge["pair_status"] for edge in edges)),
    }
    for sample in samples:
        sample["unmatched_observations"] = sum(item not in membership for item in sample["observations"])

    output.mkdir(parents=True, exist_ok=False)
    save_crops(output, root, groups, edges, observations, images, cameras)
    report = {
        "interpretation": ("Candidate multi-view associations and unmatched detections are hypotheses "
                           "from the sampled views, without independent identity or tree-yield validation."),
        "scene": str(scene),
        "model": str(model_path),
        "settings": {
            "device": args.device, "max_images": args.max_images, "confidence": args.conf, "class_id": 0,
            "inference_image_size": 640,
            "sampling": "Lexicographic registered filenames, evenly spaced ranks including endpoints "
                        "when sampling at least two images, lower middle rank for one image",
            "polygon_margin_px": POLYGON_MARGIN,
            "minimum_shared_ids": MIN_SHARED, "minimum_shared_fraction_each": MIN_FRACTION,
            "minimum_jaccard": MIN_JACCARD, "minimum_shared_id_lead": MIN_LEAD,
            "minimum_shared_id_ratio": MIN_RATIO,
            "landmark_source": "Non-sentinel 3D IDs from images.bin; duplicate IDs within a frame excluded",
            "reported_edges": "Cross-frame observation pairs with at least one shared assigned landmark",
            "clustering": "Proposed-edge components with repeated frames or internal rejected edges "
                          "with three or more shared landmarks are withheld in full",
            "crop_legend": "Cyan polygon outlines and yellow landmarks shared on included group edges",
        },
        "counts": counts,
        "cameras": {i: asdict(camera) for i, camera in cameras.items()},
        "samples": samples,
        "observations": [{
            "observation_id": item.observation_id, "image_id": item.image_id,
            "detection_index": item.detection_index, "confidence": item.confidence,
            "has_valid_polygon": item.polygon is not None,
            "assigned_landmark_ids": sorted(item.landmarks), "group_id": membership.get(item.observation_id),
        } for item in observations],
        "edges": edges,
        "candidate_groups": groups,
        "conflicting_components": conflicts,
        "unmatched_observation_ids": [item.observation_id for item in singletons],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True,
                        help="undistorted scene with images/ and sparse/0/{images,cameras}.bin")
    parser.add_argument("--model", type=Path, required=True, help="local fruit segmentation .pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory outside the scene")
    parser.add_argument("--device", default="cpu", help="Ultralytics inference device (default: cpu)")
    parser.add_argument("--max-images", type=int, default=36, help="registered image sample cap (default: 36)")
    parser.add_argument("--conf", type=float, default=0.4, help="minimum detection confidence (default: 0.4)")
    args = parser.parse_args()
    try:
        counts = run(args)
    except (OSError, ValueError, RuntimeError, ImportError, cv.error) as exc:
        parser.exit(1, f"posed_fruit: {exc}\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
