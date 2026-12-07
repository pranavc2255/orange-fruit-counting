"""Prepare the MOrangeT development split and train a YOLO26n fruit detector."""

import argparse
import configparser
import hashlib
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path


SPLITS = {"train": ("V04", "V05", "V07"), "val": ("V11",)}
SOURCE = Path("data/external/moranget-development")
STRIDE = 8
ARCHITECTURE = "yolo26n.yaml"
SEED = 41


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def local_path(base, relative):
    """Keep reads on the named development paths, including when a link is broken."""
    for part in relative.parts:
        base /= part
        if base.is_symlink():
            raise ValueError(f"Symbolic links are not supported: {base}")
    return base


def project_path(root, path):
    path = path if path.is_absolute() else root / path
    resolved = path.resolve()
    if root not in resolved.parents or root / "data/external" in (resolved, *resolved.parents):
        raise ValueError(f"Choose a path inside {root} and outside data/external: {path}")
    return resolved


def new_output(root, path):
    if (root / path).is_symlink():
        raise FileExistsError(root / path)
    output = project_path(root, path)
    if output.exists():
        raise FileExistsError(output)
    return output


def dataset_yaml(directory):
    return f"path: {json.dumps(str(directory), ensure_ascii=False)}\ntrain: train/images\nval: val/images\nnames: [fruit]\n"


def frame_inventory(sequence):
    metadata = local_path(sequence, Path("seqinfo.ini"))
    length, metadata_hash = None, None
    if metadata.exists():
        raw = metadata.read_bytes()
        config = configparser.ConfigParser(interpolation=None)
        config.read_string(raw.decode("utf-8-sig"), source=str(metadata))
        length = config.getint("Sequence", "seqLength")
        if length < 1:
            raise ValueError(f"{metadata}: seqLength must be positive")
        metadata_hash = sha(raw)

    images = local_path(sequence, Path("images"))
    indexed = {}
    for image in sorted(images.iterdir()):
        if image.suffix.lower() != ".jpg":
            continue
        match = re.fullmatch(r"frame-([0-9]{4,})\.jpg", image.name)
        frame = int(match[1]) if match else 0
        if frame < 1 or (frame - 1) % STRIDE or image.name != f"frame-{frame:04d}.jpg":
            raise ValueError(f"{image}: expected a canonical frame from 1, 9, 17, ...")
        indexed[frame] = local_path(images, Path(image.name))
    if length is not None:
        expected = set(range(1, length + 1, STRIDE))
        missing, extra = sorted(expected - indexed.keys()), sorted(indexed.keys() - expected)
        if missing or extra:
            raise ValueError(f"{sequence}: partial or invalid stride (missing {missing}, extra {extra})")
    if not indexed:
        raise ValueError(f"{images}: no sampled frames")
    return indexed, length, metadata_hash


def yolo_labels(boxes, width, height):
    rows = []
    for left, top, right, bottom in boxes:
        x1, y1 = max(0, left), max(0, top)
        x2, y2 = min(width, right), min(height, bottom)
        if x2 <= x1 or y2 <= y1:
            continue
        values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                  (x2 - x1) / width, (y2 - y1) / height)
        rows.append("0 " + " ".join(f"{value:.12g}" for value in values) + "\n")
    return "".join(rows).encode("ascii"), len(rows)


def prepare(root, output):
    from PIL import Image, ImageOps

    from score_scan import read_references

    source = local_path(root, SOURCE)
    output = new_output(root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    provenance = {"source": str(source), "stride": STRIDE, "first_frame": 1,
                  "splits": SPLITS, "class_id": 0, "class_name": "fruit",
                  "mot_filter": "active, class 1, visibility > 0",
                  "mot_origin": 1, "sequences": {}}
    with tempfile.TemporaryDirectory(prefix=".adapt-moranget-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        with (stage / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for split, scenes in SPLITS.items():
                (stage / split / "images").mkdir(parents=True)
                (stage / split / "labels").mkdir()
                for scene in scenes:
                    sequence = local_path(source, Path(scene))
                    images, length, metadata_hash = frame_inventory(sequence)
                    gt = local_path(sequence, Path("gt/gt.txt"))
                    if not gt.is_file():
                        raise FileNotFoundError(gt)
                    refs = read_references(gt, length if length is not None else float("inf"))
                    provenance["sequences"][scene] = {
                        "gt": gt.relative_to(source).as_posix(), "gt_sha256": sha(gt.read_bytes()),
                        "seq_length": length, "seqinfo_sha256": metadata_hash, "frames": len(images),
                    }
                    for frame, image in sorted(images.items()):
                        raw = image.read_bytes()
                        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as decoded:
                            width, height = ImageOps.exif_transpose(decoded).size
                        labels, count = yolo_labels(refs[frame].values(), width, height)
                        stem = f"{scene}-{image.stem}"
                        image_path = Path(split) / "images" / f"{stem}.jpg"
                        label_path = Path(split) / "labels" / f"{stem}.txt"
                        (stage / image_path).write_bytes(raw)
                        (stage / label_path).write_bytes(labels)
                        row = dict(split=split, scene=scene, frame=frame, width=width, height=height,
                                   source_image=image.relative_to(source).as_posix(), count=count,
                                   image=image_path.as_posix(), label=label_path.as_posix(),
                                   image_sha256=sha(raw), label_sha256=sha(labels))
                        manifest.write(json.dumps(row) + "\n")
        (stage / "data.yaml").write_text(dataset_yaml(output), encoding="utf-8")
        provenance["manifest_sha256"] = sha((stage / "manifest.jsonl").read_bytes())
        write_json(stage / "provenance.json", provenance)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return output / "data.yaml"


def verify_dataset(data):
    directory = data.parent
    if data.name != "data.yaml" or data.read_bytes() != dataset_yaml(directory).encode("utf-8"):
        raise ValueError("Use the data.yaml generated by adapt_moranget.py prepare")
    manifest = local_path(directory, Path("manifest.jsonl")).read_bytes()
    provenance = local_path(directory, Path("provenance.json")).read_bytes()
    if sha(manifest) != json.loads(provenance)["manifest_sha256"]:
        raise ValueError("Manifest differs from preparation provenance")
    seen = {}
    for line in manifest.splitlines():
        row = json.loads(line)
        split, scene, frame = row["split"], row["scene"], row["frame"]
        if scene not in SPLITS.get(split, ()) or type(frame) is not int or frame < 1 or (frame - 1) % STRIDE:
            raise ValueError(f"Unexpected split or frame in manifest: {split}/{scene}/{frame}")
        stem = f"{scene}-frame-{frame:04d}"
        for key, suffix in (("image", ".jpg"), ("label", ".txt")):
            relative = Path(split) / (key + "s") / (stem + suffix)
            if relative.as_posix() != row[key] or relative in seen:
                raise ValueError(f"Unexpected or duplicate manifest entry: {row[key]}")
            seen[relative] = row[key + "_sha256"]
    for split, scenes in SPLITS.items():
        for kind in ("images", "labels"):
            folder = Path(split) / kind
            actual = {path.relative_to(directory) for path in local_path(directory, folder).iterdir()}
            expected = {path for path in seen if path.parent == folder}
            if actual != expected or {path.name.split("-", 1)[0] for path in expected} != set(scenes):
                raise ValueError(f"Staged {folder} differs from manifest or lacks a development scene")
    for path, expected_hash in seen.items():
        if sha(local_path(directory, path).read_bytes()) != expected_hash:
            raise ValueError(f"Staged file differs from manifest: {path}")
    return {"manifest_sha256": sha(manifest), "provenance_sha256": sha(provenance)}


def load_detector(weights):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.utils.torch_utils import init_seeds

    init_seeds(SEED, deterministic=True)
    model = YOLO(ARCHITECTURE).load(str(weights))
    if not isinstance(model.ckpt.get("ema") or model.ckpt.get("model"), SegmentationModel):
        raise ValueError(f"Expected an Ultralytics segmentation checkpoint: {weights}")
    return model


def train(root, data, weights, output):
    data = project_path(root, data)
    output = new_output(root, output)
    if data.parent == output or data.parent in output.parents:
        raise ValueError("Choose a training output outside the prepared dataset")
    weights = (root / weights).resolve(strict=True)
    if not weights.is_file() or weights.suffix != ".pt":
        raise ValueError("Provide an existing local segmentation .pt checkpoint")
    provenance = verify_dataset(data)
    weights_hash = sha(weights.read_bytes())

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "artifacts/ultralytics-config"))
    import torch
    import ultralytics

    config = dict(data=str(data), project=str(output.parent), name=output.name, exist_ok=True,
                  imgsz=1280, batch=4, epochs=40, seed=SEED, deterministic=True, workers=4, amp=True,
                  device=0, task="detect", val=True, split="val", save=True, plots=False, close_mosaic=5)
    model = load_detector(weights)
    gpu = torch.cuda.get_device_name(0)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "experiment.json", dict(
        config=config, architecture=ARCHITECTURE, weights=str(weights), weights_sha256=weights_hash,
        data_yaml_sha256=sha(data.read_bytes()), **provenance,
        validation_scenes=SPLITS["val"], selection="Ultralytics validation fitness",
        torch=torch.__version__, ultralytics=ultralytics.__version__, cuda=torch.version.cuda, gpu=gpu,
    ))
    started = time.monotonic()
    model.train(**config)
    best = output / "weights/best.pt"
    write_json(output / "completed.json", dict(
        best_sha256=sha(best.read_bytes()), elapsed_seconds_this_invocation=time.monotonic() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    ))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="stage stride-8 training and validation images and box labels")
    training = commands.add_parser("train", help="train under the project's GPU runner")
    for command in (prep, training):
        command.add_argument("--root", type=Path, required=True, help="native fruit-counting project root")
        command.add_argument("--output", type=Path, required=True, help="new path inside the native project root")
    training.add_argument("--data", type=Path, required=True, help="data.yaml generated by prepare")
    training.add_argument("--weights", type=Path, required=True, help="original local YOLO26n segmentation .pt")
    args = parser.parse_args()
    try:
        root = args.root.resolve(strict=True)
        if args.command == "prepare":
            print(prepare(root, args.output))
        else:
            print(train(root, args.data, args.weights, args.output))
    except (OSError, ValueError, configparser.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
