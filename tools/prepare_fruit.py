"""Stage and fingerprint the original audited fruit segmentation export."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
from audit_data import domain, family


EXPECTED = {"train": (138, 2206), "valid": (28, 143), "test": (18, 78)}
# Reviewed images with visible fruit and empty annotation files.
EXCLUDED_TRAIN = {"jd_home_47", "jd_home_49"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_staged(directory, splits):
    """Catch staged images, labels or training membership changed after preparation."""
    manifest = directory / "manifest.jsonl"
    policy_path = Path(__file__).resolve().parents[1] / "configs/nano-shuffle1-policy.json"
    expected_hash = json.loads(policy_path.read_text())["manifest_sha256"]
    if digest(manifest.read_bytes()) != expected_hash:
        raise ValueError("Staged manifest differs from the reviewed export")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for row in rows:
        if row["split"] in splits:
            for key in ("image", "label"):
                if digest((directory / row[key]).read_bytes()) != row[key + "_sha256"]:
                    raise ValueError(f"Staged file differs from manifest: {row[key]}")
    if "train" in splits:
        expected = ["./" + r["image"] for r in rows if r["split"] == "train" and r["family"] not in EXCLUDED_TRAIN]
        if (directory / "train-reviewed.txt").read_text().splitlines() != expected:
            raise ValueError("Training membership differs from label review")
    expected_yaml = dataset_yaml(directory)
    if (directory / "data.yaml").read_text() != expected_yaml:
        raise ValueError("Dataset YAML no longer points at the reviewed splits")
    return rows


def dataset_yaml(directory):
    return f"path: {json.dumps(str(directory))}\ntrain: train-reviewed.txt\nval: valid/images\ntest: test/images\nnames: [fruit]\n"


def polygons(text):
    result = []
    for row in text.splitlines():
        if not row.strip():
            continue
        cls, *values = row.split()
        coords = list(map(float, values))
        if cls != "0" or len(coords) < 6 or len(coords) % 2:
            raise ValueError("Expected a class-0 segmentation polygon")
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError("Polygon outside image bounds")
        points = list(zip(coords[::2], coords[1::2]))
        area2 = sum(x*v-y*u for (x, y), (u, v) in zip(points, points[1:]+points[:1]))
        if abs(area2) < 1e-12:
            raise ValueError("Degenerate polygon")
        result.append(points)
    return result


def content(root, split):
    images = sorted((root / split / "images").glob("*.jpg"))
    labels = set((root / split / "labels").glob("*.txt"))
    expected = {root / split / "labels" / (im.stem + ".txt") for im in images}
    if labels != expected:
        raise ValueError(f"{split}: unmatched labels or images")
    for image in images:
        yield image.relative_to(root), (root / split / "labels" / (image.stem + ".txt")).relative_to(root)


def training_review(stage, records):
    selected = []
    for group in ("JD_home", "tenniscourt"):
        items = sorted((r for r in records if r["split"] == "train" and r["domain"] == group),
                       key=lambda r: (r["count"], r["family"]))
        selected.extend(r for r in items if r["count"] == 0)
        positive = [r for r in items if r["count"]]
        selected.extend(positive[k] for k in [0, len(positive)//2, -1])
    for i, row in enumerate(selected):
        with Image.open(stage / row["image"]) as raw:
            im = raw.convert("RGB")
        marked = im.copy()
        draw = ImageDraw.Draw(marked)
        for poly in polygons((stage / row["label"]).read_text()):
            pts = [(x*im.width, y*im.height) for x,y in poly]
            draw.line(pts+pts[:1], fill="#00e5ff", width=2)
        canvas = Image.new("RGB", (1280, 668), "#18242c")
        canvas.paste(im, (0, 28))
        canvas.paste(marked, (640, 28))
        ImageDraw.Draw(canvas).text((12,8), f"{row['family']}  |  {row['count']} labeled fruit  |  image and outlines")
        canvas.save(stage / "review" / f"{i:02d}-{row['family']}.jpg", quality=90)


def stage_dataset(source, destination, expected_manifest=None):
    source, destination = source.resolve(strict=True), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Choose a separate project destination")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    records = []
    seen = {}
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "dataset"
        (stage / "review").mkdir(parents=True)
        for split, target in EXPECTED.items():
            rows = []
            for idir in ("images", "labels"):
                (stage / split / idir).mkdir(parents=True)
            for image, label in content(source, split):
                raw, txt = (source/image).read_bytes(), (source/label).read_bytes()
                shape = polygons(txt.decode())
                (stage/image).write_bytes(raw)
                (stage/label).write_bytes(txt)
                with Image.open(stage/image) as im:
                    im.load()
                    if im.size != (640, 640):
                        raise ValueError(f"Unexpected dimensions: {image}")
                group, sha = family(image.name), digest(raw)
                for key in [("family", group), ("sha256", sha)]:
                    if key in seen:
                        raise ValueError(f"Repeated original {key}: {image}, {seen[key]}")
                    seen[key] = image
                rows.append(dict(split=split, family=group, domain=domain(image.name), image=image.as_posix(),
                                 label=label.as_posix(), image_sha256=sha, label_sha256=digest(txt), count=len(shape)))
            if (len(rows), sum(r["count"] for r in rows)) != target:
                raise ValueError(f"{split} inventory differs from the audited export")
            records.extend(rows)
        manifest = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode()
        if expected_manifest and expected_manifest.read_bytes() != manifest:
            raise ValueError("Source differs from the frozen manifest")
        (stage/"manifest.jsonl").write_bytes(manifest)
        eligible = [r for r in records if r["split"] == "train" and r["family"] not in EXCLUDED_TRAIN]
        (stage/"train-reviewed.txt").write_text("".join("./" + r["image"] + "\n" for r in eligible))
        (stage/"data.yaml").write_text(dataset_yaml(destination))
        training_review(stage, records)
        stage.rename(destination)
    return digest(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--expected-manifest", type=Path)
    args = p.parse_args()
    print(stage_dataset(args.source, args.destination, args.expected_manifest))
