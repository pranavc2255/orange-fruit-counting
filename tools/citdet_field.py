"""Evaluate paired citrus photos against technician counts from the USDA Bingo2017 trial."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import nnls

from count_scan import run
from fetch_scan_benchmark import digest, download
from summarize_scan_benchmark import errors


FILES = {
    "SharedImages.zip": (43378257, "d1304831b50d404143d302144ba658bd"),
    "images.csv": (43378311, "b19825e243cf8010888d8a2325f04ff3"),
    "yield.csv": (43378314, "dbfbd25b4fa8300aea43c08696a0893d"),
}
TEST_BLOCKS = (2, 5, 7)


def prepare(directory):
    for filename, (id_, checksum) in FILES.items():
        download(f"https://ndownloader.figshare.com/files/{id_}", directory / filename, checksum, "md5")
    with (directory / "images.csv").open(newline="") as f:
        key = {x["ImageName"]: x for x in csv.DictReader(f) if x["Trial"] == "Bingo2017" and x["usedForYldEst"] == "1"}
    with (directory / "yield.csv").open(newline="") as f:
        plants = list(csv.DictReader(f))
    field = []
    with ZipFile(directory / "SharedImages.zip") as archive:
        for row in plants:
            if not row["FrtCountTech"].strip():
                continue
            plot, plant, block = (int(row[k]) for k in ("plot_number", "plant_number", "block_number"))
            tree = f"plot{plot:03d}-plant{plant}"
            names = [f"Bingo_Plot{plot}_Plant{plant}_Tree{side}.jpeg" for side in ("Front", "Back")]
            for name in names:
                if key[name]["DateImageTaken"] != "10/24/22" or int(key[name]["Block"]) != block:
                    raise ValueError(f"{tree}: mismatched capture or block")
                dest = directory / "pairs" / tree / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read("SharedImages/" + name))
            field.append({"tree": tree, "block": block, "technician_count": int(row["FrtCountTech"]),
                          "split": "test" if block in TEST_BLOCKS else "development", "images": sorted(names)})
    if len({r["tree"] for r in field}) != 186 or sum(r["split"] == "test" for r in field) != 75:
        raise ValueError("Unexpected Bingo2017 reference coverage")
    (directory / "field.json").write_text(json.dumps(field, indent=2))
    print(f"Prepared {len(field)} trees with paired photos")


def load_model(weights):
    from ultralytics import YOLO
    model = YOLO(str(weights.resolve(strict=True)))
    if model.names != {0: "fruit"} or model.task not in ("detect", "segment"):
        raise ValueError("Expected the one-class project fruit model")
    return model


def predict_pairs(pairs, model_path, size, dest, device):
    model = load_model(model_path)
    signature = digest(model_path, "sha256")
    dest.mkdir(parents=True, exist_ok=True)
    for tree in sorted(p for p in pairs.iterdir() if p.is_dir()):
        path = dest / (tree.name + ".json")
        if path.exists():
            old = json.loads(path.read_text())
            if old["model_sha256"] != signature or old["image_size"] != size or old["confidence"] != .4:
                raise ValueError(f"Existing run uses a different detector at {path}")
            continue
        result = run(tree, model, device, img_size=size)
        if len(result["frames"]) != 2:
            raise ValueError(f"Expected exactly two views in {tree}")
        result.update(image_size=size, model_sha256=signature, confidence=.4)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, separators=(",", ":")))
        temp.replace(path)


def calibrated_count(raw_count, calibration):
    return int(np.floor(.5 + calibration["intercept"] + calibration["slope"] * raw_count))


def score_field(catalog, results):
    rows = json.loads(catalog.read_text())
    models = {}
    for row in rows:
        for variant in ("baseline", "adapted"):
            f = results / variant / (row["tree"] + ".json")
            data = json.loads(f.read_text())
            if sorted(v["name"] for v in data["frames"]) != row["images"]:
                raise ValueError(f"Unexpected image pair in {f}")
            config = (data["model_sha256"], data["image_size"], data["confidence"])
            if models.setdefault(variant, config) != config:
                raise ValueError(f"Inconsistent checkpoint or inference settings in {f}")
            row[variant] = len(data["counted_ids"])
            row[variant + "_links"] = sum(len(x["observations"]) for x in data["frames"]) - row[variant]
    dev = [r for r in rows if r["split"] == "development"]
    test = [r for r in rows if r["split"] == "test"]
    if len(dev) != 111 or len(test) != 75 or set(r["block"] for r in test) != set(TEST_BLOCKS):
        raise ValueError("Unexpected orchard block split")
    x = np.array([r["adapted"] for r in dev], dtype=float)
    y = np.array([r["technician_count"] for r in dev], dtype=float)
    coefficients, _ = nnls(np.column_stack((np.ones(len(x)), x)), y)
    model = {"intercept": float(coefficients[0]), "slope": float(coefficients[1]),
             "model_sha256": models["adapted"][0], "image_size": models["adapted"][1],
             "confidence": models["adapted"][2], "fit_trees": len(dev), "domain": "CitDet Bingo2017 paired views"}
    for r in rows:
        r["calibrated"] = calibrated_count(r["adapted"], model)
        r["development_median"] = int(np.floor(.5 + np.median(y)))
    metrics = {name: errors(test, name, "technician_count") for name in
               ("baseline", "adapted", "calibrated", "development_median")}
    return {"calibration": model, "held_out_blocks": TEST_BLOCKS, "held_out_metrics": metrics, "trees": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    prepare_cmd = sub.add_parser("prepare")
    prepare_cmd.add_argument("directory", type=Path)
    infer = sub.add_parser("infer")
    infer.add_argument("pairs", type=Path)
    infer.add_argument("model", type=Path)
    infer.add_argument("output", type=Path)
    infer.add_argument("--imgsz", type=int, required=True)
    infer.add_argument("--device", default="0")
    score = sub.add_parser("score")
    score.add_argument("catalog", type=Path)
    score.add_argument("results", type=Path)
    estimate = sub.add_parser("estimate", help="apply the fitted Florida field model to one front/back pair")
    estimate.add_argument("images", type=Path)
    estimate.add_argument("model", type=Path)
    estimate.add_argument("field_report", type=Path)
    estimate.add_argument("--device", default="0")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.directory)
    elif args.action == "infer":
        predict_pairs(args.pairs, args.model, args.imgsz, args.output, args.device)
    elif args.action == "score":
        print(json.dumps(score_field(args.catalog, args.results), indent=2))
    else:
        calibration = json.loads(args.field_report.read_text())["calibration"]
        if digest(args.model, "sha256") != calibration["model_sha256"]:
            p.error("Checkpoint differs from the fitted field model")
        res = run(args.images, load_model(args.model), args.device, img_size=calibration["image_size"],
                  confidence=calibration["confidence"])
        if len(res["frames"]) != 2:
            p.error("Provide exactly two photos, one of each side of one tree")
        n = len(res["counted_ids"])
        print(json.dumps({"two_view_count": n, "estimated_field_count": calibrated_count(n, calibration),
                          "calibration_domain": calibration["domain"]}))


if __name__ == "__main__":
    main()
