"""Calibrate, evaluate, or run a fruit segmenter on images."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path


THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70)
FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Need a prediction for every reference")
    errors = [p-t for t,p in zip(actual, predicted)]
    absolute = sum(map(abs, errors))
    return dict(images=len(actual), labeled=sum(actual), predicted=sum(predicted),
                mae=absolute/len(actual), rmse=math.sqrt(statistics.mean(e*e for e in errors)),
                bias=statistics.mean(errors), wape=absolute/sum(actual) if sum(actual) else None)


def choose(rows):
    actual = [r["count"] for r in rows]
    grid = []
    for threshold in THRESHOLDS:
        predicted = [sum(c >= threshold for c in r["confidences"]) for r in rows]
        grid.append(dict(threshold=threshold, **scores(actual, predicted)))
    # Prefer lower RMSE, then proximity to 0.25, on tied count MAE.
    return min(grid, key=lambda s: (s["mae"], s["rmse"], abs(s["threshold"]-.25))), grid


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def save_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def frozen_policy(path, weights):
    obj = json.loads(path.read_text())
    if obj["weights_sha256"] != sha(weights):
        raise ValueError("Policy was calibrated for different weights")
    return obj


def model_for(weights):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != "segment" or model.names != {0: "fruit"}:
        raise ValueError(f"Expected a trained single-class fruit segmenter; found {model.task}, {model.names}")
    return model


def confidences(result):
    return [conf for cls,conf in zip(result.boxes.cls.tolist(),result.boxes.conf.tolist()) if cls == 0]


def predict_one(model, path, threshold, device):
    return model.predict(str(path), device=device, imgsz=640, conf=threshold, classes=[0], verbose=False)[0]


def evaluate(args):
    from prepare_fruit import EXCLUDED_TRAIN, verify_staged
    data = args.data.resolve()
    manifest = data/"manifest.jsonl"
    split = "valid" if args.action == "calibrate" else "test"
    rows = verify_staged(data, {split})
    selected = [r.copy() for r in rows if r["split"] == split]
    thresholds = min(THRESHOLDS)
    policy = None
    if split == "test":
        policy = frozen_policy(args.policy, args.model)
        if sha(manifest) != policy["manifest_sha256"]:
            raise ValueError("Data manifest differs from calibration")
        thresholds = policy["threshold"]
    model = model_for(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    for row in selected:
        start = time.perf_counter()
        result = predict_one(model, data/row["image"], thresholds, args.device)
        row["confidences"] = confidences(result)
        row["wall_ms"] = 1000*(time.perf_counter()-start)
    if split == "valid":
        best, grid = choose(selected)
        policy = dict(weights_sha256=sha(args.model), manifest_sha256=sha(manifest), threshold=best["threshold"],
                      imgsz=640, class_id=0, validation_scores=grid)
        write_json(args.output/"policy.json", policy)
    threshold = policy["threshold"]
    for row in selected:
        row["predicted"] = sum(c >= threshold for c in row["confidences"])
        row["error"] = row["predicted"]-row["count"]
    def group(items):
        return scores([r["count"] for r in items], [r["predicted"] for r in items])
    mean = statistics.mean(r["count"] for r in rows if r["split"] == "train" and r["family"] not in EXCLUDED_TRAIN)
    subsets = {name:[r for r in selected if select(r)] for name,select in {
        "jd":lambda r:r["domain"]=="JD_home", "tennis":lambda r:r["domain"]=="tenniscourt",
        "empty":lambda r:r["count"]==0, "one_to_nine":lambda r:1<=r["count"]<10,
        "ten_or_more":lambda r:r["count"]>=10}.items()}
    metrics = dict(split=split, threshold=threshold, weights_sha256=policy["weights_sha256"],
                   manifest_sha256=sha(manifest), counts=group(selected), training_mean=mean,
                   training_mean_baseline=scores([r["count"] for r in selected],[mean]*len(selected)),
                   subsets={k:group(v) for k,v in subsets.items() if v},
                   median_warm_wall_ms=statistics.median(r["wall_ms"] for r in selected[1:]))
    save_csv(args.output/"per-image.csv", selected, ["family","domain","count","predicted","error","wall_ms"])
    # Standard confidence-swept localization metrics, separate from count threshold metrics.
    native = model.val(data=str(data/"data.yaml"), split="val" if split=="valid" else "test",
                       imgsz=640, batch=8, device=args.device, workers=2, plots=False, verbose=False,
                       project=str(args.output.resolve()), name="localization", exist_ok=True)
    metrics["localization"] = {k:float(v) for k,v in native.results_dict.items()}
    write_json(args.output/"metrics.json", metrics)
    print(json.dumps(metrics["counts"]))


def predict(args):
    from PIL import Image
    from PIL import ImageDraw
    policy = frozen_policy(args.policy,args.model)
    model = model_for(args.model)
    source = args.source.resolve(strict=True)
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in FORMATS) if source.is_dir() else [source]
    if not paths:
        raise ValueError("No supported images in input")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for path in paths:
        row = dict(image=path.name, count=None, overlay=None, error=None)
        try:
            with Image.open(path) as im:
                im.load()
            result = predict_one(model, path, policy["threshold"], args.device)
            row["count"] = len(confidences(result))
            overlay = Image.fromarray(result.plot(labels=False)[:,:,::-1])
            draw = ImageDraw.Draw(overlay)
            draw.rectangle((0,0,155,26), fill="#17272e")
            draw.text((8,7), f"Visible fruit: {row['count']}", fill="white")
            row["overlay"] = path.name + ".jpg"
            overlay.save(args.output/row["overlay"], quality=92)
        except (OSError, ValueError, RuntimeError) as exc:
            row["error"] = str(exc)
        results.append(row)
    save_csv(args.output/"counts.csv", results, ["image","count","overlay","error"])
    write_json(args.output/"counts.json", {"model_sha256":policy["weights_sha256"],
              "threshold":policy["threshold"], "images":results})
    if any(r["error"] for r in results):
        raise SystemExit("One or more images failed; see counts.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for name in ["calibrate","evaluate","predict"]:
        cmd = commands.add_parser(name)
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", default="0")
        if name != "calibrate":
            cmd.add_argument("--policy", type=Path, required=True)
        if name != "predict":
            cmd.add_argument("--data", type=Path, required=True)
        else:
            cmd.add_argument("--source", type=Path, required=True)
    args = p.parse_args()
    if args.action == "predict":
        predict(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
