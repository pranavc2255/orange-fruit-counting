"""Combine eight completed MOrangeT scans and ten field-counted AppleGrowthVision trees."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


SCENES = ("V01", "V02", "V03", "V06", "V08", "V09", "V10", "V12")


def errors(rows, predicted, truth):
    signed = [v[predicted] - v[truth] for v in rows]
    reference = sum(v[truth] for v in rows)
    return dict(n=len(rows), predicted=sum(v[predicted] for v in rows),
                reference=reference, signed_error=sum(signed),
                mean_absolute_error=sum(map(abs, signed)) / len(signed),
                mean_signed_error=sum(signed) / len(signed),
                weighted_absolute_percentage_error=100 * sum(map(abs, signed)) / reference)


def orange_scores(directory, variant):
    rows = [json.loads((directory / f"{s}-{variant}.json").read_text()) for s in SCENES]
    for row, s in zip(rows, SCENES):
        if row["sequence"] != s or row["signed_count_error"] != row["predicted_count"] - row["visible_reference_count"]:
            raise ValueError(f"{s}: sequence or count decomposition mismatch")
    totals = errors(rows, "predicted_count", "visible_reference_count")
    for k in ("frames", "extra_confirmed_tracks", "unrepresented_reference_ids",
              "unmatched_confirmed_tracks", "ambiguous_confirmed_tracks"):
        totals[k] = sum(v[k] for v in rows)
    boxes = {k: sum(v["detection_metrics"][k] for v in rows)
             for k in ("matched", "detections", "reference_boxes")}
    totals["box_precision"] = boxes["matched"] / boxes["detections"] if boxes["detections"] else None
    totals["box_recall"] = boxes["matched"] / boxes["reference_boxes"] if boxes["reference_boxes"] else None
    return {"scans": rows, "summary": totals}


def apple_scores(directory, samples):
    data = defaultdict(list)
    for row in json.loads(samples.read_text())["samples"]:
        if row.get("reference_apple_count") is not None:
            data[f"row{row['row_index']}-tree{row['tree_index']}"].append(row)
    if len(data) != 10 or sum(map(len, data.values())) != 56:
        raise ValueError("Unexpected counted-tree subset")
    rows = []
    for tree, items in sorted(data.items()):
        pred = json.loads((directory / (tree + ".json")).read_text())
        names = {Path(x["filepath"]).name for x in items}
        if names != {x["name"] for x in pred["frames"]} or len(names) != len(pred["frames"]):
            raise ValueError(f"{tree}: prediction coverage mismatch")
        references = {(x["reference_apple_count"], x["reference_apple_count_bad_quality"]) for x in items}
        if len(references) != 1:
            raise ValueError(f"{tree}: inconsistent field references")
        standard, additional = references.pop()
        count = len(pred["counted_ids"])
        n = sum(len(x["observations"]) for x in pred["frames"])
        rows.append(dict(tree=tree, views=len(items), predicted=count, reference=standard,
                         additional_poor_quality=additional, all_fruit=standard+additional,
                         raw_observations=n, associations=n-count, peak_single_view=pred["peak_single_view"]))
    return {"trees": rows, "published_reference": errors(rows, "predicted", "reference"),
            "including_poor_quality": errors(rows, "predicted", "all_fruit"),
            "single_view_peak_including_poor_quality": errors(rows, "peak_single_view", "all_fruit")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="native fruit-counting project root")
    args = p.parse_args()
    root = args.root.resolve()
    b = root / "artifacts/scan-benchmark-v1"
    original = root / "artifacts/baseline-nano/weights/best.pt"
    adapted = root / "artifacts/moranget-adaptation-v1/weights/best.pt"
    print(json.dumps({
        "sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                   (("original_model", original), ("adapted_model", adapted))},
        "orange_rgb_baseline": orange_scores(b / "metrics", "baseline"),
        "orange_rgb_adapted": orange_scores(b / "metrics", "adapted"),
        "orange_reference_box_diagnostic": orange_scores(b / "metrics", "oracle"),
        "apple_field": apple_scores(b / "applegrowth", root / "data/external/applegrowth/samples.json"),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
