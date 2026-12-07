"""Plot each independent scan estimate and held-out citrus field count."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan_report", type=Path)
    p.add_argument("field_report", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    scan = json.loads(args.scan_report.read_text())
    field = json.loads(args.field_report.read_text())
    rows = scan["orange_rgb_adapted"]["scans"]
    original = {v["sequence"]: v["predicted_count"] for v in scan["orange_rgb_baseline"]["scans"]}
    held = [r for r in field["trees"] if r["split"] == "test"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.75), constrained_layout=True)
    x = np.arange(len(rows))
    left.bar(x-.25, [r["visible_reference_count"] for r in rows], .25, label="Annotated", color="#374151")
    left.bar(x, [original[r["sequence"]] for r in rows], .25, label="Original", color="#adc5ce")
    left.bar(x+.25, [r["predicted_count"] for r in rows], .25, label="Adapted", color="#cf6527")
    left.set_xticks(x, [r["sequence"] for r in rows])
    left.set(xlabel="Complete tree-side scan", ylabel="Distinct visible oranges", title="Brazilian sweet-orange scans")
    left.legend(frameon=False, ncol=3, fontsize=8)
    truth = np.array([r["technician_count"] for r in held])
    pred = np.array([r["calibrated"] for r in held])
    limit = max(truth.max(), pred.max()) * 1.06
    right.plot([0, limit], [0, limit], "--", color="#6b7280", lw=1, label="Exact agreement")
    right.scatter(truth, pred, alpha=.73, s=24, color="#237180", edgecolors="white", linewidths=.35,
                  label=f"{len(held)} held-out trees")
    right.set(xlabel="Technician's count per tree", ylabel="Calibrated estimate per tree",
              title="Florida Bingo mandarin trees", xlim=(-2, limit), ylim=(-2, limit), aspect="equal")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
