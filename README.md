# Orange fruit counting

Count visible fruit in individual images and track fruit identities through orchard scans. In a registered scan, the pipeline combines a YOLO detector with camera poses from COLMAP and counts tracks seen in at least three frames. With sparse, unregistered photos, cross-view matches depend on visual overlap. Fruit hidden from every camera remains unobserved.

## Measured performance

| Evaluation | Reference | Original model MAE | Adapted model MAE |
| --- | --- | ---: | ---: |
| MOrangeT, eight complete Brazilian tree-side scans | 704 distinct visible oranges across 3,215 frames | 83.75 oranges/scan | 30.13 oranges/scan |
| USDA CitDet, 75 held-out Florida mandarin trees | 2,207 fruit counted by field technicians | 13.57 fruit/tree | 13.83 fruit/tree |

The adapted detector overcounted all eight MOrangeT scans. Feeding the tracker the published boxes with their IDs removed reduced its error to 8.63 oranges per scan. On the Florida trees, neither model linked fruit between the opposing photos. These field errors include both missed fruit and possible double counting. [Evaluation protocol](reports/SCAN_PROTOCOL.md) · [Scan measurements](reports/scan-evaluation.json) · [Field measurements](reports/citdet-summary.json)

![Brazilian orange counts by scan and calibrated Florida estimates against technician counts](reports/scan-results.png)

## Run a benchmark without trained weights

Run these commands from the repository root on Linux. The tested environment uses Python 3.10 and a CUDA-capable NVIDIA GPU. Choose a new environment path. The evaluation download retrieves all eight MOrangeT scans and verifies the archives against the publisher's checksums.

```bash
R="$HOME/orange-counting-work"
mkdir -p "$R/artifacts" "$R/envs"
bash tools/install_env.sh "$R/envs/fruit-counting"
P="$R/envs/fruit-counting/bin/python"
D="$R/data/external/moranget"
"$P" tools/fetch_scan_benchmark.py moranget "$D"
"$P" tools/scan_box_diagnostic.py "$D/V09" "$R/artifacts/v09-boxes.json"
```

The last command uses reference boxes to test tracking and prints the predicted and reference counts. For V09, the recorded result was 16 predicted against 16 reference oranges. Use a fresh output filename for each run. The dataset publishers provide the raw images and annotations under their respective terms. [MOrangeT](https://doi.org/10.48432/OI7BFG) · [CitDet](https://doi.org/10.15482/USDA.ADC/1529611) · [AppleGrowthVision](https://huggingface.co/datasets/Voxel51/AppleGrowthVision)

## Train and score a detector

The development downloader samples every eighth frame from V04, V05 and V07 for training and V11 for validation. The eight evaluation scans are held out. Supply a locally available YOLO26n segmentation checkpoint as the starting weights. The reported experiment used a privately trained fruit segmenter. A different initialization produces a new experiment. Training and scan inference run on GPU 0.

```bash
"$P" tools/fetch_moranget_dev.py "$R/data/external/moranget-development"
T="$R/data/derived/moranget"
"$P" tools/adapt_moranget.py prepare --root "$R" --output "$T"
SEED="/absolute/path/to/yolo26n-seg.pt"
"$P" tools/adapt_moranget.py train --root "$R" --data "$T/data.yaml" \
  --weights "$SEED" --output "$R/artifacts/orange-detector"
"$P" tools/count_scan.py "$D/V09/images" --geometry "$D/V09/geom" \
  --model "$R/artifacts/orange-detector/weights/best.pt" --imgsz 1280 \
  --output "$R/artifacts/v09-rgb.json"
"$P" tools/score_scan.py "$R/artifacts/v09-rgb.json" "$D/V09"
```

The prediction JSON contains the frame observations and confirmed track IDs. Its `counted_ids` length is the distinct visible-fruit estimate for that scan. Each scan has its own track IDs. Identifying the same fruit on opposite sides of a tree requires additional evidence.

## Tools and tests

- `tools/audit_data.py` audits annotations, missing images, duplicate content and split overlap. Its optional backup comparisons use the `raw-images`, `coco-exports` and `yolo-export` directories under the supplied backup root.
- `tools/prepare_fruit.py`, `tools/train_fruit.py` and `tools/count_fruit.py` implement the original segmentation and per-image experiment. Its manifest and checkpoint fingerprints identify the particular private export and weights used in that experiment.
- `tools/track_video.py` and `tools/score_tracks.py` support video tracks. `tools/count_scan.py` and `tools/score_scan.py` support scan counts and identity-level evaluation.
- `tools/citdet_field.py` prepares and evaluates paired photos against technician counts. `tools/fetch_scan_benchmark.py applegrowth` retrieves the public apple transfer set.
- `tools/ubuntu.mjs` and `tools/host-agent.sh` coordinate worktrees and SSH jobs. `tools/gpu_job.py` serializes GPU jobs. Use a local copy of `coordination.example.json` named `coordination.local.json` for host settings.

```bash
"$P" -m unittest discover -s tests -p 'test_*.py'
node --test tests/coordination.test.mjs
bash tests/host-agent.test.sh
```
