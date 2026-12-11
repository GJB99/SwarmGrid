# Warehouse detector

This experiment fine-tunes [YOLO26n](https://github.com/ultralytics/assets/releases/tag/v8.4.0) for `0 = person` and `1 = forklift`. The model is small enough to run locally. The training and evaluation footage is entirely synthetic. Its outputs are candidates for review, with no demonstrated ability to assess operational risk or control vehicles.

SwarmGrid defaults to the [second training run](Candidate.md) when its checkpoint is available. This page documents the first run for comparison.

## First run

The exported checkpoint is at `models/warehouse/best.pt` in the local workspace. Git excludes weights, user recordings and training caches. [Metrics](metrics.json) records the exact checkpoint SHA-256 and runtime.

| Held-out view | Person matches / labels | Forklift matches / labels |
|---|---:|---:|
| Ceiling 00 | 59 / 60 | 60 / 60 |
| Ceiling 01 | 50 / 60 | 57 / 60 |
| Eye 00 | 60 / 60 | 57 / 60 |
| Eye 01 | 1 / 25 | 47 / 60 |
| Total | 170 / 205 | 221 / 240 |

These are four synchronized views of **one** held-out simulation. The model predicted 189 person and 247 forklift boxes. At confidence 0.25 and IoU 0.50, frame-level precision was 89.95% for people and 89.47% for forklifts. Recall was 82.93% and 92.08% respectively. The second eye-level view shows the large sensitivity to viewpoint. Frames with no valid label contribute no recall denominator for that class. Every prediction still counts toward the precision denominator. Missing annotations can distort both metrics.

The test sampled every fifth original frame, beginning with frame zero, for 240 images. Measured median / p95 prediction latency was 17.18 / 30.36 ms on one RTX 4080 Laptop GPU. Each timed call used one decoded frame at image size 640, FP16 and rectangular padding, with CUDA synchronization and CPU box retrieval. Ten warm-up calls were excluded. Decoding, tracking, storage and dashboard delivery were outside the timer. The app can use a different score threshold and resample footage for tracking, so those results require separate measurement.

## Data and split

The [NVIDIA synthetic warehouse dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes) provides synchronized video and boxes. We pinned the revision and recorded byte ranges and hashes in [sources.json](sources.json) and [holdout.json](holdout.json). The scripts use the simulator's tight 2D annotations for characters and forklift robots. They discard absent, degenerate and out-of-range boxes. No scene is split at the frame level.

| Partition | Near-miss shard IDs | Sampling | Images |
|---|---|---|---:|
| Train | 3–8 ceiling 00, 11 and 14 eye 00 | Every 12 frames | 200 |
| Validation | 9 and 10 ceiling 00 | Every 12 frames | 50 |
| Test | 0, ceiling 00/01 and eye 00/01 | Every 5 frames | 240 |

Shards 1, 2, 12 and 13 are also excluded from development. Training used 394 labeled boxes, 18 epochs, 10 frozen initial layers, batch size 12 and AdamW at initial learning rate 0.001. Final validation of the chosen weights on 96 labels gave mAP50 of 0.948 and mAP50–95 of 0.888. See the [epoch log](epochs.csv). Validation selected a checkpoint and cannot substitute for the separate test.

The data has a single staged encounter type, repeated assets and very few independent runs. Test on independently annotated, continuous real shifts with hard negatives and obscured views before measuring tracking or event quality. Include missed encounters, false candidates per hour and view-specific failures.

## Rebuild

Use a separate environment with an NVIDIA GPU. The original run used 64-bit Python 3.13.3, PyTorch 2.10.0+cu128 and torchvision 0.25.0+cu128. From the repository root, run

```powershell
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r training/requirements.txt
python -m unittest discover -s tests -p "test_training*.py"
python training/train.py --fetch
python training/evaluate.py --fetch --output training/cache/new-metrics.json
```

The training command writes the selected weights to `models/warehouse/best.pt`, replacing any previous checkpoint there after a successful run. The optional `--fetch` reads missing source ranges only, about 185 MB for training/validation and 76 MB for evaluation, plus ~5.5 MB for base weights. Missing base weights can also be supplied at `training/cache/yolo26n.pt`. Both scripts check the input hashes. With inputs cached, omit `--fetch`. To reuse downloaded test media, pass its directory with `--data` to the evaluation command. GPU and augmentation randomness can change retrained scores and hashes.

See the [Ultralytics terms](https://www.ultralytics.com/license) and [NVIDIA dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes). The training directory contains source manifests, scripts and measurements. The [small demonstration set](../demo/README.md) includes derived video, simulator boxes and saved detector predictions.
