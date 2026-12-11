# Extra-camera detector experiment

**Selection rule.** Compare the highest validation mAP50–95 of each run on the same 50 validation frames. Keep the original model in a tie. [The decision record](candidate_selection.json) is written before comparison on the test set. The two validation cameras are ceiling-mounted, so this rule alone cannot establish eye-level performance.

**Selected model** — `models/warehouse/candidate.pt`, with [peak validation mAP50–95](candidate_epochs.csv) of 0.92170 versus [0.88918](epochs.csv) for the original. The checkpoint at `models/warehouse/best.pt` is retained unchanged.

The second detector starts independently from the same COCO-pretrained YOLO26n. [The additional sources](candidate_sources.json) supply 250 frames from seven eye-level and three ceiling views. All are extra cameras of runs already used for training. An eye-level video in shard 3 had 275 annotation rows for 300 frames and was excluded. None of shards 0, 1, 2, 12 or 13 enter either training or validation.

The original 200 training images and 50 validation images and their labels were checked byte-for-byte against the first run. The new training total is 450 images and 826 labels. Additional views retain every twelfth frame with the same label conversion. Only the new media was resized to 640 × 360 before JPEG encoding. The run uses a batch of 24, 17 epochs, scale augmentation of 0.5 and translation of 0.16. Several settings and the number of images changed together, so results cannot isolate the effect of camera diversity.

## Measurement

The [paired results](candidate_metrics.json) cover four synchronized views of the same single held-out synthetic encounter used in the [original evaluation](README.md). We had already seen the original detector's failure on one of its eye-level cameras. The comparison is exploratory. No training examples came from this encounter, and another independent test would be needed to establish generalization.

| Measure on the same 240 samples | Original | Candidate |
|---|---:|---:|
| Person matches | 170 / 205 | 194 / 205 |
| Person precision | 89.95% | 78.23% |
| Person matches on eye 01 | 1 / 25 | 24 / 25 |
| Longest eye 01 person miss in samples | 24 | 1 |
| Person gaps across views | 4 | 5 |
| Forklift matches | 221 / 240 | 235 / 240 |
| Forklift precision | 89.47% | 94.38% |
| Forklift gaps across views | 11 | 4 |
| Warm p50 / p95 prediction time in ms | 18.93 / 24.90 | 18.55 / 23.87 |

The eye 01 recovery came with more unmatched person detections overall, increasing from 19 to 54. Ceiling 01 alone had 28 unmatched person boxes on the candidate. Before expanding a pilot, measure false event rates and track continuity on continuous real recordings. Timing was measured in separate sequential passes on the same GPU using the original evaluation settings. Small timing differences do not establish a speed advantage.

At six samples per second, each reference timeline marks hits with `H`, misses with `M` and absent or invalid boxes with `-`. An unscored sample ends a gap. Each gap is a run of consecutive missed samples. A gap count can increase when a long gap is partially filled, so inspect both its count and its length. These are detector gaps. No tracker or identity assignment was evaluated.

## Reproduction

With the [training environment](README.md#rebuild), the original local checkpoint, the recorded [baseline epochs](epochs.csv) and the held-out media already available, use

```powershell
python -m unittest training.test_candidate
python training/train_candidate.py --fetch
python training/compare_candidate.py --data training/cache/holdout
```

The training step retrieves only missing pinned ranges, adding about 178 MB to the baseline downloads. The exported weights replace `models/warehouse/candidate.pt`. Back up the original checkpoint before retraining to preserve the [frozen replay](../docs/holdout.md). Reruns write their epoch log, selection record and paired metrics under `training/cache/` to keep the published results intact. The comparison checks the saved original model hash against [its recorded metrics](metrics.json). To score a separately retrained checkpoint, use `python training/evaluate.py --weights models/warehouse/candidate.pt --output training/cache/new-candidate-metrics.json` instead.
