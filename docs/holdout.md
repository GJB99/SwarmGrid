# Frozen replay on six new warehouse runs

**Tracking matched four of five reference windows across three staged near-miss runs.** It produced a review candidate in every run and counted one pass per run. The presence baseline matched the same four windows and added two unmatched candidates. Three box-pickup controls generated five presence candidates and zero tracked candidates.

This check used six new simulation seeds from [NVIDIA's synthetic warehouse dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes/tree/d5b88d3abcf659f304a107f4336b71b4e2159133). We fixed the [source list, hashes and settings](holdout-sources.json) before inference. The [validation-selected checkpoint](../training/Candidate.md), pipeline `2.0.0-3`, 10 Hz sampling and `DEFAULT_ZONE` stayed unchanged. The same normalized image polygon was used in every view without calibration, masks or manual adjustment. No demonstration recording or prediction archive is needed.

## Results

| Scenes and method | Matched / reference | Unmatched | Passes / reference | Paired observations |
|---|---:|---:|---:|---:|
| Near-miss, presence across both views | 4/5 | 2 | 3/3 | 296/300 |
| Near-miss, tracking on ceiling 00 | 3/5 | 1 | 3/3 | 275/300 |
| Near-miss, tracking on ceiling 01 | 4/5 | 0 | 3/3 | 285/300 |
| Near-miss, tracking across both views | 4/5 | 0 | 3/3 | 296/300 |
| Box pickup, presence | 0/0 | 5 | 2/0 | No pair labels |
| Box pickup, tracking | 0/0 | 0 | 0/0 | No pair labels |

Each near-miss run contributes 10 seconds from synchronized cameras `ceiling_00` and `ceiling_01`. The longest gap in tracked pair coverage across both cameras was 0.2 seconds. See the [full report](holdout.json) and [metric definitions](evaluation.md#how-to-read-the-metrics). The reference uses the same tracking and fusion rules on simulator boxes. Matches require one-to-one temporal intersection over union of at least 0.30. A paired observation requires both classes localized in one view at spatial IoU of at least 0.50.

**Where the miss came from.** Shard 31 contains one labeled worker and one forklift. The reference on camera 00 spans 0.1–6.6 s. Camera 01 produces two windows at 0.1–4.1 and 5.1–6.8 s. Fusion retains all three because the long window overlaps both shorter windows. Tracking on model detections produced two combined windows at 0.1–4.1 and 5.1–6.9 s. The unmatched reference reveals a counting ambiguity. A human would need to decide how many distinct encounters occurred. Shards 32 and 33 each produced a single tracked window matching the reference endpoints.

**Controls include parked equipment.** Box-pickup shards 0–2 contribute 41.8 seconds in total from `cam_00`. The annotations list a worker and no forklift agent. A visual check of shard 0 showed a parked forklift in the background. The detector reported a forklift somewhere in the image at score 0.35 or higher on all 420 sampled ticks across the three runs. Presence produced one candidate on shard 0, four on shard 1 and none on shard 2. Tracking produced no passes or review candidates. These clips test whether the movement rule filters ordinary activity. They cannot measure detector specificity.

The six short runs share a simulator. The reference depends on the same rules under test and a generic polygon can cover different ground in each view. Measuring missed hazards or false candidates per hour requires independent human review of continuous recordings, including unflagged periods and multiple moving actors.

## Reproduce

From the repository root, use the [training environment](../training/README.md#rebuild), application video dependencies, a CUDA GPU and the pinned `models/warehouse/candidate.pt`.

```powershell
python -m scripts.check_holdout --fetch --output docs/holdout.json
```

The [script](../scripts/check_holdout.py) checks the model hash, settings and scene seeds against the training, validation and earlier demonstration runs. It requests only missing video and annotation ranges, about 187 MB for an empty cache. Inputs stay in the ignored `training/cache` directory. Omit `--fetch` for an offline replay after caching. Omit `--output` to leave the recorded report untouched.
