# What the detector and tracking pipeline recovered

**Tracking across all available cameras produced five review candidates for five simulator-derived crossing intervals.** A simpler co-occupancy rule recovered the same five intervals but also produced four unmatched candidates. All-view tracking still counted **six forklift passes where the reference counted five**.

Pipeline `2.0.0-3` uses the [validation-selected detector](../training/Candidate.md) for the bundled predictions. These are exploratory checks on five staged, positive-only [NVIDIA synthetic scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes). The runs are held out from detector training and checkpoint selection. We inspected these scenes to draw zones and address duplicate boxes. A [separate frozen evaluation](holdout.md) covers six new runs, including three ordinary activity controls.

## Reproduce locally

From the repository root, these commands use the saved detector output and standard-library Python. They need no model downloads or GPU.

```powershell
python -m scripts.evaluate
python -m scripts.evaluate --iou 0.5
python -m scripts.evaluate --json
python -m unittest discover -s tests -p "test_evaluate.py"
```

[Full measurements](evaluation.json) include per-scene results, version and input hashes. [The evaluator](../scripts/evaluate.py) verifies video checksums and timestamp alignment. It rejects duplicate scenes, overlap with development seeds and any checkpoint hash outside the [original run](../training/metrics.json) and [recorded validation selection](../training/candidate_selection.json). Use `--predictions path/to/archive.json.gz` to compare an archived prediction bundle for the same clips. To refresh the predictions using the local checkpoint and inference dependencies, run `python -m scripts.run_samples` first. That command replaces `demo/predictions.json.gz`.

## Comparison

The five scenes span **50 seconds** of simulated time, with two ceiling views throughout and two additional eye-level views for Aisle junction. All 1,200 camera samples were available. Synchronized samples count once toward the 500 observation times.

| Method and views | Matched / reference | Unmatched | Of which duplicates | Passes / reference | Pass MAE | Pair coverage | Longest gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Presence, ceiling A | 5/5 | 4 | 1 | 11/5 | 1.20 | 430/500 | 4.6 s |
| Tracking, ceiling A | 5/5 | 0 | 0 | 5/5 | 0.00 | 440/500 | 4.5 s |
| Presence, ceiling B | 5/5 | 3 | 2 | 10/5 | 1.00 | 400/500 | 3.0 s |
| Tracking, ceiling B | 5/5 | 0 | 0 | 6/5 | 0.20 | 414/500 | 3.0 s |
| Presence, all views | 5/5 | 4 | 0 | 10/5 | 1.00 | 489/500 | 0.2 s |
| Tracking, all views | 5/5 | 0 | 0 | 6/5 | 0.20 | 494/500 | 0.1 s |

The additional views helped keep both actors visible. Each ceiling camera already recovered all five events. With a tighter temporal overlap requirement of 0.50, tracking still matched five of five using all views and four of five on ceiling B alone.

| Scene | Tracked pair hits, A | Tracked pair hits, B | Tracked pair hits, all | Tracked passes, all |
|---|---:|---:|---:|---:|
| Loading bay | 89/100 | 99/100 | 99/100 | 1 |
| Aisle junction | 99/100 | 86/100 | 99/100 | 1 |
| East crossing | 54/100 | 98/100 | 98/100 | 1 |
| Storage lane | 99/100 | 40/100 | 99/100 | 1 |
| Dispatch aisle | 99/100 | 91/100 | 99/100 | 2 |

**Remaining error.** In Dispatch aisle, ceiling B’s detected forklift bottom midpoint crossed the right boundary of the zone at 9.4 seconds. Its normalized x coordinate was 0.529 against a boundary of 0.530. The simulator midpoint was still outside at 0.535. That one-sample difference let the predicted re-entry meet the movement criterion for an extra pass spanning 9.4–9.8 s. Before comparing traffic rates, review re-entries, boundary jitter and tracks cut off at clip ends.

## What changed with the selected detector

On the same recordings and tracking code, the original detector covered 492 of 500 paired observation times across views with a longest gap of 0.2 s. Both detectors matched five events with six estimated passes. **The location of the extra pass changed.** The original split one forklift in Aisle junction into two intervals on eye-level camera B, spanning 3.2–4.5 s and 5.9–7.4 s. The selected detector kept one track through that crossing and improved the pair count for this camera from 1 to 33 of 100 scene times. Eye-level camera A regressed from 96 to 93 paired observations and lost its event match. These two views occur in just one simulation. The independent [box comparison](../training/Candidate.md) uses a different sampling rate and counts individual objects.

## Where tracks fragmented

The first tracking run on the **original detector** before duplicate suppression produced eight review candidates and eleven passes. Multiple boxes on one object were spawning competing IDs.

- **East crossing.** Ceiling B showed two almost identical person boxes at 4.9–5.1 s. Both IDs generated events for the same forklift. The other camera then had two plausible matches, so fusion preserved all three candidates.
- **Storage lane.** Ceiling A yielded duplicate person boxes at 3.3 s and overlapping forklift IDs from 3.8 s. Ceiling B also split one truck into successive IDs at 4.7 s. This scene alone produced four fused passes.
- **Dispatch aisle.** Two nearly identical forklift detections on ceiling A at 6.0–6.4 s broke the passage into two segments. Both overlapped the other camera’s single passage, yielding three records.

The [tracker](../swarmgrid/analytics.py) now suppresses lower-scoring boxes of the same class at spatial intersection over union of at least 0.80 before association. The threshold was selected while inspecting these examples. Crowded scenes could contain distinct actors with that much overlap. Evaluate on such scenes before drawing conclusions about the threshold.

## How to read the metrics

1. **Reference.** The evaluator runs the same `analyze` and `fuse` functions on simulator boxes from each view’s annotation file. These yield reference intervals and passes for the configured image polygons. This measures agreement with the rule applied to simulator observations. It cannot establish whether a human would judge an event hazardous.
2. **Presence baseline.** A camera sees co-occupancy when a person and a forklift each have score at least 0.35 and their box bottom midpoints lie inside the zone in that sample. Each uninterrupted run counts once. A run of truck presence alone is the baseline pass proxy. Multi-view presence requires at least one camera to meet the condition, independently at each sample.
3. **Tracking.** Fresh analysis uses the saved detector boxes, [tracking and motion rules](zones.md) and cross-camera fusion. All methods are compared with the same fused reference windows per scene. No reference boxes enter the detector path.
4. **One-to-one matching.** Compare intervals at 10 Hz, including each final sample. Require temporal intersection divided by union of at least 0.30, then maximize the number of one-to-one matches within each scene. Unmatched candidates that qualified for an already claimed reference count as duplicates. A short fragment below threshold counts as unmatched only. Passage MAE is the mean absolute difference between proposed and reference pass counts per scene.
5. **Pair coverage.** A tick is eligible when some camera has valid labels for both actors. A hit requires both actors localized in the same selected view with spatial intersection over union of at least 0.50 against that camera’s labels, anywhere in the image. Tracking requires measured, confirmed boxes. A view with no usable pair labels cannot score a hit. This combines camera visibility with localization and confirmation. It ignores identity switches between ticks. Longest gap is the longest consecutive eligible miss sequence within one scene divided by 10.

Unmatched proposals cannot estimate operational false alarms from these examples. For a field evaluation, freeze the parameters, include continuous uneventful shifts, sample unflagged periods for manual review, and compare methods at the same review budget. Keep the two camera views of an encounter in the same test partition. Report missed events, reviewer disagreement, duplicates, false candidates per observed hour and passage count error by site and shift.
