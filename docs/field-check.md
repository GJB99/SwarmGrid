# First field evaluation

**Question for a shift lead** — Can reviewing this crossing help decide where to change the layout or operating practice? Choose one decision, one crossing and the time available for review. Write down the maximum acceptable review burden and the kinds of misses that matter before collecting examples.

## Collect evidence independently

1. Agree who can view the recordings, which footage can be collected and how long it can be retained. Use a separate local workspace for the trial. Keep the system in retrospective review mode.
2. Have a site representative map the same crossing, approaches and separated paths in each fixed view. Check clock alignment with a common visible event. Record downtime, camera movement, shifts, start times, lighting and layout changes.
3. Set aside entire shifts for testing. Use earlier shifts to define the zone and adjust the detector. Freeze the model hash, pipeline, polygons, recording settings and matching rule before opening the test set.
4. Have two people independently mark forklift passes and pedestrian encounters in the **original continuous footage** with model overlays and proposed events hidden. Include quiet periods, parked equipment, vehicles stopping at the boundary, groups of workers, occlusions, blocked views and encounters spanning segment boundaries. Record uncertain intervals separately and resolve disagreements before viewing predictions.
5. If full review is impractical, choose time blocks in advance at random across shifts. Score every second in each selected block, including periods with zero candidates. Record the sampling method. Reviewing the queue alone cannot reveal false negatives.

For each reference item, record site, crossing, UTC start and end, kind of encounter, views supporting the judgment and reviewer agreement. Count the same physical passage once across views. Define the site-specific meaning of a conflict before labeling. Keep passage counts separate from judgments about encounters.

## Compare the same footage

Run ceiling A, ceiling B, both views together and a simple co-occupancy rule on the same time blocks. Use the [one-to-one matching procedure](evaluation.md#how-to-read-the-metrics) as a starting point. Examine split and merged windows by hand. A missed human-labeled conflict is a separate outcome from a disagreement with a simulator-derived time window.

| Question | Measurement |
|---|---|
| What was missed? | Human-labeled conflicts with no matching candidate divided by all human-labeled conflicts, with the raw counts and separate uncertain cases. |
| Can the lead keep up? | Unmatched candidates and ordinary crossings per reviewed recording hour, median time spent reviewing each candidate and total time per shift. |
| Are the traffic counts credible? | Estimated and independently counted passes by shift, absolute difference and examples of double counts. |
| Did the second angle help? | Extra matches, duplicates, lost or switched tracks and longest gaps in each view and across both. |
| When is evidence ready? | Segment start, closure, queue delay, import time and first playable browser frame. Report cold starts and the slowest periods separately. |
| What evidence was unavailable? | Scheduled versus recorded minutes, missing samples per camera, failed and evicted segments and unavailable media. |

Report variation by shift and condition. Adjacent video frames are correlated, so avoid treating them as independent observations. Keep human counts beside any rate based on estimated traffic.

## Decide what to improve

- **Misses concentrate in one view.** Inspect occlusion and geometry before collecting more labels. Compare camera placement on the same passage.
- **The system detects the actors but splits a crossing.** Inspect time alignment, boundary jitter and the overlap between neighboring recording segments. Include independently moving vehicles in the regression set.
- **Parked equipment or adjacent walkways dominate the queue.** Review the motion criterion and exclusion polygons against an untouched shift.
- **The review queue is useful.** Record a site change and compare periods matched on shift, lighting, traffic volume and coverage. The dashboard's seven-day windows are a descriptive starting point. Changes in exposure or missing data can explain a change in rate.

Keep the final test set separate from subsequent tuning. Re-evaluate on new shifts after each material change.
