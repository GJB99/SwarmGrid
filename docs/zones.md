# Setting up a fixed crossing

Choose one physical crossing per synchronized camera group. Draw its boundary separately in every view. For comparable traffic counts, include the same approaches and exits from each angle. Keep cameras fixed during a recording.

The JSON keys are camera names. This example uses **illustrative survey marks** on an idealized rectangular floor. Replace the coordinates with your own measurements. Omit the entire `calibration` field for an uncalibrated camera.

```json
{
  "North": {
    "zone": [[0.22, 0.35], [0.76, 0.33], [0.79, 0.82], [0.18, 0.79]],
    "exclusions": [
      [[0.22, 0.35], [0.29, 0.35], [0.24, 0.78], [0.18, 0.79]]
    ],
    "calibration": {
      "control": [
        [0.1, 0.1, 0, 0], [0.9, 0.1, 8, 0],
        [0.9, 0.9, 8, 4], [0.1, 0.9, 0, 4]
      ],
      "check": [[0.3, 0.3, 2, 1], [0.7, 0.7, 6, 3]],
      "max_error_m": 0.15
    }
  }
}
```

## Image coordinates

- Use normalized coordinates relative to the **original image**. The top left is `[0, 0]`. The bottom right is `[1, 1]`. Divide pixel x by image width and pixel y by height. Remove any letterboxing before calculating these values.
- Supply a simple polygon with at least three distinct vertices in order around the crossing. Close it implicitly. Clockwise and counterclockwise order both work.
- Use `exclusions` for fenced paths, separated walkways or other areas outside the shared crossing. A point on a crossing edge counts as inside, but an exclusion edge takes precedence. Check the bottom center of a tracked box against the polygon, even when its upper part overlaps a different area.

## Optional floor coordinates

Use a single flat floor, a stable camera and coordinates measured independently of the video. Provide rows of `[image_x, image_y, floor_x_m, floor_y_m]` in a consistent floor coordinate system, with the same origin and axes across cameras. Correct significant lens distortion before marking points, and apply the same correction to inputs during analysis.

1. Choose at least four distinct, widely spaced control marks surrounding the crossing. Place marks in two dimensions, avoiding lines or narrow groups.
2. Keep at least two other marks inside the control outline for a separate check. Do not reuse these marks for fitting. Spread them over the area of interest.
3. Set a positive `max_error_m` in advance. It is a reprojection error limit for these marks only. The example value is illustrative.
4. Run the analysis and check `calibration.fit_error_m` and `calibration.check_error_m`. These report the largest floor-coordinate residual on each set. The analyzer rejects degenerate fits, check marks outside the surveyed hull, and excessive errors. Recheck the survey and camera position if this happens. Repeat after any movement, crop, zoom, or change in distortion correction. Stored marks cannot detect camera movement automatically.

The fit uses a normalized planar homography and requires NumPy. Without calibration the analytics module uses only Python’s standard library. When available, `track.xy` gives the estimated floor position of the box’s bottom midpoint in metres. The field is omitted for predictions, unconfirmed tracks, clipped sides or bottom, covered contact points and locations outside the surveyed hull. These filters cannot establish that every foot or wheel is visible. A truck box midpoint is only a proxy for position. Do not interpret it as a full vehicle footprint, clearance or stopping distance.

## Interpreting the review queue

- Before association, the highest-scoring box suppresses nearby boxes of the same class at intersection over union of 0.80 or higher. This threshold was selected after inspecting duplicate tracks in the synthetic demo. Two real workers or vehicles overlapping in a crowded view could be merged. Check those cases separately on independent data.
- The tracker matches boxes within each class using overlap and predicted motion. A score of 0.35 can start a track. Scores from 0.10 to below 0.35 can sustain an already confirmed one. Two consecutive measurements establish confirmation. A short dropout yields an unconfirmed prediction with zero score and no occupancy credit. After 0.65 seconds without observations the ID expires. IDs are transient and local to each view.
- A forklift pass uses at least three confirmed in-zone samples and sustained displacement of at least 0.03 normalized image units over a window from 0.19 to 1 second. A continually observed track that steps outside and returns within 0.75 seconds counts as one visit. Gaps between confirmed measurements longer than 0.45 seconds split visits. Tune `min_travel` against reviewed parked and moving examples for your perspective. Include enough of the approach in the polygon to capture motion. Sample at least five times per second. Inspect boundary jitter and missed frames before relying on pass counts.
- An encounter requires at least two shared confirmed samples, or a witnessed exit followed by the other actor entering within 0.75 seconds by default. Predictions do not count. The closest observed image-space approach sets the playback focus for overlapping encounters. Priority is an ordering aid for reviewers. Longer simultaneous observations rank higher than separate passages. Calibration does not change this image-space rule.
- `fuse()` combines unambiguous time overlaps or nearly matching intervals from different views of **one synchronized crossing**. It retains the per-camera evidence and leaves ambiguous matches separate. Simultaneous independent traffic may be difficult to distinguish, so verify merged and duplicate candidates during review. Offset clocks and cameras from different crossings must be handled separately.
