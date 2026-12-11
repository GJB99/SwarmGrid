# SwarmGrid

**Find the few seconds of a warehouse shift worth a second look.** SwarmGrid turns synchronized video from fixed cameras into a queue of forklift and pedestrian crossings. A reviewer can switch angles at the same instant, check tracks against the original footage, save a judgment and compare observations before and after a site change.

Everything needed for review runs locally. No cloud account or model API is required. This is a retrospective analysis prototype. It has no connection to vehicle controls or alarms.

![SwarmGrid review queue with two synchronized camera angles and the decision panel](docs/workspace.png)

## Open the workspace

On the prepared Windows machine, double-click **[Start SwarmGrid.cmd](Start%20SwarmGrid.cmd)**. Keep its terminal open. It starts or reuses the dashboard on [127.0.0.1:18765](http://127.0.0.1:18765/) and opens a browser. If the default port is occupied, use the address printed in the terminal. Press Ctrl+C in the server terminal to stop.

On a fresh checkout, use Python 3.11 or newer and a browser with H.264 playback. These PowerShell commands install just the review app.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m swarmgrid serve --open
```

For the remaining commands, use the same Python environment. On macOS or Linux, use `.venv/bin/python` for the virtual environment.

### First review

1. Choose **Synthetic demo** and open **East crossing**. Play the highlighted interval. Switch to **Ceiling B** to see how the apparent overlap changes with viewpoint.
2. Toggle **Tracks**, **Paths** and **Zone**. The percentage beside a box is detector confidence. The **Reference** layer shows simulator boxes for comparison. Neither the box score nor the queue order measures danger.
3. Choose **Conflict**, **Ordinary crossing** or **Insufficient evidence** with keys 1–3 or the buttons. Add a note and use **Save & next**. Reopen a reviewed item to inspect the decision history.
4. **Recordings** includes footage that produced no candidates. **Insights** shows estimated passes, review counts, coverage and CSV export. The **Evidence** panel links to the detections and tracks for a recording.

The [demo](demo/README.md) has 12 synchronized camera recordings grouped into five simulated scenes. Replay loads saved detector outputs and runs the tracker and crossing rules locally. It requires neither a GPU nor a checkpoint. The original video from each camera stays available throughout review.

## Analyze new footage

A local detector with `person` and `forklift` classes is required. The prepared workspace contains both trained models. Weights and user recordings are excluded from Git. For a fresh setup, install PyTorch and torchvision appropriate to the machine, then the vision dependencies. The [training guide](training/README.md#rebuild) includes the exact GPU environment tested here.

```powershell
python -m pip install -r requirements-vision.txt
```

The default checkpoint is `models/warehouse/candidate.pt`, with `models/warehouse/best.pt` as fallback. Set `SWARMGRID_MODEL` to a trusted compatible local checkpoint to override it. If starting from source alone, the [candidate training script](training/Candidate.md#reproduction) can produce new weights on CUDA after installing the training dependencies. Retraining may produce different scores and hashes. Preserve the recorded weights if you need to reproduce the frozen evaluation.

Use **Import video** for one to six synchronized files of a single crossing. The total HTTP request limit is 1 GiB. Choose the same recording origin for every angle, keep lengths within half a second, name the cameras and draw the crossing separately on each preview. The [zone guide](docs/zones.md) covers exclusions, motion thresholds and optional surveyed floor coordinates. Start with short, constant-frame-rate recordings. The app cannot detect a misaligned clock or a moved camera.

### Run a full two-camera test

This example runs new inference on the two loading bay clips. It adds a recording to **Imported video**. The timestamp is illustrative. Use the original timestamp including its UTC offset for real recordings. Keep test footage in a separate workspace from operational observations.

```powershell
python -m swarmgrid ingest --site "Test warehouse" --zone "Loading bay" --start 2026-12-11T13:00:00-08:00 --camera "Ceiling A=demo/run-01-ceiling_00.mp4" --camera "Ceiling B=demo/run-01-ceiling_01.mp4" --config docs/loading-bay.json
```

To exercise the recorder and the review queue together, run this in another terminal and refresh **Recordings** after import. File replay still appears under **Imported video**.

```powershell
python -m swarmgrid.capture --site "Recorder trial" --zone "Loading bay" --camera "Ceiling A=demo/run-01-ceiling_00.mp4" --camera "Ceiling B=demo/run-01-ceiling_01.mp4" --config docs/loading-bay.json --duration 10 --segment 10 --realtime-file --ingest
```

For USB cameras, network streams, retry and spool settings, see [Record a crossing](docs/capture.md). Live capture writes synchronized segments. Analysis runs **after each segment closes**. One worker keeps the model in memory between groups. Missing observations receive no tracking credit. An encounter spanning a segment boundary can split or disappear.

## What produces a review

| Stage | Behavior |
|---|---|
| [Capture and import](swarmgrid/pipeline.py) | Normalize each view to an audio-free review MP4 and sample at up to 10 Hz. Record media and model checksums. |
| [Tracking](swarmgrid/analytics.py) | Associate boxes over time within a camera, suppress overlapping duplicates and require repeated measurements. Test the bottom midpoint of each confirmed box against the crossing. |
| [Event grouping](docs/zones.md#interpreting-the-review-queue) | Look for movement through the zone and overlapping or closely spaced pedestrian visits. Combine unambiguous windows across synchronized angles and preserve the source evidence. |
| [Review storage](swarmgrid/store.py) | Store inputs, versioned analyses and decision history in SQLite. A stale browser edit cannot silently overwrite a newer decision. |
| [Reporting](swarmgrid/reports.py) | Separate synthetic, imported and captured sources. Compare the seven days before and after a marked site change using recordings fully inside each period. |

Conflicts per 1,000 estimated passes stay hidden for synthetic scenes, fewer than 30 passes, under 90% recorded sample coverage, pending reviews or unresolved evidence. These are display thresholds. Sample coverage measures available observations within supplied footage. It cannot detect missing shifts. The comparison does not adjust for traffic mix, shift or operator differences.

## What the checks found

- **[Six fresh simulation runs](docs/holdout.md)** gave four matches for five rule-derived reference windows and no extra candidates. The unmatched window came from an ambiguous one-to-many overlap between camera views. The three box-pickup controls generated five candidates with a simple presence rule and zero with tracking. One control visibly contained a parked forklift.
- **[The five demo scenes](docs/evaluation.md)** had both actors localized in the same view at 494 of 500 sampled times using all angles, compared with 440 using ceiling A alone. Tracking recovered all five reference windows and counted six passes against five reference passes. These scenes informed the zone and duplicate handling choices.
- **[Detector selection](training/Candidate.md)** improved person matches from 170 to 194 of 205 labeled examples on four views of one held-out run. Person precision fell from 89.95% to 78.23%. Check the extra detections in cluttered views.
- **[Local timing](docs/latency.json)** on an RTX 4080 Laptop GPU used the same two ten-second clips three times at wall-clock pace. After segment closure, the review API returned the record, evidence and first video bytes in 17.1 seconds on the first run and 8.2 and 7.4 seconds with the model loaded. This includes processing and local storage. It excludes physical camera delay, queue backlog and browser rendering.

All measurements used synthetic footage. The reference comes from applying the crossing rules to simulator labels. These checks cannot establish the frequency of missed real incidents, false candidates per shift or a site change's effect. The [field evaluation plan](docs/field-check.md) describes the next test.

## Storage and privacy

- By default, `.swarmgrid/` holds the SQLite database, normalized media, detector settings and capture spool. Set `SWARMGRID_HOME` before starting the recorder and dashboard to use a separate private directory. Use `python -m swarmgrid serve --no-samples` to start an empty workspace in a fresh directory. Existing data remains available.
- The server listens on loopback and has no user accounts. Use a trusted computer and trusted videos and checkpoints. Anyone with access to the workspace may be able to see people, notes or footage. Track IDs are temporary and local to a view. Video is identifiable.
- `SWARMGRID_MEDIA_MB` defaults to 2048 MiB of managed MP4s. A full library rejects additional media. Leave extra disk space for temporary files, the database and the separate capture spool.
- `python -m swarmgrid expire --days 30` removes eligible imported review media older than 30 days, retaining original source files, bundled clips, evidence and decisions. Back up the workspace before expiration if replay will still be needed.

## Verify

```powershell
python -m scripts.evaluate
python -m unittest discover -s tests -q
python -m unittest training.test_candidate
```

The first command uses the Python standard library. The full test suite also needs the review and video dependencies. With Playwright 1.60.0 and Microsoft Edge installed, `python -m scripts.check_browser` exercises the dashboard in a temporary workspace. Add `--import-video` for a full inference check. With local weights, `python -m scripts.check_latency` times the capture-to-review workflow. See the [frozen evaluation](docs/holdout.md#reproduce) for the independent replay.

The [NVIDIA source notice and license](demo/README.md) cover the simulation assets. See [Ultralytics terms](https://www.ultralytics.com/license) for the model and its tooling. The original prototype is preserved in the Git history at `994ba43`.
