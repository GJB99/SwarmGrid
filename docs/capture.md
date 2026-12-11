# Record a crossing

Use one capture process for the cameras that watch the same crossing. It runs independently of the dashboard. Each source has a single decoder, and the recorder writes all views against a common time grid. The optional importer runs on **closed segments**. This workflow is for retrospective review and has no vehicle-control connection.

Run from the SwarmGrid project root in the Python environment with OpenCV and NumPy installed. The default directory is `.swarmgrid/capture`. Set `SWARMGRID_HOME` to move both the capture spool and downstream application state. One capture owner can use a spool at a time.

## Try synchronized recordings first

The repository includes synchronized synthetic recordings. This example uses the two loading bay cameras. For your own inputs, choose constant-frame-rate files that start at the same instant.

```powershell
python -m swarmgrid.capture --site "Test warehouse" --zone "Loading bay" --camera "North=demo/run-01-ceiling_00.mp4" --camera "East=demo/run-01-ceiling_01.mp4" --duration 10 --segment 5 --fps 10
```

This writes two synchronized five-second groups if both files have ten seconds of footage. It runs as fast as decoding allows. Add `--realtime-file` to exercise the wall-clock pacing. Without `--duration`, file replay ends when all the recordings end. Use `--start 2026-12-11T12:34:56+00:00` for a known recording origin. Otherwise replay uses the time the run began. The source label remains `replay` in either case.

The recorder caps the frame rate at the slowest input file and samples by each source's frame index. If one source ends early, that view turns black for the missing interval. Align unrelated recording origins and convert variable-rate inputs to a common time base before recording them together. Keep sample replays in a test site to avoid mixing simulated and real observations.

## Capture live inputs

Use `device:0` for the first local camera, or `env:NAME` to read a configured RTSP URL from a process environment variable. For example, with `NORTH_RTSP` and `EAST_RTSP` already set, run the following command.

```powershell
python -m swarmgrid.capture --site Warehouse --zone "Crossing A" --camera North=env:NORTH_RTSP --camera East=env:EAST_RTSP --segment 30 --fps 10 --keep-mb 300 --config zones.json --ingest
```

Use a single camera to start if desired. Live sources and files cannot share one run. Stop with Ctrl+C to finalize the current partial group and drain pending imports. A live run without `--duration` keeps trying to reconnect when a camera is offline. A stream's first successful read resets its backoff. RTSP uses OpenCV's FFmpeg backend, with three-second open and read timeouts.

The local machine timestamps each received frame on a monotonic clock and aligns each output interval with UTC. These are **arrival timestamps**. Measure field latency and verify inter-camera timing with an observable common event before relying on aligned views. The recorder cannot infer the camera's exposure time, compensate for variable network lag or detect packets dropped upstream. Use an isolated trusted network. URLs are excluded from the recorder's JSON and import arguments, though native video libraries may include source information in diagnostic output.

## Import and retention

Without `--ingest`, segments remain in the spool until the byte limit evicts them. With `--ingest`, a single background worker feeds closed groups through the local import pipeline, retaining the detector in memory while its checkpoint is unchanged. It reads the zone config on startup. Restart capture after editing it. Configure the detector and downstream storage first. One crossing supports up to six views. Use camera labels matching the keys of `zones.json`. Coordinates are normalized to each view.

```json
{
  "North": {"zone": [[0.15,0.3],[0.85,0.3],[0.85,0.95],[0.15,0.95]], "exclusions": []},
  "East": {"zone": [[0.2,0.4],[0.8,0.4],[0.95,0.9],[0.05,0.9]], "exclusions": []}
}
```

Successful imports release the original spool files. Failed imports stay available for manual inspection and recovery until retention evicts them. Only new groups enter the automatic import queue. To retry a retained group with a manifest you trust, run `from pathlib import Path` and then `from swarmgrid.capture import ingest` in Python, followed by `ingest(Path("path/to/segment.json"), "zones.json")`. Move or remove the original group after verifying the import. A process can also call `capture(..., on_segment=callback)` directly. The callback receives a manifest path, must finish copying its inputs before returning, and must raise on failure.

The default spool budget is 300 decimal MB. Keep enough space for the open group and the currently importing group in addition to this budget. Closed groups are evicted oldest first, including queued groups if the importer falls behind. Queued evictions count as failed imports. This budget applies only to capture, independently of the application's library retention. Choose a segment length that keeps a typical crossing in one group. An encounter straddling a segment boundary can be split or missed.

## Inspect health and gaps

- `capture/status.json` contains the coordinator state, UTC `updated_at`, site, zone, mode and per-camera counters. Treat an active status more than five seconds old as stale. States include `starting`, `recording`, `degraded`, `unavailable`, `draining`, `stopped` and `error`. A final `stopped` state describes a finished recording, not current coverage.
- Camera `frames` counts decoded or grabbed frames. `dropped` counts intentional downsampling and overwritten or late frames. `missing` counts output time slots with no fresh sample. The recorder reports `last_frame_at`, `reconnects` and the camera state. A stale or disconnected feed never repeats the last frame as a fresh observation.
- The spool reports `segments`, `ingested`, `pending`, `failed`, `evicted` and `bytes`. The `last_import_s` field times the last successful callback, excluding capture and queue wait. A nonzero exit indicates a capture failure, no usable segment or failed import.
- A completed group has an `sg-…/segment.json` manifest and one local MP4 per camera with observations. Each camera's `samples` array maps output frame index to `[source_sequence, capture_offset_ms]` or `null` for an unobserved slot. The offset is relative to the group start. Missing slots in a partial view are black and excluded from measured coverage. A camera missing the whole segment has a null file entry. A group with no usable view produces no video or analysis.

Run the recorder checks with `python -m unittest discover -s tests -p test_capture.py -v`. They exercise real file decoding and MP4 output, simulated streaming interruptions, synchronization, retention and delivery failures. The integration tests use `imageio-ffmpeg` to verify frame alignment through review ingestion with a test detector. Validate actual cameras and network conditions separately at the site.
