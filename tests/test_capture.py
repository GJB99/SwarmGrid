"""Deterministic local smoke tests for stream capture and delivery."""

import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from swarmgrid.capture import Camera, SegmentImporter, capture, ingest
from swarmgrid.store import Store


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spool = self.root / "capture"

    def recording(self, name, count, fps=10):
        path = self.root / f"{name}.mp4"
        video = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (80, 60)
        )
        self.assertTrue(video.isOpened())
        for i in range(count):
            video.write(np.full((60, 80, 3), 130 + i % 90, dtype=np.uint8))
        video.release()
        return str(path)

    def manifests(self):
        return sorted(
            (json.loads(p.read_text()) for p in self.spool.glob("sg-*/segment.json")),
            key=lambda data: data["start"],
        )

    def record(self, sources, **kwargs):
        return capture(
            sources, self.spool, site="Example site", zone="Crossing", **kwargs
        )

    def test_file_sync_different_rates_short_source_and_partial_final_segment(self):
        cams = {"East": self.recording("a", 24, 20), "West": self.recording("b", 7)}
        start = datetime.fromisoformat("2026-12-01T19:20:00-07:00")
        result = self.record(cams, fps=10, segment=0.5, start=start)
        self.assertEqual(result["segments"], 3)
        self.assertEqual(result["cameras"]["West"]["missing"], 5)
        first, second, last = self.manifests()
        self.assertEqual(datetime.fromisoformat(first["start"]), start)
        self.assertEqual(first["source"], "replay")
        self.assertEqual(first["frames"], 5)
        self.assertEqual(last["frames"], 2)
        self.assertEqual(second["cameras"]["East"]["samples"][0], [10, 0])
        self.assertEqual(
            second["cameras"]["West"]["samples"], [[5, 0], [6, 100], None, None, None]
        )
        self.assertIsNone(last["cameras"]["West"]["file"])
        dt = datetime.fromisoformat(last["start"]) - datetime.fromisoformat(
            first["start"]
        )
        self.assertAlmostEqual(dt.total_seconds(), 1, places=2)
        for path in self.spool.glob("sg-*/segment.json"):
            data = json.loads(path.read_text())
            for camera in data["cameras"].values():
                if not camera["file"]:
                    continue
                stream = cv2.VideoCapture(str(path.parent / camera["file"]))
                try:
                    for stamp in camera["samples"]:
                        ok, frame = stream.read()
                        self.assertTrue(ok)
                        self.assertEqual(float(frame.mean()) < 5, stamp is None)
                    self.assertFalse(stream.read()[0])
                finally:
                    stream.release()

    def test_ingest_receives_closed_files_then_removes_successful_jobs(self):
        seen = []

        def receive(path):
            data = json.loads(path.read_text())
            self.assertTrue((path.parent / data["cameras"]["A"]["file"]).is_file())
            seen.append(path)
            if len(seen) == 1:
                raise RuntimeError("test failure")

        result = self.record(
            {"A": self.recording("test", 12)},
            duration=1,
            segment=0.5,
            on_segment=receive,
        )
        self.assertEqual(result["ingested"], 1)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(len(seen), 2)
        self.assertTrue(seen[0].is_file())
        self.assertFalse(seen[1].exists())
        cfg = self.root / "zones.json"
        cfg.write_text('{"A": {"min_travel": 0.06}}')
        with (
            patch.dict(os.environ, SWARMGRID_HOME=str(self.root)),
            patch("swarmgrid.pipeline.ingest") as invoke,
        ):
            ingest(seen[0], cfg)
        self.assertEqual(invoke.call_args.kwargs["source"], "replay")
        self.assertEqual(
            invoke.call_args.kwargs["manifest"], json.loads(seen[0].read_text())
        )
        self.assertEqual(invoke.call_args.kwargs["config"], {"A": {"min_travel": 0.06}})
        self.assertIsNotNone(result["last_import_s"])

    def test_serial_importer_reuses_only_identical_detector_weights(self):
        weights = self.root / "temporary.pt"
        weights.write_bytes(b"first")
        worker = SegmentImporter(store=Store(self.root))
        with (
            patch.dict(os.environ, SWARMGRID_MODEL=str(weights)),
            patch("swarmgrid.pipeline.Detector") as detector,
        ):
            detector.return_value.return_value = []
            stats = self.record(
                {"A": self.recording("a", 12)}, segment=0.6, on_segment=worker
            )
            self.assertEqual(stats["ingested"], 2)
            self.assertEqual(detector.call_count, 1)
            self.assertEqual(len(worker.store.catalog()["recordings"]), 2)
            weights.write_bytes(b"second")
            worker._model(weights, self.root)
            self.assertEqual(detector.call_count, 2)

    def check_partial_view(self, rate, length, short_count, sampled, measured):
        from swarmgrid.pipeline import ingest as analyze_recording
        from swarmgrid.store import Store

        store = Store(self.root)
        weights = self.root / "dummy.pt"
        weights.write_bytes(b"test detector")
        observations = []

        def detect(frame):
            observations.append(frame.mean())
            return []

        cams = {
            "East": self.recording("a", length, rate),
            "West": self.recording("b", short_count, rate),
        }
        self.record(cams, fps=rate)
        path = next(self.spool.glob("sg-*/segment.json"))
        data = json.loads(path.read_text())
        sources = {
            name: path.parent / camera["file"]
            for name, camera in data["cameras"].items()
        }
        key = analyze_recording(
            store,
            sources,
            site=data["site"],
            zone=data["zone"],
            started=data["start"],
            source=data["source"],
            manifest=data,
            weights=weights,
            detector_factory=lambda *_: detect,
        )
        self.assertEqual(len(observations), sampled + measured)
        self.assertGreater(min(observations), 75)
        self.assertAlmostEqual(
            store.summary(key)["coverage"], (sampled + measured) / (2 * sampled)
        )
        west = store.evidence(key)["inputs"]["West"]
        self.assertEqual(
            [f["available"] for f in west],
            [True] * measured + [False] * (sampled - measured),
        )

    def test_partial_view_reaches_review_without_inference_on_missing_frames(self):
        self.check_partial_view(
            rate=10, length=12, short_count=7, sampled=12, measured=7
        )

    def test_rate_conversion_never_promotes_a_repeated_frame_to_an_observation(self):
        self.check_partial_view(rate=5, length=6, short_count=4, sampled=6, measured=4)

    def test_rate_conversion_checks_gaps_on_the_frame_ffmpeg_actually_selected(self):
        # At 0.2 s FFmpeg's 30 Hz output uses source frame 5. The short view ends at frame 4.
        self.check_partial_view(
            rate=24, length=24, short_count=5, sampled=10, measured=2
        )

    def test_retention_honors_budget_without_evicting_an_active_import(self):
        self.spool.mkdir()
        unrelated = self.spool / "keep.json"
        unrelated.write_text("{}")
        src = {"A": self.recording("test", 16)}
        self.record(src)
        pinned = []

        def slow(path):
            pinned.append(path)
            time.sleep(0.25)
            self.assertTrue(path.is_file())

        result = self.record(src, segment=0.2, keep_mb=0.0001, on_segment=slow)
        self.assertGreaterEqual(result["evicted"], 1)
        self.assertEqual(result["ingested"], len(pinned))
        self.assertLessEqual(result["bytes"], 100)
        self.assertTrue(unrelated.exists())

    def test_drop_stale_samples_without_repeating_them(self):
        camera = Camera("device:1", "live", threading.Event())
        camera.frames = 42
        camera._arrive(1.0, object())
        self.assertIsNone(camera.live_sample(1.5, 0.1))
        self.assertEqual(camera.dropped, 1)
        self.assertEqual(camera.status(4, 0, 0.1)["state"], "stale")
        camera._arrive(2.1, object())
        self.assertIsNone(camera.live_sample(2.0, 0.2))
        self.assertEqual(camera.live_sample(2.2, 0.2)[0], 43)
        self.assertIsNone(camera.live_sample(2.3, 0.2))

    def test_late_sampler_keeps_fresh_frames_on_both_sides_of_the_deadline(self):
        camera = Camera("device:1", "live", threading.Event())
        for stamp in (1.01, 1.04, 1.09, 1.11):
            camera._arrive(stamp, object())
        self.assertEqual(camera.live_sample(1.1, 0.1)[:2], (2, 1.09))
        self.assertEqual(camera.live_sample(1.2, 0.1)[:2], (3, 1.11))
        self.assertIsNone(camera.live_sample(1.3, 0.1))
        self.assertEqual(camera.dropped, 2)

    def test_reader_reconnects_and_releases_streams(self):
        stop = threading.Event()
        camera = Camera("device:1", "live", stop)
        bad, good = Mock(), Mock()
        bad.read.return_value = False, None

        def read():
            stop.set()
            return True, object()

        good.read.side_effect = read
        with patch.object(camera, "_connect", side_effect=[bad, good]):
            camera._read_live()
        bad.release.assert_called_once()
        good.release.assert_called_once()
        self.assertEqual(camera.reconnects, 1)
        self.assertEqual(camera.frames, 1)

    def test_disconnected_camera_preserves_alignment_and_redacts_urls(self):
        sample = Camera.live_sample

        def feed(camera, deadline, period):
            if camera.source == "device:0":
                camera._arrive(deadline - period / 2, np.zeros((60, 80, 3), np.uint8))
            return sample(camera, deadline, period)

        with (
            patch.object(Camera, "_read_live", lambda _cam: None),
            patch.object(Camera, "live_sample", feed),
        ):
            result = self.record(
                {"up": "device:0", "down": "rtsp://example:secret@localhost/feed"},
                duration=0.4,
            )
        self.assertEqual(result["segments"], 1)
        self.assertEqual(result["cameras"]["up"]["missing"], 0)
        self.assertEqual(result["cameras"]["down"]["missing"], 4)
        self.assertEqual(self.manifests()[0]["source"], "capture")
        self.assertIsNone(self.manifests()[0]["cameras"]["down"]["file"])
        for path in self.spool.rglob("*.json"):
            self.assertNotIn("secret", path.read_text())

    def test_all_offline_never_produces_a_clip_or_submits_for_analysis(self):
        callback = Mock()
        with patch.object(Camera, "_read_live", lambda _cam: None):
            result = self.record({"A": "device:1"}, duration=0.2, on_segment=callback)
        self.assertEqual(result["state"], "unavailable")
        self.assertEqual(result["segments"], 0)
        self.assertEqual(self.manifests(), [])
        callback.assert_not_called()

    def test_rejects_ambiguous_sources_and_bad_config(self):
        file = self.recording("test", 10)
        with self.assertRaises(ValueError):
            self.record({"A": file, "B": "device:0"})
        with self.assertRaises(ValueError):
            self.record({"A": file}, start=datetime.fromisoformat("2026-12-01"))
        for options in ({"duration": float("nan")}, {"fps": 0}, {"segment": -1}):
            with self.assertRaises(ValueError):
                self.record({"A": file}, **options)


if __name__ == "__main__":
    unittest.main()
