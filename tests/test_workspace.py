"""Integration checks for review, reporting, media and import invariants."""

import csv
from datetime import datetime, timezone, timedelta
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch

from werkzeug.serving import make_server

from swarmgrid.__main__ import existing_server
from swarmgrid.pipeline import ingest, seed
from swarmgrid.reports import report
from swarmgrid.store import Store
from swarmgrid.web import create_app


class Workspace(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root)
        self.client = create_app(self.store).test_client()

    def test_launcher_reuses_only_the_same_workspace(self):
        with make_server("127.0.0.1", 0, create_app(self.store)) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                self.assertTrue(
                    existing_server(server.server_port, self.store.workspace)
                )
                other = Store(self.root / "other")
                self.assertFalse(existing_server(server.server_port, other.workspace))
            finally:
                server.shutdown()
                worker.join(2)

    def test_replay_works_without_inference_packages(self):
        with (
            patch("swarmgrid.web.find_spec", return_value=None),
            patch.dict(os.environ, SWARMGRID_MODEL=str(Path(__file__))),
        ):
            seed(self.store)
            self.assertFalse(self.client.get("/api/health").json["detector"])
            self.assertEqual(len(self.client.get("/api/catalog").json["events"]), 5)

    def test_seed_is_idempotent_and_observation_only(self):
        seed(self.store)
        seed(self.store)
        catalog = self.client.get("/api/catalog").json
        self.assertEqual(len(catalog["recordings"]), 5)
        self.assertEqual(len(catalog["events"]), 5)
        self.assertEqual(catalog["reports"]["capture"]["totals"]["recordings"], 0)
        self.assertIsNone(catalog["reports"]["synthetic"]["totals"]["rate"])
        health = self.client.get("/api/health").json
        self.assertEqual(health["capture"]["state"], "unavailable")
        self.assertEqual(health["mode"], "observation")
        event = catalog["events"][0]
        self.assertGreater(len(event["views"]), 1)
        path = "/api/recordings/" + event["recording"]
        evidence = self.client.get(path + "?raw=1").json
        self.assertEqual(set(evidence["references"]), set(evidence["inputs"]))
        self.assertNotEqual(evidence["inputs"], evidence["references"])
        self.assertNotIn("inputs", self.client.get(path).json)

    def test_same_recording_serves_range_requests_and_invalid_index(self):
        seed(self.store)
        key = self.store.catalog()["recordings"][0]["id"]
        for _ in range(2):
            with self.client.get(
                f"/api/media/{key}/0", headers={"Range": "bytes=0-47"}
            ) as res:
                self.assertEqual(res.status_code, 206)
                self.assertEqual(len(res.data), 48)
                self.assertEqual(res.data[4:8], b"ftyp")
        self.assertEqual(self.client.get(f"/api/media/{key}/9").status_code, 404)

    def test_decision_history_survives_restart_and_prevents_stale_writes(self):
        seed(self.store)
        key = self.store.catalog()["events"][0]["id"]
        path = f"/api/events/{key}/review"
        self.assertEqual(
            self.client.post(
                path, json=dict(decision="conflict", note="=1+1", revision=0)
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                path, json=dict(decision="ordinary", revision=0)
            ).status_code,
            409,
        )
        copy = Store(self.root)
        seed(copy)
        self.assertEqual(copy.history(key)[0]["note"], "=1+1")
        rows = list(csv.DictReader(StringIO(self.client.get("/api/export.csv").text)))
        self.assertEqual(next(r["note"] for r in rows if r["event"] == key), "'=1+1")
        self.assertEqual(
            self.client.post(path, json=dict(decision="clear", revision=1)).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                path, json=dict(decision="pending", revision=1)
            ).status_code,
            200,
        )
        self.assertEqual(
            [h["decision"] for h in copy.history(key)], ["pending", "conflict"]
        )

    def test_unavailable_camera_and_no_model(self):
        state = self.root / "capture/status.json"
        state.parent.mkdir()
        state.write_text(
            json.dumps(
                dict(
                    state="recording",
                    cameras={},
                    updated_at="2020-02-02T00:00:00+00:00",
                )
            )
        )
        with patch.dict(os.environ, SWARMGRID_MODEL=str(self.root / "missing.pt")):
            self.assertEqual(
                self.client.get("/api/health").json["capture"]["state"], "stale"
            )
            self.assertEqual(
                self.client.post(
                    "/api/imports", headers={"X-SwarmGrid": "import"}
                ).status_code,
                503,
            )
        self.assertFalse(self.store.catalog()["events"])

    def test_site_change_window_and_rate_suppression(self):
        def rec(index, day):
            return dict(
                id=str(index),
                started=f"2026-01-{day:02d}T08:00:00+00:00",
                site="X",
                zone="Y",
                source="capture",
                passes=31,
                coverage=1,
                duration=60,
            )

        data = dict(
            recordings=[rec(1, 1), rec(2, 9), rec(3, 11)],
            changes=[
                dict(
                    site="X",
                    zone="Y",
                    when_iso="2026-01-10T11:00:00+00:00",
                    description="Moved exit",
                )
            ],
            events=[
                dict(recording="2", decision="conflict"),
                dict(recording="3", decision="uncertain"),
            ],
        )
        delta = report(data, "capture")["comparisons"][0]
        self.assertEqual(delta["before"]["rate"], 32.3)
        self.assertEqual(delta["before"]["passes"], 31)
        self.assertIsNone(delta["after"]["rate"])
        data["recordings"][1]["coverage"] = 0.6
        self.assertIsNone(report(data, "capture")["comparisons"][0]["before"]["rate"])

    def test_no_source_file_makes_no_recording(self):
        with self.assertRaises(FileNotFoundError):
            ingest(
                self.store,
                {"A": self.root / "missing.mp4"},
                site="A",
                zone="B",
                started="2026-01-01T00:00Z",
                weights=Path(__file__),
            )
        self.assertFalse(self.store.catalog()["recordings"])

    def test_full_media_store_rolls_back_without_deleting_existing_files(self):
        existing = self.store.media / "old.mp4"
        existing.write_bytes(b"preserve")
        staging = self.store.home / "staging"
        staging.mkdir()
        new = staging / "next.mp4"
        new.write_bytes(b"new")
        with (
            patch.dict(os.environ, SWARMGRID_MEDIA_MB="0"),
            self.assertRaises(ValueError),
        ):
            self.store.put({"id": "demo"}, {}, [], {"next.mp4": new})
        self.assertEqual(existing.read_bytes(), b"preserve")
        self.assertFalse(self.store.has("demo"))
        self.assertFalse((self.store.media / "next.mp4").exists())

    def test_cache_integrity_versions_and_retention_with_numeric_camera_names(self):
        files = {}
        for name in ("10", "2"):
            f = self.root / f"{name}.mp4"
            f.write_bytes(name.encode() * 20)
            files[name] = f
        params = dict(
            store=self.store,
            sources=files,
            site="A",
            zone="B",
            started="2026-01-01T00:00Z",
            weights=Path(__file__),
            detector_factory=lambda *_: None,
        )
        result = (
            [{"t": 0, "detections": []}],
            dict(duration=1, coverage=1, predict_ms={"p50": 1, "p95": 1}),
        )

        def encode(src, dest):
            dest.write_bytes(src.read_bytes())

        with (
            patch("swarmgrid.pipeline.encode", side_effect=encode),
            patch("swarmgrid.pipeline.process_video", return_value=result) as process,
        ):
            key = ingest(**params)
            self.assertEqual(ingest(**params, manifest={}), key)
            self.assertEqual(process.call_count, 2)
            cams = self.store.catalog()["recordings"][0]["cameras"]
            for name in ["2", "10"]:
                index = cams[name]["media_index"]
                with self.client.get(f"/api/media/{key}/{index}") as r:
                    self.assertEqual(r.data, files[name].read_bytes())
            p = self.store.media / cams["2"]["file"]
            p.write_bytes(b"broken")
            self.assertEqual(self.client.get(f"/api/media/{key}/1").status_code, 410)
            self.assertEqual(ingest(**params), key)
            self.assertEqual(p.read_bytes(), files["2"].read_bytes())
            self.assertNotEqual(
                ingest(**params, config={"2": {"min_travel": 0.08}}), key
            )
            catalog = self.store.catalog()
            self.assertEqual(
                [r["superseded"] for r in catalog["recordings"]], [False, True]
            )
            self.assertEqual(report(catalog, "replay")["totals"]["recordings"], 1)
        self.assertEqual(
            self.store.expire_media(datetime.now(timezone.utc) + timedelta(minutes=1)),
            2,
        )
        self.assertEqual(len(self.store.catalog()["recordings"]), 2)
        self.assertTrue(files["2"].exists())
