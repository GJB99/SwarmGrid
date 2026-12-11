"""Time two-camera recording through the local review API in a disposable workspace."""

import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import tempfile
import time

from swarmgrid.capture import SegmentImporter, capture
from swarmgrid.store import DEMO, ROOT, Store
from swarmgrid.web import create_app


def benchmark(repeats=3):
    with tempfile.TemporaryDirectory() as temp:
        store = Store(temp)
        importer = SegmentImporter(ROOT / "docs/loading-bay.json", store)
        client = create_app(store).test_client()
        views = json.loads((DEMO / "samples.json").read_text())[0]["cameras"]
        videos = {name: DEMO / spec["file"] for name, spec in views.items()}
        runs = []
        start = datetime.now(timezone.utc)
        for i in range(repeats):

            def completed(path):
                closed = time.perf_counter()
                key = importer(path)
                catalog = client.get("/api/catalog").get_json()
                records = [r for r in catalog["recordings"] if r["id"] == key]
                events = [e for e in catalog["events"] if e["recording"] == key]
                assert len(records) == 1 and len(events) == 1
                rec = records[0]
                assert rec["coverage"] == 1 and rec["passes"] == 1
                assert len(events[0]["views"]) == 2
                assert client.get(f"/api/recordings/{key}").status_code == 200
                for index in range(2):
                    with client.get(
                        f"/api/media/{key}/{index}", headers={"Range": "bytes=0-47"}
                    ) as response:
                        assert (
                            response.status_code == 206
                            and response.data[4:8] == b"ftyp"
                        )
                ready = time.perf_counter()
                runs.append(
                    dict(
                        model_sha256=rec["model_hash"],
                        pipeline=rec["pipeline"],
                        segment_s=rec["duration"],
                        views=len(rec["cameras"]),
                        hz=rec["hz"],
                        review_candidates=len(events),
                        coverage=rec["coverage"],
                        segment_to_api_s=round(ready - closed, 3),
                        start_to_api_s=round(ready - began, 3),
                    )
                )

            began = time.perf_counter()
            status = capture(
                videos,
                store.home / "capture",
                site="Synthetic timing check",
                zone="Loading bay",
                segment=10,
                duration=10,
                realtime_file=True,
                start=start + timedelta(seconds=i * 10),
                on_segment=completed,
            )
            if status["ingested"] != 1 or status["failed"] or status["bytes"] != 0:
                raise RuntimeError("Recording did not reach the review queue intact")
            print(json.dumps(runs[-1]), flush=True)
        return runs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = benchmark()
    if args.output:
        args.output.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
