"""Loopback-only review service. Inference is independent of playback."""

import csv
from datetime import datetime, timezone
from importlib.util import find_spec
from io import StringIO
import json
import logging
from pathlib import Path
import tempfile
import threading
import uuid
from urllib.parse import urlsplit

from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from .pipeline import ingest, iso, label, model_path
from .reports import report
from .store import Conflict

log = logging.getLogger(__name__)


def vision_ready():
    return model_path().is_file() and all(
        find_spec(name) is not None
        for name in ("torch", "torchvision", "cv2", "imageio_ffmpeg", "ultralytics")
    )


def capture_state(home):
    try:
        state = json.loads(
            (home / "capture" / "status.json").read_text(encoding="utf-8")
        )
        age = (
            datetime.now(timezone.utc) - datetime.fromisoformat(state["updated_at"])
        ).total_seconds()
        if state["state"] not in ("stopped", "error", "unavailable") and (
            age > 5 or age < -1
        ):
            state["state"] = "stale"
        return state
    except (OSError, KeyError, TypeError, ValueError):
        return {"state": "unavailable", "cameras": {}}


def csv_row(values):
    # Fields entered by a reviewer should remain text when opened in spreadsheet software.
    return [
        "'" + s
        if isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@"))
        else s
        for s in values
    ]


def create_app(store, importer=ingest):
    app = Flask(__name__, static_folder="static")
    app.config.update(
        MAX_CONTENT_LENGTH=1024**3,
        MAX_FORM_PARTS=20,
        TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"],
    )
    app.json.sort_keys = False
    lock = threading.Lock()
    jobs = {}

    @app.before_request
    def local():
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.host:
                abort(403)
            if not request.is_json and request.headers.get("X-SwarmGrid") != "import":
                abort(415)

    @app.after_request
    def local_only(response):
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'",
            }
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.errorhandler(KeyError)
    def missing(error):
        return jsonify(error="The requested item is unavailable."), 404

    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(Conflict)
    def conflict(error):
        return jsonify(error=str(error)), 409

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    def payload():
        data = request.get_json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/api/health")
    def health():
        return jsonify(
            app="SwarmGrid",
            workspace=store.workspace,
            service="online",
            capture=capture_state(store.home),
            detector=vision_ready(),
            mode="observation",
        )

    @app.get("/api/catalog")
    def catalog():
        state = store.catalog()
        reports = {
            src: report(state, src) for src in ("synthetic", "capture", "replay")
        }
        return jsonify(**state, reports=reports)

    @app.get("/api/recordings/<key>")
    def evidence(key):
        data = store.evidence(key)
        if request.args.get("raw") != "1":
            inputs = data.pop("inputs")
            for name, samples in inputs.items():
                for frame, sample in zip(
                    data["views"][name]["frames"], samples, strict=True
                ):
                    frame["available"] = sample.get("available", True)
        return jsonify(data)

    @app.get("/api/media/<key>/<int:index>")
    def media(key, index):
        s = store.summary(key)
        if index >= len(s["cameras"]):
            abort(404)
        camera = list(s["cameras"])[index]
        path = store.media_path(s, camera)
        if not path.is_file() or path.stat().st_size != s["cameras"][camera]["bytes"]:
            abort(410, description="Recording unavailable or incomplete.")
        return send_file(
            path,
            mimetype="video/mp4",
            conditional=True,
            download_name=f"{key}-{index}.mp4",
        )

    @app.post("/api/events/<key>/review")
    def review(key):
        data = payload()
        return jsonify(
            store.decide(
                key, data.get("decision"), data.get("note", ""), data.get("revision")
            )
        )

    @app.get("/api/events/<key>/history")
    def history(key):
        return jsonify(store.history(key))

    @app.post("/api/changes")
    def mark():
        data = payload()
        rec = store.summary(data["recording"])
        if rec["source"] == "synthetic":
            raise ValueError("Use a dated site recording to mark a change.")
        when = iso(label(data.get("when")))
        return jsonify(
            id=store.mark(
                rec["site"], rec["zone"], when, label(data.get("description"))
            )
        ), 201

    @app.get("/api/export.csv")
    def export():
        state = store.catalog()
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "recording",
                "source",
                "site",
                "zone",
                "recorded_utc",
                "coverage",
                "estimated_passes",
                "event",
                "start_s",
                "end_s",
                "supporting_views",
                "decision",
                "note",
                "updated_utc",
                "model",
                "model_sha256",
            ]
        )
        for rec in state["recordings"]:
            if rec.get("superseded"):
                continue
            if request.args.get("source", rec["source"]) != rec["source"]:
                continue
            rows = [e for e in state["events"] if e["recording"] == rec["id"]]
            for i, event in enumerate(rows or [{}]):
                writer.writerow(
                    csv_row(
                        [
                            rec["id"],
                            rec["source"],
                            rec["site"],
                            rec["zone"],
                            rec["started"],
                            rec["coverage"],
                            rec["passes"] if i == 0 else None,
                            event.get("id"),
                            event.get("start"),
                            event.get("end"),
                            " | ".join(event.get("views", {})),
                            event.get("decision"),
                            event.get("note"),
                            event.get("updated"),
                            rec["model"],
                            rec["model_hash"],
                        ]
                    )
                )
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=swarmgrid-review.csv"
            },
        )

    @app.post("/api/imports")
    def start_import():
        if not vision_ready():
            return jsonify(
                error="Install the local detector and vision dependencies first."
            ), 503
        specs = json.loads(request.form.get("settings", "{}"))
        files = request.files.getlist("video")
        if not isinstance(specs, dict) or not isinstance(specs.get("views"), list):
            raise ValueError("Select a video and name the camera.")
        if len(files) != len(specs["views"]) or not 1 <= len(files) <= 6:
            raise ValueError("Select one to six synchronized videos.")
        site, zone, start = (
            label(specs.get("site")),
            label(specs.get("zone")),
            iso(label(specs.get("start"))),
        )
        if not all(isinstance(v, dict) for v in specs["views"]):
            raise ValueError("Invalid camera specification.")
        config = {label(v.get("name")): v.get("region", {}) for v in specs["views"]}
        if len(config) != len(files):
            raise ValueError("Use a distinct name for each camera.")
        key = uuid.uuid4().hex
        if not lock.acquire(blocking=False):
            return jsonify(
                error="Another import is running. Wait until it finishes."
            ), 409
        tmp = None
        try:
            tmp = tempfile.TemporaryDirectory(dir=store.home)
            sources = {}
            for i, (name, file) in enumerate(zip(config, files)):
                path = Path(tmp.name) / f"camera-{i}.mp4"
                file.save(path)
                sources[name] = path

            def progress(pct, message):
                jobs[key] = {"state": "running", "percent": pct, "message": message}

            def run():
                try:
                    result = importer(
                        store,
                        sources,
                        site=site,
                        zone=zone,
                        started=start,
                        config=config,
                        progress=progress,
                    )
                    jobs[key] = {
                        "state": "complete",
                        "percent": 100,
                        "recording": result,
                    }
                except Exception as exc:
                    log.exception("Import failed")
                    jobs[key] = {
                        "state": "failed",
                        "message": str(exc)
                        if isinstance(exc, ValueError)
                        else "Local analysis failed. Check video codecs, model and dependencies in the server log.",
                    }
                finally:
                    try:
                        tmp.cleanup()
                    finally:
                        lock.release()

            if len(jobs) >= 32:
                jobs.pop(next(iter(jobs)))
            progress(0, "Preparing import")
            threading.Thread(target=run, daemon=True).start()
        except Exception:
            lock.release()
            if tmp:
                tmp.cleanup()
            raise
        return jsonify(id=key), 202

    @app.get("/api/imports/<key>")
    def import_status(key):
        return jsonify(jobs[key])

    return app
