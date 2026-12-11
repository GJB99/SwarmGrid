"""Run python -m swarmgrid for a local review workspace."""

import argparse
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path

from .pipeline import ingest, seed
from .store import Store, utcnow

DEFAULT_PORT = 18765


def existing_server(port, workspace):
    """Avoid attaching the launcher to a different review workspace."""
    client = HTTPConnection("127.0.0.1", port, timeout=0.75)
    try:
        client.request("GET", "/api/health")
        response = client.getresponse()
        if response.status == 200:
            info = json.loads(response.read(65536))
            return info.get("app") == "SwarmGrid" and info.get("workspace") == workspace
    except (OSError, ValueError, AttributeError, HTTPException):
        pass
    finally:
        client.close()
    return False


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve", help="Start a local review dashboard")
    serve.add_argument("--port", type=int)
    serve.add_argument(
        "--open", action="store_true", help="Open the dashboard in the default browser"
    )
    serve.add_argument(
        "--no-samples", action="store_true", help="Do not seed sample recordings"
    )
    load = sub.add_parser("ingest", help="Analyze aligned video recordings offline")
    load.add_argument("--camera", action="append", required=True, metavar="LABEL=VIDEO")
    load.add_argument("--zone", required=True)
    load.add_argument("--site", required=True)
    load.add_argument("--source", choices=["capture", "replay"], default="replay")
    load.add_argument(
        "--start",
        help="ISO 8601 recording time with UTC offset. Defaults to import time.",
    )
    load.add_argument("--config", type=Path)
    load.add_argument("--weights", type=Path)
    load.add_argument("--capture-manifest", type=Path)
    expire = sub.add_parser(
        "expire", help="Expire imported media, retaining decisions and tracks"
    )
    expire.add_argument(
        "--days", type=int, required=True, help="Minimum days since import"
    )
    args = parser.parse_args()
    store = Store()
    if args.command == "expire":
        if args.days < 1:
            parser.error("Retention must be at least one day.")
        cutoff = datetime.now(timezone.utc) - timedelta(days=args.days)
        print("Media files expired", store.expire_media(cutoff))
    elif args.command == "ingest":
        cameras = {}
        for spec in args.camera:
            name, sep, file = spec.partition("=")
            if not sep or name in cameras or not Path(file).is_file():
                parser.error("Each camera needs a unique label and a readable file.")
            cameras[name] = Path(file)
        key = ingest(
            store,
            cameras,
            site=args.site,
            zone=args.zone,
            started=args.start or utcnow(),
            config=read(args.config),
            weights=args.weights,
            source=args.source,
            manifest=read(args.capture_manifest),
        )
        print(json.dumps(store.summary(key)))
    else:
        from .web import create_app

        if not getattr(args, "no_samples", False):
            seed(store)
        app = create_app(store)
        from werkzeug.serving import make_server

        from socket import AF_INET, SOCK_STREAM, socket

        requested = getattr(args, "port", None)
        port = DEFAULT_PORT if requested is None else requested
        if not 0 <= port <= 65535:
            parser.error(
                "Choose a port from 1 to 65535 or use 0 for automatic assignment."
            )
        opening = getattr(args, "open", False)
        if opening:
            import webbrowser

        # Windows allows a second SO_REUSEADDR listener to bind an occupied port.
        if port:
            with socket(AF_INET, SOCK_STREAM) as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError:
                    if opening and existing_server(port, store.workspace):
                        webbrowser.open(f"http://127.0.0.1:{port}/")
                        return
                    if requested is not None:
                        parser.error(f"Port {port} is unavailable. Try --port 0.")
                    port = 0
        with make_server("127.0.0.1", port, app, threaded=True) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"SwarmGrid is running at {url}  |  Ctrl+C to stop.", flush=True)
            if opening:
                webbrowser.open(url)
            server.serve_forever()


if __name__ == "__main__":
    main()
