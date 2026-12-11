"""SQLite is the durable boundary between analysis, playback and review."""

from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
DECISIONS = ("pending", "conflict", "ordinary", "uncertain")


def home_dir():
    return Path(os.getenv("SWARMGRID_HOME", ROOT / ".swarmgrid")).resolve()


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def pack(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


class Conflict(Exception):
    pass


class Store:
    def __init__(self, home=None):
        self.home = Path(home or home_dir()).resolve()
        self.media = self.home / "media"
        self.media.mkdir(exist_ok=True, parents=True)
        self.path = self.home / "review.sqlite"
        self.workspace = hashlib.sha256(os.fsencode(self.path)).hexdigest()[:16]
        with self.db() as db:
            db.execute("pragma journal_mode=wal")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS recordings (
                    id TEXT PRIMARY KEY, summary TEXT NOT NULL, evidence BLOB NOT NULL,
                    created TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY, recording TEXT NOT NULL REFERENCES recordings(id),
                    detail TEXT NOT NULL, decision TEXT NOT NULL DEFAULT 'pending',
                    note TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0,
                    updated TEXT
                );
                CREATE INDEX IF NOT EXISTS by_recording ON events(recording);
                CREATE TABLE IF NOT EXISTS revisions (
                    event TEXT REFERENCES events(id), revision INTEGER, decision TEXT NOT NULL,
                    note TEXT NOT NULL, updated TEXT NOT NULL, PRIMARY KEY (event, revision)
                );
                CREATE TABLE IF NOT EXISTS changes (
                    id INTEGER PRIMARY KEY, site TEXT, zone TEXT, when_iso TEXT, description TEXT
                );
            """)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("pragma foreign_keys=on")
        try:
            with db:
                yield db
        finally:
            db.close()

    def has(self, key):
        with self.db() as db:
            return (
                db.execute("SELECT 1 FROM recordings WHERE id=?", (key,)).fetchone()
                is not None
            )

    def _publish(self, files):
        """Publish normalized videos under the database write lock."""
        if not files:
            return
        existing = {p.name: p.stat().st_size for p in self.media.glob("*.mp4")}
        for name, path in files.items():
            if Path(name).name != name or path.parent.parent != self.home:
                raise ValueError("Unexpected managed media path.")
            existing[name] = path.stat().st_size
        limit = int(os.getenv("SWARMGRID_MEDIA_MB", "2048"))
        if sum(existing.values()) > limit * 1024**2:
            raise ValueError(
                "Local media limit reached. Archive older recordings or raise SWARMGRID_MEDIA_MB."
            )
        for name, path in files.items():
            path.replace(self.media / name)

    def restore(self, files):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._publish(files)

    def put(self, summary, evidence, events, files=None):
        key = summary["id"]
        blob = gzip.compress(pack(evidence).encode(), compresslevel=2)
        with self.db() as db:
            new = db.execute(
                "INSERT OR IGNORE INTO recordings VALUES(?,?,?,?)",
                (key, pack(summary), blob, utcnow()),
            ).rowcount
            if new:
                db.executemany(
                    "INSERT INTO events(id,recording,detail) VALUES(?,?,?)",
                    [
                        (f"{key}-{i + 1}", key, pack(event))
                        for i, event in enumerate(events)
                    ],
                )
                self._publish(files)
        return key

    def summary(self, key):
        with self.db() as db:
            row = db.execute(
                "SELECT summary FROM recordings WHERE id=?", (key,)
            ).fetchone()
            if not row:
                raise KeyError(key)
            return json.loads(row[0])

    def evidence(self, key):
        with self.db() as db:
            row = db.execute(
                "SELECT evidence FROM recordings WHERE id=?", (key,)
            ).fetchone()
            if not row:
                raise KeyError(key)
            return json.loads(gzip.decompress(row[0]))

    def media_path(self, summary, camera):
        base = DEMO if summary["source"] == "synthetic" else self.media
        filename = summary["cameras"][camera]["file"]
        if Path(filename).name != filename or not filename.endswith(".mp4"):
            raise KeyError(camera)
        return base / filename

    def catalog(self):
        with self.db() as db:
            db.execute("BEGIN")
            recordings = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT summary FROM recordings ORDER BY rowid DESC"
                )
            ]
            events = [
                {
                    **json.loads(r["detail"]),
                    **{k: r[k] for k in r.keys() if k != "detail"},
                }
                for r in db.execute("SELECT * FROM events ORDER BY rowid DESC")
            ]
            changes = [
                dict(row)
                for row in db.execute("SELECT * FROM changes ORDER BY when_iso DESC")
            ]
        seen = set()
        for rec in recordings:
            observation = rec.get("observation", rec.get("run", rec["id"]))
            rec["superseded"] = observation in seen
            seen.add(observation)
            for index, (camera, view) in enumerate(rec["cameras"].items()):
                view["media_index"] = (
                    index  # JS sorts integer-like object keys before other keys.
                )
                file = self.media_path(rec, camera)
                try:
                    view["available"] = file.stat().st_size == view["bytes"]
                except OSError:
                    view["available"] = False
        return {"recordings": recordings, "events": events, "changes": changes}

    def decide(self, event, decision, note, revision):
        if decision not in DECISIONS or not isinstance(note, str) or len(note) > 1200:
            raise ValueError(
                "Choose a review outcome and use at most 1,200 characters."
            )
        if type(revision) is not int or revision < 0:
            raise ValueError("A review version is required.")
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT revision FROM events WHERE id=?", (event,)
            ).fetchone()
            if not row:
                raise KeyError(event)
            if row[0] != revision:
                raise Conflict(
                    "This review changed in another window. Reload before editing."
                )
            now = utcnow()
            db.execute(
                "UPDATE events SET decision=?,note=?,revision=revision+1,updated=? WHERE id=?",
                (decision, note.strip(), now, event),
            )
            db.execute(
                "INSERT INTO revisions VALUES(?,?,?,?,?)",
                (event, revision + 1, decision, note.strip(), now),
            )
        return {
            "id": event,
            "revision": revision + 1,
            "decision": decision,
            "note": note.strip(),
            "updated": now,
        }

    def history(self, event):
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM revisions WHERE event=? ORDER BY revision DESC",
                    (event,),
                )
            ]

    def mark(self, site, zone, at, description):
        with self.db() as db:
            return db.execute(
                "INSERT INTO changes(site,zone,when_iso,description) VALUES(?,?,?,?)",
                (site, zone, at, description),
            ).lastrowid

    def expire_media(self, before):
        """Explicit retention command. Keep the review ledger and shared assets still in use."""
        keep = set()
        candidates = set()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            for rec in db.execute("SELECT summary,created FROM recordings"):
                summary = json.loads(rec["summary"])
                if summary["source"] != "synthetic":
                    for camera in summary["cameras"]:
                        path = self.media_path(summary, camera)
                        (
                            candidates
                            if datetime.fromisoformat(rec["created"]) < before
                            else keep
                        ).add(path)
            removed = 0
            for path in candidates - keep:
                if (
                    path.parent == self.media
                    and path.is_file()
                    and not path.is_symlink()
                ):
                    path.unlink()
                    removed += 1
        return removed
