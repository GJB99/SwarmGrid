"""Local synchronized segment capture. See docs/capture.md for timing semantics."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import pipeline
from .store import Store


def _utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(
        timespec="milliseconds"
    )


def _save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    # On Windows a dashboard read can briefly prevent an atomic rename.
    for attempt in range(4):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.02)


@contextmanager
def _exclusive(root):
    """One coordinator owns retention, segment numbering and status per spool."""
    root.mkdir(exist_ok=True, parents=True)
    with (root / "capture.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Capture directory is busy") from exc
        yield


class Camera:
    """Buffer recent arrivals for a delayed sampler. Files follow the replay clock."""

    def __init__(self, source, mode, stop):
        self.source, self.mode, self.stop = source, mode, stop
        self.lock = threading.Lock()
        self.arrivals = deque(maxlen=3)
        self.last_at = None
        self.frames = self.dropped = self.missing = self.reconnects = 0
        self.state = "connecting"

    def open(self, stack):
        if self.mode == "file":
            self.cap = cv2.VideoCapture(self.source)
            stack.callback(self.cap.release)
            self.rate = self.cap.get(cv2.CAP_PROP_FPS)
            if (
                not self.cap.isOpened()
                or not math.isfinite(self.rate)
                or self.rate <= 0
            ):
                raise ValueError("Unreadable recording or invalid frame rate")
            self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            self.state = "online"
        else:
            worker = threading.Thread(target=self._read_live, daemon=True)
            worker.start()
            stack.callback(worker.join, 4)

    def _connect(self):
        if self.source.startswith("device:"):
            return cv2.VideoCapture(int(self.source[7:]))
        return cv2.VideoCapture(
            self.source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                3000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                3000,
            ],
        )

    def _read_live(self):
        delay = 0.5
        while not self.stop.is_set():
            cap = None
            try:
                cap = self._connect()
                while not self.stop.is_set() and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    delay = 0.5
                    self._arrive(time.monotonic(), frame)
            except (cv2.error, OSError):
                pass  # The status file records failures without exposing source URLs.
            finally:
                if cap is not None:
                    cap.release()
            with self.lock:
                self.state = "offline"
            if self.stop.wait(delay):
                return
            self.reconnects += 1
            delay = min(8, 2 * delay)

    def file_sample(self, t):
        if self.state == "ended":
            return None
        wanted = math.floor(t * self.rate + 1e-6)
        while self.frames <= wanted:
            if not self.cap.grab():
                expected = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if not self.frames or self.frames + 1 < expected:
                    raise OSError("Incomplete recording")
                self.state = "ended"
                return None
            self.frames += 1
            if self.frames <= wanted:
                self.dropped += 1
        ok, frame = self.cap.retrieve()
        if not ok:
            raise OSError("Recording decode failed")
        self.last_at = time.monotonic()
        return wanted, wanted / self.rate, frame

    def _arrive(self, stamp, frame):
        with self.lock:
            self.dropped += int(len(self.arrivals) == self.arrivals.maxlen)
            self.last_at = stamp
            self.arrivals.append((self.frames, stamp, frame))
            self.frames += 1
            self.state = "online"

    def live_sample(self, deadline, period):
        with self.lock:
            # A frame received after the deadline belongs to a later slot. Keep it
            # without losing the last valid sample when the sampler wakes up late.
            best = None
            while self.arrivals and self.arrivals[0][1] <= deadline:
                if best is not None:
                    self.dropped += 1
                best = self.arrivals.popleft()
            if best is not None and best[1] < deadline - period:
                self.dropped += 1
                return None
            return best

    def status(self, now, epoch, period):
        with self.lock:
            state = self.state
            if (
                self.mode == "live"
                and state == "online"
                and now - self.last_at > max(1, period * 2)
            ):
                state = "stale"
            return dict(
                state=state,
                frames=self.frames,
                dropped=self.dropped,
                missing=self.missing,
                reconnects=self.reconnects,
                last_frame_at=_utc(epoch + self.last_at)
                if self.last_at is not None
                else None,
            )


class Segment:
    """Write a fixed time grid without reusing a detection during a source gap."""

    def __init__(self, root, names, fps, start, site, zone, source):
        self.root = root / ("sg-" + uuid.uuid4().hex)
        self.root.mkdir()
        self.writers = {}
        self.data = dict(
            version=1,
            start=_utc(start),
            site=site,
            zone=zone,
            source=source,
            fps=fps,
            frames=0,
            cameras={
                name: dict(file=None, recorded=0, missing=0, samples=[])
                for name in names
            },
        )

    def append(self, samples, offset):
        for i, (name, sample) in enumerate(samples.items()):
            view = self.data["cameras"][name]
            if sample is not None:
                seq, stamp, frame = sample
                h, w = frame.shape[:2]
                if name not in self.writers:
                    size = (w - w % 2, h - h % 2)
                    view["file"] = f"view_{i:02d}.mp4"
                    writer = cv2.VideoWriter(
                        str(self.root / view["file"]),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        self.data["fps"],
                        size,
                    )
                    if not writer.isOpened():
                        raise OSError("OpenCV cannot write MP4 video")
                    blank = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                    self.writers[name] = (writer, blank)
                    for _ in range(self.data["frames"]):
                        writer.write(blank)
                writer, blank = self.writers[name]
                if (w - w % 2, h - h % 2) != blank.shape[1::-1]:
                    raise ValueError("Camera resolution changed during capture")
                frame = frame[: blank.shape[0], : blank.shape[1]]
                writer.write(frame)
                view["recorded"] += 1
                view["samples"].append([seq, round(1000 * (stamp - offset), 3)])
            else:
                view["missing"] += 1
                view["samples"].append(None)
                if name in self.writers:
                    writer, blank = self.writers[name]
                    writer.write(blank)
        self.data["frames"] += 1

    def close(self):
        for writer, _ in self.writers.values():
            writer.release()
        if not self.writers:
            self.root.rmdir()
            return None
        for view in self.data["cameras"].values():
            if view["file"]:
                cap = cv2.VideoCapture(str(self.root / view["file"]))
                try:
                    if (
                        cap.get(cv2.CAP_PROP_FRAME_COUNT) != self.data["frames"]
                        or not cap.grab()
                    ):
                        raise OSError("Incomplete segment")
                finally:
                    cap.release()
        self.data["duration"] = self.data["frames"] / self.data["fps"]
        path = self.root / "segment.json"
        _save(path, self.data)
        return path


class Spool:
    """Serializes potentially slow imports while the next interval records."""

    def __init__(self, root, limit, callback, executor):
        self.root, self.limit, self.callback, self.executor = (
            root,
            limit,
            callback,
            executor,
        )
        self.pending = deque()
        self.job = self.busy = None
        self.stats = dict(
            segments=0, evicted=0, ingested=0, failed=0, last_import_s=None
        )
        self.sizes = {}
        folders = [
            p
            for p in root.iterdir()
            if re.fullmatch(r"sg-[0-9a-f]{32}", p.name)
            and p.is_dir()
            and not p.is_symlink()
            and p.resolve().parent == root
        ]
        for directory in sorted(folders, key=lambda p: p.stat().st_mtime):
            self._remember(directory / "segment.json")
        self.poll()

    def _remember(self, path):
        self.sizes[path] = sum(
            p.stat().st_size for p in path.parent.iterdir() if p.is_file()
        )

    def _remove(self, path):
        for p in path.parent.iterdir():
            if re.fullmatch(r"view_\d+\.mp4|segment\.(json|tmp)", p.name):
                p.unlink()
        path.parent.rmdir()
        del self.sizes[path]

    def add(self, path):
        if path is not None:
            self._remember(path)
            self.stats["segments"] += 1
            if self.callback:
                self.pending.append(path)
        self.poll()

    def poll(self):
        if self.job and self.job.done():
            if self.job.exception() is not None:
                self.stats["failed"] += 1
                reason = type(self.job.exception()).__name__
                print(
                    f"Segment import failed ({reason}). Check the recorder spool and detector.",
                    file=sys.stderr,
                )
            else:
                self.stats["last_import_s"] = self.job.result()
                self._remove(self.busy)
                self.stats["ingested"] += 1
            self.job = self.busy = None
        if self.pending and self.busy is None:
            self.busy = self.pending.popleft()
            self.job = self.executor.submit(self._deliver, self.busy)
        while sum(self.sizes.values()) > self.limit:
            oldest = next((p for p in self.sizes if p != self.busy), None)
            if oldest is None:
                break
            if oldest in self.pending:
                self.pending.remove(oldest)
                self.stats["failed"] += 1
            self._remove(oldest)
            self.stats["evicted"] += 1
        self.stats["pending"] = len(self.pending) + int(self.busy is not None)
        self.stats["bytes"] = sum(self.sizes.values())

    def _deliver(self, manifest):
        start = time.perf_counter()
        self.callback(manifest)
        return round(time.perf_counter() - start, 3)


class SegmentImporter:
    """One serial spool worker. Reuse the detector while its weights are unchanged."""

    def __init__(self, config=None, store=None):
        self.store = store or Store()
        self.config = (
            json.loads(Path(config).read_text(encoding="utf-8-sig")) if config else {}
        )
        self._loaded = self._detector = None

    def _model(self, weights, home):
        fingerprint = pipeline.digest(weights)
        if self._loaded != fingerprint:
            self._detector = pipeline.Detector(weights, home)
            self._loaded = fingerprint
        return self._detector

    def __call__(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        sources = {}
        for name, view in data["cameras"].items():
            if view["file"]:
                video = (path.parent / view["file"]).resolve()
                if video.parent != path.parent.resolve() or not re.fullmatch(
                    r"view_\d+\.mp4", video.name
                ):
                    raise ValueError("Unexpected video path in segment")
                sources[name] = video
        return pipeline.ingest(
            self.store,
            sources,
            site=data["site"],
            zone=data["zone"],
            started=data["start"],
            source=data["source"],
            config=self.config,
            manifest=data,
            detector_factory=self._model,
        )


def ingest(path, config=None):
    """Manually retry a single retained recording."""
    return SegmentImporter(config)(path)


def _mode(source):
    if re.fullmatch(r"device:\d+", source) or source.startswith(
        ("rtsp://", "rtsps://")
    ):
        return "live"
    if Path(source).is_file():
        return "file"
    raise ValueError("Expected a local recording, device:N or RTSP source")


def capture(
    sources,
    root,
    *,
    site,
    zone,
    fps=10,
    segment=30,
    duration=None,
    realtime_file=False,
    keep_mb=300,
    on_segment=None,
    stop=None,
    start=None,
):
    """Run one crossing. The callback receives the completed segment manifest path."""
    sources = {name: os.fspath(src) for name, src in sources.items()}
    if not 1 <= len(sources) <= 6 or not all(
        name.strip() == name and name for name in sources
    ):
        raise ValueError("Supply one to six named views")
    modes = {_mode(src) for src in sources.values()}
    if len(modes) != 1:
        raise ValueError("Supply live cameras or a synchronized set of recordings")
    mode = modes.pop()
    if start is not None and (mode != "file" or start.utcoffset() is None):
        raise ValueError(
            "An explicit start requires synchronized files and a UTC offset"
        )
    if not 1 <= fps <= 60 or not 0 < segment <= 3600 or not 0 < keep_mb < math.inf:
        raise ValueError("Invalid frame rate, segment length or spool size")
    if duration is not None and not 0 < duration < math.inf:
        raise ValueError("Duration must be positive")
    root, stop = Path(root).resolve(), stop or threading.Event()
    cameras = {key: Camera(src, mode, stop) for key, src in sources.items()}
    with _exclusive(root), ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        spool = Spool(root, int(keep_mb * 1_000_000), on_segment, pool)
        epoch = time.time() - time.monotonic()

        def status(state=None):
            now = time.monotonic()
            views = {n: c.status(now, epoch, 1 / fps) for n, c in cameras.items()}
            if state in ("stopped", "draining", "error"):
                for view in views.values():
                    if view["state"] == "online":
                        view["state"] = "stopped"
            online = sum(v["state"] == "online" for v in views.values())
            if state is None:
                state = (
                    "recording"
                    if online == len(views)
                    else "degraded"
                    if online
                    else "unavailable"
                )
            record = dict(
                state=state,
                updated_at=_utc(time.time()),
                site=site,
                zone=zone,
                mode=mode,
                cameras=views,
                **spool.stats,
            )
            _save(root / "status.json", record)
            return record

        status("starting")
        clip = None
        try:
            for cam in cameras.values():
                cam.open(stack)
            if mode == "file":
                fps = min(fps, *(c.rate for c in cameras.values()))
            length = max(1, round(fps * segment))
            ticks = (
                max(1, math.floor(fps * duration)) if duration is not None else math.inf
            )
            origin = time.monotonic()
            start_time = start.timestamp() if start else epoch + origin
            index = last_status = 0
            try:
                while index < ticks and not stop.is_set():
                    deadline = origin + (index + 1) / fps
                    if (mode == "live" or realtime_file) and stop.wait(
                        max(0, deadline - time.monotonic())
                    ):
                        break
                    if mode == "file":
                        jobs = {
                            n: c.pool.submit(c.file_sample, index / fps)
                            for n, c in cameras.items()
                        }
                        slots = {n: f.result() for n, f in jobs.items()}
                        if all(s is None for s in slots.values()):
                            break
                    else:
                        slots = {
                            n: c.live_sample(deadline, 1 / fps)
                            for n, c in cameras.items()
                        }
                    for name, slot in slots.items():
                        if slot is None:
                            cameras[name].missing += 1
                    if clip is None:
                        offset = index / fps
                        clip = Segment(
                            root,
                            cameras,
                            fps,
                            start_time + offset,
                            site,
                            zone,
                            "replay" if mode == "file" else "capture",
                        )
                    clip.append(slots, offset if mode == "file" else origin + offset)
                    index += 1
                    if index % length == 0:
                        spool.add(clip.close())
                        clip = None
                    if time.monotonic() - last_status >= 1:
                        spool.poll()
                        status()
                        last_status = time.monotonic()
            except KeyboardInterrupt:
                pass
            stop.set()
            if clip is not None:
                spool.add(clip.close())
            while spool.stats["pending"]:
                status("draining")
                time.sleep(0.2)
                spool.poll()
            return status("stopped" if spool.stats["segments"] else "unavailable")
        except BaseException:
            if clip is not None:
                for writer, _ in clip.writers.values():
                    writer.release()
            status("error")
            raise
        finally:
            stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument(
        "--camera", action="append", required=True, metavar="NAME=SOURCE"
    )
    parser.add_argument(
        "--config", type=Path, help="Zone polygons for downstream ingestion"
    )
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--segment", type=float, default=30, help="Seconds per group")
    parser.add_argument("--duration", type=float, help="Stop after this many seconds")
    parser.add_argument(
        "--start", type=datetime.fromisoformat, help="Replay origin with ISO UTC offset"
    )
    parser.add_argument("--keep-mb", type=float, default=300)
    parser.add_argument("--realtime-file", action="store_true")
    parser.add_argument("--ingest", action="store_true")
    args = parser.parse_args()
    sources = {}
    for item in args.camera:
        name, _, source = item.partition("=")
        if (
            not re.fullmatch(r"[\w][\w .-]{0,63}", name)
            or name != name.strip()
            or name in sources
        ):
            parser.error("Use a unique camera label up to 64 characters")
        if source.startswith("env:"):
            source = os.getenv(source[4:], "")
        if not source:
            parser.error("Camera source is missing")
        sources[name] = source
    if args.config and not args.config.is_file():
        parser.error("Zone config is missing")
    if len(sources) > 6:
        parser.error("At most six synchronized views per crossing")
    home = Path(
        os.environ.get(
            "SWARMGRID_HOME", Path(__file__).resolve().parents[1] / ".swarmgrid"
        )
    )
    try:
        report = capture(
            sources,
            home / "capture",
            site=args.site,
            zone=args.zone,
            fps=args.fps,
            duration=args.duration,
            segment=args.segment,
            keep_mb=args.keep_mb,
            realtime_file=args.realtime_file,
            start=args.start,
            on_segment=SegmentImporter(args.config) if args.ingest else None,
        )
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.exit(
            1,
            f"Capture failed ({type(exc).__name__}). Check sources, storage and options.\n",
        )
    print(json.dumps(report))
    return int(bool(report["failed"] or not report["segments"]))


if __name__ == "__main__":
    raise SystemExit(main())
