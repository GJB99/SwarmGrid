"""Offline ingest. One pass per camera. Browsers only read immutable evidence."""

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timezone
from time import perf_counter

from .analytics import analyze, fuse
from .store import DEMO, ROOT

PIPELINE = "2.0.0-3"
DEFAULT_ZONE = [[0.15, 0.32], [0.85, 0.32], [0.95, 0.9], [0.05, 0.9]]
SAMPLE_HZ = 10


def model_path():
    directory = ROOT / "models" / "warehouse"
    preferred = directory / "candidate.pt"
    return Path(
        os.getenv(
            "SWARMGRID_MODEL",
            preferred if preferred.is_file() else directory / "best.pt",
        )
    ).resolve()


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def label(s):
    if (
        not isinstance(s, str)
        or not s.strip()
        or len(s) > 80
        or any(ord(c) < 32 for c in s)
    ):
        raise ValueError("Use a label of 1 to 80 characters.")
    return s.strip()


def iso(s):
    dt = datetime.fromisoformat(s)
    if dt.utcoffset() is None:
        raise ValueError("Include an offset with the recording start time.")
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def identity(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:24]


def regions(config):
    if not isinstance(config, dict) or set(config) - {
        "zone",
        "exclusions",
        "calibration",
        "window",
        "min_travel",
    }:
        raise ValueError("Unknown camera configuration.")
    params = {"zone": DEFAULT_ZONE, "exclusions": [], **config}
    analyze([], fps=SAMPLE_HZ, **params)
    return params


def save(store, summary, inputs, references=None, files=None):
    views = {}
    for camera, frames in inputs.items():
        cfg = summary["cameras"][camera]
        result = analyze(frames, fps=SAMPLE_HZ, **cfg["region"])
        if result.get("calibration"):
            cfg["calibration"] = result["calibration"]
        views[camera] = result
    combined = fuse(views)
    summary.update(
        passes=len(combined["passes"]),
        candidates=len(combined["events"]),
        hz=SAMPLE_HZ,
        pipeline=PIPELINE,
    )
    evidence = {"views": views, "passes": combined["passes"], "inputs": inputs}
    if references is not None:
        evidence["references"] = references
    return store.put(summary, evidence, combined["events"], files)


def seed(store):
    """Replay labeled synthetic examples through the same analytics as detections."""
    index = DEMO / "samples.json"
    if not index.exists():
        return
    bundle = DEMO / "predictions.json.gz"
    if not bundle.is_file():
        return
    predictions = json.loads(gzip.decompress(bundle.read_bytes()))
    if predictions["hz"] != SAMPLE_HZ:
        raise ValueError("Recorded sample frequency does not match the pipeline.")
    version = digest(bundle)
    for entry in reversed(json.loads(index.read_text())):
        key = identity([PIPELINE, entry, version])
        if store.has(key):
            continue
        inputs, cameras, references = {}, {}, {}
        for name, view in entry["cameras"].items():
            path = DEMO / view["file"]
            if not path.is_file() or digest(path) != view["sha256"]:
                break
            references[name] = json.loads(
                gzip.decompress(path.with_suffix(".json.gz").read_bytes())
            )
            recording = predictions["clips"][view["sha256"]]
            inputs[name] = recording["frames"]
            cameras[name] = dict(
                file=path.name,
                bytes=path.stat().st_size,
                sha256=view["sha256"],
                region=regions({"zone": view["zone"]}),
                **recording["stats"],
            )
        else:
            summary = dict(
                id=key,
                source="synthetic",
                site="Demo warehouse",
                zone=entry["name"],
                run=entry["run"],
                started=None,
                duration=10.0,
                cameras=cameras,
                model=predictions["model"],
                model_hash=predictions["model_hash"],
                coverage=1.0,
                missing_cameras=[],
            )
            save(store, summary, inputs, references)


def encode(source, dest):
    """Make the review file the single, constant-rate clock used by both model and viewer."""
    import imageio_ffmpeg

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-map_metadata",
        "-1",
        "-vf",
        "fps=30,scale=w='min(1280,iw)':h=-2:force_divisible_by=2:force_original_aspect_ratio=decrease,setsar=1",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "veryfast",
        "-g",
        "30",
        "-movflags",
        "+faststart",
        "-y",
        str(dest),
    ]
    result = subprocess.run(command, capture_output=True, timeout=1200)
    if result.returncode or not dest.exists() or dest.stat().st_size < 512:
        raise ValueError("This file could not be decoded into a reviewable video.")


class Detector:
    def __init__(self, path, home):
        (home / "detector").mkdir(parents=True, exist_ok=True)
        os.environ.update(
            YOLO_AUTOINSTALL="false",
            YOLO_OFFLINE="true",
            YOLO_VERBOSE="false",
            YOLO_CONFIG_DIR=str(home / "detector"),
        )
        import torch
        from ultralytics import YOLO

        self.net = YOLO(str(path), task="detect")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.labels = {i: name.lower() for i, name in self.net.names.items()}
        if not {"person", "forklift"}.issubset(self.labels.values()):
            raise ValueError(
                "The local detector must include person and forklift classes."
            )

    def __call__(self, image):
        output = self.net.predict(
            image,
            device=self.device,
            imgsz=640,
            conf=0.1,
            half=self.device == 0,
            verbose=False,
            max_det=100,
        )[0]
        boxes = output.boxes
        detections = []
        for rect, score, cls in zip(
            boxes.xyxyn.cpu().tolist(), boxes.conf.tolist(), boxes.cls.tolist()
        ):
            kind = self.labels[int(cls)]
            box = [round(max(0.0, min(1.0, c)), 6) for c in rect]
            if kind in ("person", "forklift") and box[2] > box[0] and box[3] > box[1]:
                detections.append({"kind": kind, "box": box, "score": round(score, 5)})
        return detections


def process_video(path, detector, manifest, name, progress):
    import cv2

    stream = cv2.VideoCapture(str(path))
    frames, durations, idx, missing = [], [], 0, 0
    samples = manifest["cameras"][name]["samples"] if manifest else None
    last_slot = None
    try:
        total = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        if not stream.isOpened() or abs(stream.get(cv2.CAP_PROP_FPS) - 30) > 0.01:
            raise ValueError("Could not read normalized video frames.")
        while True:
            ok, image = stream.read()
            if not ok:
                break
            if idx % (30 // SAMPLE_HZ) == 0:
                t = idx / 30
                valid = True
                if samples is not None:
                    # FFmpeg fps=30 samples at the output frame midpoint, ties go to the prior slot.
                    slot = int((idx + 0.5) * manifest["fps"] / 30 - 1e-6)
                    if slot == last_slot:
                        idx += 1
                        continue
                    last_slot = slot
                    valid = slot < len(samples) and samples[slot] is not None
                if valid:
                    start = perf_counter()
                    detections = detector(image)
                    durations.append(round((perf_counter() - start) * 1000, 2))
                else:
                    detections = []
                    missing += 1
                frames.append(dict(t=t, detections=detections, available=valid))
                if len(frames) % 10 == 1:
                    progress(idx / max(1, total))
            idx += 1
    finally:
        stream.release()
    if not durations or idx < 9 or abs(total - idx) > 1:
        raise ValueError(
            "Insufficient frames or an incomplete decode. Check the footage."
        )
    durations.sort()
    times = {
        f"p{p}": durations[math.ceil(len(durations) * p / 100) - 1] for p in (50, 95)
    }
    return frames, {
        "duration": idx / 30,
        "coverage": 1 - missing / len(frames),
        "predict_ms": times,
    }


def ingest(
    store,
    sources,
    *,
    site,
    zone,
    started,
    config=None,
    source="replay",
    manifest=None,
    weights=None,
    progress=lambda pct, msg: None,
    detector_factory=Detector,
):
    if source not in ("capture", "replay"):
        raise ValueError("Expected capture or replay.")
    site, zone, started = label(site), label(zone), iso(started)
    if not 1 <= len(sources) <= 6 or any(label(k) != k for k in sources):
        raise ValueError("Supply one to six named camera views.")
    config = config or {}
    manifest = manifest or None
    if set(config) - set(sources) - (set(manifest["cameras"]) if manifest else set()):
        raise ValueError("Zone configuration has an unknown camera.")
    params = {k: regions(config.get(k, {})) for k in sources}
    missing_cameras = (
        sorted(set(manifest["cameras"]) - set(sources)) if manifest else []
    )
    weights = Path(weights or model_path())
    if not weights.is_file():
        raise ValueError(
            "A local person and forklift detector is required. Check SWARMGRID_MODEL."
        )
    progress(1, "Checking footage")
    hashes = {k: digest(v) for k, v in sources.items()}
    if len(set(hashes.values())) != len(sources):
        raise ValueError("Use a different synchronized recording for each camera.")
    fingerprint = digest(weights)
    observation = identity([source, site, zone, started, sorted(hashes.values())])
    key = identity(
        [
            PIPELINE,
            source,
            site,
            zone,
            started,
            hashes,
            fingerprint,
            params,
            manifest,
            SAMPLE_HZ,
        ]
    )
    if store.has(key):
        summary = store.summary(key)
        for camera, view in summary["cameras"].items():
            saved = store.media_path(summary, camera)
            if (
                saved.is_file()
                and saved.stat().st_size == view["bytes"]
                and digest(saved) == view["sha256"]
            ):
                continue
            progress(20, "Recovering archived footage")
            with tempfile.TemporaryDirectory(dir=store.home) as temp:
                restored = Path(temp) / "restored.mp4"
                encode(sources[camera], restored)
                if digest(restored) != view["sha256"]:
                    raise ValueError(
                        "The re-encoded footage differs from the original review. Restore the original file or encoder version."
                    )
                store.restore({saved.name: restored})
        return key
    progress(3, "Loading local detector")
    detector = detector_factory(weights, store.home)
    cameras, inputs = {}, {}
    with tempfile.TemporaryDirectory(dir=store.home) as temp:
        for i, (name, path) in enumerate(sources.items()):

            def step(fraction):
                progress(
                    round(5 + 90 * (i + fraction) / len(sources)), "Analyzing " + name
                )

            step(0)
            normalized = Path(temp) / f"{i}.mp4"
            encode(path, normalized)
            frames, stats = process_video(normalized, detector, manifest, name, step)
            media_hash = digest(normalized)
            filename = media_hash + ".mp4"
            cameras[name] = dict(
                file=filename,
                bytes=normalized.stat().st_size,
                sha256=media_hash,
                original=hashes[name],
                region=params[name],
                **stats,
            )
            inputs[name] = frames
        durations = [c["duration"] for c in cameras.values()]
        if max(durations) - min(durations) > 0.5:
            raise ValueError(
                "Align recordings to the same start and length within half a second."
            )
        progress(96, "Matching tracks across views")
        coverage = sum(c["coverage"] for c in cameras.values()) / (
            len(cameras) + len(missing_cameras)
        )
        summary = dict(
            id=key,
            observation=observation,
            source=source,
            site=site,
            zone=zone,
            started=started,
            duration=max(durations),
            cameras=cameras,
            coverage=coverage,
            missing_cameras=missing_cameras,
            model=weights.name,
            model_hash=fingerprint,
        )
        files = {}
        for i, view in enumerate(cameras.values()):
            destination = store.media / view["file"]
            if not destination.exists() or digest(destination) != view["sha256"]:
                files[view["file"]] = Path(temp) / f"{i}.mp4"
        return save(store, summary, inputs, files=files)
