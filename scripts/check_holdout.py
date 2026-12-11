"""Frozen independent GPU replay. Run python -m scripts.check_holdout [--fetch]."""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from scripts.evaluate import _check_seeds, _score, _summary, _view
from swarmgrid.analytics import fuse
from swarmgrid.pipeline import (
    DEFAULT_ZONE,
    PIPELINE,
    ROOT,
    SAMPLE_HZ,
    Detector,
    digest,
    encode,
    process_video,
)
from training.discover import CACHE, download
from training.train import labels

SOURCES = ROOT / "docs" / "holdout-sources.json"
WEIGHTS = ROOT / "models" / "warehouse" / "candidate.pt"


def verify(spec):
    if (spec["pipeline"], spec["zone"], spec["hz"]) != (
        PIPELINE,
        DEFAULT_ZONE,
        SAMPLE_HZ,
    ):
        raise ValueError(
            "This check requires the original pipeline, default polygon and sampling rate"
        )
    if digest(WEIGHTS) != spec["model_sha256"]:
        raise ValueError("Use the frozen candidate checkpoint")
    development = [{"run": seed} for seed in spec["prior_demo_seeds"]]
    for name in ("sources.json", "candidate_sources.json"):
        development.extend(json.loads((ROOT / "training" / name).read_text())["clips"])
    runs = {clip["run"]: clip for clip in spec["clips"]}
    _check_seeds(runs.values(), development)
    expected = {"near_miss": {"ceiling_00", "ceiling_01"}, "control": {"cam_00"}}
    for group, cameras in expected.items():
        clips = [clip for clip in spec["clips"] if clip["group"] == group]
        ids = {clip["run"] for clip in clips}
        observed = {(clip["run"], clip["camera"]) for clip in clips}
        if (
            len(ids) != 3
            or len(observed) != len(clips)
            or observed != {(run, cam) for run in ids for cam in cameras}
        ):
            raise ValueError(
                f"Expected all frozen camera views of three {group} scenes"
            )
    if len(runs) != 6 or len(spec["clips"]) != 9:
        raise ValueError("Expected six distinct scenes and nine clips")


def inputs(clip, fetch):
    paths = {}
    for name, item in clip["members"].items():
        if Path(name).name != name:
            raise ValueError("Expected a cache filename")
        path = CACHE / name
        if not path.exists() and fetch:
            import requests

            with requests.Session() as session:
                data = download(session, clip["source"], item["start"], item["bytes"])
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Download did not match pinned hash for {name}")
            path.write_bytes(data)
        if not path.is_file() or digest(path) != item["sha256"]:
            raise ValueError(
                f"Missing or damaged {name}. Use --fetch for missing inputs."
            )
        paths[path.suffix] = path
    return paths[".mp4"], paths[".jsonl"]


def annotations(path, group):
    rows = path.read_text(encoding="utf-8").splitlines()
    frames = []
    for index, line in enumerate(rows):
        agents = json.loads(line)
        if group == "control" and any(
            "forklift" in key.lower() for key in agents["agents"]
        ):
            raise ValueError("Control has a labeled forklift")
        if index % (30 // SAMPLE_HZ) != 0:
            continue
        detections = []
        for c, x, y, w, h in labels(agents, 1920, 1080):
            box = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
            detections.append(
                dict(
                    kind=("person", "forklift")[c],
                    score=1.0,
                    box=[round(v, 6) for v in box],
                )
            )
        frames.append(dict(t=index / 30, detections=detections))
    return frames, len(rows)


def evaluate(fetch=False):
    spec = json.loads(SOURCES.read_text(encoding="utf-8"))
    verify(spec)
    CACHE.mkdir(parents=True, exist_ok=True)
    detector = Detector(WEIGHTS, CACHE / "frozen")
    if detector.device != 0:
        raise RuntimeError("The frozen run needs a CUDA GPU")
    import torch
    import ultralytics

    scenes = {}
    recordings = defaultdict(dict)
    for clip in spec["clips"]:
        key = clip["group"], clip["run"]
        recordings[key][clip["camera"]] = clip
    aggregates = defaultdict(list)
    for (group, run), cameras in recordings.items():
        views, stats = {}, {}
        for name, clip in cameras.items():
            print(run, name, flush=True)
            video, boxes = inputs(clip, fetch)
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                normalized = Path(tmp) / "input.mp4"
                encode(video, normalized)
                predictions, info = process_video(
                    normalized, detector, None, name, lambda _: None
                )
            truth, count = annotations(boxes, group)
            if abs(info["duration"] - count / 30) > 0.001:
                raise ValueError(f"Frame count mismatch for {video.name}")
            views[name] = _view(truth, predictions, DEFAULT_ZONE, SAMPLE_HZ)
            stats[name] = dict(
                frames=count,
                sampled=len(truth),
                coverage=info["coverage"],
                forklift_detections=sum(
                    any(
                        d["kind"] == "forklift" and d["score"] >= 0.35
                        for d in f["detections"]
                    )
                    for f in predictions
                ),
                person_labels=sum(
                    any(d["kind"] == "person" for d in f["detections"]) for f in truth
                ),
            )
        reference = fuse({k: v["reference"] for k, v in views.items()})
        scores = {}
        subsets = {name: [name] for name in views}
        subsets["combined"] = list(views)
        for title, subset in subsets.items():
            for method in ("presence", "tracked"):
                score = _score(
                    views,
                    subset,
                    method == "tracked",
                    reference,
                    SAMPLE_HZ,
                    spec["temporal_iou"],
                )
                scores[title + "/" + method] = score
                if title == "combined":
                    aggregates[group + "/" + method].append(score)
        observed = fuse({k: v["tracked"] for k, v in views.items()})
        scenes[run] = dict(
            group=group,
            cameras=stats,
            scores=scores,
            intervals={
                tag: {
                    kind: [[p["start"], p["end"]] for p in obj[kind]]
                    for kind in ("passes", "events")
                }
                for tag, obj in (("reference", reference), ("tracked", observed))
            },
        )
        print(group, scores["combined/tracked"], flush=True)
    return dict(
        pipeline=PIPELINE,
        model_sha256=digest(WEIGHTS),
        zone=DEFAULT_ZONE,
        hz=SAMPLE_HZ,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        temporal_iou=spec["temporal_iou"],
        totals={k: _summary(v) for k, v in aggregates.items()},
        scenes=scenes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Download only missing pinned ranges"
    )
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    report = evaluate(args.fetch)
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report["totals"], indent=2))
