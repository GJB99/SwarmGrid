"""Compare two saved detectors on held-out footage after validation-only selection."""

from collections import Counter
from itertools import groupby
from pathlib import Path
import argparse
import hashlib
import json
import os
import time

if __package__:
    from .evaluate import HOLDOUT, intersection_over_union
    from .train import CACHE, CLASSES, DEST, MANIFEST, ROOT, labels, verify
else:
    from evaluate import HOLDOUT, intersection_over_union
    from train import CACHE, CLASSES, DEST, MANIFEST, ROOT, labels, verify


def summarize(sequence):
    scored = [value for value in sequence if value is not None]
    runs = [len(list(group)) for hit, group in groupby(sequence) if hit is False]
    return dict(
        labels=len(scored),
        matches=sum(scored),
        missed_segments=len(runs),
        longest_miss_samples=max(runs, default=0),
        timeline="".join({True: "H", False: "M", None: "-"}[x] for x in sequence),
    )


def run(folder):
    (ROOT / ".ultralytics").mkdir(exist_ok=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(ROOT / ".ultralytics"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        NO_ALBUMENTATIONS_UPDATE="1",
    )
    heldout = json.loads(HOLDOUT.read_text())
    for manifest in [MANIFEST, ROOT / "candidate_sources.json"]:
        for clip in json.loads(manifest.read_text())["clips"]:
            if clip["run"].split("_seed_")[-1] == heldout["run"].split("_seed_")[-1]:
                raise ValueError("Unexpected overlap between development and test data")
    for name, member in heldout["ranges"].items():
        verify(folder / name, member["sha256"])
    reference = json.loads((ROOT / "metrics.json").read_text())
    selected = json.loads((ROOT / "candidate_selection.json").read_text())
    if (CACHE / "candidate_selection.json").is_file():
        rerun = json.loads((CACHE / "candidate_selection.json").read_text())
        if (
            hashlib.sha256((DEST / "candidate.pt").read_bytes()).hexdigest()
            == rerun["sha256"]
        ):
            selected = rerun
    verify(DEST / "best.pt", reference["sha256"])
    verify(DEST / "candidate.pt", selected["sha256"])

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    report = dict(
        selection=selected,
        legend={"H": "Hit", "M": "Miss", "-": "No valid reference box"},
        run=heldout["run"],
        stride=5,
        confidence=0.25,
        minimum_iou=0.5,
        imgsz=640,
        fp16=True,
        gpu=torch.cuda.get_device_name(0),
        models={},
    )
    for name in ("best", "candidate"):
        weights = DEST / (name + ".pt")
        model = YOLO(str(weights))
        if model.names != dict(enumerate(CLASSES)):
            raise ValueError("Class names mismatch")
        timings = []
        views = {}
        for filename in sorted(heldout["ranges"]):
            if not filename.endswith(".mp4"):
                continue
            movie = folder / filename
            capture = cv2.VideoCapture(str(movie))
            rows = movie.with_suffix(".jsonl").read_text().splitlines()
            counts = Counter()
            series = {kind: [] for kind in CLASSES}
            try:
                if len(rows) != 300 or capture.get(cv2.CAP_PROP_FPS) != 30:
                    raise ValueError(filename)
                for i, line in enumerate(rows):
                    if not capture.grab():
                        raise ValueError(f"Frame {i} missing")
                    if i % 5:
                        continue
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"Decode error at frame {i}")
                    h, w = frame.shape[:2]
                    targets = {}
                    for cls, x, y, dx, dy in labels(json.loads(line), w, h):
                        if cls in targets:
                            raise ValueError("Expected single instance per class")
                        targets[cls] = [
                            (x - dx / 2) * w,
                            (y - dy / 2) * h,
                            (x + dx / 2) * w,
                            (y + dy / 2) * h,
                        ]
                    for _ in range(11 if not timings else 1):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        pred = (
                            model.predict(
                                frame,
                                imgsz=640,
                                conf=0.25,
                                rect=True,
                                half=True,
                                device=0,
                                verbose=False,
                            )[0]
                            .boxes.data.cpu()
                            .tolist()
                        )
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter() - start) * 1000
                    timings.append(elapsed)
                    for cls, kind in enumerate(CLASSES):
                        boxes = [b for b in pred if int(b[-1]) == cls]
                        counts[kind] += len(boxes)
                        match = None
                        if cls in targets:
                            match = any(
                                intersection_over_union(targets[cls], b) >= 0.5
                                for b in boxes
                            )
                        series[kind].append(match)
                if capture.grab():
                    raise ValueError("Unexpected extra frames")
            finally:
                capture.release()
            views[movie.stem] = {
                kind: dict(**summarize(seq), boxes=counts[kind])
                for kind, seq in series.items()
            }
            print(name, movie.stem, views[movie.stem], flush=True)
        total = {}
        for kind in CLASSES:
            stats = {
                key: sum(view[kind][key] for view in views.values())
                for key in ("boxes", "matches", "labels", "missed_segments")
            }
            stats["recall"] = round(stats["matches"] / stats["labels"], 4)
            stats["precision"] = (
                round(stats["matches"] / stats["boxes"], 4) if stats["boxes"] else None
            )
            total[kind] = stats
        print(name, total, flush=True)
        report["models"][name] = dict(
            sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
            views=views,
            total=total,
            prediction_ms={
                f"p{p}": round(float(np.percentile(timings, p)), 2) for p in (50, 95)
            },
        )
    CACHE.mkdir(exist_ok=True)
    (CACHE / "candidate_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CACHE / "holdout")
    run(parser.parse_args().data)
