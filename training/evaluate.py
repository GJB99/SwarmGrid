"""Score the exported model on an untouched NVIDIA simulation with four views."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

if __package__:
    from .train import CACHE, CLASSES, DEST, MANIFEST, ROOT, labels, verify
else:
    from train import CACHE, CLASSES, DEST, MANIFEST, ROOT, labels, verify

HOLDOUT = ROOT / "holdout.json"


def intersection_over_union(a, b):
    def area(r):
        return (r[2] - r[0]) * (r[3] - r[1])

    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = dx * dy
    return shared / (area(a) + area(b) - shared)


def score(args):
    held = json.loads(HOLDOUT.read_text())
    seed = held["run"].split("_seed_")[-1]
    for item in json.loads(MANIFEST.read_text())["clips"]:
        if item["run"].split("_seed_")[-1] == seed:
            raise ValueError("Held-out run found in development data.")
    if args.fetch:
        import requests

        if __package__:
            from .discover import download
        else:
            from discover import download

        args.data.mkdir(exist_ok=True, parents=True)
        with requests.Session() as session:
            for filename, info in held["ranges"].items():
                path = args.data / filename
                if not path.exists():
                    path.write_bytes(
                        download(session, held["source"], info["start"], info["bytes"])
                    )
    for filename, info in held["ranges"].items():
        verify(args.data / filename, info["sha256"])
    (ROOT / ".ultralytics").mkdir(exist_ok=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(ROOT / ".ultralytics"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
    )
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("Unexpected class names.")
    out = dict(
        run=held["run"],
        sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        cv2=cv2.__version__,
        gpu=torch.cuda.get_device_name(0),
        stride=args.stride,
        fp16=True,
        confidence=0.25,
        minimum_iou=0.5,
        imgsz=640,
        views={},
    )
    latency = []
    for filename in sorted(held["ranges"]):
        if not filename.endswith(".mp4"):
            continue
        movie = args.data / filename
        rows = movie.with_suffix(".jsonl").read_text().splitlines()
        cap = cv2.VideoCapture(str(movie))
        counts = {kind: dict(labels=0, boxes=0, matches=0) for kind in CLASSES}
        try:
            if not cap.isOpened() or len(rows) != 300:
                raise ValueError("Missing expected input.")
            for i, row in enumerate(rows):
                if not cap.grab():
                    raise ValueError(f"Short decode in {movie} at {i}")
                if i % args.stride:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Decode failed.")
                height, width = frame.shape[:2]
                target = {}
                for cls, x, y, w, h in labels(json.loads(row), width, height):
                    if cls in target:
                        raise ValueError(
                            "Expected at most one actor per class in the test scene."
                        )
                    target[cls] = [
                        (x - w / 2) * width,
                        (y - h / 2) * height,
                        (x + w / 2) * width,
                        (y + h / 2) * height,
                    ]
                # One image per call, including pre/post-processing and CPU box retrieval.
                for _ in range(11 if not latency else 1):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = (
                        model.predict(
                            frame,
                            imgsz=640,
                            half=True,
                            conf=0.25,
                            rect=True,
                            verbose=False,
                            device=0,
                        )[0]
                        .boxes.data.cpu()
                        .tolist()
                    )
                    torch.cuda.synchronize()
                    elapsed = 1000 * (time.perf_counter() - start)
                latency.append(elapsed)
                for cls, kind in enumerate(CLASSES):
                    pred = [box for box in result if int(box[-1]) == cls]
                    counts[kind]["boxes"] += len(pred)
                    if cls in target:
                        counts[kind]["labels"] += 1
                        if any(
                            intersection_over_union(target[cls], box) >= 0.5
                            for box in pred
                        ):
                            counts[kind]["matches"] += 1
            if cap.grab():
                raise ValueError("Unexpected extra frames.")
        finally:
            cap.release()
        out["views"][movie.stem] = counts
        print(movie.stem, counts, flush=True)
    out["total"] = {}
    for kind in CLASSES:
        total = {
            k: sum(v[kind][k] for v in out["views"].values())
            for k in ("matches", "boxes", "labels")
        }
        total["precision"] = (
            round(total["matches"] / total["boxes"], 4) if total["boxes"] else None
        )
        total["recall"] = (
            round(total["matches"] / total["labels"], 4) if total["labels"] else None
        )
        out["total"][kind] = total
    out["prediction_ms"] = {
        f"p{p}": round(float(np.percentile(latency, p)), 2) for p in (50, 95)
    }
    out["sampled_frames"] = len(latency)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(out["total"], out["prediction_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing evaluation footage"
    )
    parser.add_argument("--data", type=Path, default=CACHE / "holdout")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "metrics.json")
    parser.add_argument("--weights", type=Path, default=DEST / "best.pt")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    score(args)
