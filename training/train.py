"""Rebuild the SwarmGrid synthetic two-class detector on one local NVIDIA GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
MANIFEST = ROOT / "sources.json"
DEST = ROOT.parent / "models" / "warehouse"
BASE_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
CLASSES = ["person", "forklift"]


def labels(frame, width, height):
    """Convert tight image-space boxes to normalized YOLO detections."""
    result = []
    for name, item in frame["agents"].items():
        kind = item["label"]["class"]
        if kind == "character":
            cls = 0
        elif kind == "robot" and "forklift" in name.lower():
            cls = 1
        else:
            continue
        box = item["annotators"].get("bounding_box_2d_tight_fast")
        if not box:
            continue
        x, y = box["x_min"], box["y_min"]
        xx, yy = box["x_max"], box["y_max"]
        if not (0 <= x < xx <= width and 0 <= y < yy <= height):
            continue
        result.append(
            (
                cls,
                (x + xx) / (2 * width),
                (y + yy) / (2 * height),
                (xx - x) / width,
                (yy - y) / height,
            )
        )
    return result


def check_splits(items):
    seeds = {}
    for item in items:
        seed = item["run"].split("_seed_")[-1]
        if item["split"] not in ("train", "val") or seed in seeds:
            raise ValueError(f"Unknown split or duplicate scene seed {seed}.")
        seeds[seed] = item["split"]
    if set(seeds.values()) != {"train", "val"}:
        raise ValueError("Need both training and validation runs.")


def verify(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {path.name}")


def prepare(items, stride):
    import cv2

    check_splits(items)
    # Each dataset revision gets its own image/label tree, so stale samples cannot leak in.
    key = hashlib.sha256(MANIFEST.read_bytes() + str(stride).encode()).hexdigest()[:12]
    dataset = CACHE / f"dataset-{key}"
    cv2.setNumThreads(1)
    for item in items:
        split = item["split"]
        for part in ["images", "labels"]:
            (dataset / part / split).mkdir(parents=True, exist_ok=True)
        for name, info in item["members"].items():
            verify(CACHE / name, info["sha256"])
        movie = CACHE / next(name for name in item["members"] if name.endswith(".mp4"))
        rows = movie.with_suffix(".jsonl").read_text(encoding="utf8").splitlines()
        cap = cv2.VideoCapture(str(movie))
        try:
            if (
                not cap.isOpened()
                or len(rows) != 300
                or cap.get(cv2.CAP_PROP_FPS) != 30
            ):
                raise ValueError(f"Unexpected recording {movie.name}")
            for i, line in enumerate(rows):
                if not cap.grab():
                    raise ValueError(f"Truncated recording at {movie.name} frame {i}")
                if i % stride:
                    continue
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Decode failed at {movie.name} frame {i}")
                name = f"{movie.stem}-{i:04d}"
                targets = labels(json.loads(line), image.shape[1], image.shape[0])
                text = "".join(" ".join(map(str, row)) + "\n" for row in targets)
                (dataset / "labels" / split / (name + ".txt")).write_text(text)
                dest = dataset / "images" / split / (name + ".jpg")
                if not cv2.imwrite(str(dest), image):
                    raise IOError(f"Image write failed {dest}")
            if cap.grab():
                raise ValueError(f"Too many video frames in {movie.name}")
        finally:
            cap.release()
        print("Prepared", movie.name, split, flush=True)
    cfg = dataset / "warehouse.yaml"
    cfg.write_text(
        f"path: {dataset.as_posix()}\ntrain: images/train\nval: images/val\nnames: {CLASSES}\n"
    )
    return cfg


def train(args):
    items = json.loads(MANIFEST.read_text())["clips"]
    check_splits(items)
    CACHE.mkdir(exist_ok=True)
    base = CACHE / "yolo26n.pt"
    if args.fetch:
        import requests

        if __package__:
            from .discover import download
        else:
            from discover import download

        with requests.Session() as session:
            if not base.exists():
                with session.get(MODEL_URL, stream=True, timeout=60) as response:
                    response.raise_for_status()
                    base.write_bytes(response.raw.read(6_000_000))
            for item in items:
                for name, info in item["members"].items():
                    path = CACHE / name
                    if not path.exists():
                        path.write_bytes(
                            download(
                                session, item["source"], info["start"], info["bytes"]
                            )
                        )
    verify(base, BASE_SHA)
    cfg = prepare(items, args.stride)
    (ROOT / ".ultralytics").mkdir(exist_ok=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(ROOT / ".ultralytics"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        WANDB_MODE="disabled",
        NO_ALBUMENTATIONS_UPDATE="1",
    )
    os.chdir(CACHE)  # The AMP self-check looks for yolo26n.pt in the working directory.
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but no GPU is available.")
    model = YOLO(str(base))
    model.train(
        data=str(cfg),
        epochs=args.epochs,
        batch=12,
        imgsz=640,
        workers=0,
        device=0,
        seed=17,
        freeze=10,
        optimizer="AdamW",
        lr0=0.001,
        warmup_bias_lr=0.001,
        warmup_epochs=1,
        nbs=12,
        amp=True,
        mosaic=0.5,
        close_mosaic=3,
        scale=0.35,
        cache="ram",
        plots=False,
        patience=8,
        project=str(ROOT / "runs"),
        name="warehouse",
        save=True,
        verbose=False,
    )
    best = model.trainer.best
    if YOLO(str(best)).names != dict(enumerate(CLASSES)):
        raise ValueError("Unexpected labels in generated weights")
    DEST.mkdir(parents=True, exist_ok=True)
    export = DEST / "best.pt"
    shutil.copyfile(best, export.with_suffix(".tmp"))
    export.with_suffix(".tmp").replace(export)
    print("Exported", export, hashlib.sha256(export.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing model or clip byte ranges"
    )
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    if args.epochs < 1 or args.stride < 1:
        parser.error("--epochs and --stride must be positive")
    train(args)
