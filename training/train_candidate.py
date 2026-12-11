"""One independent run using new cameras of the same training scenes."""

import argparse
import csv
import hashlib
import json
import os
import shutil

from train import (
    BASE_SHA,
    CACHE,
    CLASSES,
    DEST,
    MANIFEST,
    MODEL_URL,
    ROOT,
    check_splits,
    labels,
    verify,
)

EXTRAS = ROOT / "candidate_sources.json"


def prepare_candidate(fetch):
    import cv2

    original = json.loads(MANIFEST.read_text())["clips"]
    extras = json.loads(EXTRAS.read_text())["clips"]
    check_splits(original)
    allowed = {
        item["run"]: item["source"] for item in original if item["split"] == "train"
    }
    if len(extras) != 10 or any(
        item["split"] != "train" or allowed.get(item["run"]) != item["source"]
        for item in extras
    ):
        raise ValueError(
            "Only extra camera views of existing training runs are allowed."
        )
    clips = original + extras
    if len({(item["run"], item["camera"]) for item in clips}) != len(clips):
        raise ValueError("Duplicate view")
    CACHE.mkdir(exist_ok=True)
    base = CACHE / "yolo26n.pt"
    if fetch:
        import requests
        from discover import download

        with requests.Session() as session:
            if not base.exists():
                with session.get(MODEL_URL, stream=True, timeout=60) as response:
                    response.raise_for_status()
                    base.write_bytes(response.raw.read(6_000_000))
            for item in clips:
                for name, info in item["members"].items():
                    path = CACHE / name
                    if not path.exists():
                        path.write_bytes(
                            download(
                                session, item["source"], info["start"], info["bytes"]
                            )
                        )
    verify(base, BASE_SHA)
    key = hashlib.sha256(MANIFEST.read_bytes() + EXTRAS.read_bytes()).hexdigest()[:12]
    dataset = CACHE / f"candidate-{key}"
    cv2.setNumThreads(1)
    for item in clips:
        split = item["split"]
        for part in ("images", "labels"):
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
                raise ValueError(movie.name)
            for i, line in enumerate(rows):
                if not cap.grab():
                    raise ValueError(f"Short movie at {i}")
                if i % 12:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Bad frame {i}")
                targets = labels(json.loads(line), frame.shape[1], frame.shape[0])
                stem = f"{movie.stem}-{i:04d}"
                text = "".join(" ".join(map(str, row)) + "\n" for row in targets)
                (dataset / "labels" / split / (stem + ".txt")).write_text(text)
                if item in extras:
                    frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(
                    str(dataset / "images" / split / (stem + ".jpg")), frame
                ):
                    raise IOError("JPEG write failed")
            if cap.grab():
                raise ValueError("Extra frames")
        finally:
            cap.release()
        print("Prepared", movie.name, split, flush=True)
    cfg = dataset / "warehouse.yaml"
    cfg.write_text(
        f"path: {dataset.as_posix()}\ntrain: images/train\nval: images/val\nnames: {CLASSES}\n"
    )
    return cfg


def run(fetch):
    cfg = prepare_candidate(fetch)
    (ROOT / ".ultralytics").mkdir(exist_ok=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(ROOT / ".ultralytics"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        WANDB_MODE="disabled",
        NO_ALBUMENTATIONS_UPDATE="1",
    )
    os.chdir(CACHE)
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model = YOLO(str(CACHE / "yolo26n.pt"))
    model.train(
        data=str(cfg),
        epochs=17,
        batch=24,
        imgsz=640,
        workers=0,
        device=0,
        seed=17,
        freeze=10,
        optimizer="AdamW",
        lr0=0.001,
        warmup_bias_lr=0.001,
        warmup_epochs=1,
        nbs=24,
        amp=True,
        mosaic=0.5,
        close_mosaic=4,
        scale=0.5,
        translate=0.16,
        cache="ram",
        plots=False,
        patience=8,
        project=str(ROOT / "runs"),
        name="candidate",
        save=True,
        verbose=False,
    )
    best = model.trainer.best
    if YOLO(str(best)).names != dict(enumerate(CLASSES)):
        raise ValueError("Unexpected class names")
    DEST.mkdir(parents=True, exist_ok=True)
    export = DEST / "candidate.pt"
    shutil.copyfile(best, export.with_suffix(".tmp"))
    export.with_suffix(".tmp").replace(export)
    results = CACHE / "candidate_epochs.csv"
    shutil.copyfile(best.parents[1] / "results.csv", results)

    def metric(path):
        with path.open() as file:
            return max(
                float(row["metrics/mAP50-95(B)"]) for row in csv.DictReader(file)
            )

    old_score = metric(ROOT / "epochs.csv")
    new_score = metric(results)
    report = dict(
        criterion="Peak validation mAP50-95 on the unchanged 50-frame split",
        original=old_score,
        candidate=new_score,
        choice="candidate" if new_score > old_score else "original",
        sha256=hashlib.sha256(export.read_bytes()).hexdigest(),
    )
    (CACHE / "candidate_selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing pinned source ranges"
    )
    run(parser.parse_args().fetch)
