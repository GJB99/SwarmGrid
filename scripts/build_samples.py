"""Prepare the small offline demo from NVIDIA clips and simulator annotations.

Use python -m scripts.build_samples from the checkout root. Source clips are
range-fetched by training/discover.py. Pass --first-lab to reuse the original
local review's four synchronized views instead of fetching them again.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg

from training.discover import CACHE, fetch_clip

OUT = Path(__file__).resolve().parents[1] / "demo"
SAMPLES = [
    (1, "Loading bay", [[0.27, 0.45, 0.60, 0.68], [0.40, 0.42, 0.76, 0.68]]),
    (
        0,
        "Aisle junction",
        [
            [0.42, 0.45, 0.72, 0.73],
            [0.24, 0.32, 0.55, 0.70],
            [0.35, 0.40, 0.60, 0.58],
            [0.25, 0.43, 0.80, 0.89],
        ],
    ),
    (2, "East crossing", [[0.4, 0.4, 0.67, 0.59], [0.22, 0.45, 0.51, 0.67]]),
    (12, "Storage lane", [[0.35, 0.42, 0.57, 0.68], [0.35, 0.45, 0.65, 1]]),
    (13, "Dispatch aisle", [[0.38, 0.41, 0.60, 0.58], [0.31, 0.4, 0.53, 0.65]]),
]
CAMS = ["ceiling_00", "ceiling_01", "eye_00", "eye_01"]


def boxes(agents):
    for a in agents.values():
        rect = a["annotators"].get("bounding_box_2d_tight_fast")
        if not rect:
            continue
        box = [
            rect["x_min"] / 1920,
            rect["y_min"] / 1080,
            rect["x_max"] / 1920,
            rect["y_max"] / 1080,
        ]
        if 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1:
            kind = {"character": "person", "robot": "forklift"}[a["label"]["class"]]
            yield {"kind": kind, "box": [round(x, 6) for x in box], "score": 1.0}


def main(lab):
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    index = []
    for shard, label, rects in SAMPLES:
        cameras = {}
        for i, (x, y, r, b) in enumerate(rects):
            view = CAMS[i]
            if lab and not shard:
                origin = json.loads((lab / "sources.json").read_text())
                src = lab / view
                sha = {
                    ext: origin["ranges"][view + ext]["sha256"]
                    for ext in (".mp4", ".jsonl")
                }
            else:
                origin = fetch_clip(shard, view)
                src = CACHE / f"{shard:05d}-{view}"
                sha = {
                    ext: origin["members"][src.name + ext]["sha256"]
                    for ext in (".mp4", ".jsonl")
                }
            for ext, digest in sha.items():
                if (
                    hashlib.sha256(src.with_suffix(ext).read_bytes()).hexdigest()
                    != digest
                ):
                    raise ValueError(f"Incorrect source checksum for {src}{ext}")
            stem = f"run-{shard:02}-{view}"
            dest = OUT / (stem + ".mp4")
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(src.with_suffix(".mp4")),
                    "-an",
                    "-vf",
                    "scale=960:540",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "3",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "22",
                    "-g",
                    "30",
                    "-movflags",
                    "+faststart",
                    str(dest),
                ],
                check=True,
            )
            lines = src.with_suffix(".jsonl").read_text().splitlines()
            assert len(lines) == 300
            frames = [
                {"t": j / 30, "detections": list(boxes(json.loads(lines[j])["agents"]))}
                for j in range(0, 300, 3)
            ]
            (OUT / (stem + ".json.gz")).write_bytes(
                gzip.compress(json.dumps(frames).encode(), mtime=0)
            )
            cameras[["Ceiling A", "Ceiling B", "Eye level A", "Eye level B"][i]] = {
                "file": dest.name,
                "zone": [[x, y], [r, y], [r, b], [x, b]],
                "original_hashes": sha,
                "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            }
        index.append(
            {
                "name": label,
                "run": origin["run"],
                "shard": shard,
                "source": origin["source"],
                "cameras": cameras,
            }
        )
        print(label, flush=True)
    (OUT / "samples.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-lab", type=Path)
    main(ap.parse_args().first_lab)
