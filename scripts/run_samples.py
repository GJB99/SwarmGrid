"""Run both classes on the bundled clips. Never use annotations for predictions."""

import gzip
import json

from swarmgrid.analytics import analyze, fuse
from swarmgrid.pipeline import (
    DEMO,
    SAMPLE_HZ,
    Detector,
    digest,
    model_path,
    process_video,
)
from swarmgrid.store import home_dir, pack


def main():
    weights = model_path()
    detector = Detector(weights, home_dir())
    bundle = dict(
        model="YOLO26n · warehouse", model_hash=digest(weights), hz=SAMPLE_HZ, clips={}
    )
    for sample in json.loads((DEMO / "samples.json").read_text()):
        results = {}
        for name, view in sample["cameras"].items():
            path = DEMO / view["file"]
            assert digest(path) == view["sha256"]
            frames, stats = process_video(path, detector, None, name, print)
            bundle["clips"][view["sha256"]] = {"frames": frames, "stats": stats}
            results[name] = analyze(frames, view["zone"], fps=SAMPLE_HZ)
        fused = fuse(results)
        print(
            sample["name"],
            "passes",
            len(fused["passes"]),
            "events",
            [(e["peak"], list(e["views"])) for e in fused["events"]],
            flush=True,
        )
    (DEMO / "predictions.json.gz").write_bytes(
        gzip.compress(pack(bundle).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
