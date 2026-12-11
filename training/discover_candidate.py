"""Reconstruct candidate_sources.json from extra cameras of development runs."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import io
import json
import tarfile

import requests

from discover import CACHE, ROOT, download


def pull(item):
    first = item["camera"]
    source = item["source"]
    primary = next(k for k in item["members"] if k.endswith(".mp4"))
    stem = primary.split("-")[0]
    n = int(stem)
    views = ["eye_01"]
    if n in {4, 5, 6}:
        views.append("ceiling_01")
    known = item["members"][primary]
    offset = known["start"] + ((known["bytes"] + 511) // 512) * 512
    saved = CACHE / (stem + "-extra.json")
    if saved.exists():
        return json.loads(saved.read_text())
    results = {v: {} for v in views}
    print(stem, first, views, flush=True)
    with requests.Session() as session:
        get = partial(download, session, source)
        for _ in range(57):
            header = get(offset, 4096)
            with tarfile.open(mode="r:", fileobj=io.BytesIO(header)) as archive:
                member = archive.next()
            if member is None:
                break
            start = offset + member.offset_data
            offset = start + ((member.size + 511) // 512) * 512
            run, view, kind = member.name.split(".", 2)
            if run != item["run"]:
                raise ValueError("Expected another angle of the same training run")
            if kind == "camera_params.jsonl":
                print(stem, view, flush=True)
            if view not in views or kind not in {"object_detection.jsonl", "rgb.mp4"}:
                continue
            path = CACHE / (stem + "-" + view + "." + kind.split(".")[-1])
            if not path.exists():
                path.write_bytes(get(start, member.size))
            if path.stat().st_size != member.size:
                raise IOError(path)
            results[view][path.name] = dict(
                start=start,
                bytes=member.size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            if all(len(group) == 2 for group in results.values()):
                break
    complete = [
        dict(
            source=source, run=item["run"], camera=angle, split="train", members=members
        )
        for angle, members in results.items()
        if len(members) == 2
    ]
    saved.write_text(json.dumps(complete))
    return complete


if __name__ == "__main__":
    original = json.loads((ROOT / "sources.json").read_text())["clips"]
    # The eye_01 stream of shard 3 has only 275 labels for 300 frames.
    valid = [
        item
        for item in original
        if item["split"] == "train" and not item["source"].endswith("-00003.tar")
    ]
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(pull, valid))
    extras = [item for records in results for item in records]
    if len(extras) != 10:
        raise ValueError("Expected ten complete extra camera views")
    (ROOT / "candidate_sources.json").write_text(
        json.dumps(dict(clips=extras), indent=2) + "\n"
    )
