"""Locate selected members in NVIDIA WebDataset TARs using only small range reads."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tarfile
import time

import requests


ROOT = Path(__file__).resolve().parent
SERIES = "nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes"
REV = "d5b88d3abcf659f304a107f4336b71b4e2159133"
BASE = f"https://huggingface.co/datasets/{SERIES}/resolve/{REV}/artifacts/forklift_human_nearmiss"
CACHE = ROOT / "cache"


def download(session, url, start, size):
    if size <= 0 or size > 32 * 1024 * 1024:
        raise ValueError(f"Refusing invalid or oversized member of {size} bytes.")
    end = start + size - 1
    for i in range(3):
        try:
            with session.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(15, 75),
                stream=True,
            ) as response:
                expected = f"bytes {start}-{end}/"
                if response.status_code != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(expected):
                    raise IOError(
                        f"Missing required range {expected} (HTTP {response.status_code})."
                    )
                data = response.raw.read(size)
                if len(data) != size:
                    raise IOError("Incomplete range.")
                return data
        except (OSError, requests.RequestException) as error:
            if i == 2:
                raise
            print("Retry", type(error).__name__, flush=True)
            time.sleep(2**i)


def fetch_clip(shard, camera="ceiling_00"):
    url = f"{BASE}/nearmiss-artifacts-{shard:05d}.tar"
    stem = f"{shard:05d}-{camera}"
    meta = CACHE / (stem + ".json")
    if meta.exists():
        return json.loads(meta.read_text())
    offset = 0
    members = {}
    with requests.Session() as session:
        for _ in range(55):
            header = download(session, url, offset, 4096)
            with tarfile.open(mode="r:", fileobj=io.BytesIO(header)) as archive:
                item = archive.next()
            if item is None:
                break
            start = offset + item.offset_data
            offset = start + ((item.size + 511) // 512) * 512
            run, view, kind = item.name.split(".", 2)
            print(shard, view, kind, item.size, flush=True)
            if camera != view or kind not in ("object_detection.jsonl", "rgb.mp4"):
                continue
            data = download(session, url, start, item.size)
            path = CACHE / (stem + Path(kind).suffix)
            path.write_bytes(data)
            members[path.name] = {
                "start": start,
                "bytes": item.size,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            if len(members) == 2:
                record = {"run": run, "camera": view, "source": url, "members": members}
                meta.write_text(json.dumps(record, indent=2))
                print(stem, "ready", run, flush=True)
                return record
    raise LookupError(f"No complete clip in shard {shard}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, required=True, nargs="+")
    parser.add_argument("--camera", default="ceiling_00")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(fetch_clip, shard, args.camera) for shard in args.shards]
        for task in tasks:
            task.result()
