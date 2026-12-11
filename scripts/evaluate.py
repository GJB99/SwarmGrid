"""Compare saved detector predictions with simulator-derived review intervals.

Run as python -m scripts.evaluate from the repository root. No model load or GPU.
"""

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from swarmgrid.analytics import _foot, _inside, _iou, _polygon, analyze, fuse
from swarmgrid.pipeline import DEMO, PIPELINE, SAMPLE_HZ, digest

TRAINING = Path(__file__).resolve().parents[1] / "training"
KINDS = {"person", "forklift"}


def temporal_iou(a, b, hz):
    """Compare intervals whose endpoints are both sampled observations."""
    start = max(a["start"], b["start"])
    end = min(a["end"], b["end"])
    span = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return max(0.0, end - start + 1 / hz) / (span + 1 / hz)


def match(reference, predicted, hz, threshold):
    """Maximum-cardinality one-to-one matching, preferring high-overlap edges."""
    if not 0 < threshold <= 1:
        raise ValueError("Temporal IoU must be in (0, 1]")
    options = []
    for row in predicted:
        edges = [(temporal_iou(row, ref, hz), j) for j, ref in enumerate(reference)]
        options.append(
            [(v, j) for v, j in sorted(edges, reverse=True) if v + 1e-9 >= threshold]
        )
    assigned = {}

    def augment(i, seen):
        for _, j in options[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or augment(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    for i in sorted(range(len(options)), key=lambda i: options[i], reverse=True):
        augment(i, set())
    return dict(
        reference=len(reference),
        proposed=len(predicted),
        matched=len(assigned),
        missed=len(reference) - len(assigned),
        unmatched=len(predicted) - len(assigned),
        duplicates=sum(bool(edges) for edges in options) - len(assigned),
    )


def _bursts(flags, hz):
    """Count each consecutive positive run as a single baseline candidate."""
    bursts = []
    for i, value in enumerate(flags):
        if value:
            if not i or not flags[i - 1]:
                bursts.append({"start": i / hz})
            bursts[-1]["end"] = i / hz
    return bursts


def _pair(reference, observed):
    """A single camera must correctly localize both classes in this sample."""
    labels = reference["detections"]
    if not KINDS.issubset({d["kind"] for d in labels}):
        return None
    return KINDS.issubset(
        {
            d["kind"]
            for d in observed
            for label in labels
            if label["kind"] == d["kind"] and _iou(label["box"], d["box"]) >= 0.5
        }
    )


def _coverage(samples, hz):
    """None means no valid pair label in any view, which breaks a miss streak."""
    longest = gap = 0
    for value in samples:
        gap = gap + 1 if value is False else 0
        longest = max(gap, longest)
    return {
        "pair_hits": samples.count(True),
        "pair_ticks": len(samples) - samples.count(None),
        "longest_gap_s": longest / hz,
    }


def _view(labels, predictions, zone, hz):
    if not labels or len(labels) != len(predictions):
        raise ValueError("Every reference tick needs one prediction frame")
    tracked = analyze(predictions, zone, fps=hz)
    polygon = _polygon(zone)
    basic, advanced, occupancy = [], [], []
    for i, (truth, pred, result) in enumerate(
        zip(labels, predictions, tracked["frames"], strict=True)
    ):
        if any(not math.isclose(r["t"], i / hz, abs_tol=1e-6) for r in (truth, pred)):
            raise ValueError("Mismatched scene clocks")
        boxes = (
            [b for b in pred["detections"] if b["score"] >= 0.35]
            if result["available"]
            else []
        )
        occupancy.append(
            {b["kind"] for b in boxes if _inside(_foot(b["box"]), polygon)}
        )
        basic.append(_pair(truth, boxes))
        advanced.append(
            _pair(
                truth, [b for b in result["tracks"] if b["measured"] and b["confirmed"]]
            )
        )
    return dict(
        tracked=tracked,
        occupancy=occupancy,
        basic=basic,
        advanced=advanced,
        reference=analyze(labels, zone, fps=hz),
    )


def _score(rows, names, tracked, reference, hz, threshold):
    selected = [rows[n] for n in names]
    if tracked:
        result = fuse({n: rows[n]["tracked"] for n in names})
    else:
        ticks = list(zip(*(r["occupancy"] for r in selected), strict=True))
        result = dict(
            events=_bursts([any(KINDS <= s for s in tick) for tick in ticks], hz),
            passes=_bursts([any("forklift" in s for s in tick) for tick in ticks], hz),
        )
    # All methods share the ticks visible to at least one annotated camera.
    method = "advanced" if tracked else "basic"
    coverage = [
        None
        if all(r[method][i] is None for r in rows.values())
        else any(r[method][i] for r in selected)
        for i in range(len(selected[0][method]))
    ]
    counts = match(reference["events"], result["events"], hz, threshold)
    counts.update(
        _coverage(coverage, hz),
        passes=len(result["passes"]),
        reference_passes=len(reference["passes"]),
        absolute_pass_error=abs(len(result["passes"]) - len(reference["passes"])),
    )
    return counts


def _summary(rows):
    total = {k: sum(row[k] for row in rows) for k in rows[0]}
    total["scenes"] = len(rows)
    total["longest_gap_s"] = max(row["longest_gap_s"] for row in rows)
    total["pass_mae"] = total["absolute_pass_error"] / len(rows)
    return total


def _check_seeds(samples, development):
    seen = {s["run"].split("_seed_")[-1] for s in development}
    for sample in samples:
        seed = sample["run"].split("_seed_")[-1]
        if seed in seen:
            raise ValueError(f"Repeated scene or development seed {seed}")
        seen.add(seed)


def _checkpoint(sha256):
    """Identify the saved detector without loading its weights."""
    original = json.loads((TRAINING / "metrics.json").read_text(encoding="utf-8"))
    if sha256 == original["sha256"]:
        return "original"
    experiment = json.loads(
        (TRAINING / "candidate_metrics.json").read_text(encoding="utf-8")
    )
    selection = json.loads(
        (TRAINING / "candidate_selection.json").read_text(encoding="utf-8")
    )
    if (
        selection["choice"] == "candidate"
        and sha256 == selection["sha256"] == experiment["models"]["candidate"]["sha256"]
    ):
        return "candidate"
    raise ValueError(
        "Unknown checkpoint. Use the original or validation-selected detector."
    )


def evaluate(threshold=0.30, *, predictions=None):
    path = (
        Path(predictions) if predictions is not None else DEMO / "predictions.json.gz"
    )
    payload = path.read_bytes()
    bundle = json.loads(gzip.decompress(payload))
    model = _checkpoint(bundle["model_hash"])
    hz = bundle["hz"]
    samples = json.loads((DEMO / "samples.json").read_text(encoding="utf-8"))
    development = json.loads((TRAINING / "sources.json").read_text(encoding="utf-8"))[
        "clips"
    ]
    if model == "candidate":
        development.extend(
            json.loads(
                (TRAINING / "candidate_sources.json").read_text(encoding="utf-8")
            )["clips"]
        )
    _check_seeds(samples, development)
    if hz != SAMPLE_HZ:
        raise ValueError("Sample rate changed. Regenerate the predictions.")
    summaries, scenes = defaultdict(list), {}
    camera_ticks = available_ticks = 0
    content = hashlib.sha256((DEMO / "samples.json").read_bytes())
    for sample in samples:
        views = {}
        for name, camera in sample["cameras"].items():
            video = DEMO / camera["file"]
            key = digest(video)
            if key != camera["sha256"] or key not in bundle["clips"]:
                raise ValueError(f"Predictions missing or stale for {video.name}")
            data = video.with_suffix(".json.gz").read_bytes()
            content.update(data)
            raw = bundle["clips"][key]["frames"]
            views[name] = _view(
                json.loads(gzip.decompress(data)), raw, camera["zone"], hz
            )
            camera_ticks += len(raw)
            available_ticks += sum(f.get("available", True) for f in raw)
        reference = fuse({k: v["reference"] for k, v in views.items()})
        scores = {}
        groups = {k: [k] for k in views}
        groups["All views"] = list(views)
        for group, names in groups.items():
            for method in ("Presence", "Tracked"):
                key = f"{method} / {group}"
                scores[key] = _score(
                    views, names, method == "Tracked", reference, hz, threshold
                )
                summaries[key].append(scores[key])
        scenes[sample["name"]] = scores
    return dict(
        pipeline=PIPELINE,
        model=model,
        model_sha256=bundle["model_hash"],
        predictions_sha256=hashlib.sha256(payload).hexdigest(),
        labels_and_manifest_sha256=content.hexdigest(),
        hz=hz,
        temporal_iou=threshold,
        camera_ticks=camera_ticks,
        available_ticks=available_ticks,
        totals={k: _summary(v) for k, v in summaries.items()},
        scenes=scenes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iou",
        type=float,
        default=0.30,
        help="Minimum temporal intersection over union",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable per-scene results"
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Alternate saved predictions for the same clips",
    )
    args = parser.parse_args()
    report = evaluate(args.iou, predictions=args.predictions)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(
        f"Pipeline {PIPELINE} | {report['model']} | {len(report['scenes'])} synthetic scenes | temporal IoU >= {args.iou:g}"
    )
    print(
        "Method / views             Match/ref   Extra* Dup    Pass/ref    MAE   Pair/ticks   Max gap"
    )
    for name, s in report["totals"].items():
        print(
            f"{name:<27} {s['matched']:2}/{s['reference']:<3} {s['unmatched']:6} {s['duplicates']:3}"
            f" {s['passes']:6}/{s['reference']:<4} {s['pass_mae']:5.2f}"
            f"   {s['pair_hits']:3}/{s['pair_ticks']:<3}     {s['longest_gap_s']:4.1f} s"
        )
    print(
        "* Unmatched candidates include duplicates. No field false-alarm estimate. See docs/evaluation.md."
    )


if __name__ == "__main__":
    main()
