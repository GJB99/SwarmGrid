"""Review metrics. Synthetic, recorded and captured cohorts never mix."""

from collections import defaultdict
from datetime import datetime, timedelta


def aggregate(recordings, events):
    keys = {r["id"] for r in recordings}
    counts = {k: 0 for k in ("pending", "conflict", "ordinary", "uncertain")}
    for e in events:
        if e["recording"] in keys:
            counts[e["decision"]] += 1
    passes = sum(r["passes"] for r in recordings)
    seconds = sum(r["duration"] for r in recordings)
    coverage = (
        sum(r["duration"] * r["coverage"] for r in recordings) / seconds
        if seconds
        else 0
    )
    # Product display rule only. No claim of statistical or operational significance.
    comparable = (
        passes >= 30
        and not counts["pending"]
        and not counts["uncertain"]
        and coverage >= 0.9
        and all(r["source"] != "synthetic" for r in recordings)
    )
    return dict(
        **counts,
        passes=passes,
        recordings=len(keys),
        seconds=round(seconds, 1),
        total=sum(counts.values()),
        coverage=round(coverage, 4),
        rate=round(counts["conflict"] * 1000 / passes, 1) if comparable else None,
    )


def report(catalog, source):
    recs = [
        r
        for r in catalog["recordings"]
        if r["source"] == source and not r.get("superseded")
    ]
    groups = defaultdict(list)
    for r in recs:
        groups[r["site"], r["zone"]].append(r)

    def calc(group):
        return aggregate(group, catalog["events"])

    rows = [
        {"site": site, "zone": zone, **calc(group)}
        for (site, zone), group in groups.items()
    ]
    rows.sort(
        key=lambda r: (r["rate"] is None, -(r["rate"] or 0), r["site"], r["zone"])
    )
    comparisons = []
    for mark in catalog["changes"]:
        group = groups.get((mark["site"], mark["zone"]))
        if not group or source == "synthetic":
            continue
        instant = datetime.fromisoformat(mark["when_iso"])
        before, after = [], []
        for r in group:
            start = datetime.fromisoformat(r["started"])
            end = start + timedelta(seconds=r["duration"])
            if instant - timedelta(days=7) <= start and end <= instant:
                before.append(r)
            elif instant <= start and end <= instant + timedelta(days=7):
                after.append(r)
        comparisons.append(dict(**mark, before=calc(before), after=calc(after)))
    return {"totals": calc(recs), "zones": rows, "comparisons": comparisons}
