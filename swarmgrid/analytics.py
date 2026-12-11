"""Evidence for review at one fixed crossing. All clocks are in source seconds.

Boxes and polygons use normalized image coordinates. The bottom midpoint is an
image-space proxy for ground contact. No physical clearance is inferred here.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import dist, isfinite, sqrt
from statistics import median


def _unit(n):
    n = float(n)
    if not 0 <= n <= 1:
        raise ValueError("Coordinates and scores must be finite values in [0, 1]")
    return n


def _polygon(vertices):
    points = [(_unit(x), _unit(y)) for x, y in vertices]
    edges = list(zip(points[-1:] + points[:-1], points))
    if len(points) < 3 or abs(sum(x * v - y * u for (x, y), (u, v) in edges)) < 1e-9:
        raise ValueError(
            "Crossing and exclusion polygons need at least three non-collinear points"
        )
    return edges


def _inside(point, edges):
    """Odd-even containment, including points on the boundary."""
    x, y = point
    inside = False
    for (a, b), (c, d) in edges:
        if min(a, c) <= x <= max(a, c) and min(b, d) <= y <= max(b, d):
            if abs((x - a) * (d - b) - (y - b) * (c - a)) < 1e-10:
                return True
        if (b > y) != (d > y) and x < a + (y - b) * (c - a) / (d - b):
            inside = not inside
    return inside


def _foot(box):
    return ((box[0] + box[2]) / 2, box[3])


def _hull(points):
    """Limit projections to the convex hull of the actual surveyed marks."""

    def chain(vertices):
        result = []
        for x, y in vertices:
            while len(result) >= 2:
                (a, b), (c, d) = result[-2:]
                if (c - a) * (y - b) > (d - b) * (x - a):
                    break
                result.pop()
            result.append((x, y))
        return result[:-1]

    ordered = sorted(points)
    return _polygon(chain(ordered) + chain(reversed(ordered)))


def _calibrate(spec):
    """Fit a normalized DLT homography and validate on independent floor marks."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("Calibration requires numpy") from exc

    try:
        threshold = float(spec["max_error_m"])
        control, check = (
            np.asarray(spec[key], dtype=float) for key in ("control", "check")
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Calibration requires control, check and max_error_m") from exc
    if not (
        isfinite(threshold)
        and threshold > 0
        and control.ndim == check.ndim == 2
        and control.shape[1] == check.shape[1] == 4
        and len(control) >= 4
        and len(check) >= 2
    ):
        raise ValueError(
            "Provide a positive error limit, four control marks and two check marks"
        )
    all_marks = np.vstack((control, check))
    if (
        not np.isfinite(all_marks).all()
        or (np.abs(all_marks[:, :2] - 0.5) > 0.5).any()
        or any(
            len(np.unique(p, axis=0)) < len(p)
            for p in (all_marks[:, :2], all_marks[:, 2:])
        )
    ):
        raise ValueError(
            "Control and check marks must be distinct finite points with normalized pixels"
        )
    hull = _hull(control[:, :2].tolist())
    if not all(_inside(point, hull) for point in check[:, :2]):
        raise ValueError("Place check marks within the surveyed area")

    def normalized(points):
        center = points.mean(axis=0)
        radius = np.linalg.norm(points - center, axis=1).mean()
        if not isfinite(radius) or radius < 1e-9:
            raise ValueError("Calibration marks are too close together")
        scale = sqrt(2) / radius
        transform = np.array(
            [[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]]
        )
        return (points - center) * scale, transform

    source, image_norm = normalized(control[:, :2])
    target, floor_norm = normalized(control[:, 2:])
    equations = []
    for (u, v), (x, y) in zip(source, target):
        equations.append([u, v, 1, 0, 0, 0, -u * x, -v * x, -x])
        equations.append([0, 0, 0, u, v, 1, -u * y, -v * y, -y])
    try:
        _, singular, vh = np.linalg.svd(equations, full_matrices=len(control) == 4)
        h = vh[-1].reshape(3, 3)
        if singular[7] <= 1e-8 * singular[0] or np.linalg.cond(h) > 1e8:
            raise ValueError(
                "Calibration is singular. Use widely spaced, non-collinear marks"
            )
        matrix = np.linalg.solve(floor_norm, h @ image_norm)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Could not solve calibration") from exc
    mapped = np.column_stack((all_marks[:, :2], np.ones(len(all_marks)))) @ matrix.T
    w = mapped[:, 2]
    if not ((w > 0).all() or (w < 0).all()) or min(abs(w)) < 0.001 * max(abs(w)):
        raise ValueError("Unstable projection within the surveyed area")
    errors = np.linalg.norm(mapped[:, :2] / w[:, None] - all_marks[:, 2:], axis=1)
    if not np.isfinite(errors).all() or errors.max() > threshold:
        raise ValueError(
            "Calibration exceeds max_error_m. Recheck the camera and survey"
        )
    summary = dict(
        max_error_m=threshold,
        fit_error_m=float(errors[: len(control)].max()),
        check_error_m=float(errors[len(control) :].max()),
    )
    return matrix, hull, summary


def _project(tracks, calibration):
    matrix, hull, _ = calibration
    for track in tracks:
        x1, _, x2, bottom = box = track["box"]
        u, v = _foot(box)
        if (
            not track["confirmed"]
            or x1 <= 0.002
            or x2 >= 0.998
            or bottom >= 0.998
            or not _inside((u, v), hull)
        ):
            continue
        if any(
            other is not track
            and other["measured"]
            and other["box"][0] <= u <= other["box"][2]
            and other["box"][1] <= v <= other["box"][3]
            for other in tracks
        ):
            continue
        x, y, w = matrix @ [u, v, 1.0]
        track["xy"] = [round(float(x / w), 4), round(float(y / w), 4)]


def _detection(raw):
    kind = raw["kind"]
    box = tuple(map(_unit, raw["box"]))
    if (
        kind not in ("person", "forklift")
        or len(box) != 4
        or box[0] >= box[2]
        or box[1] >= box[3]
    ):
        raise ValueError("Expected a person or forklift with a positive-area xyxy box")
    return kind, box, _unit(raw["score"])


def _iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def _distinct(detections):
    """Suppress near-identical boxes before they can spawn competing tracks."""
    kept = []
    for kind, box, score in sorted(detections, key=lambda d: (-d[2], d[0], d[1])):
        if score >= 0.1 and not any(
            kind == seen and _iou(box, other) >= 0.8 for seen, other, _ in kept
        ):
            kept.append((kind, box, score))
    return sorted(kept)


def _affinity(a, b, dt):
    """Match predicted boxes by overlap and motion, with a gate on jumps."""
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    gate = min(0.22, 0.035 + 0.65 * dt + 0.2 * sqrt(area))
    closeness = max(0.0, 1 - dist(_foot(a), _foot(b)) / gate)
    return 0.55 * _iou(a, b) + 0.45 * closeness


@dataclass
class _Track:
    id: str
    kind: str
    box: tuple
    last: float
    score: float
    velocity: tuple = (0.0, 0.0)
    streak: int = 1

    def predict(self, t):
        dt = min(0.35, t - self.last)
        dx, dy = (v * dt for v in self.velocity)
        x, y, r, b = self.box
        dx, dy = min(1 - r, max(-x, dx)), min(1 - b, max(-y, dy))
        return (x + dx, y + dy, r + dx, b + dy)

    def observe(self, t, box, score):
        dt = t - self.last
        # A match after a gap must earn confirmation again.
        if dt > 0.45 or self.streak == 0:
            self.velocity = (0.0, 0.0)
            self.streak = 0
        else:
            self.velocity = tuple(
                0.6 * v + 0.4 * max(-1.0, min(1.0, (b - a) / dt))
                for v, a, b in zip(self.velocity, _foot(self.box), _foot(box))
            )
        self.streak += 1
        self.last, self.box, self.score = t, box, score


def _associate(live, detections, t, next_id):
    """One-to-one high score matching followed by low score continuation."""
    remaining = set(range(len(detections)))
    available = set(live)
    for threshold in (0.35, 0.1):
        edges = []
        for key in available:
            track = live[key]
            if threshold == 0.1 and track.streak < 2:
                continue
            predicted = track.predict(t)
            for i in remaining:
                kind, box, score = detections[i]
                if kind == track.kind and score >= threshold:
                    affinity = _affinity(predicted, box, t - track.last)
                    if affinity >= 0.1:
                        edges.append((-affinity, key, i))
        for _, key, i in sorted(edges):
            if key in available and i in remaining:
                _, box, score = detections[i]
                live[key].observe(t, box, score)
                available.remove(key)
                remaining.remove(i)
    for key in available:
        live[key].streak = 0
    for i in sorted(remaining):
        kind, box, score = detections[i]
        if score >= 0.35:
            next_id[kind] += 1
            key = kind[0].upper() + str(next_id[kind])
            live[key] = _Track(key, kind, box, t, score)


@dataclass
class _Visit:
    key: str
    points: dict = field(default_factory=dict)
    entered: bool = False
    exited: bool = False

    @property
    def start(self):
        return next(iter(self.points))

    @property
    def end(self):
        return next(reversed(self.points))


def _visits(history):
    """Bridge brief dropouts or boundary flicker without inventing occupancy."""
    for key, samples in history.items():
        visit, previous = None, None
        for t, point in samples:
            continuous = previous is not None and t - previous <= 0.45
            if visit and point is None and continuous:
                visit.exited = True
            # A brief observed excursion past a zone edge is still the same
            # encounter. Do not bridge an equivalent interval of lost detections.
            if visit and (
                not continuous or visit.exited and t - visit.end > 0.75 + 1e-9
            ):
                if len(visit.points) >= 2:
                    yield visit
                visit = None
            if point is not None:
                if visit is None:
                    visit = _Visit(key, entered=continuous)
                visit.points[t] = point
                visit.exited = False
            previous = t
        if visit and len(visit.points) >= 2:
            yield visit


def _moving(visit, min_travel):
    """Use one-second displacement to reject jitter and trim stationary periods."""
    times, points = list(visit.points), list(visit.points.values())
    if len(points) < 3:
        return None
    smooth = [
        tuple(map(median, zip(*points[i - 1 : i + 2])))
        if 0 < i < len(points) - 1
        else p
        for i, p in enumerate(points)
    ]
    start, end, anchor, travel = None, 0, 0, 0.0
    moving_points = {}
    for i, t in enumerate(times):
        while t - times[anchor] > 1.0 + 1e-9:
            anchor += 1
        delta = dist(smooth[i], smooth[anchor])
        if t - times[anchor] >= 0.19 and delta >= min_travel:
            for j in range(max(end, anchor), i + 1):
                moving_points[times[j]] = points[j]
            start = anchor if start is None else start
            end, travel = i, max(travel, delta)
    if start is None:
        return None
    moving = _Visit(
        visit.key,
        moving_points,
        visit.entered and start == 0,
        visit.exited and end == len(times) - 1,
    )
    dx, dy = (b - a for a, b in zip(smooth[start], smooth[end]))
    direction = (
        ("right" if dx >= 0 else "left")
        if abs(dx) > abs(dy)
        else ("down" if dy >= 0 else "up")
    )
    return moving, dict(
        start=moving.start,
        end=moving.end,
        truck=visit.key,
        direction=direction,
        travel=round(travel, 4),
    )


def _encounter(truck, person, window):
    # Only actual, confirmed samples can establish co-occupancy.
    times = sorted(truck.points.keys() & person.points.keys())
    if len(times) >= 2:
        peak = min(times, key=lambda t: dist(truck.points[t], person.points[t]))
        shared = sum(b - a for a, b in zip(times, times[1:]) if b - a <= 0.45)
        gap = 0.0
        priority = 0.65 + 0.35 * min(1.0, shared / 2)
        reason = "A moving forklift and a pedestrian shared the crossing."
        start, end = times[0], times[-1]
    else:
        first, last = sorted((truck, person), key=lambda visit: visit.start)
        gap = last.start - first.end
        # Disappearance, occlusion and a parked truck do not prove an exit.
        if not (first.exited and last.entered and 0 < gap <= window):
            return None
        start, end, peak, shared = first.end, last.start, last.start, 0.0
        priority = 0.6 - 0.3 * gap / window
        reason = (
            f"The second actor entered {gap:.2f} s after the first left the crossing."
        )
    return dict(
        start=start,
        end=end,
        peak=peak,
        truck=truck.key,
        person=person.key,
        priority=round(priority, 3),
        reason=reason,
        shared_s=round(shared, 3),
        gap_s=round(gap, 3),
        samples=len(times),
    )


def analyze(
    frames,
    zone,
    *,
    exclusions=(),
    fps=30,
    min_travel=0.03,
    window=0.75,
    calibration=None,
):
    """Track one fixed view of a crossing. Input times take precedence over fps.

    min_travel is normalized displacement within one second, window the maximum
    seconds between two separately observed crossing visits. Priorities order a
    human review queue and are not probabilities.
    """
    try:
        if not (
            isfinite(fps)
            and fps > 0
            and isfinite(window)
            and window >= 0
            and 0 < min_travel <= 1
        ):
            raise ValueError("Invalid frame rate, review window or motion threshold")
        region, masks = _polygon(zone), [_polygon(mask) for mask in exclusions]
    except TypeError as exc:
        raise ValueError("Invalid crossing coordinates or parameters") from exc
    projection = _calibrate(calibration) if calibration is not None else None
    live, history, next_id, timeline = {}, defaultdict(list), defaultdict(int), []
    previous = -1.0
    for index, frame in enumerate(frames):
        t = float(frame.get("t", index / fps))
        if not isfinite(t) or t < 0 or t <= previous:
            raise ValueError(
                "Frame times must be finite, nonnegative and strictly increasing"
            )
        previous = t
        live = {k: tr for k, tr in live.items() if t - tr.last <= 0.65}
        available = bool(frame.get("available", True))
        detections = (
            _distinct(map(_detection, frame["detections"])) if available else []
        )
        _associate(live, detections, t, next_id)
        tracks = []
        for key, track in live.items():
            measured, confirmed = track.last == t, track.streak >= 2
            box = track.box if measured else track.predict(t)
            point = _foot(box)
            inside = (
                measured
                and _inside(point, region)
                and not any(_inside(point, mask) for mask in masks)
            )
            if confirmed:
                history[key].append((t, point if inside else None))
            tracks.append(
                dict(
                    id=key,
                    kind=track.kind,
                    box=list(box),
                    score=track.score if measured else 0.0,
                    measured=measured,
                    confirmed=confirmed,
                    inside=inside,
                )
            )
        if projection is not None:
            _project(tracks, projection)
        timeline.append(dict(t=t, tracks=tracks, available=available))

    people, trucks, passes, events = [], [], [], []
    for visit in _visits(history):
        if visit.key.startswith("P"):
            people.append(visit)
        elif movement := _moving(visit, min_travel):
            trucks.append(movement[0])
            passes.append(movement[1])
    for truck in trucks:
        for person in people:
            if (
                person.start <= truck.end + window
                and person.end >= truck.start - window
            ):
                if candidate := _encounter(truck, person, window):
                    events.append(candidate)
    result = dict(
        frames=timeline,
        passes=sorted(passes, key=lambda p: p["start"]),
        events=sorted(events, key=lambda e: e["start"]),
    )
    if projection is not None:
        result["calibration"] = projection[2]
    return result


def _coincident(a, b, tolerance):
    common = min(a["end"], b["end"]) - max(a["start"], b["start"])
    shorter = min(a["end"] - a["start"], b["end"] - b["start"])
    return common >= 0.3 * shorter or (
        abs(a["start"] - b["start"]) <= tolerance
        and abs(a["end"] - b["end"]) <= tolerance
    )


def fuse(views, *, tolerance=0.65):
    """Deduplicate simultaneous views of *one* zone using unambiguous time matches.

    No cross-view identity assumption is made when two actors could match.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Time tolerance must be finite and nonnegative")
    output = {}
    for field_name in ("passes", "events"):
        groups = []
        for camera, result in sorted(views.items()):
            items = result[field_name]
            matches = [
                [
                    i
                    for i, group in enumerate(groups)
                    if all(
                        _coincident(item, other, tolerance) for other in group.values()
                    )
                ]
                for item in items
            ]
            choices = Counter(i for options in matches for i in options)
            for item, options in zip(items, matches):
                if len(options) == 1 and choices[options[0]] == 1:
                    groups[options[0]][camera] = item
                else:
                    groups.append({camera: item})
        combined = []
        for group in groups:
            earliest = min(x["start"] for x in group.values())
            latest = max(x["end"] for x in group.values())
            row = dict(start=earliest, end=latest, views=group)
            if field_name == "events":
                best = max(group.values(), key=lambda x: x["priority"])
                row.update(
                    peak=best["peak"], priority=best["priority"], reason=best["reason"]
                )
            combined.append(row)
        output[field_name] = sorted(combined, key=lambda x: x["start"])
    return output
