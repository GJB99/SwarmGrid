"""Fixed crossing regression tests. Run without a GPU or detector weights."""

import importlib.util
import json
import unittest

from swarmgrid.analytics import analyze, fuse


ZONE = [(0.3, 0.3), (0.7, 0.3), (0.7, 0.8), (0.3, 0.8)]


def actor(x, y=0.5, kind="person", score=0.9):
    return dict(kind=kind, box=[x - 0.045, y - 0.2, x + 0.045, y], score=score)


def truck(x, y=0.6):
    return actor(x, y, "forklift")


def stream(rows, rate=10):
    return [dict(t=i / rate, detections=row) for i, row in enumerate(rows)]


def crossing(rate=10):
    return stream(
        [[actor(0.5), truck(0.1 + 0.4 * i / rate)] for i in range(2 * rate)], rate
    )


class AnalyticsTests(unittest.TestCase):
    def test_rate_invariance_and_evidence(self):
        for hz in (5, 10, 30):
            with self.subTest(hz=hz):
                result = analyze(iter(crossing(hz)), ZONE)
                json.dumps(result, allow_nan=False)
                self.assertEqual(len(result["passes"]), 1)
                (event,) = result["events"]
                self.assertEqual(result["passes"][0]["direction"], "right")
                self.assertAlmostEqual(event["peak"], 1.0)
                self.assertLessEqual(abs(event["start"] - 0.5), 1 / hz + 1e-8)
                self.assertLessEqual(abs(event["end"] - 1.5), 1 / hz + 1e-8)
                self.assertTrue(0 < event["priority"] <= 1)
                for frame in result["frames"]:
                    for track in frame["tracks"]:
                        self.assertEqual(
                            track["id"],
                            event["truck" if track["kind"] == "forklift" else "person"],
                        )

    def test_masks_and_concave_polygon(self):
        split = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.5), (0.4, 0.5)]
        isolated = analyze(crossing(), ZONE, exclusions=[split])
        self.assertFalse(isolated["events"])
        self.assertEqual(len(isolated["passes"]), 1)
        # Concavity and bottom-midpoint semantics, regardless of winding order.
        concave = [
            (0.2, 0.2),
            (0.8, 0.2),
            (0.8, 0.8),
            (0.6, 0.8),
            (0.6, 0.4),
            (0.4, 0.4),
            (0.4, 0.8),
            (0.2, 0.8),
        ]
        for polygon in (concave, list(reversed(concave))):
            res = analyze(stream([[actor(0.5), actor(0.3)]]), polygon)
            self.assertEqual(
                [t["inside"] for t in res["frames"][0]["tracks"]], [True, False]
            )

    def test_weak_scores_can_only_continue_an_established_track(self):
        frames = stream([[actor(0.5, score=s)] for s in (0.20, 0.90, 0.90, 0.15, 0.01)])
        rows = analyze(frames, ZONE)["frames"]
        self.assertFalse(rows[0]["tracks"])
        self.assertFalse(rows[1]["tracks"][0]["confirmed"])
        self.assertTrue(rows[2]["tracks"][0]["confirmed"])
        self.assertTrue(rows[3]["tracks"][0]["measured"])
        self.assertEqual(rows[3]["tracks"][0]["id"], rows[1]["tracks"][0]["id"])
        self.assertFalse(rows[4]["tracks"][0]["measured"])

    def test_lost_track_does_not_imply_occupancy_or_an_exit(self):
        sequence = crossing()
        for frame in sequence[5:]:
            frame["detections"] = [frame["detections"][1]]
        result = analyze(sequence, ZONE)
        self.assertFalse(result["events"])
        predicted = next(
            t for t in result["frames"][7]["tracks"] if t["kind"] == "person"
        )
        self.assertFalse(
            predicted["inside"] or predicted["measured"] or predicted["confirmed"]
        )
        self.assertEqual(predicted["score"], 0)
        self.assertEqual(len(result["frames"][-1]["tracks"]), 1)

    def test_gap_requires_reconfirmation_and_expiry_starts_new_track(self):
        frames = stream([[actor(0.5)], [actor(0.5)], [], [actor(0.5)], [actor(0.5)]])
        frames.append(dict(t=2.0, detections=[actor(0.5)]))
        rows = [r["tracks"][0] for r in analyze(frames, ZONE)["frames"]]
        self.assertEqual(
            [r["confirmed"] for r in rows], [False, True, False, False, True, False]
        )
        self.assertEqual(rows[1]["id"], rows[4]["id"])
        self.assertNotEqual(rows[1]["id"], rows[-1]["id"])

    def test_unavailable_sample_cannot_reuse_previous_observations(self):
        data = crossing()
        for frame in data:
            frame["available"] = False
        result = analyze(data, ZONE)
        self.assertTrue(
            all(not row["available"] and not row["tracks"] for row in result["frames"])
        )
        self.assertFalse(result["passes"] or result["events"])

    def test_multi_actor_association_survives_order_changes_and_crossing_paths(self):
        data = stream(
            [[actor(0.31 + 0.04 * i), actor(0.7 - 0.04 * i)] for i in range(11)]
        )
        for frame in data[::2]:
            frame["detections"].reverse()
        rows = analyze(data, ZONE)["frames"]
        left, right = rows[0]["tracks"]
        ends = {d["id"]: d["box"][0] for d in rows[-1]["tracks"]}
        self.assertEqual(len(ends), 2)
        self.assertGreater(ends[left["id"]], ends[right["id"]])

    def test_duplicate_boxes_cannot_spawn_competing_tracks(self):
        data = crossing()
        for frame in data[6:15]:
            for det in frame["detections"].copy():
                x, y, r, b = det["box"]
                duplicate = dict(det, box=[x + 0.002, y, r + 0.002, b], score=0.6)
                frame["detections"].insert(0, duplicate)
        result = analyze(data, ZONE)
        self.assertEqual(len(result["events"]), 1)
        self.assertEqual(len(result["passes"]), 1)
        self.assertTrue(all(len(row["tracks"]) == 2 for row in result["frames"]))
        self.assertTrue(all(t["score"] == 0.9 for t in result["frames"][9]["tracks"]))
        # Distinct workers and a truck projected over one worker all remain.
        tracks = analyze(stream([[actor(0.5), actor(0.53), truck(0.5, 0.5)]]), ZONE)[
            "frames"
        ][0]["tracks"]
        self.assertEqual(len(tracks), 3)

    def test_parked_and_paused_trucks(self):
        jitter = stream(
            [[truck(0.51 + 0.005 * (i % 3)), actor(0.5)] for i in range(20)]
        )
        result = analyze(jitter, ZONE)
        self.assertFalse(result["passes"] or result["events"])
        data = stream(
            [
                [truck(min(0.55, 0.35 + 0.02 * i))] + ([actor(0.45)] if i >= 30 else [])
                for i in range(45)
            ]
        )
        result = analyze(data, ZONE)
        self.assertEqual(len(result["passes"]), 1)
        self.assertFalse(result["events"])

    def test_nearby_separate_passages_need_witnessed_transitions(self):
        data = stream(
            [
                [
                    truck(0.1 + 0.05 * i),
                    actor(0.45, max(0.45, 1.0 - 0.02 * max(0, i - 5))),
                ]
                for i in range(18)
            ]
        )
        result = analyze(data, ZONE)
        (event,) = result["events"]
        self.assertGreater(event["gap_s"], 0)
        self.assertEqual(event["shared_s"], 0)
        self.assertFalse(analyze(data, ZONE, window=0)["events"])

    def test_boundary_flicker_does_not_double_count(self):
        sequence = crossing()
        sequence[10]["detections"][0] = actor(0.5, 0.81)
        # Use a deliberately tight pedestrian boundary to simulate one lost sample.
        for i, sample in enumerate(sequence):
            if i != 10:
                sample["detections"][0] = actor(0.5, 0.79)
        (event,) = analyze(sequence, ZONE)["events"]
        self.assertLess(event["start"], 1)
        self.assertGreater(event["end"], 1)

    def test_brief_excursion_vs_true_repeat_pass(self):
        def visits(length):
            xs = (
                [0.4, 0.45, 0.5, 0.55, 0.60, 0.65, 0.69]
                + [0.71] * length
                + [0.69, 0.65, 0.6, 0.55, 0.5]
            )
            return analyze(stream([[truck(x), actor(0.5)] for x in xs]), ZONE)

        single = visits(4)
        self.assertEqual(len(single["passes"]), 1)
        self.assertEqual(len(single["events"]), 1)
        twice = visits(12)
        self.assertEqual(len(twice["passes"]), 2)
        self.assertEqual(len(twice["events"]), 2)

    def test_fusion_deduplicates_views_with_independent_track_ids(self):
        a, b = analyze(crossing(5), ZONE), analyze(crossing(10), ZONE)
        b["events"][0]["truck"] = "Fother"
        c = fuse({"east": a, "north": b})
        self.assertEqual(c, fuse({"north": b, "east": a}))
        self.assertEqual(len(c["passes"]), 1)
        (event,) = c["events"]
        self.assertEqual(event["views"]["north"], b["events"][0])
        self.assertEqual(
            event["priority"],
            max(a["events"][0]["priority"], b["events"][0]["priority"]),
        )

    def test_ambiguous_and_separate_encounters_are_preserved(self):
        a = analyze(crossing(), ZONE)
        b = analyze(crossing(), ZONE)
        b["events"].append(dict(b["events"][0], person="Pother"))
        self.assertEqual(len(fuse({"a": a, "b": b})["events"]), 3)
        late = analyze([dict(f, t=f["t"] + 10) for f in crossing()], ZONE)
        merged = fuse({"a": a, "b": late})
        self.assertEqual(len(merged["passes"]), 2)
        self.assertEqual(len(merged["events"]), 2)

    def test_empty_and_invalid_input(self):
        self.assertEqual(analyze([], ZONE), dict(frames=[], passes=[], events=[]))
        self.assertEqual(fuse({}), dict(passes=[], events=[]))
        for bad in [
            stream([[actor(0.5, score=float("nan"))]]),
            stream([[actor(-1)]]),
            stream([[actor(0.4, kind="unknown")]]),
            stream([[]]) * 2,
            [dict(t=float("inf"), detections=[])],
        ]:
            with self.assertRaises(ValueError):
                analyze(bad, ZONE)
        for bad in [[], ZONE[:2], [(0, 0), (0.5, 0.5), (1, 1)]]:
            with self.assertRaises(ValueError):
                analyze([], bad)


@unittest.skipUnless(
    importlib.util.find_spec("numpy"), "Optional calibration requires numpy"
)
class CalibrationTests(unittest.TestCase):
    def setUp(self):
        def mark(u, v):
            return [u, v, 10 * u / (1 + v), 8 * v / (1 + v)]

        self.spec = dict(
            control=[mark(0.1, 0.1), mark(0.9, 0.1), mark(0.9, 0.9), mark(0.1, 0.9)],
            check=[mark(0.25, 0.35), mark(0.7, 0.8)],
            max_error_m=0.05,
        )

    def test_projective_fit_with_and_without_extra_control(self):
        data = stream([[actor(0.5)], [actor(0.5)]])
        for _ in range(2):
            result = analyze(data, ZONE, calibration=self.spec)
            json.dumps(result, allow_nan=False)
            self.assertLess(result["calibration"]["check_error_m"], 1e-8)
            self.assertNotIn("xy", result["frames"][0]["tracks"][0])
            self.assertEqual(result["frames"][1]["tracks"][0]["xy"], [3.3333, 2.6667])
            self.spec["control"].append([0.5, 0.6, 3.125, 3.0])

    def test_no_output_for_missing_occluded_or_out_of_bounds_points(self):
        for sample in [[actor(0.06)], [actor(0.5, 1.0)], [actor(0.5), truck(0.5)]]:
            data = stream([sample, sample, []])
            result = analyze(data, ZONE, calibration=self.spec)
            for row in result["frames"]:
                for track in row["tracks"]:
                    if track["kind"] == "person":
                        self.assertNotIn("xy", track)
        missing = analyze(
            stream([[actor(0.5)], [actor(0.5)], []]), ZONE, calibration=self.spec
        )
        self.assertNotIn("xy", missing["frames"][-1]["tracks"][0])

    def test_reject_bad_marks_instead_of_using_invalid_geometry(self):
        for bad in [
            {},
            dict(self.spec, check=self.spec["control"][:2]),
            dict(self.spec, check=self.spec["check"][:1]),
            dict(self.spec, check=[[0.2, 0.2, 0, 9], [0.6, 0.6, 3, 7]]),
            dict(self.spec, control=[[x, 0.5, x, 0.2] for x in (0.1, 0.2, 0.3, 0.4)]),
            dict(
                self.spec,
                control=[
                    [0.1, 0.1, 1, 0],
                    [0.9, 0.1, 2, 0],
                    [0.9, 0.9, 3, 0],
                    [0.1, 0.9, 4, 0],
                ],
            ),
            dict(self.spec, max_error_m=-1),
        ]:
            with self.assertRaises(ValueError):
                analyze([], ZONE, calibration=bad)


if __name__ == "__main__":
    unittest.main()
