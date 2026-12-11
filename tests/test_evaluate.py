"""Regression tests for the bundled, CPU-only evaluation."""

import json
import unittest

from scripts.evaluate import (
    DEMO,
    TRAINING,
    _check_seeds,
    _checkpoint,
    _coverage,
    _score,
    _summary,
    _view,
    evaluate,
    match,
)


def interval(start, end):
    return {"start": start, "end": end}


class MatchingTests(unittest.TestCase):
    def test_two_predictions_may_not_claim_one_reference_twice(self):
        truth = [interval(0, 0.9)]
        predicted = [interval(0, 0.6), interval(0.4, 0.9), interval(4, 4)]
        result = match(truth, predicted, 10, 0.3)
        self.assertEqual(
            result,
            dict(
                matched=1, missed=0, unmatched=2, duplicates=1, reference=1, proposed=3
            ),
        )

    def test_one_prediction_may_not_cover_two_events(self):
        truth = [interval(0, 0.9), interval(1, 1.9)]
        result = match(truth, [interval(0, 1.9)], 10, 0.3)
        self.assertEqual((result["matched"], result["missed"]), (1, 1))

    def test_match_reconsiders_ambiguous_interval(self):
        # First candidate overlaps both references, with a better fit to A.
        # The short candidate can only match A. The maximum assignment needs both.
        truth = [interval(0, 0.9), interval(1, 1.9)]
        result = match(truth, [interval(0, 1.5), interval(0.1, 0.4)], 10, 0.3)
        self.assertEqual((result["matched"], result["duplicates"]), (2, 0))

    def test_single_sample_and_empty_reference(self):
        one = [interval(0, 0)]
        self.assertEqual(match(one, one, 10, 1)["matched"], 1)
        self.assertEqual(match(one, [interval(0.1, 0.1)], 10, 0.1)["matched"], 0)
        self.assertEqual(match([], one, 10, 0.3)["unmatched"], 1)
        self.assertEqual(match([], one, 10, 0.3)["duplicates"], 0)
        with self.assertRaises(ValueError):
            match(one, one, 10, 0)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.zone = [[0, 0], [1, 0], [1, 1], [0, 1]]
        self.worker = dict(kind="person", box=[0.1, 0.3, 0.2, 0.7], score=0.9)
        self.truck = dict(kind="forklift", box=[0.4, 0.2, 0.8, 0.8], score=0.9)

    def test_visibility_or_cooccurrence_cannot_be_split_across_views(self):
        truth = [dict(t=0, detections=[self.worker, self.truck])]
        rows = {
            obj["kind"]: _view(truth, [dict(t=0, detections=[obj])], self.zone, 10)
            for obj in (self.worker, self.truck)
        }
        scores = _score(rows, list(rows), False, dict(events=[], passes=[]), 10, 0.3)
        self.assertEqual(
            (scores["pair_ticks"], scores["pair_hits"], scores["proposed"]), (1, 0, 0)
        )

    def test_unavailable_data_is_not_an_observation(self):
        truth = [dict(t=i / 10, detections=[self.worker, self.truck]) for i in range(3)]
        obs = [dict(row, available=i != 1) for i, row in enumerate(truth)]
        view = _view(truth, obs, self.zone, 10)
        self.assertEqual(view["basic"], [True, False, True])
        self.assertEqual(view["occupancy"][1], set())

    def test_no_label_breaks_streak_and_does_not_help_coverage(self):
        self.assertEqual(
            _coverage([True, False, False, None, False, True], 10),
            dict(pair_hits=2, pair_ticks=5, longest_gap_s=0.2),
        )

    def test_absolute_pass_errors_do_not_cancel(self):
        rows = [
            dict(
                passes=p,
                reference_passes=1,
                absolute_pass_error=abs(1 - p),
                longest_gap_s=p,
            )
            for p in [0, 2]
        ]
        total = _summary(rows)
        self.assertEqual(total["pass_mae"], 1)
        self.assertEqual(total["longest_gap_s"], 2)

    def test_reject_misaligned_and_incomplete_predictions(self):
        frame = dict(t=0, detections=[])
        with self.assertRaises(ValueError):
            _view([frame], [dict(frame, t=0.2)], self.zone, 10)
        with self.assertRaises(ValueError):
            _view([frame], [], self.zone, 10)

    def test_seed_check_rejects_development_and_duplicate_runs(self):
        first, second = dict(run="first_seed_20"), dict(run="second_seed_20")
        with self.assertRaises(ValueError):
            _check_seeds([first], [second])
        with self.assertRaises(ValueError):
            _check_seeds([first, second], [])

    def test_recognizes_only_the_original_and_selected_checkpoint_hashes(self):
        records = json.loads(
            (TRAINING / "candidate_metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(_checkpoint(records["models"]["best"]["sha256"]), "original")
        self.assertEqual(
            _checkpoint(records["models"]["candidate"]["sha256"]), "candidate"
        )
        with self.assertRaisesRegex(ValueError, "Unknown checkpoint"):
            _checkpoint("0" * 64)

    @unittest.skipUnless(
        (DEMO / "predictions.json.gz").is_file(), "No bundled demo predictions"
    )
    def test_real_replays_and_reconciled_results(self):
        report = evaluate()
        self.assertEqual(report, evaluate(predictions=DEMO / "predictions.json.gz"))
        self.assertEqual(report["model"], _checkpoint(report["model_sha256"]))
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(report["scenes"]), 5)
        self.assertEqual(report["camera_ticks"], 1200)
        self.assertEqual(report["totals"]["Tracked / All views"]["reference"], 5)
        self.assertEqual(report["totals"]["Tracked / All views"]["pair_ticks"], 500)
        for values in report["totals"].values():
            self.assertEqual(values["matched"] + values["missed"], values["reference"])
            self.assertEqual(
                values["matched"] + values["unmatched"], values["proposed"]
            )
            self.assertLessEqual(values["duplicates"], values["unmatched"])
            self.assertLessEqual(values["pair_hits"], values["pair_ticks"])


if __name__ == "__main__":
    unittest.main()
