import json
import unittest

from training.train import check_splits, labels, MANIFEST
from training.evaluate import HOLDOUT, intersection_over_union


def agent(kind, x1=10, y1=5, x2=90, y2=45):
    return {
        "label": {"class": kind},
        "annotators": {
            "bounding_box_2d_tight_fast": {
                "x_min": x1,
                "y_min": y1,
                "x_max": x2,
                "y_max": y2,
            }
        },
    }


class TrainingTests(unittest.TestCase):
    def test_overlap_uses_union_and_nonnegative_intersection(self):
        self.assertEqual(intersection_over_union([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 7)
        self.assertEqual(intersection_over_union([0, 0, 2, 2], [3, 3, 5, 5]), 0)

    def test_valid_targets_only(self):
        row = {
            "agents": {
                "/worker": agent("character"),
                "/robots/Forklift": agent("robot", 0, 0, 100, 50),
                "/robots/other": agent("robot"),
                "/hidden": agent("character", 0, 0, 0, 0),
                "/invalid": agent("character", -1, 2, 90, 45),
                "/missing": {"label": {"class": "character"}, "annotators": {}},
            }
        }
        self.assertEqual(
            labels(row, 100, 50),
            [
                (0, 0.5, 0.5, 0.8, 0.8),
                (1, 0.5, 0.5, 1.0, 1.0),
            ],
        )

    def test_report_matches_per_view_counts(self):
        holdout = json.loads(HOLDOUT.read_text())
        metrics = json.loads(HOLDOUT.with_name("metrics.json").read_text())
        self.assertEqual(holdout["run"], metrics["run"])
        self.assertEqual(
            set(metrics["views"]),
            {path[:-4] for path in holdout["ranges"] if path.endswith(".mp4")},
        )
        for kind, total in metrics["total"].items():
            for key in ("labels", "boxes", "matches"):
                self.assertEqual(
                    total[key], sum(v[kind][key] for v in metrics["views"].values())
                )
            self.assertEqual(
                total["recall"], round(total["matches"] / total["labels"], 4)
            )
            self.assertEqual(
                total["precision"], round(total["matches"] / total["boxes"], 4)
            )

    def test_split_leakage(self):
        with self.assertRaises(ValueError):
            check_splits(
                [
                    {"run": "view_a_seed_42", "split": "train"},
                    {"run": "view_b_seed_42", "split": "val"},
                ]
            )

    def test_holdout_is_never_used_for_training_or_validation(self):
        groups = json.loads(MANIFEST.read_text())["clips"]
        check_splits(groups)
        self.assertEqual(len(groups), 10)
        seed = json.loads(HOLDOUT.read_text())["run"].split("_seed_")[-1]
        for clip in groups:
            self.assertNotEqual(clip["run"].split("_seed_")[-1], seed)
            shard = int(clip["source"].split("-")[-1].split(".")[0])
            self.assertNotIn(shard, {0, 1, 2, 12, 13})
            self.assertEqual(clip["split"], "val" if shard in (9, 10) else "train")
