"""Run with python -m unittest training.test_candidate."""

import csv
import json
import unittest

from training.compare_candidate import MANIFEST, ROOT, summarize


class CandidateTests(unittest.TestCase):
    def test_recorded_selection_and_timelines(self):
        report = json.loads((ROOT / "candidate_metrics.json").read_text())
        for name, path in (
            ("original", "epochs.csv"),
            ("candidate", "candidate_epochs.csv"),
        ):
            with (ROOT / path).open() as file:
                best = max(
                    float(row["metrics/mAP50-95(B)"]) for row in csv.DictReader(file)
                )
            self.assertEqual(report["selection"][name], best)
        chosen = (
            "candidate"
            if report["selection"]["candidate"] > report["selection"]["original"]
            else "original"
        )
        self.assertEqual(chosen, report["selection"]["choice"])
        for record in report["models"].values():
            for kind, totals in record["total"].items():
                for key in ("matches", "labels", "boxes", "missed_segments"):
                    self.assertEqual(
                        totals[key],
                        sum(view[kind][key] for view in record["views"].values()),
                    )
                for view in record["views"].values():
                    observation = view[kind]
                    state = [
                        {"H": True, "M": False, "-": None}[token]
                        for token in observation["timeline"]
                    ]
                    self.assertEqual(len(state), 60)
                    for key, value in summarize(state).items():
                        self.assertEqual(observation[key], value)

    def test_unscored_frames_break_detection_gaps(self):
        sequence = [True, False, False, None, False, True, True]
        result = summarize(sequence)
        self.assertEqual(result["labels"], 6)
        self.assertEqual(result["matches"], 3)
        self.assertEqual(result["longest_miss_samples"], 2)
        self.assertEqual(result["missed_segments"], 2)
        self.assertEqual(result["timeline"], "HMM-MHH")

    def test_uses_only_new_views_of_training_runs(self):
        clips = json.loads(MANIFEST.read_text())["clips"]
        training = {
            clip["run"]: clip["source"] for clip in clips if clip["split"] == "train"
        }
        extras = json.loads((ROOT / "candidate_sources.json").read_text())["clips"]
        self.assertEqual(len(extras), 10)
        for clip in extras:
            self.assertEqual(clip["split"], "train")
            self.assertEqual(clip["source"], training[clip["run"]])
            self.assertEqual(len(clip["members"]), 2)
        all_views = {(clip["run"], clip["camera"]) for clip in clips + extras}
        self.assertEqual(len(all_views), len(clips) + len(extras))
