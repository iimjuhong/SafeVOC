import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from safevoc.execution import pilot_timing_estimate
from safevoc.operating_points import (choose_operating_point, daily_scenarios, flags_for,
                                     freeze_operating_point, operating_metrics, threshold_for)
from safevoc.parsing import no_output, supervised_output


class OperatingPointTests(unittest.TestCase):
    def test_b_flags_uncertainty_and_failures(self):
        predictions = [supervised_output(1), {**supervised_output(2), "uncertain": True},
                       {**no_output("abstain", llm=True), "sentinel": 0},
                       no_output("parse_error", llm=True), supervised_output(4)]
        self.assertEqual(flags_for(predictions, "A"), [False, False, False, False, True])
        self.assertEqual(flags_for(predictions, "B"), [False, True, True, True, True])
        with self.assertRaises(ValueError):
            flags_for([no_output("not_executed", llm=True)], "B")

    def test_maximum_inclusive_validation_threshold_is_not_fit_on_test(self):
        cap = threshold_for([4, 2, 4, 3], [0.7, 0.8, 0.6, 0.9])
        self.assertEqual(cap, 0.6)
        predictions = [supervised_output(3), supervised_output(4)]
        self.assertEqual(flags_for(predictions, "S", scores=[0.59, 0.6], threshold=cap), [False, True])
        self.assertIsNone(threshold_for([1, 2], [0.2, 0.8]))

    def test_selection_ties_and_fallback(self):
        gold = [4, 4, 3, 1]
        full = operating_metrics(gold, [True, True, False, False])
        miss = operating_metrics(gold, [True, False, False, False])
        crowded = operating_metrics(gold, [True, True, False, True])
        choices = {"M01:S": full, "M02:A": full, "M01:A": full, "M03:A": crowded}
        self.assertEqual(choose_operating_point(choices),
                         {"method_id": "M01", "rule": "A", "validation_grade4_100_percent": True})
        fallback = choose_operating_point({"M01:A": miss, "M02:S": operating_metrics(gold, [False] * 4)})
        self.assertEqual(fallback, {"method_id": "M01", "rule": "A", "validation_grade4_100_percent": False})

    def test_wilson_and_daily_scenario(self):
        self.assertAlmostEqual(operating_metrics([4] * 25, [True] * 25)["grade4_recall"]["ci95"][0], 0.8668, places=4)
        sample = operating_metrics([4, 3, 2, 1], [True, False, True, False])
        self.assertEqual(sample["grade4_recall"]["hits"], 1)
        self.assertEqual(sample["false_alarm_rate"]["value"], 0.5)
        self.assertEqual(sample["reviews_per_100"], 50)
        self.assertEqual([row["expected_reviews_per_day"] for row in daily_scenarios(sample)["rows"]],
                         [50, 50, 50, 500, 500, 500])
        self.assertIsNone(daily_scenarios(None)["rows"][0]["expected_reviews_per_day"])

    def test_operating_point_cannot_be_fitted_after_test_started(self):
        from types import SimpleNamespace

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "evaluation_progress.json").touch()
            with patch("safevoc.operating_points.verify_lock", return_value={"hash": "lock", "validation_sha256": "val"}), \
                    patch("safevoc.operating_points.verify_addendum", return_value="plan"), \
                    patch("safevoc.operating_points.local_scores") as score:
                with self.assertRaisesRegex(ValueError, "평가 전에"):
                    freeze_operating_point(SimpleNamespace(root=run_dir), None, None, run_dir)
                score.assert_not_called()

    def test_timing_uses_actual_pilot_attempts_by_family(self):
        pilot = {"cases": [{"observations": [{"attempt_id": "a"}, {"attempt_id": "b"}]}]}
        calls = [{"phase": "pilot", "family": "fake", "attempt_id": key, "elapsed_seconds": seconds}
                 for key, seconds in [("a", 7), ("b", 5)]]
        plan = {"phases": {"pilot": {"fake": {"calls": 1}}, "stage2_full": {"fake": {"calls": 60}}}}
        report = pilot_timing_estimate(pilot, calls, plan)
        self.assertEqual(report["pilot_api_minutes"], 0.2)
        self.assertEqual(report["estimated_api_minutes"]["stage2_full"], 12)
