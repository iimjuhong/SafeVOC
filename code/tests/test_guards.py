import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from safevoc.budget import BudgetStop, Ledger, usage_counts
from safevoc.data import open_evaluation
from safevoc.llm import DeepInfra, ExecutionStop, load_credential


class GuardTests(unittest.TestCase):
    def test_missing_lock_blocks_before_data_access(self):
        with tempfile.TemporaryDirectory() as directory:
            for cohort in ("test_main", "test_ext"):
                with self.subTest(cohort=cohort), self.assertRaisesRegex(ValueError, "평가 잠금"):
                    open_evaluation(None, directory, cohort)

    def test_plan_does_not_instantiate_api_or_request_credentials(self):
        with patch("safevoc.llm.load_credential", side_effect=AssertionError):
            with self.assertRaisesRegex(ExecutionStop, "계획 모드"):
                DeepInfra(None, None, None, None)

    def test_unsettled_attempt_counts_against_budget_and_cannot_be_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Ledger(Path(directory) / "calls.sqlite3", 10, [])
            self.assertIsNone(ledger.reserve("test", 7, {}))
            with self.assertRaises(BudgetStop):
                ledger.reserve("test", 7, {})
            with self.assertRaises(BudgetStop):
                ledger.reserve("test2", 4, {})
            ledger.finish("test", {"estimated_krw": None, "attempt_status": "timeout"})
            self.assertEqual(ledger.reserve("test", 7, {})["attempt_status"], "timeout")
            with self.assertRaises(BudgetStop):
                ledger.reserve("test2", 4, {})
            self.assertIsNone(ledger.reserve("test2", 3, {}))

    def test_reasoning_tokens_are_never_added_twice(self):
        payload = {"usage": {"prompt_tokens": 100, "completion_tokens": 35,
                             "prompt_tokens_details": {"cached_tokens": 70},
                             "completion_tokens_details": {"reasoning_tokens": 30}}}
        self.assertEqual(usage_counts(payload, {"completion_includes_reasoning": True})["generated_tokens"], 35)
        self.assertEqual(usage_counts(payload, {"completion_includes_reasoning": False})["generated_tokens"], 65)
        self.assertEqual(usage_counts(payload, {"completion_includes_reasoning": True})["cached_input_tokens"], 70)

    def test_post_pilot_blocks_when_complete_stage2_pushes_cost_over_cap(self):
        from safevoc.budget import post_pilot_preflight
        from safevoc.data import STAGE2_COHORT
        from safevoc.io import read_json

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            ledger = Ledger(folder / "calls.sqlite3", 50_000, [{"krw": 2_000}])
            path = folder / "post_pilot_budget.json"
            forecast = {"expected_by_phase_krw": {"validation": 20_000, "test_main": 5_000,
                                                   STAGE2_COHORT: 10_000},
                        "retry_rate_applied": .05, "one_attempt_reserve_krw": 100,
                        "worst_reference_krw": 95_000}
            passed = post_pilot_preflight(ledger, forecast, {}, path)
            self.assertEqual(passed["projected_total_krw"], 38_850)
            self.assertEqual(read_json(path)["state"], "ready")
            forecast["expected_by_phase_krw"][STAGE2_COHORT] = 25_000
            with self.assertRaisesRegex(BudgetStop, "54,600"):
                post_pilot_preflight(ledger, forecast, {}, path)
            blocked = read_json(path)
            self.assertEqual(blocked["remaining_by_phase_krw"][STAGE2_COHORT], 25_000)
            self.assertEqual(blocked["state"], "blocked")
            self.assertEqual(ledger.rows(), [])

    def test_usd_cap_is_floored_and_never_above_fixed_ceiling(self):
        from safevoc.budget import project_cap_krw

        cfg = {"budget": {"total_cap_KRW_including_tax_and_fees": 33_000, "krw_cap_rounding_unit": 1000,
                          "total_cap_USD_including_tax_and_fees": 25}}
        self.assertEqual(project_cap_krw(cfg, {"krw_per_usd": 1335.7}), 33_000)
        self.assertEqual(project_cap_krw(cfg, {"krw_per_usd": 1299}), 32_000)
        self.assertEqual(project_cap_krw(cfg, {"krw_per_usd": 1400}), 33_000)

    def test_cost_scenarios_discount_only_published_cached_prices(self):
        from safevoc.budget import cost_scenarios
        from safevoc.data import STAGE2_COHORT

        standard = {"input": 1.0, "output": 2.0, "cached_input": .2, "per_tokens": 1000}
        models = {"Kimi": {"price_snapshot": standard}, "Gemma": {"price_snapshot": {**standard, "cached_input": None}}}
        numbers = {"calls": 1, "input_tokens": 1000, "max_attempts_before_length_reruns": 2, "reserved_usd": 3}
        plan = {"pilot_cap": 10, "assumed_main_cap": 20,
                "stage2_condition_input_means": {family: [500, 500] for family in models},
                "phases": {STAGE2_COHORT: {family: numbers for family in models}}}
        stage2 = cost_scenarios(plan, models, realistic_output_tokens=0)["phases"][STAGE2_COHORT]
        self.assertEqual(stage2["realistic_usd"], {"0.0": 2.0, "0.5": 1.6, "0.7": 1.44})
        self.assertEqual(stage2["high_uncached_usd"], 6)

    def test_measurement_counts_only_reported_cache_and_uses_lock_condition(self):
        from types import SimpleNamespace
        from safevoc.data import STAGE2_COHORT
        from safevoc.execution import measured_preflight
        from safevoc.io import read_json

        methods = {"M04": {"family": "Kimi", "mean_input_tokens": 100},
                   "M06": {"family": "Kimi", "mean_input_tokens": 200}}
        prices = {"Kimi": {"price_snapshot": {"input": 1, "output": 1, "cached_input": .1, "per_tokens": 1000}}}
        rows = [{"phase": "pilot", "method_id": method, "odi": "one", "input_tokens_estimate": 100,
                 "tokens": {"input_tokens": 100, "generated_tokens": 10, "cached_input_tokens": cached}}
                for method, cached in (("M04", None), ("M06", 50))]
        plan = {"method_input_means": methods, "stage2_condition_input_means": {"Kimi": [100, 200]},
                "base_calls": {"pilot": 2, "validation": 62, "test_main": 146, "test_ext": 156, STAGE2_COHORT: 10}}
        config = {"retry": {"additional_attempts_total_per_request": 1, "allowed": []},
                  "budget": {"forecast_retry_rate_floor": .05}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "forecast.json"
            class SampleLedger:
                def rows(self):
                    return rows

                def balance(self):
                    return {"prior_and_held_krw": 100, "cap_krw": 33_000}

            api = SimpleNamespace(ledger=SampleLedger(), config=config, runtime={},
                                  fx={"krw_per_usd": 1000, "tax_rate": 0, "payment_fee_rate": 0})
            prompts = SimpleNamespace(methods=methods, models=prices)
            with patch("safevoc.execution.plan_calls", return_value=plan):
                locked = measured_preflight(None, prompts, api, 20, path, phases=(STAGE2_COHORT,),
                                           stage2_method="M04", stage2_remaining=10, announce=False)
                self.assertEqual(locked["remaining_by_phase_krw"][STAGE2_COHORT], 1100)
                candidate = measured_preflight(None, prompts, api, 20, path, phases=(STAGE2_COHORT,),
                                              stage2_remaining=10, announce=False)
            self.assertEqual(candidate["forecast"]["retry_rate_applied"], .05)
            self.assertEqual(candidate["forecast"]["by_phase_method"][STAGE2_COHORT]["M04"]["expected_krw"], 2100)
            self.assertEqual(read_json(path)["pilot_usage"]["by_method"]["M06"]["reported_cached_input_mean"], 50)
