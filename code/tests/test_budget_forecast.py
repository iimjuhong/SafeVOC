import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from safevoc.budget_forecast import build_budget_forecast, format_budget_forecast
from safevoc.data import STAGE2_COHORT
from safevoc.io import write_json


class BudgetForecastTests(unittest.TestCase):
    def test_table_reconciles_technical_cost_and_does_not_guess_missing_fx(self):
        prepared = SimpleNamespace(config={"generation": {"pilot_max_tokens": 10},
                                           "budget": {"total_cap_USD_including_tax_and_fees": 25,
                                                      "total_cap_KRW_including_tax_and_fees": 33000,
                                                      "krw_cap_rounding_unit": 1000}})
        price = {"input": 10, "output": 1, "cached_input": 2, "per_tokens": 1000}
        prompts = SimpleNamespace(models={"Kimi": {"price_snapshot": price}})
        plan = {"pilot_cap": 10, "assumed_main_cap": 20, "stage2_condition_input_means": {"Kimi": [500]},
                "phases": {STAGE2_COHORT: {"Kimi": {"calls": 4, "input_tokens": 2000,
                           "max_attempts_before_length_reruns": 8, "reserved_usd": 45}}}}
        request = {"Kimi": {"input_tokens_estimate": 100}}
        with TemporaryDirectory() as directory, patch("safevoc.budget_forecast.probe_requests", return_value=request):
            path = Path(directory) / "billing_runtime.json"
            missing = build_budget_forecast(prepared, prompts, plan, path)
            self.assertIsNone(missing["rows"][0]["total_under_target"])
            self.assertIsNone(missing["rows"][0]["total_krw_with_tax_and_fee"])
            self.assertAlmostEqual(missing["rows"][0]["deepinfra_usd"], 22.034)

            write_json(path, {"krw_per_usd": 1000, "exchange_date": "2026-12-16", "exchange_source": "fixture",
                              "payment_fee_rate": 0, "tax_rate": .2,
                              "prior_costs": [{"id": "technical_check:Kimi", "type": "technical_check", "krw": 1200}]})
            report = build_budget_forecast(prepared, prompts, plan, path)
            self.assertEqual(report["technical_check"]["pending_reserve_usd"], 0)
            self.assertAlmostEqual(report["rows"][0]["deepinfra_usd"], 22.024)
            self.assertAlmostEqual(report["rows"][0]["total_usd_with_tax_and_fee"], 26.4288)
            self.assertEqual([row["total_under_target"] for row in report["rows"]], [False, True, True])
            self.assertIn("| 할인 없음 | $22.02 | $26.43 · 약 26,429원 · 초과 |", format_budget_forecast(report))
            self.assertEqual(report["total"]["high_uncached_usd"], 45)
