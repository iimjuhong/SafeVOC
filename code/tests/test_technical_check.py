import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from safevoc.data import SETTINGS
from safevoc.io import read_json, write_json
from safevoc.llm import reasoning_parameters
from safevoc.technical_check import (TECH_COST_SOURCE, _usage_summary, probe_requests,
                                     run_technical_check, verify_check)


class TechnicalCheckTests(unittest.TestCase):
    def test_response_keeps_usage_and_drops_grade(self):
        payload = {"choices": [{"finish_reason": "stop", "message": {"content": "grade marker"}}],
                   "usage": {"prompt_tokens": 22, "completion_tokens": 5,
                             "completion_tokens_details": {"reasoning_tokens": 0}}}
        result = _usage_summary(payload, 200, 1024)
        self.assertEqual(result["technical_reasoning_mode"], "reported_zero_reasoning")
        self.assertEqual(result["completion_tokens"], 5)
        self.assertNotIn("grade marker", str(result))
        self.assertIsNone(_usage_summary({"usage": {"completion_tokens": 5}}, 200, 1024)["reasoning_tokens"])
        self.assertFalse(_usage_summary({}, 400, 1024, "output_or_context_limit_error")["max_tokens_request_accepted"])

    def test_exactly_four_requests_on_rerun_and_separate_expense(self):
        families = ["Kimi", "DeepSeek", "Qwen", "Gemma"]
        model_rows = [
            {"family": family, "model_id": family, "price_snapshot": {
             "per_tokens": 1000000, "input": 1, "output": 1, "cached_input": None}}
            for family in families]
        config = {"models": model_rows, "generation": {"pilot_max_tokens": 1024,
                  "reasoning": {"reasoning_effort": "none", "default_only_when_provider_cannot_disable": True}},
                  "budget": {"total_cap_KRW_including_tax_and_fees": 33000, "total_cap_USD_including_tax_and_fees": 25, "krw_cap_rounding_unit": 1000}}
        prepared = SimpleNamespace(config=config, hashes={SETTINGS.as_posix(): "sha"})
        prompts = SimpleNamespace(models={row["family"]: row for row in model_rows})
        requests = {family: {"input_tokens_estimate": 30, "prompt_sha256": "sha-prompt"} for family in families}
        models = {family: {"context_tokens": 8000, "max_output_tokens": None, "completion_includes_reasoning": None,
                           "max_tokens_includes_billable_generation": None} for family in families}
        runtime = {"models": models, "krw_per_usd": 1319.6, "exchange_date": "2026-12-11",
                   "exchange_source": "fixture", "payment_fee_rate": 0.013, "tax_rate": 0.1,
                   "pricing_checked_on": "2026-12-11", "pricing_terms_source": "fixture", "prior_costs": []}
        good = _usage_summary({"usage": {"prompt_tokens": 22, "completion_tokens": 5,
                                        "reasoning_tokens": 0}}, 200, 1024)
        rejected = _usage_summary({}, 422, 1024, "unsupported_reasoning_control")
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            path = run_dir / "billing_runtime.json"
            write_json(path, runtime)
            with patch("safevoc.technical_check.probe_requests", return_value=requests), \
                    patch("safevoc.technical_check.load_credential", return_value=("fake", "secrets")) as credential, \
                    patch("safevoc.technical_check.make_client", return_value=MagicMock()), \
                    patch("safevoc.technical_check._perform", side_effect=[good, good, good, rejected]) as perform:
                run_technical_check(prepared, prompts, run_dir, path, enabled=True)
                run_technical_check(prepared, prompts, run_dir, path, enabled=True)
                self.assertEqual(perform.call_count, 4)
                credential.assert_called_once()
            updated = read_json(path)
            verify_check(prepared, updated, run_dir)
            self.assertEqual(len(updated["prior_costs"]), 4)
            self.assertTrue(all(row["source"] == TECH_COST_SOURCE for row in updated["prior_costs"]))
            self.assertIsNone(updated["models"]["Kimi"]["max_output_tokens"])
            self.assertEqual(reasoning_parameters(config, updated["models"], "Kimi"), {"reasoning_effort": "none"})
            self.assertEqual(reasoning_parameters(config, updated["models"], "Gemma"), {})
