import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from safevoc.budget import Ledger
from safevoc.data import Query
from safevoc.llm import DeepInfra, InsufficientBalance


class PaymentRequired(Exception):
    status_code = 402


class FundingResumeTests(unittest.TestCase):
    def test_402_releases_reservation_and_same_request_can_resume(self):
        sdk = SimpleNamespace(APIConnectionError=ConnectionError, APIStatusError=PaymentRequired,
                              APITimeoutError=TimeoutError)
        with tempfile.TemporaryDirectory() as temp:
            api = DeepInfra.__new__(DeepInfra)
            api._key, api.source = "dummy-key", "secrets"
            api.config = {"provider": {"name": "mock"}, "generation": {"temperature": 0},
                          "retry": {"additional_attempts_total_per_request": 1, "allowed": []}}
            api.runtime = {"models": {"Kimi": {"max_output_tokens": 500, "context_tokens": 1000,
                                               "completion_includes_reasoning": True}}}
            api.prompts = SimpleNamespace(codes={"R1-FIXTURE": 1}, models={"Kimi": {"model_id": "dummy",
                          "price_snapshot": {"input": 1, "output": 1, "cached_input": None, "per_tokens": 1_000_000}}})
            api.fx = {"krw_per_usd": 1000, "tax_rate": 0, "payment_fee_rate": 0}
            api.ledger = Ledger(Path(temp) / "calls.sqlite3", 33_000, [])
            api.pilot_ids, api.generation = {"1"}, None
            api._client = Mock()
            payload = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
                {"grade": 1, "rule_code": "R1-FIXTURE", "evidence_quote": "fixture", "uncertain": False})}}],
                       "usage": {"prompt_tokens": 3, "completion_tokens": 4}}
            response = Mock(headers={}, http_response=Mock(status_code=200, text=json.dumps(payload)))
            response.http_response.json.return_value = payload
            perform = api._client.chat.completions.with_raw_response.create
            perform.side_effect = [PaymentRequired(), response]
            query = Query("1", "fixture")
            request = {"odi": "1", "messages": [{"role": "user", "content": query.summary}], "family": "Kimi",
                       "method_id": "M04", "prompt_sha256": "fixture", "input_tokens_estimate": 10}
            with patch.dict(sys.modules, {"openai": sdk}):
                with self.assertRaisesRegex(InsufficientBalance, "충전 후 같은 RUN_ID로 재개"):
                    api.call(request, query, "pilot", 20)
                self.assertEqual(api.ledger.rows(), [])
                self.assertEqual(api.ledger.balance()["prior_and_held_krw"], 0)
                result = api.call(request, query, "pilot", 20)
            self.assertEqual(result["prediction"]["status"], "valid")
            self.assertEqual(len(result["attempts"]), 1)
            with sqlite3.connect(api.ledger.path) as conn:
                funding = [json.loads(value) for (value,) in conn.execute("SELECT record FROM funding_stops")]
            self.assertEqual(len(funding), 1)
            self.assertEqual(funding[0]["http_status"], 402)
            self.assertEqual(funding[0]["attempt_id"], result["attempt_ids"][0])
