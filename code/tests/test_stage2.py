import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from sklearn.feature_extraction.text import TfidfVectorizer

from safevoc.budget import BudgetStop, Ledger
from safevoc.data import Query, STAGE2_COHORT
from safevoc.freeze import stage2_representatives
from safevoc.llm import DeepInfra, ExecutionStop
from safevoc.prompts import Prompts
from safevoc.stage2 import _plan_budget


class TemporalRetrievalTest(unittest.TestCase):
    def test_history_cutoff_and_cache_keep_same_day_future_and_missing_out(self):
        prompts = Prompts.__new__(Prompts)
        prompts.cache = {}
        prompts.top_k = 3
        prompts.rag_ids = ("1", "2", "3", "4", "5")
        prompts.fixed_ids = ("9",)
        prompts.rules_hash = "fixture"
        prompts.rubric_hash = "fixture"
        prompts.margin = 1.3
        prompts.tokenizer = SimpleNamespace(encode_ordinary=str.split)
        prompts.methods = {"M06": {"family": "Kimi", "condition": "few_shot_8_plus_rag_3"}}
        prompts.templates = {"few_shot_8_plus_rag_3": (
            "고정 참고 사례 8개:\n{{FIXED_EXAMPLES_8}}\n검색 참고 사례 3개:\n"
            "{{RETRIEVED_EXAMPLES_3}}\n{{SUMMARY}}")}
        documents = {str(i): f"losing power {word}" for i, word in
                     enumerate(("old", "same", "future", "unknown", "older"), 1)}
        documents["9"] = "fixed reference"
        prompts.examples = {odi: SimpleNamespace(query=Query(odi, summary),
                            model_example=lambda s=summary: {"summary": s}) for odi, summary in documents.items()}
        prompts.vectorizer = TfidfVectorizer()
        prompts.pool = prompts.vectorizer.fit_transform([documents[odi] for odi in prompts.rag_ids])
        dates = {"1": date(2020, 1, 2), "2": date(2020, 1, 3), "3": date(2020, 1, 4),
                 "4": None, "5": date(2020, 1, 1), "9": date(2019, 1, 1)}
        query = Query("20", "Synthetic complaint: losing power.")
        request = prompts.build_stage2("M06", query, date(2020, 1, 3), dates)
        self.assertEqual({row["odi"] for row in request["neighbors"]}, {"1", "5"})
        self.assertEqual(request["fixed_ids"], ["9"])
        self.assertIn("검색 참고 사례 2개", request["messages"][0]["content"])
        self.assertNotIn("losing power future", request["messages"][0]["content"])
        self.assertEqual(request["messages"][1]["content"], query.summary)
        missing = prompts.build_stage2("M06", query, None, dates)
        self.assertEqual(missing["neighbors"], [])
        self.assertIn("검색 참고 사례 0개", missing["messages"][0]["content"])
        later = prompts.build_stage2("M06", query, date(2020, 1, 4), dates)
        self.assertEqual({row["odi"] for row in later["neighbors"]}, {"1", "2", "5"})


class Stage2GuardTest(unittest.TestCase):
    def test_stage2_uses_exactly_the_two_global_stage1_representatives(self):
        from safevoc.metrics import representatives

        plan = {"comparison_policy": {"LLM_pool": ["M04", "M07", "M09"], "baseline_pool": ["M01", "M02"]}}
        scores = {"M04": .8, "M07": .8 + 1e-13, "M09": .1, "M01": .2, "M02": .3}
        self.assertEqual(stage2_representatives(representatives(plan, scores)), {"baseline": "M02", "llm": "M04"})

    def test_full_budget_reserves_retry_and_skips_already_finished_request(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = Ledger(Path(temp) / "calls.sqlite3", 100, [])
            price = {"input": 1, "output": 2, "cached_input": 0, "per_tokens": 1000}
            api = SimpleNamespace(ledger=ledger, config={"retry": {"additional_attempts_total_per_request": 1, "allowed": []}},
                                  runtime={"models": {"Kimi": {"max_output_tokens": 80, "context_tokens": 1000}}},
                                  fx={"krw_per_usd": 1000, "tax_rate": 0, "payment_fee_rate": 0},
                                  prompts=SimpleNamespace(models={"Kimi": {"price_snapshot": price}}))
            requests = [{"method_id": "M06", "odi": odi, "family": "Kimi", "input_tokens_estimate": 15,
                         "prompt_sha256": odi} for odi in ("1", "2")]
            budget = _plan_budget(api, requests, 5)["M06"]
            self.assertEqual(budget["remaining_attempts"], 4)
            self.assertEqual(budget["reserve_krw"], 100)
            ledger.check_remaining(100)
            with self.assertRaises(BudgetStop):
                ledger.check_remaining(100.01)
            ledger.reserve("complete-fixture", 25, {"phase": STAGE2_COHORT, "method_id": "M06", "odi": "1",
                                                   "prompt_sha256": "1", "max_tokens": 5, "attempt": 1})
            with self.assertRaises(ExecutionStop):
                _plan_budget(api, requests, 5)
            ledger.finish("complete-fixture", {"estimated_krw": 20, "attempt_status": "response"})
            self.assertEqual(_plan_budget(api, requests, 5)["M06"]["reserve_krw"], 50)

    def test_api_gate_requires_approved_full_plan(self):
        api = DeepInfra.__new__(DeepInfra)
        api._stage2_plan = None
        query = Query("1", "synthetic")
        request = {"odi": "1", "messages": [{"role": "user", "content": "synthetic"}]}
        with self.assertRaisesRegex(ValueError, "사전 점검"):
            api.call(request, query, STAGE2_COHORT, 80)


class VehicleCheckpointTests(unittest.TestCase):
    def test_checkpoint_contains_only_completed_vehicles_and_reuses_them_on_resume(self):
        from unittest.mock import patch
        from safevoc.io import read_json, value_hash, write_json
        from safevoc.llm import InsufficientBalance
        from safevoc.parsing import supervised_output
        from safevoc.stage2 import Case, run_stage2

        lock = {"selected": {"llm": "M04", "baseline": "M01"}, "hash": "lock"}
        lock["stage2_selected"] = lock["selected"]
        budget = {"total_cap_KRW_including_tax_and_fees": 33000, "total_cap_USD_including_tax_and_fees": 25}
        settings = {"representatives": {"LLM_representatives": 1, "baseline_representatives": 1,
                                        "baseline_pool": ["M01"], "inference_scope": {"same_full_scope_for_both": True,
                                        "expected_unique_odi": 3, "vehicle_order": ["DEMO-A", "DEMO-B"]}},
                    "budget": {"total_KRW_including_taxes_and_fees": 33000, "total_USD_including_taxes_and_fees": 25},
                    "retrospective": {"retrieval_date_rule": "candidate.date_received < query.date_received",
                                      "retrieval_top_k": 3}}
        cases = {odi: Case(Query(odi, "synthetic"), None, [{"model": model}]) for odi, model in
                 [("2", "DEMO-B"), ("1", "DEMO-A"), ("3", "DEMO-B")]}
        prompts = SimpleNamespace(top_k=3, build_stage2=lambda method, query, *_: {
            "odi": query.odi, "method_id": method, "neighbors": [], "fixed_ids": [], "prompt_sha256": query.odi})
        finished = {"prediction": supervised_output(2), "attempt_ids": [], "attempts": [], "budget_stop": None}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            prepared = SimpleNamespace(root=folder, config={"budget": budget}, hashes={"manifest.json": "manifest"})
            runtime = {"fixture": True}
            lock["generation"] = {"cap": 10, "runtime_sha256": value_hash(runtime)}
            write_json(folder / "code/signals.json", {})
            api = SimpleNamespace(run_dir=folder, runtime=runtime, ledger=SimpleNamespace(rows=lambda: []),
                                  authorize_stage2=lambda *_: None)
            calls = []

            def invoke(request, *_):
                calls.append(request["odi"])
                if calls == ["1", "2", "3"]:
                    raise InsufficientBalance()
                return finished

            api.call = invoke
            with patch("safevoc.stage2.verify_lock", return_value=lock), \
                 patch("safevoc.stage2._stage1_gate", side_effect=lambda *_: read_json(folder / "predictions.json")
                       if (folder / "predictions.json").is_file() else {}), \
                 patch("safevoc.stage2.ready_collection", return_value=(settings, {})), \
                 patch("safevoc.stage2.collection_manifest_path", return_value=Path("manifest.json")), \
                 patch("safevoc.stage2._read_cases", return_value=(cases, {}, {"unique": 3})), \
                 patch("safevoc.stage2.projected_stage2_count", return_value=3), \
                 patch("safevoc.stage2._plan_budget", return_value={"M04": {"remaining_cases": 3, "single_reserve_krw": 1}}), \
                 patch("safevoc.stage2.measured_preflight"), \
                 patch("safevoc.stage2._local_classifier", return_value=lambda _: 1):
                partial = run_stage2(prepared, prompts, api, None, folder)
                self.assertEqual(partial["completed_vehicles"], ["DEMO-A"])
                self.assertEqual(partial["saved_cases"], 1)
                final = run_stage2(prepared, prompts, api, None, folder)
            self.assertEqual(calls, ["1", "2", "3", "2", "3"])
            self.assertEqual(final["completed_vehicles"], ["DEMO-A", "DEMO-B"])
            stored = read_json(folder / "predictions.json")["stage2"]["records"]
            self.assertTrue(all(set(row["methods"]) == {"M04", "M01"} for row in stored))
            self.assertEqual(len(read_json(folder / "signals.json")["agreement"]), 1)
