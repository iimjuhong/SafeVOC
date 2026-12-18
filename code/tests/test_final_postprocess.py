import json
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "postprocess"))

from gemma_fence_strip import replay, strip_outer_fence
from stage2_signals import TAXONOMY, Taxonomy, compare_events, month_index, recommendation, symptom_groups, windows


class FinalPostprocessTests(unittest.TestCase):
    def test_fence_requires_a_complete_single_outer_block(self):
        self.assertEqual(strip_outer_fence('```json\r\n{"grade": 3}\r\n```'), '{"grade": 3}')
        self.assertEqual(strip_outer_fence("~~~~\n{}\n~~~~"), "{}")
        self.assertIsNone(strip_outer_fence("Explanation\n```json\n{}\n```"))
        self.assertIsNone(strip_outer_fence("```json\n{}\n~~~"))

    def test_fence_recovery_uses_existing_grade_and_evidence_validation(self):
        summary = "The car lost power."
        reply = {"grade": 3, "rule_code": "R3-EXAMPLE", "evidence_quote": "lost power", "uncertain": False}
        payload = {"choices": [{"message": {"content": "```json\n" + json.dumps(reply) + "\n```"}}]}
        attempt = {"finish_reason": "stop", "error_kind": "invalid_json", "raw_response": json.dumps(payload)}
        prediction = {"status": "parse_error"}
        recovered, outcome = replay(prediction, attempt, summary, {"R3-EXAMPLE": 3})
        self.assertEqual((outcome, recovered["sentinel"], recovered["evidence"]["status"]), ("reparsed", 3, "match"))
        self.assertEqual(replay(prediction, {**attempt, "finish_reason": "length"}, summary, {}),
                         (prediction, "not_eligible"))

    def test_taxonomy_quotes_and_suppresses_other_vehicle_and_hypotheses(self):
        source = Path(__file__).resolve().parents[2] / TAXONOMY
        payload = json.loads(source.read_text(encoding="utf-8"))
        taxonomy = Taxonomy(payload)
        self.assertEqual(taxonomy.match("A different car caught fire. This vehicle might catch fire. No ICCU failure."), {})
        text = "The 12V battery went dead, but the vehicle later lost power. The car caught fire."
        tagged = taxonomy.match(text)
        self.assertEqual(set(tagged), {"battery_12v_discharge", "propulsion_loss", "actual_fire"})
        for evidence in tagged.values():
            for hit in evidence:
                self.assertEqual(text[hit["start"]:hit["end"]], hit["quote"])
        self.assertEqual(symptom_groups({"components": "BRAKES, BRAKES"}, tagged),
                         [f"tag:{tag}" for tag in tagged])
        self.assertEqual(symptom_groups({"components": "BRAKES, BRAKES"}, {}), ["component:BRAKES"])

    def test_initial_month_and_immediate_condition(self):
        self.assertEqual(recommendation(5, 0, False, 5, True)["state"], "insufficient_data")
        self.assertEqual(recommendation(1, 0, True, 5, True)["level"], "review_recommended")
        self.assertEqual(recommendation(0, 0, False, 5, False)["state"], "no_high_risk_signal")

    def test_window_uses_received_month_and_preserves_raw_p_and_failures(self):
        source = Path(__file__).resolve().parents[2] / "deliverables/safevoc_poc_v1_1/stage2/SafeVOC_Stage2_Settings_r1.json"
        rules = json.loads(source.read_text(encoding="utf-8"))["recommendation"]
        month = month_index(date(2024, 4, 1))
        rows = {month: [
            {"odi": "1", "tags": {"actual_fire": []}, "methods": {"M02": {"sentinel": 4, "status": "valid"}}},
            {"odi": "2", "tags": {}, "methods": {"M02": {"sentinel": -1, "status": "parse_error"}}},
        ]}
        result = list(windows(rows, month, month + 3, "M02", [5], rules))
        self.assertEqual((result[0]["R"], result[0]["P"], result[0]["I"]), (1, 0, True))
        self.assertEqual(result[0]["recent_statuses"], {"valid": 1, "parse_error": 1})
        self.assertEqual((result[-1]["R"], result[-1]["P"], result[-1]["I"]), (0, 1, False))

    def test_same_month_late_cutoff_does_not_precede_the_event(self):
        scope = {"make": "EXAMPLE", "model": "CAR", "years": [2024]}
        event = {"event_id": "sample", "status": "verified", "date": "2024-04-10", "date_kind": "opened",
                 "scope": [scope], "source_url": None}
        results = compare_events({"events": [event]}, {"sample": {"tags": ["iccu"], "basis": "sample"}},
                                 {"EXAMPLE CAR 2024": {}}, ["M02"], [5],
                                 {("EXAMPLE CAR 2024", "tag:iccu", "M02", 5):
                                  {"cutoff": "2024-04-30", "month": "2024-04"}}, {})
        self.assertEqual(results[0]["lead_months"], 0)
        self.assertIs(results[0]["actually_precedes"], False)
