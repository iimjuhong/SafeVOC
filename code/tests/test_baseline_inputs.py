import unittest
from types import SimpleNamespace

from safevoc.baseline_inputs import baseline_inputs, matching_baseline_inputs
from safevoc.io import value_hash


class BaselineInputsTests(unittest.TestCase):
    def setUp(self):
        query = SimpleNamespace(odi="1", summary="synthetic training complaint")
        self.prepared = SimpleNamespace(
            config={"data": {"raw_csv": "data/raw.csv", "root": "data"},
                    "supervised_initial_values": {"tfidf_lr": {"min_df": 1}, "bert": {"seeds": [42]}},
                    "budget": {"old_value": 33000}},
            protocol={"svm_C_candidates": [1]}, release={"aligned_train": "data/train.csv"},
            hashes={"data/raw.csv": "raw", "data/train.csv": "train", "code/DECISIONS.md": "old",
                    "data/v1_1_review/SafeVOC_Development_50_v1_1_Compatibility.csv": "labels"},
            train=[SimpleNamespace(query=query, grade=3)],
            validation=[SimpleNamespace(odi="2", summary="synthetic validation complaint")], validation_gold={"2": 2})

    def test_new_contract_ignores_budget_and_decisions_but_rejects_label_change(self):
        inputs = {"training_inputs_sha256": value_hash(baseline_inputs(self.prepared))}
        updated = SimpleNamespace(**vars(self.prepared))
        updated.config = {**updated.config, "budget": {"new_value": 10000}}
        updated.hashes = {**updated.hashes, "code/DECISIONS.md": "new"}
        self.assertTrue(matching_baseline_inputs(updated, inputs, False))
        updated.validation_gold = {"2": 4}
        self.assertFalse(matching_baseline_inputs(updated, inputs, True))

    def test_legacy_cache_requires_the_original_full_match(self):
        self.assertFalse(matching_baseline_inputs(self.prepared, {}, False))
        self.assertTrue(matching_baseline_inputs(self.prepared, {}, True))
