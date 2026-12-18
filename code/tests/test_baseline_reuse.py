import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from safevoc.baseline_reuse import (FIRST_SUBMISSION_LOCK_SHA256, check_bert_validation,
                                    load_first_submission_predictions)
from safevoc.bert import BertRuns
from safevoc.io import file_hash, read_json, write_json
from safevoc.parsing import supervised_output


class BaselineReuseTests(unittest.TestCase):
    def test_bert_cpu_fallback_matches_and_records_attempted_devices(self):
        bert = BertRuns(None, {}, {42: [2] * 31}, {"window": {}}, torch.device("cuda"))
        gpu = {"device": "cuda", "match": False, "matches_by_seed": {"42": 30}}
        cpu = {"device": "cpu", "match": True, "matches_by_seed": {"42": 31}}
        with tempfile.TemporaryDirectory() as tmp, patch("safevoc.bert.window_inputs", return_value=[]), \
                patch("safevoc.baseline_reuse._bert_validation_matches", side_effect=[gpu, cpu]):
            path = Path(tmp) / "bert_validation.json"
            selected, check = check_bert_validation(bert, [SimpleNamespace(summary="fixture")] * 31, path)
            self.assertEqual(selected.device.type, "cpu")
            self.assertEqual(check, {"validation_count": 31, "accepted_device": "cpu", "attempts": [gpu, cpu]})
            self.assertEqual(read_json(path), check)

    def test_cpu_mismatch_stops_with_record(self):
        bert = BertRuns(None, {}, {42: [2]}, {"window": {}}, torch.device("cpu"))
        cpu = {"device": "cpu", "match": False, "matches_by_seed": {"42": 0}}
        with tempfile.TemporaryDirectory() as tmp, patch("safevoc.bert.window_inputs", return_value=[]), \
                patch("safevoc.baseline_reuse._bert_validation_matches", return_value=cpu) as compare:
            path = Path(tmp) / "bert_validation.json"
            with self.assertRaisesRegex(ValueError, "CPU 검증"):
                check_bert_validation(bert, [SimpleNamespace(summary="fixture")], path)
            compare.assert_called_once()
            self.assertIsNone(read_json(path)["accepted_device"])

    def test_archive_uses_only_local_predictions_and_rejects_changed_bytes(self):
        prepared = SimpleNamespace(splits={"test_main": ["1"], "test_ext": ["2"]},
                                   config={"supervised_initial_values": {"bert": {"supplemental_seeds": [17, 2026]}}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "baselines-20261204" / "predictions.json"
            rows = [{"cohort": cohort, "odi": odi, "summary": "fixture", "gold_grade": 3,
                     "methods": {"M01": supervised_output(2), "M02": supervised_output(3),
                                 "M03": supervised_output(4), "M04": supervised_output(1)},
                     "bert_supplement": {"17": supervised_output(3), "2026": supervised_output(4)}}
                    for cohort, odi in (("test_main", "1"), ("test_ext", "2"))]
            write_json(path, {"stage": 1, "execution_id": "baselines-20261204", "records": rows})
            digest = file_hash(path)
            lock = {"effective": {"baseline_reuse": {"source_execution_id": "baselines-20261204",
                    "source_partial_lock_sha256": FIRST_SUBMISSION_LOCK_SHA256, "source_predictions_sha256": digest}}}
            queries = {"test_main": {"1": "fixture"}, "test_ext": {"2": "fixture"}}
            gold = {"1": 3, "2": 3}
            with patch("safevoc.baseline_reuse.FIRST_SUBMISSION_PREDICTIONS_SHA256", digest):
                imported = load_first_submission_predictions(prepared, root / "paid", lock, queries, gold)
                self.assertEqual(set(imported["1"]["methods"]), {"M01", "M02", "M03"})
                self.assertEqual(imported["2"]["bert_supplement"], rows[1]["bert_supplement"])
                path.write_bytes(path.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "평가 예측 해시"):
                    load_first_submission_predictions(prepared, root / "paid", lock, queries, gold)
