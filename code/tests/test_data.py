import tempfile
import unittest
from pathlib import Path

from safevoc.data import check_extension, check_splits
from safevoc.io import indexed_csv


def split_fixture():
    release = {"training_odi": ["001", "002"], "validation_odi": ["003"],
               "test_odi": ["004"], "rag_odi": ["002"]}
    sizes = {"train": 2, "validation": 1, "test_main": 1, "rag": 1}
    trace = {odi: {"effective_supervised_training": "Y" if odi in release["training_odi"] else "N",
                   "validation_eligible": "Y" if odi == "003" else "N",
                   "test_scoring_eligible": "Y" if odi == "004" else "N",
                   "classification_rag_eligible": "Y" if odi == "002" else "N",
                   "review_order": odi, "review_status": "확정", "reporter_risk_group": "",
                   "incident_text_group": f"event-{odi}", "current_role": "고정 예시" if odi == "001" else "기타"}
             for odi in ("001", "002", "003", "004")}
    return release, sizes, trace


class DataTest(unittest.TestCase):
    def test_preserves_bom_id_newline_and_quotes(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "test.csv"
            p.write_bytes(b'\xef\xbb\xbfodi_number,summary\r\n001,"line one\r\n""line two"""\r\n')
            self.assertEqual(indexed_csv(p, {"summary"})["001"]["summary"], 'line one\r\n"line two"')
            with p.open("ab") as file:
                file.write(b"001,repeated\r\n")
            with self.assertRaisesRegex(ValueError, "중복"):
                indexed_csv(p, {"summary"})

    def test_audit_uses_correct_fixed_set(self):
        self.assertEqual(check_splits(*split_fixture())["fixed"], ("001",))

    def test_id_overlap_and_incident_overlap(self):
        release, sizes, trace = split_fixture()
        release["test_odi"] = ["002"]
        trace["002"]["test_scoring_eligible"] = "Y"
        trace["004"]["test_scoring_eligible"] = "N"
        with self.assertRaisesRegex(ValueError, "교집합"):
            check_splits(release, sizes, trace)
        release, sizes, trace = split_fixture()
        trace["004"]["incident_text_group"] = trace["001"]["incident_text_group"]
        with self.assertRaisesRegex(ValueError, "사건"):
            check_splits(release, sizes, trace)

    def test_held_out_uncertain_and_quarantined_rows_are_rejected(self):
        release, sizes, trace = split_fixture()
        trace["004"]["review_status"] = "잠정"
        with self.assertRaisesRegex(ValueError, "비확정"):
            check_splits(release, sizes, trace)
        trace["004"]["review_status"] = "확정"
        trace["004"]["reporter_risk_group"] = "isolated"
        with self.assertRaisesRegex(ValueError, "격리"):
            check_splits(release, sizes, trace)

    def test_extension_disjointness_and_eligibility(self):
        splits = {"train": ("1",), "validation": ("2",), "test_main": ("3",)}
        rows = {str(i): {"odi_number": str(i), "ext_order": str(i-9), "cohort": "test_ext",
                         "gold_grade": str(i-9) if i < 14 else "", "gold_status": "확정" if i < 14 else "잠정",
                         "eligible_for_eval": "Y" if i < 14 else "N", "user_decision": "동의", "user_modified": "N",
                         "rubric_revision": "v1.1-r2", "rubric_sha256": "frozen"} for i in range(10, 15)}
        manifest = {"cohort": "test_ext", "total": 5, "eligible_confirmed": 4, "user_modified": 0,
                    "user_decisions": {"동의": 5}, "confirmed_grade_counts": {str(i): 1 for i in range(1, 5)}}
        groups = {odi: odi for odi in (*rows, "1", "2", "3")}
        raw = {odi: {"summary": f"synthetic {odi}"} for odi in groups}
        release = {"rubric_version": "v1.1", "rubric_revision": "20261203-r2", "rubric_sha256": "frozen"}
        protocol = {"cohort": "test_ext", "eligible": 4}
        self.assertEqual(check_extension(rows, manifest, groups, splits, raw, release, protocol)[0],
                         ("10", "11", "12", "13"))
        groups["14"] = groups["3"]
        with self.assertRaisesRegex(ValueError, "텍스트 집단"):
            check_extension(rows, manifest, groups, splits, raw, release, protocol)
        groups["14"] = "14"
        raw["14"] = raw["3"]
        with self.assertRaisesRegex(ValueError, "동일 원문"):
            check_extension(rows, manifest, groups, splits, raw, release, protocol)

    def test_kimi_registry_uses_k26_and_preserves_analysis_plan(self):
        from safevoc.data import prepare
        from safevoc.io import read_json

        prepared = prepare(Path(__file__).resolve().parents[2])
        original = read_json(prepared.root / prepared.config["data"]["analysis_plan"])
        baseline = {row["method_id"]: row for row in original["methods"]}
        active = {row["method_id"]: row for row in prepared.plan["methods"]}
        self.assertEqual(len(active), 15)
        for method in active:
            expected = baseline[method]
            if method in {"M04", "M05", "M06"}:
                self.assertNotEqual(expected["backend_id"], active[method]["backend_id"])
                expected = {**expected, "model": "Kimi-K2.6", "backend_id": "moonshotai/Kimi-K2.6"}
            self.assertEqual(active[method], expected)
