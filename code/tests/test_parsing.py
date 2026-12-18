import unittest

from safevoc.parsing import ParseError, evidence_check, inspect_output, load_output, supervised_output


class ParsingTest(unittest.TestCase):
    def test_json_failure_categories(self):
        for reply in ('{"grade":4', '```json\n{}\n```', '{"grade":1,"grade":4}', '{"grade":NaN}'):
            with self.subTest(reply=reply), self.assertRaises(ParseError):
                load_output(reply)
        self.assertEqual(inspect_output(load_output("[]"), "fake", {})["status"], "invalid_schema")

    def test_grade_boolean_vs_null_vs_missing(self):
        cases = [('{"grade":true}', -1), ('{"grade":null,"uncertain":true}', 0),
                 ('{"grade":4.0}', -1), ('{}', -1)]
        for reply, expected in cases:
            self.assertEqual(inspect_output(load_output(reply), "fake", {})["sentinel"], expected)

    def test_code_and_evidence_do_not_change_valid_grade(self):
        payload = load_output('{"grade":4,"rule_code":"R3-X","evidence_quote":"lost power","uncertain":false}')
        inspected = inspect_output(payload, "I Lost Power", {"R3-X": 3})
        self.assertEqual(inspected["sentinel"], 4)
        self.assertEqual(inspected["field_errors"], ["rule_code_grade_mismatch", "evidence_mismatch"])
        self.assertEqual(supervised_output(2)["evidence"]["status"], "not_applicable")

    def test_exact_case_spaces_newlines_and_empty(self):
        text = 'Power  loss\r\nwhile "driving".'
        self.assertTrue(evidence_check(text, 'loss\r\nwhile "driving"')["match"])
        for quote in ("power", "Power loss", "loss\nwhile", "Power ... driving"):
            self.assertFalse(evidence_check(text, quote)["match"])
        self.assertEqual(evidence_check(text, "")["status"], "missing")
        self.assertEqual(evidence_check(text, None)["status"], "missing")
        self.assertEqual(evidence_check(text, 3)["status"], "invalid_type")
