import unittest

from safevoc.metrics import best, classification, paired


class MetricsTest(unittest.TestCase):
    def test_failure_columns_and_safety_denominators(self):
        result = classification([1, 2, 3, 4, 4, 4], [4, 0, -1, 3, 4, 1])
        self.assertEqual([sum(row) for row in result["confusion"]["counts"]], [1, 1, 1, 3])
        self.assertEqual(result["confusion"]["counts"][1][-2], 1)
        self.assertEqual(result["confusion"]["counts"][2][-1], 1)
        self.assertAlmostEqual(result["macro_f1"], 0.1)
        self.assertEqual(result["recall_grade4"]["hits"], 1)
        self.assertEqual(result["recall_high_risk"]["hits"], 2)
        self.assertEqual(result["recall_high_risk"]["n"], 4)
        self.assertEqual(result["high_risk_false_alarm"]["value"], 0.5)
        self.assertAlmostEqual(result["recall_grade4"]["ci95"][0], 0.0614919447)

    def test_paired_identical_draws_cancel(self):
        gold = [1, 1, 2, 2, 3, 3, 4, 4]
        pred = [1, 2, 2, -1, 3, 0, 4, 1]
        result = paired(gold, {"a": pred, "b": pred}, [("a", "b")], seed=42, resamples=200)
        self.assertEqual(result["differences"][0]["ci95"], [0., 0.])
        self.assertEqual(result["methods"]["a"], result["methods"]["b"])

    def test_rounding_does_not_decide_a_representative(self):
        self.assertEqual(best({"M01": .5, "M02": .5 + 5e-13}), "M01")
        self.assertEqual(best({"M01": .5, "M02": .5 + 2e-12}), "M02")
