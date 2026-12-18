import unittest
from pathlib import Path

from build_page_data import build_page_data
from safevoc.data import prepare


class PageDataTest(unittest.TestCase):
    def test_v0_series_matches_every_month_in_existing_draft(self):
        root = Path(__file__).resolve().parents[2]
        result = build_page_data(prepare(root), "test-technical-only")
        series = result["monthly_v0"]
        self.assertTrue(series["draft_months_match"])
        self.assertEqual(series["totals"], [409, 259])
        self.assertEqual((series["months"][0][0], series["months"][-1][0]), ("2022-01", "2026-11"))
        self.assertEqual(len(series["months"]), 59)
        self.assertEqual(result["vehicles"]["total"], 1061)
