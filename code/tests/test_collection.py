import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse

from safevoc.collection import collect, collection_manifest_path, received_date, targets, verify_collection, visible_summary
from safevoc.io import file_hash, indexed_csv


def settings_fixture():
    return {"collection": {"API": "https://example.invalid/complaints/complaintsByVehicle",
                           "additional_vehicle_years": [
                               {"make": "KIA", "model": "EV6", "year": 2022},
                               {"make": "HYUNDAI", "model": "IONIQ 6", "year": 2023},
                               {"make": "GENESIS", "model": "GV60", "year": 2023}]}}


def mock_body(odi, summary, filed):
    return json.dumps({"count": 1, "results": [{"odiNumber": odi, "summary": summary,
                       "dateComplaintFiled": filed, "dateOfIncident": "2021-01-01",
                       "components": ["BRAKES", "ELECTRICAL"]}]}, indent=2).encode()


class CollectionTest(unittest.TestCase):
    def test_exact_body_csv_and_metadata_only_output(self):
        with tempfile.TemporaryDirectory() as temp:
            config = {"data": {"root": "synthetic"}}
            path = Path(temp) / collection_manifest_path(config)
            settings = settings_fixture()
            private = 'INVENTED PRIVACY MARKER\n"multiline"'
            supplied = {}
            def fake(url):
                params = parse_qs(urlparse(url).query)
                body = mock_body(len(supplied)+1, private, "2022-04-05T12:00:00")
                supplied[params["model"][0]] = body
                return 200, body
            manifest = collect(settings, path.parent, fetch=fake)
            self.assertEqual(set(supplied), {"EV6", "IONIQ 6", "GV60"})
            verify_collection(temp, config, settings, expected_sha256=file_hash(path))
            for vehicle in targets(settings):
                item = manifest["vehicles"][vehicle.key]
                self.assertEqual((path.parent / item["raw"]["path"]).read_bytes(), supplied[vehicle.model])
                records = indexed_csv(path.parent / item["csv"]["path"], {"components", "summary"})
                self.assertEqual(next(iter(records.values()))["components"], "BRAKES, ELECTRICAL")
                self.assertEqual(next(iter(records.values()))["summary"], private)
            displayed = visible_summary(settings, manifest)
            self.assertNotIn("INVENTED PRIVACY MARKER", json.dumps(displayed))
            self.assertEqual(displayed["EV6 2022"]["received_start"], "2022-04-05")
            self.assertEqual(visible_summary(settings, manifest, counts_only=True)["EV6 2022"], {"count": 1})
            self.assertEqual(visible_summary(settings, None, counts_only=True)["EV6 2022"], {"count": None})
            item = manifest["vehicles"][targets(settings)[0].key]
            item["count"] = private
            item["csv"]["sha256"] = private
            self.assertNotIn("INVENTED PRIVACY MARKER", json.dumps(visible_summary(settings, manifest)))

    def test_network_failure_gets_exactly_one_retry_and_stops_other_vehicles(self):
        with tempfile.TemporaryDirectory() as temp:
            config = {"data": {"root": "synthetic"}}
            path = Path(temp) / collection_manifest_path(config)
            settings = settings_fixture()
            requests = []

            def fake(url):
                requests.append(url)
                raise URLError(TimeoutError("synthetic"))

            manifest = collect(settings, path.parent, fetch=fake)
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0], requests[1])
            self.assertEqual(manifest["state"], "stopped_after_retry")
            self.assertEqual(manifest["failure_reason"], "request_timeout")
            with self.assertRaisesRegex(ValueError, "대상 범위"):
                verify_collection(temp, config, settings, expected_sha256=file_hash(path))

    def test_retry_recovery_and_nonretriable_incomplete_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = settings_fixture()
            requests = []

            def fake(url):
                requests.append(url)
                if len(requests) == 1:
                    return 503, b"synthetic retry"
                if len(requests) == 2:
                    return 200, mock_body(1, "synthetic", "2022-01-01")
                return 200, b'{"count":2,"results":[]}'

            manifest = collect(settings, temp, fetch=fake)
            self.assertEqual(len(requests), 4)
            self.assertEqual(requests[0], requests[1])
            self.assertEqual(manifest["state"], "incomplete")
            self.assertEqual([row["failure_count"] for row in manifest["vehicles"].values()], [0, 1, 1])
            self.assertTrue(manifest["vehicles"]["kia_ev6_2022"]["response_sha256"])

    def test_receipt_dates_do_not_fall_back_to_incident(self):
        self.assertEqual(received_date("1/2/2026").isoformat(), "2026-01-02")
        self.assertEqual(received_date("01/02/2026").isoformat(), "2026-01-02")
        self.assertIsNone(received_date("02/30/2026"))
        self.assertIsNone(received_date("20260101"))
        self.assertIsNone(received_date("2026-02-30"))
