"""Create a private E-GMP snapshot and report only collection metadata."""
import csv
import json
import re
import socket
import ssl
from http.client import HTTPException
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .data import SETTINGS, require
from .io import file_hash, now, read_json, write_json

MANIFEST_NAME = "collection_manifest.json"
NETWORK_FAILURES = (OSError, HTTPException)
RETRY_HTTP_STATUS = {408, 429, 500, 502, 503, 504}
CSV_FIELDS = ("odi_number", "date_received", "date_incident", "summary", "components",
              "make", "model", "model_year", "source_url", "collected_on")


@dataclass(frozen=True)
class Vehicle:
    make: str
    model: str
    year: int

    @property
    def key(self):
        return f"{self.make.lower()}_{self.model.lower().replace(' ', '_')}_{self.year}"

    @property
    def label(self):
        return f"{self.model} {self.year}"

    def url(self, endpoint):
        return endpoint + "?" + urlencode({"make": self.make, "model": self.model, "modelYear": self.year})


def stage2_settings_path(root, config=None):
    config = config if config is not None else read_json(Path(root) / SETTINGS)
    return Path(root) / config["stage2_settings_file"]


def collection_manifest_path(config):
    return Path(config["data"]["root"]) / "stage2_data" / MANIFEST_NAME


def targets(settings):
    return tuple(Vehicle(item["make"], item["model"], item["year"])
                 for item in settings["collection"]["additional_vehicle_years"])


def received_date(value):
    """Normalize NHTSA US dates and ISO dates without substituting missing values."""
    if not isinstance(value, str):
        return None
    try:
        if re.fullmatch(r"[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}", value):
            month, day, year = map(int, value.split("/"))
            return date(year, month, day)
        if len(value) < 10:
            return None
        day = date.fromisoformat(value[:10])
        if day.isoformat() == value[:10] and (len(value) == 10 or value[10] in {" ", "T"}):
            return day
    except ValueError:
        pass
    return None


def _http_fetch(url):
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "SafeVOC-collection/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            return response.status, response.read()
    except HTTPError as error:
        with error:
            return error.code, error.read()


def _response_rows(body, vehicle, url, collected_on):
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        return [], {"invalid_json": 1}
    if (not isinstance(payload, dict) or not isinstance(payload.get("results"), list)
            or type(payload.get("count")) is not int or payload["count"] != len(payload["results"])):
        return [], {"invalid_response_or_count": 1}

    rows = {}
    failures = 0
    for result in payload["results"]:
        if not isinstance(result, dict):
            failures += 1
            continue
        odi = result.get("odiNumber")
        summary = result.get("summary")
        components = result.get("components")
        if isinstance(components, list) and all(isinstance(item, str) for item in components):
            components = ", ".join(components)
        if (type(odi) not in {int, str} or not str(odi).isascii() or not str(odi).isdecimal()
                or not isinstance(summary, str) or not (components is None or isinstance(components, str))
                or str(odi) in rows):
            failures += 1
            continue
        try:
            summary.encode("utf-8")
            (components or "").encode("utf-8")
        except UnicodeError:
            failures += 1
            continue
        complaint_date = received_date(result.get("dateComplaintFiled"))
        incident_date = received_date(result.get("dateOfIncident"))
        rows[str(odi)] = dict(zip(CSV_FIELDS, (
            str(odi), complaint_date.isoformat() if complaint_date else "",
            incident_date.isoformat() if incident_date else "", summary, components or "",
            vehicle.make, vehicle.model, vehicle.year, url, collected_on,
        )))
    return list(rows.values()), {"invalid_or_duplicate_row": failures} if failures else {}


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _file_entry(path, root):
    return {"path": path.relative_to(root).as_posix(), "sha256": file_hash(path)}



def _network_reason(error):
    original = error.reason if isinstance(error, URLError) else error
    if isinstance(original, socket.gaierror):
        return "dns_resolution_failed"
    if isinstance(original, TimeoutError):
        return "request_timeout"
    if isinstance(original, ssl.SSLCertVerificationError):
        return "tls_certificate_verification_failed"
    if isinstance(original, ConnectionRefusedError):
        return "connection_refused"
    if isinstance(original, ConnectionResetError):
        return "connection_reset"
    return "network_connection_failed"


def _fetch_vehicle(fetch, url, snapshot, vehicle, destination):
    attempts = []
    for number in (1, 2):
        entry = {"attempt": number, "requested_at": now(), "http_status": None, "response_sha256": None}
        raw, response = None, None
        try:
            status, response = fetch(url)
        except NETWORK_FAILURES as error:
            entry["failure_reason"] = _network_reason(error)
            retryable = True
        else:
            path = snapshot / f"{vehicle.key}_attempt_{number}_response.json"
            path.write_bytes(response)
            raw = _file_entry(path, destination)
            entry.update(http_status=status, response_sha256=raw["sha256"], response_file=raw["path"],
                         failure_reason=None if status == 200 else f"http_{status}")
            retryable = status in RETRY_HTTP_STATUS
        attempts.append(entry)
        if not retryable or number == 2:
            return attempts, raw, response, retryable and number == 2


def collect(settings, destination, *, fetch=_http_fetch):
    """The caller must explicitly opt in before using the real HTTP transport."""
    vehicles = targets(settings)
    require(bool(vehicles), "E-GMP 수집 대상 설정이 비어 있습니다.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    snapshot = Path(tempfile.mkdtemp(prefix="snapshot-", dir=destination))
    started = now()
    artifacts = {}
    endpoint = settings["collection"]["API"]
    halt = False
    for vehicle in vehicles:
        url = vehicle.url(endpoint)
        csv_file = None
        rows = []
        attempts, raw, response, halt = _fetch_vehicle(fetch, url, snapshot, vehicle, destination)
        last = attempts[-1]
        fetched_on = last["requested_at"]
        status = last["http_status"]
        failures = {}
        if status == 200:
            rows, failures = _response_rows(response, vehicle, url, fetched_on)
        else:
            failures = {last["failure_reason"]: 1}

        if status == 200 and raw is not None:
            csv_path = snapshot / f"{vehicle.key}.csv"
            write_csv(csv_path, rows)
            csv_file = _file_entry(csv_path, destination)
        dates = sorted(row["date_received"] for row in rows if row["date_received"])
        artifacts[vehicle.key] = {
            "vehicle": {"make": vehicle.make, "model": vehicle.model, "year": vehicle.year},
            "source_url": url, "fetched_on": fetched_on, "http_status": status,
            "response_sha256": raw["sha256"] if raw else None, "attempts": attempts,
            "count": len(rows) if csv_file else None, "received_start": dates[0] if dates else None,
            "received_end": dates[-1] if dates else None, "missing_received_count": len(rows) - len(dates),
            "failure_count": sum(failures.values()), "failure_types": failures,
            "raw": raw, "csv": csv_file,
        }
        if halt:
            break
    failure = (last["failure_reason"] if halt else
               next((reason for item in artifacts.values() for reason in item["failure_types"]), None))
    manifest = {"schema_version": 1, "started_at": started, "finished_at": now(),
                "snapshot": snapshot.name, "vehicles": artifacts,
                "state": "stopped_after_retry" if halt else
                         "incomplete" if failure else "complete",
                "failure_reason": failure}
    write_json(snapshot / MANIFEST_NAME, manifest)
    write_json(destination / MANIFEST_NAME, manifest)
    return manifest


def visible_summary(settings, manifest, *, counts_only=False):
    """Strict output allowlist. Source response fields and error bodies never escape."""
    def count(value):
        return value if type(value) is int and value >= 0 else None

    def iso_day(value):
        day = received_date(value)
        return day.isoformat() if day else None

    def sha256(entry):
        value = entry.get("sha256") if isinstance(entry, dict) else None
        return value if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) else None

    entries = (manifest or {}).get("vehicles", {})
    displayed = {}
    for vehicle in targets(settings):
        item = entries.get(vehicle.key, {})
        row = {"count": count(item.get("count"))}
        if not counts_only:
            row.update(received_start=iso_day(item.get("received_start")),
                       received_end=iso_day(item.get("received_end")), failure_count=count(item.get("failure_count")),
                       raw_sha256=sha256(item.get("raw")), csv_sha256=sha256(item.get("csv")))
        displayed[vehicle.label] = row
    return displayed


def snapshot_file(destination, snapshot, entry):
    base = Path(destination).resolve()
    path = (base / entry["path"]).resolve()
    require(path.is_relative_to(base / snapshot) and path.is_file(),
            "E-GMP 스냅샷 파일 또는 경로 확인 실패")
    require(file_hash(path) == entry["sha256"], "E-GMP 스냅샷 파일 SHA-256 불일치")
    return path


def verify_collection(root, config, settings, *, expected_sha256=None):
    """Validate manifest and file bytes. No complaint is decoded at this gate."""
    path = Path(root) / collection_manifest_path(config)
    require(path.is_file(), "E-GMP 수집·저장 후 유료 세션을 시작하세요.")
    manifest = read_json(path)
    require(expected_sha256 is not None and file_hash(path) == expected_sha256,
            "E-GMP 수집본 매니페스트가 이 실행의 ②에서 고정되지 않았습니다.")
    snapshot = manifest["snapshot"]
    require(manifest["schema_version"] == 1 and snapshot.startswith("snapshot-")
            and Path(snapshot).name == snapshot, "E-GMP 수집본 버전 또는 경로 불일치")
    vehicles = targets(settings)
    require({vehicle.key for vehicle in vehicles} == manifest["vehicles"].keys(), "E-GMP 수집 대상 범위 불일치")
    endpoint = settings["collection"]["API"]
    for vehicle in vehicles:
        row = manifest["vehicles"][vehicle.key]
        require(row["vehicle"] == {"make": vehicle.make, "model": vehicle.model, "year": vehicle.year}
                and row["source_url"] == vehicle.url(endpoint)
                and row["http_status"] == 200 and row["failure_count"] == 0
                and type(row["count"]) is int and row["count"] >= 0 and row["raw"] and row["csv"],
                f"{vehicle.label}: E-GMP 수집 누락·실패. 세 차종 수집을 확인하세요.")
        for key in ("raw", "csv"):
            snapshot_file(path.parent, snapshot, row[key])
    return manifest
