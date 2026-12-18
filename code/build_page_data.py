"""Rebuild the verified stage-one technical page data without editing the page."""
import argparse
import re
from collections import Counter
from pathlib import Path

from safevoc.data import PACKAGE, RAW_COLUMNS, require, prepare
from safevoc.io import file_hash, indexed_csv, read_json, write_json

TECHNICAL_PREVIEW = Path("code/page_data.json")


def month_range(first, last):
    year, month = map(int, first.split("-"))
    while f"{year:04d}-{month:02d}" <= last:
        yield f"{year:04d}-{month:02d}"
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def aggregate_months(raw, settings):
    pattern = re.compile(settings["pattern"], re.IGNORECASE)
    counts = {month: [0, 0] for month in month_range(settings["start_month"], settings["end_month"])}
    omitted = Counter()
    for row in raw.values():
        if not row["model"].startswith(settings["model_prefix"]):
            continue
        date = row[settings["date_field"]]
        month = date[:7]
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])-\d{2}", date):
            omitted["missing_or_invalid_date"] += 1
        elif month not in counts:
            omitted["out_of_period"] += 1
        else:
            counts[month][0] += 1
            counts[month][1] += bool(pattern.search(row["summary"]))
    return [[month, *counts[month]] for month in counts], dict(omitted)


def _source(root, path, field, function):
    return {"file": str(path), "field_or_location": field, "sha256": file_hash(root / path),
            "script": "code/build_page_data.py", "function": function}


def build_page_data(prepared, execution_id):
    root = prepared.root
    raw_path = prepared.config["data"]["raw_csv"]
    require(file_hash(root / raw_path) == prepared.hashes[raw_path], "페이지용 원문 해시 불일치")
    raw = indexed_csv(root / raw_path, RAW_COLUMNS)
    vehicles = Counter((row["make"], row["model"], int(row["model_year"])) for row in raw.values())
    page = prepared.protocol["page"]
    series, omitted = aggregate_months(raw, page)
    totals = [sum(row[index] for row in series) for index in (1, 2)]
    require(totals == page["expected_totals"], f"월별 집계 합계 불일치: {totals}")
    # The checked-in preview records the comparison with the original HTML draft.
    # The published HTML is rebuilt from JSON and must not become an input to the run.
    preview = read_json(root / TECHNICAL_PREVIEW)
    draft_months = preview["monthly_v0"]["months"]
    mismatches = [current[0] for current, old in zip(series, draft_months) if current != old]
    require(len(series) == len(draft_months) and not mismatches,
            f"동결한 페이지 기술 집계와 월별 값 불일치 (월: {mismatches})")
    preview_vehicles = {(row["make"], row["model"], row["year"]): row["count"]
                        for row in preview["vehicles"]["groups"]}
    require(vehicles == preview_vehicles, "동결한 페이지 기술 집계와 차량군 건수 불일치")
    catalog_path = Path(prepared.config["data"]["root"]) / "stage2_sources/SafeVOC_Official_Event_Catalog_r1.json"
    catalog = {row["event_id"]: row for row in read_json(root / catalog_path)["events"]}
    official = []
    for event_id in page["official_events"]:
        event = catalog.get(event_id, {})
        verified = event.get("status") == "verified_official_document" and bool(event.get("date"))
        official.append({"id": event_id, "date": event["date"] if verified else None,
                         "date_kind": event.get("date_kind"), "document": event.get("source_url"),
                         "document_field": event.get("source_location"), "other_version": event.get("other_document_version"),
                         "status": "verified" if verified else "unconfirmed",
                         "reason": None if verified else event.get("status", "catalog_event_missing"),
                         "source": _source(root, catalog_path, f"events[{event_id}]", "build_page_data")})
    rules_path = PACKAGE / "01a_LLM_Frozen_Rules.txt"
    rules = (root / rules_path).read_text(encoding="utf-8")
    speed = re.search(r"\*\*(\d+)km/h 이상\*\*", rules)
    conversion = re.search(r"1mph=([\d.]+)km/h", rules)
    labels = re.findall(r"^\| ([1-4]) ([^| ]+) \| ([^|]+?) \|", rules, re.M)
    require(len(labels) == 4 and speed and conversion, "기준표의 페이지 기술 항목 구조 불일치")
    cases = [example for example in sorted(prepared.train, key=lambda case: case.review_order)
             if example.review_order in page["example_orders"]]
    require([case.review_order for case in cases] == page["example_orders"]
            and all(case.query.odi in prepared.splits["fixed"] for case in cases), "페이지 예시 ID 불일치")
    dev = Path(prepared.config["data"]["root"]) / "v1_1_review/SafeVOC_Development_50_v1_1_Compatibility.csv"
    quotes = Path(prepared.config["data"]["root"]) / "history_v0_to_v1_0/SafeVOC_Development_50_Annotation.csv"
    stage2 = read_json(root / prepared.config["stage2_settings_file"])
    reps = stage2["representatives"]
    return {"schema_version": 1, "stage": 1, "execution_id": execution_id,
            "stage2_representatives": {"roles": stage2["metrics"]["agreement"]["pair"],
                                       "llm_count": reps["LLM_representatives"],
                                       "baseline_count": reps["baseline_representatives"],
                                       "vehicle_order": reps["inference_scope"]["vehicle_order"]},
            "rule_revision": prepared.release["rubric_revision"], "source_hashes": prepared.hashes,
            "generation_script_sha256": file_hash(root / "code/build_page_data.py"),
            "display_contract": {"ids": "string ODI", "counts": "integer VOC", "dates": "ISO 8601 or null"},
            "models": preview["models"],
            "vehicles": {"total": len(raw),
                         "groups": [{"make": key[0], "model": key[1], "year": key[2], "count": value}
                                    for key, value in sorted(vehicles.items())],
                         "source": _source(root, raw_path, "make,model,model_year,odi_number", "build_page_data")},
            "splits": {"sizes": prepared.audit["sizes"], "evaluation_grade_counts": prepared.audit["evaluation_grade_counts"],
                       "extension_grade_counts": prepared.audit["extension_grade_counts"],
                       "extension_label_source": _source(root, Path(prepared.config["data"]["root"]) /
                           prepared.protocol["extension"]["labels"], "eligible_for_eval,gold_grade", "build_page_data"),
                       "sources": [_source(root, prepared.config["data"]["release"], "*_odi", "build_page_data"),
                                   _source(root, prepared.release["aligned_test"], "human_risk_level", "build_page_data")]},
            "rubric": {"version": prepared.release["rubric_version"], "high_speed_kmh_at_or_above": int(speed[1]),
                       "kmh_per_mph": float(conversion[1]), "grades": [{"grade": int(number), "name": name,
                        "definition": meaning} for number, name, meaning in labels],
                       "source": _source(root, rules_path, "등급·코드, 고속과 가정", "build_page_data")},
            "examples": {"records": [{"review_order": case.review_order, "odi": case.query.odi,
                                      **case.model_example()} for case in cases],
                         "sources": [_source(root, dev, "review_order,proposed_v1_1_risk_level,proposed_v1_1_codes",
                                             "build_page_data"),
                                     _source(root, quotes, "user_submitted_evidence_quote", "build_page_data"),
                                     _source(root, raw_path, "odi_number,summary", "build_page_data")]},
            "monthly_v0": {"status": "2단계 공통 분류표로 대체 예정인 v0", "settings": page,
                           "filter": f"model.startswith({page['model_prefix']!r})",
                           "regex_flags": ["IGNORECASE"], "regex_operation": "search",
                           "month_key": f"{page['date_field']}[:7]", "empty_month": 0,
                           "duplicate_policy": "원천 ODI 중복은 오류로 중단, 신고당 월별 1회",
                           "columns": ["month", "total", "regex_match"], "months": series, "totals": totals,
                           "omitted": omitted, "draft_months_match": True,
                           "source": _source(root, raw_path, "odi_number,model,date_received,summary", "aggregate_months"),
                           "draft_source": preview["monthly_v0"]["draft_source"]},
            "official_events": official}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = build_page_data(prepare(args.root), "stage1-technical-preview")
    write_json(args.output, data)
    print(f"차량군 {data['vehicles']['total']:,}건, 월별 집계 합계 {data['monthly_v0']['totals']}, 초안 대조 통과")


if __name__ == "__main__":
    main()
