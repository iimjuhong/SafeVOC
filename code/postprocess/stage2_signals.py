"""Compute the stage-two replay from recorded predictions without making API requests."""
import calendar
import re
from collections import Counter, defaultdict
from datetime import date

from sklearn.metrics import cohen_kappa_score

from safevoc.collection import collection_manifest_path
from safevoc.data import STAGE2_COHORT, require
from safevoc.io import file_hash, read_json, value_hash
from safevoc.metrics import GRADES, rate
from safevoc.stage2 import _ordered_groups, _read_cases, ready_collection

TAXONOMY = "code/postprocess/stage2_taxonomy_r1.json"
BRIEF_LIMITATIONS = [
    "현재 고정 모델을 쓴 회고 재생이다. 기준표, 사전학습, 고정 예시, 기존 학습 자료 및 ICCU 사전 열람의 시점 영향이 남는다.",
    "분류표는 판정 저장 후 첫 월별 집계 전에 고정했다. 수동 30건 점검은 미실시다.",
    "권고와 공식 사건의 주제 대응은 원인 확인이나 개별 차량의 리콜 해당 여부를 뜻하지 않는다.",
    "태그가 붙은 신고는 복수 증상군에 속할 수 있다. 근거 구절은 모델 설명이 아닌 공통 규칙의 원문 일치다.",
]


class Taxonomy:
    def __init__(self, source):
        self.boundary = re.compile(source["clause_boundary"], re.I)
        self.negation = re.compile(source["negation_before"], re.I)
        self.hypothesis = re.compile(source["hypothesis_before"], re.I)
        self.other = re.compile(source["other_vehicle"], re.I)
        self.patterns = {tag: re.compile("|".join(f"(?:{p})" for p in item["patterns"]), re.I)
                         for tag, item in source["tags"].items()}

    def match(self, summary):
        result = defaultdict(list)
        bounds = [(m.start(), m.end()) for m in self.boundary.finditer(summary)]
        for (_, start), (end, _) in zip([(0, 0), *bounds], [*bounds, (len(summary), len(summary))]):
            clause = summary[start:end]
            if self.other.search(clause):
                continue
            # A concessive opener ending in a comma does not scope over later facts.
            for tag, pattern in self.patterns.items():
                for hit in pattern.finditer(clause):
                    prefix = clause[:hit.start()].rsplit(",", 1)[-1]
                    if self.negation.search(prefix) or self.hypothesis.search(prefix):
                        continue
                    result[tag].append({"quote": hit[0], "start": start + hit.start(), "end": start + hit.end()})
        return dict(result)


def month_index(day):
    return day.year * 12 + day.month - 1


def month_end(index):
    year, month = divmod(index, 12)
    return date(year, month + 1, calendar.monthrange(year, month + 1)[1])


def vehicle_key(source):
    return f"{source['make']} {source['model']} {source['model_year']}".upper()


def event_vehicles(event):
    return {vehicle_key({**scope, "model_year": year})
            for scope in (event["scope"] or []) for year in scope["years"]}


def symptom_groups(source, tags):
    if tags:
        return [f"tag:{tag}" for tag in tags]
    components = {" ".join(item.split()).upper() for item in source["components"].split(",") if item.strip()}
    return sorted(f"component:{item}" for item in components) or ["unclassified"]


def recommendation(recent, previous, immediate, threshold, insufficient):
    a, b = recent >= threshold, recent >= 2 * max(previous, 1)
    if immediate or (a and b and not insufficient):
        level, state = "review_recommended", "review_recommended"
    elif insufficient:
        level, state = None, "insufficient_data"
    elif a or b:
        level, state = "caution", "caution"
    elif recent:
        level, state = "observe", "observe"
    else:
        level, state = None, "no_high_risk_signal"
    return {"A": a, "B": b, "level": level, "state": state}


def windows(by_month, first, last, method, thresholds, rules):
    immediate_tags = set(rules["immediate"]["shared_tags_any"])
    lookback = rules["recent_months"]
    comparison = rules["previous_months"]
    for month in range(first, last + 1):
        recent = [record for index in range(month - lookback + 1, month + 1) for record in by_month.get(index, ())]
        previous = [record for index in range(month - lookback - comparison + 1, month - lookback + 1)
                    for record in by_month.get(index, ())]
        high = set(rules["high_risk_grades"])
        latest_high = [row["odi"] for row in recent if row["methods"][method]["sentinel"] in high]
        prior_high = [row["odi"] for row in previous if row["methods"][method]["sentinel"] in high]
        immediate = [row["odi"] for row in recent if row["methods"][method]["sentinel"] == rules["immediate"]["predicted_grade"]
                     and immediate_tags.intersection(row["tags"])]
        insufficient = month - first < rules["insufficient_months_after_vehicle_first_report"]
        cutoff = month_end(month).isoformat()
        yield {"month": cutoff[:7], "cutoff": cutoff, "R": len(latest_high), "P": len(prior_high),
               "I": bool(immediate), "insufficient_data": insufficient,
               "received_this_month": len(by_month.get(month, ())), "recent_received": len(recent),
               "previous_received": len(previous),
               "recent_statuses": dict(Counter(row["methods"][method]["status"] for row in recent)),
               "previous_statuses": dict(Counter(row["methods"][method]["status"] for row in previous)),
               "evidence_odi": {"recent_high": latest_high, "previous_high": prior_high, "immediate": immediate},
               "by_N": {str(n): recommendation(len(latest_high), len(prior_high), immediate, n, insufficient)
                        for n in thresholds}}


def compare_events(catalog, mappings, vehicles, methods, thresholds, alerts, observed):
    rows = []
    for index, event in enumerate(catalog["events"]):
        event_id = event["event_id"]
        mapping = mappings.get(event_id)
        scope = event_vehicles(event) & vehicles.keys()
        if not mapping or not scope:
            rows.append({"event_id": event_id, "catalog_index": index, "status": event["status"],
                         "candidate_vehicle": event.get("candidate_vehicle"), "date": event["date"],
                         "source_url": event["source_url"], "comparison_state": "unmapped_or_unconfirmed"})
            continue
        for vehicle in sorted(scope):
            for tag in mapping["tags"]:
                group = f"tag:{tag}"
                for method in methods:
                    for n in thresholds:
                        first = alerts.get((vehicle, group, method, n))
                        event_date = date.fromisoformat(event["date"]) if event["date"] else None
                        cutoff = date.fromisoformat(first["cutoff"]) if first else None
                        rows.append({"event_id": event_id, "catalog_index": index, "status": event["status"],
                                     "vehicle_year": vehicle, "symptom_group": group, "method_id": method, "N": n,
                                     "date": event["date"], "date_kind": event["date_kind"],
                                     "source_url": event["source_url"], "mapping_basis": mapping["basis"],
                                     "first_observed_month": observed.get((vehicle, group)),
                                     "first_review_month": first["month"] if first else None,
                                     "first_review_cutoff": cutoff.isoformat() if cutoff else None,
                                     "lead_months": month_index(event_date) - month_index(cutoff) if event_date and cutoff else None,
                                     "actually_precedes": cutoff < event_date if event_date and cutoff else None,
                                     "comparison_state": "compared" if event_date and cutoff else
                                     "event_date_unconfirmed" if not event_date else "no_review_recommendation"})
    return rows


def agreement(records, methods):
    llm, baseline = methods
    pairs = [(row["methods"][llm]["sentinel"], row["methods"][baseline]["sentinel"]) for row in records]
    valid = [(a, b) for a, b in pairs if a in GRADES and b in GRADES]
    kappa = None
    if len({value for pair in valid for value in pair}) > 1:
        a, b = zip(*valid)
        kappa = float(cohen_kappa_score(a, b, labels=GRADES, weights="quadratic"))
    return {"methods": list(methods), "n": len(valid), "common_attempted": len(pairs), "kappa": kappa,
            "failed": sum(min(pair) < 0 for pair in pairs),
            "abstained": sum(min(pair) == 0 for pair in pairs),
            "not_executed": 0, "attempted_not_saved": 0, "coverage_scope": "full_stage2",
            "reason": None if kappa is not None else "insufficient_variation_or_no_valid_pairs",
            "failures": {m: sum(pair[i] < 0 for pair in pairs) for i, m in enumerate(methods)},
            "abstentions": {m: sum(pair[i] == 0 for pair in pairs) for i, m in enumerate(methods)}}


def assemble(prepared, run_dir, outputs, calls, lock):
    settings, manifest = ready_collection(prepared)
    cases, _, scope = _read_cases(prepared, settings, manifest)
    stage2 = outputs["stage2"]
    expected_order = _ordered_groups(cases, settings["representatives"]["inference_scope"]["vehicle_order"])
    manifest_ref = collection_manifest_path(prepared.config)
    require(manifest_ref.as_posix() in prepared.hashes
            and stage2["binding"]["collection_manifest_sha256"] == prepared.hashes[manifest_ref.as_posix()],
            "2단계 수집 매니페스트 바인딩 불일치")
    require(stage2["state"] == "executed" and stage2["binding"]["lock_sha256"] == lock["hash"]
            and stage2["report"]["scope"] == scope and stage2["report"]["selected"] == lock["stage2_selected"],
            "2단계 판정 범위 또는 대표 잠금 불일치")
    require(stage2["binding"]["cohort_sha256"] == value_hash(expected_order)
            and stage2["report"]["completed_vehicles"] == list(expected_order)
            and [row["odi"] for row in stage2["records"]] == [odi for batch in expected_order.values() for odi in batch],
            "2단계 차종별 판정 순서 또는 코호트 해시 불일치")
    contract = read_json(run_dir / "stage2_taxonomy_lock.json")
    require(contract["file"] == TAXONOMY and contract["sha256"] == file_hash(prepared.root / TAXONOMY),
            "공통 분류표 동결 해시 불일치")
    definition = read_json(prepared.root / TAXONOMY)
    taxonomy = Taxonomy(definition)
    llm, baseline = (lock["stage2_selected"][role] for role in ("llm", "baseline"))
    methods = (llm, baseline)
    by_attempt = {row["attempt_id"]: row for row in calls}
    require(len(by_attempt) == len(calls) == stage2["report"]["api_attempts"], "2단계 호출 누락·중복")
    seen_attempts, seen_odi, quarantined = set(), set(), []
    records, tags_by_odi = [], {}
    vehicle_dates = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    snapshot_path = settings["collection"]["existing_snapshot"]
    require(file_hash(prepared.root / snapshot_path) == settings["collection"]["existing_snapshot_sha256"],
            "기존 수집 스냅샷 해시 불일치")
    # Report both collections through their last fully observed common calendar month.
    snapshots = [date.fromisoformat(read_json(prepared.root / snapshot_path)["collected_on"]),
                 date.fromisoformat(manifest["started_at"][:10])]
    last = min(month_index(day) for day in snapshots) - 1
    after_cutoff = []
    for saved in stage2["records"]:
        odi = saved["odi"]
        case = cases[odi]
        received = case.received.isoformat() if case.received else None
        require(odi not in seen_odi and saved["stage"] == 2 and saved["cohort"] == STAGE2_COHORT
                and saved["gold"] is None and saved["sources"] == case.sources and saved["date_received"] == received
                and saved["eligible_for_monthly_analysis_by_date"] is (received is not None)
                and set(saved["methods"]) == set(methods), "2단계 저장 판정 조인 오류")
        seen_odi.add(odi)
        attempt_ids = saved["methods"][llm]["attempt_ids"]
        require(attempt_ids and len(set(attempt_ids)) == len(attempt_ids) and not seen_attempts.intersection(attempt_ids)
                and not saved["methods"][baseline]["attempt_ids"]
                and saved["methods"][baseline]["sentinel"] in GRADES
                and saved["methods"][baseline]["status"] == "valid", "2단계 호출 참조 오류")
        for attempt_no, attempt_id in enumerate(attempt_ids, 1):
            call = by_attempt[attempt_id]
            require((call["stage"], call["phase"], call["method_id"], call["odi"], call["attempt"], call["query_date_received"])
                    == (2, STAGE2_COHORT, llm, odi, attempt_no, received)
                    and call["prompt_sha256"] == saved["methods"][llm]["prompt_sha256"]
                    and attempt_id == value_hash([STAGE2_COHORT, llm, odi, call["max_tokens"], attempt_no]),
                    "2단계 시도 바인딩 불일치")
        seen_attempts.update(attempt_ids)
        require(all(saved["methods"][llm][field] == value for field, value in by_attempt[attempt_ids[-1]]["prediction"].items()),
                "2단계 최종 응답 대조 실패")
        tags = taxonomy.match(case.query.summary)
        tags_by_odi[odi] = tags
        row = {**saved, "tags": tags}
        records.append(row)
        if not case.received:
            quarantined.append(odi)
            continue
        index = month_index(case.received)
        if index > last:
            after_cutoff.append(odi)
            continue
        for source in case.sources:
            vehicle = vehicle_key(source)
            vehicle_dates[vehicle].append(case.received)
            for group in symptom_groups(source, tags):
                groups[vehicle, group][index].append(row)
    require(seen_odi == set(cases) and seen_attempts == set(by_attempt), "2단계 판정 또는 시도 전수성 불일치")
    rules = settings["recommendation"]
    thresholds = [rules["primary_N"], *rules["sensitivity_N"]]
    vehicles = {key: {"first_received": min(days).isoformat(), "last_received": max(days).isoformat(),
                      "count": len(days)} for key, days in sorted(vehicle_dates.items())}
    catalog = read_json(prepared.root / settings["official_events"])
    mappings = definition["official_mapping"]
    monthly, alerts, observed = [], {}, {}
    for (vehicle, group), bucket in sorted(groups.items()):
        observed[vehicle, group] = month_end(min(bucket)).isoformat()[:7]
        first = month_index(min(vehicle_dates[vehicle]))
        for index, items in bucket.items():
            bucket[index] = list({row["odi"]: row for row in items}.values())
        for method in methods:
            for item in windows(bucket, first, last, method, thresholds, rules):
                monthly.append({"vehicle_year": vehicle, "symptom_group": group, "method_id": method, **item})
                for n in thresholds:
                    if item["by_N"][str(n)]["level"] == "review_recommended":
                        alerts.setdefault((vehicle, group, method, n), item)
    comparisons = compare_events(catalog, mappings, vehicles, methods, thresholds, alerts, observed)
    results = defaultdict(list)
    for comparison in comparisons:
        if "method_id" in comparison:
            results[comparison["vehicle_year"], comparison["symptom_group"],
                    comparison["method_id"], comparison["N"]].append(comparison)
    briefs, alert_groups = [], []
    for (vehicle, group, method, n), item in alerts.items():
        references = results[vehicle, group, method, n]
        summary = {"vehicle_year": vehicle, "symptom_group": group, "method_id": method, "N": n,
                   "first_observed_month": observed[vehicle, group], "first_review_month": item["month"],
                   "first_review_cutoff": item["cutoff"],
                   "official_event_ids": [row["event_id"] for row in references],
                   "unmatched_alert_candidate": not references, "observation_end": month_end(last).isoformat()}
        alert_groups.append(summary)
        evidence = []
        for odi in sorted(set(item["evidence_odi"]["recent_high"] + item["evidence_odi"]["previous_high"])):
            for tag, quotes in tags_by_odi[odi].items():
                for quote in quotes:
                    require(cases[odi].query.summary[quote["start"]:quote["end"]] == quote["quote"],
                            "공통 규칙 근거 인용 불일치")
                    evidence.append({"odi": odi, "tag": tag, "kind": "공통 규칙 근거", **quote})
        briefs.append({**summary, **{key: item[key] for key in ("R", "P", "I", "insufficient_data", "evidence_odi")},
                       "conditions": item["by_N"][str(n)], "official_sources": [row["source_url"] for row in references],
                       "observation_start": vehicles[vehicle]["first_received"], "rule_evidence": evidence,
                       "limitations": BRIEF_LIMITATIONS})
    platform = []
    campaign = next(event for event in catalog["events"] if event["event_id"] == "24V-204")
    egmp = {"HYUNDAI IONIQ 5 2022", "KIA EV6 2022", "HYUNDAI IONIQ 6 2023", "GENESIS GV60 2023"}
    for vehicle in sorted(egmp & vehicles.keys()):
        for tag in definition["tags"]:
            group = f"tag:{tag}"
            for method in methods:
                platform.append({"vehicle_year": vehicle, "symptom_group": group, "method_id": method,
                                 "in_24V-204_vehicle_year_scope": vehicle in event_vehicles(campaign),
                                 "first_observed_month": observed.get((vehicle, group)),
                                 "first_review_month_by_N": {
                                     str(n): alerts.get((vehicle, group, method, n), {}).get("month") for n in thresholds}})
    settled_usable = [call["estimated_usd"] for call in calls if call["estimated_usd"] is not None]
    estimated_usd = sum(settled_usable)
    count = len(records)
    billing = read_json(run_dir / "billing_evidence.json")
    estimated_krw = sum(call["estimated_krw"] for call in calls if call["estimated_krw"] is not None)
    return {
        "state": "executed", "stage": 2, "execution_id": run_dir.name, "cutoff": month_end(last).isoformat(),
        "analysis_kind": "현재 고정 모델로 과거 접수 흐름을 재생한 회고 분석",
        "primary_N": thresholds[0], "sensitivity_N": thresholds[1:],
        "representatives": [{"role": role, "method_id": method} for role, method in zip(("llm", "baseline"), methods)],
        "agreement_pair": list(methods), "representative_roles": ["llm", "baseline"],
        "scope": scope, "vehicle_observation": vehicles,
        "tag_coverage": rate(sum(bool(tags) for tags in tags_by_odi.values()), count),
        "manual_tag_audit": definition["manual_audit"], "taxonomy_lock": contract,
        "missing_received_date_odi": quarantined, "after_common_full_month_cutoff_odi": after_cutoff,
        "monthly": monthly, "comparisons": comparisons, "platform_comparison": platform,
        "group_first_observed": [{"vehicle_year": vehicle, "symptom_group": group, "month": month}
                                 for (vehicle, group), month in observed.items()],
        "alert_groups": alert_groups,
        "alert_group_counts": [{"method_id": m, "N": n,
                               "recommended_groups": sum(r["method_id"] == m and r["N"] == n for r in alert_groups),
                               "unmatched_groups": sum(r["method_id"] == m and r["N"] == n
                                                       and r["unmatched_alert_candidate"] for r in alert_groups)}
                              for m in methods for n in thresholds],
        "agreement": [agreement(records, methods)],
        "coverage": [{"method_id": key, "planned": count, "attempted": count,
                      "statuses": dict(Counter(row["methods"][key]["status"] for row in records))}
                     for key in methods],
        "costs": [
            {"method_id": llm, "unique_attempted": count, "api_attempts": len(calls),
             "actual_stage2_usd": None, "actual_stage2_krw": None,
             "actual_per_1000_usd": None, "actual_per_1000_krw": None,
             "usage_priced_usd": estimated_usd, "usage_priced_per_1000_usd": estimated_usd * 1000 / count,
             "usage_priced_per_1000_krw": estimated_krw * 1000 / count,
             "attempts_without_usage_price": len(calls) - len(settled_usable),
             "attempts_with_cached_input": sum(bool((row.get("tokens") or {}).get("cached_input_tokens")) for row in calls),
             "basis": "usage 추정, 집계 청구액의 단계별 배분 미확인"},
            {"method_id": baseline, "unique_attempted": count, "api_attempts": 0,
             "actual_stage2_usd": 0, "actual_per_1000_usd": 0, "actual_per_1000_krw": 0,
             "basis": "API 비용만 집계. 로컬 연산비 미측정."}
        ],
        "prior_costs": billing["prior_costs"], "provider_invoice": billing.get("provider_invoice"),
        "briefs": briefs,
        "provenance": {"generation_script": "code/postprocess/stage2_signals.py",
                       "generation_script_sha256": file_hash(prepared.root / "code/postprocess/stage2_signals.py"),
                       "predictions_sha256": file_hash(run_dir / "predictions.json"),
                       "raw_calls_sha256": stage2["raw_calls_sha256"],
                       "official_event_catalog": settings["official_events"],
                       "official_event_catalog_sha256": file_hash(prepared.root / settings["official_events"]),
                       "collection_manifest_sha256": stage2["binding"]["collection_manifest_sha256"],
                       "existing_csv_sha256": settings["collection"]["existing_csv_sha256"],
                       "collection_dates": [day.isoformat() for day in snapshots]},
        "limitations": BRIEF_LIMITATIONS,
    }
