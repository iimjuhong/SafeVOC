"""Run the locked stage-two representatives and save complaint-level predictions."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .artifacts import PREDICTIONS_FILE, RESULTS_FILE, metadata
from .budget import BudgetStop, cost_usd, in_won, limit_check
from .collection import collection_manifest_path, received_date, snapshot_file, stage2_settings_path, verify_collection
from .data import EVALUATION_COHORTS, RAW_COLUMNS, STAGE2_COHORT, Query, require
from .execution import _call_times, _timed_local, measured_preflight
from .freeze import verify_lock
from .io import file_hash, indexed_csv, read_json, value_hash, write_json
from .llm import RETRY_STATUS, ExecutionStop, price_model


PREFLIGHT = "stage2_preflight.json"
STAGE2_CALLS = "stage2_raw_calls.json"


@dataclass(repr=False)
class Case:
    query: Query
    received: object
    sources: list


def ready_collection(prepared):
    """Pin the collected scope before the paid session without decoding any EV6 record."""
    path = stage2_settings_path(prepared.root, prepared.config)
    require(file_hash(path) == prepared.hashes[path.relative_to(prepared.root).as_posix()],
            "준비 단계 이후 2단계 설정이 변경됐습니다.")
    settings = read_json(path)
    manifest_path = collection_manifest_path(prepared.config)
    return settings, verify_collection(prepared.root, prepared.config, settings,
                                      expected_sha256=prepared.hashes.get(manifest_path.as_posix()))


def projected_stage2_count(prepared):
    """Use the pinned collection metadata; the fallback counts all source rows."""
    settings, manifest = ready_collection(prepared)
    existing = settings["representatives"]["inference_scope"]["existing_report_count"]
    additional = sum(row["count"] for row in manifest["vehicles"].values())
    audit = manifest.get("overlap_audit", {})
    count = audit.get("counts", {}).get("stage2_unique_odi")
    if count is None:
        return existing + additional
    require(audit["existing_csv_sha256"] == settings["collection"]["existing_csv_sha256"] and
            audit["counts"]["existing"] == existing and audit["counts"]["egmp_rows"] == additional
            and type(count) is int and existing <= count <= existing + additional,
            "사전 예산에 사용할 2단계 고유 ODI 감사 건수가 수집 매니페스트와 다릅니다.")
    return count


def _read_cases(prepared, settings, manifest):
    path = settings["collection"]["existing_csv"]
    require(path == prepared.config["data"]["raw_csv"] and
            file_hash(prepared.root / path) == settings["collection"]["existing_csv_sha256"] == prepared.hashes[path],
            "2단계 기존 원문 CSV의 SHA-256 불일치")
    original = indexed_csv(prepared.root / path, RAW_COLUMNS | {"components"})
    existing_count = settings["representatives"]["inference_scope"]["existing_report_count"]
    require(len(original) == existing_count == prepared.config["data"]["rows"],
            "2단계 기존 신고 건수가 설정과 다릅니다.")
    cases = {}

    def add(odi, row, source):
        received = received_date(row["date_received"])
        descriptor = {"source": source, "make": row["make"], "model": row["model"],
                      "model_year": row["model_year"], "components": row["components"]}
        known = cases.get(odi)
        if known is None:
            cases[odi] = Case(Query(odi, row["summary"]), received, [descriptor])
        else:
            require(known.query.summary == row["summary"] and known.received == received,
                    "중복 ODI의 원문 또는 접수일에 충돌이 있어 2단계 판정을 멈췄습니다.")
            known.sources.append(descriptor)

    for odi, row in original.items():
        add(odi, row, "existing")
    directory = (prepared.root / collection_manifest_path(prepared.config)).parent
    counts = {}
    for key, source in manifest["vehicles"].items():
        path = snapshot_file(directory, manifest["snapshot"], source["csv"])
        rows = indexed_csv(path, RAW_COLUMNS | {"components"})
        require(len(rows) == source["count"], "확장 CSV 건수와 수집 매니페스트가 다릅니다.")
        vehicle = source["vehicle"]
        for odi, row in rows.items():
            require((row["make"], row["model"], row["model_year"]) ==
                    (vehicle["make"], vehicle["model"], str(vehicle["year"])),
                    "확장 CSV 차종과 수집 매니페스트가 다릅니다.")
            add(odi, row, key)
        counts[key] = len(rows)
    dates = {odi: received_date(original[odi]["date_received"]) for odi in prepared.splits["rag"]}
    return cases, dates, {"existing": len(original), "egmp": counts,
                          "unique": len(cases), "duplicate_source_rows": len(original) + sum(counts.values()) - len(cases)}


def _stage1_gate(prepared, run_dir, lock):
    report = read_json(run_dir / "verification.json")
    results = read_json(run_dir / RESULTS_FILE)
    predictions = read_json(run_dir / PREDICTIONS_FILE)
    expected = metadata(prepared, run_dir.name)
    require(all(document.get(key) == value for key, value in expected.items()
                for document in (results, predictions)),
            "1단계 산출물과 현재 ⑦ 잠금의 실행 ID·설정이 다릅니다.")
    require(report["classification_metrics"] == "passed" and report["selection_lock"] == "passed"
            and report["all_15_completed"] and results["coverage"]["all_15_completed"]
            and results["selection"]["lock_sha256"] == lock["hash"],
            "⑩에서 두 평가 코호트의 판정 저장과 검증을 완료한 뒤 진행하세요.")
    identities = [(cohort, odi) for cohort in EVALUATION_COHORTS for odi in prepared.splits[cohort]]
    require([(row["cohort"], row["odi"]) for row in predictions["records"]] == identities
            and all(row["methods"].keys() == lock["scores"].keys() and
                    all(item["status"] != "not_executed" for item in row["methods"].values())
                    for row in predictions["records"]),
            "1단계 평가 예측 레코드 전수성 검증 실패")
    return predictions


def _attempts(api):
    attempts = defaultdict(list)
    for row in api.ledger.rows():
        if row["phase"] == STAGE2_COHORT:
            attempts[row["method_id"], row["odi"]].append(row)
    return attempts


def _plan_budget(api, requests, cap):
    policy = api.config["retry"]
    maximum = 1 + policy["additional_attempts_total_per_request"]
    attempts = _attempts(api)
    require(set(attempts) <= {(row["method_id"], row["odi"]) for row in requests},
            "2단계 장부에 이번에 잠근 범위 밖의 요청이 있습니다.")
    by_method = defaultdict(lambda: {"base_calls": 0, "remaining_cases": 0, "remaining_attempts": 0,
                                    "input_tokens_estimate": 0, "output_tokens_at_cap": 0,
                                    "reserve_usd": 0.0, "reserve_krw": 0.0, "single_reserve_krw": 0.0})
    for request in requests:
        limit_check(request, cap, api.runtime)
        key = (request["method_id"], request["odi"])
        previous = attempts.get(key, [])
        for row in previous:
            require(row["prompt_sha256"] == request["prompt_sha256"] and row["max_tokens"] == cap,
                    "기존 2단계 호출과 현재 요청의 해시 또는 상한이 다릅니다.")
            if row["attempt_status"] in {"reserved", "configuration_error"}:
                raise ExecutionStop("기존 2단계 호출의 청구 또는 요청 설정을 확인해야 합니다.")
        require([row["attempt"] for row in previous] == list(range(1, len(previous) + 1))
                and len(previous) <= maximum, "2단계 시도 횟수 로그 불일치")
        retry_allowed = not previous or RETRY_STATUS.get(previous[-1]["attempt_status"]) in policy["allowed"]
        remaining = maximum - len(previous) if retry_allowed else 0
        price = api.prompts.models[request["family"]]["price_snapshot"]
        usd = remaining * cost_usd(price, request["input_tokens_estimate"], cap)
        row = by_method[request["method_id"]]
        row["base_calls"] += 1
        row["remaining_cases"] += int(remaining > 0)
        row["remaining_attempts"] += remaining
        row["input_tokens_estimate"] += request["input_tokens_estimate"] * remaining
        row["output_tokens_at_cap"] += cap * remaining
        row["reserve_usd"] += usd
        row["reserve_krw"] += in_won(usd, api.fx)
        if remaining:
            row["single_reserve_krw"] = max(row["single_reserve_krw"], in_won(usd / remaining, api.fx))
    return dict(by_method)


def _local_classifier(method, lock, bert, run_dir):
    if method == "M03":
        import torch
        from .bert import pooled_logits, window_inputs

        seed = lock["effective"]["bert"]["primary_seed"]
        model = bert.load_seed(seed)

        def classify(query):
            with torch.inference_mode():
                windows = window_inputs(bert.tokenizer, query.summary, lock["effective"]["bert"]["window"])
                return int(pooled_logits(model, bert.tokenizer, [windows], bert.device).argmax().item()) + 1

        return classify
    import joblib

    classical = joblib.load(run_dir / "classical.joblib")
    require(method in classical.models, "잠긴 고전 대표가 저장된 모델에 없습니다.")
    return lambda query: classical.predict_one(method, query)


def _ordered_groups(cases, order):
    groups = {model: [] for model in order}
    for odi, case in cases.items():
        model = case.sources[0]["model"].upper()
        require(model in groups, "2단계 차종이 승인한 판정 순서에 없습니다.")
        groups[model].append(odi)
    return groups


def _write_signals(prepared, run_dir, selected, records, state, planned_count, raw_calls):
    from sklearn.metrics import cohen_kappa_score

    llm, baseline = selected["llm"], selected["baseline"]
    pairs = [(row["methods"][llm]["sentinel"], row["methods"][baseline]["sentinel"]) for row in records]
    labels = [1, 2, 3, 4]
    valid = [(a, b) for a, b in pairs if a in labels and b in labels]
    saved = {row["odi"] for row in records}
    attempted = {row["odi"] for row in raw_calls if row["attempt_status"] != "reserved"} | saved
    kappa = None
    if len({value for pair in valid for value in pair}) > 1:
        left, right = zip(*valid)
        kappa = float(cohen_kappa_score(left, right, labels=labels, weights="quadratic"))
    row = {"methods": [llm, baseline], "n": len(valid), "common_attempted": len(pairs),
           "kappa": kappa, "failed": sum(min(pair) < 0 for pair in pairs),
           "abstained": sum(0 in pair and min(pair) >= 0 for pair in pairs),
           "not_executed": planned_count - len(attempted), "attempted_not_saved": len(attempted - saved),
           "coverage_scope": "saved_complete_vehicles",
           "reason": None if kappa is not None else "insufficient_variation_or_no_valid_pairs",
           "failures": {key: sum(pair[i] < 0 for pair in pairs) for i, key in enumerate((llm, baseline))},
           "abstentions": {key: sum(pair[i] == 0 for pair in pairs) for i, key in enumerate((llm, baseline))}}
    base = read_json(prepared.root / "code/signals.json")
    reps = [{"role": role, "method_id": selected[role]} for role in ("llm", "baseline")]
    write_json(run_dir / "signals.json", {**base, "state": state, "representatives": reps, "agreement": [row]})


def run_stage2(prepared, prompts, api, bert, run_dir):
    run_dir = Path(run_dir).resolve()
    lock = verify_lock(prepared, run_dir)
    require(api.run_dir.resolve() == run_dir and lock["generation"]["runtime_sha256"] == value_hash(api.runtime),
            "2단계는 1단계와 같은 실행 ID·청구 설정·장부를 사용해야 합니다.")
    stage1 = _stage1_gate(prepared, run_dir, lock)
    settings, manifest = ready_collection(prepared)
    selected = lock["stage2_selected"]
    rep = settings["representatives"]
    scope_definition = rep["inference_scope"]
    require(selected == lock["selected"] and rep["LLM_representatives"] == rep["baseline_representatives"] == 1
            and selected["baseline"] in rep["baseline_pool"] and scope_definition["same_full_scope_for_both"]
            and settings["budget"]["total_KRW_including_taxes_and_fees"] ==
                prepared.config["budget"]["total_cap_KRW_including_tax_and_fees"]
            and settings["budget"]["total_USD_including_taxes_and_fees"] ==
                prepared.config["budget"]["total_cap_USD_including_tax_and_fees"],
            "공통 대표 또는 전체 판정·예산 설정이 동결 계약과 다릅니다.")
    require(settings["retrospective"]["retrieval_date_rule"] == "candidate.date_received < query.date_received"
            and settings["retrospective"]["retrieval_top_k"] == prompts.top_k,
            "2단계 시간 제한 RAG 설정이 구현·잠금과 다릅니다.")
    cases, training_dates, scope = _read_cases(prepared, settings, manifest)
    require(len(cases) == projected_stage2_count(prepared) == scope_definition["expected_unique_odi"],
            "실제 2단계 고유 ODI 건수가 사전 감사와 다릅니다.")
    groups = _ordered_groups(cases, scope_definition["vehicle_order"])
    manifest_path = collection_manifest_path(prepared.config).as_posix()
    binding = {"lock_sha256": lock["hash"], "collection_manifest_sha256": prepared.hashes[manifest_path],
               "cohort_sha256": value_hash(groups)}
    existing = stage1.get("stage2")
    completed = []
    records = []
    if existing is not None:
        require(existing["binding"] == binding, "기존 2단계 산출물의 잠금 또는 코호트가 다릅니다.")
        records = existing["records"]
        completed = existing["report"]["completed_vehicles"]
        require(completed == list(groups)[:len(completed)]
                and [row["odi"] for row in records] == [odi for model in completed for odi in groups[model]],
                "차종별 완료 기록의 순서 또는 건수가 다릅니다.")
        if existing["state"] == "executed":
            require(file_hash(run_dir / STAGE2_CALLS) == existing["raw_calls_sha256"],
                    "기존 2단계 호출 로그가 변경됐습니다.")
            _write_signals(prepared, run_dir, selected, records, "executed", len(cases), read_json(run_dir / STAGE2_CALLS))
            return existing["report"]

    llm, baseline = selected["llm"], selected["baseline"]
    requests = {odi: prompts.build_stage2(llm, cases[odi].query, cases[odi].received, training_dates)
                for ids in groups.values() for odi in ids}
    cap = lock["generation"]["cap"]
    planned = _plan_budget(api, list(requests.values()), cap)
    measured_preflight(prepared, prompts, api, cap, run_dir / PREFLIGHT, phases=(STAGE2_COHORT,),
                       stage2_method=llm, stage2_remaining=planned[llm]["remaining_cases"],
                       single_attempt_reserve_krw=planned[llm]["single_reserve_krw"])
    api.authorize_stage2(lock, list(requests.values()))
    classify = _local_classifier(baseline, lock, bert, run_dir)

    def save(state, stop_reason=None):
        raw_calls = [row for row in api.ledger.rows() if row["phase"] == STAGE2_COHORT]
        write_json(run_dir / STAGE2_CALLS, raw_calls)
        report = {"state": state, "scope": scope, "planned_llm_calls": len(requests), "api_attempts": len(raw_calls),
                  "selected": selected, "completed_vehicles": list(completed), "saved_cases": len(records),
                  "statuses": {m: dict(Counter(row["methods"][m]["status"] for row in records))
                               for m in (llm, baseline)}, "stop_reason": stop_reason}
        stage2 = {"stage": 2, "cohort": STAGE2_COHORT, "state": state, "binding": binding, "report": report,
                  "raw_calls_file": STAGE2_CALLS, "raw_calls_sha256": file_hash(run_dir / STAGE2_CALLS),
                  "records": records}
        write_json(run_dir / PREDICTIONS_FILE, {**stage1, "stage2": stage2})
        _write_signals(prepared, run_dir, selected, records, state, len(cases), raw_calls)
        return report

    for model, ids in groups.items():
        if model in completed:
            continue
        vehicle_rows = []
        for odi in ids:
            case, request = cases[odi], requests[odi]
            try:
                result = api.call(request, case.query, STAGE2_COHORT, cap)
                if result["budget_stop"]:
                    raise BudgetStop(result["budget_stop"])
            except (BudgetStop, ExecutionStop) as error:
                return save("partial", str(error))
            local, timing = _timed_local(classify, case.query)
            prediction = {**result["prediction"], "attempt_ids": result["attempt_ids"],
                          "timing": _call_times(result["attempts"], orchestration=0.0),
                          "search": request["neighbors"], "fixed_ids": request["fixed_ids"],
                          "prompt_sha256": request["prompt_sha256"]}
            vehicle_rows.append({"stage": 2, "cohort": STAGE2_COHORT, "odi": odi, "gold": None, "sources": case.sources,
                                 "date_received": case.received.isoformat() if case.received else None,
                                 "eligible_for_monthly_analysis_by_date": case.received is not None,
                                 "methods": {baseline: {**local, "attempt_ids": [], "timing": timing}, llm: prediction}})
        records.extend(vehicle_rows)
        completed.append(model)
        report = save("executed" if len(completed) == len(groups) else "partial")
    return report
