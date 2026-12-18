"""Derive published results from prediction, call, timing and billing records."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .baseline_reuse import first_submission_prediction_ref
from .budget import nonnegative, project_cap_krw
from .data import EVALUATION_COHORTS, STAGE2_COHORT, evaluation_gold, require
from .freeze import VALIDATION, verify_lock
from .io import file_hash, read_json, write_json
from .metrics import classification, paired

BILLING_FILE = "billing_evidence.json"
CALL_FILE = "raw_calls.json"
TIMING_FILE = "evaluation_timing.json"
PREDICTIONS_FILE = "predictions.json"
RESULTS_FILE = "results.json"
PAGE_FILE = "page_data.json"
LOCAL_METHODS = {"M01", "M02", "M03"}
LOGS = (CALL_FILE, TIMING_FILE, BILLING_FILE, VALIDATION)


def metadata(prepared, execution_id):
    return {"schema_version": 1, "stage": 1, "execution_id": execution_id,
            "rule_revision": prepared.release["rubric_revision"], "source_hashes": prepared.hashes}


def _values_if_known(items):
    return sum(items) if all(item is not None for item in items) else None


def _latency(entries):
    if not entries:
        return None
    values = [row["case_elapsed_seconds"] for row in entries]
    return {"n": len(values), "mean": mean(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "sum_seconds": sum(values),
            "mean_components_seconds": {key: mean(row[key] for row in entries)
                                        for key in ("retrieval_seconds", "inference_seconds", "parse_seconds",
                                                    "retry_seconds")}}


def _checked_billing(billing, calls):
    ids = {call["attempt_id"] for call in calls}
    actual = {}
    for entry in billing.get("attempt_bills", []):
        key = entry["attempt_id"]
        require(key in ids and key not in actual and nonnegative(entry["krw"]) and entry["source"],
                "실제 청구 참조의 시도 ID·금액·출처 오류")
        actual[key] = entry["krw"]
    local = {}
    for entry in billing.get("local_evaluation_bills", []):
        cohort, method = entry["cohort"], entry["method_id"]
        require(cohort in EVALUATION_COHORTS and method in LOCAL_METHODS and (cohort, method) not in local
                and nonnegative(entry["krw"]) and entry["source"], "로컬 평가 청구 확인 항목 오류")
        local[cohort, method] = entry["krw"]
    total = billing.get("project_actual_total_krw")
    require(total is None or (nonnegative(total) and bool(billing.get("project_actual_source"))),
            "프로젝트 총 청구 출처 오류")
    return actual, local, total


def cost_time(records, calls, timing, billing, lock, *, cap):
    by_method = defaultdict(list)
    for row in calls:
        if row["phase"] in EVALUATION_COHORTS:
            by_method[row["phase"], row["method_id"]].append(row)
    primary_seed = lock["effective"]["bert"]["primary_seed"]
    timings = defaultdict(list)
    for row in timing["cases"]:
        if row["timing"] is not None and (row["seed"] is None or row["seed"] == primary_seed):
            timings[row["cohort"], row["method_id"]].append(row["timing"])
    actual, local, project_bill = _checked_billing(billing, calls)
    by_cohort = {}
    for cohort in (*EVALUATION_COHORTS, "combined_151"):
        scope = EVALUATION_COHORTS if cohort == "combined_151" else (cohort,)
        selected = [row for row in records if row["cohort"] in scope]
        n = len(selected)
        methods = {}
        for method in lock["scores"]:
            attempts = [row for key in scope for row in by_method[key, method]]
            case_times = [row for key in scope for row in timings[key, method]]
            not_run = sum(row["methods"][method]["status"] == "not_executed" for row in selected)
            estimates = [row["estimated_krw"] for row in attempts]
            bills = [actual.get(row["attempt_id"]) for row in attempts] if attempts else [
                local.get((key, method)) for key in scope]
            known = _values_if_known(bills)
            estimate = _values_if_known(estimates) if attempts else None
            methods[method] = {"n_test": n, "n_attempted_cases": n - not_run,
                               "n_not_executed_cases": not_run, "n_api_attempts": len(attempts),
                               "actual_krw_total": known, "estimated_krw_total": estimate,
                               "actual_krw_per_voc": known / n if known is not None and not not_run else None,
                               "estimated_krw_per_voc": estimate / n if estimate is not None and not not_run else None,
                               "seconds_per_voc": _latency(case_times)}
        by_cohort[cohort] = methods
    prior_costs = billing["prior_costs"]
    total_prior = sum(row["krw"] for row in prior_costs)
    total_known = sum(actual.values()) + sum(local.values()) + total_prior
    phase_totals = {}
    for phase in ("pilot", "validation", *EVALUATION_COHORTS):
        total_rows = [row for row in calls if row["phase"] == phase]
        phase_totals[phase] = {"attempts": len(total_rows),
                               "estimated_krw": _values_if_known([row["estimated_krw"] for row in total_rows]),
                               "confirmed_actual_krw": _values_if_known([actual.get(row["attempt_id"]) for row in total_rows])}
    documented_spend = total_prior + sum(actual.get(row["attempt_id"], row["estimated_krw"]
                                        if row["estimated_krw"] is not None else row["reserved_krw"]) for row in calls)
    return {"cohorts": by_cohort, "units": {"cost": "KRW", "time": "seconds"}, "fx": billing["fx"],
            "environment": lock["effective"]["runtime"], "api": billing["provider"],
            "phase_totals": phase_totals, "prior_and_one_off_costs": prior_costs,
            "shared_retrieval": timing["shared_retrieval"], "batch_turnaround_seconds": timing["batch_turnaround_seconds"],
            "one_off_seconds": {"classical": lock["effective"]["classical_index"],
                                "bert_settings": lock["effective"]["bert"]},
            "budget": {"cap_krw": cap, "project_actual_total_krw": project_bill,
                       "actual_confirmed_minimum_krw": total_known,
                       "actual_confirmed": project_bill is not None,
                       "unconfirmed_attempts": len(calls) - len(actual),
                       "unconfirmed_local_evaluation_methods": [
                           f"{cohort}:{method}" for cohort in EVALUATION_COHORTS for method in sorted(LOCAL_METHODS)
                           if (cohort, method) not in local],
                       "usage_plus_unsettled_reservations_krw": documented_spend,
                       "known_or_observed_over_cap": max(documented_spend, project_bill or 0, total_known) > cap,
                       "invoice_accounts_for_known_charges": project_bill is None or project_bill + 1e-8 >= total_known}}


def _llm_evidence(rows):
    status = Counter(prediction["evidence"]["status"] for prediction in rows)
    checked = status["match"] + status["mismatch"]
    return {"states": dict(status), "all_records": len(rows), "quotes_checked": checked,
            "nonempty_string_quotes": sum(bool(prediction["evidence_quote"]) for prediction in rows),
            "matched": status["match"], "exact_match_rate_among_checked": status["match"] / checked if checked else None}


def _cohort(rows, gold, prepared, lock, *, sensitivity=False):
    plan = prepared.plan
    gold_vector = [gold[row["odi"]] for row in rows]
    methods = list(lock["scores"])
    vectors = {method: [row["methods"][method]["sentinel"] for row in rows] for method in methods}
    comparisons = list(plan["comparison_policy"]["within_family_pairs"])
    if lock["selected"]["llm"] is not None:
        comparisons.append([lock["selected"]["llm"], lock["selected"]["baseline"]])
    boot = plan["bootstrap"]
    result = paired(gold_vector, vectors, comparisons, resamples=boot["resamples"],
                    seed=boot["sensitivity_rng_seed" if sensitivity else "rng_seed"])
    fully_not_run = set()
    for method in methods:
        case_predictions = [row["methods"][method] for row in rows]
        attempted = sum(row["status"] != "not_executed" for row in case_predictions)
        if not attempted:
            fully_not_run.add(method)
            result["methods"][method] = None
        else:
            result["methods"][method]["execution"] = {"attempted_cases": attempted, "complete": attempted == len(rows),
                                                       "statuses": dict(Counter(row["status"] for row in case_predictions))}
            result["methods"][method]["grade4_miss_odis"] = {
                "predicted_1_or_2": [row["odi"] for row in rows if gold[row["odi"]] == 4
                                     and row["methods"][method]["sentinel"] in [1, 2]],
                "predicted_3": [row["odi"] for row in rows if gold[row["odi"]] == 4
                                and row["methods"][method]["sentinel"] == 3]}
        if method not in LOCAL_METHODS:
            result.setdefault("evidence", {})[method] = _llm_evidence(case_predictions)
    for row in result["differences"]:
        if fully_not_run.intersection((row["a"], row["b"])):
            row.update(delta=None, ci95=None)
        row["complete"] = all(result["methods"][key] is not None and result["methods"][key]["execution"]["complete"]
                              for key in (row["a"], row["b"]))
    rag_pairs = comparisons[1:8:2]
    result["rag_changed_correctness"] = [
        {"rag": rag, "few": few, "gained": [case["odi"] for case in rows if
          case["methods"][rag]["status"] != "not_executed" and case["methods"][few]["status"] != "not_executed"
          and case["methods"][rag]["sentinel"] == gold[case["odi"]] != case["methods"][few]["sentinel"]],
         "lost": [case["odi"] for case in rows if case["methods"][rag]["status"] != "not_executed"
                  and case["methods"][few]["status"] != "not_executed"
                  and case["methods"][few]["sentinel"] == gold[case["odi"]] != case["methods"][rag]["sentinel"]]}
        for rag, few in rag_pairs]
    settings = prepared.config["supervised_initial_values"]["bert"]
    by_seed = {str(settings["primary_seed"]): classification(gold_vector, vectors["M03"])}
    for seed in settings["supplemental_seeds"]:
        by_seed[str(seed)] = classification(gold_vector, [case["bert_supplement"][str(seed)]["sentinel"]
                                                         for case in rows])
    scores = [row["macro_f1"] for row in by_seed.values()]
    result["bert_seed_stability"] = {"primary_seed": settings["primary_seed"], "by_seed": by_seed,
                                     "macro_f1_mean": mean(scores), "macro_f1_sample_sd": stdev(scores)}
    result["n"] = len(rows)
    return result


def summarize(prepared, gold, records, calls, timing, billing, lock, log_refs):
    by_cohort = {cohort: [row for row in records if row["cohort"] == cohort] for cohort in EVALUATION_COHORTS}
    metrics = {cohort: _cohort(rows, gold, prepared, lock) for cohort, rows in by_cohort.items()}
    combined = _cohort(records, gold, prepared, lock)
    combined["supplementary"] = True
    subset = [row for row in by_cohort["test_main"] if row["odi"] in prepared.sensitivity]
    sensitivity = _cohort(subset, gold, prepared, lock, sensitivity=True)
    sensitivity["parent_cohort"] = "test_main"
    completeness = {cohort: {method: sum(case["methods"][method]["status"] != "not_executed" for case in rows)
                             for method in lock["scores"]} for cohort, rows in by_cohort.items()}
    complete = all(count == len(by_cohort[cohort]) for cohort, methods in completeness.items()
                   for count in methods.values())
    accounting = cost_time(records, calls, timing, billing, lock,
                           cap=project_cap_krw(prepared.config, billing["fx"]))
    archived = first_submission_prediction_ref(lock)
    return {**metadata(prepared, lock["execution_id"]), "state": "executed" if complete else "partial",
            "method_registry": prepared.plan["methods"],
            "audit": prepared.audit, "review_history": {"test_main": prepared.protocol["review_type"],
                                                        "test_ext": prepared.protocol["extension"]["review_type"]},
            "selection": {"selected": lock["selected"], "scores": lock["scores"], "locked_at": lock["locked_at"],
                          "validation_sha256": lock["validation_sha256"], "lock_sha256": lock["hash"],
                          "generation": lock["generation"], "validation_file": VALIDATION},
            **metrics, "combined_151": combined, "sensitivity": sensitivity, "accounting": accounting,
            "coverage": {"attempted_cases_by_cohort_and_method": completeness,
                         "expected_method_cases": len(records) * len(lock["scores"]),
                         "all_15_completed": complete},
            **({"baseline_evaluation_ref": archived} if archived is not None else {}),
            "log_refs": log_refs, "display_contract": {"ODI": "string",
            "proportion": "0..1, display percentage with 1 decimal", "time": "seconds", "currency": "KRW",
            "median_and_p95": "quantiles of serial per-case elapsed time", "unknown": None}}


def measurement_inputs(evaluation, api, run_dir):
    run_dir = Path(run_dir)
    calls = [row for row in api.ledger.rows() if row["phase"] != STAGE2_COHORT]
    timings = {"cases": evaluation["timing"], "shared_retrieval": evaluation["shared_retrieval"],
               "batch_turnaround_seconds": evaluation["batch_turnaround_seconds"]}
    billing = {"fx": api.fx, "provider": api.config["provider"]["name"],
               "pricing_checked_on": api.runtime["pricing_checked_on"],
               "pricing_terms_source": api.runtime["pricing_terms_source"],
               "prior_costs": api.runtime["prior_costs"], "models": api.runtime["models"],
               "attempt_bills": [], "local_evaluation_bills": [], "project_actual_total_krw": None,
               "project_actual_source": None}
    if (run_dir / BILLING_FILE).is_file():
        original = read_json(run_dir / BILLING_FILE)
        for field in ("attempt_bills", "local_evaluation_bills", "project_actual_total_krw", "project_actual_source"):
            billing[field] = original[field]
    return calls, timings, billing


def persist_measurements(prepared, evaluation, api, run_dir):
    run_dir = Path(run_dir)
    lock = verify_lock(prepared, run_dir)
    require(evaluation["lock_sha256"] == lock["hash"], "평가 데이터와 검증 잠금 해시 불일치")
    records = evaluation["records"]
    calls, timings, billing = measurement_inputs(evaluation, api, run_dir)
    write_json(run_dir / CALL_FILE, calls)
    write_json(run_dir / TIMING_FILE, timings)
    write_json(run_dir / BILLING_FILE, billing)
    predictions_path = run_dir / PREDICTIONS_FILE
    newer = read_json(predictions_path).get("stage2") if predictions_path.is_file() else None
    data = {**metadata(prepared, lock["execution_id"]), "cohorts": list(EVALUATION_COHORTS),
               "missing_statuses": ["not_executed", "abstain", "invalid_grade", "invalid_schema", "parse_error",
                                    "truncated", "timeout", "transient_error", "rate_or_server_error",
                                    "configuration_error", "unexpected_finish", "local_inference_failed"],
               "sentinels": {"abstain": 0, "invalid": -1},
               "validation_ref": {"file": VALIDATION, "sha256": lock["validation_sha256"]},
               "records": records}
    archived = first_submission_prediction_ref(lock)
    if archived is not None:
        data["baseline_evaluation_ref"] = archived
    if newer is not None:
        require(newer["binding"]["lock_sha256"] == lock["hash"], "2단계 저장본과 1단계 잠금이 다릅니다.")
        data["stage2"] = newer
    write_json(predictions_path, data)


def calculate_results(prepared, run_dir):
    run_dir = Path(run_dir)
    lock = verify_lock(prepared, run_dir)
    gold = {odi: grade for cohort in EVALUATION_COHORTS
            for odi, grade in evaluation_gold(prepared, run_dir, cohort).items()}
    records = read_json(run_dir / PREDICTIONS_FILE)["records"]
    calls, timing, billing = (read_json(run_dir / name) for name in (CALL_FILE, TIMING_FILE, BILLING_FILE))
    log_refs = {name: file_hash(run_dir / name) for name in LOGS}
    return summarize(prepared, gold, records, calls, timing, billing, lock, log_refs)
