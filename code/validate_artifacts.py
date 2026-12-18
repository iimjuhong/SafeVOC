"""Recompute and verify SafeVOC stage-one artifacts against frozen source labels."""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

from build_page_data import build_page_data
from safevoc.artifacts import (BILLING_FILE, CALL_FILE, LOCAL_METHODS, LOGS, PAGE_FILE, PREDICTIONS_FILE,
                               RESULTS_FILE, TIMING_FILE, metadata, summarize)
from safevoc.baseline_reuse import (ARCHIVED_PREDICTION_SOURCE, first_submission_prediction_ref,
                                    load_first_submission_predictions)
from safevoc.budget import cost_usd, in_won, nonnegative, usage_counts
from safevoc.data import EVALUATION_COHORTS, PACKAGE, evaluation_gold, open_evaluation, prepare, require
from safevoc.freeze import PILOT, VALIDATION, validation_scores, verify_lock
from safevoc.io import file_hash, read_json, value_hash, write_json
from safevoc.llm import reasoning_parameters
from safevoc.parsing import allowed_codes, inspect_output, load_output, no_output, supervised_output

NUMERIC_ABS_TOLERANCE = 1e-10


def compare(expected, actual, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), f"{label}: 필드가 다릅니다.")
        for key, value in expected.items():
            compare(value, actual[key], f"{label}.{key}")
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(expected) == len(actual), f"{label}: 길이가 다릅니다.")
        for index, (a, b) in enumerate(zip(expected, actual)):
            compare(a, b, f"{label}[{index}]")
    elif type(expected) is float:
        require(type(actual) in {int, float} and math.isclose(expected, actual, rel_tol=0, abs_tol=NUMERIC_ABS_TOLERANCE),
                f"{label}: 재계산 값 불일치")
    else:
        require(type(expected) is type(actual) and expected == actual, f"{label}: 원천 값 불일치")


def _projection(prediction):
    return {field: prediction[field] for field in ("grade", "rule_code", "evidence_quote", "uncertain",
                                                    "status", "sentinel", "output_failure", "field_errors", "evidence")}


def _verify_calls(prepared, calls, billing, lock, queries):
    models = {entry["family"]: entry for entry in prepared.config["models"]}
    methods = {entry["method_id"]: entry for entry in prepared.plan["methods"] if entry["method_id"] not in LOCAL_METHODS}
    rules = (prepared.root / PACKAGE / "01a_LLM_Frozen_Rules.txt").read_text(encoding="utf-8")
    rules_hash = prepared.hashes[(PACKAGE / "01a_LLM_Frozen_Rules.txt").as_posix()]
    codes = allowed_codes(rules)
    additional = prepared.config["retry"]["additional_attempts_total_per_request"]
    revisions = {}
    result = {}
    for call in calls:
        attempt_id = call["attempt_id"]
        phase, method, odi = call["phase"], call["method_id"], call["odi"]
        scope = phase if phase in EVALUATION_COHORTS else "validation"
        require(method in methods and phase in {"pilot", "validation", *EVALUATION_COHORTS} and odi in queries[scope]
                and call["api"] == prepared.config["provider"]["name"], "호출 로그 범위 오류")
        expected_model = models[methods[method]["family"]]
        expected_id = value_hash([phase, method, odi, call["max_tokens"], call["attempt"]])
        require(attempt_id == expected_id and attempt_id not in result
                and 1 <= call["attempt"] <= additional + 1, "호출 ID·시도 횟수 오류")
        require(call["model_id"] == expected_model["model_id"] and call["family"] == methods[method]["family"]
                and call["condition"] == methods[method]["condition"]
                and call["credential_source"] in {"secrets", "getpass"}
                and call["temperature"] == prepared.config["generation"]["temperature"]
                and call.get("reasoning_parameters", {}) == reasoning_parameters(
                    prepared.config, billing["models"], call["family"])
                and call["rules_sha256"] == rules_hash
                and call["rubric_sha256"] == prepared.release["rubric_sha256"]
                and call["prompt_sha256"] == value_hash(call["messages"]), "호출과 동결 설정 불일치")
        require(call["messages"][-1] == {"role": "user", "content": queries[scope][odi]},
                "호출의 사용자 메시지와 원문 summary 불일치")
        fixed_ids = prepared.splits["fixed"] if methods[method]["condition"] != "zero_shot" else ()
        require(tuple(call["fixed_ids"]) == fixed_ids, "호출의 고정 예시 목록 불일치")
        retrieval = methods[method]["condition"].endswith("rag_3")
        neighbors = [row["odi"] for row in call["neighbors"]]
        require(len(neighbors) == len(set(neighbors)) == (prepared.config["retrieval"]["top_k"] if retrieval else 0)
                and set(neighbors) <= set(prepared.splits["rag"]), "호출의 검색 예시 목록 불일치")
        if retrieval:
            shared = revisions.setdefault((scope, odi), call["neighbors"])
            compare(shared, call["neighbors"], "공유 검색 결과")
        if phase != "pilot":
            require(call["max_tokens"] == lock["generation"]["cap"], "잠금 상한과 호출의 생성 상한 불일치")
        if phase in EVALUATION_COHORTS:
            require(datetime.fromisoformat(call["started_at"]) >= datetime.fromisoformat(lock["locked_at"]),
                    "대표 잠금보다 빠른 평가 호출")
        if call["attempt_status"] == "reserved":
            result[attempt_id] = call
            continue
        for key in ("inference_seconds", "parse_seconds", "elapsed_seconds", "reserved_krw"):
            require(nonnegative(call[key]), f"호출 기록의 시간·예약 오류 ({key})")
        usage = {"usage": call["usage"]}
        counts = usage_counts(usage, billing["models"][call["family"]])
        compare(counts, call["tokens"], "usage 토큰")
        us = None
        if counts["input_tokens"] is not None and counts["generated_tokens"] is not None:
            us = cost_usd(expected_model["price_snapshot"], counts["input_tokens"], counts["generated_tokens"],
                          counts["cached_input_tokens"] or 0)
        compare(us, call["estimated_usd"], "usage USD 환산")
        compare(in_won(us, billing["fx"]), call["estimated_krw"], "usage KRW 환산")
        if call["attempt_status"] == "response":
            payload = json.loads(call["raw_response"])
            compare(payload.get("usage"), call["usage"], "원시 usage")
            content = payload["choices"][0]["message"]["content"]
            predicted = inspect_output(load_output(content), queries[scope][odi], codes)
        else:
            predicted = no_output(call["attempt_status"], llm=True)
        compare(predicted, call["prediction"], "원시 응답의 JSON·근거 검사")
        result[attempt_id] = call
    return result


def _links(prediction, phase, method, odi, calls, linked):
    ids = prediction["attempt_ids"]
    if method in LOCAL_METHODS:
        require(not ids, "지도학습 예측에 API 로그가 연결됐습니다.")
        value = (supervised_output(prediction["grade"]) if prediction["status"] == "valid"
                 else no_output("local_inference_failed", llm=False))
    elif ids:
        require(all(key in calls and key not in linked for key in ids) and len(ids) == len(set(ids)),
                "호출 로그 참조 누락·중복")
        attempts = [calls[key] for key in ids]
        linked.update(ids)
        require(all((row["phase"], row["method_id"], row["odi"]) == (phase, method, odi) for row in attempts),
                "예측과 호출 로그의 조인 키 불일치")
        require([row["attempt"] for row in attempts] == list(range(1, len(attempts) + 1)),
                "요청 순서 불일치")
        value = attempts[-1]["prediction"]
    else:
        value = no_output("not_executed", llm=True)
    compare(value, _projection(prediction), "최종 예측·근거")


def _verify_pilot(pilot, prepared, lock, calls):
    from safevoc.prompts import pilot_queries

    ids = [query.odi for query in pilot_queries(prepared)]
    methods = set(lock["scores"]) - LOCAL_METHODS
    observation_ids = set()
    required = {(method, odi) for method in methods for odi in ids}
    seen = set()
    require(pilot["odi"] == ids and pilot["seed"] == prepared.protocol["pilot_seed"]
            and pilot["initial_cap"] == prepared.config["generation"]["pilot_max_tokens"], "파일럿 표집 불일치")
    maxima = []
    for case in pilot["cases"]:
        key = (case["method_id"], case["odi"])
        require(key in required and key not in seen, "파일럿 방법×ID 누락·중복")
        seen.add(key)
        expected_cap = pilot["initial_cap"]
        complete = []
        for observation in case["observations"]:
            ref = observation["attempt_id"]
            require(ref in calls and ref not in observation_ids, "파일럿 로그 참조 오류")
            observation_ids.add(ref)
            row = calls[ref]
            require((row["method_id"], row["odi"]) == key and row["phase"] == "pilot"
                    and row["max_tokens"] == expected_cap and row["prompt_sha256"] == case["prompt_sha256"],
                    "파일럿 재측정 조건 불일치")
            compare({key: row[key] for key in observation}, observation, "파일럿 토큰 관측")
            if row["finish_reason"] == "stop":
                complete.append(row["tokens"]["generated_tokens"])
            if row["finish_reason"] == "length":
                expected_cap *= 2
        require(complete and all(type(amount) is int and amount >= 0 for amount in complete)
                and max(complete) == case["max_complete_generation"]
                and case["observations"][-1]["finish_reason"] == "stop", "완결 생성 토큰 산정 오류")
        maxima.append(max(complete))
    require(seen == required and max(maxima) == lock["generation"]["observed_max"]
            and 2 * max(maxima) == lock["generation"]["cap"], "공통 생성 토큰 상한 재계산 불일치")
    return observation_ids

def verify_baseline_artifacts(prepared, run_dir):
    from safevoc.data import _read_evaluation_gold, _read_evaluation_queries
    from safevoc.partial_baselines import (BASELINE_VALIDATION, PARTIAL_LOGS, PARTIAL_SCOPE, partial_results,
                                          verify_baseline_lock)

    lock = verify_baseline_lock(prepared, run_dir)
    result, predictions, calls, timing, billing = (
        read_json(run_dir / name)
        for name in (RESULTS_FILE, PREDICTIONS_FILE, CALL_FILE, TIMING_FILE, BILLING_FILE)
    )
    for item in (result, predictions):
        expected = metadata(prepared, run_dir.name)
        compare(expected, {key: item[key] for key in expected}, "기준선 공통 실행 메타데이터")
    require(predictions["execution_scope"] == PARTIAL_SCOPE and predictions["cohorts"] == list(EVALUATION_COHORTS)
            and predictions["validation_ref"] == {"file": BASELINE_VALIDATION, "sha256": lock["validation_sha256"]},
            "기준선 저장 코호트·잠금 참조 불일치")
    require(calls == [] and not (run_dir / "calls.sqlite3").exists()
            and billing["attempt_bills"] == [] and billing["project_actual_total_krw"] == 0,
            "기준선 전용 실행에 API 호출·청구가 섞였습니다.")

    queries, gold = {}, {}
    for cohort in EVALUATION_COHORTS:
        queries.update({(cohort, query.odi): query for query in _read_evaluation_queries(prepared, cohort)})
        gold.update(_read_evaluation_gold(prepared, cohort))
    records = predictions["records"]
    require([(row["cohort"], row["odi"]) for row in records] == list(queries),
            "기준선 평가 ODI 전수성 불일치")
    all_methods = {row["method_id"] for row in prepared.plan["methods"]}
    seed_config = prepared.config["supervised_initial_values"]["bert"]
    expected_times = set()
    for row in records:
        key = (row["cohort"], row["odi"])
        query = queries[key]
        require(type(row["gold_grade"]) is int and row["gold_grade"] == gold[query.odi]
                and row["summary"] == query.summary
                and row["in_sensitivity_67"] is (query.odi in prepared.sensitivity)
                and set(row["methods"]) == all_methods, "기준선 평가 행의 입력·등급·방법 불일치")
        for method_id, prediction in row["methods"].items():
            if method_id in LOCAL_METHODS:
                _links(prediction, key[0], method_id, key[1], {}, set())
                expected_times.add((*key, method_id, seed_config["primary_seed"] if method_id == "M03" else None))
            else:
                compare({**no_output("not_executed", llm=True), "attempt_ids": []}, prediction, "LLM 미실행 표기")
        seeds = seed_config["supplemental_seeds"]
        require(set(row["bert_supplement"]) == set(map(str, seeds)), "기준선 BERT 보조 seed 누락")
        for seed in seeds:
            _links(row["bert_supplement"][str(seed)], key[0], "M03", key[1], {}, set())
            expected_times.add((*key, "M03", seed))
    time_keys = [(row["cohort"], row["odi"], row["method_id"], row["seed"]) for row in timing["cases"]]
    require(set(time_keys) == expected_times and len(time_keys) == len(expected_times), "기준선 시간 로그 범위 불일치")
    require(datetime.fromisoformat(lock["locked_at"]) <= datetime.fromisoformat(timing["started_at"])
            <= datetime.fromisoformat(timing["finished_at"]), "부분 잠금보다 먼저 기준선을 평가했습니다.")
    require(all(nonnegative(row["timing"]["inference_seconds"])
                and row["timing"]["case_elapsed_seconds"] == row["timing"]["inference_seconds"]
                for row in timing["cases"]), "기준선 추론 시간 기록 오류")
    references = {name: file_hash(run_dir / name) for name in PARTIAL_LOGS}
    recalculated = partial_results(prepared, gold, records, timing, billing, lock, references)
    compare(recalculated, result, "기준선 results.json")
    return {"status": "passed", "scope": PARTIAL_SCOPE, "classification_metrics": "passed", "confusion_and_ci": "passed",
            "selection_lock": "passed", "baseline_representative": lock["selected"]["baseline"],
            "decisions_sha256": result["selection"]["decisions_sha256"],
            "evaluation_cases": {name: len(prepared.splits[name]) for name in EVALUATION_COHORTS},
            "all_15_completed": False, "llm_status": "not_executed", "api_attempts": 0}


def verify_artifacts(prepared, run_dir):
    from safevoc.partial_baselines import PARTIAL_LOCK

    run_dir = Path(run_dir)
    if (run_dir / PARTIAL_LOCK).is_file():
        return verify_baseline_artifacts(prepared, run_dir)
    lock = verify_lock(prepared, run_dir)
    gold = {odi: grade for cohort in EVALUATION_COHORTS
            for odi, grade in evaluation_gold(prepared, run_dir, cohort).items()}
    queries = {cohort: {row.odi: row.summary for row in open_evaluation(prepared, run_dir, cohort)}
               for cohort in EVALUATION_COHORTS}
    queries["validation"] = {row.odi: row.summary for row in prepared.validation}
    outputs, results, page = (read_json(run_dir / name) for name in (PREDICTIONS_FILE, RESULTS_FILE, PAGE_FILE))
    for document in (outputs, results, page):
        expected = metadata(prepared, run_dir.name)
        compare(expected, {key: document[key] for key in expected}, "공통 실행 메타데이터")
    records = outputs["records"]
    expected_order = [(cohort, odi) for cohort in EVALUATION_COHORTS for odi in prepared.splits[cohort]]
    require(outputs["cohorts"] == list(EVALUATION_COHORTS)
            and [(row["cohort"], row["odi"]) for row in records] == expected_order,
            "평가 예측 코호트·ID·순서·전수성 불일치")
    require(outputs["validation_ref"] == {"file": VALIDATION, "sha256": lock["validation_sha256"]},
            "예측의 검증 로그 참조 불일치")
    baseline_ref = first_submission_prediction_ref(lock)
    compare(baseline_ref, outputs.get("baseline_evaluation_ref"), "1차 제출 평가 예측 출처")
    archived = load_first_submission_predictions(prepared, run_dir, lock, queries, gold) if baseline_ref else None
    calls, timing, billing = (read_json(run_dir / name) for name in (CALL_FILE, TIMING_FILE, BILLING_FILE))
    raw_calls = _verify_calls(prepared, calls, billing, lock, queries)
    linked = _verify_pilot(read_json(run_dir / PILOT), prepared, lock, raw_calls)
    val = read_json(run_dir / VALIDATION)
    compare(lock["scores"], validation_scores(prepared, val), "검증 선택 점수")
    for method, predictions in val["methods"].items():
        for row in predictions:
            _links(row, "validation", method, row["odi"], raw_calls, linked)
    for row in records:
        odi, cohort = row["odi"], row["cohort"]
        require(type(row["gold_grade"]) is int and row["gold_grade"] == gold[odi]
                and row["summary"] == queries[cohort][odi]
                and row["in_sensitivity_67"] is (odi in prepared.sensitivity)
                and row["methods"].keys() == lock["scores"].keys(), "평가 행 또는 방법 누락·불일치")
        if archived is not None:
            compare(archived[odi], {"methods": {method: row["methods"][method] for method in LOCAL_METHODS},
                                    "bert_supplement": row["bert_supplement"]}, "1차 제출 기준선 예측")
        for method, prediction in row["methods"].items():
            _links(prediction, cohort, method, odi, raw_calls, linked)
        seeds = prepared.config["supervised_initial_values"]["bert"]["supplemental_seeds"]
        require(set(row["bert_supplement"]) == set(map(str, seeds)), "BERT 보조 seed 누락")
        for prediction in row["bert_supplement"].values():
            _links(prediction, cohort, "M03", odi, raw_calls, linked)
    settled = {key for key, row in raw_calls.items() if row["attempt_status"] != "reserved"}
    require(linked == settled, "예측·파일럿과 연결되지 않은 호출 로그가 있습니다.")
    case_times = {(row["cohort"], row["odi"], row["method_id"], row["seed"]): row
                  for row in timing["cases"]}
    require(len(case_times) == len(timing["cases"]), "시간 로그에 중복 조인 키가 있습니다.")
    primary = prepared.config["supervised_initial_values"]["bert"]["primary_seed"]
    for case in records:
        cohort, odi = case["cohort"], case["odi"]
        for method, prediction in case["methods"].items():
            key = (cohort, odi, method, primary if method == "M03" else None)
            require(key in case_times, "사례별 시간 로그 누락")
            time_record = case_times.pop(key)
            observed = time_record["timing"]
            attempts = [raw_calls[ref] for ref in prediction["attempt_ids"]]
            if attempts:
                expected_time = {"case_elapsed_seconds": sum(row["elapsed_seconds"] for row in attempts),
                                 "inference_seconds": sum(row["inference_seconds"] for row in attempts),
                                 "parse_seconds": sum(row["parse_seconds"] for row in attempts),
                                 "retrieval_seconds": 0.0,
                                 "retry_seconds": sum(row["elapsed_seconds"] for row in attempts[1:])}
                compare(expected_time, observed, "API 사례별 시간 재계산")
            elif method in LOCAL_METHODS:
                if archived is not None:
                    require(observed is None and time_record.get("source") == ARCHIVED_PREDICTION_SOURCE,
                            "재사용한 기준선에 현재 추론 시간을 기록했습니다.")
                else:
                    require(observed is not None and nonnegative(observed["case_elapsed_seconds"])
                            and observed["case_elapsed_seconds"] == observed["inference_seconds"],
                            "로컬 추론 시간 기록 오류")
            else:
                require(observed is None, "미실행 사례에 시간값이 있습니다.")
        for seed in seeds:
            time_record = case_times.pop((cohort, odi, "M03", seed))
            if archived is not None:
                require(time_record["timing"] is None and time_record.get("source") == ARCHIVED_PREDICTION_SOURCE,
                        "재사용한 BERT 보조 seed에 현재 추론 시간을 기록했습니다.")
            else:
                require(nonnegative(time_record["timing"]["case_elapsed_seconds"]), "BERT 보조 seed 추론 시각 오류")
    require(not case_times, "매칭되지 않은 사례별 시간 로그가 있습니다.")
    references = {name: file_hash(run_dir / name) for name in LOGS}
    recalculated = summarize(prepared, gold, records, calls, timing, billing, lock, references)
    compare(recalculated, results, "results.json")
    compare(build_page_data(prepared, run_dir.name), page, "page_data.json")
    budget = recalculated["accounting"]["budget"]
    confirmed = (budget["actual_confirmed"] and budget["unconfirmed_attempts"] == 0
                 and not budget["unconfirmed_local_evaluation_methods"])
    require(not budget["known_or_observed_over_cap"] and budget["invoice_accounts_for_known_charges"],
            "예산 상한 또는 실제 청구 합계 검증 실패")
    return {"classification_metrics": "passed", "selection_lock": "passed", "evidence": "passed",
            "page_data_sources": "passed", "cost_and_time_recalculation": "passed",
            "billing": "confirmed" if confirmed else "pending",
            "status": "passed" if confirmed and results["coverage"]["all_15_completed"] else "partial",
            "all_15_completed": results["coverage"]["all_15_completed"],
            "evaluation_cases": {cohort: len(prepared.splits[cohort]) for cohort in EVALUATION_COHORTS},
            "evaluation_cases_combined": len(records),
            "numeric_absolute_tolerance": NUMERIC_ABS_TOLERANCE, "api_attempts": len(calls)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = verify_artifacts(prepare(args.root), args.run_dir)
    except (ValueError, KeyError, FileNotFoundError, TypeError) as error:
        print(f"검증 실패 | {error}", file=sys.stderr)
        return 1
    write_json(args.run_dir / "verification.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
