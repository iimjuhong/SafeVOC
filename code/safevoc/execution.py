"""Notebook phase operations. Evaluation only opens after the persisted validation seal."""
import importlib.metadata
import platform
import sys
from collections import defaultdict
from statistics import mean
from pathlib import Path
from time import perf_counter

from .budget import BudgetStop, cost_usd, in_won, limit_check, post_pilot_preflight
from .data import EVALUATION_COHORTS, STAGE2_COHORT, evaluation_gold, open_evaluation, require
from .freeze import (GENERATION, LOCK, PILOT, VALIDATION, generation_record, seal_generation,
                     seal_representatives, verify_lock, write_once)
from .io import effective_parameters, file_hash, read_json, value_hash, write_json
from .llm import RETRY_STATUS, ExecutionStop, plan_calls
from .parsing import no_output, supervised_output
from .prompts import pilot_queries


def runtime_details():
    packages = {}
    for name in ("numpy", "scikit-learn", "torch", "transformers", "tiktoken", "openai", "ipykernel"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": packages,
            "concurrency": 1, "execution_mode": "serial"}


def _generation_context_for_requests(requests, api, cap):
    for request in requests:
        limit_check(request, cap, api.runtime)


def _call_reservations(requests, api, cap):
    attempts = 1 + api.config["retry"]["additional_attempts_total_per_request"]
    return sum(in_won(cost_usd(api.prompts.models[row["family"]]["price_snapshot"],
                              row["input_tokens_estimate"], cap), api.fx) * attempts for row in requests)


def _requests(prompts, queries, cohort):
    return [(method, query, prompts.build(method, query, cohort)) for method in prompts.methods for query in queries]


def run_pilot(prepared, prompts, api, run_dir):
    run_dir = Path(run_dir)
    path = run_dir / PILOT
    if path.is_file():
        record = read_json(path)
        require(record["runtime_sha256"] == value_hash(api.runtime), "파일럿 이후 청구/환산 계약이 변경됐습니다.")
        return record
    cap = prepared.config["generation"]["pilot_max_tokens"]
    queries = pilot_queries(prepared)
    requests = _requests(prompts, queries, "validation")
    _generation_context_for_requests([row[2] for row in requests], api, cap)
    # Use per-attempt reservations when resuming a partly completed pilot.
    if not api.ledger.rows():
        api.ledger.check_remaining(_call_reservations([row[2] for row in requests], api, cap))
    cases = []
    for method, query, request in requests:
        case_cap = cap
        observations = []
        while True:
            result = api.call(request, query, "pilot", case_cap)
            if result["budget_stop"]:
                raise BudgetStop(result["budget_stop"])
            for attempt in result["attempts"]:
                observations.append({key: attempt[key] for key in ("attempt_id", "finish_reason", "tokens",
                                    "attempt_status", "max_tokens", "estimated_krw")})
            last = observations[-1]
            if last["attempt_status"] != "truncated":
                break
            case_cap *= 2
        measured = [row["tokens"]["generated_tokens"] for row in observations if row["finish_reason"] == "stop"]
        if (last["finish_reason"] != "stop" or not measured or any(amount is None for amount in measured)
                or any(row["tokens"]["generated_tokens"] > row["max_tokens"] for row in observations
                       if row["finish_reason"] == "stop")):
            raise ExecutionStop(f"{method}: 파일럿 완결 토큰 또는 max_tokens의 실효 범위를 확인하지 못했습니다.")
        cases.append({"method_id": method, "odi": query.odi, "prompt_sha256": request["prompt_sha256"],
                      "observations": observations, "max_complete_generation": max(measured)})
    return write_once(path, {"stage": 1, "cohort": "validation_pilot", "seed": prepared.protocol["pilot_seed"],
                      "odi": [query.odi for query in queries], "initial_cap": cap, "cases": cases,
                      "source_hashes": prepared.hashes, "runtime_sha256": value_hash(api.runtime)})


def pilot_timing_estimate(pilot, ledger_rows, plan):
    """Project serial API times from observed pilot attempts, including retries."""
    by_id = {row["attempt_id"]: row for row in ledger_rows if row["phase"] == "pilot"}
    elapsed, counts = {}, {}
    for case in pilot["cases"]:
        attempts = [by_id[row["attempt_id"]] for row in case["observations"]]
        family = attempts[0]["family"]
        elapsed[family] = elapsed.get(family, 0) + sum(row["elapsed_seconds"] for row in attempts)
        counts[family] = counts.get(family, 0) + 1
    per_case = {family: seconds / counts[family] for family, seconds in elapsed.items()}
    return {"basis": "pilot serial API time excluding local preparation and disk writes",
            "pilot_api_minutes": sum(elapsed.values()) / 60,
            "estimated_api_minutes": {phase: sum(row["calls"] * per_case[family] for family, row in models.items()) / 60
                                      for phase, models in plan["phases"].items() if phase != "pilot"}}


def freeze_generation(prepared, prompts, api, run_dir):
    pilot = read_json(Path(run_dir) / PILOT)
    keys = {(method, query.odi) for method in prompts.methods for query in pilot_queries(prepared)}
    require(pilot["source_hashes"] == prepared.hashes and pilot["runtime_sha256"] == value_hash(api.runtime)
            and len(keys) == len(pilot["cases"]) == len({(row["method_id"], row["odi"]) for row in pilot["cases"]})
            and keys == {(row["method_id"], row["odi"]) for row in pilot["cases"]},
            "파일럿 범위·실행 설정 불일치")
    if (Path(run_dir) / GENERATION).is_file():
        return seal_generation(prepared, run_dir, pilot, api.runtime, {})
    maximum = max(row["max_complete_generation"] for row in pilot["cases"])
    cap = maximum * 2
    requests = _requests(prompts, prepared.validation, "validation")
    _generation_context_for_requests([row[2] for row in requests], api, cap)
    budget = measured_preflight(prepared, prompts, api, cap, run_dir / "post_pilot_budget.json",
                                phases=("validation", *EVALUATION_COHORTS, STAGE2_COHORT))
    return seal_generation(prepared, run_dir, pilot, api.runtime, budget)


def measured_preflight(prepared, prompts, api, cap, path, *, phases, stage2_method=None, stage2_remaining=None,
                       single_attempt_reserve_krw=0.0, announce=True):
    from .stage2 import projected_stage2_count

    ledger_rows = api.ledger.rows()
    calls = defaultdict(list)
    pilot = defaultdict(list)
    for row in ledger_rows:
        if row["phase"] == "pilot":
            if row.get("tokens", {}).get("input_tokens") is not None and row["tokens"]["generated_tokens"] is not None:
                pilot[row["method_id"]].append(row)
        else:
            calls[row["phase"], row["method_id"], row["odi"]].append(row)
    require(set(pilot) == set(prompts.methods), "모든 방법의 파일럿 실측 사용량이 필요합니다.")
    pilot_attempts = [row for row in ledger_rows if row["phase"] == "pilot"]
    pilot_cases = {(row["method_id"], row["odi"]) for row in pilot_attempts}
    retry_rate = (len(pilot_attempts) - len(pilot_cases)) / len(pilot_cases)
    n_attempts = 1 + api.config["retry"]["additional_attempts_total_per_request"]
    allowed = api.config["retry"]["allowed"]
    stage2_count = projected_stage2_count(prepared) if stage2_remaining is None else stage2_remaining
    plan = plan_calls(prepared, prompts, api.runtime, main_cap=cap, stage2_count=max(1, stage2_count))
    methods = plan["method_input_means"]
    counts = {phase: count for phase, count in plan["base_calls"].items() if phase in ("validation", *EVALUATION_COHORTS)}
    counts = {phase: count // len(methods) for phase, count in counts.items()}
    points = {}
    for method, rows in pilot.items():
        price = prompts.models[methods[method]["family"]]["price_snapshot"]
        input_mean = mean(row["tokens"]["input_tokens"] for row in rows)
        cache_mean = mean(row["tokens"]["cached_input_tokens"] or 0 for row in rows)
        output_mean = mean(row["tokens"]["generated_tokens"] for row in rows)
        estimate_mean = mean(row["input_tokens_estimate"] for row in rows)
        points[method] = {"cost_usd": cost_usd(price, input_mean, output_mean, cache_mean),
                          "input_cost_usd": cost_usd(price, input_mean, 0, cache_mean),
                          "pilot_input_estimate_mean": estimate_mean,
                          "reported_cached_input_mean": cache_mean,
                          "all_pilot_attempts": len([row for row in pilot_attempts if row["method_id"] == method]),
                          "observed_attempts": len(rows)}

    def projection(method, count, length=None):
        info = methods[method]
        frozen_length = info["mean_input_tokens"]
        rate = points[method]
        unit = rate["cost_usd"]
        if length is None:
            length = frozen_length
        else:
            unit += rate["input_cost_usd"] * (length - frozen_length) / max(1, rate["pilot_input_estimate_mean"])
            unit = max(0.0, unit)
        price = prompts.models[info["family"]]["price_snapshot"]
        # A planning allowance. The ledger still reserves the exact prompt plus output ceiling per call.
        pilot_max = max(row["input_tokens_estimate"] for row in pilot[method])
        reservation = in_won(cost_usd(price, max(length, pilot_max), cap), api.fx)
        worst_reference = in_won(cost_usd(price, length, cap), api.fx)
        return {"calls": count, "expected_krw": in_won(count * unit, api.fx),
                "single_reserve_krw": reservation if count else 0,
                "worst_reference_krw": count * n_attempts * worst_reference}

    details = {}
    stage2_candidates = {}
    for phase in phases:
        if phase == STAGE2_COHORT:
            ids = [stage2_method] if stage2_method else list(methods)
            for method in ids:
                family = methods[method]["family"]
                length = methods[method]["mean_input_tokens"] if stage2_method else max(plan["stage2_condition_input_means"][family])
                stage2_candidates[method] = projection(method, stage2_count, length)
            worst = max(stage2_candidates, key=lambda method: stage2_candidates[method]["expected_krw"])
            details[phase] = {worst: stage2_candidates[worst]}
        else:
            details[phase] = {}
            for method in methods:
                completed = sum(1 for (cohort, method_id, _), rows in calls.items()
                                if cohort == phase and method_id == method and rows[-1]["attempt_status"] != "reserved"
                                and (len(rows) >= n_attempts or RETRY_STATUS.get(rows[-1]["attempt_status"]) not in allowed))
                count = counts[phase] - completed
                require(count >= 0, "남은 실행 건수가 장부와 맞지 않습니다.")
                details[phase][method] = projection(method, count)
    items = [row for methods_in_phase in details.values() for row in methods_in_phase.values()]
    forecast = {"expected_by_phase_krw": {phase: sum(row["expected_krw"] for row in methods_in_phase.values())
                                          for phase, methods_in_phase in details.items()},
                "retry_rate_applied": max(retry_rate, api.config["budget"]["forecast_retry_rate_floor"]),
                "one_attempt_reserve_krw": max(single_attempt_reserve_krw,
                    *(row["single_reserve_krw"] for row in [*items, *stage2_candidates.values()])),
                "worst_reference_krw": sum(row["worst_reference_krw"] for phase, methods_in_phase in details.items()
                                           if phase != STAGE2_COHORT for row in methods_in_phase.values())
                    + max((row["worst_reference_krw"] for row in stage2_candidates.values()), default=0),
                "by_phase_method": details, "stage2_candidates": stage2_candidates,
                "stage2_locked_method": stage2_method}
    try:
        report = post_pilot_preflight(api.ledger, forecast, {"case_count": len(pilot_cases), "retry_rate": retry_rate,
                                                             "by_method": points}, path)
    except BudgetStop:
        report = read_json(path)
        print(f"실측 기준 {report['projected_total_krw']:,.0f}원 | 최악 예약 참고 {forecast['worst_reference_krw']:,.0f}원")
        raise
    if announce:
        lines = " · ".join(f"{name} {value:,.0f}원" for name, value in report["remaining_by_phase_krw"].items())
        print(f"잔여 비용 예상 {lines} | 기지출·가산 포함 {report['projected_total_krw']:,.0f}원 / "
              f"{report['cap_krw']:,.0f}원 | 최악 예약 참고 {forecast['worst_reference_krw']:,.0f}원")
    return report


def _simple_validation(prepared, predictions):
    require(len(predictions) == len(prepared.validation), "지도학습 검증 예측 개수 불일치")
    return [{"odi": query.odi, **supervised_output(grade), "attempt_ids": []}
            for query, grade in zip(prepared.validation, predictions)]


def select_and_lock(prepared, prompts, api, classical, bert, run_dir):
    run_dir = Path(run_dir)
    generation = api.bind_generation()
    if (run_dir / LOCK).is_file():
        return verify_lock(prepared, run_dir)
    raw_validation = {method: _simple_validation(prepared, grades) for method, grades in classical.validation.items()}
    primary = prepared.config["supervised_initial_values"]["bert"]["primary_seed"]
    raw_validation["M03"] = _simple_validation(prepared, bert.validation[primary])
    requests = _requests(prompts, prepared.validation, "validation")
    for method, query, request in requests:
        result = api.call(request, query, "validation", generation["cap"])
        if result["budget_stop"]:
            raise BudgetStop(result["budget_stop"])
        raw_validation.setdefault(method, []).append({"odi": query.odi, **result["prediction"],
                                                       "attempt_ids": result["attempt_ids"]})
    val = {"stage": 1, "cohort": "validation", "odi_order": [query.odi for query in prepared.validation],
           "methods": raw_validation, "bert_supplement": {
               str(seed): _simple_validation(prepared, values) for seed, values in bert.validation.items() if seed != primary}}
    files = {"classical.joblib": file_hash(run_dir / "classical.joblib")}
    for path in sorted((run_dir / "bert").rglob("*")):
        if path.is_file():
            files[path.relative_to(run_dir).as_posix()] = file_hash(path)
    metadata = {"classical": classical.selection, "classical_index": classical.one_off, "bert": bert.metadata,
                "runtime": runtime_details(), "retrieval_vectorizer": effective_parameters(prompts.vectorizer),
                "fixed_odi": list(prompts.fixed_ids), "token_estimate": prepared.protocol["token_estimate"],
                "authentication_precedence": ["secrets", "getpass"],
                "pilot_source": "five_validation_ODIs_selected_by_seed",
                "approved_replacements": "DECISIONS.md"}
    from .baseline_reuse import BERT_VALIDATION_CHECK, REUSE_RECORD

    reuse_path = run_dir / REUSE_RECORD
    if reuse_path.is_file():
        files[REUSE_RECORD] = file_hash(reuse_path)
        files[BERT_VALIDATION_CHECK] = file_hash(run_dir / BERT_VALIDATION_CHECK)
        metadata["baseline_reuse"] = {**read_json(reuse_path), "bert_inference_device": str(bert.device)}
    return seal_representatives(prepared, run_dir, val, files, metadata)


def _timed_local(infer, query):
    clock = perf_counter()
    try:
        result = supervised_output(infer(query))
    except RuntimeError:
        result = no_output("local_inference_failed", llm=False)
    elapsed = perf_counter() - clock
    return result, {"case_elapsed_seconds": elapsed, "inference_seconds": elapsed, "parse_seconds": 0.0,
                    "retrieval_seconds": 0.0, "retry_seconds": 0.0}


def _call_times(attempts, orchestration):
    if not attempts:
        return None
    parse = sum(row["parse_seconds"] for row in attempts)
    inference = sum(row["inference_seconds"] for row in attempts)
    elapsed = sum(row["elapsed_seconds"] for row in attempts) + orchestration
    return {"case_elapsed_seconds": elapsed, "inference_seconds": inference, "parse_seconds": parse,
            "retrieval_seconds": 0.0, "retry_seconds": sum(row["elapsed_seconds"] for row in attempts[1:])}


def evaluate(prepared, prompts, api, bert, run_dir):
    from .baseline_reuse import ARCHIVED_PREDICTION_SOURCE, load_first_submission_predictions

    run_dir = Path(run_dir)
    lock = verify_lock(prepared, run_dir)
    require(lock["generation"]["runtime_sha256"] == value_hash(api.runtime), "평가 청구/환산 계약 불일치")
    path = run_dir / "evaluation_records.json"
    if path.is_file():
        saved = read_json(path)
        require(saved["lock_sha256"] == lock["hash"], "평가 산출물과 잠금 기록 불일치")
        if saved["paid_stop"] is None:
            return saved
    cohorts = {cohort: open_evaluation(prepared, run_dir, cohort) for cohort in EVALUATION_COHORTS}
    subjects = [(cohort, query) for cohort, queries in cohorts.items() for query in queries]
    gold = {odi: grade for cohort in EVALUATION_COHORTS
            for odi, grade in evaluation_gold(prepared, run_dir, cohort).items()}
    archived = None
    if lock["effective"].get("baseline_reuse") is not None:
        queries = {cohort: {query.odi: query.summary for query in rows} for cohort, rows in cohorts.items()}
        archived = load_first_submission_predictions(prepared, run_dir, lock, queries, gold)
    prompts.authorize_evaluation(prepared, run_dir)
    cap = lock["generation"]["cap"]
    requests = [(cohort, method, query, request) for cohort, queries in cohorts.items()
                for method, query, request in _requests(prompts, queries, cohort)]
    single_reserve = max(in_won(cost_usd(prompts.models[request["family"]]["price_snapshot"],
                                       request["input_tokens_estimate"], cap), api.fx)
                         for _, _, _, request in requests)
    measured_preflight(prepared, prompts, api, cap, run_dir / "pre_evaluation_budget.json",
                       phases=(*EVALUATION_COHORTS, STAGE2_COHORT), stage2_method=lock["stage2_selected"]["llm"],
                       single_attempt_reserve_krw=single_reserve, announce=False)
    paid_stop = None
    try:
        _generation_context_for_requests([request for _, _, _, request in requests], api, cap)
    except BudgetStop as error:
        paid_stop = str(error)
    records = {query.odi: {"odi": query.odi, "cohort": cohort, "summary": query.summary,
                           "in_sensitivity_67": cohort == "test_main" and query.odi in prepared.sensitivity,
                           "methods": {}, "bert_supplement": {}} for cohort, query in subjects}
    logs = []
    if archived is not None:
        primary = prepared.config["supervised_initial_values"]["bert"]["primary_seed"]
        for cohort, query in subjects:
            baseline = archived[query.odi]
            records[query.odi].update(baseline)
            methods_and_seeds = [(method, primary if method == "M03" else None) for method in baseline["methods"]]
            methods_and_seeds += [("M03", int(seed)) for seed in baseline["bert_supplement"]]
            logs.extend({"cohort": cohort, "odi": query.odi, "method_id": method, "seed": seed,
                         "timing": None, "source": ARCHIVED_PREDICTION_SOURCE}
                        for method, seed in methods_and_seeds)
    else:
        import joblib
        import torch

        from .bert import pooled_logits, window_inputs

        classical = joblib.load(run_dir / "classical.joblib")
        for method in classical.models:
            for cohort, query in subjects:
                prediction, timings = _timed_local(lambda q: classical.predict_one(method, q), query)
                records[query.odi]["methods"][method] = {**prediction, "attempt_ids": []}
                logs.append({"odi": query.odi, "cohort": cohort, "method_id": method, "seed": None, "timing": timings})
        seeds = prepared.config["supervised_initial_values"]["bert"]
        for seed in seeds["seeds"]:
            model = bert.load_seed(seed)
            is_primary = seed == seeds["primary_seed"]
            for cohort, query in subjects:
                def infer(q):
                    with torch.inference_mode():
                        windows = window_inputs(bert.tokenizer, q.summary, bert.metadata["window"])
                        return int(pooled_logits(model, bert.tokenizer, [windows], bert.device).argmax().item()) + 1

                prediction, timings = _timed_local(infer, query)
                subgroup = records[query.odi]["methods" if is_primary else "bert_supplement"]
                subgroup["M03" if is_primary else str(seed)] = {**prediction, "attempt_ids": []}
                logs.append({"odi": query.odi, "cohort": cohort, "method_id": "M03", "seed": seed, "timing": timings})
            del model
    for cohort, method, query, request in requests:
        prediction, ids, timing = no_output("not_executed", llm=True), [], None
        pre_stop = paid_stop
        if paid_stop is None:
            started = perf_counter()
            try:
                outcome = api.call(request, query, cohort, cap)
                ids = outcome["attempt_ids"]
                prediction = outcome["prediction"]
                timing = _call_times(outcome["attempts"], orchestration=0.0)
                paid_stop = outcome["budget_stop"]
            except (BudgetStop, ExecutionStop) as error:
                paid_stop = str(error)
                # A configuration stop can already have a first billed attempt.
                attempted = [row for row in api.ledger.rows() if row["phase"] == cohort
                             and row["method_id"] == method and row["odi"] == query.odi
                             and row["attempt_status"] != "reserved"]
                if attempted:
                    ids = [row["attempt_id"] for row in attempted]
                    prediction = attempted[-1]["prediction"]
                    timing = _call_times(attempted, orchestration=0.0)
            orchestration = perf_counter() - started
        else:
            orchestration = None
        records[query.odi]["methods"][method] = {**prediction, "attempt_ids": ids}
        logs.append({"odi": query.odi, "cohort": cohort, "method_id": method, "seed": None, "timing": timing,
                     "orchestration_seconds": orchestration, "stop_reason": pre_stop or paid_stop})
    for odi, grade in gold.items():
        records[odi]["gold_grade"] = grade
    record = {"stage": 1, "cohorts": list(EVALUATION_COHORTS), "lock_sha256": lock["hash"],
                      "records": list(records.values()), "timing": logs, "paid_stop": paid_stop,
                      "batch_turnaround_seconds": None, "retrieval_prebuilt": True,
                      "shared_retrieval": {"index_seconds": prompts.index_seconds,
                                           "cache_seconds": sum(row["index_search_seconds"]
                                                                for row in prompts.cache.values()),
                                           "cache_queries": len(prompts.cache)}}
    if paid_stop is not None:
        write_json(run_dir / "evaluation_progress.json", {"lock_sha256": lock["hash"], "stop_reason": paid_stop})
        raise ExecutionStop(paid_stop)
    if path.is_file():  # Replace an incomplete record produced by older versions on resume.
        write_json(path, record)
        return record
    return write_once(path, record)
