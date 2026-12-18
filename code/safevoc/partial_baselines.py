"""Lock the three local baselines before evaluation, independently of the LLM gate."""
from datetime import datetime
from pathlib import Path

from .artifacts import (BILLING_FILE, CALL_FILE, LOCAL_METHODS, PREDICTIONS_FILE,
                        RESULTS_FILE, TIMING_FILE, metadata, summarize)
from .data import (EVALUATION_COHORTS, PACKAGE, SETTINGS, _read_evaluation_gold, _read_evaluation_queries,
                   require)
from .execution import _timed_local, runtime_details
from .freeze import LOCK, code_hashes, write_once
from .io import file_hash, now, read_json, value_hash, write_json
from .metrics import best, macro_f1
from .parsing import no_output
from .stage2 import _local_classifier

PARTIAL_LOCK = "partial_baseline_lock.json"
COMMITMENT = "pre_evaluation_commitment.json"
BASELINE_VALIDATION = "baseline_validation_predictions.json"
BASELINE_RUNTIME = "baseline_runtime.json"
PARTIAL_SCOPE = "baselines_only"
PARTIAL_LOGS = (CALL_FILE, TIMING_FILE, BILLING_FILE, BASELINE_VALIDATION, COMMITMENT, BASELINE_RUNTIME)
DECISIONS = "code/DECISIONS.md"


def _freeze_hashes(prepared):
    paths = [DECISIONS, SETTINGS.as_posix(), (PACKAGE / "01a_LLM_Frozen_Rules.txt").as_posix(),
             prepared.config["data"]["analysis_plan"], prepared.config["method_registry_file"]]
    paths += [name for name in sorted(prepared.hashes) if name.startswith((PACKAGE / "prompts").as_posix() + "/")]
    require(any(name.startswith((PACKAGE / "prompts").as_posix() + "/") for name in paths),
            "동결 프롬프트 기록 누락")
    hashes = {name: file_hash(prepared.root / name) for name in paths}
    require(all(prepared.hashes[name] == digest for name, digest in hashes.items()),
            "기준선 평가 전 동결 파일이 변경됐습니다.")
    return hashes


def record_commitment(prepared, run_dir):
    path = Path(run_dir) / COMMITMENT
    generation = prepared.config["generation"]
    frozen = {"state": "recorded_before_baseline_evaluation", "decisions_sha256": prepared.hashes[DECISIONS],
              "file_hashes": _freeze_hashes(prepared),
              "llm_model_ids": {row["family"]: row["model_id"] for row in prepared.config["models"]},
              "temperature": generation["temperature"], "retry": prepared.config["retry"],
              "main_output_limit_rule": generation["main_max_tokens_rule"]["rule_id"],
              "main_output_limit_formula": generation["main_max_tokens_rule"]["main_candidate_formula"],
              "llm_execution_state": "not_executed", "llm_selection_scope": "validation_31_only",
              "baseline_test_changes_llm_protocol": False}
    require(frozen["main_output_limit_rule"] == "validation_pilot_max_generation_tokens_times_2",
            "사전 승인한 LLM 생성 상한 공식이 다릅니다.")
    if path.is_file():
        prior = read_json(path)
        require({key: prior[key] for key in frozen} == frozen, "평가 전 동결 약속이 기존 파일과 다릅니다.")
        return prior
    return write_once(path, {**frozen, "recorded_at": now()})


def _scores(prepared, predictions):
    ids = [query.odi for query in prepared.validation]
    require(predictions["odi_order"] == ids and set(predictions["methods"]) == LOCAL_METHODS,
            "부분 잠금의 검증 집합·방법 오류")
    settings = prepared.config["supervised_initial_values"]["bert"]
    seeds = predictions["bert_seeds"]
    require(set(seeds) == set(map(str, settings["seeds"]))
            and predictions["methods"]["M03"] == seeds[str(settings["primary_seed"])],
            "BERT 주 seed 또는 보조 seed 혼입")
    gold = [prepared.validation_gold[odi] for odi in ids]
    require(all(len(values) == len(ids) and all(type(grade) is int and 1 <= grade <= 4 for grade in values)
                for values in [*predictions["methods"].values(), *seeds.values()]), "검증 예측 형식 오류")
    return {method: macro_f1(gold, values) for method, values in predictions["methods"].items()}


def seal_baselines(prepared, classical, bert, run_dir):
    run_dir = Path(run_dir)
    require(not (run_dir / LOCK).exists(), "전체 잠금 실행과 기준선 전용 실행 폴더를 분리하세요.")
    commitment = record_commitment(prepared, run_dir)
    path = run_dir / PARTIAL_LOCK
    if path.is_file():
        return verify_baseline_lock(prepared, run_dir)
    primary = prepared.config["supervised_initial_values"]["bert"]["primary_seed"]
    predictions = {"odi_order": [query.odi for query in prepared.validation],
                   "methods": {**classical.validation, "M03": bert.validation[primary]},
                   "bert_seeds": {str(seed): grades for seed, grades in bert.validation.items()}}
    scores = _scores(prepared, predictions)
    for method, record in classical.selection.items():
        require(abs(scores[method] - record["validation_macro_f1"]) <= 1e-12, "LR/SVM 검증 점수 불일치")
    require(abs(scores["M03"] - bert.metadata["seeds"][str(primary)]["validation_macro_f1"]) <= 1e-12,
            "BERT 검증 점수 불일치")
    write_once(run_dir / BASELINE_VALIDATION, predictions)
    runtime_path = run_dir / BASELINE_RUNTIME
    if not runtime_path.is_file():
        write_once(runtime_path, {"training_environment": runtime_details(), "classical_timing": classical.one_off,
                                 "bert_device": bert.metadata["device_name"]})
    files = {"classical.joblib": file_hash(run_dir / "classical.joblib")}
    for saved in sorted((run_dir / "bert").rglob("*")):
        if saved.is_file():
            files[saved.relative_to(run_dir).as_posix()] = file_hash(saved)
    lock = {"state": "baselines_only_locked", "stage": 1, "execution_id": run_dir.name,
            "source_hashes": prepared.hashes, "code_hashes": code_hashes(prepared.root),
            "commitment_sha256": file_hash(run_dir / COMMITMENT), "commitment_recorded_at": commitment["recorded_at"],
            "validation_sha256": file_hash(run_dir / BASELINE_VALIDATION), "runtime_sha256": file_hash(runtime_path),
            "locked_at": now(), "scores": scores, "selected": {"baseline": best(scores), "llm": None},
            "generation": {"state": "awaiting_llm_pilot", "rule_id": commitment["main_output_limit_rule"], "cap": None},
            "model_files": files, "effective": {"bert": bert.metadata, "classical": classical.selection,
                "classical_index": classical.one_off, "runtime": read_json(runtime_path)}}
    return write_once(path, {**lock, "hash": value_hash(lock)})


def verify_baseline_lock(prepared, run_dir):
    run_dir = Path(run_dir)
    path = run_dir / PARTIAL_LOCK
    require(path.is_file(), "기준선 평가 전에 검증 31건 대표를 부분 잠금하세요.")
    lock = read_json(path)
    require(lock["state"] == "baselines_only_locked" and lock["execution_id"] == run_dir.name
            and lock["source_hashes"] == prepared.hashes and lock["code_hashes"] == code_hashes(prepared.root)
            and lock["hash"] == value_hash({key: val for key, val in lock.items() if key != "hash"}),
            "기준선 부분 잠금 해시·범위 불일치")
    require((run_dir / COMMITMENT).is_file(), "기준선 평가 전 동결 약속 파일이 없습니다.")
    commitment = record_commitment(prepared, run_dir)
    require(file_hash(run_dir / COMMITMENT) == lock["commitment_sha256"]
            and datetime.fromisoformat(commitment["recorded_at"]) <= datetime.fromisoformat(lock["locked_at"])
            and file_hash(run_dir / BASELINE_VALIDATION) == lock["validation_sha256"]
            and file_hash(run_dir / BASELINE_RUNTIME) == lock["runtime_sha256"], "부분 잠금 하위 파일 불일치")
    scores = _scores(prepared, read_json(run_dir / BASELINE_VALIDATION))
    require(scores == lock["scores"] and lock["selected"] == {"baseline": best(scores), "llm": None},
            "검증 점수로 다시 고른 기준선 대표와 잠금이 다릅니다.")
    for name, expected in lock["model_files"].items():
        model_file = (run_dir / name).resolve()
        require(model_file.is_relative_to(run_dir.resolve()) and file_hash(model_file) == expected,
                "부분 잠금 모델 해시 불일치")
    return lock


def partial_results(prepared, gold, records, timing, billing, lock, references):
    methods = [method["method_id"] for method in prepared.plan["methods"]]
    combined_scores = {method: lock["scores"].get(method) for method in methods}
    results = summarize(prepared, gold, records, [], timing, billing, {**lock, "scores": combined_scores}, references)
    results["execution_scope"] = PARTIAL_SCOPE
    results["selection"]["validation_file"] = BASELINE_VALIDATION
    results["selection"]["partial_lock_file"] = PARTIAL_LOCK
    results["selection"]["decisions_sha256"] = prepared.hashes[DECISIONS]
    results["method_status"] = {method: {"state": "executed" if method in LOCAL_METHODS else "not_executed",
                                         "display": "실행 완료" if method in LOCAL_METHODS else "미실행"} for method in methods}
    return results


def evaluate_baselines(prepared, bert, run_dir):
    run_dir = Path(run_dir)
    lock = verify_baseline_lock(prepared, run_dir)
    from .bert import pooled_logits, window_inputs
    import torch

    started_at = now()
    ids = [method["method_id"] for method in prepared.plan["methods"]]
    subjects = [(cohort, query) for cohort in EVALUATION_COHORTS for query in _read_evaluation_queries(prepared, cohort)]
    records = {query.odi: {"cohort": cohort, "odi": query.odi, "summary": query.summary,
                           "in_sensitivity_67": cohort == "test_main" and query.odi in prepared.sensitivity,
                           "methods": {method: {**no_output("not_executed", llm=True), "attempt_ids": []}
                                       for method in ids if method not in LOCAL_METHODS},
                           "bert_supplement": {}} for cohort, query in subjects}
    timings = []
    for method in ("M01", "M02"):
        predictor = _local_classifier(method, lock, bert, run_dir)
        for cohort, query in subjects:
            outcome, duration = _timed_local(predictor, query)
            records[query.odi]["methods"][method] = {**outcome, "attempt_ids": []}
            timings.append({"cohort": cohort, "odi": query.odi, "method_id": method, "seed": None, "timing": duration})
    config = prepared.config["supervised_initial_values"]["bert"]
    for seed in config["seeds"]:
        model = bert.load_seed(seed)

        def infer(query):
            with torch.inference_mode():
                windows = window_inputs(bert.tokenizer, query.summary, lock["effective"]["bert"]["window"])
                return int(pooled_logits(model, bert.tokenizer, [windows], bert.device).argmax().item()) + 1

        primary = seed == config["primary_seed"]
        for cohort, query in subjects:
            outcome, duration = _timed_local(infer, query)
            group, key = ("methods", "M03") if primary else ("bert_supplement", str(seed))
            records[query.odi][group][key] = {**outcome, "attempt_ids": []}
            timings.append({"cohort": cohort, "odi": query.odi, "method_id": "M03", "seed": seed, "timing": duration})
        del model
    gold = {odi: grade for cohort in EVALUATION_COHORTS for odi, grade in _read_evaluation_gold(prepared, cohort).items()}
    for odi, record in records.items():
        record["gold_grade"] = gold[odi]
    timing = {"cases": timings, "shared_retrieval": None, "batch_turnaround_seconds": None,
              "inference_device": str(bert.device), "started_at": started_at, "finished_at": now()}
    billing = {"fx": None, "provider": None, "prior_costs": [], "attempt_bills": [],
               "project_actual_total_krw": 0, "project_actual_source": "local_baseline_run_no_paid_api",
               "local_evaluation_bills": [{"cohort": cohort, "method_id": method_id, "krw": 0,
                                           "source": "local_no_api_charge"}
                                          for cohort in EVALUATION_COHORTS for method_id in sorted(LOCAL_METHODS)]}
    write_json(run_dir / CALL_FILE, [])
    write_json(run_dir / TIMING_FILE, timing)
    write_json(run_dir / BILLING_FILE, billing)
    rows = list(records.values())
    write_json(run_dir / PREDICTIONS_FILE, {**metadata(prepared, run_dir.name), "execution_scope": PARTIAL_SCOPE,
              "cohorts": list(EVALUATION_COHORTS), "records": rows,
              "validation_ref": {"file": BASELINE_VALIDATION, "sha256": lock["validation_sha256"]}})
    references = {name: file_hash(run_dir / name) for name in PARTIAL_LOGS}
    result = partial_results(prepared, gold, rows, timing, billing, lock, references)
    write_json(run_dir / RESULTS_FILE, result)
    return result
