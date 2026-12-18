"""Supplementary review-load analysis. Validation selects the operating point."""
from collections import defaultdict
from math import isfinite
from pathlib import Path

from .artifacts import LOCAL_METHODS, PREDICTIONS_FILE
from .data import EVALUATION_COHORTS, open_evaluation, require
from .freeze import VALIDATION, verify_lock, write_once
from .io import file_hash, now, read_json, value_hash, write_json
from .metrics import rate
from .parsing import supervised_output

ADDENDUM = "code/analysis_plan_v1_3_addendum.md"
DECISIONS = "code/DECISIONS.md"
OP_LOCK = "operating_point_lock.json"
OP_RESULTS = "operating_points.json"
SCENARIO_LABEL = "측정값이 아니라 시나리오 계산"


def verify_addendum(root):
    digest = file_hash(root / ADDENDUM)
    decisions = (root / DECISIONS).read_text(encoding="utf-8").splitlines()
    require(any("LLM 결과 열람 전 기록" in entry and f"`{digest}`" in entry for entry in decisions),
            "운영점 부록의 SHA-256이 결정 기록과 다릅니다.")
    return digest


def threshold_for(gold, scores):
    require(len(gold) == len(scores), "운영점 검증 점수·정답 길이 불일치")
    critical = [score for grade, score in zip(gold, scores) if grade == 4]
    if not critical or any(score is None or not isfinite(score) for score in scores):
        return None
    return min(critical)


def flags_for(predictions, rule, *, scores=None, threshold=None):
    require(all(pred["status"] != "not_executed" for pred in predictions), "미실행 사례의 운영점은 계산할 수 없습니다.")
    if rule == "S":
        if threshold is None or scores is None or any(score is None or not isfinite(score) for score in scores):
            return None
        require(len(scores) == len(predictions), "운영점 평가 점수·예측 길이 불일치")
        return [score >= threshold for score in scores]
    require(rule in {"A", "B"}, "운영점 규칙 오류")
    return [p["sentinel"] in {3, 4} or
            (rule == "B" and (p["uncertain"] is True or p["sentinel"] in {0, -1})) for p in predictions]


def operating_metrics(gold, flags):
    if flags is None:
        return None
    require(len(gold) == len(flags) and all(g in {1, 2, 3, 4} for g in gold), "운영점 평가 벡터 오류")
    critical = [flag for grade, flag in zip(gold, flags) if grade == 4]
    high = [flag for grade, flag in zip(gold, flags) if grade >= 3]
    low = [flag for grade, flag in zip(gold, flags) if grade <= 2]
    flagged = rate(sum(flags), len(gold))
    return {"grade4_recall": rate(sum(critical), len(critical), wilson=True),
            "high_risk_recall": rate(sum(high), len(high), wilson=True),
            "flag_rate": flagged, "false_alarm_rate": rate(sum(low), len(low)),
            "reviews_per_100": None if flagged["value"] is None else 100 * flagged["value"]}


def daily_scenarios(metrics):
    high = metrics["high_risk_recall"]["value"] if metrics is not None else None
    low = metrics["false_alarm_rate"]["value"] if metrics is not None else None
    return {"label": SCENARIO_LABEL, "rows": [
        {"daily_volume": volume, "high_risk_prevalence": prevalence,
         "expected_reviews_per_day": None if high is None or low is None else
         volume * (prevalence * high + (1 - prevalence) * low)}
        for volume in (100, 1000) for prevalence in (0.05, 0.10, 0.20)]}


def _combinations(gold, predictions, scores, thresholds):
    return {f"{method}:{rule}": operating_metrics(gold, flags_for(
                values, rule, scores=scores.get(method), threshold=thresholds.get(method)))
            for method, values in sorted(predictions.items())
            for rule in (("A", "S") if method in LOCAL_METHODS else ("A", "B"))}


def choose_operating_point(validation):
    valid = {key: row for key, row in validation.items()
             if row is not None and row["grade4_recall"]["value"] is not None}
    require(valid, "검증 정답 4등급이 있는 운영점 조합이 없습니다.")
    # The denominators are shared by every candidate on validation 31.
    key = min(valid, key=lambda name: (-valid[name]["grade4_recall"]["hits"],
                                      valid[name]["flag_rate"]["hits"], name))
    method, rule = key.split(":")
    recall = valid[key]["grade4_recall"]
    return {"method_id": method, "rule": rule, "validation_grade4_100_percent": recall["hits"] == recall["n"]}


def local_scores(queries, classical, bert):
    import torch

    from .bert import pooled_logits, window_inputs

    feature = classical.vectorizer.transform([query.summary for query in queries])
    lr, svm = classical.models["M01"], classical.models["M02"]
    high_lr = [i for i, label in enumerate(lr.classes_) if label >= 3]
    margins = svm.decision_function(feature)
    high_svm = [i for i, label in enumerate(svm.classes_) if label >= 3]
    low_svm = [i for i, label in enumerate(svm.classes_) if label <= 2]
    scores = {"M01": lr.predict_proba(feature)[:, high_lr].sum(axis=1).tolist(),
              "M02": (margins[:, high_svm].max(axis=1) - margins[:, low_svm].max(axis=1)).tolist(),
              "M03": []}
    model = bert.load_seed(bert.metadata["primary_seed"])
    with torch.inference_mode():
        for query in queries:
            windows = window_inputs(bert.tokenizer, query.summary, bert.metadata["window"])
            logits = pooled_logits(model, bert.tokenizer, [windows], bert.device)
            scores["M03"].append(float(logits.softmax(dim=1)[0, 2:].sum().item()))
    return scores


def _validation_analysis(prepared, predictions, classical, bert):
    queries = prepared.validation
    gold = [prepared.validation_gold[query.odi] for query in queries]
    scores = local_scores(queries, classical, bert)
    thresholds = {method: threshold_for(gold, values) for method, values in scores.items()}
    metrics = _combinations(gold, predictions, scores, thresholds)
    llm = {key: value for key, value in metrics.items() if key.split(":", 1)[0] not in LOCAL_METHODS}
    return {"thresholds": thresholds, "validation_metrics": metrics, "selected": choose_operating_point(metrics),
            "selected_llm_only": choose_operating_point(llm) if llm else None}


def freeze_operating_point(prepared, classical, bert, run_dir):
    run_dir = Path(run_dir)
    lock = verify_lock(prepared, run_dir)
    addendum_hash = verify_addendum(prepared.root)
    path = run_dir / OP_LOCK
    binding = {"scope": "llm_results_unseen_at_protocol_freeze", "addendum_sha256": addendum_hash,
               "validation_lock_sha256": lock["hash"], "validation_predictions_sha256": lock["validation_sha256"]}
    if path.is_file():
        saved = read_json(path)
        require(all(saved[key] == value for key, value in binding.items())
                and saved["hash"] == value_hash({key: val for key, val in saved.items() if key != "hash"}),
                "운영점 검증 잠금 해시가 다릅니다.")
        return saved
    require(not (run_dir / PREDICTIONS_FILE).exists() and not (run_dir / "evaluation_records.json").exists()
            and not (run_dir / "evaluation_progress.json").exists(), "운영점 대표를 평가 전에 잠그세요.")
    val = read_json(run_dir / VALIDATION)["methods"]
    payload = {**binding, **_validation_analysis(prepared, val, classical, bert), "locked_at": now(),
               "bert_scoring_device": str(bert.device)}
    return write_once(path, {**payload, "hash": value_hash(payload)})


def _evaluation_report(rows, scores, point, *, scope):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["cohort"]].append(index)
    groups["combined_151"] = list(range(len(rows)))
    cohorts = {}
    for cohort, indices in groups.items():
        cases = [rows[i] for i in indices]
        predictions = {method: [row["methods"][method] for row in cases] for method in cases[0]["methods"]
                       if all(row["methods"][method]["status"] != "not_executed" for row in cases)}
        require(len(predictions) == (3 if scope == "baseline_post_hoc" else 15), "운영점 평가에 미실행 방법이 있습니다.")
        selected = point["selected"]
        selected_key = f"{selected['method_id']}:{selected['rule']}"
        metrics = _combinations([row["gold_grade"] for row in cases], predictions,
                                {m: [vals[i] for i in indices] for m, vals in scores.items()}, point["thresholds"])
        llm = point["selected_llm_only"]
        llm_key = f"{llm['method_id']}:{llm['rule']}" if llm else None
        cohorts[cohort] = {"supplementary": cohort == "combined_151", "n": len(cases), "metrics": metrics,
                           "daily_review_scenarios": daily_scenarios(metrics[selected_key]),
                           "llm_only_representative": {"metrics": metrics[llm_key],
                                                       "daily_review_scenarios": daily_scenarios(metrics[llm_key])}
                           if llm_key else None}
    return {"scope": scope, "baseline_analysis": "사후 계산", "validation": point, "cohorts": cohorts,
            "overall_selection_limitation": "기준선 S 임계값의 분석 규칙은 기존 기준선 평가 결과 열람 후 정의했다."}


def report_operating_points(prepared, classical, bert, run_dir):
    run_dir = Path(run_dir)
    require((run_dir / OP_LOCK).is_file(), "⑦에서 운영점 대표를 먼저 잠그세요.")
    point = freeze_operating_point(prepared, classical, bert, run_dir)
    require(point["bert_scoring_device"] == str(bert.device), "운영점 검증과 평가의 BERT 장치를 맞추세요.")
    records = read_json(run_dir / PREDICTIONS_FILE)["records"]
    queries = [query for cohort in EVALUATION_COHORTS for query in open_evaluation(prepared, run_dir, cohort)]
    require([row["odi"] for row in records] == [query.odi for query in queries], "운영점 평가 코호트 순서가 다릅니다.")
    report = _evaluation_report(records, local_scores(queries, classical, bert), point, scope="preregistered_llm_comparison")
    write_json(run_dir / OP_RESULTS, report)
    return report
