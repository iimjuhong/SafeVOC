"""Compute v1.3 operating points for the already reported first-submission baselines."""
import argparse
from dataclasses import replace
from pathlib import Path

from safevoc.artifacts import PREDICTIONS_FILE
from safevoc.baseline import prepare_classical
from safevoc.baseline_reuse import FIRST_SUBMISSION_LOCK_SHA256, verify_first_submission
from safevoc.bert import prepare_bert
from safevoc.data import EVALUATION_COHORTS, _read_evaluation_gold, _read_evaluation_queries, prepare, require
from safevoc.io import now, read_json, write_json
from safevoc.operating_points import _evaluation_report, _validation_analysis, local_scores, verify_addendum
from safevoc.parsing import supervised_output
from safevoc.partial_baselines import BASELINE_VALIDATION


def posthoc(prepared, run_dir, device):
    addendum_hash = verify_addendum(prepared.root)
    lock = verify_first_submission(prepared, run_dir)
    sources = lock["source_hashes"]
    require(all(prepared.hashes.get(key) == digest for key, digest in sources.items()
                if key.startswith("research/") and "/stage2_data/" not in key),
            "1차 제출 기준선 보고서의 원천 평가 자료가 달라졌습니다.")
    archived = replace(prepared, hashes=sources)
    classical = prepare_classical(archived, run_dir, load_only=True)
    bert = prepare_bert(archived, run_dir, device=device, load_only=True)
    historical_validation = read_json(run_dir / BASELINE_VALIDATION)
    require(historical_validation["odi_order"] == [query.odi for query in prepared.validation],
            "1차 제출 검증 자료의 ODI 순서가 다릅니다.")
    validation = {method: [supervised_output(grade) for grade in grades]
                  for method, grades in historical_validation["methods"].items()}
    point = {**_validation_analysis(prepared, validation, classical, bert), "computed_at": now(),
             "addendum_sha256": addendum_hash, "source_partial_lock_sha256": FIRST_SUBMISSION_LOCK_SHA256,
             "bert_scoring_device": str(bert.device)}
    gold = {odi: grade for cohort in EVALUATION_COHORTS for odi, grade in _read_evaluation_gold(prepared, cohort).items()}
    saved_predictions = read_json(run_dir / PREDICTIONS_FILE)
    require(saved_predictions["source_hashes"] == sources, "기존 기준선 평가 예측 원천 불일치")
    rows = saved_predictions["records"]
    query_scope = [(cohort, query) for cohort in EVALUATION_COHORTS for query in _read_evaluation_queries(prepared, cohort)]
    require([(row["cohort"], row["odi"]) for row in rows] == [(cohort, query.odi) for cohort, query in query_scope]
            and all(row["gold_grade"] == gold[row["odi"]] for row in rows), "기존 기준선 평가 코호트·정답 불일치")
    scores = local_scores([query for _, query in query_scope], classical, bert)
    return _evaluation_report(rows, scores, point, scope="baseline_post_hoc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    report = posthoc(prepare(args.root), args.run_dir, args.device)
    output = args.run_dir / "operating_points_posthoc.json"
    write_json(output, report)
    print(f"기준선 운영점 사후 계산 저장 | {output.name}")
