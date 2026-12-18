"""Recompute published stage-one metrics without model files or private call logs."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from safevoc.artifacts import _cohort
from safevoc.data import EVALUATION_COHORTS, _read_evaluation_gold, prepare, require
from safevoc.freeze import validation_scores
from safevoc.io import file_hash, read_json, value_hash
from safevoc.metrics import representatives
from validate_artifacts import compare


def verify_public(root, run_dir):
    prepared = prepare(root)
    lock = read_json(run_dir / "validation_lock.json")
    require(lock["hash"] == value_hash({k: v for k, v in lock.items() if k != "hash"})
            and lock["validation_sha256"] == file_hash(run_dir / "validation_predictions.json"),
            "⑦ 잠금 기록 또는 검증 예측 해시 불일치")
    source_differences = {name for name in lock["source_hashes"].keys() | prepared.hashes.keys()
                          if lock["source_hashes"].get(name) != prepared.hashes.get(name)}
    source_zip = prepared.config["data"]["source_zip"]
    if source_zip in source_differences:
        # prepare() has already verified that the retained member is byte-identical to the pinned raw CSV.
        with ZipFile(root / source_zip) as public_source:
            require(public_source.namelist() == [prepared.config["data"]["zip_member"]],
                    "공개 ZIP에는 검증된 원문 CSV 한 개만 있어야 합니다.")
    require(source_differences <= {"code/DECISIONS.md", source_zip}, "실행 이후 공개 원천 또는 설정이 변경됐습니다.")
    val = read_json(run_dir / "validation_predictions.json")
    scores = validation_scores(prepared, val)
    compare(lock["scores"], scores, "검증 점수")
    compare(lock["selected"], representatives(prepared.plan, scores), "검증 대표")
    results, outputs = (read_json(run_dir / name) for name in ("results.json", "predictions.json"))
    require(results["selection"]["lock_sha256"] == lock["hash"] and outputs["source_hashes"] == lock["source_hashes"],
            "공개 실행의 결과 또는 예측이 잠금 기록과 다릅니다.")
    records = outputs["records"]
    require([(row["cohort"], row["odi"]) for row in records]
            == [(cohort, odi) for cohort in EVALUATION_COHORTS for odi in prepared.splits[cohort]],
            "평가 코호트 및 ODI 범위 불일치")
    gold = {odi: grade for cohort in EVALUATION_COHORTS for odi, grade in _read_evaluation_gold(prepared, cohort).items()}
    require(all(row["gold_grade"] == gold[row["odi"]] and set(row["methods"]) == set(scores) for row in records),
            "평가 정답 또는 방법 ID 불일치")
    cohorts = {name: [row for row in records if row["cohort"] == name] for name in EVALUATION_COHORTS}
    for name, rows in cohorts.items():
        compare(_cohort(rows, gold, prepared, lock), results[name], name)
    compare({**_cohort(records, gold, prepared, lock), "supplementary": True},
            results["combined_151"], "combined_151")
    subset = [row for row in cohorts["test_main"] if row["odi"] in prepared.sensitivity]
    compare({**_cohort(subset, gold, prepared, lock, sensitivity=True), "parent_cohort": "test_main"},
            results["sensitivity"], "sensitivity")
    return {name: len(rows) for name, rows in cohorts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    counts = verify_public(args.root, args.run_dir)
    print("공개 평가 지표·CI·검증 대표 재계산 통과 | " + " / ".join(f"{key} {n}건" for key, n in counts.items()))


if __name__ == "__main__":
    main()
