"""Freeze generation, then independently seal validation predictions and selection."""
from pathlib import Path

from .data import require
from .io import file_hash, now, read_json, value_hash, write_json
from .metrics import macro_f1, representatives

GENERATION = "generation_frozen.json"
PILOT = "pilot_results.json"
VALIDATION = "validation_predictions.json"
LOCK = "validation_lock.json"


def code_hashes(root):
    return {path.relative_to(root).as_posix(): file_hash(path)
            for path in sorted((root / "code").glob("**/*.py"))
            if "tests" not in path.parts and ".venv" not in path.parts and "runs" not in path.parts}


def write_once(path, payload):
    path = Path(path)
    if path.is_file():
        saved = read_json(path)
        require(value_hash(saved) == value_hash(payload), f"동결 파일이 기존 내용과 다릅니다 ({path.name}).")
        return saved
    write_json(path, payload)
    return payload


def validation_scores(prepared, val):
    ids = [query.odi for query in prepared.validation]
    require(val["cohort"] == "validation" and val["odi_order"] == ids and len(ids) == len(set(ids)),
            "검증 예측 ID/순서 불일치")
    expected = [method["method_id"] for method in prepared.plan["methods"]]
    require(set(val["methods"]) == set(expected), "검증 방법 누락")
    gold = [prepared.validation_gold[odi] for odi in ids]
    scores = {}
    for method in expected:
        rows = val["methods"][method]
        require([row["odi"] for row in rows] == ids, f"검증 예측 범위 불일치 ({method})")
        require(all(row["status"] != "not_executed" for row in rows),
                f"미실행 검증 사례가 있어 대표 선택을 중단합니다 ({method}).")
        scores[method] = macro_f1(gold, [row["sentinel"] for row in rows])
    return scores


def generation_record(prepared, run_dir):
    run_dir = Path(run_dir)
    path = run_dir / GENERATION
    require(path.is_file(), "⑥ 파일럿 길이와 공통 생성 상한을 먼저 동결하세요.")
    record = read_json(path)
    require(record["hash"] == value_hash({key: value for key, value in record.items() if key != "hash"}),
            "⑥ 동결 기록의 자체 해시가 일치하지 않습니다.")
    require(record["source_hashes"] == prepared.hashes and record["code_hashes"] == code_hashes(prepared.root),
            "⑥ 동결 이후 설정·원천·코드가 변경됐습니다.")
    require(file_hash(run_dir / PILOT) == record["pilot_sha256"], "⑥ 동결 이후 파일럿 값이 변경됐습니다.")
    return record


def _sealed(value):
    return {**value, "hash": value_hash(value)}


def seal_generation(prepared, run_dir, pilot, runtime, budget_check):
    run_dir = Path(run_dir)
    path = run_dir / GENERATION
    if path.is_file():
        record = generation_record(prepared, run_dir)
        require(record["runtime_sha256"] == value_hash(runtime), "⑥ 동결 이후 청구/환산 계약이 변경됐습니다.")
        return record
    rule = prepared.config["generation"]["main_max_tokens_rule"]
    require(rule["rule_id"] == "validation_pilot_max_generation_tokens_times_2",
            "구현된 생성 토큰 산정 규칙과 설정이 다릅니다.")
    maximum = max(case["max_complete_generation"] for case in pilot["cases"])
    require(maximum > 0, "완결 생성 토큰을 확인할 수 없습니다.")
    return write_once(path, _sealed({"stage": 1, "state": "generation_frozen", "common_cap": True,
                      "frozen_at": now(), "pilot_sha256": file_hash(run_dir / PILOT),
                      "pilot_seed": pilot["seed"], "pilot_odi": pilot["odi"],
                      "rule_id": rule["rule_id"], "observed_max": maximum, "cap": 2 * maximum,
                      "source_hashes": prepared.hashes, "code_hashes": code_hashes(prepared.root),
                      "budget_check": budget_check, "runtime_sha256": value_hash(runtime)}))


def stage2_representatives(selected):
    return {"llm": selected["llm"], "baseline": selected["baseline"]}


def seal_representatives(prepared, run_dir, val, model_files, effective):
    run_dir = Path(run_dir)
    generation = generation_record(prepared, run_dir)
    scores = validation_scores(prepared, val)
    selected = representatives(prepared.plan, scores)
    stage2 = stage2_representatives(selected)
    if (run_dir / LOCK).is_file():
        saved = verify_lock(prepared, run_dir)
        require(saved["scores"] == scores and saved["selected"] == selected, "대표 잠금 결과가 바뀌었습니다.")
        return saved
    write_once(run_dir / VALIDATION, val)
    return write_once(run_dir / LOCK, _sealed({"stage": 1, "state": "representatives_locked",
                      "execution_id": run_dir.name, "locked_at": now(), "generation": generation,
                      "validation_sha256": file_hash(run_dir / VALIDATION),
                      "source_hashes": prepared.hashes, "scores": scores, "selected": selected, "stage2_selected": stage2,
                      "model_files": model_files, "effective": effective}))


def verify_lock(prepared, run_dir, *, verify_files=True):
    run_dir = Path(run_dir)
    require((run_dir / LOCK).is_file(), "평가 잠금: ⑦ 검증 31건으로 대표 선택을 먼저 잠그세요.")
    lock = read_json(run_dir / LOCK)
    require(lock["state"] == "representatives_locked" and lock["stage"] == 1
            and lock["execution_id"] == run_dir.name and lock["source_hashes"] == prepared.hashes
            and lock["hash"] == value_hash({key: value for key, value in lock.items() if key != "hash"}),
            "검증 잠금과 실행 맥락이 일치하지 않습니다.")
    if verify_files:
        require(lock["generation"] == generation_record(prepared, run_dir), "동결 생성 설정 불일치")
        require(file_hash(run_dir / VALIDATION) == lock["validation_sha256"], "검증 예측 해시 불일치")
        scores = validation_scores(prepared, read_json(run_dir / VALIDATION))
        require(lock["scores"] == scores and lock["selected"] == representatives(prepared.plan, scores),
                "검증 대표 선택 재계산 불일치")
        require(lock.get("stage2_selected") == stage2_representatives(lock["selected"]),
                "검증 잠금의 2단계 계열별 대표 불일치")
        for relative, expected in lock["model_files"].items():
            path = (run_dir / relative).resolve()
            require(path.is_relative_to(run_dir.resolve()) and file_hash(path) == expected,
                    f"잠금 후 모델 파일이 변경됐습니다 ({relative}).")
    return lock
