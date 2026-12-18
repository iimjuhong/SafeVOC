"""Import the locked first-submission baseline artifacts into a paid run."""
import os
from dataclasses import replace
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

from .baseline_inputs import baseline_inputs
from .data import EVALUATION_COHORTS, PROTOCOL, SETTINGS, require
from .freeze import write_once
from .io import file_hash, read_json, value_hash, write_json

FIRST_SUBMISSION_INPUTS = Path("code/baseline_20261204_inputs.json")
FIRST_SUBMISSION_INPUTS_SHA256 = "4b87ceff1abc88f5dbb1c326b052a8402d6e8122e726424addfdc113ce2bf9ba"
FIRST_SUBMISSION_LOCK_SHA256 = "94103c73a7d4296cafab38d4231e5d14125c8ba3b5243e6fe63d69424cfeae3b"
FIRST_SUBMISSION_PREDICTIONS_SHA256 = "21417aa7a97a2eb8e4a99b71285f3570e01b9508503e16cf73bb0493b8aefae5"
SOURCE_LOCK = "partial_baseline_lock.json"
SOURCE_VALIDATION = "baseline_validation_predictions.json"
SOURCE_RUNTIME = "baseline_runtime.json"
REUSE_RECORD = "baseline_reuse.json"
BERT_VALIDATION_CHECK = "baseline_bert_validation_check.json"
BERT_MANIFEST = "bert/checkpoints.json"
ARCHIVED_PREDICTION_SOURCE = "first_submission_saved_prediction"


def verify_first_submission(prepared, source_run):
    source_run = Path(source_run).resolve()
    spec_path = prepared.root / FIRST_SUBMISSION_INPUTS
    require(file_hash(spec_path) == FIRST_SUBMISSION_INPUTS_SHA256, "1차 제출 학습 입력 기준 해시가 다릅니다.")
    spec = read_json(spec_path)
    require(spec["training_inputs"] == baseline_inputs(prepared),
            "1차 제출과 현재 원문·학습/검증 분할·라벨 또는 학습 설정이 다릅니다.")
    source_lock = source_run / SOURCE_LOCK
    require(source_lock.is_file(), f"1차 제출 기준선 파일을 Drive에 올려 주세요 ({source_lock}).")
    require(file_hash(source_lock) == spec["source_partial_lock_sha256"] == FIRST_SUBMISSION_LOCK_SHA256,
            "1차 제출 기준선 잠금 해시가 다릅니다.")
    lock = read_json(source_lock)
    require(lock["execution_id"] == spec["source_execution_id"]
            and lock["source_hashes"][SETTINGS.as_posix()] == spec["source_settings_sha256"]
            and lock["source_hashes"][PROTOCOL.as_posix()] == spec["source_protocol_sha256"],
            "학습 입력 기준과 1차 제출 잠금의 출처가 다릅니다.")
    files = {**lock["model_files"], SOURCE_RUNTIME: lock["runtime_sha256"], SOURCE_VALIDATION: lock["validation_sha256"]}
    for relative, digest in files.items():
        path = (source_run / relative).resolve()
        require(path.is_relative_to(source_run) and path.is_file(), f"1차 제출 기준선 파일이 없습니다 ({relative}).")
        require(file_hash(path) == digest, f"1차 제출 기준선 파일 해시가 다릅니다 ({relative}).")
    return lock


def _copy_artifact(source, dest, digest):
    if dest.exists():
        require(file_hash(dest) == digest, f"현재 실행 폴더에 다른 기준선 파일이 있습니다 ({dest.name}).")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            with source.open("rb") as stream:
                copyfileobj(stream, output)
            output.close()
            require(file_hash(temporary) == digest, f"전송한 기준선 파일 해시가 다릅니다 ({dest.name}).")
            os.replace(temporary, dest)
        finally:
            temporary.unlink(missing_ok=True)


def _bert_validation_matches(bert, documents, expected):
    import torch

    from .bert import pooled_logits

    matches = {}
    with torch.inference_mode():
        for seed, reference in expected.items():
            model = bert.load_seed(seed)
            predictions = [int(pooled_logits(model, bert.tokenizer, [doc], bert.device).argmax().item()) + 1
                           for doc in documents]
            matches[str(seed)] = sum(actual == saved for actual, saved in zip(predictions, reference))
            del model
    return {"device": str(bert.device), "matches_by_seed": matches,
            "match": all(count == len(documents) for count in matches.values())}


def check_bert_validation(bert, queries, path):
    import torch

    from .bert import window_inputs

    require(all(len(reference) == len(queries) for reference in bert.validation.values()),
            "BERT 저장 검증 예측의 사례 수가 다릅니다.")
    docs = [window_inputs(bert.tokenizer, query.summary, bert.metadata["window"]) for query in queries]
    attempts = [_bert_validation_matches(bert, docs, bert.validation)]
    if not attempts[-1]["match"] and bert.device.type != "cpu":
        bert = replace(bert, device=torch.device("cpu"))
        attempts.append(_bert_validation_matches(bert, docs, bert.validation))
    check = {"validation_count": len(queries), "attempts": attempts,
             "accepted_device": str(bert.device) if attempts[-1]["match"] else None}
    write_json(path, check)
    require(check["accepted_device"] is not None,
            "BERT의 CPU 검증 재추론도 1차 제출 저장 예측과 다릅니다.")
    return bert, check


def first_submission_prediction_ref(lock):
    reuse = lock["effective"].get("baseline_reuse")
    if reuse is None:
        return None
    require(reuse["source_partial_lock_sha256"] == FIRST_SUBMISSION_LOCK_SHA256
            and reuse["source_predictions_sha256"] == FIRST_SUBMISSION_PREDICTIONS_SHA256
            and reuse["source_execution_id"] == "baselines-20261204",
            "평가에 사용할 1차 제출 기준선 출처 해시가 다릅니다.")
    return {"execution_id": reuse["source_execution_id"], "file": "predictions.json",
            "sha256": reuse["source_predictions_sha256"]}


def load_first_submission_predictions(prepared, run_dir, lock, queries, gold):
    from .artifacts import LOCAL_METHODS

    ref = first_submission_prediction_ref(lock)
    path = Path(run_dir).parent / ref["execution_id"] / ref["file"]
    require(path.is_file(), f"1차 제출 평가 예측을 Drive에 올려 주세요 ({path}).")
    require(file_hash(path) == FIRST_SUBMISSION_PREDICTIONS_SHA256, "1차 제출 평가 예측 해시가 다릅니다.")
    archive = read_json(path)
    order = [(cohort, odi) for cohort in EVALUATION_COHORTS for odi in prepared.splits[cohort]]
    require(archive["execution_id"] == ref["execution_id"] and archive["stage"] == 1
            and [(r["cohort"], r["odi"]) for r in archive["records"]] == order,
            "1차 제출과 현재 평가 사례 순서·범위가 다릅니다.")
    presets = prepared.config["supervised_initial_values"]["bert"]["supplemental_seeds"]
    local = {}
    for row in archive["records"]:
        cohort, odi = row["cohort"], row["odi"]
        require(row["summary"] == queries[cohort][odi] and row["gold_grade"] == gold[odi]
                and set(row["bert_supplement"]) == set(map(str, presets)),
                "1차 제출 평가 원문·라벨 또는 BERT 보조 seed가 다릅니다.")
        local[odi] = {"methods": {method: row["methods"][method] for method in sorted(LOCAL_METHODS)},
                      "bert_supplement": row["bert_supplement"]}
    return local


def reuse_first_submission(prepared, source_run, run_dir):
    from sklearn import __version__ as sklearn_version

    from .baseline import prepare_classical
    from .bert import prepare_bert

    source_run, run_dir = Path(source_run).resolve(), Path(run_dir).resolve()
    require(source_run != run_dir, "보관본 폴더와 현재 실행 폴더를 분리하세요.")
    lock = verify_first_submission(prepared, source_run)
    runtime = read_json(source_run / SOURCE_RUNTIME)
    expected_sklearn = runtime["packages"]["scikit-learn"]
    require(sklearn_version == expected_sklearn,
            f"1차 제출 LR·SVM을 재사용하려면 scikit-learn=={expected_sklearn}을 설치하고 커널을 재시작하세요.")
    validation = read_json(source_run / SOURCE_VALIDATION)
    require(validation["odi_order"] == [query.odi for query in prepared.validation],
            "1차 제출과 현재 검증 사례 순서가 다릅니다.")
    training_sha = value_hash(baseline_inputs(prepared))
    records = lock["model_files"]
    archived_bert = read_json(source_run / BERT_MANIFEST)
    saved_bert = {**archived_bert, "training_inputs_sha256": training_sha}
    saved_classical = {"training_inputs_sha256": training_sha, "artifact_sha256": records["classical.joblib"]}
    classical_path, bert_path = run_dir / "classical_inputs.json", run_dir / BERT_MANIFEST
    legacy_classical = {"sources": lock["source_hashes"], "artifact_sha256": records["classical.joblib"]}
    for path, accepted in ((classical_path, (saved_classical, legacy_classical)),
                           (bert_path, (saved_bert, archived_bert))):
        if path.is_file():
            require(read_json(path) in accepted, f"현재 실행 폴더에 다른 기준선 기록이 있습니다 ({path.name}).")
    for relative, digest in records.items():
        if relative != BERT_MANIFEST:
            _copy_artifact(source_run / relative, run_dir / relative, digest)
    for path, payload in ((classical_path, saved_classical), (bert_path, saved_bert)):
        if not path.is_file() or read_json(path) != payload:
            write_json(path, payload)
    classical = prepare_classical(prepared, run_dir, load_only=True)
    reuse_path = run_dir / REUSE_RECORD
    prior = read_json(reuse_path) if reuse_path.is_file() else {}
    prior_check = prior.get("bert_validation_check")
    recorded_device = prior_check["accepted_device"] if prior_check is not None else None
    bert = prepare_bert(prepared, run_dir, device=recorded_device, load_only=True)
    primary = prepared.config["supervised_initial_values"]["bert"]["primary_seed"]
    require({**classical.validation, "M03": bert.validation.get(primary)} == validation["methods"]
            and {str(seed): grades for seed, grades in bert.validation.items()} == validation["bert_seeds"],
            "불러온 기준선의 저장 검증 예측이 1차 제출 기록과 다릅니다.")
    check_path = run_dir / BERT_VALIDATION_CHECK
    if prior_check is None:
        bert, validation_check = check_bert_validation(bert, prepared.validation, check_path)
    else:
        require(read_json(check_path) == prior_check and str(bert.device) == recorded_device,
                "저장된 BERT 검증 대조 기록 또는 장치가 다릅니다.")
        validation_check = prior_check
    provenance = {"source_execution_id": lock["execution_id"], "source_partial_lock_sha256": FIRST_SUBMISSION_LOCK_SHA256,
                  "source_validation_sha256": lock["validation_sha256"], "training_inputs_sha256": training_sha,
                  "source_predictions_sha256": FIRST_SUBMISSION_PREDICTIONS_SHA256,
                  "bert_validation_check": validation_check,
                  "training_platform": runtime["platform"], "bert_training_device": runtime["bert_device"],
                  "training_packages": runtime["packages"], "validation_predictions_reused": True}
    if prior and prior_check is None:
        require(all(provenance.get(key) == val for key, val in prior.items()), "기존 기준선 재사용 출처가 다릅니다.")
        write_json(reuse_path, provenance)
    return classical, bert, write_once(reuse_path, provenance)
