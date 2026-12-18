"""Audit the fixed split and project only the permitted model inputs."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from .io import digest, file_hash, indexed_csv, read_json

PACKAGE = Path("deliverables/safevoc_poc_v1_1")
SETTINGS = PACKAGE / "SafeVOC_Execution_Settings_v1_1.json"
PROTOCOL = Path("code/stage1_protocol.json")
EVALUATION_COHORTS = ("test_main", "test_ext")
STAGE2_COHORT = "stage2_full"
EXT_COLUMNS = {"ext_order", "cohort", "gold_grade", "gold_status", "eligible_for_eval",
               "user_decision", "user_modified", "rubric_revision", "rubric_sha256"}
RAW_COLUMNS = {"make", "model", "model_year", "date_received", "date_incident", "summary",
               "source_url", "collected_on"}
LABEL_COLUMNS = {"summary", "human_risk_level", "human_review_status", "human_codes",
                 "human_evidence_quote", "rubric_revision", "rubric_sha256"}
DEV_COLUMNS = {"summary", "review_order", "proposed_v1_1_risk_level", "proposed_v1_1_status",
               "proposed_v1_1_codes", "original_human_risk_level", "original_human_codes"}
TRACE_FLAGS = {"train": "effective_supervised_training", "validation": "validation_eligible",
               "test_main": "test_scoring_eligible", "rag": "classification_rag_eligible"}
TRACE_COLUMNS = {*TRACE_FLAGS.values(), "review_order", "risk_level", "review_status",
                 "risk_codes", "incident_text_group", "reporter_risk_group", "current_role"}
RELEASE_KEYS = {"train": "training_odi", "validation": "validation_odi",
                "test_main": "test_odi", "rag": "rag_odi"}


@dataclass(frozen=True, repr=False)
class Query:
    odi: str
    summary: str


@dataclass(frozen=True, repr=False)
class Example:
    query: Query
    grade: int
    rule_code: str
    quotes: tuple
    review_order: int

    def model_example(self):
        quote = next((quote for quote in self.quotes if quote in self.query.summary), None)
        require(quote is not None, f"학습 예시 원문 일치 인용 누락 (ODI {self.query.odi})")
        return {"summary": self.query.summary, "output": {"grade": self.grade,
                "rule_code": self.rule_code, "evidence_quote": quote, "uncertain": False}}


@dataclass(frozen=True, repr=False)
class Prepared:
    root: Path
    config: dict
    protocol: dict
    plan: dict
    release: dict
    splits: dict
    train: tuple
    validation: tuple
    validation_gold: dict
    sensitivity: frozenset
    hashes: dict
    audit: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def root_from(path):
    path = Path(path).resolve()
    for candidate in (path, *path.parents):
        if (candidate / SETTINGS).is_file() and (candidate / PROTOCOL).is_file():
            return candidate
    raise FileNotFoundError("SafeVOC 프로젝트 루트를 찾을 수 없습니다. SAFEVOC_ROOT를 지정하세요.")


def check_splits(release, sizes, trace):
    splits = {}
    for name, field in RELEASE_KEYS.items():
        ids = tuple(release[field])
        require(all(type(odi) is str and odi.isascii() and odi.isdecimal() for odi in ids),
                f"분할 ODI 문자열 형식 오류 ({name})")
        require(len(ids) == len(set(ids)) == sizes[name], f"분할 건수·중복 오류 ({name})")
        require(set(ids) == {odi for odi, row in trace.items() if row[TRACE_FLAGS[name]] == "Y"},
                f"release/감사 추적 분할 불일치 ({name})")
        splits[name] = ids
    train, val, test, rag = (set(splits[name]) for name in RELEASE_KEYS)
    require(not (train & val or train & test or val & test), "학습·검증·평가 ID 교집합")
    require(rag < train, "검색 풀이 학습의 부분집합이 아님")
    splits["fixed"] = tuple(sorted(train - rag, key=lambda odi: int(trace[odi]["review_order"])))
    require(set(splits["fixed"]) == {odi for odi, row in trace.items() if row["current_role"] == "고정 예시"},
            "고정 예시와 감사 추적의 ID 불일치")
    group_owners = {}
    for name in ("train", "validation", "test_main"):
        for odi in splits[name]:
            row = trace[odi]
            require(row["review_status"] == "확정" and row["current_role"] != "제외",
                    f"비확정·격리 사례 혼입 ({name}, ODI {odi})")
            require(not row["reporter_risk_group"], f"격리 대상 신고군 혼입 ({name}, ODI {odi})")
            group = row["incident_text_group"]
            if group:
                require(group_owners.setdefault(group, name) == name, f"동일 사건 분할 교집합 ({name})")
    main_groups = [trace[odi]["incident_text_group"] for odi in splits["test_main"]
                   if trace[odi]["incident_text_group"]]
    require(len(main_groups) == len(set(main_groups)), "평가 표본에서 동일 사건의 중복 추출 단위를 발견했습니다.")
    return splits


def check_extension(rows, manifest, text_groups, splits, raw, release, protocol):
    original_ids = set(splits["train"] + splits["validation"] + splits["test_main"])
    extension_ids = set(rows)
    require(original_ids.isdisjoint(extension_ids), "확장 표본과 기존 분할의 ODI 교집합")
    require(original_ids | extension_ids <= raw.keys() and original_ids | extension_ids <= text_groups.keys(),
            "확장 분할과 대조할 원문·텍스트 집단 메타데이터 누락")
    original_groups = {text_groups[odi] for odi in original_ids}
    ext_groups = {text_groups[odi] for odi in extension_ids}
    require(None not in original_groups | ext_groups and "" not in original_groups | ext_groups,
            "텍스트 집단 ID 누락")
    require(original_groups.isdisjoint(ext_groups) and len(ext_groups) == len(rows),
            "확장 표본에 기존 분할과 공통이거나 확장 내 중복인 텍스트 집단이 있습니다.")
    original_summaries = {raw[odi]["summary"] for odi in original_ids}
    ext_summaries = {raw[odi]["summary"] for odi in extension_ids}
    require("" not in ext_summaries and original_summaries.isdisjoint(ext_summaries)
            and len(ext_summaries) == len(rows), "확장 표본에 동일 원문 또는 빈 원문이 있습니다.")
    cohort = protocol["cohort"]
    require(manifest["cohort"] == cohort and manifest["total"] == len(rows)
            and manifest["eligible_confirmed"] == protocol["eligible"]
            and manifest["user_modified"] == 0 and manifest["user_decisions"] == {"동의": len(rows)},
            "확장 검토·코호트 매니페스트 불일치")
    statuses = {"확정", "잠정", "판정보류"}
    revision = f"{release['rubric_version']}-{release['rubric_revision'].rsplit('-', 1)[-1]}"
    for row in rows.values():
        require(row["cohort"] == cohort and row["eligible_for_eval"] in {"Y", "N"}
                and row["gold_status"] in statuses and row["user_decision"] == "동의"
                and row["user_modified"] == "N" and row["rubric_revision"] == revision
                and row["rubric_sha256"] == release["rubric_sha256"],
                f"확장 데이터 라벨·상태·기준 확인 실패 (ODI {row['odi_number']})")
        require((row["eligible_for_eval"] == "Y") == (row["gold_status"] == "확정"),
                f"확장 평가 자격과 확정 상태가 다릅니다 (ODI {row['odi_number']})")
    ordered = sorted(rows.values(), key=lambda row: int(row["ext_order"]))
    require([int(row["ext_order"]) for row in ordered] == list(range(1, len(rows) + 1)),
            "확장 표본 순번 누락·중복")
    chosen = [row for row in ordered if row["eligible_for_eval"] == "Y"]
    grades = dict(Counter(row["gold_grade"] for row in chosen))
    require(len(chosen) == protocol["eligible"] and set(grades) == {"1", "2", "3", "4"}
            and grades == manifest["confirmed_grade_counts"], "확장 표본의 등급·분포·건수 불일치")
    return tuple(row["odi_number"] for row in chosen), dict(sorted(grades.items()))


def _checked_label(odi, raw, row, trace, release, development=False, approved_code_orders=()):
    prefix = "proposed_v1_1_" if development else "human_"
    review_status = "status" if development else "review_status"
    codes = row[prefix + "codes"]
    grade = row[prefix + "risk_level"]
    require(raw["summary"] and raw["summary"] == row["summary"], f"원문 불일치 (ODI {odi})")
    require(grade in {"1", "2", "3", "4"} and row[prefix + review_status] == "확정",
            f"확정 등급 오류 (ODI {odi})")
    approved_mapping = (development and int(row["review_order"]) in approved_code_orders
                        and row["original_human_codes"] == trace["risk_codes"])
    require(grade == trace["risk_level"] and (codes == trace["risk_codes"] or approved_mapping),
            f"라벨·코드와 감사 추적 불일치 (ODI {odi})")
    if development:
        require(grade == row["original_human_risk_level"], f"개발 표본 등급 변경 (ODI {odi})")
    else:
        require(row["rubric_sha256"] == release["rubric_sha256"]
                and row["rubric_revision"] == release["rubric_revision"], f"정렬 라벨 기준 버전 불일치 (ODI {odi})")
    return int(grade), codes


def effective_method_registry(plan, registry, config):
    """Apply the execution registry while keeping the analysis method identities fixed."""
    expected = plan["methods"]
    current = registry["methods"]
    require(registry["source_analysis_plan"] == config["data"]["analysis_plan"]
            and registry["execution_policy_revision"] == config["execution_policy_revision"]
            and len(current) == len(expected), "방법 레지스트리의 원천·버전·개수 불일치")
    backend_fields = {"model", "backend_id"}
    configured = {row["family"]: row["model_id"] for row in config["models"]}
    approved = {method for change in config["model_change_history"] for method in change["method_ids"]}
    for historical, effective in zip(expected, current):
        method = historical["method_id"]
        fields = backend_fields if method in approved else set()
        require({k: v for k, v in historical.items() if k not in fields} ==
                {k: v for k, v in effective.items() if k not in fields}, f"방법 정의 변경 ({method})")
        family = effective["family"]
        if family in configured:
            require(effective["backend_id"] == configured[family], f"방법 레지스트리와 모델 ID 불일치 ({method})")
    return {**plan, "methods": current}


def prepare(root):
    root = root_from(root)
    config = read_json(root / SETTINGS)
    protocol = read_json(root / PROTOCOL)
    data = config["data"]
    release = read_json(root / data["release"])
    registry_path = Path(config["method_registry_file"])
    plan = effective_method_registry(read_json(root / data["analysis_plan"]), read_json(root / registry_path), config)
    base = Path(data["root"])
    audit_root = base / "v1_1_audit"
    audit_manifest = audit_root / "SafeVOC_Final_Audit_Manifest.json"
    review_root = base / "v1_1_review"
    dev_file = review_root / "SafeVOC_Development_50_v1_1_Compatibility.csv"
    dev_source = base / "history_v0_to_v1_0/SafeVOC_Development_50_Annotation.csv"
    review_manifest = review_root / "SafeVOC_Audit_Manifest.json"
    trace_file = audit_root / "SafeVOC_250_Row_Trace.csv"
    analysis_root = Path(data["analysis_plan"]).parent
    sensitivity_file = analysis_root / "SafeVOC_Sensitivity_67_IDs_No_Gold.csv"
    exposure_file = analysis_root / "SafeVOC_Rubric_Exposure_Ledger_100.csv"
    extension = protocol["extension"]
    ext_labels = base / extension["labels"]
    ext_manifest_path = base / extension["manifest"]
    group_file = base / extension["groups"]
    ext_manifest = read_json(root / ext_manifest_path)
    source_hashes = dict(plan["input_hashes"])
    source_hashes[str(ext_labels)] = ext_manifest["labels_sha256"]
    audit = read_json(root / audit_manifest)
    # Historical audit keys contain paths from the authoring Mac. Bind by basename.
    old_dev_hash = {Path(path).name: sha for path, sha in audit["source_hashes_before"].items()}
    dev_hash = next(values[dev_file.name] for values in read_json(root / review_manifest).values()
                    if isinstance(values, dict) and dev_file.name in values)
    source_hashes.update({str(dev_file): dev_hash, str(dev_source): old_dev_hash[dev_source.name],
                          data["raw_csv"]: data["sha256"], release["rubric_file"]: release["rubric_sha256"]})
    from .collection import collection_manifest_path

    track = [SETTINGS, registry_path, Path(config["stage2_settings_file"]), PROTOCOL, Path("code/DECISIONS.md"), Path(data["analysis_plan"]),
             PACKAGE / "01a_LLM_Frozen_Rules.txt", *sorted((root / PACKAGE / "prompts").glob("*.txt")),
             review_manifest, sensitivity_file, exposure_file, Path(data["source_zip"]), ext_manifest_path, group_file]
    addendum = Path("code/analysis_plan_v1_3_addendum.md")
    if (root / addendum).is_file():
        track.append(addendum)
    baseline_input_reference = Path("code/baseline_20261204_inputs.json")
    if (root / baseline_input_reference).is_file():
        track.append(baseline_input_reference)
    manifest_path = collection_manifest_path(config)
    if (root / manifest_path).is_file():
        track.append(manifest_path)
    hashes = {}
    for path in {*map(Path, source_hashes), *track}:
        full = root / path
        name = full.relative_to(root).as_posix()
        hashes[name] = file_hash(full)
        if name in source_hashes:
            require(hashes[name] == source_hashes[name], f"SHA-256 불일치 ({name})")
    require(release["rubric_revision"] == data["rubric_revision"] == plan["rubric_revision"],
            "기준표 revision 불일치")
    with ZipFile(root / data["source_zip"]) as archive, archive.open(data["zip_member"]) as original:
        require(digest(original) == data["sha256"], "원본 ZIP 내부 CSV SHA-256 불일치")
    raw = indexed_csv(root / data["raw_csv"], RAW_COLUMNS)
    require(len(raw) == data["rows"], "원문 행 수 불일치")
    trace = indexed_csv(root / trace_file, TRACE_COLUMNS)
    sizes = {"train": data["train"], "validation": data["validation"], "test_main": data["test"],
             "rag": data["rag_pool"]}
    splits = check_splits(release, sizes, trace)
    ext_rows = indexed_csv(root / ext_labels, EXT_COLUMNS)
    text_groups = read_json(root / group_file)["group_id_by_odi"]
    splits["test_ext"], ext_distribution = check_extension(ext_rows, ext_manifest, text_groups, splits,
                                                            raw, release, extension)
    require(len(splits["fixed"]) == config["retrieval"]["fixed_examples"], "고정 예시 수 불일치")
    require(set.union(*(set(ids) for ids in splits.values())) <= raw.keys(), "원문 코호트 ODI 누락")
    train = indexed_csv(root / release["aligned_train"], LABEL_COLUMNS)
    dev = indexed_csv(root / dev_file, DEV_COLUMNS)
    dev_quotes = indexed_csv(root / dev_source, {"summary", "user_submitted_evidence_quote"})
    test_rows = indexed_csv(root / release["aligned_test"], LABEL_COLUMNS)
    require(not (train.keys() & dev.keys() or dev.keys() & test_rows.keys() or train.keys() & test_rows.keys()),
            "원천 라벨 파일에 중복 ODI가 있습니다.")
    require(set(trace) == train.keys() | dev.keys() | test_rows.keys(), "감사 추적과 라벨 원천 ID 불일치")
    require(set(splits["rag"]) <= train.keys() and set(splits["test_main"]) <= test_rows.keys()
            and set(splits["fixed"] + splits["validation"]) <= dev.keys(), "라벨 원천 ODI 누락")
    labels = {odi: _checked_label(odi, raw[odi], test_rows[odi], trace[odi], release)[0]
              for odi in splits["test_main"]}
    actual_distribution = dict(Counter(str(grade) for grade in labels.values()))
    require(actual_distribution == plan["sample"]["main_grade_counts"] ==
            audit["statistics"]["test_confirmed_grade_counts"], "평가 등급 분포 불일치")
    sensitivity_rows = indexed_csv(root / sensitivity_file, {"review_order"})
    sensitivity = frozenset(sensitivity_rows)
    require(sensitivity == set(plan["sensitivity"]["remaining_ids"]) < labels.keys(),
            "민감도 코호트 ID 불일치")
    exposure = indexed_csv(root / exposure_file, {"review_order", "documented_revision_discussion",
                                                  "in_primary_test", "in_sensitivity_test"})
    require({odi for odi, row in exposure.items() if row["in_primary_test"] == "Y"} == labels.keys()
            and {odi for odi, row in exposure.items() if row["in_sensitivity_test"] == "Y"} == sensitivity,
            "기준 정비 노출 장부와 민감도 코호트 불일치")
    excluded = {int(trace[odi]["review_order"]) for odi in labels.keys() - sensitivity}
    require(excluded == set(plan["sensitivity"]["removed_from_main_orders"]), "민감도 제외 순번 불일치")
    require(dict(Counter(str(labels[odi]) for odi in sensitivity)) ==
            plan["sample"]["sensitivity_grade_counts"], "민감도 등급 분포 불일치")
    examples = []
    fixed = set(splits["fixed"])
    for odi in splits["train"]:
        from_dev = odi in fixed
        row = dev[odi] if from_dev else train[odi]
        grade, code = _checked_label(odi, raw[odi], row, trace[odi], release, from_dev, protocol["approved_development_code_orders"])
        summary = raw[odi]["summary"]
        if from_dev:
            require(dev_quotes[odi]["summary"] == summary, f"개발 원문 불일치 (ODI {odi})")
            cell = dev_quotes[odi]["user_submitted_evidence_quote"]
            delimiter = "\n"
        else:
            cell = row["human_evidence_quote"]
            delimiter = " | "
        quotes = (cell,) if cell and cell in summary else tuple(q for q in cell.split(delimiter) if q)
        example = Example(Query(odi, summary), grade, code, quotes, int(trace[odi]["review_order"]))
        example.model_example()
        examples.append(example)
    approved_orders = protocol["approved_development_code_orders"]
    changed_orders = {int(row["review_order"]) for row in dev.values()
                      if row["proposed_v1_1_codes"] != row["original_human_codes"]}
    require(changed_orders == set(approved_orders), "개발 표본 승인 코드 정비 목록 불일치")
    validation_gold = {
        odi: _checked_label(odi, raw[odi], dev[odi], trace[odi], release, True, approved_orders)[0]
        for odi in splits["validation"]
    }
    report = {"sizes": {name: len(ids) for name, ids in splits.items()},
              "raw_rows": len(raw), "evaluation_grade_counts": dict(sorted(actual_distribution.items())),
              "extension_grade_counts": ext_distribution, "extension_total_reviewed": len(ext_rows),
              "extension_labels_sha256": hashes[str(ext_labels)], "extension_text_groups_disjoint": True,
              "evaluation_combined_rows": len(splits["test_main"]) + len(splits["test_ext"]),
              "sensitivity_rows": len(sensitivity), "rubric_revision": release["rubric_revision"],
              "rubric_sha256": release["rubric_sha256"], "rubric_hash_matches": True,
              "raw_sha256": data["sha256"], "raw_zip_member_hash_matches": True,
              "confirmed_disjoint_groups": True, "evaluation_inference_locked_during_prepare": True,
              "approved_development_code_orders": sorted(changed_orders),
              "validation_trace_code_overrides": [int(dev[odi]["review_order"]) for odi in splits["validation"]
                                                  if dev[odi]["proposed_v1_1_codes"] != trace[odi]["risk_codes"]]}
    validation = tuple(Query(odi, raw[odi]["summary"]) for odi in splits["validation"])
    return Prepared(root, config, protocol, plan, release, splits, tuple(examples), validation,
                    validation_gold, sensitivity, hashes, report)


def open_evaluation(prepared, run_dir, cohort):
    from .freeze import verify_lock

    require(cohort in EVALUATION_COHORTS, "평가 코호트 이름 오류")
    verify_lock(prepared, run_dir)
    return _read_evaluation_queries(prepared, cohort)


def _read_evaluation_queries(prepared, cohort):
    path = prepared.config["data"]["raw_csv"]
    require(file_hash(prepared.root / path) == prepared.hashes[path], "원문 CSV가 잠금 뒤 변경됐습니다.")
    rows = indexed_csv(prepared.root / path, RAW_COLUMNS)
    return tuple(Query(odi, rows[odi]["summary"]) for odi in prepared.splits[cohort])


def evaluation_gold(prepared, run_dir, cohort):
    from .freeze import verify_lock

    require(cohort in EVALUATION_COHORTS, "평가 코호트 이름 오류")
    verify_lock(prepared, run_dir)
    return _read_evaluation_gold(prepared, cohort)


def _read_evaluation_gold(prepared, cohort):
    if cohort == "test_main":
        path, columns, field = prepared.release["aligned_test"], LABEL_COLUMNS, "human_risk_level"
    else:
        path = Path(prepared.config["data"]["root"]) / prepared.protocol["extension"]["labels"]
        columns, field = EXT_COLUMNS, "gold_grade"
    require(file_hash(prepared.root / path) == prepared.hashes[str(path)], "평가 정답이 잠금 뒤 변경됐습니다.")
    rows = indexed_csv(prepared.root / path, columns)
    return {odi: int(rows[odi][field]) for odi in prepared.splits[cohort]}
