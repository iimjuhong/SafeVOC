"""Embed SafeVOC's four JSON documents in the single-file project page."""
import argparse
import ast
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "safevoc-page-draft/index.html"
SITE = ROOT / "site/index.html"
PLAN = ROOT / "research/20261203/analysis_plan_v1_2_simplified/SafeVOC_Statistical_Analysis_Plan_v1_2.json"
PAGE_INSTRUCTIONS = ROOT / "deliverables/safevoc_poc_v1_1/03_Project_Page_Instruction.txt"
STAGE2 = ROOT / "deliverables/safevoc_poc_v1_1/stage2"
CATALOG = ROOT / "research/20261203/stage2_sources/SafeVOC_Official_Event_Catalog_r1.json"
NAMES = ("results", "predictions", "page_data", "signals")


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: 최상위 JSON 값은 객체여야 합니다.")
    return data


def prompt_output_fields():
    source = ROOT / "code/safevoc/parsing.py"
    for statement in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "FIELDS" for target in statement.targets
        ):
            return list(ast.literal_eval(statement.value))
    raise ValueError("판정 출력 필드를 읽을 수 없습니다.")


def preview_results(plan, page_data, protocol, stage2):
    assignment = re.search(r"(\d+)선\s*(\d+)번", PAGE_INSTRUCTIONS.read_text(encoding="utf-8"))
    confidence = re.search(r"Wilson(\d+)", plan["secondary_safety_metrics"]["recall_grade4"])
    version = re.search(r"v\d+(?:\.\d+)+", plan["plan_id"])
    stage = re.match(r"stage(\d+)", stage2["stage2_revision"])
    if not (assignment and confidence and version and stage):
        raise ValueError("페이지용 과제 번호, 신뢰수준, 분석계획 버전 또는 분석 단계가 없습니다.")
    cohort_sizes = page_data["splits"]["sizes"]
    comparisons = plan["comparison_policy"]
    representatives = stage2["representatives"]
    return {
        "state": "not_executed",
        "method_registry": [
            {"method_id": row["method_id"], "family": row["family"], "condition": row["condition"],
             "model": page_data.get("models", {}).get(row["family"], row["model"])}
            for row in plan["methods"]
        ],
        "presentation": {
            "assignment": {"collection": int(assignment[1]), "item": int(assignment[2])},
            "release_label": "1차 제출본 · 실험 실행 전",
            "baseline_release_label": "1차 제출본 · 부분 실행(고전 NLP·BERT)",
            "citation_year": int(read_json(CATALOG)["verified_on"][:4]),
            "cohort_combined_n": cohort_sizes["test_main"] + cohort_sizes["test_ext"],
            "sensitivity_n": len(plan["sensitivity"]["remaining_ids"]),
            "review_note": protocol["review_type"],
            "analysis_version": version[0],
            "within_family_pairs": comparisons["within_family_pairs"],
            "comparison_count": len(comparisons["within_family_pairs"]) + comparisons["between_family_pairs"],
            "metric_label": "Macro-F1",
            "grade_metric_label": "F1",
            "ci_percent": int(confidence[1]),
            "rag_k": stage2["retrospective"]["retrieval_top_k"],
            "diagram": {
                "output_fields": prompt_output_fields(),
                "signal_stage": int(stage[1]),
                "signal_representatives": representatives["LLM_representatives"] + representatives["baseline_representatives"]
            }
        }
    }


def stage2_context(settings, catalog):
    recommendation = settings["recommendation"]
    return {
        "official_events": catalog["events"],
        "additional_vehicles": catalog["selected_additional_vehicle_years"],
        "official_catalog_revision": catalog["catalog_revision"],
        "recommendation": recommendation,
        "representative_roles": settings["metrics"]["agreement"]["pair"],
        "provenance": {"official_catalog": CATALOG.name, "settings": "SafeVOC_Stage2_Settings_r1.json"}
    }


def bind(html, name, data):
    pattern = re.compile(rf'(<script type="application/json" id="{name}">).*?(</script>)', re.S)
    # Escaping the less-than sign prevents untrusted data from closing the script element.
    serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).replace("<", r"\u003c")
    updated, count = pattern.subn(lambda match: f"{match[1]}\n{serialized}\n{match[2]}", html)
    if count != 1:
        raise ValueError(f"HTML에 {name} JSON 블록이 정확히 하나 있어야 합니다.")
    return updated


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(content)
            output.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DRAFT)
    for name in NAMES:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)
    parser.add_argument("--output", type=Path, action="append", help="반복 가능. 기본 출력은 초안과 site/index.html.")
    args = parser.parse_args()

    try:
        page_data = read_json(args.page_data or ROOT / "code/page_data.json")
        settings = read_json(STAGE2 / "SafeVOC_Stage2_Settings_r1.json")
        baseline = preview_results(read_json(PLAN), page_data, read_json(ROOT / "code/stage1_protocol.json"), settings)
        results = {**baseline, **read_json(args.results)} if args.results else baseline
        predictions = read_json(args.predictions) if args.predictions else {"state": "not_executed", "records": []}
        signals = read_json(args.signals or ROOT / "code/signals.json")
        catalog = read_json(CATALOG)
        context = stage2_context(settings, catalog)
        signals = {**context, **signals, "official_events": context["official_events"]}
        documents = dict(zip(NAMES, (results, predictions, page_data, signals)))
        outputs = args.output or [DRAFT, SITE]
        mock = any(data.get("state") == "fixture" for data in documents.values())
        if mock and any(path.resolve() == DRAFT.resolve() or SITE.parent.resolve() in (path.resolve(), *path.resolve().parents)
                        for path in outputs):
            raise ValueError("모의 데이터는 초안과 site/ 바깥의 --output 경로로만 내보낼 수 있습니다.")
        html = args.template.read_text(encoding="utf-8")
        for name, document in documents.items():
            html = bind(html, name, document)
        for path in outputs:
            write_atomic(path, html)
            print(path)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"내장 실패 | {error}\n")


if __name__ == "__main__":
    main()
