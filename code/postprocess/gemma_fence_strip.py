"""Repeat Gemma scoring after a single outer Markdown fence removal."""
import json
import re
from collections import Counter

from safevoc.data import EVALUATION_COHORTS, PACKAGE, require
from safevoc.io import file_hash, read_json
from safevoc.metrics import classification, paired
from safevoc.parsing import ParseError, allowed_codes, inspect_output, load_output

GEMMA = ("M13", "M14", "M15")
FENCE = re.compile(r"\A[ \t\r\n]*(?P<open>`{3,}|~{3,})(?:[ \t]*json)?[ \t]*\r?\n"
                   r"(?P<body>[\s\S]*?)\r?\n[ \t]*(?P<close>`{3,}|~{3,})[ \t\r\n]*\Z", re.I)


def strip_outer_fence(content):
    match = FENCE.fullmatch(content) if isinstance(content, str) else None
    if match and match["open"][0] == match["close"][0] and len(match["close"]) >= len(match["open"]):
        return match["body"]
    return None


def replay(prediction, attempt, summary, codes):
    if not (attempt and prediction["status"] == "parse_error" and attempt["finish_reason"] == "stop"
            and attempt["error_kind"] == "invalid_json" and isinstance(attempt["raw_response"], str)):
        return prediction, "not_eligible"
    raw = json.loads(attempt["raw_response"])
    content = raw["choices"][0]["message"].get("content")
    stripped = strip_outer_fence(content)
    if stripped is None:
        return prediction, "no_full_outer_fence"
    try:
        parsed = load_output(stripped)
    except ParseError:
        return prediction, "still_parse_error"
    return inspect_output(parsed, summary, codes), "reparsed"


def build_gemma(prepared, run_dir, outputs, calls):
    raw = {row["attempt_id"]: row for row in calls}
    validation = read_json(run_dir / "validation_predictions.json")
    codes = allowed_codes((prepared.root / PACKAGE / "01a_LLM_Frozen_Rules.txt").read_text(encoding="utf-8"))
    queries = {row.odi: row.summary for row in prepared.validation}
    references = {"validation": [(odi, queries[odi], prepared.validation_gold[odi],
                                  {m: validation["methods"][m][i] for m in GEMMA})
                                 for i, odi in enumerate(validation["odi_order"])]}
    for name in EVALUATION_COHORTS:
        references[name] = [(row["odi"], row["summary"], row["gold_grade"], row["methods"])
                            for row in outputs["records"] if row["cohort"] == name]
    cohorts = {}
    boot = prepared.plan["bootstrap"]
    for name in (*references, "combined_151"):
        rows = references[name] if name in references else [row for c in EVALUATION_COHORTS for row in references[c]]
        gold = [row[2] for row in rows]
        methods = {}
        for method in GEMMA:
            cases = []
            for odi, summary, _, predictions in rows:
                initial = predictions[method]
                ids = initial["attempt_ids"]
                attempt = raw[ids[-1]] if ids else None
                scope = name if name in references else next(c for c in EVALUATION_COHORTS if odi in prepared.splits[c])
                require(attempt is None or (attempt["phase"], attempt["method_id"], attempt["odi"]) == (scope, method, odi),
                        "Gemma 저장 응답 조인 오류")
                adjusted, state = replay(initial, attempt, summary, codes)
                cases.append({"odi": odi, "attempt_id": ids[-1] if ids else None, "fence_strip": state,
                              "strict_sentinel": initial["sentinel"], "adjusted_sentinel": adjusted["sentinel"],
                              "strict_status": initial["status"], "adjusted_status": adjusted["status"],
                              "adjusted_evidence_status": adjusted["evidence"]["status"],
                              "adjusted_field_errors": adjusted["field_errors"]})
            vectors = {kind: [row[f"{kind}_sentinel"] for row in cases] for kind in ("strict", "adjusted")}
            if name == "validation":
                scores = {key: classification(gold, vector) for key, vector in vectors.items()}
                delta = scores["adjusted"]["macro_f1"] - scores["strict"]["macro_f1"]
                paired_delta = {"delta": delta}
            else:
                pair = paired(gold, vectors, [("adjusted", "strict")], seed=boot["rng_seed"], resamples=boot["resamples"])
                scores, paired_delta = pair["methods"], pair["differences"][0]
            methods[method] = {"fence_outcomes": dict(Counter(row["fence_strip"] for row in cases)),
                               "strict": scores["strict"], "adjusted": scores["adjusted"],
                               "macro_f1_difference": paired_delta, "cases": cases}
        cohorts[name] = {"n": len(rows), "methods": methods}
    return {"state": "complete", "analysis": "Gemma 코드 블록 제거 사후 민감도 분석",
            "source_policy": "선택 규칙에서 채택한 마지막 시도의 stop/invalid_json에만 적용",
            "transformation": "출력 전체를 감싼 단일 Markdown fence(언어 생략 또는 json)만 제거하고 동결 파서 재사용",
            "new_api_calls": 0, "main_analysis_changed": False, "representatives_reselected": False,
            "decision_reference": "code/DECISIONS.md 항목 26",
            "source_hashes": {name: file_hash(run_dir / name) for name in
                              ("predictions.json", "validation_predictions.json", "raw_calls.json")},
            "cohorts": cohorts}
