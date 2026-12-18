"""Strict JSON decoding and exact-copy evidence checks."""
import json
import re

from .metrics import GRADES

FIELDS = ("grade", "rule_code", "evidence_quote", "uncertain")
FAILURE_SENTINEL = -1
ABSTAIN_SENTINEL = 0


class ParseError(ValueError):
    pass


def allowed_codes(rules):
    return {match[0]: int(match[1]) for match in re.findall(r"^\| (R([1-4])-[A-Z-]+) \|", rules, re.M)}


def _unique_object(pairs):
    mapping = {}
    for key, value in pairs:
        if key in mapping:
            raise ParseError("duplicate_json_key")
        mapping[key] = value
    return mapping


def _invalid_constant(_):
    raise ParseError("nonstandard_json_constant")


def load_output(text):
    if not isinstance(text, str):
        raise ParseError("missing_reply_content")
    try:
        return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except json.JSONDecodeError as error:
        raise ParseError("invalid_json") from error


def evidence_check(summary, quote):
    if quote is None or quote == "":
        return {"status": "missing", "match": None}
    if type(quote) is not str:
        return {"status": "invalid_type", "match": None}
    matches = quote in summary
    return {"status": "match" if matches else "mismatch", "match": matches}


def no_output(status, *, llm):
    evidence_status = "not_applicable"
    if llm:
        evidence_status = status if status in {"not_executed", "truncated", "parse_error"} else "call_failed"
    return {**dict.fromkeys(FIELDS), "status": status, "sentinel": FAILURE_SENTINEL,
            "output_failure": status != "not_executed", "field_errors": [],
            "evidence": {"status": evidence_status, "match": None}}


def supervised_output(grade):
    if type(grade) is not int or grade not in GRADES:
        raise ValueError("지도학습 예측 등급 범위 오류")
    return {**dict.fromkeys(FIELDS), "grade": grade, "status": "valid", "sentinel": grade,
            "output_failure": False, "field_errors": [], "evidence": {"status": "not_applicable", "match": None}}


def inspect_output(parsed, summary, codes):
    if type(parsed) is not dict:
        return {**no_output("invalid_schema", llm=True), "field_errors": ["expected_object"],
                "evidence": evidence_check(summary, None)}
    errors = [f"missing_{key}" for key in FIELDS if key not in parsed]
    if set(parsed).difference(FIELDS):
        errors.append("unexpected_keys")
    raw_grade, code, quote, uncertain = (parsed.get(key) for key in FIELDS)
    grade_ok = type(raw_grade) is int and raw_grade in GRADES
    abstain = "grade" in parsed and raw_grade is None
    if not (grade_ok or abstain):
        errors.append("invalid_grade")
    if type(uncertain) is not bool or (abstain and uncertain is not True):
        errors.append("invalid_uncertain")
    if abstain:
        if code is not None:
            errors.append("code_for_abstain")
    else:
        parts = code.split("|") if type(code) is str else []
        if not parts or parts != sorted(set(parts)) or any(part not in codes for part in parts):
            errors.append("invalid_rule_code")
        elif grade_ok and any(codes[part] != raw_grade for part in parts):
            errors.append("rule_code_grade_mismatch")
    evidence = evidence_check(summary, quote)
    if evidence["status"] in {"invalid_type", "mismatch"} or (grade_ok and evidence["status"] == "missing"):
        errors.append("evidence_" + evidence["status"])
    status = "valid" if grade_ok else "abstain" if abstain else "invalid_grade"
    return {"grade": raw_grade if grade_ok else None, "rule_code": code if type(code) is str else None,
            "evidence_quote": quote if type(quote) is str else None,
            "uncertain": uncertain if type(uncertain) is bool else None,
            "status": status, "sentinel": raw_grade if grade_ok else ABSTAIN_SENTINEL if abstain else FAILURE_SENTINEL,
            "output_failure": not (grade_ok or abstain), "field_errors": errors, "evidence": evidence}
