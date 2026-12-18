"""Run one pre-pilot, usage-only request per model using a fixed training case."""
from datetime import date
from pathlib import Path

from .budget import BudgetStop, Ledger, cost_usd, fx_from, in_won, nonnegative, project_cap_krw, usage_counts
from .data import EVALUATION_COHORTS, SETTINGS, require
from .freeze import GENERATION, LOCK, PILOT, write_once
from .io import now, read_json, value_hash, write_json
from .llm import ExecutionStop, InsufficientBalance, load_credential, make_client

TECH_PHASE = "technical_check"
TECH_LEDGER = "technical_check.sqlite3"
TECH_REPORT = "technical_check.json"
TECH_CONTRACT = "technical_check_contract.json"
TECH_COST_SOURCE = "DeepInfra pre-pilot technical check ledger"


def probe_requests(prepared, prompts):
    example = min((prompts.examples[odi] for odi in prompts.fixed_ids), key=lambda item: item.review_order)
    query = example.query
    require(query.odi in prepared.splits["train"]
            and all(query.odi not in prepared.splits[cohort] for cohort in ("validation", *EVALUATION_COHORTS)),
            "기술 점검 대상이 고정 학습 사례 범위를 벗어났습니다.")
    by_family = {m["family"]: method_id for method_id, m in prompts.methods.items() if m["condition"] == "zero_shot"}
    return {family: prompts._assemble(by_family[family], query) for family in prompts.models}


def _error_category(error):
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return "request_error"
    fields = body.get("error", body)
    if not isinstance(fields, dict):
        return "request_error"
    param = fields.get("param")
    message = str(fields.get("message") or "").lower()
    mentions_reasoning = param in {"reasoning_effort", "reasoning", "reasoning.enabled"} or "reasoning" in message
    rejection = any(term in message for term in ("not supported", "unsupported", "cannot be disabled", "can't be disabled"))
    if error.status_code in {400, 422} and mentions_reasoning and rejection:
        return "unsupported_reasoning_control"
    if param in {"max_tokens", "max_completion_tokens"} or any(
            term in message for term in ("max_tokens", "output limit", "context length", "maximum context")):
        return "output_or_context_limit_error"
    return "request_error"


def _usage_summary(payload, status, cap, error_kind=None):
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    else:
        usage = {**usage, **{field: usage[field] if isinstance(usage.get(field), dict) else {}
                            for field in ("prompt_tokens_details", "completion_tokens_details")}}
    tokens = usage_counts({"usage": usage}, {"completion_includes_reasoning": True})
    choices = payload.get("choices") or [{}]
    choice = choices[0] if isinstance(choices, list) and isinstance(choices[0], dict) else {}
    message = choice.get("message")
    has_reasoning_content = isinstance(message, dict) and bool(message.get("reasoning_content") or message.get("reasoning"))
    finish = choice.get("finish_reason")
    known_finishes = {"stop", "length", "content_filter", "tool_calls"}
    finish = finish if finish in known_finishes else None
    reason = tokens["reasoning_tokens"]
    if error_kind == "unsupported_reasoning_control" or has_reasoning_content or (reason is not None and reason > 0):
        mode = "provider_default_required"
    elif status == 200 and reason == 0:
        mode = "reported_zero_reasoning"
    elif status == 200:
        mode = "accepted_reasoning_usage_unreported"
    else:
        mode = "unverified"
    provider_cost = usage.get("estimated_cost")
    return {"http_status": status, "error_kind": error_kind, "finish_reason": finish,
            "tested_max_tokens": cap, "max_tokens_request_accepted": status == 200,
            "output_limit_error": error_kind == "output_or_context_limit_error",
            "total_tokens": usage.get("total_tokens") if type(usage.get("total_tokens")) is int else None,
            "prompt_tokens": tokens["input_tokens"], "completion_tokens": tokens["completion_tokens"],
            "reasoning_tokens": reason, "cached_input_tokens": tokens["cached_input_tokens"],
            "completion_tokens_reported": "completion_tokens" in usage,
            "reasoning_tokens_reported": "reasoning_tokens" in usage or
                (isinstance(usage.get("completion_tokens_details"), dict)
                 and "reasoning_tokens" in usage["completion_tokens_details"]),
            "reasoning_content_reported": has_reasoning_content, "technical_reasoning_mode": mode,
            "provider_estimated_usd": provider_cost if nonnegative(provider_cost) else None}


def _perform(client, model, request, config, cap):
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    kwargs = {"model": model["model_id"], "messages": request["messages"], "max_tokens": cap,
              "temperature": config["generation"]["temperature"], "stream": False, "n": 1,
              "reasoning_effort": config["generation"]["reasoning"]["reasoning_effort"]}
    try:
        response = client.chat.completions.with_raw_response.create(**kwargs).http_response
        payload = response.json()
    except APIStatusError as error:
        return _usage_summary({}, error.status_code, cap, _error_category(error))
    except (APITimeoutError, APIConnectionError, ValueError) as error:
        return _usage_summary({}, None, cap, type(error).__name__)
    return _usage_summary(payload if isinstance(payload, dict) else {}, response.status_code, cap)


def _usable_estimate(row, price, limits):
    usd = row["provider_estimated_usd"]
    if usd is not None:
        return usd
    inp, out, reason = row["prompt_tokens"], row["completion_tokens"], row["reasoning_tokens"]
    if inp is None or out is None:
        return None
    inclusive = limits.get("completion_includes_reasoning")
    if reason != 0 and (reason is None or type(inclusive) is not bool):
        return None
    return cost_usd(price, inp, out if inclusive or reason == 0 else out + reason, row["cached_input_tokens"] or 0)


def _charges(rows):
    return [{"id": f"{TECH_PHASE}:{row['family']}", "source": TECH_COST_SOURCE, "type": TECH_PHASE,
             "krw": row["estimated_krw"] if row["estimated_krw"] is not None else row["reserved_krw"]} for row in rows]


def _save_evidence(path, runtime, report):
    for row in report["models"]:
        limits = runtime["models"][row["family"]]
        limits["technical_reasoning_mode"] = row["technical_reasoning_mode"]
        limits["technical_check_evidence"] = {
            "report": TECH_REPORT, "report_sha256": report["hash"],
            **{key: row[key] for key in ("http_status", "error_kind", "tested_max_tokens",
                                        "max_tokens_request_accepted", "completion_tokens_reported",
                                        "completion_tokens", "reasoning_tokens_reported", "reasoning_tokens",
                                        "total_tokens", "finish_reason", "output_limit_error")}}
        # This observation alone cannot prove the endpoint maximum or accounting when thinking is nonzero.
        limits["unresolved"] = {key: "[확인 필요]" for key in
                                ("max_output_tokens", "completion_includes_reasoning",
                                 "max_tokens_includes_billable_generation") if limits[key] is None}
    prior = [item for item in runtime["prior_costs"] if item.get("type") != TECH_PHASE]
    runtime["prior_costs"] = prior + _charges(report["models"])
    write_json(path, runtime)


def run_technical_check(prepared, prompts, run_dir, billing_path, *, enabled=False):
    if not enabled:
        raise ExecutionStop("기술 점검 중단: PAID_ENABLED=True인 Colab 세션에서 실행하세요.")
    run_dir, billing_path = Path(run_dir), Path(billing_path)
    require(not any((run_dir / path).exists() for path in (PILOT, GENERATION, LOCK, "calls.sqlite3")),
            "기술 점검은 ⑤ 파일럿이 시작되기 전에 실행하세요.")
    runtime = read_json(billing_path)
    fx = fx_from(runtime)
    if fx is None:
        raise BudgetStop("기술 점검 전에 환율·수수료·세율을 입력하세요.")
    require(runtime.get("pricing_checked_on") and runtime.get("pricing_terms_source"), "기술 점검의 적용 단가 근거가 없습니다.")
    date.fromisoformat(runtime["pricing_checked_on"])
    requests = probe_requests(prepared, prompts)
    cap = prepared.config["generation"]["pilot_max_tokens"]
    models = prompts.models
    prices = {family: model["price_snapshot"] for family, model in models.items()}
    prior = [item for item in runtime["prior_costs"] if item.get("type") != TECH_PHASE]
    hashes = {family: request["prompt_sha256"] for family, request in requests.items()}
    contract = {"settings_sha256": prepared.hashes[SETTINGS.as_posix()], "prompt_sha256": hashes,
                "max_tokens": cap, "fx": fx}
    write_once(run_dir / TECH_CONTRACT, contract)
    ledger = Ledger(run_dir / TECH_LEDGER, project_cap_krw(prepared.config, fx), prior)
    seen = {row["family"]: row for row in ledger.rows()}
    require(not any(row["attempt_status"] == "reserved" for row in seen.values()),
            "미정산 기술 요청이 있습니다. 청구를 확인할 때까지 재호출을 중단합니다.")
    missing = {family: request for family, request in requests.items() if family not in seen}
    reserves = {}
    for family, request in missing.items():
        context = runtime["models"][family].get("context_tokens")
        require(type(context) is int and request["input_tokens_estimate"] + cap <= context, "기술 점검 문맥 한도 오류")
        reserves[family] = in_won(cost_usd(prices[family], request["input_tokens_estimate"], cap), fx)
    ledger.check_remaining(sum(reserves.values()))
    if missing:
        key, source = load_credential()
        with make_client(prepared.config, key) as client:
            del key
            for family, request in missing.items():
                attempt_id = value_hash([TECH_PHASE, family, contract])
                prior_attempt = ledger.reserve(attempt_id, reserves[family], {
                    "family": family, "phase": TECH_PHASE, "model_id": models[family]["model_id"],
                    "prompt_sha256": hashes[family], "credential_source": source})
                if prior_attempt is None:
                    row = _perform(client, models[family], request, prepared.config, cap)
                    if row["http_status"] == 402:
                        ledger.release_funding_stop(attempt_id)
                        raise InsufficientBalance()
                    usd = _usable_estimate(row, prices[family], runtime["models"][family])
                    ledger.finish(attempt_id, {**row, "attempt_status": "completed",
                                               "estimated_usd": usd, "estimated_krw": in_won(usd, fx)})
    report_path = run_dir / TECH_REPORT
    if report_path.is_file():
        report = read_json(report_path)
        require(report["contract"] == contract and report["models"] == ledger.rows()
                and report["hash"] == value_hash({k: v for k, v in report.items() if k != "hash"}),
                "기존 기술 점검 기록이 장부와 일치하지 않습니다.")
    else:
        rows = ledger.rows()
        require(len(rows) == len(models) == 4, "기술 점검 결과는 모델당 1건이어야 합니다.")
        report = {"state": "completed", "recorded_at": now(), "contract": contract, "models": rows}
        report = write_once(report_path, {**report, "hash": value_hash(report)})
    _save_evidence(billing_path, runtime, report)
    return report


def verify_check(prepared, runtime, run_dir):
    path = run_dir / TECH_REPORT
    require(path.is_file(), "⑤ 전에 기술 점검 4건을 먼저 실행하세요.")
    report = read_json(path)
    require(report["hash"] == value_hash({k: v for k, v in report.items() if k != "hash"})
            and report["contract"]["settings_sha256"] == prepared.hashes[SETTINGS.as_posix()]
            and report["contract"]["fx"] == fx_from(runtime)
            and len(report["models"]) == 4 == len({row["family"] for row in report["models"]}),
            "기술 점검 기록, 실행 설정 또는 환산 계약이 일치하지 않습니다.")
    models = {row["family"]: row["model_id"] for row in prepared.config["models"]}
    pending = {row["family"] for row in report["models"]
               if row["technical_reasoning_mode"] == "unverified" or
               (not row["max_tokens_request_accepted"] and row["error_kind"] != "unsupported_reasoning_control")}
    require(not pending, f"기술 점검 요청 오류 확인 필요: {', '.join(sorted(pending))}")
    require(all(row["model_id"] == models[row["family"]]
                and row["technical_reasoning_mode"] == runtime["models"][row["family"]]["technical_reasoning_mode"]
                for row in report["models"]), "추론 실효 모드가 기술 점검 기록과 다릅니다.")
    require([row for row in runtime["prior_costs"] if row.get("type") == TECH_PHASE] == _charges(report["models"]),
            "기술 점검 비용이 1·2단계 예산에 합산되지 않았습니다.")
