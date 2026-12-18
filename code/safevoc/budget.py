"""Calls reserve spend before sending. A durable ledger survives interrupted cells."""
import json
import math
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from .data import STAGE2_COHORT, require
from .io import canonical, now, write_json


class BudgetStop(RuntimeError):
    pass


def nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def fx_from(runtime):
    keys = ("krw_per_usd", "exchange_date", "exchange_source", "payment_fee_rate", "tax_rate")
    if runtime is None or any(runtime.get(key) is None or runtime.get(key) == "" for key in keys):
        return None
    fx = {key: runtime[key] for key in keys}
    require(nonnegative(fx["krw_per_usd"]) and fx["krw_per_usd"] > 0
            and all(nonnegative(fx[key]) for key in ("payment_fee_rate", "tax_rate"))
            and bool(fx["exchange_source"].strip()), "환율·출처·수수료·세율 입력 오류")
    date.fromisoformat(fx["exchange_date"])
    return fx


def in_won(usd, fx):
    if usd is None or fx is None:
        return None
    return usd * fx["krw_per_usd"] * (1 + fx["tax_rate"]) * (1 + fx["payment_fee_rate"])


def project_cap_krw(config, fx):
    budget = config["budget"]
    fixed = budget["total_cap_KRW_including_tax_and_fees"]
    if fx is None:
        return fixed
    unit = budget["krw_cap_rounding_unit"]
    gross_usd = budget["total_cap_USD_including_tax_and_fees"]
    return min(fixed, math.floor(gross_usd * fx["krw_per_usd"] / unit) * unit)


def cost_usd(price, input_tokens, output_tokens, cached=0):
    cached_rate = price["cached_input"] if price["cached_input"] is not None else price["input"]
    return ((input_tokens-cached)*price["input"] + cached*cached_rate + output_tokens*price["output"]
            ) / price["per_tokens"]


def check_billing(runtime, models):
    fx = fx_from(runtime)
    if fx is None:
        raise BudgetStop("유료 호출 중단: 환율·기준일·출처·해외결제 수수료율·적용 세율이 필요합니다.")
    require(bool(runtime.get("pricing_checked_on")) and bool(runtime.get("pricing_terms_source")),
            "실행 직전 DeepInfra 적용 요금·tier·프로모션·캐시·추론 토큰 청구 확인 기록이 필요합니다.")
    date.fromisoformat(runtime["pricing_checked_on"])
    expenses = runtime.get("prior_costs")
    require(isinstance(expenses, list), "프로젝트 기지출과 일회 비용을 prior_costs에 기록하세요.")
    ids = set()
    for item in expenses:
        require(bool(item["id"]) and item["id"] not in ids and bool(item["source"])
                and nonnegative(item["krw"]), "기지출의 ID·금액·출처 오류")
        ids.add(item["id"])
    for family in models:
        limits = runtime.get("models", {}).get(family, {})
        require(type(limits.get("context_tokens")) is int and type(limits.get("max_output_tokens")) is int
                and 0 < limits["max_output_tokens"] <= limits["context_tokens"]
                and type(limits.get("completion_includes_reasoning")) is bool
                and limits.get("max_tokens_includes_billable_generation") is True
                and bool(limits.get("source")),
                f"{family}의 문맥·출력 한도와 청구 생성 토큰 범위를 실행 전에 확인하세요.")
        catalog_context = models[family].get("capabilities", {}).get("context_tokens")
        if catalog_context is not None:
            require(limits["context_tokens"] <= catalog_context, f"{family} 문맥 한도가 공식 표시값을 초과합니다.")
    return fx


def limit_check(request, cap, runtime):
    model = runtime["models"][request["family"]]
    if cap > model["max_output_tokens"] or request["input_tokens_estimate"] + cap > model["context_tokens"]:
        raise BudgetStop(f"{request['method_id']}의 요청이 출력/문맥 한도를 넘습니다. "
                         "첫 평가 전에 공통 상한 제약과 모델별 2배 상한 등 대안을 결정해야 합니다.")


def usage_counts(payload, model):
    usage = payload.get("usage") or {}
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    cache = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning is None:
        reasoning = usage.get("reasoning_tokens")
    valid = lambda v: type(v) is int and v >= 0
    if not valid(prompt):
        prompt = None
    if not valid(cache) or prompt is None or cache > prompt:
        cache = None
    if not valid(completion):
        completion = None
    if not valid(reasoning):
        reasoning = None
    if model["completion_includes_reasoning"]:
        generated = completion if completion is not None and (reasoning is None or reasoning <= completion) else None
    else:
        generated = completion + reasoning if completion is not None and reasoning is not None else None
    return {"input_tokens": prompt, "completion_tokens": completion, "reasoning_tokens": reasoning,
            "generated_tokens": generated, "cached_input_tokens": cache}


class Ledger:
    def __init__(self, path, cap_krw, prior_costs):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cap = cap_krw
        self.prior_costs = prior_costs
        self.prior = sum(row["krw"] for row in prior_costs)
        with closing(self.connect()) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS attempts "
                               "(id TEXT PRIMARY KEY, hold REAL NOT NULL, record TEXT NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS metadata (contract TEXT NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS funding_stops (record TEXT NOT NULL)")
            connection.execute("BEGIN IMMEDIATE")
            contract = canonical({"cap_krw": cap_krw, "prior_costs": prior_costs})
            known = connection.execute("SELECT contract FROM metadata").fetchone()
            if known:
                require(known[0] == contract, "장부 예산 계약이 변경됐습니다.")
            else:
                connection.execute("INSERT INTO metadata VALUES (?)", (contract,))
            connection.commit()

    def connect(self):
        return sqlite3.connect(self.path, timeout=15, isolation_level=None)

    def balance(self):
        with closing(self.connect()) as connection:
            held = connection.execute("SELECT coalesce(sum(hold),0) FROM attempts").fetchone()[0]
        return {"prior_and_held_krw": self.prior + held, "cap_krw": self.cap}

    def check_remaining(self, requested):
        balance = self.balance()
        spent = balance["prior_and_held_krw"]
        if spent + requested > self.cap:
            raise BudgetStop(f"예산 중단: 기지출·기예약 {spent:,.2f}원, "
                             f"추가 예상·예약 {requested:,.2f}원, 상한 {self.cap:,.0f}원. "
                             "청구를 확인하거나 사용자와 범위·예산을 결정하세요.")
        return {**balance, "requested_krw": requested}

    def reserve(self, attempt_id, amount, metadata):
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            prior = connection.execute("SELECT record FROM attempts WHERE id=?", (attempt_id,)).fetchone()
            if prior:
                record = json.loads(prior[0])
                if record["attempt_status"] == "reserved":
                    raise BudgetStop("기존 시도가 응답 기록 없이 예약 상태입니다. 청구 확인 전 재호출을 중단합니다.")
                return record
            held = connection.execute("SELECT coalesce(sum(hold),0) FROM attempts").fetchone()[0]
            if self.prior + held + amount > self.cap:
                raise BudgetStop(f"호출·재시도 예약액이 전체 {self.cap:,.0f}원 상한을 초과합니다.")
            record = {**metadata, "attempt_id": attempt_id, "attempt_status": "reserved",
                      "reserved_krw": amount, "estimated_krw": None, "started_at": now()}
            connection.execute("INSERT INTO attempts VALUES (?,?,?)", (attempt_id, amount, canonical(record)))
            connection.commit()
        return None

    def finish(self, attempt_id, fields):
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            original = connection.execute("SELECT hold,record FROM attempts WHERE id=?", (attempt_id,)).fetchone()
            if original is None or json.loads(original[1])["attempt_status"] != "reserved":
                raise RuntimeError("예약된 API 시도를 완료할 수 없습니다.")
            record = {**json.loads(original[1]), **fields, "finished_at": now()}
            hold = record["estimated_krw"] if record["estimated_krw"] is not None else original[0]
            connection.execute("UPDATE attempts SET hold=?,record=? WHERE id=?",
                               (hold, canonical(record), attempt_id))
            connection.commit()
        return record

    def rows(self):
        with closing(self.connect()) as connection:
            return [json.loads(row[0]) for row in connection.execute("SELECT record FROM attempts ORDER BY rowid")]


    def release_funding_stop(self, attempt_id):
        with closing(self.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            saved = connection.execute("SELECT record FROM attempts WHERE id=?", (attempt_id,)).fetchone()
            require(saved is not None, "잔액 중단 대상 호출 예약이 없습니다.")
            row = json.loads(saved[0])
            require(row["attempt_status"] == "reserved", "잔액 중단은 아직 예약 중인 호출에만 기록합니다.")
            evidence = {key: row[key] for key in ("attempt_id", "phase", "model_id", "started_at")}
            evidence.update(http_status=402, attempt_status="insufficient_balance", finished_at=now())
            connection.execute("INSERT INTO funding_stops VALUES (?)", (canonical(evidence),))
            connection.execute("DELETE FROM attempts WHERE id=?", (attempt_id,))
            connection.commit()


def post_pilot_preflight(ledger, forecast, pilot_usage, path):
    remaining_by_phase = forecast["expected_by_phase_krw"]
    require(remaining_by_phase and all(nonnegative(amount) for amount in remaining_by_phase.values()),
            "파일럿 실측 비용 예측을 확인하세요.")
    balance = ledger.balance()
    remaining = sum(remaining_by_phase.values()) * (1 + forecast["retry_rate_applied"]) + forecast["one_attempt_reserve_krw"]
    projected = balance["prior_and_held_krw"] + remaining
    report = {**balance, "requested_krw": remaining, "projected_total_krw": projected,
              "remaining_by_phase_krw": remaining_by_phase, "pilot_usage": pilot_usage, "forecast": forecast}
    if projected > balance["cap_krw"]:
        options = ["확인된 실제 청구 단가·캐시 근거를 다시 대조해 재산정",
                   "전체 범위를 유지하는 예산 변경을 별도 승인", "유료 본 실행 보류"]
        write_json(path, {**report, "state": "blocked", "options": options})
        raise BudgetStop(f"본 유료 실행 보류. 기지출·기예약 {balance['prior_and_held_krw']:,.2f}원, "
                         f"실측 기준 잔여 예상 {remaining:,.2f}원, 전체 {projected:,.2f}원, "
                         f"상한 {balance['cap_krw']:,.0f}원. 선택지: {' / '.join(options)}.")
    write_json(path, {**report, "state": "ready"})
    return report



def cost_scenarios(uncached_high_plan, models, *, realistic_output_tokens=256, cache_rates=(0.0, 0.5, 0.7)):
    """Compare planning assumptions. Models without a cached rate use standard input pricing."""
    require(STAGE2_COHORT in uncached_high_plan["phases"] and
            all(nonnegative(rate) and rate <= 1 for rate in cache_rates), "비용 시나리오 입력 오류")
    scenario_rows = {}
    for phase, families in uncached_high_plan["phases"].items():
        row = {"base_calls": 0, "maximum_attempts": 0, "realistic_usd": {str(rate): 0.0 for rate in cache_rates},
               "high_uncached_usd": 0.0}
        for family, figures in families.items():
            calls = figures["calls"]
            projected_input = figures["input_tokens"]
            row["base_calls"] += calls
            row["maximum_attempts"] += figures["max_attempts_before_length_reruns"]
            row["high_uncached_usd"] += figures["reserved_usd"]
            for rate in cache_rates:
                row["realistic_usd"][str(rate)] += cost_usd(models[family]["price_snapshot"], projected_input,
                                                           calls * realistic_output_tokens, projected_input * rate)
        scenario_rows[phase] = row
    return {"phases": scenario_rows, "realistic_output_tokens": realistic_output_tokens,
            "pilot_high_output_cap": uncached_high_plan["pilot_cap"],
            "main_high_output_cap": uncached_high_plan["assumed_main_cap"],
            "cache_rates": list(cache_rates), "total": {
                "base_calls": sum(row["base_calls"] for row in scenario_rows.values()),
                "maximum_attempts": sum(row["maximum_attempts"] for row in scenario_rows.values()),
                "realistic_usd": {str(rate): sum(row["realistic_usd"][str(rate)] for row in scenario_rows.values())
                                  for rate in cache_rates},
                "high_uncached_usd": sum(row["high_uncached_usd"] for row in scenario_rows.values())}}


def runtime_settings(path):
    """Only the documented, non-secret billing fields are admitted to the run."""
    from .io import read_json

    path = Path(path)
    if not path.is_file():
        return None
    runtime = read_json(path)
    fields = ("krw_per_usd", "exchange_date", "exchange_source", "payment_fee_rate", "tax_rate",
              "pricing_checked_on", "pricing_terms_source")
    public = {field: runtime.get(field) for field in fields}
    public["prior_costs"] = None if runtime.get("prior_costs") is None else [
        {field: row.get(field) for field in ("id", "krw", "source", "type")} for row in runtime["prior_costs"]]
    model_fields = ("context_tokens", "max_output_tokens", "completion_includes_reasoning",
                    "max_tokens_includes_billable_generation", "source", "technical_reasoning_mode")
    public["models"] = {family: {field: model.get(field) for field in model_fields}
                        for family, model in runtime.get("models", {}).items()}
    return public
