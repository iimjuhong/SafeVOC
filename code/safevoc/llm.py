"""DeepInfra requests, attempt audit and an offline pilot plan."""
import getpass
import logging
import math
import warnings
from pathlib import Path
from time import perf_counter

from .budget import (BudgetStop, Ledger, check_billing, cost_usd, fx_from, in_won, project_cap_krw,
                     limit_check, usage_counts)
from .data import EVALUATION_COHORTS, STAGE2_COHORT, require
from .io import value_hash
from .parsing import ParseError, inspect_output, load_output, no_output
from .prompts import pilot_queries

RETRY_STATUS = {"timeout": "timeout", "transient_error": "transient_connection_or_transfer_error",
                "rate_or_server_error": "transient_server_or_rate_limit_response", "parse_error": "json_parse_error"}


class ExecutionStop(RuntimeError):
    pass


class InsufficientBalance(ExecutionStop):
    def __init__(self):
        super().__init__("잔액 부족: 충전 후 같은 RUN_ID로 재개")


def plan_calls(prepared, prompts, runtime=None, *, main_cap=None, stage2_count=None, input_scales=None,
               stage2_method=None):
    start_cap = prepared.config["generation"]["pilot_max_tokens"]
    cap = start_cap if main_cap is None else main_cap
    fx = fx_from(runtime)
    n_attempts = 1 + prepared.config["retry"]["additional_attempts_total_per_request"]
    pilot = pilot_queries(prepared)
    sizes = {"pilot": len(pilot), "validation": len(prepared.validation),
             **{cohort: len(prepared.splits[cohort]) for cohort in EVALUATION_COHORTS}}
    estimates = {phase: {} for phase in sizes}
    condition_means = {family: [] for family in prompts.models}
    methods = {}
    input_scales = input_scales or {}

    def add(phase, family, count, tokens, output_cap):
        price = prompts.models[family]["price_snapshot"]
        output = count * output_cap
        row = estimates[phase].setdefault(family, {"model_id": price_model(prompts, family),
                    "calls": 0, "input_tokens": 0, "output_tokens_at_cap": 0, "usd_at_cap": 0.0})
        row["calls"] += count
        row["input_tokens"] += tokens
        row["output_tokens_at_cap"] += output
        row["usd_at_cap"] += cost_usd(price, tokens, output)

    for method_id, method in prompts.methods.items():
        family = method["family"]
        multiplier = input_scales.get(family, 1.0)
        val_tokens = {query.odi: prompts.build(method_id, query, "validation")["input_tokens_estimate"]
                      for query in prepared.validation}
        validation_tokens = sum(val_tokens.values())
        projected_per_call = validation_tokens / len(val_tokens) * multiplier
        methods[method_id] = {"family": family, "mean_input_tokens": projected_per_call}
        condition_means[family].append(projected_per_call)
        add("pilot", family, sizes["pilot"], sum(val_tokens[query.odi] for query in pilot), start_cap)
        add("validation", family, sizes["validation"], math.ceil(validation_tokens * multiplier), cap)
        for phase in EVALUATION_COHORTS:
            add(phase, family, sizes[phase], math.ceil(projected_per_call * sizes[phase]), cap)
    if stage2_count is not None:
        require(type(stage2_count) is int and stage2_count > 0, "2단계 예산 추정 건수 오류")
        estimates[STAGE2_COHORT] = {}
        if stage2_method is None:
            options = {family: max(means) for family, means in condition_means.items()}
            family = max(options, key=lambda key: cost_usd(prompts.models[key]["price_snapshot"], options[key], cap))
            length = options[family]
        else:
            family = methods[stage2_method]["family"]
            length = methods[stage2_method]["mean_input_tokens"]
        add(STAGE2_COHORT, family, stage2_count, math.ceil(length * stage2_count), cap)
    for models in estimates.values():
        for row in models.values():
            row["max_attempts_before_length_reruns"] = row["calls"] * n_attempts
            row["krw_at_cap"] = in_won(row["usd_at_cap"], fx)
            row["reserved_usd"] = row["usd_at_cap"] * n_attempts
            row["reserved_krw"] = in_won(row["reserved_usd"], fx)
    per_model = {}
    for family in prompts.models:
        rows = [phase[family] for phase in estimates.values() if family in phase]
        per_model[family] = {key: sum(row[key] for row in rows) for key in
                             ("calls", "input_tokens", "output_tokens_at_cap", "reserved_usd", "usd_at_cap",
                              "max_attempts_before_length_reruns")}
        per_model[family]["reserved_krw"] = in_won(per_model[family]["reserved_usd"], fx)
        per_model[family]["krw_at_cap"] = in_won(per_model[family]["usd_at_cap"], fx)
    return {"state": "plan_no_calls", "pilot_seed": prepared.protocol["pilot_seed"],
            "pilot_odi": [query.odi for query in pilot], "pilot_cap": start_cap, "assumed_main_cap": cap,
            "main_cap_is_placeholder": main_cap is None, "evaluation_input_basis": "validation31_mean_projection",
            "cache_discount_assumed": False, "fx": fx, "input_scales": input_scales,
            "stage2_input_basis": "highest_validation_condition_mean_per_family_before_representatives",
            "stage2_condition_input_means": condition_means if stage2_count is not None else None,
            "method_input_means": methods, "stage2_method": stage2_method,
            "base_calls": {phase: sum(row["calls"] for row in models.values()) for phase, models in estimates.items()},
            "project_reserved_usd": sum(row["reserved_usd"] for methods in estimates.values()
                                        for row in methods.values()),
            "phases": estimates, "by_model": per_model, "project_reserved_krw": (
                sum(row["reserved_krw"] for methods in estimates.values() for row in methods.values())
                if fx is not None else None),
            "additional_pilot_length_reruns_included": False}


def print_pilot_plan(plan):
    for title, rows in (("파일럿 실행 계획", plan["phases"]["pilot"]),
                        ("전체 기본 호출 계획", plan["by_model"])):
        print(title)
        for name, row in rows.items():
            cost = f"USD {row['reserved_usd']:.6f}"
            if row["reserved_krw"] is not None:
                cost += f" / {row['reserved_krw']:,.2f}원"
            print(f"{name} | {row['calls']}회 | 입력 약 {row['input_tokens']:,} | 출력 상한 합계 "
                  f"{row['output_tokens_at_cap']:,} | 재시도 포함 예약 {cost}")
    counts = ", ".join(f"{phase} {n:,}" for phase, n in plan["base_calls"].items())
    print(f"기본 호출 합계 {sum(plan['base_calls'].values()):,}회 ({counts})")
    print(f"재시도 포함 전체 예약 USD {plan['project_reserved_usd']:.6f}")
    if plan["main_cap_is_placeholder"]:
        print("검증·평가·판정 계획은 파일럿 상한을 임시 적용했습니다. 실제 공통 상한은 ⑥에서 재산정합니다.")


def price_model(prompts, family):
    return prompts.models[family]["model_id"]


def load_credential():
    try:
        from google.colab import userdata

        key = userdata.get("DEEPINFRA_API_KEY")
        if isinstance(key, str) and key.strip():
            return key.strip(), "secrets"
    except Exception:
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("DEEPINFRA_API_KEY (비표시 입력, 빈 값이면 중단): ").strip()
    except (EOFError, getpass.GetPassWarning):
        key = ""
    if not key:
        raise ExecutionStop("파일럿 호출 직전 중단: Colab Secrets 또는 비표시 입력의 API 키가 필요합니다.")
    return key, "getpass"


def _scrub(value, secret):
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, list):
        return [_scrub(item, secret) for item in value]
    if isinstance(value, dict):
        return {_scrub(key, secret): _scrub(item, secret) for key, item in value.items()}
    return value


def make_client(config, key):
    import httpx
    from openai import OpenAI

    provider = config["provider"]
    require(provider["resource"] == "/chat/completions", "지원되지 않는 Chat Completions 경로")
    require(provider["sdk_internal_max_retries"] == config["retry"]["sdk_retries"] == 0,
            "SDK 자동 재시도는 0이어야 합니다.")
    logging.getLogger("openai").setLevel(logging.WARNING)
    return OpenAI(api_key=key, base_url=provider["base_url"], max_retries=0, timeout=60.0,
                  http_client=httpx.Client(trust_env=False, follow_redirects=False))


def reasoning_parameters(config, runtime_models, family):
    settings = config["generation"].get("reasoning")
    if settings is None:
        return {}
    mode = runtime_models[family].get("technical_reasoning_mode")
    if mode == "provider_default_required":
        require(settings["default_only_when_provider_cannot_disable"], "추론 기본값 예외가 허용되지 않았습니다.")
        return {}
    return {"reasoning_effort": settings["reasoning_effort"]}


class DeepInfra:
    def __init__(self, prepared, prompts, runtime, run_dir, *, enabled=False):
        if not enabled:
            raise ExecutionStop("파일럿 호출 직전 중단: 계획 모드이며 유료 API를 호출하지 않았습니다.")
        self.runtime = runtime
        self.prepared = prepared
        self.run_dir = Path(run_dir)
        self.pilot_ids = {query.odi for query in pilot_queries(prepared)}
        self.generation = None
        self._stage2_plan = None
        self.prompts = prompts
        self.fx = check_billing(runtime, prompts.models)
        self.config = prepared.config
        if self.config["generation"].get("reasoning", {}).get("technical_check_required"):
            from .technical_check import verify_check

            verify_check(prepared, runtime, self.run_dir)
        self.ledger = Ledger(Path(run_dir) / "calls.sqlite3",
                             project_cap_krw(self.config, self.fx), runtime["prior_costs"])
        self._key, self.source = load_credential()
        self._client = make_client(self.config, self._key)

    def bind_generation(self):
        from .freeze import generation_record

        self.generation = generation_record(self.prepared, self.run_dir)
        require(self.generation["runtime_sha256"] == value_hash(self.runtime), "동결 청구/환산 계약 불일치")
        return self.generation

    def authorize_stage2(self, lock, requests):
        from .freeze import verify_lock

        require(lock["hash"] == verify_lock(self.prepared, self.run_dir)["hash"],
                "2단계에 사용한 ⑦ 대표 잠금이 이 세션의 잠금과 다릅니다.")
        expected = {lock["stage2_selected"]["llm"]}
        require({request["method_id"] for request in requests} == expected,
                "2단계 요청의 모델이 잠긴 LLM 대표와 다릅니다.")
        self._stage2_plan = (lock["generation"]["cap"], {
            (request["method_id"], request["odi"]): value_hash(request) for request in requests})

    def call(self, request, query, phase, cap):
        require(request["odi"] == query.odi and
                request["messages"][-1] == {"role": "user", "content": query.summary},
                "요청과 코호트 summary가 다릅니다.")
        if phase == "pilot":
            require(query.odi in self.pilot_ids and self.generation is None,
                    "파일럿은 동결 전 고정 표집 사례만 허용합니다.")
        elif phase == "validation":
            require(query.odi in self.prompts.allowed_queries["validation"] and
                    self.generation is not None and self.generation["cap"] == cap,
                    "검증은 검증 코호트와 ⑥ 동결 상한을 사용해야 합니다.")
        elif phase == STAGE2_COHORT:
            require(self._stage2_plan is not None, "⑪ 전체 대상·예산 사전 점검 이후에만 2단계 호출을 허용합니다.")
            expected_cap, planned = self._stage2_plan
            require(cap == expected_cap and planned.get((request["method_id"], query.odi)) == value_hash(request),
                    "2단계 요청이 사전 점검한 프롬프트·대표·상한과 다릅니다.")
        else:
            from .freeze import verify_lock

            context = self.prompts._authorized_evaluation
            require(phase in EVALUATION_COHORTS and query.odi in self.prompts.allowed_queries[phase]
                    and context is not None, "평가 요청은 코호트 확인과 ⑦ 검증 잠금 뒤에만 허용합니다.")
            locked = verify_lock(*context, verify_files=False)
            require(locked["generation"]["cap"] == cap, "평가 호출 상한이 잠금값과 다릅니다.")
        limit_check(request, cap, self.runtime)
        metadata = {**request, "phase": phase, "stage": 2 if phase == STAGE2_COHORT else 1, "api": self.config["provider"]["name"],
                    "model_id": price_model(self.prompts, request["family"]), "max_tokens": cap,
                    "temperature": self.config["generation"]["temperature"], "timeout_seconds": 60.0,
                    "reasoning_parameters": reasoning_parameters(self.config, self.runtime["models"], request["family"]),
                    "credential_source": self.source}
        price = self.prompts.models[request["family"]]["price_snapshot"]
        reservation = in_won(cost_usd(price, request["input_tokens_estimate"], cap), self.fx)
        policy = self.config["retry"]
        attempts = []
        budget_stop = None
        for attempt in range(1, policy["additional_attempts_total_per_request"] + 2):
            attempt_id = value_hash([phase, request["method_id"], query.odi, cap, attempt])
            expected = _scrub({**metadata, "attempt": attempt}, self._key)
            try:
                record = self.ledger.reserve(attempt_id, reservation, expected)
            except BudgetStop as error:
                if not attempts:
                    raise
                budget_stop = str(error)
                break
            if record is None:
                fields = self._perform(metadata, query, price)
                if fields["attempt_status"] == "insufficient_balance":
                    self.ledger.release_funding_stop(attempt_id)
                    raise InsufficientBalance()
                record = self.ledger.finish(attempt_id, _scrub(fields, self._key))
            else:
                require(record["prompt_sha256"] == request["prompt_sha256"]
                        and record["model_id"] == metadata["model_id"]
                        and record.get("reasoning_parameters", {}) == metadata["reasoning_parameters"]
                        and record["temperature"] == metadata["temperature"],
                        "재개 시 기존 호출과 프롬프트 또는 설정이 다릅니다.")
            attempts.append(record)
            status = record["attempt_status"]
            if status == "configuration_error":
                raise ExecutionStop(f"{request['method_id']}에서 인증 또는 요청 설정 오류. 기존 호출 이력을 보존했습니다.")
            if RETRY_STATUS.get(status) not in policy["allowed"]:
                break
        last = attempts[-1]
        return {"prediction": last["prediction"], "attempt_ids": [row["attempt_id"] for row in attempts],
                "attempts": attempts, "budget_stop": budget_stop}

    def _perform(self, request, query, price):
        from openai import APIConnectionError, APIStatusError, APITimeoutError

        started = perf_counter()
        payload, raw, error_status, response_id, http_code = {}, None, None, None, None
        status = "response"
        try:
            api = self._client.chat.completions.with_raw_response.create(
                model=request["model_id"], messages=request["messages"], max_tokens=request["max_tokens"],
                temperature=request["temperature"], stream=False, n=1, **request["reasoning_parameters"])
            response_id = api.headers.get("x-request-id")
            raw = api.http_response.text
            http_code = api.http_response.status_code
            try:
                payload = _scrub(api.http_response.json(), self._key)
            except ValueError:
                status = "parse_error"
            if not isinstance(payload, dict):
                payload, status = {}, "parse_error"
        except APITimeoutError:
            status = "timeout"
        except APIConnectionError:
            status = "transient_error"
        except APIStatusError as error:
            http_code = error.status_code
            if http_code == 402:
                return {"attempt_status": "insufficient_balance"}
            raw = error.response.text if error.response is not None else None
            response_id = error.request_id
            error_status = type(error).__name__
            status = ("rate_or_server_error" if http_code in {408, 429} or 500 <= http_code < 600
                      else "configuration_error")
        inference_seconds = perf_counter() - started
        started_parse = perf_counter()
        choices = payload.get("choices") or []
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        finish_reason = choice.get("finish_reason")
        if status == "response":
            if finish_reason == "length":
                status = "truncated"
            elif finish_reason != "stop":
                status = "unexpected_finish"
            else:
                try:
                    message = choice.get("message")
                    parsed = load_output(message.get("content") if isinstance(message, dict) else None)
                except ParseError as error:
                    status, error_status = "parse_error", str(error)
        prediction = (inspect_output(parsed, query.summary, self.prompts.codes) if status == "response"
                      else no_output(status, llm=True))
        tokens = usage_counts(payload, self.runtime["models"][request["family"]])
        count_in, count_out = tokens["input_tokens"], tokens["generated_tokens"]
        cached = tokens["cached_input_tokens"]
        usd = None if count_in is None or count_out is None else cost_usd(price, count_in, count_out, cached or 0)
        return {"attempt_status": status, "finish_reason": finish_reason, "prediction": prediction,
                "raw_response": raw, "response_id": response_id, "response_model": payload.get("model"),
                "http_status": http_code, "error_kind": error_status, "usage": payload.get("usage"), "tokens": tokens,
                "estimated_usd": usd, "estimated_krw": in_won(usd, self.fx), "billing_basis": "usage_and_price_snapshot",
                "cache_discount_rate_known": price["cached_input"] is not None,
                "inference_seconds": inference_seconds, "parse_seconds": perf_counter() - started_parse,
                "elapsed_seconds": perf_counter() - started}
