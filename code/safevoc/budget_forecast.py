"""Present pre-pilot cost scenarios without changing the reservation policy."""
from pathlib import Path

from .budget import cost_scenarios, cost_usd, fx_from, in_won, nonnegative, project_cap_krw
from .io import read_json
from .technical_check import TECH_PHASE, probe_requests


def build_budget_forecast(prepared, prompts, high_plan, billing_path):
    billing_path = Path(billing_path)
    billing = read_json(billing_path) if billing_path.is_file() else {}
    fx = fx_from(billing)
    target_usd = prepared.config["budget"]["total_cap_USD_including_tax_and_fees"]
    cap_krw = project_cap_krw(prepared.config, fx)
    costs = billing.get("prior_costs") or []
    booked_tech = {row["id"]: row["krw"] for row in costs if row.get("type") == TECH_PHASE}
    others_krw = sum(row["krw"] for row in costs if row.get("type") != TECH_PHASE)
    cap = prepared.config["generation"]["pilot_max_tokens"]
    forecasts = {}
    tech_reserve_usd = 0.0

    for family, request in probe_requests(prepared, prompts).items():
        model = prompts.models[family]
        price = model["price_snapshot"]
        published = billing.get("models", {}).get(family, {}).get("published_standard_usd_per_1m", {})
        cached = published.get("cached_input")
        if (nonnegative(cached) and cached <= price["input"]
                and published.get("input") == price["input"] and published.get("output") == price["output"]):
            forecasts[family] = {**model, "price_snapshot": {**price, "cached_input": cached}}
        else:
            forecasts[family] = model
        if f"{TECH_PHASE}:{family}" not in booked_tech:
            tech_reserve_usd += cost_usd(price, request["input_tokens_estimate"], cap)

    scenarios = cost_scenarios(high_plan, forecasts)
    booked_tech_krw = sum(booked_tech.values())
    tech_usd = tech_reserve_usd
    if booked_tech_krw:
        tech_usd = tech_reserve_usd + booked_tech_krw / in_won(1, fx) if fx is not None else None
    rows = []
    for rate in scenarios["cache_rates"]:
        projected_usd = scenarios["total"]["realistic_usd"][str(rate)]
        service_usd = projected_usd + tech_usd if tech_usd is not None else None
        total_krw = None if fx is None else in_won(service_usd, fx) + others_krw
        total_usd = None if total_krw is None else total_krw / fx["krw_per_usd"]
        rows.append({"cache_fraction": rate, "stage1_stage2_usd": projected_usd, "deepinfra_usd": service_usd,
                     "total_usd_with_tax_and_fee": total_usd, "total_krw_with_tax_and_fee": total_krw,
                     "total_under_target": None if total_usd is None else total_usd <= target_usd and total_krw <= cap_krw})

    return {**scenarios, "target_usd": target_usd, "cap_krw": cap_krw, "target_kind": "forecast_comparison",
            "technical_check": {"booked_krw": booked_tech_krw, "pending_reserve_usd": tech_reserve_usd},
            "other_prior_costs_krw": others_krw, "fx": fx, "rows": rows}


def format_budget_forecast(report):
    target = report["target_usd"]
    output_tokens = report["realistic_output_tokens"]
    lines = [f"**예상 비용 · 평균 생성 {output_tokens}토큰 · 재시도 없음 · 기술 점검 포함**", "",
             f"| 캐시 가정 | DeepInfra 사용료 | 세금·수수료 포함 · 상한 ${target:g} / {report['cap_krw']:,.0f}원 |",
             "|---|---:|---:|"]
    for row in report["rows"]:
        rate = row["cache_fraction"]
        label = f"입력 토큰 {rate:.0%} 캐시" if rate else "할인 없음"
        usd = row["deepinfra_usd"]
        net = f"${usd:,.2f}" if usd is not None else "미산정"
        gross_usd, gross_krw = row["total_usd_with_tax_and_fee"], row["total_krw_with_tax_and_fee"]
        fits = row["total_under_target"]
        status = "이내" if fits else "초과"
        total = f"${gross_usd:,.2f} · 약 {gross_krw:,.0f}원 · {status}" if gross_usd is not None else "미산정"
        lines.append(f"| {label} | {net} | {total} |")
    lines += ["", "⑤ 파일럿 실측 후 ⑥에서 전체 실행 예약액을 다시 확인합니다."]
    if report["fx"] is None:
        lines += ["", "세금·수수료 포함 금액은 billing_runtime.json의 환율·기준일·출처·수수료율·세율이 필요합니다."]
    return "\n".join(lines)
