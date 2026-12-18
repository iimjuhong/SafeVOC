"""Finish saved SafeVOC outputs from local files. No client or credentials are used."""
import argparse
import math
from pathlib import Path

from gemma_fence_strip import build_gemma
from stage2_signals import assemble

from safevoc.artifacts import BILLING_FILE, CALL_FILE, RESULTS_FILE, calculate_results
from safevoc.budget import in_won
from safevoc.data import prepare, require
from safevoc.freeze import LOCK, verify_lock
from safevoc.io import file_hash, read_json, value_hash, write_json
from safevoc.stage2 import STAGE2_CALLS
from validate_artifacts import compare


def write_briefs(path, signals):
    lines = ["# SafeVOC 2단계 근거 브리프", "",
             f"실행 {signals['execution_id']} · 공통 관측 종료 {signals['cutoff']} · 30건 수동 점검 미실시",
             "", *[f"- {line}" for line in signals["limitations"]]]
    for brief in signals["briefs"]:
        lines += ["", f"## {brief['vehicle_year']} / {brief['symptom_group']} / {brief['method_id']} / N={brief['N']}",
                  "", f"첫 검토 권고 {brief['first_review_cutoff']} · 차량 관측 시작 {brief['observation_start']}",
                  "", f"- R={brief['R']}, P={brief['P']}, A={brief['conditions']['A']}, B={brief['conditions']['B']}, "
                  f"I={brief['I']}, 자료 부족={brief['insufficient_data']}",
                  "- 최근 고위험 ODI " + (", ".join(brief["evidence_odi"]["recent_high"]) or "없음"),
                  "- 직전 고위험 ODI " + (", ".join(brief["evidence_odi"]["previous_high"]) or "없음"),
                  "- 즉시 조건 ODI " + (", ".join(brief["evidence_odi"]["immediate"]) or "없음")]
        for entry in brief["rule_evidence"]:
            lines.append(f"- 공통 규칙 근거 ODI {entry['odi']} ({entry['tag']}) "
                         + '"' + " ".join(entry["quote"].splitlines()) + '"')
        if not brief["official_sources"]:
            lines.append("- 고정 사건 목록에서 연결된 사건 없음. 오경보 후보로 보존.")
        else:
            lines.extend(f"- [공식 NHTSA 문서]({url})" for url in brief["official_sources"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def reconcile(run_dir, frozen_root, frozen_run, usage_calls, stage2_calls, actual_usd):
    require(math.isfinite(actual_usd) and actual_usd >= 0, "청구액 형식 오류")
    path = run_dir / BILLING_FILE
    billing = read_json(path)
    original = read_json(run_dir / RESULTS_FILE)
    invoice = {"provider": billing["provider"], "actual_usd": actual_usd, "state": "provider_total_confirmed",
               "source": "DeepInfra 실제 사용료 합계, 프로젝트 사용자 확인",
               "scope": "DeepInfra aggregate inclusive of the quoted project provider spend",
               "estimated_krw_at_runtime_fx_tax_fee": in_won(actual_usd, billing["fx"]),
               "settled_card_krw": None, "attempt_level_invoice_available": False,
               "stage_allocation_available": False}
    if "provider_invoice" in billing:
        require(billing["provider_invoice"] == invoice, "기존 제공사 청구 기록과 다릅니다.")
    write_json(path, {**billing, "provider_invoice": invoice})
    try:
        updated = calculate_results(prepare(frozen_root), frozen_run)
        compare({k: v for k, v in original.items() if k != "log_refs"},
                {k: v for k, v in updated.items() if k != "log_refs"}, "청구 갱신 전후 results.json")
    except Exception:
        write_json(path, billing)
        raise
    write_json(run_dir / RESULTS_FILE, {**original, "log_refs": updated["log_refs"]})
    estimates = {"stage1_current_run": sum(row["estimated_usd"] or 0 for row in usage_calls),
                 "stage2_current_run": sum(row["estimated_usd"] or 0 for row in stage2_calls)}
    estimates["current_run_total"] = sum(estimates.values())
    report = {"provider_invoice": invoice, "usage_estimate_usd": estimates,
              "invoice_minus_current_run_usage_estimate_usd": actual_usd - estimates["current_run_total"],
              "attempts": {"stage1": len(usage_calls), "stage2": len(stage2_calls)},
              "difference_note": "사용량 가격표 추정은 이번 실행 기준이다. 청구 합계는 요청별·단계별로 배분할 수 없다.",
              "billing_evidence_sha256": file_hash(path), "new_api_calls": 0}
    write_json(run_dir / "billing_reconciliation.json", report)
    signals_path = run_dir / "signals.json"
    write_json(signals_path, {**read_json(signals_path), "provider_invoice": invoice})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("stage2", "gemma", "billing"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--frozen-root", type=Path)
    parser.add_argument("--provider-usd", type=float)
    args = parser.parse_args()
    root, run_dir = args.root.resolve(), args.run_dir.resolve()
    prepared = prepare(root)
    outputs = read_json(run_dir / "predictions.json")
    frozen_root = (args.frozen_root or root).resolve()
    frozen_run = (frozen_root / "code/runs" / run_dir.name) if args.frozen_root else run_dir
    if args.frozen_root:
        require(all((frozen_run / name).resolve() == (run_dir / name).resolve()
                    for name in (BILLING_FILE, RESULTS_FILE, CALL_FILE, "predictions.json")),
                "동결 복원본이 처리 대상 실행을 가리키지 않습니다.")
        lock = verify_lock(prepare(frozen_root), frozen_run)
    else:
        lock = read_json(run_dir / LOCK)
        require(lock["hash"] == value_hash({k: v for k, v in lock.items() if k != "hash"})
                and outputs["source_hashes"] == lock["source_hashes"]
                and file_hash(run_dir / "validation_predictions.json") == lock["validation_sha256"],
                "보관 실행 잠금 메타데이터 불일치")

    if args.step == "stage2":
        path = run_dir / STAGE2_CALLS
        require(file_hash(path) == outputs["stage2"]["raw_calls_sha256"], "2단계 원응답 로그 해시 불일치")
        signals = assemble(prepared, run_dir, outputs, read_json(path), lock)
        write_briefs(run_dir / "stage2_briefs.md", signals)
        write_json(run_dir / "signals.json", signals)
        print(f"2단계 {signals['scope']['unique']}건, 월별 집계 {len(signals['monthly']):,}행, 브리프 {len(signals['briefs'])}건")
    elif args.step == "gemma":
        path = run_dir / CALL_FILE
        require(file_hash(path) == read_json(run_dir / RESULTS_FILE)["log_refs"][CALL_FILE],
                "1단계 원응답 로그 해시 불일치")
        result = build_gemma(prepared, run_dir, outputs, read_json(path))
        write_json(run_dir / "posthoc_gemma_fence_strip.json", result)
        print("Gemma 사후 민감도 분석 저장")
    else:
        if args.provider_usd is None:
            parser.error("billing requires --provider-usd")
        require(file_hash(run_dir / CALL_FILE) == read_json(run_dir / RESULTS_FILE)["log_refs"][CALL_FILE]
                and file_hash(run_dir / STAGE2_CALLS) == outputs["stage2"]["raw_calls_sha256"],
                "청구 추정 대조의 호출 로그 해시 불일치")
        reconcile(run_dir, frozen_root, frozen_run, read_json(run_dir / CALL_FILE),
                  read_json(run_dir / STAGE2_CALLS), args.provider_usd)
        print(f"DeepInfra 제공사 청구 USD {args.provider_usd:.2f}")


if __name__ == "__main__":
    main()
