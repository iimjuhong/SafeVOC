#!/usr/bin/env python3
"""Build the final offline SafeVOC page from saved experiment artifacts."""
import argparse
import csv
import hashlib
import html
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# 연구자 판정 근거 요약과 추가 인용 구절(이전 페이지 초안 DATA.examples에서 가져옴).
# 등급은 page_data.json과 일치하는지, 인용은 원문에 그대로 있는지 빌드 때 검사한다.
NOTES = {
    "11441332": ("실제 충돌에서 운전석 에어백 미전개와 신체 충격이 보고됩니다. 보호 기능 실패 진술이라 긴급 검토 대상입니다.", []),
    "11541676": ("회생 제동으로 정차할 때 후륜이 불안정하게 느껴진다는 이상 징후입니다. 실제 제동력 저하나 방향 제어 상실은 보고되지 않았습니다.", []),
    "11700148": ("운전자의 페달 조작 없이 제동이 작동했다고 보고됩니다. 고속 주행 같은 추가 긴급 상황은 원문에서 확인되지 않습니다.", []),
    "11460268": ("freeway 주행 중 의도치 않은 급제동이 보고됩니다. 속도 수치는 없지만 고속도로 문맥으로 R4-CONTROL을 적용합니다.",
                 ["The most recent time on 4/8 on the freeway."]),
    "11378638": ("제동·조향·구동·보호 기능과 연결되는 설명이 없는 소음 불편입니다.",
                 ["IT WILL STOP WHEN APPROACHING A STOP OR WHEN OPENING THE FRONT WINDOWS"]),
    "11684516": ("고장 경험이 없다고 명시한 리콜 부품 지연 민원입니다. 리콜 미조치는 별도 업무 맥락으로 기록합니다.",
                 ["The contact had not experienced a failure."]),
    "11710212": ("성인이 탑승했는데 에어백이 비활성 상태였고, 수리 후에도 재발했다는 보호 기능 이상 보고입니다.",
                 ["Problem is still occurring"]),
    "11665064": ("진단 대상은 에어백 on/off 표시 장치입니다. would not work는 수리하지 않았을 때의 설명으로 읽고, 현재 에어백 기능 상실로 추정하지 않습니다.",
                 ["Was told this needed to be fixed or the airbag would not work."]),
}



def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def embed(value):
    return compact(value).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def fmt_vehicle(make, model, year):
    return f"{year}년형 {make.title()} {model if any(c.isdigit() for c in model) else model.title()}"


def model_vectorizer(vectorizer):
    assert vectorizer.analyzer == "word" and vectorizer.lowercase and vectorizer.token_pattern == r"(?u)\b\w\w+\b"
    assert vectorizer.use_idf and vectorizer.smooth_idf and vectorizer.norm == "l2"
    assert not any((vectorizer.stop_words, vectorizer.strip_accents, vectorizer.binary,
                    vectorizer.sublinear_tf, vectorizer.tokenizer, vectorizer.preprocessor))
    return {"vocabulary": vectorizer.vocabulary_, "idf": vectorizer.idf_.tolist(),
            "ngram_range": list(vectorizer.ngram_range)}


def browser_models(prepared, run, predictions, js, tolerance):
    path = run / "classical.joblib"
    lock = load(run / "validation_lock.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == lock["model_files"][path.name], "LR 보관 파일 해시 불일치"
    classical = joblib.load(path)
    lr = classical.models["M01"]
    vectorizer = classical.vectorizer
    exported = {**model_vectorizer(vectorizer), "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
                "classes": lr.classes_.tolist()}
    assert lr.coef_.shape[0] == len(lr.classes_) > 2 and lr.solver != "liblinear"
    validation = load(run / "validation_predictions.json")
    assert [q.odi for q in prepared.validation] == validation["odi_order"]
    queries = [q.summary for q in prepared.validation] + [row["summary"] for row in predictions["records"]]
    expected_grades = [row["grade"] for row in validation["methods"]["M01"]]
    expected_grades += [row["methods"]["M01"]["grade"] for row in predictions["records"]]
    features = vectorizer.transform(queries)
    expected = lr.predict_proba(features)
    assert lr.predict(features).tolist() == expected_grades, "저장 LR 등급과 predict_proba 모델 불일치"
    cases = compact(queries)
    script = f"{js}\nconst rows = {cases};\nconst model = {compact(exported)};\n"
    script += "console.log(JSON.stringify(rows.map(text => SafeVOCDemo.predict(model, text, 0).probabilities)));"
    checked = subprocess.run(["node", "-"], input=script, capture_output=True, check=True, encoding="utf-8")
    actual = np.asarray(json.loads(checked.stdout))
    assert actual.shape == expected.shape
    delta = float(np.max(np.abs(actual - expected)))
    if delta > tolerance or not np.isfinite(delta):
        raise ValueError(f"브라우저 LR과 sklearn 확률 차이 {delta} > {tolerance}")
    print(f"LR 확률 대조: 검증 {len(prepared.validation)} / 평가 {len(predictions['records'])}, 최대 차이 {delta:.3g}")

    examples = {example.query.odi: example for example in prepared.train}
    rag_vectorizer = TfidfVectorizer()
    rag_vectorizer.fit([example.query.summary for example in prepared.train])
    ids = prepared.splits["rag"]
    pool = rag_vectorizer.transform([examples[odi].query.summary for odi in ids])
    records = []
    for i, odi in enumerate(ids):
        record = pool.getrow(i)
        records.append({"odi": odi, "text": examples[odi].query.summary, "grade": examples[odi].grade,
                        "vector": sorted(zip(record.indices.tolist(), record.data.tolist()))})
    return exported, {**model_vectorizer(rag_vectorizer), "pool": records}, {
        "validation_count": len(prepared.validation), "evaluation_count": len(predictions["records"]),
        "maximum_delta": delta, "tolerance": tolerance,
    }


def metric_pack(metrics):
    return {"f1": metrics["macro_f1"], "f1ci": metrics["macro_f1_ci95"], "r4": metrics["recall_grade4"],
            "hr": metrics["recall_high_risk"], "fa": metrics["high_risk_false_alarm"],
            "conf": metrics["confusion"]["counts"], "invalid": metrics["invalid"], "abstain": metrics["abstain"]}


def stage2_data(signals, stage2, page, taxonomy):
    assert stage2["state"] == signals["state"] == "executed"
    assert stage2["report"]["saved_cases"] == signals["scope"]["unique"] == len(stage2["records"])
    method_ids = [x["method_id"] for x in signals["representatives"]]
    comparisons = [row for row in signals["comparisons"] if row.get("N") == signals["primary_N"]]
    names = {key: item["label"] for key, item in taxonomy["tags"].items()}
    for row in comparisons:
        row["symptom_label"] = names[row["symptom_group"].split(":", 1)[1]]
    target = next(row for row in page["vehicles"]["groups"] if row["model"] == "IONIQ 5")
    monthly = {m: Counter() for m in method_ids}
    cutoff_month = signals["cutoff"][:7]
    for row in stage2["records"]:
        if row["date_received"] is None or row["date_received"][:7] > cutoff_month:
            continue
        if any(all(str(src[k]) == str(target[k.removeprefix("model_")]) for k in ("make", "model", "model_year"))
               for src in row["sources"]):
            for method_id in method_ids:
                if row["methods"][method_id]["grade"] in (3, 4):
                    monthly[method_id][row["date_received"][:7]] += 1
    vehicle_order = sorted({row["vehicle_year"] for row in comparisons},
                           key=lambda vehicle: (vehicle.split(" ", 1)[1].rsplit(" ", 1)[0] != target["model"], vehicle))
    return {"scope": signals["scope"], "methods": method_ids, "target": fmt_vehicle(**target_for_label(target)),
            "vehicleOrder": vehicle_order,
            "alerts": [item for item in signals["alert_group_counts"] if item["N"] == signals["primary_N"]],
            "comparisons": comparisons, "cutoff": signals["cutoff"],
            "series": {m: [monthly[m][month] if month <= cutoff_month else None
                           for month, _, _ in page["monthly_v0"]["months"]] for m in method_ids}}


def target_for_label(target):
    return {key: target[key] for key in ("make", "model", "year")}


def add_saved_gemma(root, run, saved, predictions, posthoc):
    from postprocess.gemma_fence_strip import GEMMA, replay
    from safevoc.data import EVALUATION_COHORTS, PACKAGE
    from safevoc.io import file_hash
    from safevoc.parsing import allowed_codes

    raw_path = run / "raw_calls.json"
    for name in ("predictions.json", "validation_predictions.json", raw_path.name):
        assert file_hash(run / name) == posthoc["source_hashes"][name], f"Gemma 사후 분석 원천 해시 불일치: {name}"
    raw = {attempt["attempt_id"]: attempt for attempt in load(raw_path) if attempt["method_id"] in GEMMA}
    rules = (root / PACKAGE / "01a_LLM_Frozen_Rules.txt").read_text(encoding="utf-8")
    codes = allowed_codes(rules)
    assert {row["cohort"] for row in saved} == set(EVALUATION_COHORTS)
    strict_rows = {(row["cohort"], row["odi"]): row["methods"] for row in predictions["records"]}
    assert len(strict_rows) == len(saved), "저장 신고의 코호트·ODI 중복"

    for cohort in EVALUATION_COHORTS:
        rows = {row["odi"]: row for row in saved if row["cohort"] == cohort}
        adjusted_cohort = posthoc["cohorts"][cohort]
        assert len(rows) == adjusted_cohort["n"], f"Gemma 사후 분석 코호트 건수 불일치: {cohort}"
        for method in GEMMA:
            cases = adjusted_cohort["methods"][method]["cases"]
            assert len(cases) == len(rows) and {case["odi"] for case in cases} == rows.keys(), (cohort, method)
            for case in cases:
                odi = case["odi"]
                row = rows[odi]
                strict = strict_rows[cohort, odi][method]
                attempt_id = case["attempt_id"]
                assert attempt_id == (strict["attempt_ids"] or [None])[-1], (cohort, method, odi)
                attempt = raw[attempt_id] if attempt_id is not None else None
                if attempt is not None:
                    assert (attempt["phase"], attempt["method_id"], attempt["odi"]) == (cohort, method, odi)
                adjusted, fence_strip = replay(strict, attempt, row["text"], codes)
                assert (adjusted["sentinel"], adjusted["status"], fence_strip) == (
                    case["adjusted_sentinel"], case["adjusted_status"], case["fence_strip"]
                ), (cohort, method, odi)
                assert adjusted["grade"] == (case["adjusted_sentinel"] if adjusted["status"] == "valid" else None)
                quote = adjusted["evidence_quote"]
                evidence = adjusted["evidence"]
                assert evidence["status"] == case["adjusted_evidence_status"], (cohort, method, odi)
                if quote:
                    matches = quote in row["text"]
                    assert evidence["match"] is matches, (cohort, method, odi)
                    assert case["adjusted_evidence_status"] == ("match" if matches else "mismatch")
                row["methods"][method]["posthoc"] = {
                    "grade": adjusted["grade"], "status": adjusted["status"],
                    "rule_code": adjusted["rule_code"], "evidence_quote": quote,
                    "evidence": {"match": evidence["match"]},
                }


def build(root, template, outputs):
    sys.path.insert(0, str(root / "code"))
    from safevoc.data import prepare

    prepared = prepare(root)
    run = root / "code/runs/paid-20261217"
    here = template.parent
    page = load(root / "code/page_data.json")
    links, ui = (load(here / name) for name in ("page_links.json", "page_ui.json"))
    if not all(url.startswith("https://") for url in links.values()):
        raise ValueError("페이지 링크는 HTTPS를 사용해야 합니다.")
    res, predictions, operation, signals, posthoc = (
        load(run / name) for name in ("results.json", "predictions.json", "operating_points.json",
                                     "signals.json", "posthoc_gemma_fence_strip.json"))
    assert res["execution_id"] == predictions["execution_id"] == signals["execution_id"] == run.name
    assert res["coverage"]["all_15_completed"]
    percentiles = re.findall(r"\d+(?:\.\d+)?", prepared.plan["bootstrap"]["interval"])
    ci_percent = f"{float(percentiles[1]) - float(percentiles[0]):g}%"
    js = (here / "browser_lr.js").read_text(encoding="utf-8")
    lr, rag, parity = browser_models(prepared, run, predictions, js, ui["max_probability_delta"])

    bert = load(root / "code/runs/baselines-20261204/bert/training.json")
    settings = prepared.config
    stage_settings = load(root / settings["stage2_settings_file"])
    collect = load(root / "research/20261203/stage2_data/collection_manifest.json")
    event_catalog = load(root / stage_settings["official_events"])["events"]
    taxonomy = load(root / "code/postprocess/stage2_taxonomy_r1.json")
    with (root / settings["data"]["raw_csv"]).open(encoding="utf-8-sig", newline="") as f:
        rows = {row["odi_number"]: row for row in csv.DictReader(f)}
    results = {}
    for name, label in (("test_main", "주 평가"), ("test_ext", "확장 평가"), ("combined_151", "합산 · 보조")):
        cohort = res[name]
        results[name] = {"label": label, "n": cohort["n"], "methods": {m: metric_pack(x) for m, x in cohort["methods"].items()},
                         "gemma": {m: metric_pack(x["adjusted"]) for m, x in posthoc["cohorts"][name]["methods"].items()}}
    op = operation["cohorts"]["combined_151"]
    selected_llm = operation["validation"]["selected_llm_only"]
    selected_all = operation["validation"]["selected"]
    all_key = f"{selected_all['method_id']}:{selected_all['rule']}"
    ops = {"llm": {**selected_llm, **op["llm_only_representative"]["metrics"]},
           "baseline": {**selected_all, **op["metrics"][all_key]}, "n": op["n"],
           "scenarios": op["llm_only_representative"]["daily_review_scenarios"]}
    hit, false_alarm = ops["llm"]["grade4_recall"], ops["llm"]["false_alarm_rate"]
    selection = res["selection"]["selected"]
    choice_tags = {selection["baseline"]: "기준선 대표", selection["llm"]: "LLM 대표",
                   selected_llm["method_id"]: "LLM 전용 운영점"}
    registry = [{"id": m["method_id"], "family": m["family"], "model": m["model"], "cond": m["condition"],
                 "tag": choice_tags.get(m["method_id"]), "state": res["state"]} for m in res["method_registry"]]
    names = {m["family"]: m["model"] for m in registry if m["family"] in page["models"]}
    scope = stage2_data(signals, predictions["stage2"], page, taxonomy)
    invoice = signals["provider_invoice"]["actual_usd"]
    sizes = page["splits"]["sizes"]
    rub = page["rubric"]
    examples = []
    for row in page["examples"]["records"]:
        odi, summary, output = row["odi"], row["summary"], row["output"]
        reason, extra = NOTES[odi]
        quotes = [output["evidence_quote"], *extra]
        assert all(quote in summary for quote in quotes), "예시 인용 불일치"
        raw = rows[odi]
        examples.append({"odi": odi, "text": summary, "grade": output["grade"], "code": output["rule_code"],
                         "quotes": quotes, "reason": reason, "vehicle": fmt_vehicle(raw["make"], raw["model"], raw["model_year"])})
    hero = next(example for example in examples if example["code"] == "R4-CONTROL")
    saved = [{"odi": row["odi"], "text": row["summary"], "gold": row["gold_grade"], "cohort": row["cohort"],
              "methods": {m: {k: entry.get(k) for k in ("grade", "status", "rule_code", "evidence_quote", "evidence")}
                          for m, entry in row["methods"].items()}} for row in predictions["records"]]
    assert all(set(row["methods"]) == set(res["selection"]["scores"]) for row in saved)
    add_saved_gemma(root, run, saved, predictions, posthoc)
    assert len(rag["pool"]) == sizes["rag"] and not ({p["odi"] for p in rag["pool"]} & {p["odi"] for p in saved})
    primary = str(bert["primary_seed"])
    bert_config = load(root / f"code/runs/baselines-20261204/bert/{primary}/config.json")
    bert_seeds = bert["seeds"]
    bert_curves = {seed: {"curve": [v for _, v in sorted(record["epoch_scores"].items(), key=lambda pair: int(pair[0]))]}
                   for seed, record in bert_seeds.items()}
    events = [{"id": e["event_id"], "date": e["date"], "kind": e["date_kind"], "scope": " · ".join(
        f"{target['model']} {'–'.join(map(str, (min(target['years']), max(target['years'])))) if len(target['years']) > 1 else target['years'][0]}"
        for target in e["scope"]), "url": e["source_url"]} for e in event_catalog if e.get("source_url")]
    variables = {
        "page.stage": signals["stage"], "ci.percent": ci_percent,
        "link.paper": links["paper"], "link.code": links["code"], "link.data": links["data"],
        "link.github_mark_source": links["github_mark_source"],
        "n.total": f"{page['vehicles']['total']:,}", "n.total.raw": page["vehicles"]["total"],
        "n.scope": f"{signals['scope']['unique']:,}", "n.egmp": sum(signals["scope"]["egmp"].values()),
        "n.egmp.date": collect["started_at"][:10],
        "s.train": sizes["train"], "s.val": sizes["validation"], "s.tm": sizes["test_main"], "s.te": sizes["test_ext"],
        "s.fixed": sizes["fixed"], "s.rag": sizes["rag"], "s.comb": results["combined_151"]["n"],
        "s.ext_reviewed": res["audit"]["extension_total_reviewed"],
        "rub.version": rub["version"], "rub.revision": page["rule_revision"], "rub.kmh": rub["high_speed_kmh_at_or_above"],
        "rub.mph": round(rub["high_speed_kmh_at_or_above"] / rub["kmh_per_mph"]),
        "rub.count": len(rub["grades"]), "rub.urgent": max(g["grade"] for g in rub["grades"]),
        "m.n": len(registry), "m.exec": sum(x["state"] == "executed" for x in registry),
        "m.sup": len(prepared.plan["comparison_policy"]["baseline_pool"]),
        "m.llm": len(prepared.plan["comparison_policy"]["LLM_pool"]), "m.fam": len(names),
        "m.conditions": len({record["cond"] for record in registry if record["family"] in names}),
        "llm.names": " · ".join(names.values()), "llm.temp": settings["generation"]["temperature"],
        "m.reps": len(scope["methods"]), "rag.k": settings["retrieval"]["top_k"],
        "cls.ngram": "–".join(map(str, lr["ngram_range"])),
        "bert.layers": bert_config["num_hidden_layers"], "bert.hidden": bert_config["hidden_size"],
        "bert.heads": bert_config["num_attention_heads"], "bert.seq": bert["window"]["max_seq_length"],
        "bert.overlap": bert["window"]["overlap_tokens"], "bert.batch": bert["batch_size_documents"],
        "bert.epochs": len(bert_curves[primary]["curve"]), "bert.lr": f"{bert_seeds[primary]['optimizer']['lr']:g}",
        "bert.seed": primary, "bert.seeds": " · ".join(sorted(bert_seeds, key=int)), "bert.model": bert["model_id"].split("/")[-1],
        "bert.mean": f"{res['test_main']['bert_seed_stability']['macro_f1_mean']:.3f}",
        "bert.sd": f"{res['test_main']['bert_seed_stability']['macro_f1_sample_sd']:.3f}",
        "sel.base": selection["baseline"], "sel.llm": selection["llm"], "sel.op": selected_llm["method_id"],
        "sel.date": res["selection"]["locked_at"][:10], "boot": f"{res['test_main']['resamples']:,}",
        "op.id": selected_llm["method_id"], "op.rule": selected_llm["rule"],
        "op.hit": hit["hits"], "op.urgent": hit["n"], "op.false": false_alarm["hits"],
        "op.low": false_alarm["n"], "op.ci_low": f"{hit['ci95'][0]:.1%}", "op.ci_high": f"{hit['ci95'][1]:.1%}",
        "cost.usd": f"{invoice:.2f}",
        "cost.calls": sum(v["attempts"] for v in res["accounting"]["phase_totals"].values()) + predictions["stage2"]["report"]["api_attempts"],
        "s2.N": signals["primary_N"], "s2.Nsens": "·".join(map(str, signals["sensitivity_N"])),
        "s2.recent": stage_settings["recommendation"]["recent_months"],
        "s2.prev": stage_settings["recommendation"]["previous_months"],
        "s2.insuff": stage_settings["recommendation"]["insufficient_months_after_vehicle_first_report"],
        "s2.mult": re.search(r"(\d+)\s*\*", stage_settings["recommendation"]["B"]).group(1),
        "s2.grades": "·".join(map(str, stage_settings["recommendation"]["high_risk_grades"])),
        "s2.immediate_grade": stage_settings["recommendation"]["immediate"]["predicted_grade"],
        "s2.cutoff": signals["cutoff"], "s2.obs": scope["target"],
        "ev.undated": next(e["id"] for e in events if e["date"] is None),
        "mon.start": page["monthly_v0"]["settings"]["start_month"], "mon.end": page["monthly_v0"]["settings"]["end_month"],
        "mon.total": page["monthly_v0"]["totals"][0], "mon.match": page["monthly_v0"]["totals"][1],
        "date.rubric": re.sub(r"^(\d{4})(\d{2})(\d{2}).*", r"\1-\2-\3", page["rule_revision"]),
        "date.year": stage_settings["deadlines"]["final"][:4],
        "hero.odi": hero["odi"], "hero.vehicle": hero["vehicle"], "hero.grade": hero["grade"], "hero.code": hero["code"],
        "hero.quote": hero["quotes"][0], "demo.top": ui["contribution_count"],
    }
    variables["cite.key"] = f"lim{variables['date.year']}safevoc"
    egmp = [{"label": fmt_vehicle(v["vehicle"]["make"], v["vehicle"]["model"], v["vehicle"]["year"]), "n": v["count"]}
            for v in collect["vehicles"].values()]
    state = {"confidence": ci_percent,
             "grades": [{"g": g["grade"], "name": g["name"], "definition": g["definition"]} for g in rub["grades"]],
             "grades_main": page["splits"]["evaluation_grade_counts"], "grades_ext": page["splits"]["extension_grade_counts"],
             "vehicles": [{"label": fmt_vehicle(**target_for_label(x)), "n": x["count"]}
                          for x in sorted(page["vehicles"]["groups"], key=lambda x: -x["count"])],
             "egmp": egmp, "sizes": sizes, "registry": registry, "names": names, "results": results,
             "selected": selection["baseline"], "selection": selection, "operations": ops,
             "examples": examples, "hero": hero["odi"], "months": page["monthly_v0"]["months"], "events": events,
             "signals": scope, "bert": {"primary": primary, "layers": variables["bert.layers"], "seeds": bert_curves},
             "demo": {"lr": lr, "rag": rag, "parity": parity, "top": ui["contribution_count"],
                      "neighbors": variables["rag.k"], "saved": saved}}
    source = template.read_text(encoding="utf-8")
    rendered = re.sub(r"\{\{([a-zA-Z0-9_.]+)\}\}", lambda m: html.escape(str(variables[m[1]]), quote=True), source)
    assert rendered.count("/*__DATA__*/null") == rendered.count("/*__BROWSER_LR__*/") == 1
    rendered = rendered.replace("/*__BROWSER_LR__*/", js).replace("/*__DATA__*/null", embed(state))
    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        print(f"{output} · {len(rendered.encode('utf-8')):,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("template", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    template = args.template or root / "code/page_v2/template.html"
    outputs = [args.output] if args.output else [root / "site_v2/index.html", root / "publish/SafeVOC/docs/index.html"]
    build(root, template, outputs)


if __name__ == "__main__":
    main()
