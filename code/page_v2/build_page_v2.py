"""SafeVOC 프로젝트 페이지 v2 빌드 스크립트.

페이지의 모든 수치는 아래 JSON·CSV에서 읽어 템플릿의 {{key}} 자리에 채운다.
손으로 적은 수치는 META(과제 안내 문서의 과제 번호)뿐이며, 출처를 주석으로 남긴다.

사용법:
    python3 build_page_v2.py <프로젝트 루트> <template.html> <출력 index.html>
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
TEMPLATE = Path(sys.argv[2])
OUT = Path(sys.argv[3])

P_PAGE = ROOT / "code/page_data.json"
P_RESULTS = ROOT / "code/runs/baselines-20261204/results.json"
P_BERT = ROOT / "code/runs/baselines-20261204/bert/training.json"
P_SETTINGS = ROOT / "deliverables/safevoc_poc_v1_1/SafeVOC_Execution_Settings_v1_1.json"
P_STAGE2 = ROOT / "deliverables/safevoc_poc_v1_1/stage2/SafeVOC_Stage2_Settings_r1.json"
P_COLLECT = ROOT / "research/20261203/stage2_data/collection_manifest.json"
P_EVENTS = ROOT / "research/20261203/stage2_sources/SafeVOC_Official_Event_Catalog_r1.json"
P_CSV = ROOT / "research/20261203/data/SafeVOC_Public_VOC_1061.csv"

# 과제 안내(00_과제안내/ 15선 PDF): 후보 15선 중 14번 「VOC 위험도 자동 검출」
META = {"assignment_total": 15, "assignment_item": 14}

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
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


page = load(P_PAGE)
res = load(P_RESULTS)
bert = load(P_BERT)
settings = load(P_SETTINGS)
stage2 = load(P_STAGE2)
collect = load(P_COLLECT)
events = load(P_EVENTS)
with open(P_CSV, encoding="utf-8-sig") as handle:
    rows = {r["odi_number"]: r for r in csv.DictReader(handle)}


def comma(v):
    return f"{v:,}"


def f3(v):
    return f"{v:.3f}"


def pct(v):
    return f"{v * 100:.1f}%"


def title_vehicle(make, model, year):
    make_t = {"HONDA": "Honda", "HYUNDAI": "Hyundai", "TOYOTA": "Toyota", "KIA": "Kia", "GENESIS": "Genesis"}[make]
    model_t = model if any(c.isdigit() for c in model) else model.title()
    return f"{year} {make_t} {model_t}"


T = {}
sizes = page["splits"]["sizes"]
audit = res["audit"]
registry = res["method_registry"]
status = res["method_status"]

# ---- 데이터 규모
T["n.total"] = comma(page["vehicles"]["total"])
T["n.total.raw"] = page["vehicles"]["total"]
vehicles = sorted(page["vehicles"]["groups"], key=lambda g: -g["count"])
D_vehicles = [{"label": title_vehicle(g["make"], g["model"], g["year"]), "n": g["count"]} for g in vehicles]

egmp = []
for key, v in collect["vehicles"].items():
    egmp.append({"label": title_vehicle(v["vehicle"]["make"], v["vehicle"]["model"], v["vehicle"]["year"]),
                 "n": v["count"], "start": v["received_start"], "end": v["received_end"]})
T["n.egmp"] = comma(sum(e["n"] for e in egmp))
T["n.egmp.raw"] = sum(e["n"] for e in egmp)
T["n.egmp.date"] = collect["started_at"][:10]
T["n.scope"] = comma(page["vehicles"]["total"] + sum(e["n"] for e in egmp))
assert collect["state"] == "complete"

T["s.train"] = sizes["train"]
T["s.val"] = sizes["validation"]
T["s.tm"] = sizes["test_main"]
T["s.te"] = sizes["test_ext"]
T["s.rag"] = sizes["rag"]
T["s.fixed"] = sizes["fixed"]
T["s.comb"] = audit["evaluation_combined_rows"]
T["s.sens"] = audit["sensitivity_rows"]
T["s.ext_reviewed"] = audit["extension_total_reviewed"]
T["s.ext_excluded"] = audit["extension_total_reviewed"] - sizes["test_ext"]
assert sizes["train"] == sizes["fixed"] + sizes["rag"]
assert audit["evaluation_combined_rows"] == sizes["test_main"] + sizes["test_ext"]

# ---- 기준
rub = page["rubric"]
T["rub.version"] = rub["version"]
T["rub.revision"] = page["rule_revision"]
T["rub.kmh"] = rub["high_speed_kmh_at_or_above"]
T["rub.mph"] = round(rub["high_speed_kmh_at_or_above"] / rub["kmh_per_mph"])

# ---- 방법
families = []
for m in registry:
    if m["family"] not in families:
        families.append(m["family"])
llm_fams = [f for f in families if f not in ("Classical", "BERT")]
executed = [m["method_id"] for m in registry if status[m["method_id"]]["state"] == "executed"]
T["m.n"] = len(registry)
T["m.exec"] = len(executed)
T["m.sup"] = sum(1 for m in registry if m["family"] in ("Classical", "BERT"))
T["m.llm"] = sum(1 for m in registry if m["family"] in llm_fams)
T["m.fam"] = len(llm_fams)
T["m.reps"] = stage2["representatives"]["LLM_representatives"] + stage2["representatives"]["baseline_representatives"]
gen = settings["generation"]
T["llm.temp"] = gen["temperature"]
ret = settings["retrieval"]
T["rag.k"] = ret["top_k"]
assert ret["fixed_examples"] == sizes["fixed"]
names = page["models"]
T["llm.names"] = " · ".join(names[f] for f in llm_fams)

# ---- 지도학습 설정
tfidf = res["accounting"]["one_off_seconds"]["classical"]["tfidf_parameters"]
T["cls.ngram"] = "–".join(str(x) for x in tfidf["ngram_range"])
seed_cfg = next(iter(bert["seeds"].values()))["config"]
T["bert.layers"] = seed_cfg["num_hidden_layers"]
T["bert.hidden"] = seed_cfg["hidden_size"]
T["bert.heads"] = seed_cfg["num_attention_heads"]
T["bert.seq"] = bert["window"]["max_seq_length"]
T["bert.overlap"] = bert["window"]["overlap_tokens"]
T["bert.batch"] = bert["batch_size_documents"]
T["bert.epochs"] = max(int(k) for k in bert["seeds"][str(bert["primary_seed"])]["epoch_scores"])
T["bert.lr"] = "2e-5" if bert["seeds"][str(bert["primary_seed"])]["optimizer"]["lr"] == 2e-05 else str(bert["seeds"][str(bert["primary_seed"])]["optimizer"]["lr"])
T["bert.seed"] = bert["primary_seed"]
T["bert.seeds"] = " · ".join(sorted(bert["seeds"], key=int))
T["bert.model"] = bert["model_id"].split("/")[-1]

# ---- 결과
sel = res["selection"]
T["sel.base"] = sel["selected"]["baseline"]
T["sel.base.name"] = next(m["model"] for m in registry if m["method_id"] == sel["selected"]["baseline"])
T["sel.date"] = sel["locked_at"][:10]
T["boot"] = comma(res["test_main"]["resamples"])
COHORTS = [("test_main", "주 평가"), ("test_ext", "확장 평가"), ("combined_151", "합산(보조)")]


def metric_pack(x):
    return {
        "f1": x["macro_f1"], "f1ci": x.get("macro_f1_ci95"),
        "pg": x["per_grade_f1"],
        "r4": x["recall_grade4"], "hr": x["recall_high_risk"], "fa": x["high_risk_false_alarm"],
        "valid": x["valid_output"], "conf": x["confusion"]["counts"],
    }


D_results = {}
for key, label in COHORTS:
    co = res[key]
    D_results[key] = {"label": label, "n": co["n"],
                      "methods": {mid: metric_pack(co["methods"][mid]) for mid in executed}}
tm = res["test_main"]["methods"]
for mid in executed:
    T[f"r.{mid}.f1"] = f3(tm[mid]["macro_f1"])
    T[f"r.{mid}.val"] = f3(sel["scores"][mid])
    T[f"r.{mid}.r4"] = f"{tm[mid]['recall_grade4']['hits']}/{tm[mid]['recall_grade4']['n']}"
    T[f"r.{mid}.fa"] = f"{tm[mid]['high_risk_false_alarm']['hits']}/{tm[mid]['high_risk_false_alarm']['n']}"
T["r.lowrisk"] = tm[executed[0]]["high_risk_false_alarm"]["n"]
for mid in executed:
    assert tm[mid]["valid_output"]["value"] == 1.0
# 관찰 문장용: 검증 최고와 평가 최고
best_val = max(executed, key=lambda m: sel["scores"][m])
best_tm = max(executed, key=lambda m: tm[m]["macro_f1"])
assert best_val == sel["selected"]["baseline"]
T["r.best_tm"] = best_tm
T["r.best_tm.name"] = next(m["model"] for m in registry if m["method_id"] == best_tm)
# SVM 3등급 예측 비중
svm_conf = tm["M02"]["confusion"]["counts"]
T["r.M02.pred3"] = sum(row[2] for row in svm_conf)
# BERT 4등급 예측 수
bert_conf = tm["M03"]["confusion"]["counts"]
T["r.M03.pred4"] = sum(row[3] for row in bert_conf)
stab = res["test_main"]["bert_seed_stability"]
T["bert.mean"] = f3(stab["macro_f1_mean"])
T["bert.sd"] = f3(stab["macro_f1_sample_sd"])
D_bert = {"seeds": {s: {"curve": [v["epoch_scores"][str(e)] for e in range(1, len(v["epoch_scores"]) + 1)],
                        "test_f1": stab["by_seed"][s]["macro_f1"]}
                    for s, v in bert["seeds"].items()},
          "primary": str(bert["primary_seed"]), "layers": seed_cfg["num_hidden_layers"]}
flat = D_bert["seeds"][str(bert["primary_seed"])]["curve"]
T["bert.flatn"] = next(i for i, v in enumerate(flat) if v != flat[0])  # 첫 에폭 값이 유지된 에폭 수

# ---- 비용
bud = res["accounting"]["budget"]
T["cost.cap"] = comma(bud["cap_krw"])
T["cost.spent"] = comma(bud["project_actual_total_krw"])
T["cost.calls"] = sum(v["attempts"] for v in res["accounting"]["phase_totals"].values())

# ---- 2단계
rec = stage2["recommendation"]
T["s2.N"] = rec["primary_N"]
T["s2.Nsens"] = "·".join(str(x) for x in rec["sensitivity_N"])
T["s2.recent"] = rec["recent_months"]
T["s2.prev"] = rec["previous_months"]
T["s2.insuff"] = rec["insufficient_months_after_vehicle_first_report"]
T["s2.grades"] = "·".join(str(g) for g in rec["high_risk_grades"])
T["s2.mult"] = re.search(r"(\d+)\s*\*", rec["B"]).group(1)
T["s2.audit"] = stage2["grouping"]["manual_tag_audit_sample_size"]
T["s2.state"] = stage2["state"]

ev = {e["event_id"]: e for e in events["events"]}
T["ev.pe11"] = ev["PE23-011"]["date"]
T["ev.pe12"] = ev["PE23-012"]["date"]
T["ev.v204"] = ev["24V-204"]["date"]
T["ev.v204b"] = ev["24V-204"]["other_document_version"]["date"]
D_events = []
for eid in ("PE23-011", "PE23-012", "24V-204", "24V-200"):
    e = ev[eid]
    scope = ", ".join(f"{s['model']} {min(s['years'])}" + (f"–{max(s['years'])}" if len(s["years"]) > 1 else "") for s in e["scope"])
    D_events.append({"id": eid, "date": e["date"], "kind": e["date_kind"], "scope": scope, "url": e["source_url"],
                     "verified": e["status"].startswith("verified")})

# ---- 월별 v0
mv = page["monthly_v0"]
T["mon.total"], T["mon.match"] = mv["totals"]
T["mon.n"] = len(mv["months"])
T["mon.start"] = mv["settings"]["start_month"]
T["mon.end"] = mv["settings"]["end_month"]

# ---- 진행 상황 날짜
T["date.rubric"] = f"{page['rule_revision'][:4]}-{page['rule_revision'][4:6]}-{page['rule_revision'][6:8]}"
T["date.settings"] = settings["created_on"]
T["dl.first"] = stage2["deadlines"]["first"]
T["dl.final"] = stage2["deadlines"]["final"]
T["assign.total"] = META["assignment_total"]
T["assign.item"] = META["assignment_item"]

# ---- 예시
examples = []
for r in page["examples"]["records"]:
    odi = r["odi"]
    reason, extra = NOTES[odi]
    quotes = [r["output"]["evidence_quote"]] + extra
    for q in quotes:
        assert q in r["summary"], (odi, q)
    row = rows[odi]
    examples.append({"odi": odi, "text": r["summary"], "grade": r["output"]["grade"], "code": r["output"]["rule_code"],
                     "quotes": quotes, "reason": reason,
                     "vehicle": title_vehicle(row["make"], row["model"], row["model_year"])})
hero = next(e for e in examples if e["code"] == "R4-CONTROL")
T["hero.odi"] = hero["odi"]
T["hero.vehicle"] = hero["vehicle"]

D = {
    "vehicles": D_vehicles, "egmp": egmp, "sizes": sizes,
    "grades_main": page["splits"]["evaluation_grade_counts"], "grades_ext": page["splits"]["extension_grade_counts"],
    "grades": [{"g": g["grade"], "name": g["name"]} for g in rub["grades"]],
    "examples": examples, "hero": hero["odi"],
    "registry": [{"id": m["method_id"], "family": m["family"], "model": m["model"], "cond": m["condition"],
                  "state": status[m["method_id"]]["state"]} for m in registry],
    "names": names, "results": D_results, "val_scores": {m: sel["scores"][m] for m in executed},
    "selected": sel["selected"]["baseline"], "bert": D_bert,
    "months": mv["months"], "events": D_events,
}

html = TEMPLATE.read_text(encoding="utf-8")
html = html.replace("/*__DATA__*/null", json.dumps(D, ensure_ascii=False, separators=(",", ":")))


def fill(m):
    key = m.group(1)
    if key not in T:
        raise KeyError(f"템플릿 키 없음: {key}")
    return str(T[key])


html = re.sub(r"\{\{([a-zA-Z0-9_.]+)\}\}", fill, html)
assert "{{" not in html
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({len(html):,} bytes), keys used: {len(T)}")
