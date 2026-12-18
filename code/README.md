# SafeVOC 1단계 실행

## Mac에서 ②·③과 테스트

프로젝트 루트에서 실행한다. ②는 원문 CSV와 라벨을 무결성 검사에 사용하고 건수·분포·해시만 출력한다. ③은 검증 macro-F1만 출력한다.

```sh
python3 -m venv code/.venv
source code/.venv/bin/activate
python -m pip install -r code/requirements.txt
PYTHONPATH=code python -m unittest discover -s code/tests -v
PYTHONPATH=code python -c 'import json; from safevoc.data import prepare; print(json.dumps(prepare(".").audit, ensure_ascii=False, indent=2))'
PYTHONPATH=code python -c 'from safevoc.data import prepare; from safevoc.baseline import fit_classical; print([(k, x["chosen_C"], x["validation_macro_f1"]) for k, x in fit_classical(prepare(".")).selection.items()])'
```

`page_data.json`은 실제 1단계 자료에서 재생성한 기술 데이터 사전본이다. `stage1-technical-preview` ID로 실험 결과와 구분한다. 다음 명령은 기존 초안과 월별 값을 모두 대조한 뒤 기술 데이터를 다시 만든다.

```sh
python code/build_page_data.py --output code/page_data.json
```

## VS Code에서 Colab 커널 연결

1. VS Code에서 Google의 [Colab 확장](https://marketplace.visualstudio.com/items?itemName=Google.colab)을 설치한다. 이 폴더의 [실험 노트북](SafeVOC_Experiment.ipynb)을 열고 **Select Kernel → Colab → Auto Connect**를 고른다. BERT 단계는 GPU 런타임을 사용한다.
2. Colab 서버에서 접근할 프로젝트 복사본을 준비한다. Google Drive를 사용하면 확장의 **Colab: Mount Google Drive to Server**를 실행한 뒤 ①의 `PROJECT_ROOT`를 서버 경로로 지정한다. 프로젝트 복사본에는 `code/`, `deliverables/safevoc_poc_v1_1/`, `research/20261203/`, `safevoc-page-draft/index.html`의 상대 경로를 유지한다. Drive에서 실행할 때는 작업 중 장부와 체크포인트를 Colab의 `/content`에 두고, 셀 실행이 끝난 시점의 산출물 폴더를 보존한다.
3. ①부터 실행한다. 기본값 `PAID_ENABLED=False`에서 ⑤가 호출 수·토큰·비용 계획을 저장하고 파일럿 시작 전에 중단한다. 환율 정보가 없는 계획에는 USD와 원화 미산정 상태가 표시된다. Colab에서 생성한 실행 ID를 기록한다. 같은 실행을 재개하려면 같은 `RUN_ID`와 `RUNS_ROOT`를 지정한다.

## 승인된 유료 실행 준비

`billing_runtime.example.json`을 실행 폴더의 `billing_runtime.json`으로 복사한다. 환율·기준일·출처·해외결제 수수료율·적용 세율을 입력한다. 요율은 소수로 기록한다. 실제 요금·tier·프로모션·캐시·추론 청구 조건을 실행 직전에 확인하고 출처를 입력한다. 네 모델의 문맥/출력 한도와 `completion_tokens`의 추론 토큰 포함 여부도 근거와 함께 입력한다. `max_tokens_includes_billable_generation`은 전체 청구 대상 생성 토큰이 `max_tokens`에 포함된다는 사실을 확인한 경우에만 true로 기록한다. 단가를 바꿔야 하면 요청 전에 버전과 변경 근거를 고정한다.

기지출과 확인된 일회 비용은 서로 다른 `id`로 `prior_costs`에 넣는다. 각 항목에 `krw`, `source`, `type`을 기록한다. 같은 프로젝트의 다른 실행에서 이미 지출한 금액도 포함한다. 추정과 확정 청구를 분리하고, 영수증 원본은 비공개로 보관한다.

유료 실행을 승인할 때만 ①에서 `PAID_ENABLED=True`로 설정한다. ⑤는 Colab Secrets를 시도하고 접근할 수 없으면 비표시 입력을 요청한다. 키를 설정 JSON이나 노트북 셀에 입력하지 않는다. VS Code Colab 확장의 Secrets 동작은 [공식 이슈 안내](https://github.com/googlecolab/colab-vscode/wiki/Known-Issues-and-Workarounds#userdataget)에 기록되어 있다.

1단계 기본 API 호출은 총 2,244회다. 파일럿 60회는 시작 상한의 생성 길이 측정용이다. ⑥에서 공통 상한을 동결한 뒤 ⑦에서 별도 검증 372회로 대표를 잠근다. ⑧에서 test_main 876회와 test_ext 936회의 모델·토큰 제약과 실제 요청의 예상 비용을 다시 확인한다. 예산과 문맥 추정은 실행 전 입력에 근거한다. 중단 사유, ⑦ 잠금, 원시 응답과 사용량은 실행 폴더에 기록된다. 기존 실행과 같은 폴더에서는 완료된 API 시도를 재전송하지 않는다. 응답 없이 예약이 남아 있으면 청구 상태를 확인하기 전 재호출을 중단한다.

프로젝트의 새 실행 계획은 세금·수수료 포함 25달러 및 원화 환산 최대 33,000원 상한으로 1·2단계를 한 유료 세션에 묶는다. 노트북 ⑪은 E-GMP 사전 수집을 확인한 같은 세션에서 검증에서 잠긴 전체 LLM 대표와 고전·BERT 대표의 전체 판정을 차종별로 저장한다. 별첨 E의 공통 분류표 고정·사전 30건 점검은 세션 전 별도 준비에 포함한다. 월별 집계·권고·백테스트는 후속 로컬 분석 범위다.

## 산출물과 검증

⑩은 실제 실행 후 다음 파일을 같은 실행 ID로 연결한다.

| 파일 | 내용 |
|---|---|
| `predictions.json` | test_main과 test_ext의 원문·정답과 ODI별 15개 예측. 상태·sentinel·인용 검사 결과와 BERT 보조 seed를 포함한다. |
| `results.json` | test_main 73건·test_ext 78건, 합산 151건(보조), 민감도 67건의 지표 및 CI, 9개 탐색적 차이, 대표 잠금, 로그 해시. |
| `page_data.json` | 차량군·분할·기술 수치·사례·월별 v0·공식 사건 출처. |
| `raw_calls.json`, `evaluation_timing.json`, `billing_evidence.json` | API 시도와 토큰, 사례별 시간, 청구/환산 근거. 원시 로그는 실행 기록으로 보관한다. |
| `pilot_results.json`, `generation_frozen.json`, `validation_predictions.json`, `validation_lock.json`, `verification.json` | 파일럿, 토큰 상한 동결, 대표 선택, 재계산 결과. |

요청 전 비용에는 1.3배 입력 여유와 허용 재시도를 반영한다. 응답을 받은 뒤에는 usage에서 실제로 보고한 토큰을 사용한다. 추론 토큰은 청구 총량에 한 번만 넣는다. 요율이 확인되지 않은 캐시 토큰은 미할인 요율로 추정한다. 비용·시간의 미확인과 미실행은 null 및 상태로 남긴다. 검색 인덱스·캐시 구축 시간은 사례별 추론 시간과 함께 별도 항목으로 보존한다.

실제 청구 확인 후 `billing_evidence.json`에 호출별 `attempt_bills`의 `attempt_id, krw, source`, 고전/BERT 평가의 `local_evaluation_bills`의 `cohort, method_id, krw, source`, 총 청구의 `project_actual_total_krw, project_actual_source`를 채운다. 확인 자료가 있는 경우에만 0원을 기록한다. ⑩을 재실행하면 결과를 다시 계산하고 기존 예측·호출 로그를 그대로 쓴다. 독립 검증은 다음 명령으로 수행한다.

```sh
python code/validate_artifacts.py --root . --run-dir code/runs/실행ID
```

종료 코드 0은 검증·완주·청구 확인, 1은 불일치, 2는 미완주 또는 청구 확인 대기다. 비율은 0~1로 저장하고 표시용 백분율은 소수점 한 자리다. 검증 수치의 절대 허용오차는 1e-10이다.

각 코호트의 CI는 해당 코호트의 등급 층과 사례 예측을 사용해 5,000회 계산한다. test_main, test_ext, 합산은 분석계획의 주 평가 seed를 각각 재초기화하고, 민감도는 분석계획의 별도 seed를 사용한다.

## E-GMP 수집과 ⑪의 판정 저장

프로젝트 루트에서 `python code/collect_egmp.py --dry-run`은 저장본의 건수만 읽는다. 저장본이 없으면 건수는 null이다. 사용자가 `python code/collect_egmp.py --collect`로 수집할 때만 [NHTSA complaintsByVehicle](https://www.nhtsa.gov/nhtsa-datasets-and-apis)에 접속한다. 원본 응답 바이트, components를 포함한 CSV, 차종·연식별 해시와 실패 정보는 `research/20261203/stage2_data/` 아래 날짜가 기록된 별도 스냅샷에 보존된다. 수집 도구의 화면 출력은 건수·접수일 범위·두 파일 해시·실패 건수로 제한한다. Colab에서 실행할 프로젝트 복사본에도 이 폴더를 포함한다.

⑪은 ⑦의 대표 잠금, ⑩의 두 평가 코호트 저장·검증, ②의 수집 매니페스트 해시를 검사한다. 수집 실패가 기록된 차종은 수집을 완료한 최신 스냅샷이 필요하다. Strict RAG는 접수일이 확인된 확정 학습 73건에서 질의 접수일보다 이른 자료만 사용한다. 질의 접수일이 없으면 검색 사례를 0건으로 제한하고 로컬 시점 분석에서 제외할 날짜 상태를 저장한다. 출처가 겹치는 동일 ODI는 원문·접수일이 일치하면 한 건으로 판정하고 출처를 모두 보존한다. 서로 다른 원문 또는 날짜가 같은 ODI로 나타나면 중단한다.

전체 예상액에는 동결 생성 상한과 허용 재시도 예약액을 포함한다. 사전 점검 산출물은 `stage2_preflight.json`이다. ⑪이 진행되면 `predictions.json`의 `stage2.records`에 `stage=2`, `gold=null`인 레코드를 저장하고 호출 기록은 같은 SQLite 장부로 집계한다. `stage2_raw_calls.json`은 비공개 원시 로그로 보관한다.

## 단일 HTML 프로젝트 페이지

`safevoc-page-draft/index.html`이 편집 원본이며 `site/index.html`이 Padlet과 GitHub Pages에 공통으로 쓰는 배포본입니다. 기술 수치와 최신 모델 표시명은 `code/page_data.json`에 있습니다. 기본 내장 명령은 실행 전 상태로 두 HTML을 함께 갱신합니다.

```sh
python3 code/embed_page_data.py
```

실험 후에는 공개 범위를 검토한 네 JSON을 넘깁니다. 렌더러는 브라우저 안에서 지표나 권고를 다시 계산하지 않습니다.

```sh
python3 code/embed_page_data.py \
  --results /path/to/results.json \
  --predictions /path/to/predictions.json \
  --page-data /path/to/page_data.json \
  --signals /path/to/signals.json
```

`results.json`과 `predictions.json`은 위 ⑩ 산출물 구조를 사용합니다. 내장 스크립트가 첫 화면의 과제·표본·지표 표시 메타데이터를 보완하며, 공식 사건은 지정된 카탈로그에서 읽습니다. `page_data.models`가 모델 계열별 공개 표시명을 결정합니다. `page_data.json`은 `build_page_data.py`로 재생성할 때도 이 표시명과 기술 집계 대조의 기준이 됩니다.

`code/signals.json`은 실행 전 구조입니다. 후속 집계에서는 `state`와 `cutoff` 및 `monthly`, `comparisons`, `alert_groups`, `agreement`, `coverage`, `costs`, `briefs` 배열을 사용합니다. 필드별 화면 연결은 [숫자 출처표](../safevoc-page-draft/verification/README.md)의 ‘실험 후 채워지는 숫자’에 있습니다. `vehicle` 키는 모델과 연식을 공백으로 연결한 문자열, `month`는 ISO 연월, `n`은 권고 기준 건수입니다. `representatives`에는 선택한 `method_id`를 넣습니다. `recommendation_level`은 `observe`, `caution`, `review_recommended` 또는 null입니다. 미관측 집계는 null로 남깁니다. 전환 화면 예시는 [모의 데이터](page_fixtures/)에서 확인할 수 있습니다.

배포 절차는 [site 안내](../site/README.md), 브라우저 검증과 스크린샷은 [검증 기록](../safevoc-page-draft/verification/README.md)에 있습니다. 실제 산출물을 공개할 때는 HTML 소스에 포함되는 원문·라벨·출처 정보를 검토한 파일을 사용합니다.
