# SafeVOC 유료 실행 체크리스트 · 2026-12-16

1. Drive에 프로젝트를 복사하고 `SafeVOC_Experiment.ipynb`를 VS Code에서 연다. `Select Kernel → Colab`에서 GPU 런타임을 선택한다. Colab 확장의 Drive 연결이 필요하면 명령 팔레트에서 `Colab: Mount Google Drive to Server...`를 사용한다. 프로젝트에는 E-GMP 수집 폴더와 매니페스트가 포함되어야 한다. [Google Colab 확장 안내](https://marketplace.visualstudio.com/items?itemName=google.colab)
2. `code/runs/paid-20261211/billing_runtime.json` 초안을 Drive 실행 폴더 `/content/drive/MyDrive/SafeVOC-runs/paid-20261211/`에 둔다. DeepInfra의 ⑤ 전 기술 점검이 관측한 usage와 오류를 저장한다. 모델별 출력 한도, 추론 토큰의 `completion_tokens` 포함 여부, `max_tokens`가 모든 청구 생성 토큰을 제한하는지와 그 출처를 확인한 뒤 남아 있는 해당 필드를 첫 파일럿 호출 전에 채운다. 공식 문서의 “대부분 16,384”를 모델별 한도로 대입하지 않는다. 세금·수수료는 첫 유료 호출 전에 확인한 영수증이나 카드 청구 자료가 있으면 갱신한다. [DeepInfra 생성 한도](https://docs.deepinfra.com/chat/overview#max-output-tokens) · [DeepInfra 추론 안내](https://docs.deepinfra.com/chat/reasoning)
3. ①의 경로·실행 옵션을 아래처럼 설정한다. `RUN_ID`는 폴더 이름 한 개이고, 실제 실행 폴더는 `RUNS_ROOT/RUN_ID`다. API 키는 Colab Secrets의 `DEEPINFRA_API_KEY`에 저장하거나 ⑤의 비표시 `getpass`에 입력한다.

```python
MOUNT_GOOGLE_DRIVE = True
PROJECT_ROOT = "/content/drive/MyDrive/SafeVOC"
RUN_ID = "paid-20261211"
RUNS_ROOT = "/content/drive/MyDrive/SafeVOC-runs"
PAID_ENABLED = True
```

## 1차 제출 기준선 업로드

Mac의 `code/runs/baselines-20261204/`에서 아래 항목을 Drive의 `내 드라이브/SafeVOC-runs/baselines-20261204/`로 복사한다. Colab에서 이 폴더는 `/content/drive/MyDrive/SafeVOC-runs/baselines-20261204/`이며, `paid-20261211/`와 같은 수준에 있다.

- `classical.joblib`
- `partial_baseline_lock.json`
- `baseline_runtime.json`
- `baseline_validation_predictions.json`
- `predictions.json` · ⑧에서 151건의 M01~M03 및 BERT 보조 seed 평가 예측을 불러오는 1차 제출 원본
- `bert/` 전체. `17/`, `42/`, `2026/`의 `model.pt`와 `config.json`, `tokenizer/`, `training.json`, `checkpoints.json`이 포함된다.

BERT 보관본은 약 1.2GB다. ⑦에서 검증한 파일을 현재 실행 폴더에도 복사해 잠금에 묶는다. ⑦은 BERT 세 seed의 검증 31건을 대조한다. GPU에서 다르면 CPU로 다시 대조하고, CPU에서도 다를 때 중단한다. 대조 내역과 채택 장치는 `baseline_bert_validation_check.json`에 기록한다. ⑧은 `predictions.json`의 SHA-256을 검사한 뒤 저장 등급을 사용한다. ⑩의 운영점 규칙 S는 연속 위험 점수를 산출한다. 보고서에는 학습 장치와 검증 대조 장치, 평가 등급 출처를 기록한다. 업로드·해시·패키지 검사에 실패하면 ⑦에서 중단한다. 재학습을 별도로 승인하는 경우 새 실행 ID를 사용하고 Colab 재학습 기준선으로 표시한다.

## 셀 실행 순서

①② → ⑤ 전 기술 점검 → ⑤ → ⑥ → ⑦ → ⑧ → ⑩ → ⑪. ⑦은 같은 RUNS_ROOT 아래 baselines-20261204의 고전 모델과 BERT 세 seed, 검증 31건의 저장 예측을 확인하고 재사용한다. ③·④는 건너뛴다. ⑨를 건너뛰어도 ⑩이 지표를 계산하고 검증한다.

| 셀 | 작업 | 파일럿 전 시간 가정 |
|---|---|---|
| ①② | Drive, 의존성 설치, 원천·분할 검사 | 약 1–5분 |
| ⑤ 전 기술 점검 | 학습 사례 1건 × 4모델, 총 4회 | 약 1분 내외(응답 지연 별도) |
| ⑤ | 파일럿 60회 | 약 5–15분 |
| ⑥ | 파일럿 최대 생성 토큰 × 2 동결, 잔여 1·2단계 예산 계산 | 약 1–2분 |
| ⑦ | 1차 제출 기준선 불러오기, 검증 372회, 대표와 운영점 잠금 | API 약 31–93분 + Drive 파일 검증 및 저장 |
| ⑧ | 두 평가 코호트 1,812회 | API 약 2.5–7.6시간 |
| ⑩ | 지표·운영점 시나리오 저장 및 재계산 검증 | 약 1–5분 |
| ⑪ | 고유 ODI 1,459건에 전체 LLM 대표와 고전·BERT 대표 적용 | API 약 2.0–6.1시간 + 로컬 처리 |

위 API 시간은 직렬 실행에서 기본 요청당 5–15초를 가정한 범위다. ⑤가 파일럿에서 관측한 모델별 요청당 시간(재시도 포함)을 사용해 ⑦·⑧·⑪ 예상 API 시간을 다시 표시한다. Drive 입출력과 Colab 재접속 시간은 별도다.

⑤ 전 기술 점검과 ⑤는 캐시 0%·50%·70%의 예상 비용을 표시하고 `cost_scenarios.json`에 저장한다. 표는 세금·수수료 포함 총액을 설정의 25달러 및 환율 환산 상한과 비교한다. 원화 상한은 천 원 단위 내림이며 현재 33,000원이다. ⑥은 파일럿 실측 단가와 재시도율(최소 5%)로 잔여 비용을 예측하고 최대 한 건의 예약액을 더한다. 최악 예약 합계는 참고값이다. ⑦의 대표 잠금 직후 ⑧ 전에는 확정된 LLM 대표로 잔여 비용을 다시 계산한다. ⑪은 IONIQ 5 → EV6 → IONIQ 6 → GV60 → Accord → Camry 순으로 진행하고 차종이 끝날 때마다 저장한다.

## 중단 후 재개

- 커널이 끊기면 같은 Drive 경로, 같은 `RUN_ID`, 같은 설정으로 ①②를 실행한 뒤 마지막까지 완료한 셀을 따라 변수와 인증을 복원하고 진행 순서대로 셀을 누른다. 완료된 요청은 `calls.sqlite3`에서 불러오고 새로 청구하지 않는다. ⑧의 중단 사유는 `evaluation_progress.json`에 남는다.
- 장부에 응답이 없는 `reserved`가 남으면 DeepInfra에서 청구 여부부터 확인한다. 장부를 지우거나 다른 실행 ID로 같은 요청을 다시 시작하면 이전 지출이 자동으로 합산되지 않는다.
- ⑥에서 상한을 넘으면 `post_pilot_budget.json`, ⑪에서 넘으면 `stage2_preflight.json`의 비용을 확인한다. 실측 usage, 적용 단가와 환산 근거를 먼저 대조한다. 여전히 환율 환산 상한을 넘으면 이후 셀을 멈추고 전체 범위 예산 변경 여부를 결정한다. 생성 상한이나 실행 범위를 자동으로 낮추지 않는다.

- HTTP 402가 표시되면 충전 뒤 같은 RUN_ID로 재개한다. 이 응답은 별도 기록에 남고 모델 실패 지표에는 반영되지 않는다.
