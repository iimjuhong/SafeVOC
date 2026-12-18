# SafeVOC

SafeVOC는 NHTSA 차량 신고에서 안전 위험도를 분류하고 반복되는 증상의 월별 검토 신호를 만드는 연구용 실험입니다.

## 1단계 결과

검증 31건으로 잠근 대표를 굵게 표시했습니다. 표는 저장된 [results.json](code/runs/paid-20261217/results.json)의 macro-F1이며 합산은 보조 결과입니다.

| 방법 | 모델 | 조건 | test_main (73) | test_ext (78) | 합산 (151) |
| --- | --- | --- | ---: | ---: | ---: |
| M01 | TF-IDF + Logistic Regression | supervised | 0.519 | 0.524 | 0.527 |
| M02 **대표** | TF-IDF + Linear SVM | supervised | 0.461 | 0.437 | 0.453 |
| M03 | BERT-base-uncased | fine_tuning | 0.397 | 0.410 | 0.414 |
| M04 | Kimi-K2.6 | zero_shot | 0.785 | 0.878 | 0.843 |
| M05 | Kimi-K2.6 | few_shot_8 | 0.835 | 0.856 | 0.849 |
| M06 **대표** | Kimi-K2.6 | few_shot_8_plus_rag_3 | 0.831 | 0.884 | 0.864 |
| M07 | DeepSeek-V4.1-Flash-1017 | zero_shot | 0.790 | 0.873 | 0.836 |
| M08 | DeepSeek-V4.1-Flash-1017 | few_shot_8 | 0.805 | 0.866 | 0.839 |
| M09 | DeepSeek-V4.1-Flash-1017 | few_shot_8_plus_rag_3 | 0.882 | 0.873 | 0.878 |
| M10 | Qwen3.8-27B | zero_shot | 0.843 | 0.885 | 0.870 |
| M11 | Qwen3.8-27B | few_shot_8 | 0.842 | 0.862 | 0.856 |
| M12 | Qwen3.8-27B | few_shot_8_plus_rag_3 | 0.822 | 0.870 | 0.856 |
| M13 | gemma-4-31B-it | zero_shot | 0.000 | 0.000 | 0.000 |
| M14 | gemma-4-31B-it | few_shot_8 | 0.062 | 0.057 | 0.057 |
| M15 | gemma-4-31B-it | few_shot_8_plus_rag_3 | 0.000 | 0.000 | 0.000 |

[운영점 분석](code/runs/paid-20261217/operating_points.json)은 검토율과 긴급 등급 재현율을 다룹니다. [Gemma 코드 블록 제거](code/runs/paid-20261217/posthoc_gemma_fence_strip.json)는 평가 결과를 열람하기 전 결정한 별도 사후 민감도 분석입니다.

## 2단계 회고 분석

두 대표가 1,459건을 판정했습니다. 양쪽 모두 유효한 1,402건의 이차 가중 κ는 0.377입니다. 월별 공통 관측 종료일은 2026-11-30입니다. 분류표는 판정 저장 후 첫 월별 집계 전에 고정했고, 30건 수동 점검은 미실시입니다. 소수 공식 사례와의 대조는 현재 고정 모델의 회고 결과입니다. [월별 신호](code/runs/paid-20261217/signals.json) · [근거 브리프](code/runs/paid-20261217/stage2_briefs.md)

DeepInfra 제공사 확인 사용료는 USD 4.39입니다. 호출별 청구액과 카드 결제 원화는 미확인입니다. [청구 대조](code/runs/paid-20261217/billing_reconciliation.json) · [검증 기록](code/runs/paid-20261217/verification_postprocess.json)

## 실행

저장된 평가 지표·신뢰구간과 검증 대표를 로컬에서 다시 계산합니다. API 키가 필요하지 않습니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/verify_public_results.py --run-dir code/runs/paid-20261217
```

VS Code에서 [실험 노트북](code/SafeVOC_Experiment.ipynb)을 열고 Google Colab 커널을 연결합니다. ①의 프로젝트 경로를 Drive 위치에 맞춘 뒤 ①, ②, ⑤를 실행하면 토큰·비용 계획을 보고 호출 직전에 정지합니다. 공개 노트북의 기본값은 `PAID_ENABLED=False`입니다. 전체 세션 재개와 원응답 검증에는 별도로 보관한 원시 로그 및 체크포인트가 필요합니다. 테스트 전체에 필요한 추가 의존성은 [requirements-colab.txt](code/requirements-colab.txt)에 있습니다.

## 데이터 출처 및 AI 사용 고지

미국 도로교통안전국(NHTSA)의 [공개 신고 API](https://api.nhtsa.gov/complaints/complaintsByVehicle)와 [공식 사건 카탈로그](research/20261203/stage2_sources/SafeVOC_Official_Event_Catalog_r1.json)를 사용했습니다. 확장 평가 라벨은 Claude 초안을 사람이 원문과 대조해 승인했습니다. E-GMP는 분석용 CSV와 수집 매니페스트를 제공하며, 차량식별번호가 포함된 원본 API 응답은 제외했습니다. 원천 ZIP은 실행에 필요한 공개 CSV 한 개를 같은 바이트로 다시 묶었습니다.

생성형 AI를 실험 코드 작성·검토, 라벨 초안 보조 및 LLM 분류 비교에 사용했습니다. 분류 기준, 최종 라벨 승인, 공개 판단은 연구자가 담당했습니다. [결정 이력](code/DECISIONS.md) · [분석계획 부록](code/analysis_plan_v1_3_addendum.md)

프로젝트 페이지와 공개용 보고서는 [docs/](docs/)에 추가할 수 있습니다.
