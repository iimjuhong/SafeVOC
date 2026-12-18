# SafeVOC 렌더링 확인용 모의 데이터

모의 지표, 신고 문장과 ODI, 월별 신호입니다. 실제 실험과 분리하여 화면 전환, 영값, 결측, 인용 불일치 및 원문 표시를 확인하는 데 사용합니다. 기술 데이터와 공식 사건은 본문과 같은 원천을 공유합니다.

프로젝트 루트에서 임시 파일을 생성합니다.

```sh
safevoc_mock_dir=$(mktemp -d)
python3 code/embed_page_data.py \
  --results code/page_fixtures/results.json \
  --predictions code/page_fixtures/predictions.json \
  --signals code/page_fixtures/signals.json \
  --output "$safevoc_mock_dir/index.html"
open "$safevoc_mock_dir/index.html"
```

모의 화면은 상단에 ‘모의 데이터 · 렌더링 확인용’을 표시합니다. 스크립트는 모의 표시가 있는 입력의 출력을 작업 원본과 배포 폴더 바깥으로 제한합니다.
