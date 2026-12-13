# RoadEye 차선 인식과 차로 변경

전방 영상에서 차선을 검출하고 자차로를 추정합니다. 영상의 좌우 경계를 이어서 차로 변경 방향과 확정 시각을 기록하며, 통합 앱에는 객체의 경로 진입을 판정할 영역을 전달합니다.

| 찾는 내용 | 문서 |
| --- | --- |
| V3 실험 결과와 그림 | [차로 인식·변경 감지 결과보고서](field-report/README.md) |
| 데이터 구성, 슬롯 보정, 학습 조건 | [학습과 가중치 이력](field-report/training.md) |
| 21편 평가를 재현하고 표를 검산 | [평가 및 검산 절차](field-report/checks/README.md) |
| 가중치 설치, 영상 확인, JSONL 해석 | [차로 모듈 사용법](../../src/roadeye/lane/README.md) |
| 원본 주석과 슬롯 변환 검토 | [8장 파일럿](label-pilot.md) · [V1–V2 슬롯 비교](label-slot-review.md) |
| 학습 실행 | [로컬 V3](local-training.md) · [데이터 변환과 Colab](colab-training.md) · [Kaggle V2 노트북](../../notebooks/lane/train-kaggle.ipynb) |
