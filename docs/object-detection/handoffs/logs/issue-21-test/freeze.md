# v1.1 고정 시험 전 모델 및 평가 조건 확정 기록

2026년 12월 6일 03:42(KST)에 [PR #30](https://github.com/RoadEye-Team/roadeye/pull/30)에서 제출 모델을 확정하였다. 같은 날 13:35(KST)에 원격 `dev` 커밋 `b86685ea7f65e00194eed8d9e4c2862ab973609b`의 설정·가중치·탐지기·평가기 파일 8개의 SHA-256을 [제출 목록](../night-selection/submission.sha256)과 대조하였다. F2는 시험 대상에서 제외하였다. [PR #31](https://github.com/RoadEye-Team/roadeye/pull/31)은 후속 검증 실험에 해당한다.

|실행 ID|가중치|configs/ 아래 TOML|입력 / 장치|운영 conf / NMS IoU|
|---|---|---|---|---|
|b0-common|공식 yolo11n.pt|detection.toml|640 / CPU FP32|0.25 / 0.70|
|f1-common|f1-best.pt|detection-f1-common.toml|640 / CPU FP32|0.25 / 0.70|
|f1-deploy|f1-best.pt|detection-final.toml|640 / CPU FP32|0.15 / 0.60|

세 실행 모두 v1.1 test 520장·13장면, pycocotools 2.0.11, AP score 하한 0.001, 운영점 정답 매칭 IoU 0.50을 쓴다. manifest SHA-256은 `6763cea94e2e0428131268292c0f08692953f28eebc4f52da5be022babbdf502`, 이 Mac의 인수 JSON은 `dcad4df39933587f7afeb06419b4a63c5b1df5b3f1f586dfd4e4865a84e5993d`다. 인수 기록의 클래스 순서별 GT는 1499/204/168/196, 지원 장면은 13/10/5/4다.

프로젝트 작업 폴더와 보고서에 보관된 공통 평가기의 기존 원시 예측은 검증 자료(val)에서 산출한 결과였다. 시험 자료(test)에 대해서는 세 설정 각각의 NMS 기준에 따라 예측을 새로 생성하기로 하였다. 기존 검증·학습·Mac 측정 결과를 인용할 때에는 당시의 데이터 분할과 설정을 명시한다.
