# v1.1 시험 개봉 기록

제출 결정은 2026-12-06 03:42 KST [PR #30](https://github.com/RoadEye-Team/roadeye/pull/30)에서 동결했다. 2026-12-06 13:35 KST 시험 준비 때 원격 dev `b86685ea7f65e00194eed8d9e4c2862ab973609b`의 설정·가중치·탐지기·평가기 8개 SHA-256을 [제출 목록](../night-selection/submission.sha256)과 대조했다. 훈련 후보 F2는 기각됐다. [PR #31](https://github.com/RoadEye-Team/roadeye/pull/31)은 후속 검증 실험이다.

|실행 ID|가중치|configs/ 아래 TOML|입력 / 장치|운영 conf / NMS IoU|
|---|---|---|---|---|
|b0-common|공식 yolo11n.pt|detection.toml|640 / CPU FP32|0.25 / 0.70|
|f1-common|f1-best.pt|detection-f1-common.toml|640 / CPU FP32|0.25 / 0.70|
|f1-deploy|f1-best.pt|detection-final.toml|640 / CPU FP32|0.15 / 0.60|

세 실행 모두 v1.1 test 520장·13장면, pycocotools 2.0.11, AP score 하한 0.001, 운영점 정답 매칭 IoU 0.50을 쓴다. manifest SHA-256은 `6763cea94e2e0428131268292c0f08692953f28eebc4f52da5be022babbdf502`, 이 Mac의 인수 JSON은 `dcad4df39933587f7afeb06419b4a63c5b1df5b3f1f586dfd4e4865a84e5993d`다. 인수 기록의 클래스 순서별 GT는 1499/204/168/196, 지원 장면은 13/10/5/4다.

프로젝트 작업 폴더와 보고서용 결과에서 확인한 공통 평가기의 원시 예측은 val에 대응했다. 시험 세 실행에는 각 설정의 NMS를 적용해 새 예측을 생성한다. 이전 val·학습·Mac 실행은 원래 분할과 설정으로 인용한다.
