# 이슈 21 · v1.1 고정 시험 결과 및 초기 배포 모델 F1

v1.1 학습 이미지 1,960장으로 추가 학습한 **F1 best**를 초기 배포 모델로 선정하였다. 공통 시험 조건에서 전체 mAP50–95는 B0의 18.69%에서 F1의 24.38%로 **5.69%p 상승**하였다. 동일한 가중치에 [배포 설정](../../../configs/detection-final.toml)을 적용한 결과는 24.39%였다. [시험 전 평가 조건 확정 기록](logs/issue-21-test/freeze.md)

## 시험 결과

AI Hub 597에서 구성한 프로젝트 내부 v1.1 test 520장·13장면을 사용하였다. 주간은 360장·9장면, 야간은 160장·4장면이다. 각 실행에서 같은 sample_id로 PNG·YOLO 정답·원시 예측을 연결했다. 아래 P/R용 TP·FP·FN은 4종 합계이며, mAP는 COCO 클래스 평균이다. CPU FP32·640, AP 점수 하한 0.001, 운영점 매칭 IoU 0.50을 적용했다.

|표 · 실행 ID|운영 conf / NMS IoU|TP / FP / FN|전체 mAP50|전체 mAP50–95|주간 mAP50–95|야간 mAP50–95|
|---|---:|---:|---:|---:|---:|---:|
|A · b0-common|0.25 / 0.70|1,312 / 949 / 755|31.12%|18.69%|20.50%|11.68%|
|A · f1-common|0.25 / 0.70|1,242 / 456 / 825|38.82%|24.38%|27.85%|18.36%|
|B · f1-deploy|0.15 / 0.60|1,365 / 660 / 702|39.11%|24.39%|27.79%|18.59%|

[클래스별 36행 CSV](logs/issue-21-test/metrics.csv)에는 전체·주간·야간별 이미지·장면 수, 클래스 GT·지원 장면, TP/FP/FN, P/R/AP50/AP50–95가 있다. 비율 열은 0~1이다. 정의되지 않은 값은 CSV에서 빈칸, JSON에서 null이다. 예를 들어 B0 야간 이륜차는 TP 0·FP 0으로 Precision이 N/A다. [실행 쌍별 변화량 24행 · 개수 및 %p](logs/issue-21-test/changes.csv)

![주간·야간의 클래스별 재현율. 각 클래스에 정답 박스와 지원 장면 수를 표시했다.](logs/issue-21-test/recall.png)

1. **B0 → F1 추가 학습.** 공통 운영점의 FP는 493개 줄었고 TP도 70개 줄었다. 주간 차량 TP는 1,051→893/1,191, 보행자는 36→35/125로 감소했다. 야간 TP는 차량 167→199/308, 보행자 26→20/79, 이륜차 0→0/8, 자전거 0→27/116이었다.
2. **동일 F1의 배포 설정.** NMS 0.60으로 다시 추론하고 conf 0.15로 운영점을 집계하였다. 공통 F1 대비 TP +123개, FP +204개, mAP50–95 +0.02%p였다. 야간 TP는 차량 218/308, 보행자 26/79, 이륜차 0/8, 자전거 31/116이었다. 주간 보행자는 TP 4개를 더 얻으면서 FP가 98→159개로 늘었다.
3. **F1 → F2 야간 학습 보강.** 고정 **val**에서 전체 공통 mAP50–95가 28.94%→26.90%, 야간 운영점 macro Recall이 31.92%→27.08%로 하락해 기각했다. 별도 독립 야간 검증은 0장, F2 test는 미실행이다. PR #31의 다중 패스 설정은 후속 val 실험이다. [F2 채택 규칙과 검증](night-selection.md) · [PR #31](https://github.com/RoadEye-Team/roadeye/pull/31)

야간 이륜차 정답 8개는 한 장면에 몰려 있다. F1 배포 설정은 이 8개를 모두 놓쳤고 야간 이륜차 FP가 10개였다. [미탐 사례](logs/issue-21-test/misses.csv)는 각 조명·클래스의 첫 미매칭 정답을 sample_id, COCO ID와 원본 픽셀 xywh로 연결한다. 전체 test는 사고 영상에서 선별했고 객체 없는 음성 전용 이미지는 없다. 실제 도로의 오경보율, 거리·날씨·가림별 성능은 미평가다. 선택 근거와 무라벨 영상 관찰은 각각 [val 검증](issue-19.md)과 [개발 영상 사례](issue-20.md)에 있다.

## 설치 및 단일 이미지 추론

저장소 루트에서 Python 3.11 이상으로 가상환경을 만들고 설치한다. B0는 README의 공식 배포 파일, F1은 팀 Drive의 `RoadEye-issue18-results/f1-20261204T150600600080Z/f271f05170cf/final.zip` 안의 `train/weights/best.pt`다. 각각 `weights/yolo11n.pt`, `weights/f1-best.pt`에 둔다. [B0 다운로드](../../../README.md#객체-탐지-개발-환경) · [F1 ZIP·best/last 해시와 복구](issue-18.md)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
shasum -a 256 -c docs/object-detection/handoffs/logs/night-selection/submission.sha256
# DATASET은 인수된 road_objects_v1_1의 경로
sample=aihub597__bb_3_160511_pedestrian_118_008__070
python -m roadeye.detection.example --config configs/detection-final.toml \
  --image "$DATASET/images/val/$sample.png"
```

Mac의 새 체크아웃·가상환경에서 위 val PNG 한 장으로 배포 F1을 호출했다. 차량 5개·보행자 1개의 클래스·점수·좌표가 [기존 한 장 출력의 original](logs/issue-20-mac/F1-image.json)과 모두 일치했다. 설정을 생략하면 기본 모델 B0를 읽는다.

```python
from pathlib import Path
from roadeye.detection.config import load_config
from roadeye.detection.detector import ObjectDetector

detector = ObjectDetector(load_config(Path("configs/detection-final.toml")))
# frame_bgr는 호출자가 읽은 원본 uint8 BGR (H, W, 3) 배열
objects = detector.detect(frame_bgr)
```

반환값은 `class_id, class_name, confidence, bbox_xyxy` 객체 목록이다. ID 0~3은 vehicle, pedestrian, motorcycle, bicycle 순이며 좌표는 원본 픽셀이다. 정상 0건은 `[]`, 입력·추론 오류는 예외다. 호출자가 원본 영상 ID, 0부터 시작하는 frame_index와 영상 상대 timestamp_ms를 붙인다. [탐지기 소스](../../../src/roadeye/detection/detector.py) · [좌표와 시각 계약](../contract.md)

## 학습·평가 재현과 전달 상태

- **학습** — Colab Tesla T4에서 공식 B0로 시작해 27 epoch를 완료했고 epoch 17의 best를 선택했다. last와 구별해 전달한다. [Colab 설치·학습 명령과 가중치 취득](issue-18.md) · [학습 로그·곡선·실제 설정](logs/issue-18-f1-20261204T150600600080Z)
- **배포 설정의 추론 지연 시간** — 기존 Mac M4 Pro CPU, 개발 MP4 4편의 고정 48프레임, 5회 예열 뒤 F1 탐지 호출 평균 16.63 ms, p95 17.22 ms였다. 모델별 600프레임 영상 연결·빈 결과·오류 처리·교체 증빙은 [Mac 인수인계](issue-20.md)에 있다. 팀 앱의 처리율과 경로 안팎 판정은 공동 실행 후 확인한다.
- **데이터와 환경** — 팀 인수본 `aihub597-road-objects-v1.1`의 데이터 루트와 해당 루트에서 만든 `intake.json`을 각각 `DATASET`, `INTAKE`에 지정한다. 새 경로에서는 인수 명령으로 해당 경로의 보고서를 생성한다. [데이터 취득·인수·Colab 아카이브](issue-16.md) · [AI Hub 597](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=597) · [Ultralytics 패키지 라이선스](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
- **시험 재현** — 아래 명령은 빈 출력 경로에서 실행한다. 원시 JSONL·COCO 예측, 정답, sample_id 표, PR 곡선과 오류 예시는 실행 ID별 폴더에 생긴다. 동일 결과를 보유하면 해시 대조 후 재사용한다. 한 장 설치 검증과 시험은 Python 3.13.7, Torch 2.15.0, Ultralytics 8.4.226, pycocotools 2.0.11에서 실행하였다. [B0 명령·버전](logs/issue-21-test/b0-common/run.json) · [공통 F1](logs/issue-21-test/f1-common/run.json) · [배포 F1](logs/issue-21-test/f1-deploy/run.json)

```bash
set -eu
: "${DATASET:?v1.1 데이터 경로}" "${INTAKE:?해당 경로의 인수 JSON}"
out=runs/issue-21
for pair in b0-common:detection f1-common:detection-f1-common f1-deploy:detection-final; do
  python -m roadeye.detection.evaluate --dataset "$DATASET" --intake "$INTAKE" \
    --split test --config "configs/${pair#*:}.toml" --ap-conf 0.001 --figures \
    --output "$out/${pair%%:*}"
done
```

인수인계용 원시 예측과 실제 실행 로그는 평가 담당자의 로컬 전달본 `RoadEye_issue21_test_evidence.zip`에 보관했다. ZIP의 SHA-256은 `f7a5dee4a203d4cb0345cf83c0f2832826ab4a9a25437455022714293b5bc5d5`다. ZIP을 푼 루트에서 아래 명령으로 [출력 해시 21개](logs/issue-21-test/outputs.sha256)를 검사한다.

```bash
(cd runs/issue-21 && shasum -a 256 -c ../../docs/object-detection/handoffs/logs/issue-21-test/outputs.sha256)
```

다른 설치 경로·커밋에서 재현하면 명령·환경을 포함한 run.json의 해시는 달라질 수 있다. 이번 세 실행에서 원시 예측 520행씩을 COCO로 변환하고 인수 PNG·TXT에서 복원한 정답과 다시 평가해 각 metrics.json 전체가 일치했다. [B0 지표](logs/issue-21-test/b0-common/metrics.json) · [공통 F1 지표](logs/issue-21-test/f1-common/metrics.json) · [배포 F1 지표](logs/issue-21-test/f1-deploy/metrics.json)

**검증 범위** — 탐지 모듈의 개발과 시험을 완료하고 실행 ID별 결과표와 인수인계 자료를 준비하였다. 당시 팀원 계정에서의 자료 수령과 통합 프로그램 실행은 확인 범위에 포함되지 않았다. 후속 통합 검증의 기준은 두 모듈에 동일한 원본 프레임을 입력하여 결과를 대조하는 것이었다.
