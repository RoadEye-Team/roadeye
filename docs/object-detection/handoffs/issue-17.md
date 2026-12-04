# 이슈 17 · 기본 모델의 탐지 성능

공식 `yolo11n.pt`(B0)를 v1.1 검증분 520장, 13개 장면, 정답 박스 2,011개에서 평가했다. 네 클래스의 mAP50은 **0.2647**, mAP50–95는 **0.1610**이었다. 전체 이미지에서 예측을 저장했고 처리 오류는 0건이었다. [전체·주간·야간 결과 CSV](logs/issue-17-b0-val/metrics.csv) · [지표 JSON](logs/issue-17-b0-val/metrics.json) · [실행 환경·해시](logs/issue-17-b0-val/run.json)

| 클래스 | 정답 | 장면 | TP | FP | FN | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vehicle | 1,372 | 13 | 1,056 | 814 | 316 | 0.5647 | 0.7697 | 0.7505 | 0.5314 |
| pedestrian | 310 | 9 | 97 | 269 | 213 | 0.2650 | 0.3129 | 0.2012 | 0.0798 |
| motorcycle | 160 | 4 | 5 | 47 | 155 | 0.0962 | 0.0312 | 0.0396 | 0.0154 |
| bicycle | 169 | 5 | 13 | 10 | 156 | 0.5652 | 0.0769 | 0.0673 | 0.0175 |

주간 360장(9장면)의 mAP50–95는 0.1893, 야간 160장(4장면)은 0.0573이었다. 조명은 manifest의 `light_condition`을 따랐다. 야간 운영점에서 보행자 정답 43개와 이륜차 정답 40개를 모두 놓쳤다. 야간 이륜차 40개는 한 장면에서 나왔다. 장면별 연속 프레임이 포함돼 있으며 배경만 있는 음성 이미지는 없어, 일반 주행 오경보율은 별도 자료가 필요하다.

## 평가 재현

README의 개발 환경과 공식 가중치를 준비한다. 데이터는 인수한 `aihub597-road-objects-v1.1` 실물 PNG/TXT와 **같은 루트에서 발급된** 인수 보고서를 함께 쓴다. 새 컴퓨터에 복사했으면 이슈 16의 인수 명령으로 그 경로의 보고서를 생성한다. [설치·가중치 취득](../../../README.md#객체-탐지-개발-환경) · [데이터 취득·인수](issue-16.md#mac에서-재현하기)

```bash
export ROADEYE_DATASET=/path/to/road_objects_v1_1
export ROADEYE_INTAKE=/path/to/intake.json
python -m roadeye.detection.evaluate \
  --dataset "$ROADEYE_DATASET" --intake "$ROADEYE_INTAKE" \
  --config configs/detection.toml --split val --ap-conf 0.001 \
  --output runs/issue-17/b0-val
```

매 실행은 새 출력 폴더를 사용한다. `image_ids.csv`는 고정 manifest의 데이터 행 번호(1부터)를 `image_id`로 사용해 `sample_id`, 원본 영상, 장면, 조명, PNG/TXT를 연결한다. `predictions.jsonl`은 이미지마다 처리 상태와 원본 픽셀 xyxy 예측을 한 줄씩 저장한다. 빈 검출은 성공과 빈 목록으로 남긴다. 읽기·추론 오류는 해당 ID와 함께 기록하고 실행을 중단한다. `run.json`은 전체 집계가 끝날 때 생성한다.

`ground_truth.coco.json`과 `predictions.coco.json`은 표준 COCO bbox 입력이다. `metrics.json`과 `metrics.csv`에는 분모와 클래스별 결과가 있다. 원시 결과는 위 출력 폴더에 보관하며 같은 명령으로 재생성할 수 있다. 이번 실행의 AP 점수 하한에서 예측은 85,658개였고, 운영점에서는 2,311개였다. 원시 예측 520행의 ID와 저장한 COCO 파일로 재계산한 표준 `COCOeval.summarize()`의 두 mAP를 대조했다.

## 평가 조건

- Apple M4 Pro CPU, FP32, 입력 크기 640, 프레임당 최대 300개로 추론했다. `ObjectDetector.detect(frame, conf=0.001)`를 사용하며 모델 NMS IoU와 COCO 차량 병합 후 차량 NMS IoU는 0.7이다. 네 프로젝트 클래스 ID(0~3)를 평가 category ID로 그대로 쓴다. COCO person은 pedestrian, car·bus·truck은 vehicle로 매핑한다. 이륜차·자전거와 탑승자의 원본 정답 규칙을 보존한다. COCO person은 탑승자도 포함해 기존 pedestrian 라벨과 범위가 다를 수 있다. [설정](../../../configs/detection.toml) · [전체 클래스 대응](../contract.md#설정과-모델-검사)
- 원본 이미지 크기로 YOLO 정규화 중심 좌표를 복원한다. 정답·예측 모두 COCO에는 왼쪽·위쪽 픽셀과 폭·높이로 넘긴다. 면적은 유효 박스의 폭×높이이고 v1.1에는 별도 ignore/crowd 라벨이 없어 모든 정답을 일반 박스로 센다.
- AP는 pycocotools 2.0.11의 bbox 평가다. 전체 면적, IoU 0.50부터 0.95까지 0.05 간격, recall 101점, `maxDets=[1,10,100]`의 마지막 축(이미지·클래스당 상위 100개)을 쓴다. mAP는 해당 그룹에 정답이 있는 클래스의 산술평균이다. 정답이 있고 예측이 없으면 AP와 Recall은 0이다. 정답이 없으면 AP와 Recall은 JSON `null`(CSV 빈칸)이며 FP는 집계한다. [COCOeval 구현](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- 운영 P/R은 저장된 예측에서 신뢰도 **> 0.25**, IoU **≥ 0.50**을 적용한다. 같은 클래스에서 COCOeval의 점수순 1:1 매칭·ignore 결과로 TP/FP/FN을 센다. 추론 최대 300개까지 반영하며 AP 상한 100개를 적용하지 않는다. 운영 예측이 없으면 Precision은 `null`이다. 학습 로그의 최대 F1 운영점과 직접 비교할 때는 이 명령으로 모델을 다시 평가한다.

## 오류 사례와 진단 결과

**정밀도–재현율 곡선.** IoU 0.50에서 점수 기준을 바꿀 때 각 클래스가 도달하는 재현율과 COCO 보간 정밀도를 보여 준다.

![검증 이미지 520장의 클래스별 정밀도–재현율 곡선](logs/issue-17-b0-val/pr50.png)

**운영점 혼동행렬.** 행은 정답, 열은 예측이다. 클래스 구분 없이 위치를 매칭해 오분류를 센다. 자전거 정답 169개 중 23개가 이륜차 예측과 매칭됐다. 미검출 열은 짝을 찾지 못한 정답, 오탐 행은 짝을 찾지 못한 예측이다. 각 칸의 비율은 해당 행 합계 기준이다. [건수 CSV](logs/issue-17-b0-val/confusion.csv)

![운영 신뢰도 0.25에서 클래스별 오분류·미검출·오탐 건수와 행별 비율](logs/issue-17-b0-val/confusion.png)

오류 그림은 각 조명에서 FP 또는 FN이 있는 첫 manifest 이미지를 `error-*.jpg`에 저장한다. 빨강은 FP, 노랑은 FN이다. 주간 `aihub597__bb_1_200506_two-wheeled-vehicle_113_058__073`에서 차량 정답 3개를 검출하고 이륜차 1개를 놓쳤다. 야간 `aihub597__bb_1_190614_bike_116_258__095`에서는 차량 1개와 자전거 1개를 놓쳤고 차량 오탐 2개가 있었다.

## 후속 평가와 팀 전달

- **모델 학습·선택**. 이슈 18은 공식 B0와 인수된 train/val로 본학습을 시작할 수 있다. 이슈 19에서는 `configs/detection.toml`을 복사해 `model_kind="finetuned"`, 가중치 경로와 학습 시 기록한 SHA-256을 지정하고 `[mapping.coco_to_project]` 테이블을 제거한다. 프로젝트 names와 순서는 유지한다. 위 명령에서 `--config`와 `--output`만 바꿔 val을 비교한다. 이슈 16의 Colab 예비학습 체크포인트는 위 야간 표본 한 장에서 어댑터 연결을 확인했다.
- **최종 시험**. 이슈 21은 모델과 운영점을 검증분에서 고정한 뒤 B0와 선택 모델에 같은 평가 정의와 `--split test`를 적용하고 모델별 결과 폴더를 지정한다. 이슈 17에서 실행한 성능 평가는 검증분에 한정한다.
- **데이터 구축**. 탐지 담당자가 평가 라이브러리 연결과 성능 측정을 맡고, 데이터 담당자는 위 CSV와 조건을 팀 결과에 취합할 수 있다. 이미지 키는 `sample_id`다. PNG 순번과 MP4 프레임 간 시간 정렬은 미검증이다.
- **첫 영상 통합**. B0 호출에는 원본 BGR 한 장이 필요하다. 반환 클래스는 vehicle/pedestrian/motorcycle/bicycle, 박스와 경로는 같은 원본 픽셀 기준이다. 호출자가 파일명 `video_id`, 0 시작 `frame_index`, 영상 시작부터 경과한 `timestamp_ms`를 붙인다. 실제 통합 JSON, 시각 취득 방식과 상대 팀의 재현·수령은 공동 실행에서 확인한다. [탐지 호출과 실제 출력 예](issue-15.md) · [프레임 계약](../contract.md#통합-프레임-규격)
