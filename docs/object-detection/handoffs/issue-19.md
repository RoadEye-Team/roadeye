# 이슈 19 · 초기 배포 모델 선정과 검증 오류 분석

초기 배포 모델로 공식 YOLO11n을 추가 학습한 **F1 best**를 선정하였다. 검증 환경은 Mac CPU FP32이며 입력 크기는 640, 신뢰도 임계값은 **0.15**, NMS IoU는 **0.60**으로 설정하였다. 프로젝트 클래스 ID는 차량 0, 보행자 1, 이륜차 2, 자전거 3이다. 가중치 해시와 모델 종류, 클래스 이름, 운영점은 [배포 설정](../../../configs/detection-final.toml)에 기록하였다.

## 공통 평가 조건에서의 B0와 F1 성능 비교

v1.1 val 520장·13장면·2,011박스에서 두 모델을 다시 실행하였다. 이미지 ID와 정답 COCO 파일은 바이트 단위로 일치했다. B0는 공식 COCO 가중치에 프로젝트 매핑과 차량 병합 NMS를 적용했고 F1은 프로젝트 ID를 직접 사용하였다. 공통 NMS는 0.70, P/R의 confidence는 0.25, 정답 매칭 IoU는 0.50이다. AP는 score 0.001부터 #17의 COCOeval로 측정하였다. 전체 mAP50은 26.47% → 48.19%, **mAP50–95는 16.10% → 28.94% (+12.83%p)**였다. B0의 전체·조명별 지표는 #17의 원본과 일치했다. [사전 선택 규칙](issue-19-selection.md) · [B0 실행](logs/issue-19-val/b0-run.json) · [F1 실행](logs/issue-19-val/f1-run.json)

| 클래스 | 정답 / 장면 | Precision B0 → F1 (%) | Recall B0 → F1 (%) | AP50 B0 → F1 (%) | AP50–95 B0 → F1 (%) | AP50–95 차이 (%p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 차량 | 1,372 / 13 | 56.47 → 81.19 | 76.97 → 75.51 | 75.05 → 82.08 | 53.14 → 55.15 | +2.01 |
| 보행자 | 310 / 9 | 26.50 → 29.70 | 31.29 → 15.81 | 20.12 → 13.93 | 7.98 → 5.39 | −2.59 |
| 이륜차 | 160 / 4 | 9.62 → 71.60 | 3.12 → 36.25 | 3.96 → 48.38 | 1.54 → 24.84 | +23.30 |
| 자전거 | 169 / 5 | 56.52 → 85.56 | 7.69 → 45.56 | 6.73 → 48.38 | 1.75 → 30.37 | +28.62 |

이륜차와 자전거의 성능 개선 폭이 가장 컸다. 반면 공통 운영점에서 보행자 정탐은 B0 97개에서 F1 49개로 감소하였다. 특히 주간 사선 교차로 장면의 보행자 정답 79개 중 B0는 33개, F1은 14개를 탐지하였다. 사전에 정한 네 클래스의 mAP50–95와 Mac 지연 시간 측정 결과를 근거로 F1을 선정하고, 보행자 성능 개선을 후속 과제로 정하였다. 이 비교에는 F2를 포함하지 않았다. [전체·주야간 지표와 변화량](logs/issue-19-val/comparison.csv) · [장면별 TP·FP·FN](logs/issue-19-val/scenes.csv)

| 조명 | 이미지 / 장면 | mAP50–95 B0 → F1 (%) | 차이 (%p) |
| --- | ---: | ---: | ---: |
| 주간 | 360 / 9 | 18.93 → 30.72 | +11.79 |
| 야간 | 160 / 4 | 5.73 → 20.92 | +15.19 |

야간 이륜차 정답 40개는 모두 한 장면에 있으며 두 후보 모두 공통 운영점에서 0개를 찾았다. 최종 운영점에서도 0개였다. 이륜차와 자전거는 각각 4개·5개 장면의 연속 프레임에 의존한다. 배경만 있는 음성 이미지가 없어 일반 주행의 시간당 오경보율을 추정할 수 없다.

## 운영점 선정과 Mac 환경의 추론 지연 시간

채택 모델에서 NMS 3개와 confidence 7개를 조합했다. 보행자 재현율을 공통 운영점의 15.81% 이상으로 유지하면서 클래스별 F1 점수의 평균이 가장 높은 조합은 **0.60 / 0.15**였다. 같은 NMS에서 confidence를 0.20으로 높이면 FP가 553개에서 431개로 줄지만, 보행자 재현율은 21.61%에서 17.74%로 떨어진다. 0.15와 0.20의 평균 F1 점수 차이는 0.04%p 미만이다. [전체 후보와 선택값](logs/issue-19-val/thresholds.csv) · [임계값별 클래스 결과](logs/issue-19-val/threshold-classes.csv)

| F1 조건 | TP / FP / FN | 전체 Precision / Recall (%) | 보행자 재현율 (%) | 4종 평균 F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| 공통 NMS 0.70, conf 0.25 | 1,220 / 392 / 791 | 75.68 / 60.67 | 15.81 | 51.62 |
| 확정 NMS 0.60, conf 0.15 | 1,280 / 553 / 731 | 69.83 / 63.65 | 21.61 | 51.95 |

최종 NMS에서 낮은 점수 하한으로 계산한 mAP50–95는 28.89%다. 최종 설정의 직접 호출과 낮은 점수 하한 출력을 0.15로 거른 결과는 520장 모두 박스·클래스·점수까지 일치했다. 실제 검증 표본에서 입력 불변, 클래스 이름과 ID, 좌표 범위, CPU·FP32를 확인하였다. [최종 지표](logs/issue-19-val/final-metrics.csv) · [운영점 직접 실행](logs/issue-19-val/final-direct-run.json) · [샘플과 대조 결과](logs/issue-19-val/contract-check.json)

| Apple M4 Pro CPU · 공통 NMS 0.70, conf 0.25 | 프레임 | 평균 (ms) | 중앙값 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| B0 | 48 | 16.91 | 16.87 | 17.67 |
| F1 | 48 | 16.54 | 16.41 | 17.50 |

네 개발 영상에서 같은 12개 프레임씩 사용하였다. 모델별로 한 번 로드하고 5회 준비한 뒤 매 프레임 호출 순서를 교대했다. CPU 동기 호출 전체를 측정했으며 디코딩, 화면 표시, 저장 시간은 제외했다. 두 후보 모두 CPU를 명시했고 장치 전환은 없었다. 48프레임의 단회 비교에서 얻은 차이다. [프레임별 지연·예측·환경](logs/issue-19-val/mac.json)

## 오류 사례

공통 운영점에서 같은 PNG 위에 정답, B0, F1을 그렸다. 아래 순번은 원본 데이터 JSON의 `sequence_frame_number`다. 각 행의 `sample_id`는 `aihub597__<source_video_id>__<세 자리 순번>`이며, [사례 JSON](logs/issue-19-val/cases.json)에 전체 식별자·장면·원본 픽셀 좌표·점수가 있다. 아래 원인 설명은 해당 프레임에서 세운 가설이다.

| source_video_id · JSON 순번 | 관찰 | 원인 가설과 검토 후보 |
| --- | --- | --- |
| bb_3_160511_pedestrian_118_008 · 070 | 횡단보도 오른쪽 흰 차 옆 보행자(GT 1532)는 B0가 0.62로 검출했고 F1은 놓쳤다. 가운데 보행자는 두 모델 모두 매칭에 실패했다. | 차체와 겹친 보행자의 윤곽과 박스 범위를 train의 유사 가림 사례와 비교한다. |
| bb_1_190614_bike_116_258 · 112 | 야간 횡단보도의 자전거·탑승자 정답 한 개에 B0가 이륜차 0.63, 자전거 0.41을 겹쳐 냈다. 클래스 무시 매칭은 앞의 이륜차를 선택했다. F1은 자전거 0.84로 매칭됐다. | B0는 바퀴·차체에 좁게 반응했다. 차량 종류 혼동과 서로 다른 클래스의 중복을 따로 검토한다. |
| bb_1_210701_two-wheeled-vehicle_247_22003 · 088 | B0가 영상 아래 촬영 차량의 보닛을 vehicle 0.83으로 잡아 평가상 FP가 됐다. F1에서는 이 박스가 사라졌다. 정차 차량이 겹친 오른쪽의 GT 980은 두 모델 모두 놓쳤다. | 촬영 차량의 포함 기준과 먼 차량의 가림을 데이터 구축 담당자가 원본에서 확인할 사례다. |
| bb_3_170907_bike_123_211 · 081 | 야간 교차로에서 버스와 우측 차량을 B0는 찾고 F1은 놓쳤다. 버스 옆 자전거(약 65×32px)와 보행자(약 66×36px)는 둘 다 놓쳤다. | 조명 번짐·작은 투영 크기가 함께 보인다. 비슷한 크기의 주야간 train 사례를 대조한다. |
| bb_1_210604_bike_156_038 · 106 | 탑승자를 포함한 자전거 GT 한 개에 B0가 pedestrian 0.88을 냈다. F1은 자전거 박스 두 개를 냈고 그중 0.26 박스가 정답과 매칭됐다. | 탑승자와 자전거가 가까이에서 겹친 장면이다. 별도 보행자 정답 추가나 겹친 사람 일괄 제거 없이 포함 범위를 검토한다. |
| bb_3_150306_bike_149_223 · 040 | 오른쪽 버스는 두 모델 모두 TP다. 하단 y는 정답 678.0px, B0 653.7px, F1 804.2px다. F1의 하단 중심점은 126.2px 아래로 이동했다. | 화면 가장자리에 걸친 큰 차체에서 도로까지 박스가 확장됐다. 통합 담당자가 같은 원본 좌표에서 경계 근접 사례를 점검할 수 있다. 이 프레임에는 경로 정답이 없다. |

검증 전체에서 클래스 구분 없이 위치를 대응시킨 결과, 정답 자전거를 이륜차로 매칭한 수는 23 → 4건이었다. 정답 이륜차를 pedestrian으로 매칭한 수는 17 → 34건이었다. 이 혼동행렬은 클래스별 TP를 산정하는 매칭과 용도가 다르다. 보닛·탑승자 사례는 라벨 정책 검토 후보로 남긴다. 정정이 승인되면 새 버전과 변경 ID를 기록하고 영향을 받는 B0/F1 평가와 모델·운영점 선택을 다시 수행한다. 현재 결과는 v1.1에 고정한다. [B0 혼동행렬](logs/issue-19-val/b0-confusion.csv) · [F1 혼동행렬](logs/issue-19-val/f1-confusion.csv)

![같은 검증 이미지의 원본 좌표에 그린 보행자, 야간 자전거, 버스 사례. 왼쪽부터 정답, B0, F1이며 점은 박스 하단 중심이다.](logs/issue-19-val/box-comparison.png)

개발 MP4도 네 영상의 실제 74번 프레임(OpenCV 순차 디코딩, CAP_PROP_POS_MSEC 4933.33ms)에서 비교하였다. `bb_1_170402_pedestrian_112_329.mp4`에서는 B0의 차량 박스가 노면 표시 위에 놓였고 F1은 전방 보행자에 박스를 냈다. `bb_1_180414_pedestrian_117_200.mp4`의 야간 교차로에서 보행자 출력은 B0 0개, F1 2개였다. `bb_1_170503_bike_144_094.mp4`에서 오른쪽 탑승자를 B0는 pedestrian, F1은 bicycle로 반환했다. `bb_1_181226_two-wheeled-vehicle_245_21964.mp4` 왼쪽의 이륜차·탑승자에 B0는 두 클래스를 겹쳐 냈고 F1은 이륜차 박스 하나로 묶었다. 이 네 영상은 train 장면이며 프레임별 GT가 없다. PNG 정답을 연결하거나 FP/FN으로 집계하지 않았다.

## 재현 절차와 후속 평가 조건

고정 v1.1 manifest와 인수 보고서를 대조하고 검증 이미지 520장과 각 YOLO 라벨의 해시를 확인하였다. 이 자료에서 평가기의 `image_map`과 `annotation`으로 COCO 정답 2,011개를 다시 만들었다. 이미지·클래스·정답을 모두 담은 `ground_truth.coco.json`의 SHA-256을 [평가기의 `VAL_GROUND_TRUTH_SHA256`](../../../src/roadeye/detection/evaluate.py)에 고정했다. 아래 명령으로 재생성한 파일도 줄바꿈을 LF로 통일하면 같은 해시가 나온다.

같은 Mac에서 두 가중치로 네 설정을 다시 추론해 원시 예측이 최초 기록과 바이트 단위로 일치하는지 확인하였다. `compare.py`는 각 실행의 정답과 원시 예측을 검증한다. 예측은 `run.json`의 해시와 대조한 뒤 줄바꿈을 LF로 통일해 [설정별 고정 해시](../../../src/roadeye/detection/selection_evidence.py)와 다시 대조한다. 이미지 ID·표본 ID·처리 상태·건수도 검사한다. 검증을 통과한 바이트에서 지표와 운영점을 계산한다. 한 곳이라도 다르면 결과를 저장하지 않는다.

비교에서 동률을 판정할 때와 개발 영상 사례를 그릴 때는 저장소의 [최초 Mac 측정 기록](logs/issue-19-val/mac.json)을 읽고 해시를 확인한다. 아래 명령의 `$OUT/mac.json`은 현재 기기의 지연을 별도로 측정한 결과다. `compare.py`와 `draw_cases.py`는 #19 결과 재현용이다. 다른 환경에서 수치 차이로 예측 해시가 달라지면 각 실행의 `metrics.csv`를 별도 실험으로 확인한다.

1. [설치와 B0 가중치](../../../README.md#객체-탐지-개발-환경), [데이터 인수](issue-16.md#mac에서-재현하기)를 따른다. `ROADEYE_DATASET`은 v1.1 데이터 루트, `ROADEYE_INTAKE`는 그 루트로 생성한 인수 보고서, `VIDEO_MANIFEST`는 개발 영상 배포본의 `video_manifest.csv`로 지정한다.
2. F1은 팀 Drive의 `RoadEye-issue18-results/f1-20261204T150600600080Z/f271f05170cf/final.zip` 안의 `train/weights/best.pt`를 `weights/f1-best.pt`로 복사한다. 해시는 배포 설정과 로더가 확인한다. 이 작업에서 실물 사본으로 검증했으며 다른 계정의 Drive 수령 여부는 미확인이다. [고정 학습 기록과 가중치 취득 경로](https://github.com/RoadEye-Team/roadeye/blob/2e74d515adbb26b5b8ba647b8741a8e81e44ca2f/docs/object-detection/handoffs/issue-18.md)
3. 저장소 루트에서 아래 명령을 실행한다. `OUT`은 새 결과 폴더다. 평가기는 val PNG·TXT만 읽는다. 순번·원본 이미지·영상이 포함된 그림은 팀 데이터가 있는 로컬에서 재생성한다.

```bash
OUT=runs/issue-19
mkdir -p "$OUT"
evaluate_val() {
  python -m roadeye.detection.evaluate --dataset "$ROADEYE_DATASET" \
    --intake "$ROADEYE_INTAKE" --split val --config "$1" --output "$OUT/$2" --ap-conf "${3:-0.001}"
}
evaluate_val configs/detection.toml b0
evaluate_val configs/detection-f1-common.toml f1
python -m roadeye.detection.benchmark --b0 configs/detection.toml \
  --f1 configs/detection-f1-common.toml --manifest "$VIDEO_MANIFEST" --output "$OUT/mac.json"

# 가중치 상대경로는 생성하는 설정 파일이 있는 폴더를 기준으로 맞춘다.
for nms in 60 80; do
  sed -e "s/nms_iou = 0.7/nms_iou = 0.$nms/" \
      -e "s|../weights/f1-best.pt|$PWD/weights/f1-best.pt|" \
      configs/detection-f1-common.toml > "$OUT/nms$nms.toml"
  evaluate_val "$OUT/nms$nms.toml" "f1-nms$nms"
done
python scripts/issue_19/compare.py "$OUT" "$OUT/tables"
python scripts/issue_19/draw_cases.py "$OUT" "$ROADEYE_DATASET" "$OUT/figures" --videos "$VIDEO_MANIFEST"
evaluate_val configs/detection-final.toml final
evaluate_val configs/detection-final.toml final-direct 0.15
python -m roadeye.detection.example --config configs/detection-final.toml \
  --image "$ROADEYE_DATASET/images/val/aihub597__bb_3_160511_pedestrian_118_008__070.png"
```

`final/metrics.csv`의 AP는 score 0.001부터 계산한다. `final-direct`는 배포 호출 검사용으로 운영점의 P/R과 예측 목록을 대조한다. 위 예제는 원본 1920×1080 표본에서 차량 5개와 보행자 1개를 반환한다. 모든 평가의 이미지 목록·정답·원시 예측·환경은 각 출력 폴더에 있다. [배포 실행 버전·해시](logs/issue-19-val/final-run.json) · [NMS 0.60 실행](logs/issue-19-val/f1-nms60-run.json) · [NMS 0.80 실행](logs/issue-19-val/f1-nms80-run.json)

- **#20**은 배포 TOML과 `ObjectDetector.detect(frame)`로 이미지·영상 교체를 확인한다. 위 지연 시간은 공통 운영점에서 탐지 함수만 잰 값이다. 확정 운영점의 속도와 영상 입출력을 포함하는 측정은 조건을 따로 표기한다.
- **#21**의 시험 후보는 B0와 F1 best다. 학습 효과 표에는 공통 NMS 0.70·conf 0.25를 두 후보에 그대로 적용한다. 배포 결과는 고정된 F1 NMS 0.60·conf 0.15로 별도 표기한다. 두 표의 AP 하한은 모두 0.001이다. 시험 수치로 다시 선택하지 않는다. 실제 시험 520장의 탐지 평가, 상대 팀 수령 및 공동 통합은 각 후속 작업에서 확인한다.
