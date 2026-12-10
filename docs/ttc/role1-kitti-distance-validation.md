# 1번 거리 모듈의 KITTI 검증 결과

2026-12-09 · RoadEye 2차 탐지와 카메라 광축 깊이 추정

KITTI `0011`에서 거리 응답과 추적 ID의 연결을 확인하고, 별도의 KITTI 최종 분할 1,917프레임에서 실제 탐지 박스를 사용한 거리 오차와 유효율을 평가했습니다.

## 거리 정의와 실행 조건

- `distance_m`은 정류된 좌측 컬러 카메라의 광학 중심을 기준으로 추정한 **전방 광축 방향 깊이(m)**입니다. KITTI의 기준 깊이는 대상 3D 박스 하단 중심의 전방 성분에 시퀀스별 `P2` 전방 보정을 반영한 값입니다.
- 예측 박스의 원본 픽셀 좌표 `bbox_xyxy`와 클래스 ID를 입력합니다. 박스 높이가 `h`일 때 `fy × H / h`로 계산합니다. `fy`는 해당 시퀀스의 수직 초점거리이고, `H`는 개발 분할에서 정한 클래스 대표 높이입니다. 차량 1.5012235m, 보행자 1.720672m, 자전거와 탑승자 1.7333005m를 적용했습니다.
- 범위를 벗어난 박스, 세로 경계 1px 이내의 박스, 대표 높이가 없는 클래스는 `distance_m: null`과 사유를 반환합니다. 응답의 프레임 키와 객체 토큰으로 원래 박스에 대응시킵니다.
- 탐지에는 평가 당시의 [`dev` 커밋 `7a09324`](https://github.com/RoadEye-Team/roadeye/commit/7a09324f80e16c404ed647c55c968d409605ed1d), `configs/detection-candidate-night-v2.json`, [RoadEye 2차 가중치 세트](https://github.com/RoadEye-Team/roadeye/blob/7a09324f80e16c404ed647c55c968d409605ed1d/docs/object-detection/handoffs/phase2.md)를 사용했습니다. 실행 환경은 macOS arm64, CPU, Python 3.14.3입니다. 설정과 가중치의 SHA-256은 인계본의 `independent_eval/provenance.json`에 있습니다.

## 앞차 추적과 거리 연결

`0011`의 원본 150~235번과 클립 0~85번이 대응합니다. 카메라 원본은 1242×375이며, MP4는 인코딩으로 맨 아래 1px가 추가된 1242×376입니다. 아래 결과는 원본 카메라 영역만 사용해 탐지한 CPU 실행입니다. `0011`의 수직 초점거리는 `fy=721.5377px`입니다.

| 항목 | 결과 |
| --- | --- |
| 대상 차량 | KITTI 객체 ID 0 → 팀 추적 ID 4 |
| 추적 연결 및 유효 거리 | 86/86프레임 |
| 기준 깊이 | 25.83m → 7.74m |
| 정답 2D 박스 입력 거리 MAE | 2.44m |
| 2차 탐지 박스 입력 거리 MAE | 2.49m |
| 광축 깊이에서 얻은 진단 속도 | 81/86프레임 |

`role1_bbox_height_v1`과 `kitti_tracking_0011_p2`를 방법·보정 ID로 사용했습니다. 거리 응답을 추적 모듈에 연결하는 방법과 진단 속도의 의미는 [PR #39](https://github.com/RoadEye-Team/roadeye/pull/39)에 있습니다.

## 독립 분할의 거리 정확도

KITTI Tracking 최종 분할 `0004`, `0008`, `0015`, `0020`의 원본 이미지 1,917프레임입니다. 각 프레임에서 같은 클래스의 정답·예측 박스를 IoU 0.50 이상으로 일대일 대응시켰습니다. 유효율의 분모는 전체 기준 객체이며, MAE는 유효한 거리만 대상으로 계산했습니다.

| 클래스 | 기준 객체 | 대응 탐지 없음 | 거리 추정 불가 | 유효 거리 | 유효 거리 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 전체 | 11,014 | 4,492 | 519 | 6,003 | 3.84m |
| 차량 | 9,600 | 3,503 | 518 | 5,579 | 4.06m |
| 보행자 | 817 | 438 | 0 | 379 | 1.00m |
| 자전거와 탑승자 | 597 | 551 | 1 | 45 | 0.84m |

- 전체 유효율은 **54.5%**입니다. 기준 깊이 10m 미만에서는 1,135개 중 453개의 거리를 얻었습니다. 대응된 탐지 중 거리 추정이 불가능했던 519개는 모두 세로 영상 경계 사례였습니다.
- 정답·탐지 박스 양쪽에서 거리를 계산한 동일 객체 5,950개에서 MAE는 **3.11m → 3.85m**였습니다. 유효한 탐지 거리 전체의 평균 부호 오차는 **−3.73m**였습니다.
- 동일 기준 트랙의 연속 유효 프레임 5,607쌍에서 깊이 변화량 MAE는 0.66m였습니다. 최대 오차 13.36m는 `0008` 차량 트랙 16, 원본 프레임 241→242에서 관찰됐습니다.
- 평가 시퀀스는 주간 영상이며, 이륜차 기준 객체는 0개입니다. 경고용 TTC 검증에는 범퍼 기준 거리와 해당 보정·오차 조건을 별도로 확인해야 합니다.

## 재현

팀 인계본 `RoadEye_TTC_Role1_Final_Handoff.zip`을 압축 해제합니다. 인계본에는 평가 스크립트, 입력과 출력, 설정 및 출처가 있습니다. ZIP의 SHA-256은 `d38c6a4ec15c1360b832dff8fb5ca623ecfb3e681dc46dd39b1b342b15691593`입니다.

`integration_0011`에서 저장된 검출 요청의 거리 응답을 확인합니다.

```sh
python3 runner/run_distance.py \
  --detections results/camera_roi/detector_requests.jsonl \
  --out replay_distances.jsonl
cmp replay_distances.jsonl results/camera_roi/detector_distances.jsonl
```

`independent_eval`에서 저장된 검출 결과로 평가를 다시 계산합니다.

```sh
python3 assess_phase2.py --manifest final_frames.jsonl \
  --priors height_priors.json --range-config config.json \
  --out replay report/raw_detections.jsonl
cmp replay/summary.json report/summary.json
cmp replay/metrics.csv report/metrics.csv
```

입력 영상의 탐지부터 다시 실행할 때는 위 시점의 탐지 코드·가중치와 KITTI Tracking 이미지 아카이브를 준비하고, 인계본의 `independent_eval/infer_phase2.py`를 사용합니다.
