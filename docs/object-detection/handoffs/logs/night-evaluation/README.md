# RoadEye 객체 탐지 학습과 주행 영상 검증

2026년 12월 13일 기준. [#67](https://github.com/RoadEye-Team/roadeye/pull/67)의 고속 탐지와 [#68](https://github.com/RoadEye-Team/roadeye/pull/68)의 선택형 검증을 구분한다. 파일 앱 기본 설정은 주야간 통합 모델이다. 검증기는 실험에서 추적 전에 별도로 연결했다.

## 자료 찾기

| 질문 | 확인할 기록 |
|---|---|
| 어떤 자료로 학습했고 어떤 가중치를 선택했나? | [학습 과정](training.md) · [출처별 박스 수](training/sources.csv) · [에폭별 결과](training/epochs.csv) |
| 주간·야간·외부 도로에서 무엇이 달라졌나? | [클래스별 재현율과 실패 사례](outcomes.md) · [초기 결합](training/early-fusion.csv) · [2차 모델](training/phase2.csv) |
| 앞차는 언제 초록색이 됐나? | [KITTI 86프레임과 경로 판정](tracking.md) · [추적 기록](cases/approach-screen.csv) · [별도 거리 측정](cases/approach-depth.csv) |
| 구분대와 트럭 오탐은 어떻게 변했나? | [두 장면의 전후 도식](figures/night-cases.png) · [박스와 TTC](cases/night-frames.csv) · [0% 표시](cases/rounding.csv) |
| 실제 영상에서 경로가 끊기거나 변경됐나? | [도로 영상 5편과 야간 비교](cases/videos.csv) · [위험 등급 경계값 합성 시험](cases/synthetic-ttc.csv) |
| 속도와 정확도를 어떻게 비교했나? | [실행 조건과 측정 절차](benchmark.md) · [검증 전후 처리량](speed/app-coreml.csv) |

![앞차의 경로 진입과 거리에 대한 별도 측정](figures/approach.png)

## 고정 시험 520장

AI Hub 597의 주간 360장과 야간 160장에 같은 정답 2,067개를 적용했다. 검증기 적용 행은 주간 출력을 유지하고 야간 160장의 원본과 동일 후보를 검증한 뒤 520장을 함께 재채점한 값이다. 외부 야간 342장은 여기에 포함하지 않았다.

| 설정 | 정탐 | 오탐 | 미탐 | 정밀도 | 재현율 | F1 | 4종 mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (공식 YOLO11n) | 1,312 | 949 | 755 | 58.03% | 63.47% | 60.63% | 16.80% |
| 주야간 통합 | 1,383 | 422 | 684 | 76.62% | 66.91% | 71.44% | 32.14% |
| 최종 모델 (1280 fast) | 1,428 | 1,310 | 639 | 52.15% | 69.09% | 59.44% | 32.89% |
| 최종 모델 + 검증기 | 1,417 | 656 | 650 | 68.36% | 68.55% | 68.45% | 32.82% |

- [탐지 설정별 결과](scores/detection.csv)와 [검증 전후 재채점](scores/verification.csv)에서 각 모델이 실제 반환한 박스를 사용했다. 같은 클래스끼리 IoU 0.50 이상에서 일대일 대응한 건수를 합산해 정밀도·재현율·F1을 계산했다. AP는 COCO bbox 평가 기준이며 mAP는 클래스의 산술평균이다. 비율은 % 단위다. 높이 32 px 기준은 원본 긴 변을 640 px로 환산한 값이다.
- [학습·모델 선정 시험](../issue-21-test/metrics.csv)은 신뢰도 0.001까지 모은 후보로 AP를 계산했다. 위 표와 직접 차감하지 않는다.
- [탐지 단계](scores/detection-scenes.csv)와 [검증 적용 후](scores/verified-scenes.csv)의 장면 제외 대조는 고정 시험 13개 장면, 외부 야간 10개 촬영 그룹을 하나씩 빼서 Baseline과 비교했다. delta_pp는 %p 단위다.

![고정 시험 비교](figures/fixed-520.png)

## 야간 502장

AI Hub 597 고정 야간 160장과 AI Hub 71624 외부 야간 342장을 사용했다. 독립 이미지에는 연속 관측 조건을 적용하지 않았다. 규칙을 고를 때 평가 결과를 참고했으므로 새로운 주행에서 추가 확인이 필요하다.

차량을 제외한 보행자·이륜차·자전거 정답 801개에서 검증 후 오탐은 5,005개에서 1,937개로 61.30% 감소했고, 정탐은 509개에서 479개로 줄었다. 이때 합산 F1은 16.12%에서 29.78%로 올랐다. 고정 야간 이륜차의 정탐은 4/8에서 3/8로 줄었고 외부에서는 62/91에서 60/91로 줄었다. 검증 후 4종 mAP50–95는 고정 야간 23.41%, 외부 야간 21.86%였다.

![검증 전후 오탐과 정탐](figures/verification.png)

[검증기 적용 전의 클래스별 재현율 그래프](figures/night-recall.png)와 [검증기 단계별 집계](https://github.com/RoadEye-Team/roadeye/blob/89c3d2bf0d24a87d71ff1c783f8eb7926705bf1f/docs/object-detection/handoffs/logs/night-verifier/evaluation.csv)를 함께 확인할 수 있다.

| 비교 | 기록 및 해석 |
|---|---|
| 이륜차 후보 | [점수 하한](trials/thresholds.csv), [오탐 분류](trials/false-positives.csv), [실행 주기와 시작점](trials/intervals.csv). 고속 설정 이전의 교차 필터 실험이다. 최종 탐지기는 조건을 만족하는 프레임마다 실행한다. |
| 후보 검증 | [모델별 비교](trials/model-comparison.csv), [한 조건씩 바꾼 대조](trials/ablation.csv), [학습 계수 재현 로그](checks/refit.log). 표의 합산 F1과 클래스 평균 F1을 구분한다. 모델 비교표의 앱 속도는 과거 MPS 검증기 시험이다. |
| 이륜차와 차량 겹침 | [제외된 정답 3개](trials/motorcycle-misses.csv), [규칙별 비교](trials/vehicle-overlap.csv). 규칙 해제 시 정탐 3개와 오탐 21개가 더 통과했다. 추가 113장은 야간 502장 집계에서 제외했다. |
| 자전거 | [복구에 필요한 관측 횟수](trials/bicycle-streak.csv), [장면별 결과](trials/bicycle-clips.csv). 두 장면 각 40장을 30 FPS 가정으로 순서대로 입력했다. 한 장면에서는 정답 40개를 모두 놓쳤다. |

## 처리량과 실행 환경

Apple M4 Pro에서 예열 후 파일 읽기부터 결과 저장까지 측정했다. 고정 경로 영상과 차선·거리 추정이 포함된 영상은 해상도와 처리 범위가 다르다.

| 입력과 설정 | 실측 | 근거 |
|---|---|---|
| 1000×580, 고정 경로, Role2 추적, 거리 꺼짐 | 고정 야간 160장의 10 FPS MP4를 제한 없이 처리했다. FP32 10.36 FPS, 고속 설정 18.19 FPS로 각 3회 평균이다. | [6회 측정](speed/static-6-runs.csv), [원본과 MP4](../night-recall-1280/fast-metrics.csv), [그래프](figures/throughput.png) |
| 1920×1080, 차선 Core ML, Role2 추적, Role1 거리, TTC 및 저장 | night_4와 night_5 합계 691프레임. 검증 전 59.298초(11.65 FPS), 검증 후 58.761초(11.76 FPS). 조건별 1회이므로 속도 향상으로 해석하지 않는다. | [전체 앱](speed/app-coreml.csv), [검증 전](speed/raw-frames.csv), [검증 후](speed/verified-frames.csv), [측정 방법](benchmark.md) |
| 기존 실행 비교 | 기본 YOLO26m 960과 보조 검출기의 장치, 차선·거리 옵션, 초기 MPS 검증기 적용 여부를 별도로 비교했다. | [기본 장치](speed/yolo26m-960.csv), [보조 장치](speed/aux-backend.csv), [차선·거리](speed/lane-distance.csv), [초기 MPS 실험](speed/app-mps.csv) |

[검증기 단독 측정](https://github.com/RoadEye-Team/roadeye/blob/89c3d2bf0d24a87d71ff1c783f8eb7926705bf1f/docs/object-detection/handoffs/logs/night-verifier/speed.csv)의 Core ML 평균은 1.41 ms였다. 앱 안에서 측정한 평균은 1.60 ms다. [영상별 영역 집계](https://github.com/RoadEye-Team/roadeye/blob/89c3d2bf0d24a87d71ff1c783f8eb7926705bf1f/docs/object-detection/handoffs/logs/night-verifier/video_counts.csv)는 전체 정답이 없는 영상에서 특정 위치에 남은 박스를 센 값이다.

## 코드 및 검증 범위

[원본 없이 집계 검산하기](checks/README.md)에서 이미지 수, 클래스별 정오탐, 프레임별 경로 판정과 속도 비교의 입력 일치를 검사할 수 있다.

- 탐지 설정은 [dd1cdad](https://github.com/RoadEye-Team/roadeye/tree/dd1cdadd238ea5e9a02a9a77bf111089162d29ad)의 `configs/detection-night-recall-1280-fast.json`이다. [패키지 준비](../../coreml.md)와 [검증기 학습·호출 방법](https://github.com/RoadEye-Team/roadeye/blob/89c3d2bf0d24a87d71ff1c783f8eb7926705bf1f/docs/object-detection/handoffs/night-verifier.md)을 참조한다.
- [초기 혼합 정밀도 대조](checks/mixed-initial.json)와 [재빌드 대조](https://github.com/RoadEye-Team/roadeye/blob/89c3d2bf0d24a87d71ff1c783f8eb7926705bf1f/docs/object-detection/handoffs/logs/night-verifier/audit_mixed.json)는 별도 실행이다. [이력 처리 수정 전후](checks/replay.csv)는 변경 단계마다 같은 이미지 502장과 영상 6편 7,241프레임을 재생했다. changed는 통과·제외 목록이 달라진 입력 수다. [89c3d2b 자동시험](checks/tests.log)에서 검증기 17개를 포함한 전체 379개를 통과했다.
- CSV에서 합계와 그래프 수치를 대조할 수 있다. 원본 영상, 데이터셋, 가중치, 기기별 빌드 결과는 별도로 준비해야 한다.
