# RoadEye 객체 탐지 모델 개발 기록

[신준하 담당 결과보고서](field-report/README.md) · [실험별 기록과 추가 학습 48에폭](field-report/experiments.md) · [접근속도와 TTC 재생 실험](field-report/tracking.md)

처음에는 사전 학습된 YOLO11n으로 도로 영상을 돌렸다. 주간에는 차량을 잘 찾았지만, 고정 시험의 야간 이미지 160장에서는 이륜차 정답 8개와 자전거 정답 116개를 모두 놓쳤다. 학습 데이터를 늘리고 주야간에 다른 모델을 조합한 뒤에도 야간에는 놓치는 물체가 많았다. 그래서 작은 물체를 한 번 더 찾는 1280 보조 탐지를 추가했다.

문제는 실제 주행 영상에서 드러났다. 트럭 아래에 오토바이 박스가 붙고, 도로 오른쪽의 주황색 구분대에 자전거와 보행자 박스가 겹쳐 나왔다. 이때부터는 **야간에 더 찾아낸 물체 중 몇 개가 실제로 맞았는지**를 따로 확인했다.

![야간 검증 전후 트럭 하단과 구분대에 표시된 박스](figures/night-cases.png)

## dev에서 영상을 실행하면 어떤 모델이 쓰이나

2026년 12월 13일 [dev의 파일 입력 설정](../../../../../src/roadeye/app/cli.py)을 기준으로 정리했다.

| 실행 방법 | 동작 |
|---|---|
| 파일 입력 기본값 | [2차 주야간 통합 모델](../../../../../configs/detection-candidate-night-v2.json)이 화면 밝기와 객체 종류에 따라 탐지 결과를 합친다. |
| [#67](https://github.com/RoadEye-Team/roadeye/pull/67) 1280 fast 선택 | [고속 설정](../../../../../configs/detection-night-recall-1280-fast.json)을 지정하면 어두운 프레임에서 보행자·이륜차·자전거를 한 번 더 찾는다. |
| [#68](https://github.com/RoadEye-Team/roadeye/pull/68) 야간 검증기 연결 | 실험에서는 1280 fast가 반환한 박스를 검증한 뒤 추적기에 넘겼다. 파일 앱은 이 단계를 자동으로 실행하지 않는다. |

일부 그래프와 CSV에서 ‘최종 모델’은 **1280 fast**를 가리킨다. 아래 표에서는 파일 입력 기본값과 구별할 수 있도록 실제 설정 이름을 썼다.

[학습·평가 데이터와 라벨](datasets.md) · [학습 과정과 모델 선택](training.md) · [클래스별 결과와 오탐 사례](outcomes.md) · [앞차 추적과 경로 판정](tracking.md) · [처리 속도 측정 방법](benchmark.md) · [CSV 검산](checks/README.md)

## 같은 520장에서 비교한 결과

AI Hub 597의 주간 360장과 야간 160장에 정답 박스가 총 2,067개 있다. 마지막 행은 1280 fast의 주간 결과를 그대로 두고 야간 160장에만 검증기를 적용한 결과다.

| 설정 | 정탐 | 오탐 | 미탐 | 정밀도 | 재현율 | F1 | 4종 mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (공식 YOLO11n) | 1,312 | 949 | 755 | 58.03% | 63.47% | 60.63% | 16.80% |
| 주야간 통합 (파일 기본값) | 1,383 | 422 | 684 | 76.62% | 66.91% | 71.44% | 32.14% |
| 1280 fast | 1,428 | 1,310 | 639 | 52.15% | 69.09% | 59.44% | 32.89% |
| 1280 fast + 야간 검증기 | 1,417 | 656 | 650 | 68.36% | 68.55% | 68.45% | 32.82% |

기본 설정에서 1280 fast로 바꾸면 정탐이 45개 늘지만 오탐도 888개 늘어난다. 여기에 검증기를 붙이면 오탐 654개가 줄고 정탐 11개를 잃는다. 세 설정 중 재현율은 1280 fast가 가장 높았고, 정밀도와 F1은 기본 설정이 가장 높았다.

![고정 시험 520장의 설정별 비교](figures/fixed-520.png)

[탐지 결과](scores/detection.csv)와 [검증 후 결과](scores/verification.csv)는 앱에 전달되는 박스를 기준으로 채점했다. 같은 클래스에서 점수가 높은 순서대로 IoU가 0.50 이상인 정답과 일대일로 짝지었다. 정밀도·재현율·F1은 네 클래스의 건수를 합쳐 계산했다. mAP는 COCO 방식으로 계산한 클래스별 AP의 평균이다.

초기 [모델 선정 시험](../issue-21-test/metrics.csv)은 점수 0.001까지 후보를 모아 AP를 계산했기 때문에 같은 YOLO11n도 수치가 다르다. 특정 장면의 영향을 확인할 때는 고정 시험 13개 장면과 외부 야간 10개 촬영 그룹을 하나씩 빼고 다시 계산한 [검증 전](scores/detection-scenes.csv)과 [검증 후](scores/verified-scenes.csv) 결과를 보면 된다. 두 표의 delta_pp는 공식 YOLO11n 대비 차이(%p)다.

## 야간만 따로 보면

고정 시험 중 야간 160장에 AI Hub 71624의 외부 야간 342장을 더했다. 이 502장에서는 검증기가 판정을 바꾸는 보행자·이륜차·자전거만 모아 비교했다. 세 종류의 정답 박스는 801개다.

1280 fast에 검증기를 붙이자 오탐은 5,005개에서 1,937개로 61.30% 줄었다. 정탐도 509개에서 479개로 줄었다. 합산 F1은 16.12%에서 29.78%로 올랐다. 정지 이미지는 한 장씩 독립적으로 처리했기 때문에 영상에서 쓰는 연속 관측 조건은 여기에 적용하지 않았다.

![야간 502장에서 검증 전후 정탐과 오탐](figures/verification.png)

| 확인한 문제 | 실험 기록 |
|---|---|
| 이륜차 점수 하한을 높이면 얼마나 더 놓치는가 | [점수별 정오탐](trials/thresholds.csv) · [오탐 유형](trials/false-positives.csv) · [실행 주기](trials/intervals.csv) |
| 검증기를 붙인 뒤 어떤 클래스가 달라졌는가 | [검증 전 재현율](figures/night-recall.png) · [단계별 집계](../night-verifier/evaluation.csv) · [모델 9종](trials/model-comparison.csv) |
| 특정 학습 표본이나 위치 보정이 도움이 됐는가 | [조건을 하나씩 바꾼 결과](trials/ablation.csv) · [계수 재학습 로그](checks/refit.log) |
| 차량 옆의 실제 이륜차까지 걸러지는가 | [놓친 이륜차 3건](trials/motorcycle-misses.csv) · [차량 겹침 규칙 11종](trials/vehicle-overlap.csv) |
| 자전거를 몇 프레임 연속으로 확인해야 하는가 | [관측 횟수별 결과](trials/bicycle-streak.csv) · [두 장면의 차이](trials/bicycle-clips.csv) |

평가 결과를 보면서 일부 규칙을 골랐다. 다른 주행에서도 같은 효과가 날지는 새 영상에서 확인해야 한다. 특히 고정 야간 이륜차는 정답이 8개뿐이라 한 건만 놓쳐도 재현율이 12.5%p 달라진다.

## Core ML 처리 속도

Apple M4 Pro에서 모델을 예열한 뒤 영상 읽기부터 결과 저장까지 시간을 쟀다. 첫 실험에서는 탐지 설정을, 두 번째 실험에서는 검증기 사용 여부를 바꿨다.

| 영상과 실행 조건 | 측정 결과 | 기록 |
|---|---|---|
| 1000×580, 고정 경로와 추적, 거리 추정 끔 | 야간 160장을 10 FPS MP4로 만들어 재생 속도 제한을 풀고 각 3회 실행했다. 평균은 FP32 10.36 FPS, fast 18.19 FPS였다. | [6회 기록](speed/static-6-runs.csv) · [원본과 MP4](../night-recall-1280/fast-metrics.csv) · [그래프](figures/throughput.png) |
| 1920×1080, 차선 인식·추적·거리 추정·TTC 포함 | night_4와 night_5의 691프레임을 처리하는 데 검증 전 59.298초(11.65 FPS), 검증 후 58.761초(11.76 FPS)가 걸렸다. 각 1회 측정이라 속도가 빨라졌다고 판단하기 어렵다. | [전체 앱](speed/app-coreml.csv) · [검증 전](speed/raw-frames.csv) · [검증 후](speed/verified-frames.csv) · [측정 절차](benchmark.md) |

[검증기만 따로 실행](../night-verifier/speed.csv)하면 프레임당 평균 1.41 ms, 앱 안에서는 1.60 ms가 걸렸다. [기본 YOLO26m](speed/yolo26m-960.csv), [보조 모델](speed/aux-backend.csv), [차선·거리 옵션](speed/lane-distance.csv), [초기 MPS 검증기](speed/app-mps.csv)는 각각 실행 조건을 바꿔 측정했다. 모델 9종 비교표의 앱 속도는 초기 MPS 실험값이다.

## 재현에 필요한 자료

- [#67 측정 커밋](https://github.com/RoadEye-Team/roadeye/tree/dd1cdadd238ea5e9a02a9a77bf111089162d29ad)에서 사용한 설정은 `configs/detection-night-recall-1280-fast.json`이다. 재실행하려면 [Core ML 패키지](../../coreml.md)와 [야간 검증기](../../night-verifier.md), 원본 영상과 가중치가 필요하다.
- [첫 변환](checks/mixed-initial.json)과 [재빌드](../night-verifier/audit_mixed.json)에서 혼합 정밀도 결과를 각각 대조했다. [이력 처리 수정 전후](checks/replay.csv)에는 이미지 502장과 영상 6편 7,241프레임을 같은 순서로 재생했다. 두 차례 수정 모두 통과·제외 목록이 달라진 입력은 0개였다. [89c3d2b의 자동 시험](checks/tests.log)에서는 검증기 17건을 포함해 총 379건을 통과했다.
- 원본 영상 없이도 [검산 명령](checks/README.md)으로 표의 합계를 확인할 수 있다. [영상별 영역 집계](../night-verifier/video_counts.csv)는 트럭 하단과 구분대 주변에 남은 박스 수를 센 기록이다.
