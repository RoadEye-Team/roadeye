# 야간 보행자·이륜차 후속 후보

F1 best 한 개로 같은 프레임을 두 번 읽는다. 640px 좌우 반전 입력에서 차량·보행자·자전거를, 원본 방향 704px에서 이륜차를 반환한다. 반전한 박스는 원본 픽셀 좌표로 복원한다. 이 설정은 07B 제출 결정 이후 고정 v1.1 val에서 선택한 후속 후보다. 이번 제출·시험에 쓰는 F1과 B0는 [07B 결정 커밋](https://github.com/RoadEye-Team/roadeye/blob/75807ae/docs/object-detection/handoffs/night-selection.md)에 고정돼 있다.

|야간 val 운영점|F1 best 기본 운영|v1.2 학습 F2|후속 후보|
|---|---:|---:|---:|
|보행자 TP / GT · FP|10 / 43 · 67|0 / 43 · 17|14 / 43 · 55|
|이륜차 TP / GT · FP|0 / 40 · 0|4 / 40 · 36|12 / 40 · 5|
|차량 TP / GT · FP|123 / 285 · 99|152 / 285 · 104|146 / 285 · 77|
|자전거 TP / GT · FP|49 / 80 · 4|36 / 80 · 13|50 / 80 · 13|
|4종 macro Recall|31.92%|27.08%|44.07%|
|야간 FP / 전체 FP|170 / 553|170 / 778|150 / 550|
|전체 val mAP50–95|28.89%|26.98%|31.80%|

야간 보행자 Recall은 23.26%에서 32.56%, 이륜차는 0%에서 30.00%로 올랐다. 후속 후보의 야간 Precision은 각각 20.29%, 70.59%다. 야간 보행자 29개와 이륜차 28개는 계속 놓쳤다. 주간 FP는 383개에서 400개로 늘었다. 이륜차는 전체 val에서 TP가 60→109로 늘었고 FP도 32→112로 늘었다. 추가 이륜차 오탐은 주간에 집중됐다. [전체·주간·야간 지표](logs/night-multiscale/metrics.csv) · [혼동행렬](logs/night-multiscale/confusion.csv)

## 선택 범위

같은 NMS 0.60에서 F1/F2 입력 512·576·640·704·768·832, F1 수평 반전 640·704·768, F1 밝기 감마 0.7·1.4의 640·704를 비교했다. 각 클래스에서 0.01~0.35 사이 14개 임계값의 TP·FP를 검토했다. 보행자와 이륜차의 야간 TP를 늘리고 네 클래스 합산 FP와 다른 두 클래스의 Recall도 확인해 조합을 골랐다. 운영 임계값은 차량 0.25, 보행자·자전거 0.075, 이륜차 0.035다. 가중치는 추가 학습하지 않았다. 동일 val을 선택과 보고에 사용했다. 야간 160장은 4장면이며 보행자 정답은 2장면, 이륜차 정답은 1장면에 있다. 별도 독립 야간 검증 장면은 0개다. [탐색 결과](logs/night-multiscale/search.csv) · [최종 실행 기록](logs/night-multiscale/run.json)

## 호출 및 재현

기존 `ObjectDetector(load_config(...)).detect(frame)`에 다음 TOML을 지정한다. AP용 `conf`를 명시하면 두 추론에 같은 점수 하한을 적용한다. 설정 파일의 `passes`가 클래스별 운영 임계값을 결정한다. 모델은 `weights/f1-best.pt`이며 해시는 07B의 F1과 같다. [설정](../../../configs/detection-night-multiscale.toml) · [F1 취득](issue-18.md)

```bash
cfg=configs/detection-night-multiscale.toml
python -m roadeye.detection.example --config "$cfg" --image "$PNG"
python -m roadeye.detection.example --config "$cfg" --video "$MP4"
python -m roadeye.detection.evaluate --split val --config "$cfg" \
  --dataset "$DATASET" --intake "$INTAKE" --ap-conf 0.001 --output runs/night/followup-final
python -m scripts.verify_night_multiscale "$DATASET" runs/night/followup-final \
  "$VIDEO_MANIFEST" runs/night/followup-mac.json
```

M4 Pro CPU FP32에서 실제 val PNG 520장의 반환값 1,919개를 AP 예측에 운영 임계값을 적용한 결과와 대조했다. 클래스·점수·좌표와 순서까지 일치했다. 개발 영상 4개의 동일한 48프레임에서 각 모델 5회 예열 후 호출 순서를 교대했다. 평균/중앙값/p95는 F1 17.51/17.45/18.13 ms, 후보 37.63/37.50/38.64 ms였다. 개발 야간 보행자 영상 94·96번에서는 오른쪽 대상에 보행자와 자전거가 겹쳐 나왔고 95·97번에는 자전거 오분류가 남았다. 영상 상대 시각과 좌표는 프레임별 기록에 있다. [Mac 실측과 영상 출력](logs/night-multiscale/mac.json)
