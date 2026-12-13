# 야간 데이터 보강 실험 및 v1.1 시험 모델 선정

## 제출 모델과 이슈 21의 시험 대상

2026년 12월 6일 03:42(KST)에 제출 모델을 **F1 best**로 확정하였다. 사전 선정 기준은 `3419107`에, 검증 및 Mac 측정 결과는 [a98108b](https://github.com/RoadEye-Team/roadeye/commit/a98108bcbc3b22082aec571c8e23a397705792cd)에 기록하였다. 야간 10개 장면을 추가한 F2는 운영점에서 F1 대비 이륜차 정탐이 4건 증가했으나 보행자와 자전거 정탐은 각각 10건, 13건 감소하였다. 야간 클래스별 재현율의 산술평균과 전체 공통 mAP50–95가 모두 하락하여 F2를 채택하지 않았다. 당시 독립적인 야간 검증 자료는 확보되지 않았다.

|고정 v1.1 val|F1|F2|F2−F1|
|---|---:|---:|---:|
|전체 공통 mAP50–95|28.94%|26.90%|−2.03%p|
|야간 운영점 4종 macro Recall|31.92%|27.08%|−4.83%p|
|야간 운영점 FP / 160장|170|170|0|
|주간 운영점 FP / 360장|383|608|+225|
|전체 운영점 FP / 520장|553|778|+225|

![야간 클래스별 Recall, TP와 GT, 지원 장면 수, 주간 변화](logs/night-selection/recall.png)

공통 설정의 전체 mAP50–95는 B0 16.10%, F1 28.94%, F2 26.90%였다. F1 best에 배포 설정을 적용한 결과는 28.89%였다. F2의 야간 이륜차 정탐 4건은 모두 한 영상에서 관측되었으며 오탐은 36건이었다. 야간 보행자 정답 43개는 모두 미탐으로 집계되었다. [모델별 60행](logs/night-selection/metrics.csv) · [장면별 260행](logs/night-selection/scenes.csv) · [F2−F1 변화](logs/night-selection/changes.csv)

#21은 고정 v1.1에서 아래 두 공통 설정으로 시험하고 F1 운영 설정을 배포한다. 시험 시작 전 가중치·TOML·탐지기·평가기의 해시를 저장소 루트에서 `shasum -a 256 -c docs/object-detection/handoffs/logs/night-selection/submission.sha256`로 확인한다. B0의 COCO car/bus/truck을 vehicle로 병합하고 person을 pedestrian으로 매핑한다. 학습 모델 ID 0~3은 vehicle, pedestrian, motorcycle, bicycle 순이다. 평가기는 pycocotools 2.0.11을 사용한다. [전체 해시](logs/night-selection/submission.sha256) · [F1 취득](issue-18.md) · [기준 평가](issue-19.md)

|용도|가중치|설정|conf / NMS|
|---|---|---|---|
|공통 시험 B0|weights/yolo11n.pt|configs/detection.toml|0.25 / 0.70|
|공통 시험 F1|weights/f1-best.pt|configs/detection-f1-common.toml|0.25 / 0.70|
|배포 F1|weights/f1-best.pt|configs/detection-final.toml|0.15 / 0.60|

## 학습 환경과 영상 추론 결과

F1과 F2 모두 공식 B0, Tesla T4, CUDA 13.0, torch 2.14.1+cu130, Ultralytics 8.4.226, AdamW(lr 0.00125, momentum 0.9)를 사용하였다. 저장된 args.yaml 차이는 데이터·가중치·출력 경로 세 개다. F1은 27 epoch(best 17), 6,615 미니배치, 3,071.88초였다. F2는 19 epoch(best 9), 4,864 미니배치, 2,185.43초였다. F2의 마지막 학습 백업에 EMA 업데이트 748회, AdamW 첫 파라미터 상태의 step 742가 기록됐다. 완료 ZIP, 초기·최종 가중치와 실제 인자, optimizer·epoch 로그를 함께 확인할 수 있다. [학습 기록](logs/night-selection/training.json) · [실제 인자](logs/night-selection/args.yaml) · [epoch CSV](logs/night-selection/epochs.csv) · [optimizer 로그](logs/night-selection/training-log-excerpt.txt) · [후보 해시](logs/night-selection/candidate.sha256)

Mac M4 Pro CPU FP32에서 모델마다 5회 예열한 뒤 개발 MP4 4개의 같은 48프레임에서 호출 순서를 번갈아 측정하였다. 평균/중앙값/p95는 F1 17.64/17.63/18.28 ms, F2 17.59/17.54/18.20 ms다. 실제 야간 PNG `aihub597__bb_1_190614_bike_116_258__095`에서 각각 3개와 5개를 반환했다. 두 모델 모두 BGR 입력 불변, 클래스·점수·원본 픽셀 좌표 계약을 통과했다. 팀 속도 상한은 미정이다. [Mac 실측·한 장 출력·영상 좌표](logs/night-selection/mac.json) · [호출별 지연](logs/night-selection/latency.csv)

야간 개발 영상 `bb_1_180414_pedestrian_117_200.mp4`의 오른쪽 근거리 대상에서 F1은 94~97번(6,267~6,467 ms) 연속 bicycle을 냈다. F2는 94~96번에 그 위치의 보행자·자전거를 놓쳤고, 97번에 bicycle 0.26을 냈다. 100번(6,667 ms)에는 F1의 보행자·자전거 중복 대신 F2가 보행자 한 개(0.33)를 냈다. 하단 y는 F1 보행자 959 px, F2 946 px다. 시각은 순차 디코딩 뒤 OpenCV POS_MSEC에서 첫 프레임 시각을 뺀 값이다. 이 영상의 정량 오차·오경보율은 정답 부재로 산출할 수 없다.

## 탐지 성능의 개선 및 저하 사례

- 이륜차 장면의 JSON 122번에서 F1은 밝은 매장 앞 근거리 대상을 차량·보행자로 나눴다. F2는 이륜차 TP를 얻었으나 같은 대상 주변에 더 큰 이륜차 박스도 반환했다. [개선 및 중복 박스](logs/night-selection/diagrams/2588.png)
- 자전거 장면 JSON 139번은 차 앞에 크게 보이는 탑승자 포함 정답이다. F1은 자전거를 맞혔고, F2는 아래쪽에 이륜차 박스 두 개를 냈다. JSON 74번 보행자 장면에서는 어두운 오른쪽 보행자에 대한 F1의 TP가 F2에서 사라졌다. [자전거 회귀](logs/night-selection/diagrams/2512.png) · [보행자 회귀](logs/night-selection/diagrams/2940.png)
- 자전거 장면 JSON 101번에서 F2는 신호등·전조등이 보이는 교차로의 작은 차량을 추가로 잡았다. 전체 네 장면, 클래스별 증가·감소·동률 프레임 수와 선정한 9장의 원본 영상·장면 ID, JSON 순번, 박스 및 매칭 ID를 남겼다. 원본 삼단 이미지는 아래 명령의 `overlays/`에 생성된다. [원거리 차량](logs/night-selection/diagrams/2484.png) · [선정표](logs/night-selection/case-counts.csv) · [좌표와 하단점 재현 자료](logs/night-selection/cases.json)

## 검증 재현

저장소 루트에서 실행한다. `DATASET`은 인수된 v1.1 폴더, `INTAKE`는 그 환경에서 작성한 인수 JSON, `PREVIOUS`는 #19의 b0·f1·final 실행 폴더 상위 경로, `VIDEO_MANIFEST`는 개발 영상 manifest다. F2 최종 ZIP은 `MyDrive/RoadEye-night-results/f2-night-v12-20261206/1d8889fa33e4/final.zip`에 있다. 접근 가능한 계정에서 받아 `runs/night/final.zip`에 둔다. 아래 절차는 Mac 평가 계정에서 확인하였다. 다른 팀원의 Drive 수령·권한은 별도 확인 대상이다.

```bash
set -e
d=docs/object-detection/handoffs/logs/night-selection
mkdir -p runs/night weights
grep 'runs/night/final.zip$' "$d/candidate.sha256" | shasum -a 256 -c -
unzip -p runs/night/final.zip train/weights/best.pt > weights/f2-best.pt
cp "$d"/f2-*.toml runs/night/
shasum -a 256 -c "$d/candidate.sha256"
for setting in common operating; do
  python -m roadeye.detection.evaluate --dataset "$DATASET" --intake "$INTAKE" \
    --split val --config "runs/night/f2-$setting.toml" --ap-conf 0.001 \
    --output "runs/night/f2-$setting"
done
python -m scripts.night_selection "$PREVIOUS" runs/night/comparison \
  --candidate runs/night --dataset "$DATASET"
python -m scripts.night_plot runs/night/comparison
python -m scripts.night_mac "$VIDEO_MANIFEST" "$DATASET" \
  runs/night/f2-operating.toml runs/night/mac
```

## 시험 전 선택 규칙

선정 기준 수립 시점의 소스는 `dev` 커밋 `a5daab53ebafe7319e2e2d0d7e59c622c1c598f7`이다. 당시 원격 저장소와 이슈·PR 및 작업 폴더를 대조한 결과, 이슈 21의 시험 착수 기록이나 별도의 모델 확정 문서는 확인되지 않았다. 연장된 제출 일정에 따라 이슈 19에서 선정한 F1을 기준으로 추가 후보 한 개를 검증하기로 하였다. 당시 08 작업은 패키지와 호출 절차의 검증 단계였다.

2026-12-06 00:12 KST, 후보 학습 전 변경 요인을 v1.2 야간 학습 장면 추가로 확정했다. 이전 밝기 계획(`ab696b9`)은 Drive 연결 단계에서 종료돼 완료 epoch가 없다. 추가분은 이륜차·자전거가 등장하는 10개 장면의 PNG/TXT 88쌍이다. 배포 manifest에서 전부 train으로 고정했다. 공식 B0에서 train 2,048장(59장면), v1.1 val 520장, 입력 640, batch 8, seed 0, 최대 30 epoch, patience 10으로 학습한다. [F1 학습 설정](logs/issue-18-f1-20261204T150600600080Z/args.yaml)의 밝기 증강 `hsv_v=0.40`과 best 선택 방식을 적용한다. 독립 야간 검증 장면은 이번 전달본에 0개다.

- 고정 val 공통표는 B0/F1/후보에 CPU FP32, 640, NMS 0.70, conf 0.25를 적용한다. 운영표는 F1/후보 모두 NMS 0.60, conf 0.15다. AP 하한 0.001, 운영 매칭 IoU 0.50이다.
- 운영점에서 야간 네 클래스의 평균 재현율이 상승하고 보행자·이륜차·자전거 각 클래스의 재현율이 유지 또는 상승해야 한다. 야간 FP 합은 F1 이하, 전체 공통 mAP50–95는 F1 이상이어야 한다. 클래스별 정답과 장면 수를 함께 보고한다.
- 추가 독립 검증 자료가 도착하면 source_video_id·동일 사건·sample_id·PNG/라벨 해시로 v1.1과 개발·시연 목록의 겹침을 검사한다. 학습·탐색과 분리된 자료에 두 동결 모델을 한 번 적용해 네 클래스의 지원과 장면별 방향을 확인한다. 독립 근거가 부족하거나 개선이 한 영상에만 몰리거나 Mac 한 장 호출 계약을 충족하지 못하면 이번 제출에는 F1을 쓴다.
- 사례는 각 야간 val 장면에서 클래스별 TP가 증가하거나 감소한 첫 JSON 순번을 각 방향에서 고른다. 장면과 순번이 같으면 sample_id 순으로 고른다. 전체 장면의 집계에 변화가 없는 프레임도 분모에 포함한다. 영상은 #20의 야간 사례 94~97·100번을 사용한다. F2 전용 임계값을 탐색하지 않는다.

## v1.2 인수와 분할

AI Hub 597의 추가분은 배포자가 원본 JSON과 대조한 차량 124, 보행자 9, 이륜차 56, 자전거 32박스다. 추가 PNG·YOLO TXT 88쌍을 해시·해상도·좌표·개수까지 확인하였다. v1.1 3,000개 manifest 행과 sample_id, PNG, 원본·변환 라벨 해시, 영상·장면 ID 교집합은 모두 비었다. 추가 사건의 파생 영상 목록도 v1.1 채택 75장면과 개발 목록 47개 영상에 겹치지 않았다. 별도 미사용 시연 명단 및 촬영 사건의 완전한 독립성은 미확인이다.

배포본 `prepare.py`를 별도 작업 사본에서 실행하였다. 공식 목록은 train 2,048장·val 520장·test 520장이다. 야간 train이 720장에서 808장으로 늘고 이륜차 지원은 2→9장면, 자전거는 4→7장면이다. 고정 val이나 새 train에서 독립 검증 장면을 차출하지 않는다. train 전용 배포본과 별도 야간 검증을 함께 쓸 수 있는 후속 자료가 도착하면 고정 모델끼리 대조한다.

## 야간 자료와 F1 기준선

`aihub597-road-objects-v1.1`에는 야간 train 720장·18장면, val 160장·4장면이 있다. 아래는 manifest에 연결된 야간 YOLO 라벨의 SHA를 대조한 뒤 센 박스다. 크기는 가로세로 비율을 유지해 긴 변을 640px로 환산한 면적이다. 작은 박스는 32²px 미만, 큰 박스는 96²px 이상으로 구분했다. 거리 정답은 없다.

|정답|train 장면 / 박스|작은 / 큰 박스|val 장면 / 박스|작은 / 큰 박스|
|---|---:|---:|---:|---:|
|차량|18 / 1,632|408 / 221|4 / 285|159 / 3|
|보행자|14 / 362|80 / 54|2 / 43|22 / 4|
|이륜차|2 / 80|24 / 25|1 / 40|0 / 28|
|자전거|4 / 160|39 / 51|2 / 80|31 / 29|

야간 880장 모두 근거리·역광·가림·조명 번짐·탑승자 포함 여부를 집계할 개별 태그가 없다. 네 클래스가 모두 없는 프레임은 0장이다. F1은 학습에 쓰인 두 야간 이륜차 장면에서 78/80을 맞혔지만, val의 다른 한 장면에서는 0/40이었다. 그 장면에 야간 보행자 FP 67개 중 52개가 집중됐다. 박스가 작은 경우만으로 이륜차 미탐을 설명하기 어렵다.

후속 수집 시 이륜차와 탑승자가 가까이 겹친 장면, 조명이 번지는 교차로의 작은 보행자·자전거, 역광·가림 차량과 객체 없는 구간을 우선한다. 각 조건에 서로 다른 원본 사건을 확보해 추가 train과 독립 야간 검증을 먼저 분리한다. 출처·사용 범위·버전·분할 및 탑승자 라벨은 데이터 담당자의 검수를 거친다. 기존 원본 박스와 보행자 정답을 유지한다.

### 추론 설정 진단

같은 F1 best로 각각 한 설정만 변경했다. NMS 0.60, AP 하한 0.001, 매칭 IoU 0.50이다. 640 결과는 #19의 원시 예측에서 다시 계산했고 960은 별도 검증 예측을 사용하였다. [진단표](logs/night-selection/diagnostics.csv) · [원본 진단 해시](logs/night-selection/diagnostic-inputs.json)

|입력 / conf|야간 TP 차량 / 보행자 / 이륜차 / 자전거|야간 FP|전체 FP|
|---|---:|---:|---:|
|640 / 0.15|123 / 10 / 0 / 49|170|553|
|960 / 0.15|167 / 4 / 1 / 43|141|653|
|640 / 0.05|158 / 11 / 6 / 52|363|1,241|

### 추가 학습 장면의 클래스별 분포

[학습 사본 인수 결과](logs/night-selection/v12-intake.json) · [추가 장면별 박스 수와 크기](logs/night-selection/addition-scenes.csv)

|추가 train 정답|지원 장면|박스|작은 박스|큰 박스|
|---|---:|---:|---:|---:|
|차량|8|124|51|20|
|보행자|3|9|3|0|
|이륜차|7|56|11|25|
|자전거|3|32|0|11|

88장 모두 대상 정답이 하나 이상이다. 10개 장면에서 각각 중앙 프레임을 확인하였다. `bb_1_200108_bike_088_004` 88번은 자전거와 탑승자가 한 박스에 있고, `bb_1_190907_bike_192_102` 76번에는 횡단 자전거 뒤로 전조등 빛이 번진다. `bb_1_220718_two-wheeled-vehicle_218_21457` 132번은 인접 차량과 이륜차가 겹친다. 이 표본으로 조건별 전체 발생률을 추정하지 않았다. 88장에 거리·가림·역광·번짐·탑승자별 태그는 없다. 추가분에 작은 자전거와 큰 보행자 정답이 없다는 점도 비교에 남긴다.

### 학습 중단 시 복구 절차

[Colab 노트북](../../../notebooks/night-v12.ipynb)의 학습 커밋은 `3419107644e553a2b749a23e46735923745f3ee6`이다. 기존 F1과 같은 Tesla T4와 공식 B0를 사용한다. 실행 ID는 `f2-night-v12-20261206`, 최초 구간은 `1d8889fa33e4`다. 채팅이 끊기면 먼저 기존 노트북과 Drive의 `RoadEye-night-results/<실행 ID>/<구간>/status.json`을 확인한다. 실행 중이면 그대로 둔다. 완료 시 해당 구간의 `final.zip`과 별도 `<epoch>-final.zip.sha256`을 지정한다. 복구 코드 `385b0c1`은 CPU에서도 실행 잠금 아래 ZIP과 v1.2 릴리스·추가 manifest SHA를 검증하고 상태를 복구한 뒤 다운로드한다. 런타임이 사라졌다면 같은 실행 ID와 마지막으로 완성된 `latest.zip`의 MyDrive 상대 경로, `RoadEye-night-private-sha256/<실행 ID>/<구간>/<epoch>-latest.zip.sha256`의 일치하는 SHA로 재개한다. 이때 GPU 실행기도 같은 복구 커밋에서 실행 잠금을 얻고 추가분과 경쟁 구간을 다시 확인한다. 로그만 남고 첫 백업 전에 종료된 실행은 같은 ID로 다시 시작할 수 있다. 실행 잠금과 기존 ZIP을 먼저 검사한다. 원본 v1.1 TAR·F1 ZIP·v1.2 ZIP 해시는 노트북에 고정돼 있다. 원본에서 v1.2 입력 ZIP을 다시 만들 때는 아래처럼 파일명 순서와 ZIP 메타데이터를 고정한다. `ADDON`은 배포 원본 폴더이며 생성된 `ready_*` 폴더를 포함하지 않는다.

```bash
python - "$ADDON" <<'PY'
from pathlib import Path
from sys import argv
from zipfile import ZipFile, ZipInfo
root = Path(argv[1])
with ZipFile("RoadEye-night-v12.zip", "x") as z:
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and (rel.parts[0] in {"images", "labels"} or
                            (len(rel.parts) == 1 and p.name in {
                                "ROLE2_NIGHT_ADDON_V1_2.md", "manifest_additions.csv",
                                "prepare.py", "release_summary.json", "scene_additions.json"})):
            z.writestr(ZipInfo(rel.as_posix()), p.read_bytes())
PY
shasum -a 256 RoadEye-night-v12.zip
```
