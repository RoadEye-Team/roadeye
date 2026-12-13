# 이슈 18 · YOLO11n 기반 F1 모델의 본학습 및 검증

공식 `yolo11n.pt`를 초기 가중치로 사용하고 `aihub597-road-objects-v1.1`의 이미지 1,960장을 학습에, 520장을 검증에 사용하였다. 입력 크기 640, 배치 크기 8, 최대 30에폭, 조기 종료 기준(patience) 10, 난수 시드 0으로 설정하였다. 검증 결과의 클래스 순서는 차량·보행자·이륜차·자전거이며 [이슈 16의 데이터 인수 기록](issue-16.md)을 따른다.

## 실험 재현에 필요한 코드와 자료

보고된 F1 가중치와 지표를 재현할 때는 원래 학습 커밋 `e4748b29058dbf0bb7ee5994d0cda91de83e0a86`을 사용한다. 새 학습과 기존 백업을 이용한 학습 재개 및 결과 복구에는 아래 Colab 노트북에 고정된 수정 커밋 `77b31cee9cde055f2b8889716a11f48903a1ee8c`을 사용한다. [구현 PR #27](https://github.com/RoadEye-Team/roadeye/pull/27)

```bash
git clone --branch exp/18-yolo11n-finetuning https://github.com/RoadEye-Team/roadeye.git
cd roadeye
git checkout --detach e4748b29058dbf0bb7ee5994d0cda91de83e0a86
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m roadeye.detection.finetune --help
```

팀 공유 자료에서 #16의 데이터 TAR 또는 같은 v1.1 생성본과 `role1_data_release_v1_1.zip`을 받는다. TAR SHA-256은 `a1830c16e32f44414fd78da6fbd4020799e6702df8a371bf5f9024317fbe3fe7`, 데이터 `manifest.csv` SHA-256은 `6763cea94e2e0428131268292c0f08692953f28eebc4f52da5be022babbdf502`다. 전자는 #16에 이미 올린 TAR에 적용된다. 공식 초기 가중치의 취득 명령과 SHA-256은 [README](../../../README.md#객체-탐지-개발-환경)에 있다. F1 가중치는 완료된 실행 ID의 `final.zip`에 들어 있으며 평가자가 받으려면 팀 공유 위치에서 해당 ZIP의 읽기 권한이 필요하다.

| 평가 항목 | 확인할 근거 |
| --- | --- |
| 입력과 실행 버전 | `run.json`의 `source`, `release`, `manifest_sha256`, `initial_weights_sha256`, `training`, `images`, `environment` |
| 학습 조건과 완료 상태 | `train/args.yaml`의 전체 옵션, `run.json`의 `completed_epochs`, `best_epoch`, `status`, `elapsed_seconds` |
| 학습 곡선과 수치 | `train/results.csv`의 `epoch`와 `metrics/…(B)`, 이를 그린 `train/results.png`. 완료 실행의 보고서에는 같은 CSV의 행과 실행 ID를 표시한다. |
| 최종 검증과 탐지 로딩 | `run.json`의 `best_val_classes`, `checkpoint_sha256`, Mac에서 실행한 `example` 출력 |

Task 3의 예비 학습 2에폭과 Task 5의 에폭별 성능 곡선은 Ultralytics 검증 결과이다. Task 4의 기준 모델 B0는 이슈 17의 COCOeval로 평가하였다. 두 평가 방식의 차이를 고려하여 이슈 19에서는 공통 평가기로 B0와 F1의 성능을 다시 비교하였다.

## Colab 실행

1. [F1 노트북](../../../notebooks/issue-18-colab.ipynb)을 연다. 새 학습과 미완료 백업의 재개에는 GPU 런타임을, 이미 생성된 완료 ZIP의 회수에는 CPU 또는 GPU 런타임을 사용한다.
2. `SOURCE_COMMIT`은 위 수정 커밋을 기본값으로 사용한다. 원래 F1 중간 백업을 재개할 때도 이 값을 유지한다. 원격에서 읽을 수 있는 커밋은 노트북이 직접 받는다. 로컬 커밋으로 실행할 경우 `git bundle create RoadEye-issue18-source.bundle exp/18-yolo11n-finetuning`으로 소스만 묶고 `SOURCE_BUNDLE`에 내 드라이브 상대경로를 지정한다.
3. 학습 또는 최종 검증에 필요한 데이터로 #16에서 이미 올린 `RoadEye-issue16-v1.1-78e706e-input.tar`를 사용한다. 동일 자료가 내 드라이브의 다른 경로에 있으면 `DATA_ARCHIVE`를 바꾼다. TAR에는 `road_objects_v1_1` 데이터, 인수 ZIP, 공식 가중치가 들어 있다. 파일을 다시 만들어야 할 경우 [이슈 16의 아카이브 절차](issue-16.md#colab에서-재현하기)를 사용하고 새 아카이브 SHA-256을 `DATA_SHA256`에 넣는다.
4. 새 학습은 `RESUME_BACKUP`과 `RESUME_SHA256`을 비우고 위에서부터 실행한다. `dataset_intake`가 Colab 경로에 맞는 보고서를 생성한다. 학습기는 SHA-256을 확인한 train·val 작업 사본만 읽는다. test는 데이터 인수 무결성 검사에만 사용한다.

노트북이 실행하는 학습 명령은 다음과 같다. 가중치는 [공식 `yolo11n.pt`와 해시](../../../README.md#객체-탐지-개발-환경)를 사용한다. `F1_OUTPUT`에는 본인만 쓸 수 있는 로컬 작업 디렉터리 아래의 아직 존재하지 않는 경로를 지정한다. 마지막 디렉터리 이름이 실행 ID다. 실행기는 복구한 가중치를 여기에서 다시 읽으므로 다른 사용자가 파일이나 상위 경로를 교체할 수 없는 위치를 사용한다. `F1_BACKUP_ROOT`는 작업 디스크와 분리된 영구 경로다.

```bash
python -u -m roadeye.detection.finetune \
  --dataset "$F1_DATASET" --intake "$F1_INTAKE" \
  --output "$F1_OUTPUT" --backup-root "$F1_BACKUP_ROOT" \
  --device cuda:0 --epochs 30 --patience 10 --batch 8 --seed 0
```

저장소의 `pyproject.toml`에 고정한 Ultralytics를 설치한다. GPU 이름, Python·torch·torchvision·Ultralytics·NumPy·OpenCV·CUDA 버전은 `run.json`에 들어 있다. seed를 고정하며 장비와 라이브러리 차이로 결과가 달라질 수 있다.

## 결과와 중단 복구

ZIP을 게시하기 전에 실행기는 로컬 원본의 SHA-256을 별도 파일에 저장한다. 해시 기록이 실패하면 기존 ZIP을 교체하지 않는다. Colab의 저장 위치는 `MyDrive/RoadEye-issue18-private-sha256/<run-id>/<segment>/`다. 예를 들어 27 epoch의 해시는 `0027-latest.zip.sha256`, 최종 결과의 해시는 `0027-final.zip.sha256`에 있다. ZIP 게시 직전에 중단되면 해시만 남을 수 있다. 그때는 이전 epoch의 기록 중 ZIP과 일치하는 값을 사용한다.

**해시 폴더와 상위 경로는 실행자만 수정할 수 있어야 한다.** 시작 전에 Drive 공유 권한을 확인한다. CLI의 기본 해시 폴더는 로컬 작업 경로 옆의 `roadeye-sha256`이다. 작업 디스크가 임시 저장소라면 `--digest-root`에 별도의 비공개 영구 경로를 지정한다. 화면이나 로그가 끊겨도 이 폴더에서 값을 찾을 수 있다.

복구 시 `RESUME_BACKUP`에는 내 드라이브 기준 ZIP 상대경로를, `RESUME_SHA256`에는 해당 ZIP 전체의 SHA-256을 넣는다. CLI는 `--resume "$F1_ZIP" --resume-sha256 "$F1_SHA256"`을 함께 받는다. 저장한 해시가 없으면 생성자에게 별도로 보관한 원본의 해시를 신뢰할 수 있는 경로로 받는다. 공유 ZIP을 다시 해시하거나 같은 폴더의 로그에서 복사하면 파일 교체를 감지할 수 없다. 생성자를 신뢰할 수 없거나 독립적으로 확인한 값이 없으면 복구하지 않는다.

노트북 사전 검사와 학습기는 각각 실행 잠금을 얻은 뒤 ZIP 해시를 확인하고 검증된 비공개 사본에서 기록과 가중치를 읽는다. CLI의 `--result-file`에는 최종 경로와 ZIP 해시(`archive_sha256`)를 남긴다. CLI로 받은 파일은 사용하기 전에 이 해시와 대조한다.

- `RoadEye-issue18-results/<run-id>/<segment>/latest.zip`에는 마지막으로 백업이 끝난 epoch의 `best.pt`, `last.pt`, `args.yaml`, `results.csv`, `run.json`과 당시 그림이 있다. 새 ZIP을 닫은 다음 기존 백업을 교체한다. `logs-*/train.log`에는 노트북이 받은 전체 콘솔 출력이 있다.
- 정상 종료와 조기 종료는 `final.zip`을 생성한다. 원본 CSV, `train/results.png`, 최종 검증의 클래스별 지표, 마지막 epoch와 best epoch, 가중치 해시를 같은 실행 ID로 남긴다. `status.json`에는 `completed`, `early_stopped`, `interrupted`, `failed` 등을 기록한다. 런타임이 즉시 사라지면 마지막 상태가 `running`일 수 있으므로 ZIP과 완료 epoch를 확인한다.
- 중단한 실행은 해당 epoch의 `latest.zip`과 해시를 지정해 새 런타임에서 재개한다. 중간 epoch의 백업은 깨끗한 동일 커밋 또는 호환성을 확인한 기존 배포 커밋(`e4748b2`, `721c732`, `5613310`, `06379dc`)에서 생성한 것을 사용한다. 데이터 버전, Ultralytics 버전, 장치 유형과 학습 설정은 백업과 일치해야 한다. CLI에서는 새 작업 위치에 동일한 실행 ID를 쓴다. 재개는 마지막으로 저장된 epoch의 optimizer·EMA·학습 상태와 기존 CSV를 이어받는다. 재개 구간의 CSV `time`은 해당 학습 프로세스에서 다시 시작하고 `run.json`은 누적 시간을 기록한다. 결과 ZIP의 optimizer가 제거된 가중치는 추론용으로 사용한다.
- 마지막 예정 epoch 또는 체크포인트의 patience 조건으로 조기 종료가 확인되면 수정된 실행기는 추가 학습 없이 같은 val 분할에서 best 가중치를 검증하고 곡선과 최종 ZIP을 생성한다. 원래 F1 커밋에서 만든 종료 백업도 이 경로를 사용한다. `run.json`의 `source`와 `environment`에는 학습 출처를, `finalized_by`에는 후처리에 사용한 코드와 환경을 기록한다. 중간 epoch는 현재 노트북에서 같은 run의 모든 구간을 확인한 뒤 재개한다. 새 구간에는 최초 학습 커밋(`initial_source`), 직전 백업의 커밋(`resumed_from.source`), 재개 실행 커밋(`source`)을 기록한다.
- 완료 ZIP 생성 직후 끊겼다면 원래 백업 루트에서 `final.zip`과 그 해시를 지정한다. `latest.zip`을 골랐는데 이미 완료된 구간이 있으면 실행기가 최종 ZIP 경로를 알리고 중단한다. 실행기가 기존 최종 ZIP의 무결성과 가중치 해시를 검사하고, ZIP 안의 기록으로 해당 구간의 `status.json`을 복구한다. 노트북은 Drive를 연결하고 고정된 복구 코드를 받은 직후 이 검사를 수행한다. 유효한 완료 ZIP이 있으면 GPU 확인, 학습 TAR 복사·해제, 데이터 인수 절차를 건너뛰고 해시를 재확인한 로컬 사본을 다운로드한다. 완료 ZIP이 없는 최신 epoch 백업은 학습 준비로 진행한다. 최종 ZIP이 여러 개이거나 무결성 검사가 실패하면 오류를 표시하고 중단한다.
- 백업 루트의 쓰기 권한도 실행자로 제한한다. 다른 구간의 기록은 중복 실행과 이전 epoch로의 복귀를 막는 데만 쓴다. 잘못된 파일이 추가되면 정상 백업의 재개도 차단될 수 있다. 이때는 원본을 보존하고 소유자가 각 구간의 해시와 실행 기록을 먼저 확인한다.
- 동일한 학습 실행에는 한 번에 하나의 런타임만 사용한다. 같은 백업 루트에서 이미 더 진행된 epoch가 있으면 이전 백업의 재개를 거절한다. CLI는 파일 잠금으로 동시 쓰기를 막는다. 서로 다른 Colab VM의 Drive 마운트 간에는 파일 잠금을 보장할 수 없으므로 이전 런타임을 종료한 뒤 새 런타임에서 재개한다.

## Mac에서 결과 가중치 확인

`F1_RESULT`는 `final.zip`을 푼 경로, `F1_DATASET`은 팀 공유 자료에서 받은 `road_objects_v1_1` 경로다. 아래 명령을 위의 고정 체크아웃에서 실행한다. 이 표본은 기준 신뢰도 0.25에서 Mac CPU·MPS 모두 차량 4건, 보행자 1건, 이륜차 1건을 반환했다.

```bash
best_sha=ef9ef3f8cfa6105bbad0d02304937b185535402385c396a8566521334189ae60
printf '%s  %s\n' "$best_sha" "$F1_RESULT/train/weights/best.pt" | shasum -a 256 -c -
cat > "$F1_RESULT/detection-f1.toml" <<EOF
weights = "train/weights/best.pt"
weights_sha256 = "$best_sha"
model_kind = "finetuned"
device = "cpu"
imgsz = 640
conf = 0.25
nms_iou = 0.7

[mapping]
version = "aihub597-road-objects-v1.1"
project_names = ["vehicle", "pedestrian", "motorcycle", "bicycle"]
EOF
sample=aihub597__bb_1_171001_two-wheeled-vehicle_198_156__133
python -m roadeye.detection.example --config "$F1_RESULT/detection-f1.toml" \
  --image "$F1_DATASET/images/train/$sample.png"
```

## Colab F1 결과

`f1-20261204T150600600080Z`는 2026-12-05 01:01:51 KST에 조기 종료했다. Tesla T4에서 공식 `yolo11n.pt`로 시작해 train 1,960장·val 520장을 사용하였다. 입력 640, 배치 8, seed 0, patience 10으로 27/30 epoch를 실행하였다. Ultralytics가 기록한 학습 시간은 0.828시간이고 입력 준비와 최종 검증을 포함한 실행기 시간은 3,071.88초다. [학습 종료 로그 발췌](logs/issue-18-f1-20261204T150600600080Z/training-log-excerpt.txt)

| Ultralytics 검증 CSV | mAP50 | mAP50–95 |
| --- | ---: | ---: |
| best epoch 17 | 0.47784 | 0.29019 |
| 마지막 epoch 27 | 0.45581 | 0.28313 |

[원본 CSV](logs/issue-18-f1-20261204T150600600080Z/results.csv) · [학습 곡선](logs/issue-18-f1-20261204T150600600080Z/results.png) · [클래스별 최종 검증, 장비와 실행 상태](logs/issue-18-f1-20261204T150600600080Z/run.json) · [전체 설정](logs/issue-18-f1-20261204T150600600080Z/args.yaml) · [실제 실행 명령](logs/issue-18-f1-20261204T150600600080Z/command.txt)

최종 가중치는 `MyDrive/RoadEye-issue18-results/f1-20261204T150600600080Z/f271f05170cf/final.zip`에서 받는다. 소유자의 Drive에서 해당 실행을 찾아 읽기 권한을 요청한다. 보관한 `final.zip`의 SHA-256은 `5d54df97e68f2bff426827f700954636f2db918f3b071f586c2ab707e7c46e2d`다. ZIP 안의 가중치 두 개와 실행 기록·옵션·CSV·곡선을 저장소의 F1 기록과 대조했다. [best.pt·last.pt SHA-256](logs/issue-18-f1-20261204T150600600080Z/weights.sha256)

Mac의 고정 커밋에서 `best.pt` 해시를 대조하고 공통 탐지 함수로 같은 train 표본을 읽었다. CPU 6건, MPS 6건에서 클래스 ID·이름, 원본 픽셀 경계와 입력 배열 보존을 확인하였다. [Mac 추론 근거](logs/issue-18-f1-20261204T150600600080Z/mac-inference.json)

## 학습 복구 검증과 이슈 19의 평가 조건

Mac M4 Pro에서 v1.1 표본 train 9장·val 9장으로 실행기를 확인하였다. MPS에서 첫 epoch 뒤 중단하고 백업을 복원해 두 번째 epoch까지 완료했다. 최종 ZIP과 작업 폴더의 CSV·곡선·설정·요약이 일치했다. 고정 커밋을 새 체크아웃에서 열어 테스트 41개와 학습 CLI를 검증하였다. 같은 체크아웃의 `roadeye.detection.example`로 연결 점검용 `best.pt`를 CPU·MPS에서 불러와 4종 ID 범위의 탐지 출력을 확인하였다. Colab에서 수집한 본학습 결과와 Mac의 F1 추론 결과는 위 실행 ID로 연결한다.

복구 수정본에서는 자동 테스트 46개가 통과했다. 같은 9장·9장 MPS 표본으로 중간 epoch 재개, 마지막 epoch 직후 중단, 조기 종료 직후 중단을 확인하였다. 두 종료 백업 모두 추가 학습 없이 4종 검증 지표·곡선·최종 ZIP을 생성했다. ZIP 생성 직후 상태 쓰기에 오류를 주입한 뒤 이전 백업으로 다시 실행했을 때 상태가 복구됐고 최종 ZIP의 SHA-256도 일치했다.

이전 복구 커밋(`5613310`)의 검증에서는 자동 테스트 48개가 통과했다. 원래 F1 커밋으로 Mac MPS 표본의 첫 epoch를 저장하고 수정 커밋에서 두 번째 epoch까지 이어서 실행하였다. 최종 ZIP은 한 개였고, 이전 백업을 다시 선택해도 같은 ZIP을 반환했다. 실제 Colab F1 결과의 로컬 사본으로 노트북의 모든 코드 셀을 실행하였다. Drive 마운트와 다운로드를 모의한 환경에서 GPU와 학습 TAR 없이 상태를 복구했고, 회수한 ZIP의 SHA-256이 원본과 일치했다.

ZIP 해시 검증을 적용한 노트북과 실행기(`77b31ce`)는 자동 테스트 59개를 통과했다. 위 네 배포본으로 각각 첫 epoch를 저장한 뒤 같은 MPS 표본에서 둘째 epoch까지 재개했다. 마지막 epoch와 조기 종료 백업은 추가 학습 없이 완료했다. Drive 연결과 다운로드를 모의한 환경에서 보관한 F1 완료 ZIP을 회수했고, 다운로드 직전에 공유 파일을 교체해도 검증된 사본이 유지됐다. 콘솔 출력 실패와 종료 신호 무시를 함께 재현했을 때 30초 뒤 학습 프로세스를 강제 종료·회수하고 종료 로그와 최초 오류를 보존했다.

이슈 19에서는 `best.pt`를 평가 가중치로 확정한 후 [#17 공통 평가](https://github.com/RoadEye-Team/roadeye/pull/25)로 동일한 검증 자료에서 B0와 비교한다. 학습 중 지표는 Ultralytics 검증 결과다. 희소 클래스는 적은 수의 장면에 의존하며 COCO `person`과 프로젝트 `pedestrian`의 정의에는 차이가 있다.
