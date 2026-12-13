# macOS에서 RoadEye 차선 추가학습

[V3 데이터와 학습 결과](field-report/training.md) · [평가 보고서](field-report/README.md)

`scripts/train_lane_local.py`는 `datasets/training/*/manifest.jsonl`과 `datasets/validation/*/manifest.jsonl`에 기록된 원본 PNG와 JSON을 사용합니다. 기존 V3 변환기로 앵커를 계산하고, 각 배치에서 이미지 파일을 직접 열어 학습합니다. TAR 생성이나 중간 이미지 변환은 필요하지 않습니다.

저장소 루트에서 소량으로 먼저 실행합니다.

```sh
.venv/bin/python scripts/train_lane_local.py \
  --device auto --limit 4 --run-dir runs/lane-local-smoke
```

`--limit`은 분할별로 검사하는 원본 후보 수입니다. `--device auto`는 PyTorch에서 MPS를 사용할 수 있으면 Apple GPU를, 그 외에는 CPU를 선택합니다. 실행 로그 첫 줄에 선택한 장치가 나옵니다. `--device mps`로 GPU 사용을 필수로 지정할 수 있습니다.

전체 데이터에서 실행하려면 후보 제한을 빼고 실행 폴더와 epoch 수를 지정합니다. 시작 가중치 기본값은 `weights/lane_original/culane_res18.pth`입니다.

```sh
.venv/bin/python scripts/train_lane_local.py \
  --device mps --epochs 3 --batch-size 4 --run-dir runs/lane-local-v3
```

CLI의 기본 배치 크기는 1입니다. 위 예시는 V3 체크포인트에 기록된 배치 4를 사용합니다. 정밀도 기본값은 FP32입니다. MPS의 기본 설정은 이미지 로딩 워커 4개와 fused SGD입니다. `--sgd single`로 기존 SGD 구현을 선택할 수 있습니다. `--precision bf16`은 MPS 학습 연산에 BF16 혼합 정밀도를 적용합니다. 모델과 옵티마이저 가중치는 FP32로 보관하고 검증도 FP32로 진행합니다.

`--freeze-backbone`을 처음부터 사용하면 ResNet 백본을 고정하고 나머지 층을 학습할 수 있습니다. 재개 시에는 처음 정한 학습률, 시드, 백본 고정 여부, 데이터 후보 제한을 그대로 사용합니다. 배치 크기를 바꾸려면 `--allow-batch-size-change`를 함께 지정합니다. 저장된 이미지 위치부터 이어지며, 옵티마이저 업데이트당 사용하는 이미지 수가 달라집니다. `--epochs`에는 총 목표 횟수를 지정합니다.

```sh
.venv/bin/python scripts/train_lane_local.py \
  --device mps --epochs 3 --batch-size 4 --run-dir runs/lane-local-v3 --resume
```

실제 학습 전에 데이터와 가중치만 준비하려면 실행 명령에 `--prepare-only`를 추가합니다. 원본 파일과 V3 앵커를 확인해 `dataset-index.pt`에 인덱스만 저장하고, 모델·옵티마이저와 첫 이미지 배치를 확인한 뒤 `Ready`를 표시합니다. 이어서 `--prepare-only`를 뺀 같은 명령으로 실행하면 검증된 인덱스를 재사용합니다. 원본 파일이나 매니페스트가 바뀌면 인덱스를 다시 만듭니다.

실행 폴더의 `latest.pt`에는 모델, 옵티마이저와 재개 위치가 들어갑니다. 기본 중간 저장 간격은 5,000스텝이며, 각 epoch가 끝날 때도 저장합니다. `--save-every`로 스텝 간격을 바꾸거나, `--save-minutes`로 시간 기준 저장을 선택할 수 있습니다. `--save-every 0`은 주기 저장을 끕니다.

터미널에서 **Ctrl+C**를 한 번 누르면 현재 배치의 가중치 업데이트를 마치고 `latest.pt`를 한 번 저장한 뒤 종료합니다. 같은 위치의 체크포인트가 이미 있으면 그 파일을 사용합니다. 터미널 프롬프트가 돌아오면 기존 명령에 `--resume`을 붙여 이어갈 수 있습니다. 모델을 불러오기 전 데이터 검사 중에 중단하면 기존 체크포인트를 보존합니다.

`best.pt`에는 검증 손실이 가장 낮은 모델 가중치가, `history.json`에는 초기 및 epoch별 손실이 기록됩니다. `dataset-report.json`에는 분할별 선택·제외 통계가 있습니다.

## 앱에서 학습 결과 사용하기

`best.pt`를 모델과 설정의 식별값과 함께 보관합니다. 차로 모듈은 ONNX 또는 컴파일된 Core ML을 사용합니다. ONNX는 UFLDv2 모델의 입력 `images`(`float32`, 1×3×320×1600)과 출력 `loc_row`, `loc_col`, `exist_row`, `exist_col`을 유지합니다. 내보내기와 출력 검증의 예시는 [Kaggle 노트북 마지막 절](../../notebooks/lane/train-kaggle.ipynb), 앱에서 사용할 파일 경로는 [차로 설치 안내](../../src/roadeye/lane/README.md)에 있습니다.

새 가중치를 평가할 때는 별도 TOML에서 ONNX 경로를 적고 지원 장치를 명시합니다. 컴파일된 기본 모델을 함께 배치하는 경우 같은 체크포인트로 변환하고 해시를 기록합니다. [세 가중치와 해시](field-report/training.md#4-추론-파일-식별)
