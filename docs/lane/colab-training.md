# RoadEye 차선 데이터 변환과 Colab 학습

학습 코드와 실행 설정은 [train-colab.ipynb](../../notebooks/lane/train-colab.ipynb)에 있다. 로컬에서 데이터를 변환해 검증한 뒤 Colab에서 학습한다. 아래 표에는 기존 V1 및 V2 생성 기록을 보존했다. 현재 변환기는 `label_conversion_version: 3`인 V3 데이터셋을 생성한다.

로컬 V3 학습은 [macOS 차선 추가학습](local-training.md)을 참고한다. Kaggle의 V2와 macOS의 V3에서 기록한 실험 조건과 손실은 [학습 이력](field-report/training.md)에 정리했다.

## 1. 생성한 데이터와 변환 기준

| 변환 버전 | 분할 및 원본 묶음 | 후보 | 최종 사용 | TAR 용량 |
| --- | --- | ---: | ---: | ---: |
| V1 | 학습 `T1·T3·T5·T7·T9` | 79,595 | 70,631 | 16개 · 40.15 GiB |
| V1 | 검증 `V1` | 18,790 | 9,395 | 9개 · 22.24 GiB |
| V2 | 학습 `T1·T3·T5·T7·T9` | 79,595 | 76,084 | 17개 · 43.74 GiB |
| V2 | 검증 `V1` | 18,790 | 9,395 | 9개 · 22.33 GiB |

두 버전 모두 학습 이미지는 원본 해상도(`1920×1080`)의 JPG(품질 95, 4:4:4)로 저장하고, 검증 이미지는 원본 PNG(`1920×1200`)를 재인코딩 없이 보관한다. 전체 TAR 용량은 V1 **62.39 GiB**, V2 **66.07 GiB**다. 소량 시험에 쓰는 첫 학습 TAR와 첫 검증 TAR를 합하면 V1은 약 **5.18 GiB**, V2는 약 **5.22 GiB**다. Drive에는 가중치와 재개 체크포인트를 저장할 공간도 확보한다.

- **원본 유지.** 변환기는 `train-assets/`의 매니페스트, PNG와 JSON을 읽고, 소스와 별도의 출력 경로에 TAR만 생성한다. 사용한 각 원본 이미지의 SHA-256을 매니페스트와 대조한다.
- **검수와 앵커.** 카메라 표기 `C`, 이미지 파일명과 ID, PNG 헤더와 라벨 크기, 차선 카테고리 370–375를 대조한다. 기존 V1 변환은 원본 높이 85% 지점에서 차량 중앙을 기준으로 차선을 정렬해 `outer_left, ego_left, ego_right, outer_right` 슬롯에 배정했다. 그 높이에서 차선을 찾지 못한 프레임은 제외했다. V2는 두 경계가 함께 보이는 여러 높이에서 좌우 순서와 차로 폭을 확인해 슬롯을 배정한다. 두 버전 모두 관측되지 않은 위치 앵커에 `-1`을 기록하고, PNG 마스크는 배경 0과 슬롯 1–4를 사용한다. 슬롯이 교차하는 프레임은 제외한다. 무차선 프레임을 음성 표본으로 사용하려면 사람이 차선이 없음을 확인해야 한다.
- **중복 제거와 검증 표본 추출.** 학습 후보에서 이미지 해시가 같고 변환 라벨이 서로 다른 항목은 제외한다. 검증 후보에서 학습 이미지와 SHA-256이 같은 항목도 제외한다. 검사를 통과한 검증 후보는 V1 변환에서 16,881장, V2 변환에서 18,346장이며, 각각 9,395장을 뽑았다. 도로 코드·시간대·날씨·교통 흐름 조합별로 비례 할당하고, 고정 시드 `71258`과 이미지 해시를 사용해 선택했다. 동일 주행의 연속 프레임이 학습과 검증에 함께 들어가는지는 주행 시퀀스 ID를 확보한 뒤 확인해야 한다.
- **구성.** 각 TAR는 `images/`, `masks/`, `labels.jsonl`을 포함한다. `labels.jsonl`에는 원본 출처, 해상도, 차선 폴리라인, 행·열 앵커가 담긴다. 외부의 `dataset.json`은 분할별 TAR의 파일명·크기·SHA-256·표본 수를 지정한다. `report.json`과 `exclusions.jsonl`에서 통계와 개별 제외 사유를 확인할 수 있다. `.receipt.json`은 로컬 재생성 시 완료된 묶음을 확인하는 데 사용한다.

V3는 V2 슬롯 배정과 검토한 다섯 프레임의 슬롯 보정을 적용한다. 배정된 네 슬롯에 대해서 원본 하단 구간의 기울기 변화를 적합하고, 그 영향이 거리와 함께 줄도록 연장한다. 연장 구간은 이미지 최하단이나 좌우 화면 경계에서 끝난다. 연장이 슬롯 교차를 만들면 기존 관측 라벨과 교차하지 않는 연장만 사용한다. 채택한 연장 구간은 행·열 앵커, `lanes` 폴리라인과 PNG 마스크에 모두 반영된다.

### 압축을 푼 원본으로 V3 데이터 만들기

기존 데이터셋을 쓸 때는 이 작업을 건너뛴다. `roadeye/`와 압축을 푼 `train-assets/`가 나란히 있는 프로젝트 최상위에서 실행한다. 변환에는 NumPy, Pillow, OpenCV가 필요하며, 이 패키지가 설치된 기존 `roadeye/.venv`를 사용한다.

```bash
roadeye/.venv/bin/python roadeye/scripts/prepare_lane_colab.py \
  --source train-assets --output colab-lane-dataset-v3
```

동일한 입력으로 중단된 변환을 이어가려면 같은 명령을 다시 실행한다. 코드나 이미지 인코더 버전을 바꿔 비교하려면 새 출력 폴더를 지정한다. 소량 변환 테스트는 새 폴더를 지정하고 `--limit 200`을 붙인다. `--output`에는 `train-assets/`와 다른 폴더를 지정한다.

V2 및 V3 TAR의 `labels.jsonl`에는 `row_presence`와 `col_presence`가 들어 있다. 변환기는 유효한 위치 앵커를 `1`, 미확인 앵커를 `-1`로 기록한다. V3에서 유효한 앵커에는 채택한 연장 좌표도 포함한다. 노트북은 `dataset.json`의 `anchor_presence_version`으로 내장 라벨을 인식한다. 자동 생성한 내장 라벨로 학습할 때는 위치 손실만 사용한다. V1 데이터나 외부 검수 라벨(`REVIEWED_LABELS`)을 사용하면 위치 손실과 존재 여부 손실을 함께 계산한다.

이번 산출물은 Python 3.14.6, NumPy 2.5.5, Pillow 13.0.0, OpenCV 5.1.0.95로 만들었다. 다른 인코더 버전에서 생성한 JPG와 마스크는 같은 좌표와 선택 목록을 사용해도 파일 해시가 달라질 수 있으므로 새로 생성한 TAR와 그 실행의 `dataset.json`을 함께 사용한다.

## 2. Drive에 넣을 파일

먼저 AI Hub 71258의 다운로드 승인 조건에서 Drive 저장 및 Colab 처리가 허용되는지 확인한다. 업로드한 파일은 비공개로 관리한다. [AI Hub 71258](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&dataSetSn=71258&topMenu=100) · [AI Hub 다운로드 가이드 2쪽](https://aihub.or.kr/static/pdf/aihubshell_%EA%B0%80%EC%9D%B4%EB%93%9C.pdf#page=2)

1. Drive의 **내 드라이브** 아래에 `RoadEyeLane/dataset`과 `RoadEyeLane/weights`를 만든다.
2. 사용할 데이터셋 폴더에서 `dataset.json`과 그 폴더의 TAR를 가져와 Drive의 같은 `dataset/` 폴더에 올린다. 소량 시험은 `training-001.tar`와 `validation-001.tar` 두 개만 올리면 된다. 전체 학습으로 넘어갈 때 나머지 TAR를 올린다. Colab은 TAR를 직접 읽는다. `report.json`, `exclusions.jsonl`, `.receipt.json`은 로컬에서 검수·재생성할 때 쓰는 파일이다.
3. 공개 UFLDv2 **CULane ResNet18 PyTorch 체크포인트**를 내려받아 `weights/culane_res18.pth`로 올린다. 노트북은 초기 파일의 SHA-256을 실행에 기록하고 백본과 예측층을 모두 로드한다. [공개 culane_res18.pth](https://drive.google.com/file/d/1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W/view)
4. Colab에서 **파일 → 노트 업로드**를 선택해 [train-colab.ipynb](../../notebooks/lane/train-colab.ipynb)를 연다. 기본 경로와 다르게 저장했다면 첫 코드 셀의 `PROJECT`, `DATASET`, `INITIAL_WEIGHTS`를 맞춘다.

```text
MyDrive/RoadEyeLane/
├── dataset/
│   ├── dataset.json
│   ├── training-001.tar
│   ├── validation-001.tar
│   └── … 전체 학습 시 dataset.json에 나열된 나머지 TAR
├── weights/
│   └── culane_res18.pth
└── runs/                         학습 시작 시 생성
```

Drive에는 업로드할 TAR와 가중치·체크포인트에 필요한 여유를 둔다. 기본 무료 Drive의 공유 한도는 15 GB이고, 소량 시험은 위 두 TAR와 체크포인트만 보관하면 전량을 올리기 전에 실행할 수 있다. Colab은 학습 중 TAR 한 개만 검증해 `/content`로 복사하고 사용한 임시 사본을 삭제한다. [Google Drive 저장 한도](https://support.google.com/drive/answer/2375123?hl=ko)

## 3. GPU 소량 시험과 전체 학습

1. Colab에서 **런타임 → 런타임 유형 변경 → T4 GPU**를 선택한다. 무료 할당 상황에 따라 재시도가 필요할 수 있다. 첫 셀은 CUDA가 없으면 중단하고, CUDA 행렬 연산을 실행한 뒤 `nvidia-smi`로 GPU 모델과 드라이버를 출력한다. [Colab 사용 한도](https://research.google.com/colaboratory/faq.html#resource-limits)
2. 기본값 `SMOKE = True`, `RUN_NAME = "lane-smoke-v2"`로 위에서부터 실행한다. 첫 학습 묶음에서 최대 2천 장, 첫 검증 묶음에서 최대 300장으로 1 epoch를 시험한다. 학습 로그에 **`CUDA 가중치 업데이트 확인`**이 출력되는지 본다. 이 메시지는 모델·입력·손실·출력·그래디언트가 CUDA에 있고, 옵티마이저가 실제 가중치를 변경했을 때 출력된다. 같은 검증 정보는 `runs/<실행 이름>/gpu-verification.json`에 남는다.
3. 첫 학습 업데이트 전에 초기 가중치의 validation loss를 같은 검증 목록에서 측정해 `baseline.json`에 기록한다. 같은 실행을 재개할 때는 저장된 값을 사용한다. 로그에는 배치·묶음·epoch별 loss와 학습률이 표시되며, 각 epoch의 초기값 대비 차이도 `history.json`에 저장된다. 차이가 음수이면 초기 가중치보다 loss가 낮아진 것이다. GPU 메모리가 부족하면 새 실행 이름으로 `BATCH_SIZE`를 4에서 2나 1로 줄인다. FP16에서 loss가 불안정하면 새 이름으로 `AMP = False`를 사용해 비교한다.
4. 소량 시험을 확인하면 나머지 TAR를 올린다. `SMOKE = False`, `RUN_NAME = "lane-full-v2"`로 바꾸고 노트북을 위에서부터 다시 실행한다. 기본은 최대 5 epoch다. 검증 세트 9,395장의 손실이 기록된 최저값보다 `MIN_DELTA = 0.001`을 초과해 낮아지면 개선으로 기록하고 가중치를 따로 저장한다. 개선이 `PATIENCE = 2` epoch 연속 없으면 학습을 종료한다.
5. 런타임이 끊기면 GPU를 다시 선택하고 동일한 데이터·옵션·실행 이름으로 위에서부터 실행한다. `latest.pt`에 기록된 epoch·묶음·표본 위치와 옵티마이저·스케줄러·FP16 상태부터 복구하며, 최신 파일을 읽을 수 없으면 `previous.pt`를 시도한다. 완료한 묶음 경계와 약 30분 간격으로 저장한 지점부터 다시 시작한다. 설정이 달라졌으면 새 이름을 사용한다.

### 결과 확인과 ONNX 반영

`VISUALIZE = True`가 기본값이다. 각 epoch가 끝나면 Colab 셀에 차트와 비교 이미지가 표시되고 `runs/<실행 이름>/visuals/`에도 저장된다.

- `loss.png`에는 epoch별 train·validation loss, 초기 모델의 validation loss, 선택된 epoch와 조기 종료 지점이 표시된다.
- `epoch-XX.png`에는 같은 검증 프레임의 정답·초기 모델·해당 epoch 모델의 차선이 나란히 표시된다. 첫 Validation 묶음에서 주간·야간·커브·합류·날씨를 고려해 최대 8장을 고른다. `preview-samples.json`에 표본 ID가 기록되므로 소량 시험, 전체 학습, 런타임 재시작에서도 같은 장면을 비교할 수 있다. 소량 시험의 loss는 기존대로 첫 300장으로 계산한다.
- 시각화를 끄려면 첫 코드 셀의 `VISUALIZE = False`로 설정한다. 실행 이름과 학습 설정이 같으면 기존 체크포인트에서 재개할 수 있다.

`runs/<실행 이름>/`에서 epoch별 `history.json`, 최신·직전 재개 파일, 개선된 epoch의 `best-epoch-XX.pt`를 확인한다. 검증 손실을 기준으로 고른 가중치를 ONNX로 변환하려면 마지막 셀에서 `EXPORT_ONNX = True`로 바꾼 뒤 셀을 실행한다. 모델은 FP32로 내보내며 네 출력의 이름·형상·자료형을 검사한다. ONNX Runtime과 PyTorch의 출력 차이가 허용 오차 안에 있으면 `roadeye-lane.onnx`를 Drive에 저장한다. 학습 중에는 검증 손실로 체크포인트를 고르고, 모델 채택 전에는 같은 원본 `V1` 검증 PNG와 팀 영상에서 경로 IoU와 오생성률을 공개 모델과 비교한다.
