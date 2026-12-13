# 2차 주야간 통합 모델의 설치 및 고정 시험 결과

| 자료 | SHA-256 |
| --- | --- |
| [배포 모델 ZIP](https://drive.google.com/drive/folders/1TuULLUF4Bx3X3yGrI5dLY0JCsX3ziLYf?usp=drive_link) | `2205bf49c9af59162337ef24dc920194522fa50f9d2d593bd101f770104ca328` |
| [통합 검증용 영상·JSONL ZIP](https://drive.google.com/file/d/1JQo9400jCI8BIjTv_26tpTbC9IGSNQ5k/view?usp=drive_link) | `98e1f7084198eb0a6781330efecf15e4964d56bb3121c7154456bad812f39a9e` |

원본 프레임을 포함한 HTML 보고서, 클래스별 지표 CSV와 배포 검증 기록은 Drive에서 내려받을 수 있다. [HTML 비교 보고서](https://drive.google.com/file/d/1Qq30nDeH7anTBZNTZmx2yZf8TgcBwqN9/view?usp=drive_link) · [공유 폴더](https://drive.google.com/drive/folders/1BBlHcw3wGh3FabKY9ssnsJZSGUxk6bOF)

## 설치와 실행

두 ZIP을 `~/Downloads`에 저장한 뒤 저장소 루트에서 실행한다. 탐지기를 시작할 때는 한 커밋에서 체크아웃한 설정 파일 전체를 사용하고, 로딩이 끝날 때까지 해당 체크아웃의 브랜치와 설정을 고정한다. 기존 가상 환경을 사용 중이라면 설치 명령부터 실행한다. 모델 ZIP 안의 실행 코드는 별도 폴더에서 재현할 때 사용할 수 있다.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'

MODEL_ZIP="$HOME/Downloads/RoadEye_2차_탐지모듈_최종검증포함.zip"
CLIPS_ZIP="$HOME/Downloads/RoadEye_Task4_Phase2_Clips.zip"
printf '%s  %s\n' \
  2205bf49c9af59162337ef24dc920194522fa50f9d2d593bd101f770104ca328 "$MODEL_ZIP" \
  98e1f7084198eb0a6781330efecf15e4964d56bb3121c7154456bad812f39a9e "$CLIPS_ZIP" \
  | shasum -a 256 -c - && \
  unzip -n "$MODEL_ZIP" 'weights/*' -d . && \
  mkdir -p runs/phase2 && \
  RUN_DIR=$(mktemp -d "$PWD/runs/phase2/check.XXXXXX") && \
  unzip "$CLIPS_ZIP" -d "$RUN_DIR"
```

해시 검사와 압축 풀기가 모두 성공하면 같은 셸에서 다음 명령을 실행한다. 체크포인트 6개와 조명 분류 파라미터는 실행 시 각각의 설정에 기록된 SHA-256으로 검증한다. Ultralytics가 처음 실행될 때 설정을 만드는 메시지는 JSONL과 분리한다.

```sh
SAMPLE="$RUN_DIR/RoadEye_Task4_Phase2_Clips/02_night_pedestrian_input.mp4"
python -c 'import ultralytics' &&
python -m roadeye.detection.example \
  --config configs/detection-candidate-night-v2.json \
  --video "$SAMPLE" --device mps > "$RUN_DIR/night.jsonl" &&
cmp "$RUN_DIR/night.jsonl" "$RUN_DIR/RoadEye_Task4_Phase2_Clips/02_night_pedestrian_detections.jsonl" &&
python -m unittest discover -s tests -v
```

`--device mps`는 Apple Silicon에서 검증하였다. 위 `cmp`는 같은 MPS 환경에서 생성한 기준 JSONL과 비교한다. CPU에서는 `--device cpu`를 지정하거나 장치 옵션을 생략하고, 같은 CPU 환경에서 전달 ZIP으로 생성한 JSONL을 비교 대상으로 사용한다. 기존 탐지 전용 CLI의 기본값은 `configs/detection.toml`의 YOLO11n이며 F1은 기존 `--config configs/detection-final.toml`로 선택한다. Python에서는 `ObjectDetector(load_config(path))`로 기존 TOML 설정을 계속 사용할 수 있다. 2차 설정을 Python에서 읽을 때는 `roadeye.detection.candidate.load_detector(path)`를 사용하고 프레임마다 `detect(frame_bgr)`를 호출한다.

통합 검증 시에는 ZIP의 `*_input.mp4`를 입력하고, 같은 이름의 `*_detections.jsonl`을 0부터 시작하는 `frame_index`로 연결해 `*_preview.mp4`와 비교한다. JSONL의 `bbox_xyxy`는 입력 프레임의 원본 픽셀 좌표이다.

| 확인할 입력 | 프레임 | 확인할 구간 |
| --- | ---: | --- |
| `01_vehicle_approach_input.mp4` | 31 | 0–2.0초 · 중앙 오른쪽 흰 트럭 |
| `02_night_pedestrian_input.mp4` | 36 | 0–2.0초 · 오른쪽에서 화면 중앙 쪽으로 들어오는 보행자 |
| `03_motorcycle_input.mp4` | 72 | 0–1.5초 · 왼쪽에서 들어와 방향을 트는 오토바이 |

## 가중치 해시 불일치 시 복구 절차

설치 명령의 `unzip -n`은 이미 있는 가중치를 보존한다. 탐지기가 해시 불일치로 중단되면 오류 메시지에서 해당 파일을 확인한다. 아래는 `weights/f1-best.pt`를 복구하는 예이다. 위에서 해시를 확인한 모델 ZIP을 사용하고, 다른 파일에서 오류가 났다면 해당 파일명과 설정의 SHA-256을 지정한다.

```sh
WEIGHT=weights/f1-best.pt
EXPECTED=ef9ef3f8cfa6105bbad0d02304937b185535402385c396a8566521334189ae60
if ! printf '%s  %s\n' "$EXPECTED" "$WEIGHT" | shasum -a 256 -c -; then
  REPAIR_DIR=$(mktemp -d "$PWD/weights/repair.XXXXXX") &&
  unzip "$MODEL_ZIP" "$WEIGHT" -d "$REPAIR_DIR" &&
  printf '%s  %s\n' "$EXPECTED" "$REPAIR_DIR/$WEIGHT" | shasum -a 256 -c - &&
  cp -p "$WEIGHT" "$REPAIR_DIR/original" &&
  mv "$REPAIR_DIR/$WEIGHT" "$WEIGHT"
fi
```

교체가 성공하면 기존 파일은 `$REPAIR_DIR/original`에 있다. 위의 샘플 실행 명령으로 다시 확인한다.

## 기준 모델 YOLO11n과 2차 통합 모델의 성능 비교

고정 시험 이미지 520장(주간 360장, 야간 160장)은 주행 장면 13개와 정답 객체 2,067개로 구성된다. 두 모델에 동일한 이미지, 정답, 클래스 정의와 COCO 평가기를 적용하였다. 기준 모델 B0는 COCO로 사전 학습한 YOLO11n으로, 입력 크기 640, NMS IoU 0.70, 신뢰도 임계값 0.25로 설정하였다. 2차 모델은 배포 ZIP과 `configs/detection-candidate-night-v2.json`을 사용하여 CPU에서 실행하였다. AP는 점수 하한 0.001에서 수집한 예측으로 계산하고, 정탐·오탐·미탐은 각 모델의 운영 임계값에서 IoU 0.50을 적용하여 집계하였다.

| 지표 | 기본 YOLO11n (B0) | RoadEye 2차 |
| --- | ---: | ---: |
| 전체 mAP50 | 31.12% | 56.61% |
| 전체 mAP50–95 | 18.69% | 36.61% |
| 전체 정탐 | 1,312 | 1,383 |
| 전체 오탐 | 949 | 422 |
| 전체 미탐 | 755 | 684 |
| 주간 차량 정탐 | 1,051 | 860 |
| 주간 차량 오탐 | 620 | 48 |
| 주간 차량 미탐 | 140 | 331 |

주간 차량 정답 1,191개에 대한 재현율은 YOLO11n의 88.25%에서 2차 모델의 72.21%로 하락하였다. 야간 이륜차 정답 8개는 단일 장면에서 관측되었다. 동일한 객체가 여러 프레임에 걸쳐 등장한 경우 프레임별로 집계하였다. [배포 ZIP 기준 비교 보고서](https://drive.google.com/file/d/1Qq30nDeH7anTBZNTZmx2yZf8TgcBwqN9/view?usp=drive_link)

클래스별 임계값을 통과한 최종 탐지 후보는 최대 300개로 제한한다. 야간에는 다른 클래스에서 유지한 검출 수를 300개에서 뺀 나머지 범위에서 이륜차 후보를 선정한다. 고정 시험 520장에서 배포 ZIP과 수정본의 운영 출력 및 AP 산출용 출력은 모두 일치하였다. 다만 후보가 300개를 초과하는 장면에서는 기존 배포본에서 누락된 검출이 유지될 수 있다.

M4 Pro에서 주간·야간 병렬 탐지 및 872×672 입력 크기를 사용하는 방법은 [Core ML 실행 안내](coreml.md)를 참고한다.
