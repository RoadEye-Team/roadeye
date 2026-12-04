# 이슈 16 · 데이터 인수와 예비 학습

`aihub597-road-objects-v1.1`의 PNG·YOLO TXT 3,000쌍을 인수 검사했다. Mac MPS에서 YOLO11n을 2 epoch 학습하고 새 체크포인트를 #15 탐지 함수로 확인했다. v1.1은 Mac에서 사용한다. [이슈 #16](https://github.com/RoadEye-Team/roadeye/issues/16) · [탐지 계약](../contract.md) · [탐지 함수 인수인계](issue-15.md)

## 데이터 인수 결과

| 분리 | 이미지 | 장면 | 차량 | 보행자 | 이륜차 | 자전거 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1,960 | 49 | 6,057 | 1,277 | 681 | 524 |
| val | 520 | 13 | 1,372 | 310 | 160 | 169 |
| test | 520 | 13 | 1,499 | 204 | 168 | 196 |

- 전달 ZIP의 82개 파일과 고정 selection·scene groups·classes 해시를 검증했다. 생성본의 `sample_id`, 원본 영상 ID·시퀀스 번호·장면·분리, 파일 대응, PNG 해시·크기, YOLO TXT 해시·좌표를 확인했다. 장면·영상 ID·이미지 해시의 분리 간 중복과 누락 라벨은 0건이다.
- 전달본의 `validate_release.py`를 원본 라벨 묶음 4개와 함께 실행했다. 전체 12,617개 박스의 원본 좌표 대조가 통과했고, 최대 역변환 오차는 약 0.000000096 px였다.
- train 5장의 원본 프레임에 정답 박스를 그려 네 클래스, 원거리 이륜차, 화면 가장자리에서 잘린 이륜차, 탑승자가 포함된 자전거 박스를 확인했다. 파일 인수 오류는 0건이다. 전방 여부·가림·미라벨·박스 의미는 전달자의 표본 검수 범위를 따른다. 네 클래스 순서는 차량, 보행자, 이륜차, 자전거다. 탑승자 전용 클래스 없이 원본 박스와 기존 보행자 라벨을 유지한다.
- 학습·평가는 `sample_id`로 연결한다. 원본 PNG의 `sequence_frame_number`와 MP4 디코딩 프레임의 시간 대응은 미확인이다. 영상 ID·프레임 순번·시각은 [통합 담당자 확인 전 임시 규격](../contract.md#통합-담당자-확인-전-임시-규격)을 사용한다. [AI Hub 교통사고 영상 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=597)

## Mac에서 재현하기

[README의 개발 환경과 공식 `yolo11n.pt`](../../../README.md#객체-탐지-개발-환경)를 준비한다. `ROADEYE_DATASET`은 생성 데이터가 들어 있는 Mac 작업 사본이다. 전달 ZIP만 받은 경우 ZIP의 `reports/ROLE2_HANDOFF_V1_1.md`에 있는 8개 원본 위치와 생성 명령을 이용한다. `ROADEYE_HANDOFF_ZIP`은 원본 전달 ZIP이다. 학습에서 Ultralytics가 작업 사본의 라벨 캐시를 생성한다.

```bash
export ROADEYE_DATASET=/path/to/road_objects_v1_1
export ROADEYE_HANDOFF_ZIP=/path/to/role1_data_release_v1_1.zip
export ROADEYE_RUN=runs/issue-16/reproduce-mps
export ROADEYE_SAMPLE=aihub597__bb_1_171001_two-wheeled-vehicle_198_156__133

mkdir -p "$ROADEYE_RUN"
python -m roadeye.detection.dataset_intake \
  --dataset "$ROADEYE_DATASET" --handoff-zip "$ROADEYE_HANDOFF_ZIP" \
  --sample-id "$ROADEYE_SAMPLE" --output "$ROADEYE_RUN/intake"

set -o pipefail
python -u -m roadeye.detection.smoke_train \
  --dataset "$ROADEYE_DATASET" --intake "$ROADEYE_RUN/intake/intake.json" \
  --output "$ROADEYE_RUN/smoke" --device mps --epochs 2 \
  2>&1 | tee "$ROADEYE_RUN/train.log"
```

기본값 `--epochs 1`은 연결 점검용이다. 재실행할 때 새 출력 폴더를 사용한다. 학습과 검증은 고정 train·val로 실행하며 test는 인수 검사에서만 읽는다.

아래 코드는 학습 결과의 SHA-256으로 `best.pt`를 확인한 뒤, #15 `ObjectDetector`를 CPU와 MPS에서 각각 실행한다.

```bash
export ROADEYE_CHECKPOINT_RUN="$ROADEYE_RUN/smoke"
python - <<'PY'
import json
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from roadeye.detection.config import load_config
from roadeye.detection.detector import ObjectDetector

run = Path(os.environ["ROADEYE_CHECKPOINT_RUN"])
sample_id = os.environ["ROADEYE_SAMPLE"]
image = Path(os.environ["ROADEYE_DATASET"]) / "images" / "train" / f"{sample_id}.png"
frame = cv2.imread(str(image))
if frame is None:
    raise OSError(f"cannot read image: {image}")
original = frame.copy()
height, width = frame.shape[:2]

digest = json.loads((run / "run.json").read_bytes())["checkpoint_sha256"]["best.pt"]
base = load_config(Path("configs/detection.toml"))
assert base.mapping is not None
mapping = replace(base.mapping, coco_to_project={})
result = {"sample_id": sample_id, "width": width, "height": height,
          "checkpoint_sha256": digest, "devices": {}}
for device in ("cpu", "mps"):
    config = replace(base, model_kind="finetuned", mapping=mapping, device=device,
                     weights=run / "train/weights/best.pt", weights_sha256=digest)
    detections = ObjectDetector(config).detect(frame)
    assert np.array_equal(frame, original)
    for item in detections:
        assert 0 <= item["class_id"] < len(mapping.project_names)
        assert item["class_name"] == mapping.project_names[item["class_id"]]
        x1, y1, x2, y2 = item["bbox_xyxy"]
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
    result["devices"][device] = {
        "counts": Counter(item["class_name"] for item in detections),
        "detections": detections,
    }
print(json.dumps(result, indent=2, ensure_ascii=False))
PY
```

## 예비학습 기록

Mac M4 Pro, Python 3.13.7, PyTorch 2.15.0, Ultralytics 8.4.226에서 2 epoch에 213.99초가 걸렸다. 입력 크기는 640, 배치 8, seed 0이었다. 마지막 epoch 검증에서 precision 0.52168, recall 0.43011, mAP50 0.39246, mAP50–95 0.22327이었다. 1280×720 train 표본 `aihub597__bb_1_171001_two-wheeled-vehicle_198_156__133`에서 새 `best.pt`로 추론했고, CPU와 MPS에서 각각 차량 4개와 이륜차 2개가 반환됐다. 클래스 ID·이름, 원본 픽셀 박스 경계, 입력 배열 보존도 확인했다. 예비학습 결과는 학습 연결 검증에 사용한다.

실행 기록은 Mac의 `runs/issue-16/`에 보관한다. `source-validation.log`는 원본 대조, `intake/intake.json`은 인수 결과와 사용 영상 ID, `train-overlays.jpg`는 train 박스 검수, `mps-epoch2/run.json`은 환경·조건·시간과 체크포인트 해시, `mps-epoch2/train/`은 Ultralytics 설정·검증 CSV·가중치, `mac-inference.json`은 CPU·MPS 추론 결과다.

## Colab과 후속 작업

Colab에서 Tesla T4, PyTorch 2.14.1+cu130 및 CUDA 13.0을 확인했다. v1.1 데이터는 Mac에서 사용하므로 Colab의 데이터 인수·학습과 Colab 체크포인트의 Mac 추론은 미실행이다. [Colab 환경 준비 노트북 원본](../../../notebooks/issue-16-colab.ipynb)

- #17은 같은 고정 분리와 `sample_id`를 사용한다. 공통 평가기의 기준과 경로를 데이터 구축·평가 담당자에게 인수한다. COCO person과 프로젝트 pedestrian, 자전거·이륜차에 탑승자가 포함되는 범위의 차이를 기록한다.
- #18은 공식 `yolo11n.pt`에서 본학습을 시작한다. 희소 클래스는 val과 test에서 4~5개 장면에 의존한다. 배경만 있는 이미지에 대한 도로 오경보율은 별도 검증이 필요하다.
