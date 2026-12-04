# 이슈 15 · 프레임 탐지 함수

통합 프로그램은 영상 처리 루프 밖에서 `ObjectDetector`를 한 번 만들고, 각 프레임에서 `detect(frame)`를 호출한다. OpenCV BGR uint8 원본 전체를 넘기면 프로젝트 클래스, 신뢰도, 원본 픽셀 박스를 담은 리스트를 받는다. 경로 밖의 객체도 포함한다. [입출력 계약](../contract.md) · [탐지 코드](../../../src/roadeye/detection/detector.py)

```python
from pathlib import Path

from roadeye.detection.config import load_config
from roadeye.detection.detector import ObjectDetector

detector = ObjectDetector(load_config(Path("configs/detection.toml")))
objects = detector.detect(frame)  # frame은 호출자가 읽은 BGR 배열
```

`[]`는 정상 처리 후 유효한 대상이 0개인 경우다. 잘못된 프레임은 TypeError 또는 ValueError를 일으킨다. 가중치 로딩, 장치 선택과 추론 오류는 호출자에게 전달한다. CPU와 MPS는 설정에서 명시적으로 선택한다. 통합 호출자는 [임시 호출 규격](../contract.md#통합-담당자-확인-전-임시-규격)에 따라 입력 루트 기준 상대경로를 영상 ID로 쓰고, 원본 프레임은 0부터 센다. 시각은 첫 프레임 대비 PTS 경과 밀리초를 쓴다. PTS가 없으면 알려진 고정 FPS로 계산하고, 둘 다 없으면 JSON `null`을 쓴다.

## 매핑과 박스 처리

- COCO 모델은 검증된 모델 이름으로 [v1.1 설정](../../../configs/detection.toml)의 6개 클래스만 선택한다. 추가학습 모델은 로딩할 때 프로젝트 클래스 이름과 순서를 확인하고 모델 ID를 그대로 반환한다.
- Ultralytics가 복원한 xyxy를 원본 너비·높이로 자른다. 잘린 뒤 폭이나 높이가 0 이하인 박스는 버린다. 대상 박스의 비유한 좌표나 예상 밖 클래스 ID는 예외다. [Ultralytics Results](https://docs.ultralytics.com/modes/predict/#working-with-results)
- 기본 모델 NMS 후 `car`, `bus`, `truck`이 같은 `vehicle`로 합쳐지므로 이 클래스 안에서만 NMS를 한 번 더 적용한다. 잘린 원본 박스 간 IoU가 `nms_iou`를 넘으면 높은 점수의 박스를 남긴다. 사람과 이륜차의 겹침은 유지한다. 추가학습 모델은 이미 프로젝트 클래스별 NMS를 거친다.
- 운영 호출은 설정의 `conf`를 사용한다. AP 평가에서는 같은 인스턴스에 `detect(frame, conf=0.001)`처럼 평가용 점수 하한을 전달할 수 있다. 한 번의 호출에만 적용되며, 클래스 매핑과 박스 처리 규칙은 같다.

## 바로 실행하기

[환경 설치와 가중치 취득](../../../README.md#객체-탐지-개발-환경) 후 저장소 루트에서 실행한다. Ultralytics 패키지에 포함된 버스 사진으로 데이터셋 없이 확인할 수 있다.

```bash
SAMPLE=$(python -c 'from ultralytics.utils import ASSETS; print(ASSETS / "bus.jpg")')
python -m roadeye.detection.example --image "$SAMPLE"
python -m unittest discover -s tests -v
```

Mac CPU의 기본 설정에서 차량 1개와 보행자 4개를 반환했다. 첫 객체의 값을 소수 둘째 자리로 반올림한 예다.

```json
{"class_id": 0, "class_name": "vehicle", "confidence": 0.94, "bbox_xyxy": [3.75, 229.42, 796.22, 728.44]}
```

로컬 영상은 `python -m roadeye.detection.example --video clip.mp4`로 실행한다. 표준 출력은 프레임당 JSON 한 줄이며 예제의 `frame_index`는 0부터 시작한다. 이 예제는 프레임 수가 기록된 파일을 대상으로 한다. OpenCV의 읽기가 멈췄을 때 처리 수가 파일에 기록된 수와 일치해야 정상 종료한다. 조기 종료, 프레임 수 미상, 파일 열기 실패는 오류다. 추론 예외를 포함한 모든 종료 경로에서 캡처를 해제한다. [실행 예제](../../../src/roadeye/detection/example.py)

## 실행 결과

Apple M4 Pro, Python 3.13.7, Ultralytics 8.4.226에서 공식 `yolo11n.pt`로 확인했다. 입력 크기 640, 운영 신뢰도 0.25, NMS IoU 0.7을 사용했다. [가중치 식별자](issue-14.md)

v1.1 학습 분할에서 원본 파일 해시를 확인한 이미지 5장의 CPU 결과다. 표의 ID 앞에 `aihub597__`를 붙이면 `images/train/` 안의 PNG 이름이 된다.

| 이미지 ID | 원본 해상도 | 반환 결과 |
| --- | --- | --- |
| bb_1_171001_two-wheeled-vehicle_198_156__051 | 1280×720 | 차량 2 |
| bb_1_200214_two-wheeled-vehicle_126_003__067 | 1920×1080 | 차량 3 |
| bb_1_200716_bike_198_098__027 | 720×360 | 차량 8 |
| bb_1_121001_bike_198_040__025 | 640×360 | 차량 5, 보행자 2 |
| bb_3_170707_pedestrian_189_074__001 | 854×480 | 차량 9 |

5장 모두 입력 배열이 추론 전후 동일했고 박스가 원본 경계 안에 있었다. 원본 위에 그려 첫 이미지 좌우 차량에 박스가 놓이는 것을 확인했다. 마지막 이미지에서는 화면 하단 대시보드도 차량으로 검출했다. 5장에서 IoU 0.7을 넘는 서로 다른 COCO 차량 종류의 박스 쌍은 0개였다. 강제로 겹친 car/bus/truck 박스에서 한 개만 남고 같은 위치의 보행자·자전거가 보존되는 경우는 [단위 테스트](../../../tests/test_detector.py)로 확인했다. MPS에서도 첫 이미지를 실행해 차량 2개를 반환했다.

영상 예제는 첫 장면의 train PNG 12장을 파일명 순서로 인코딩한 6 fps MP4로 확인했다. CPU에서 인덱스 0~11의 탐지 수는 `2, 4, 3, 4, 5, 5, 6, 5, 7, 4, 5, 5`였다. 아래 명령은 배포 데이터에서 같은 입력을 만든다. 원본 주행 MP4와 PNG 사이의 시간 정렬은 미확인이다.

```bash
export ROADEYE_DATASET=/path/to/road_objects_v1_1
mkdir -p runs/issue-15
python - <<'PY'
import os
from pathlib import Path
import cv2

train = Path(os.environ["ROADEYE_DATASET"]) / "images/train"
frames = sorted(train.glob("aihub597__bb_1_171001_two-wheeled-vehicle_198_156__*.png"))[:12]
assert len(frames) == 12
output = cv2.VideoWriter("runs/issue-15/train-preview.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), 6, (1280, 720))
try:
    assert output.isOpened()
    for path in frames:
        frame = cv2.imread(str(path))
        assert frame is not None and frame.shape[:2] == (720, 1280)
        output.write(frame)
finally:
    output.release()
PY
python -m roadeye.detection.example --video runs/issue-15/train-preview.mp4
```

이슈 14 병합 커밋 `2f49336` 기준으로 전체 테스트 35개, Ruff 검사·포맷 검사, pip check가 통과했다. 병합된 모델 로더로 위 MP4의 12프레임을 다시 처리했고 이전 실행과 프레임별 JSON이 일치했다.

같은 1280×720 학습 이미지(표의 첫 행)에서 기본 모델과 [v1.1 1 epoch 가중치](issue-14.md#데이터-v11-학습-환경-추가-검증)를 각각 CPU와 MPS로 확인했다. 기본 모델은 두 장치에서 차량 2개, 추가학습 모델은 두 장치에서 차량 4개를 반환했다. 추가학습 설정에는 `best.pt`의 경로와 인수인계에 기록된 `weights_sha256`, `model_kind="finetuned"`, 프로젝트 클래스 4개를 지정한다. `mapping.coco_to_project`는 생략한다. 두 모델 모두 입력 배열을 보존했으며 반환 클래스 ID와 이름, 박스 경계가 계약과 일치했다.

### 영상의 프레임별 탐지 수

위 6 fps 예제의 당시 실행 출력 `runs/issue-15/merged-video.jsonl`에서 각 `frame_index`의 객체 수를 집계했다. 0~11번이 한 번씩 기록됐으며 그래프의 각 막대는 해당 프레임이 반환한 박스 수다. 다섯 해상도의 당시 박스 그림은 같은 실행 폴더의 `contact.jpg`, 개별 좌표는 `cpu-images.json`에 있다. [프레임별 집계 CSV](logs/task-1-3/frame-counts.csv)

![train PNG로 만든 예제 영상 12프레임의 탐지 수](logs/task-1-3/frame-detections.png)

## 후속 작업

- **통합 프로그램** — 같은 프레임 위에 경로와 박스를 표시해 원본 좌표를 대조하고, 영상 ID·프레임 시작값·시각 기준 및 오류 처리 방식을 확인한다.
- **이슈 16** — Mac에서 복원한 v1.1 데이터, 1 epoch 학습 기록과 위 가중치 검증 결과를 인계한다. Colab에서는 해당 런타임의 데이터 경로와 GPU 실행 결과를 별도로 확인한다.
