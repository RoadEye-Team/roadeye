# 이슈 20 · Mac 탐지 검증과 통합 호출

Apple M4 Pro에서 B0와 배포 F1에 **동일한 개발 영상 4편, 모델당 600프레임**을 입력했다. 두 모델 모두 네 파일의 원본 0~149번을 순서대로 반환했다. 미리보기 8개도 각 150프레임, 15 FPS로 다시 열렸다. 최신 dev 기준 자동 테스트 79개가 통과했다. 통합 담당자가 사용할 모델은 F1 best, CPU FP32, 입력 640, confidence 0.15, NMS IoU 0.60이다. 경로 모듈과 팀 통합 실행본의 공동 확인은 대기 중이다.

## 모델 교체와 호출

저장소 루트에서 Python 3.11 이상으로 `python -m pip install -e '.[dev]'`를 실행한다. B0는 공식 YOLO11n을 `weights/yolo11n.pt`에 둔다. F1은 팀 Drive의 `RoadEye-issue18-results/f1-20261204T150600600080Z/f271f05170cf/final.zip`에서 `train/weights/best.pt`를 꺼내 `weights/f1-best.pt`에 둔다. 체크포인트 로더가 각 TOML의 SHA-256과 클래스 순서를 검사한다. 이번 Mac에서 두 실물을 확인했다. 다른 계정의 Drive 수령 여부는 해당 계정에서 확인해야 한다. [B0 취득 명령](../../../README.md#객체-탐지-개발-환경) · [F1 취득과 무결성 확인](issue-18.md)

```python
from pathlib import Path
from roadeye.detection.config import load_config
from roadeye.detection.detector import ObjectDetector

# 통합 프로그램 시작 시 한 번 생성한다. B0로 실행할 때는 detection.toml을 선택한다.
detector = ObjectDetector(load_config(Path("configs/detection-final.toml")))

def detect_frame(frame_bgr):
    return detector.detect(frame_bgr)
```

B0 설정은 `model_kind = "coco"`이며 car/bus/truck을 vehicle로 합친다. F1은 `finetuned`이며 학습된 ID를 직접 쓴다. 두 모델 모두 `0 vehicle / 1 pedestrian / 2 motorcycle / 3 bicycle`을 반환한다. 입력은 원본 BGR uint8 한 장이다. 각 객체의 필드는 `class_id, class_name, confidence, bbox_xyxy`이고 좌표는 왼쪽 위를 원점으로 하는 원본 픽셀이다. 같은 프레임의 경로 다각형에 그대로 겹친다. 정상 빈 목록은 그대로 저장하고, 입력·추론 예외는 영상과 프레임을 식별해 호출자가 처리한다. [B0 설정](../../../configs/detection.toml) · [F1 설정](../../../configs/detection-final.toml) · [입출력 계약](../contract.md)

## 개발 영상과 Mac 측정

팀 전달본 `role2_development_videos_v1_1/video_manifest.csv`와 MP4 네 개의 SHA-256을 대조했다. 모두 v1.1 train 장면이며 원본 1920×1080, 명목 15 FPS, 편당 10초다. 검은 여백과 자막까지 입력했다. 탐지 호출 전후 프레임을 비교하고 반환된 모든 박스의 경계·ID·이름·신뢰도를 검사했다. 정상 빈 프레임 수는 B0 63개, F1 0개다. 모의 테스트에서는 빈 결과, 잘못된 입력, 백엔드 예외, 조기 디코딩 중단과 자원 해제를 검사했다.

| 영상 ID (.mp4) | 조명 | B0 / F1 처리 | B0 / F1 빈 프레임 | F1 입출력 포함 처리율 |
| --- | --- | ---: | ---: | ---: |
| bb_1_170402_pedestrian_112_329 | 주간 | 150 / 150 | 57 / 0 | 52.30 FPS |
| bb_1_180414_pedestrian_117_200 | 야간 | 150 / 150 | 0 / 0 | 51.06 FPS |
| bb_1_181226_two-wheeled-vehicle_245_21964 | 주간 | 150 / 150 | 6 / 0 | 50.82 FPS |
| bb_1_170503_bike_144_094 | 주간 | 150 / 150 | 0 / 0 | 50.65 FPS |

Mac은 macOS 27.2.1 arm64, M4 Pro 24 GB, Python 3.13.7, Torch CPU 8스레드를 사용했다. 배포 지연은 #19와 같은 영상당 12장의 식별자·시각으로 측정했다. 첫 개발 프레임으로 모델별 5회 준비했다. 아래 지연은 디코딩 뒤 동기식 `detect(frame)` 호출 전체(전처리·추론·후처리)이며 로딩·출력·입력 불변 검사는 측정 구간 밖이다. 배포 측정은 F1 단독 호출이다. #19에서는 B0와 F1 순서를 교대했다. [#19 원자료](logs/issue-19-val/mac.json) · [F1 배포 48프레임 원자료](logs/issue-20-mac/latency-48.csv)

| CPU FP32 · 640 | conf / NMS | 프레임 | 평균 ms | 중앙값 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 · #19 공통 설정 | 0.25 / 0.70 | 48 | 16.91 | 16.87 | 17.67 |
| F1 · #19 공통 설정 | 0.25 / 0.70 | 48 | 16.54 | 16.41 | 17.50 |
| F1 · #20 배포 설정 | 0.15 / 0.60 | 48 | 16.63 | 16.62 | 17.22 |

F1으로 영상 네 편을 읽어 미리보기를 저장하는 데 11.72초가 걸렸다. 600프레임 기준 처리율은 51.20 FPS였고, 프레임별 입출력 포함 지연의 평균·중앙값·p95는 19.52 / 19.46 / 20.94 ms였다. 영상별 벽시계 시간은 파일 열기, 디코딩, 입력 불변 검사, 추론, JSONL 쓰기, 표시용 축소, 박스 그리기, JPEG 및 640×388 미리보기 MP4 쓰기·닫기를 포함한다. 모델 로딩과 저장 결과 재검사는 제외했다. 프레임별 `io_ms`는 읽기부터 쓰기 호출까지이며 마지막 인코더 닫기는 영상별 총시간에 들어간다. 입력·저장 영상의 15 FPS는 재생 속도다. [1,200회 프레임별 시간](logs/issue-20-mac/video-latency.csv) · [환경·모델·영상별 평균/중앙값/p95 및 종료 기록](logs/issue-20-mac/run.json)

실제 val PNG `aihub597__bb_3_160511_pedestrian_118_008__070` 원본에서 B0는 9개, F1은 차량 5개·보행자 1개를 반환했다. 같은 이미지를 960×540으로 줄여 재호출했을 때도 두 모델의 좌표가 각 입력 범위 안에 있었다. 원본 PNG의 순번 070은 개발 MP4와 연결하지 않는다. [B0 두 해상도 출력](logs/issue-20-mac/B0-image.json) · [F1 두 해상도 출력](logs/issue-20-mac/F1-image.json)

## 야간 사례와 07B 인계

아래는 원본 영상 표본과 탐지 오버레이를 대조한 정성 관찰이다. 주간은 세 장면, 야간은 상점가 한 장면이다. 4종별 가시 여부는 검토한 표본에 한한다. 프레임별 객체 정답과 경로 다각형이 없어 개발 영상의 경로 상태는 모두 `unknown`이다.

| 클래스 | 주간 표본 | 야간 표본 |
| --- | --- | --- |
| 차량 | 관찰됨 · 고가도로 앞 화물차와 교차로 차량 | 관찰됨 · 도로 양쪽 주정차 차량 |
| 보행자 | 관찰됨 · 고가도로 장면 90번의 횡단자 | 관찰됨 · 우측 주차 차량 옆에서 접근하는 사람 |
| 이륜차 | 관찰됨 · 단지 출구 74번의 탑승자와 차체 | 가시 객체를 찾지 못함 · F1 이륜차 출력도 0개 |
| 자전거 | 관찰됨 · 교차로 74번에 오른쪽에서 진입 | 가시 객체를 찾지 못함 · F1 자전거 출력 8개는 모두 같은 근거리 대상 구간 |

야간 영상은 `bb_1_180414_pedestrian_117_200.mp4`, source_video_id는 확장자를 뺀 파일명, scene_group은 `crosswalk_night_shopping_street`이다. 아래 시각은 순차 디코딩 직후 OpenCV POS_MSEC에서 첫 프레임 값을 뺀 영상 상대 ms다. 네 영상 모두 0에서 시작해 149번에서 9,933.33 ms였고 중복·누락된 순번이 없었다. 사례표는 읽기 쉽게 점수와 좌표를 반올림했다. [모델별 실제 프레임 JSONL](logs/issue-20-mac/cases.jsonl) · [근거리 대상의 두 모델 박스 도식](logs/issue-20-mac/night-boxes.png)

| 원본 프레임 · 상대 ms | 화면 및 동일 대상에 대한 출력 |
| --- | --- |
| 0 · 0 | 도로 오른쪽 주차 차량을 F1이 vehicle 0.91, [1329,579,1764,824]로 검출했다. |
| 83~86 · 5533~5733 | 오른쪽 차량 옆의 흐릿한 근거리 보행자에 F1은 84번에서 pedestrian 0.40, [1421,449,1584,869]를 냈다. B0는 같은 위치에서 85번부터 보행자를 반환했다. F1 하단 y는 84→85번에서 869→947 px로 움직였다. 가림·흐림과 실제 움직임이 겹쳐 최초 가시 시각 및 하단 위치 오차는 확정하기 어렵다. |
| 91~93 · 6067~6200 | 91~92번에 F1 보행자 박스 두 개가 같은 근거리 인물에 겹쳤다. 93번에는 bicycle 0.31과 pedestrian 0.20이 같은 위치에 겹쳤다. |
| 94~97 · 6267~6467 | 네 프레임 연속 F1은 이 대상에 bicycle만 반환했다. 94번 F1 bicycle 0.28, [1112,168,1725,1011]. 같은 프레임에서 B0는 pedestrian 0.57, [1375,337,1727,979]였다. 왼쪽 보행자는 별개의 대상이다. |
| 100 · 6667 | F1 pedestrian 0.53, [1006,304,1566,959]와 bicycle 0.47, [998,325,1571,962]가 거의 같은 위치에 겹쳤다. |

07B에서 우선 검토할 자료는 **조명 번짐과 근거리 가림이 있는 보행자**, **실제 야간 이륜차와 자전거가 각각 보이는 독립 장면**, **탑승자 포함 박스와 하단이 판독되는 표본**이다. 원본 사건·장면 단위로 분리하고 라벨 담당자와 포함 범위를 확인한다. 이 네 개발 영상은 학습 장면이다. 정량 P/R·AP 및 FP/FN의 근거는 라벨이 있는 [#19 고정 val](issue-19.md)에 있다.

## 재현과 공동 확인

설치와 가중치 배치 후 저장소 루트에서 실행한다. 아래 예시는 전달본을 Downloads에 둔 경우다. `OUT`에는 새 폴더를 지정한다.

```bash
VIDEOS="$HOME/Downloads/role2_development_videos_v1_1"
DATA="$HOME/Downloads/role2_training_dataset_v1_1/road_objects_v1_1"
IMAGE="$DATA/images/val/aihub597__bb_3_160511_pedestrian_118_008__070.png"
OUT=runs/issue-20/dev-mac
python -m roadeye.detection.example --config configs/detection-final.toml --image "$IMAGE"
python -m roadeye.detection.example --config configs/detection-final.toml \
  --video "$VIDEOS/videos/bb_1_180414_pedestrian_117_200.mp4" > night.jsonl
python -m scripts.issue_20.verify --manifest "$VIDEOS/video_manifest.csv" --image "$IMAGE" --output "$OUT"
python -m unittest discover -s tests -v
```

`$OUT/run.json`이 완료 기록이다. 모델 폴더의 `image-original.jpg`에서 원본 PNG 탐지를, `<source_video_id>/preview.mp4`에서 모든 프레임의 박스를 볼 수 있다. 같은 위치의 `frames.jsonl`은 원본 좌표·점수·시각·가중치 및 설정 해시를, `latency.csv`는 프레임별 탐지·입출력 시간을 담는다. 원본 영상과 오버레이는 팀 전달 자료로 로컬에서 재현한다.

통합 호출자는 파일명(확장자 포함), 0부터의 원본 frame_index, 영상 시작 기준 timestamp_ms를 붙인다. 영상 예제는 디코더 시각을 사용할 수 없거나 시각이 진행하지 않는 프레임에 null을 쓴다. 데이터 담당자도 같은 키로 개발 출력을 참조할 수 있다. v1.1 PNG의 sample_id·sequence_frame_number와 MP4 사이의 정렬은 미검증이다.

**공동 확인 대기** · 상대 프로그램의 실제 호출부·실행 JSON·경로 유효 상태를 확보하면 같은 영상·프레임의 탐지 박스와 경로 좌표를 대조한다. 이번 기록은 독립 실행 결과이며 상대 담당자의 수령·재실행은 미확인이다. #20은 공동 확인을 위해 열어 둔다. #21은 설치·호출 준비를 진행할 수 있고, 시험 개봉 전에는 07B의 제출 모델 결정 또는 F1 마감 기록을 확인한다.
