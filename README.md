# RoadEye · 로드아이

로드아이는 전방 카메라 영상에서 차량·보행자·자전거·오토바이를 탐지하고, 전방 충돌 위험을 PC 화면에 표시하는 것을 목표로 하는 가천대 AI P-실무프로젝트입니다.

## 개발 현황

객체 탐지 모듈은 BGR 프레임 전체에서 차량·보행자·이륜차·자전거를 탐지하고, 원본 픽셀 좌표의 박스와 신뢰도를 반환합니다. [이미지·영상 실행 예제와 샘플 출력](docs/object-detection/handoffs/issue-15.md#바로-실행하기)

탐지 배포 모델은 F1 best입니다. Mac CPU에서 입력 640, confidence 0.15, NMS IoU 0.60을 사용합니다. [Mac 개발 영상 검증과 통합 호출 예제](docs/object-detection/handoffs/issue-20.md) · [최종 시험 결과와 F1 인수인계](docs/object-detection/handoffs/issue-21.md) · [확정 설정](configs/detection-final.toml) · [검증 비교·오류 사례와 재현 방법](docs/object-detection/handoffs/issue-19.md)

다음 목표는 앞차에 가까워지는 장면과 차량에 가려졌던 보행자가 앞으로 나오는 장면에서 위험 경고를 시연하는 것입니다. 팀은 모델 학습과 경고 기능 개발을 병행합니다. 경고 기능은 기존 YOLO의 탐지 결과로 먼저 개발하고, 자체 학습 모델도 같은 형식으로 연결합니다.

## 객체 탐지 개발 환경

체크아웃한 저장소 루트에서 실행합니다. Mac 검증 환경은 Apple M4 Pro, Python 3.13.7입니다. 패키지는 Python 3.11 이상을 사용합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
mkdir -p weights
curl -fL --retry 2 -o weights/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
echo '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1  weights/yolo11n.pt' | shasum -a 256 -c -
python -m roadeye.detection.check_env configs/detection.toml
python -m unittest discover -s tests -v
```

기존 TOML 설정에는 `weights_sha256`을 추가합니다. 기본 설정에는 위 공식 배포 파일의 해시가 들어 있습니다. 자체 학습 모델로 교체할 때는 `weights` 경로와 학습 결과에 기록한 SHA-256을 함께 지정하고, `model_kind`를 `finetuned`로 바꾼 뒤 COCO 대응표를 제거합니다. 로더는 Ultralytics를 호출하기 전에 가중치를 검증합니다.

검증 출력에서 `task`는 `detect`, `class_count`는 80입니다. Mac GPU도 확인하려면 같은 환경 검사 명령에 `--device mps`를 붙입니다. 가중치 취득과 검사에는 프로젝트 데이터가 필요하지 않습니다. 코드 형식은 `ruff format src tests`로 맞추며 설정은 `pyproject.toml`에 있습니다.

[탐지 입출력 및 클래스 계약](docs/object-detection/contract.md) · [기본 설정](configs/detection.toml) · [Mac 검증 결과와 Colab 재현 절차](docs/object-detection/handoffs/issue-14.md)

[데이터 v1.1 인수 검사와 예비 학습](docs/object-detection/handoffs/issue-16.md) · [탐지 평가 실행과 B0 검증 결과](docs/object-detection/handoffs/issue-17.md)

## 차로 인식 MP4 미리보기

저장소 루트에서 `python -m pip install -e '.[lane]'`을 실행합니다. 추론은 CPU ONNX Runtime을 사용합니다. 모델은 UFLDv2 CULane의 FP32 ONNX입니다. [공식 ResNet18 체크포인트 및 ONNX 변환 안내](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2#tensorrt-deploy)에 따라 변환할 때 `deploy/pt2onnx.py`의 `--config_path`를 `configs/culane_res18.py`, `--model_path`를 ResNet18 `.pth`로 지정합니다. 같은 입출력의 CULane ResNet34 ONNX도 `--weights`로 지정할 수 있습니다.

```bash
python -m roadeye.lane.example --video /path/to/drive.mp4 --weights /path/to/ufldv2_culane_res18.onnx
```

파란색으로 검출 차선, 노란색으로 현재 차로 경계, 녹색으로 좌우 0.5차로 마진을 포함한 영역을 표시합니다. `q` 또는 `Esc`를 눌러 종료합니다. `--output-video /path/to/overlay.mp4`와 `--output-jsonl /path/to/frames.jsonl`로 결과를 저장할 수 있으며, `--no-display`는 저장 경로를 지정해 창 없이 실행할 때 사용합니다. JSONL 시각은 OpenCV 디코더가 보고한 위치를 첫 프레임 기준 밀리초로 기록하며, 이후 프레임의 위치를 얻지 못하면 `null`을 씁니다.

통합 프로그램은 `PathEstimator(load_config(...)).estimate_path(frame)`으로 같은 원본 BGR 프레임을 처리합니다. 결과의 차선 및 다각형은 원본 픽셀 좌표를 쓰며, 경계를 확정할 수 없는 프레임은 `status="unavailable"`과 `path_polygon=null`을 반환합니다. 차량 기준점과 경계 판정 기준은 [차로 설정](configs/lane.toml)에서 조정합니다. [공식 예제 영상](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/blob/master/example.mp4)

## 팀 작업

1. Issues에서 작업 목적과 완료 조건을 적고 담당자를 지정합니다.
2. 최신 `dev`에서 작업 브랜치를 만듭니다.
3. 실행 방법과 결과를 담은 PR을 `dev`로 보냅니다. 팀원 1명이 확인하고 승인하면 병합합니다.
4. 시연을 확인한 버전을 `main`에 반영합니다.

[Git 협업 규칙](CONTRIBUTING.md) · [기본 코딩 컨벤션](docs/coding-convention.md) · [기능·오류 이슈 양식](.github/ISSUE_TEMPLATE/work.md) · [실험 이슈 양식](.github/ISSUE_TEMPLATE/experiment.md)

Wiki에는 멘토링 결정, 진행 상황, 시연 버전과 실험 결과 링크를 관리합니다.
