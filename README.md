# RoadEye · 로드아이

로드아이는 전방 카메라 영상에서 차량·보행자·자전거·오토바이를 탐지하고, 전방 충돌 위험을 PC 화면에 표시하는 것을 목표로 하는 가천대 AI P-실무프로젝트입니다.

## 개발 현황

객체 탐지 모듈은 BGR 프레임 전체에서 차량·보행자·이륜차·자전거를 탐지하고, 원본 픽셀 좌표의 박스와 신뢰도를 반환합니다. [이미지·영상 실행 예제와 샘플 출력](docs/object-detection/handoffs/issue-15.md#바로-실행하기)

탐지 배포 모델은 F1 best입니다. Mac CPU에서 입력 640, confidence 0.15, NMS IoU 0.60을 사용합니다. [Mac 개발 영상 검증과 통합 호출 예제](docs/object-detection/handoffs/issue-20.md) · [최종 시험 결과와 F1 인수인계](docs/object-detection/handoffs/issue-21.md) · [확정 설정](configs/detection-final.toml) · [검증 비교·오류 사례와 재현 방법](docs/object-detection/handoffs/issue-19.md)

통합 실행 프로그램은 같은 원본 프레임을 탐지기와 경로 모듈에 넣고, 내 경로 안 객체는 녹색, 밖은 회색으로 표시해 결과 영상과 프레임별 JSONL을 저장합니다. 경로 모듈이 병합되기 전까지는 고정 경로로 동작합니다. [실행 방법](#통합-실행-프로그램)

다음 목표는 앞차에 가까워지는 장면과 차량에 가려졌던 보행자가 앞으로 나오는 장면에서 위험 경고를 시연하는 것입니다. 팀은 모델 학습과 경고 기능 개발을 병행합니다. 경고 기능은 기존 YOLO의 탐지 결과로 먼저 개발하고, 자체 학습 모델도 같은 형식으로 연결합니다.

## 객체 탐지 개발 환경

체크아웃한 저장소 루트에서 실행합니다. Mac 검증 환경은 Apple M4 Pro, Python 3.13.7입니다. 패키지는 Python 3.11 이상을 사용합니다.

2차 탐지 모델은 `configs/detection-candidate-night-v2.json`을 지정해 실행할 수 있습니다. [2차 모델 설치·실행, 4번 담당자 통합 샘플 및 고정 시험 520장 비교](docs/object-detection/handoffs/phase2.md)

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

## 통합 실행 프로그램

위 개발 환경과 가중치를 준비한 뒤 저장소 루트에서 실행합니다. `--input`에는 영상·이미지 파일 또는 이들이 든 폴더를, `--out`에는 비어 있는 새 폴더를 지정합니다. 기본 탐지 모델은 B0이며, F1은 `--detection-config configs/detection-final.toml`, 2차 모델은 `--detection-config configs/detection-candidate-night-v2.json`으로 바꿉니다. 가중치 준비는 [2차 모델 안내](docs/object-detection/handoffs/phase2.md)를 따르고, 추론 장치는 `--device cpu`처럼 바꿀 수 있습니다.

```bash
python -m roadeye.app --input /path/to/drive.mp4 --out runs/app/drive
python -m roadeye.app --input /path/to/videos --out runs/app/batch --show
```

입력 파일마다 `--out/<파일명>/` 아래에 `overlay.mp4`(이미지는 `overlay.<확장자>`)와 `frames.jsonl`이 생기고, 실행 전체 기록은 `--out/run.json`에 남습니다. `--show`는 처리 중 화면을 띄우며 `q` 또는 `Esc`로 멈춥니다. `--path none`은 경로 인식 실패 프레임처럼 모든 객체를 녹색으로 표시하고, `--no-track`은 추적 ID를 붙이지 않습니다.

| 출력 | 내용 |
| --- | --- |
| `frames.jsonl` | 프레임마다 한 줄. [통합 프레임 규격](docs/object-detection/contract.md#통합-프레임-규격)의 `video_id`, `frame_index`, `timestamp_ms`, `detections`에 `img_w`, `img_h`, `detector_status`, `path`, `proc_ms`를 더합니다. 객체마다 `track_id`, `in_path`, `in_path_reason`, `risk`, `ttc_s`, `display`를 더합니다. |
| `run.json` | 실행 인자, 장비·패키지 버전, 판정 설정, 시각 취득 방식(OpenCV 디코더 시각, 첫 프레임 기준), 입력별 프레임 수·종료 사유·탐지 오류 수·처리 fps |

판정 기준점은 박스 하단 중앙 `((x1+x2)/2, y2)`이고, 경로 다각형 안이나 경계 위면 경로 안입니다. 보닛선 높이(`hood_y_ratio`)를 설정하면 기준점의 y는 `min(y2, hood_y_ratio × 프레임 높이)`가 되므로, 보닛 아래까지 내려온 박스는 설정 전후로 판정이 달라질 수 있습니다. 경로를 계산하지 못한 프레임은 모든 객체를 녹색으로 표시하고 `in_path`에 `null`을 씁니다. 화면 좌우 한쪽 끝에 닿은 잘린 박스는 경로 밖으로 처리하며, 이 거리와 최소 박스 높이, 보닛선 높이, 고정 경로 꼭짓점은 [통합 설정](configs/app.toml)에서 바꿉니다. 탐지 예외가 난 프레임은 `detector_status`를 `error`, `detections`를 `[]`로 기록하고 다음 프레임을 처리합니다. 위험도 모듈이 연결되면 경로 안 객체에 주의(주황)·높음(빨강)을 덮어씁니다.

## 팀 작업

1. Issues에서 작업 목적과 완료 조건을 적고 담당자를 지정합니다.
2. 최신 `dev`에서 작업 브랜치를 만듭니다.
3. 실행 방법과 결과를 담은 PR을 `dev`로 보냅니다. 팀원 1명이 확인하고 승인하면 병합합니다.
4. 시연을 확인한 버전을 `main`에 반영합니다.

[Git 협업 규칙](CONTRIBUTING.md) · [기본 코딩 컨벤션](docs/coding-convention.md) · [기능·오류 이슈 양식](.github/ISSUE_TEMPLATE/work.md) · [실험 이슈 양식](.github/ISSUE_TEMPLATE/experiment.md)

Wiki에는 멘토링 결정, 진행 상황, 시연 버전과 실험 결과 링크를 관리합니다.
