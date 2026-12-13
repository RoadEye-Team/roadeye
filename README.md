# RoadEye · 로드아이

로드아이는 전방 카메라 영상으로 **내 차의 주행 경로와 충돌 예상 시간(TTC)**을 추정하는 PC 프로그램입니다. 가천대학교 2026년 2학기 AI P-실무프로젝트에서 개발했습니다.

커브를 돌 때는 옆 차로의 차가 화면 한가운데 보이기도 합니다. 화면 가장자리에 있던 보행자가 잠시 뒤 내 차 앞으로 들어올 수도 있습니다. 로드아이는 차량, 보행자, 오토바이, 자전거를 추적하면서 내 차의 경로에 들어왔는지, 얼마나 빠르게 가까워지는지 판단합니다.

주행 영상 파일을 분석하면 결과 영상과 프레임별 기록이 남습니다. macOS에서는 카메라 모드로 분석 결과를 실시간으로 볼 수도 있습니다.

[실행 방법](#실행-방법) · [실험 결과](#실험-결과) · [상세 사용법](docs/usage.md) · [팀 소개](#팀-소개)

## 앞차가 경로에 들어오는 순간

KITTI 주행 영상에서 같은 앞차를 8.5초 동안 추적했습니다. 첫 프레임에서 탐지한 앞차는 고정 경로 밖에 있어 회색으로 표시됩니다. 1.7초에 박스 하단의 중심점이 경로 안으로 들어오면서 박스가 초록색으로 바뀌고 TTC가 표시됩니다.

![KITTI 0011에서 앞차가 고정 경로에 진입하는 네 장면과 같은 구간의 거리 추정 결과](docs/object-detection/handoffs/logs/night-evaluation/figures/approach.png)

## 영상 처리 과정

- **탐지와 추적** 주간과 야간에 맞춰 YOLO 모델의 탐지 결과를 조합합니다. 연속된 프레임에서 같은 물체에 같은 ID를 부여해 위치와 크기 변화를 기록합니다.
- **주행 경로** 기본값은 화면 하단의 고정 사다리꼴입니다. `--path lane`을 켜면 UFLDv2로 차선을 찾고 차로를 바꿀 때 경로도 함께 옮깁니다. 차로를 추정할 수 없는 구간에는 고정 경로를 노란 선으로 표시합니다.
- **충돌 예상 시간(TTC)** 경로 안에 있는 물체가 지금처럼 다가온다고 가정했을 때 충돌까지 남은 시간입니다. 영상 기반 추정 모드에서는 물체의 특징점 사이가 벌어지거나 탐지 박스가 커지는 속도로 TTC를 구합니다. 이때 화면에는 추정값만 표시하고 위험 등급은 매기지 않습니다.

[거리 추정 기능](docs/usage.md#거리-추정과-ttc-산출-조건)을 켜면 카메라 초점거리, 물체 종류별 대표 높이, 화면 속 박스 높이로 거리를 구합니다. 거리가 줄어들 때는 **거리 ÷ 상대접근속도**로 TTC를 계산합니다. 이 값이 1.3초 미만이면 빨간색, 1.3초 이상 2초 미만이면 주황색으로 표시합니다.

## 실험 결과

| 평가 항목 | 평가 자료 | 결과 |
| --- | --- | --- |
| [객체 탐지](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/logs/night-evaluation/field-report/README.md) | AI Hub 597 주간 360장, 야간 160장 | F1 점수는 사전 학습 모델 YOLO11n이 60.63%, RoadEye 주야간 통합 모델이 71.44%였습니다. |
| 차로 변경 | 차로 변경 구간을 수작업으로 표시한 영상 21편 | 차로 변경 22건 중 9건을 감지했습니다. 오탐은 3건이었습니다. |
| [거리 추정](docs/ttc/role1-kitti-distance-validation.md) | KITTI 주행 영상 4개 구간, 1,917프레임 | 기준 객체 11,014건 중 거리를 구한 6,003건의 평균 절대 오차는 3.84m였습니다. |
| [앞차 추적과 접근속도](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/logs/night-evaluation/field-report/tracking.md) | KITTI 0011 앞차 접근 구간 | 86프레임 동안 같은 ID를 유지했고, 접근속도를 구한 81프레임의 평균 절대 오차는 0.332m/s였습니다. |

AI Hub 시험 이미지 520장에서 YOLO11n을 주야간 통합 모델로 바꾸자 오탐은 949건에서 422건으로 줄었지만 [주간 차량 재현율](docs/object-detection/handoffs/phase2.md)은 88.25%에서 72.21%로 낮아졌습니다. 야간에는 작은 보행자를 놓치거나 트럭 하단과 공사 구분대에 잘못된 박스가 생기는 경우가 있어 [야간 검증 모델](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/night-verifier.md)을 추가로 실험했습니다.

실제 도로에서 충돌 경고가 얼마나 정확한지는 평가하지 않았습니다. 화면의 TTC와 경고 색은 주행 영상을 분석하고 시연하기 위한 값입니다.

## 실행 방법

Python 3.11 이상이 필요합니다. 아래 명령은 macOS에서 저장소 루트를 기준으로 실행합니다. 카메라 입력, 영상 기반 TTC, 야간 검증은 [시연 버전](https://github.com/RoadEye-Team/roadeye/tree/3428097677d6b2f55621d37b875ecee0c9e89563)에서 지원합니다. 설치한 버전의 도움말(`python -m roadeye.app --help`)에 `--camera`가 없다면 [`dev` 브랜치](https://github.com/RoadEye-Team/roadeye/tree/dev)를 사용하세요.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### 예제 영상 분석

[2차 주야간 통합 모델 ZIP](https://drive.google.com/file/d/1k3KR20jkZYdWD1m7do6qkzJoWYGqjhpu/view?usp=drive_link)과 [예제 영상 ZIP](https://drive.google.com/file/d/1JQo9400jCI8BIjTv_26tpTbC9IGSNQ5k/view?usp=drive_link)을 `~/Downloads`에 저장합니다. 가중치와 영상은 저장소에 포함되어 있지 않습니다. [배포 파일과 체크섬 확인 방법](docs/object-detection/handoffs/phase2.md)

```bash
unzip -n "$HOME/Downloads/RoadEye_2차_탐지모듈_최종검증포함.zip" 'weights/*' -d .
unzip -n "$HOME/Downloads/RoadEye_Task4_Phase2_Clips.zip" -d runs
python -m roadeye.app \
  --input runs/RoadEye_Task4_Phase2_Clips/02_night_pedestrian_input.mp4 \
  --out runs/night
```

실행이 끝나면 `runs/night/02_night_pedestrian_input.mp4/overlay.mp4`를 재생해 보세요. 같은 폴더의 `frames.jsonl`에서 프레임별 추적 ID와 경로 판정, TTC를 계산하거나 보류한 이유를 확인할 수 있습니다. 탐지가 끊기거나 경고가 뜬 구간은 `cases.jsonl`에 따로 남습니다. 실행 설정과 처리 속도는 `runs/night/run.json`에 기록됩니다.

다른 영상이나 이미지, 폴더를 분석하려면 `--input`을 바꾸고 `--out`에 새 폴더를 지정합니다. 처리 중 화면을 보려면 `--show`를 붙입니다.

### 차선 인식과 카메라 입력

**차선 인식**을 사용하려면 `python -m pip install -e '.[lane]'`을 실행한 뒤 아래 표에서 실행할 버전에 맞는 모델을 준비합니다. 파일 경로는 저장소 루트 기준입니다.

| 실행 버전 | 기본 ONNX 모델 | 준비 방법 |
| --- | --- | --- |
| `main` | `weights/ufldv2_culane_res18.onnx` | [main 차선 모델 안내](src/roadeye/lane/README.md) |
| 시연 버전 `3428097` | `weights/roadeye-lane.onnx` | [시연 버전 차선 모델 안내](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/src/roadeye/lane/README.md) |

분석 명령에 `--path lane`을 붙이면 `configs/lane.toml`의 모델을 사용합니다. 시연 버전의 Apple Silicon 자동 모드는 [시연 설정](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/configs/lane.toml)에 지정된 `weights/coreml/compiled_models/roadeye-lane.mlmodelc`를 먼저 시도하고, 실패하면 ONNX 모델로 전환합니다.

**macOS 카메라**는 시연 버전에서 `python -m roadeye.app --camera`로 실행합니다. 기본 탐지 모델은 배포 ZIP에 포함된 F1입니다. 결과는 화면에만 표시하며 `q` 또는 `Esc`로 종료합니다.

[실행 설정 페이지](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/app-configurator.html)를 내려받아 브라우저에서 열면 모델과 옵션에 맞는 명령을 만들 수 있습니다. [상세 사용법](docs/usage.md)에는 Core ML 설정, 거리 입력, 출력 필드와 추적 API 예제를 정리했습니다.

### 객체 탐지 개발 환경

<details>
<summary>비교 실험에 사용한 YOLO11n 가중치 설치와 테스트</summary>

[가상 환경을 준비](#실행-방법)한 뒤 실행합니다. 이 모델은 팀 배포 파일 없이도 사용할 수 있습니다.

```bash
python -m pip install -e '.[dev]'
mkdir -p weights
curl -fL --retry 2 -o weights/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
echo '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1  weights/yolo11n.pt' | shasum -a 256 -c -
python -m roadeye.detection.check_env configs/detection.toml
python -m unittest discover -s tests -v
```

통합 앱에서 이 모델을 사용하려면 `--detection-config configs/detection.toml`을 붙입니다. [이미지 한 장으로 탐지 확인하기](docs/object-detection/handoffs/issue-15.md#바로-실행하기)

</details>

## 팀 소개

| 이름 | 담당 |
| --- | --- |
| 김성원 | [데이터셋 구축](scripts/dataset/README.md), [단안 카메라 거리 추정](src/roadeye/distance) |
| 신준하 | [객체 탐지](src/roadeye/detection), [객체 추적과 상대접근속도 추정](src/roadeye/tracking) |
| 박시후 | [차선 인식과 주행 경로 추정](src/roadeye/lane), 차로 변경 판정, 카메라 입력 |
| 고근형 | [통합 앱](src/roadeye/app), 경로 안팎 판정, TTC 계산과 위험 표시, 문제 장면 수집 |

[데이터 출처](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/logs/night-evaluation/datasets.md) · [실험 기록](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/logs/night-evaluation/README.md) · [협업 규칙](CONTRIBUTING.md) · [코딩 컨벤션](docs/coding-convention.md)
