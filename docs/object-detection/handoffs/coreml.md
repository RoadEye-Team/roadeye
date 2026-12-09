# Apple Silicon에서 주야간 탐지 실행

M4 Pro에서 팀 2차 모델을 FP32 Core ML로 실행하는 선택 프로필이다. 주간에는 기존 모델 3개, 야간에는 6개를 사용한다. 입력 형상별 모델을 시작 시 예열하고, 같은 입력 크기의 텐서를 공유한다. 원본 BGR 프레임과 반환 박스의 원본 픽셀 좌표 계약은 기존 2차와 같다.

## 팀 실행 패키지 설치

Apple Silicon macOS 15 이상에서 저장소 루트의 프로젝트 가상 환경을 사용한다. 팀 전달본 `RoadEye_주야간_872x672_지원_실행패키지.zip`에 원본 가중치와 FP32 Core ML 패키지 12개, 네이티브 브리지와 소스, 검증 기록이 포함돼 있다. 다른 기기에서는 기존 [2차 실행 방법](phase2.md)을 사용한다.

아래 명령은 새 체크아웃에서 실행한다. 파일을 검증한 후 가중치와 실행 자산만 설치한다.

```sh
(
  set -eu
  archive="$HOME/Downloads/RoadEye_주야간_872x672_지원_실행패키지.zip"
  printf '%s  %s\n' e3f8fde30dc32e397591f5f0f1708560e9a9f02daa2b0e0d72fdd3810925e720 "$archive" | shasum -a 256 -c -
  staging=$(mktemp -d)
  trap 'rm -rf "$staging"' EXIT
  unzip -q "$archive" 'RoadEye_Night/weights/*' 'RoadEye_Night/compiled_models/*' 'RoadEye_Night/coreml_bridge.dylib' -d "$staging"
  mkdir -p weights/coreml
  cp -R "$staging/RoadEye_Night/weights/." weights/
  cp -R "$staging/RoadEye_Night/compiled_models" "$staging/RoadEye_Night/coreml_bridge.dylib" weights/coreml/
)
python -m roadeye.detection.example --config configs/detection-coreml.json --device mps --video input.mp4
```

통합 앱은 기존 명령에서 `--detection-config configs/detection-coreml.json --device mps`를 사용한다. Python에서는 `with open_detector(Path("configs/detection-coreml.json"), device="mps") as detector:`로 열고 같은 객체에 `detect(frame)`을 반복 호출한다. `open_detector`는 `roadeye.detection.candidate`에서 가져온다. CLI는 CPU 내부 스레드를 1개로 설정한다. 같은 프로세스에서 다른 추론기를 동시에 운영할 때에는 호스트가 스레드 설정을 관리하고 `with load_detector(...) as detector:`를 사용한다.

## 측정 범위

팀 패키지에서 872×672 국내 원본 40장을 순서대로 재생했을 때 첫 프레임은 559.2 → 28.1ms였다. 독립 프로세스의 모델 준비 중앙값은 2.49 → 4.47초였다. 두 수치는 각각 탐지 호출 시간과 모델 생성 시간이다. 기존과 동일한 letterbox 결과가 640·768·960 입력에서 각각 384×640·448×768·544×960 또는 512×640·608×768·768×960에 맞으면 해당 모델을 사용한다. 이외 형상은 기존 MPS 실행 경로를 사용하며 첫 호출이 더 오래 걸릴 수 있다. 추적, 거리 추정과 경고 표시까지의 지연은 별도 측정한다.
