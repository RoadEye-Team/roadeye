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

## 1280 야간 보조 탐지 함께 사용

기존 2차 Core ML 패키지를 먼저 설치한다. 추가 패키지는 YOLO26m과 quality1을 FP32로 변환한 입력 높이 4종에 대응하는 모델 8개를 담고 있다. 저장소 루트에서 팀 전달본을 설치하거나 기존 2차 가중치에서 직접 생성할 수 있다.

```sh
unset ROADEYE_RECALL_MANIFEST_SHA256
archive="$HOME/Downloads/RoadEye_1280_CoreML_4개입력.zip"
printf '%s  %s\n' 2218f20d0b5820ece996773413d7098d1c21dd21c38aba0da887f406248a5e83 "$archive" | shasum -a 256 -c - &&
  unzip -o "$archive" -d .
```

팀 ZIP 설치가 중단되면 같은 명령을 다시 실행한다. 검증한 ZIP의 파일로 불완전한 사본을 덮어쓴다. 자체 빌드와 팀 ZIP을 서로 다른 터미널에서 실행한다면 팀 ZIP을 실행할 터미널에서도 위의 `unset`을 적용한다.

직접 생성할 때는 프로젝트 가상 환경에서 다음을 실행한다. 변환 도구는 설치된 보조 모델을 실행할 때는 필요하지 않다.

```sh
python -m pip install 'coremltools==9.0'
python scripts/build_night_recall_coreml.py
```

팀 ZIP은 코드에 고정한 SHA-256으로 모델 파일 목록을 검증한다. 직접 빌드했다면 빌드 직후 출력된 `export ROADEYE_RECALL_MANIFEST_SHA256=...` 명령을 앱을 실행할 터미널에 적용한다. 이 값은 빌드 시점에 보관한다. 로더는 모델을 열 때 파일 목록과 패키지 내용을 검증하고, 검증한 바이트의 사본을 Core ML에 전달한다.

두 설치 방법 모두 모델을 `weights/coreml/compiled_models/night-recall-1280-v2/`에 둔다. 새 디렉터리가 없으면 기존 2종 입력 패키지(`night-recall-1280/`)를 읽는다. 통합 앱에서는 아래 명령을 사용한다. 명령 생성 화면에서도 객체 탐지를 **RoadEye 2차 + 1280 야간 보조**로 선택할 수 있다.

```sh
python -m roadeye.app --input night.mp4 --out runs/night-recall-coreml \
  --detection-config configs/detection-night-recall-1280-coreml.json
```

주간·야간 판별과 후보 선택 규칙은 PyTorch 야간 보조 설정과 같다. 지원 입력에서는 2차 모델 출력을 한 번 계산해 운영 탐지와 저점수 후보 생성에 재사용한다. 야간 확률이 0.10 이상이고 2차 모델의 기본 박스가 297개 이하일 때만 두 보조 작업을 시작한다. 298개 이상이면 기본 결과를 바로 반환한다. 확장 패키지는 letterbox 후 높이×너비 736×1280, 768×1280, 992×1280, 1024×1280을 지원한다. 원본 너비×높이가 1920×1080, 1000×580, 872×672, 1000×790이면 각각 이 형상에 대응한다. 1000×580은 주간 기본 경로가 선택되고 야간 확률이 0.10 이상일 때 두 보조 모델도 Core ML에서 실행할 수 있다. 기본 모델의 입력 형상을 지원하면 기본 탐지는 Core ML에서 실행한다. 보조 모델만 입력 형상을 지원하지 않으면 출력 자리가 있을 때 해당 보조 모델을 PyTorch MPS로 실행한다. 기본 형상 자체를 지원하지 않는 프레임은 기존 MPS 경로를 사용한다.

M4 Pro에서 고정 야간 테스트 160장 모두에 두 보조 모델을 호출했다. 보행자·이륜차·자전거 재현율은 70.89%, 50.00%(4/8), 53.45%였고 외부 야간 342장에서는 63.66%, 68.13%, 63.95%였다. 고정 야간의 프레임당 탐지 호출 시간은 예열 후 중앙값 91.2ms, 95백분위 102.4ms였다. 보조 모델을 별도 프로세스로 옮긴 뒤 같은 M4 Pro에서 다시 측정한 값은 각각 85.5ms와 95.4ms였다. 고정 520장과 외부 342장의 클래스별 TP·FP·FN과 AP는 기존 측정과 일치했다. 디코딩·추적·렌더링은 측정 구간에서 제외했다. [분할별 Core ML 호출 횟수와 클래스별 지표](logs/night-recall-1280/coreml-metrics.csv)

지원 형상에서는 보조 모델과 입력 높이의 조합마다 작업 프로세스를 하나씩 실행한다. 각 프로세스에는 모델 준비와 첫 예열에 최대 90초, 이후 프레임당 네이티브 응답에 1초를 허용한다. 응답 기한을 넘기면 해당 프로세스를 종료하고 그 프레임에는 기본 결과와 정상 보조 경로의 후보를 사용한다. 종료된 조합은 탐지기를 다시 열 때 복구된다. 검증 전 파일 읽기 상한은 보조 매니페스트 64 KiB, 모델 정의 16 MiB, 가중치 128 MiB다.
