# Apple Silicon 환경의 Core ML 주야간 객체 탐지

Apple M4 Pro에서 2차 주야간 통합 모델을 FP32 Core ML로 실행하는 선택형 프로필이다. 주간에는 모델 3개, 야간에는 6개를 사용한다. 실행 초기에는 입력 크기별로 모델을 예열하고, 동일한 입력 크기의 모델 간에 텐서를 공유한다. 입력은 원본 BGR 프레임이며 탐지 박스는 기존 2차 모델과 동일하게 원본 픽셀 좌표로 반환한다.

## 팀 실행 패키지 설치

Apple Silicon macOS 15 이상에서 저장소 루트의 프로젝트 가상 환경을 사용한다. 팀 전달본 `RoadEye_주야간_872x672_지원_실행패키지.zip`에 원본 가중치와 FP32 Core ML 패키지 12개, 네이티브 브리지와 소스, 검증 기록이 포함돼 있다. 다른 기기에서는 기존 [2차 실행 방법](phase2.md)을 사용한다.

아래 명령은 새로 복제한 저장소에서 실행한다. 파일을 검증한 후 가중치와 실행 자산만 설치한다.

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

## 실행 지연 시간과 지원 입력 크기

872×672 해상도의 국내 원본 이미지 40장을 순차 처리한 결과, 첫 프레임 탐지 호출 시간은 559.2 ms에서 28.1 ms로 단축되었다. 반면 독립 프로세스에서 모델을 준비하는 데 걸린 시간의 중앙값은 2.49초에서 4.47초로 증가하였다. 기존과 동일한 letterbox 결과가 640·768·960 입력에서 각각 384×640·448×768·544×960 또는 512×640·608×768·768×960에 맞으면 해당 모델을 사용한다. 이외 형상은 기존 MPS 실행 경로를 사용하며 첫 호출이 더 오래 걸릴 수 있다. 추적, 거리 추정과 경고 표시까지의 지연은 별도 측정한다.

## 1280 야간 보조 탐지 함께 사용

기존 2차 Core ML 패키지를 먼저 설치한다. 추가 패키지는 YOLO26m과 quality1을 FP32로 변환한 입력 높이 4종에 대응하는 모델 8개를 담고 있다. 저장소 루트에서 팀 전달본을 설치하거나 기존 2차 가중치에서 직접 생성할 수 있다.

```sh
unset ROADEYE_RECALL_MANIFEST_SHA256
archive="$HOME/Downloads/RoadEye_1280_CoreML_4개입력.zip"
printf '%s  %s\n' 2218f20d0b5820ece996773413d7098d1c21dd21c38aba0da887f406248a5e83 "$archive" | shasum -a 256 -c - &&
  unzip -o "$archive" -d .
```

배포 ZIP 설치가 중단되면 같은 명령을 다시 실행한다. 검증한 ZIP의 파일로 불완전한 사본을 덮어쓴다. 자체 빌드와 배포 ZIP을 서로 다른 터미널에서 실행한다면 배포 ZIP을 실행할 터미널에서도 위의 `unset`을 적용한다.

직접 생성할 때는 프로젝트 가상 환경에서 다음을 실행한다. 변환 도구는 설치된 보조 모델을 실행할 때는 필요하지 않다.

```sh
python -m pip install 'coremltools==9.0'
python scripts/build_night_recall_coreml.py
```

배포 ZIP은 코드에 고정한 SHA-256으로 모델 파일 목록을 검증한다. 직접 빌드했다면 빌드 직후 출력된 `export ROADEYE_RECALL_MANIFEST_SHA256=...` 명령을 앱을 실행할 터미널에 적용한다. 이 값은 빌드 시점에 보관한다. 로더는 모델을 열 때 파일 목록과 패키지 내용을 검증하고, 검증한 바이트의 사본을 Core ML에 전달한다.

두 설치 방법 모두 모델을 `weights/coreml/compiled_models/night-recall-1280-v2/`에 둔다. 새 디렉터리가 없으면 기존 2종 입력 패키지(`night-recall-1280/`)를 읽는다. 통합 앱에서는 아래 명령을 사용한다. 명령 생성 화면에서도 객체 탐지를 **RoadEye 2차 + 1280 야간 보조**로 선택할 수 있다.

```sh
python -m roadeye.app --input night.mp4 --out runs/night-recall-coreml \
  --detection-config configs/detection-night-recall-1280-coreml.json
```

주간·야간 판별과 후보 선택 규칙은 PyTorch 야간 보조 설정과 같다. 지원 입력에서는 2차 모델 출력을 한 번 계산해 운영 탐지와 저점수 후보 생성에 재사용한다. 일반 FP32 프로필은 야간 확률이 0.10 이상이고 기본 박스가 297개 이하일 때만 두 보조 작업을 시작한다. 298개 이상이면 기본 결과를 바로 반환한다. 확장 패키지는 letterbox 후 높이×너비 736×1280, 768×1280, 992×1280, 1024×1280을 지원한다. 원본 너비×높이가 1920×1080, 1000×580, 872×672, 1000×790이면 각각 이 형상에 대응한다. 1000×580은 주간 기본 경로가 선택되고 야간 확률이 0.10 이상일 때 두 보조 모델도 Core ML에서 실행할 수 있다. 기본 모델의 입력 형상을 지원하면 기본 탐지는 Core ML에서 실행한다. 보조 모델만 입력 형상을 지원하지 않으면 출력 자리가 있을 때 해당 보조 모델을 PyTorch MPS로 실행한다. 기본 형상 자체를 지원하지 않는 프레임은 기존 MPS 경로를 사용한다.

M4 Pro에서 고정 야간 테스트 160장 모두에 두 보조 모델을 호출했다. 보행자·이륜차·자전거 재현율은 70.89%, 50.00%(4/8), 53.45%였고 외부 야간 342장에서는 63.66%, 68.13%, 63.95%였다. 고정 야간의 프레임당 탐지 호출 시간은 예열 후 중앙값 91.2ms, 95백분위 102.4ms였다. 보조 모델을 별도 프로세스로 옮긴 뒤 같은 M4 Pro에서 다시 측정한 값은 각각 85.5ms와 95.4ms였다. 고정 520장과 외부 342장의 클래스별 TP·FP·FN과 AP는 기존 측정과 일치했다. 디코딩·추적·렌더링은 측정 구간에서 제외했다. [분할별 Core ML 호출 횟수와 클래스별 지표](logs/night-recall-1280/coreml-metrics.csv)

지원 크기에서는 보조 모델과 입력 높이의 조합마다 작업 프로세스를 하나씩 실행한다. 각 프로세스에는 모델 준비와 첫 예열에 최대 90초, 이후 프레임당 네이티브 응답에 1초를 허용한다. 응답 기한을 넘기면 해당 프로세스를 종료하고 그 프레임에는 기본 결과와 정상 보조 경로의 후보를 사용한다. 다음 대상 프레임부터 종료된 모델과 입력 높이 조합만 MPS로 실행한다. 다른 모델과 높이는 계속 Core ML을 사용하며, 탐지기를 다시 열면 종료된 조합도 Core ML로 초기화한다. 검증 전 파일 읽기 상한은 보조 매니페스트 64 KiB, 모델 정의 16 MiB, 가중치 128 MiB다.

## 야간 고속 프로필

고속 탐지 결과를 그대로 사용하려면 아래의 `fast` 설정을 사용한다. 야간 오탐 검증과 자전거 복구·좌표 보정을 함께 적용하려면 고속 모델과 검증기를 모두 설치하고 [통합 앱의 verified 설정](night-verifier.md#통합-앱에서-실행)을 선택한다.

Apple Silicon macOS 15 이상에서 위의 팀 실행 패키지와 원본 가중치를 먼저 설치한다. 고속 프로필은 별도 폴더를 사용하므로 일반 FP32 보조 패키지는 생략해도 된다. 저장소 루트의 프로젝트 가상 환경에서 한 번만 변환한다.

```sh
python -m pip install 'coremltools==9.0'
PYTHONPATH=src python scripts/build_night_recall_coreml.py --fast
```

빌드가 성공한 후 마지막에 출력된 `export ROADEYE_FAST_RECALL_MANIFEST_SHA256=...` 명령을 보관하고 **앱을 실행할 터미널에서 적용**한다. 로더는 고속 패키지에 별도 검증값을 사용한다. 빌드가 중단되어 검증값을 보관하지 못했다면 해당 출력 폴더를 다른 위치로 옮긴 뒤 원본 가중치로 다시 빌드한다. 빌드 위치는 `weights/coreml/compiled_models/night-recall-1280-fast/`이며 기존 디렉터리는 덮어쓰지 않는다. 모델 파일과 네이티브 브리지는 Git에 포함되지 않는다.

```sh
PYTHONPATH=src python -m roadeye.app --input night.mp4 --out runs/night-fast \
  --detection-config configs/detection-night-recall-1280-fast.json
PYTHONPATH=src python -m roadeye.app --camera 0 --fps 18 \
  --detection-config configs/detection-night-recall-1280-fast.json
```

- 1280 보조 YOLO26m의 내부 연산만 FP16으로 변환한다. 기본 6개와 이륜차 보조 후보를 내는 quality1은 FP32를 유지한다. 고속 빌드는 보조 모델 2개에 높이 4종씩, 1000×580 야간 입력의 기본 YOLO26m에 필요한 576×960 패키지 1개를 생성한다. 고속 패키지의 파일 목록에 포함된 576×960 모델은 필수 검증 대상이다. 구형 설치의 별도 576×960 사본은 고속 패키지에 해당 모델이 없을 때만 확인한다. 별도 사본이 손상되면 경고를 남기고 미지원 형상에 기존 MPS 대체 경로를 사용한다.
- 같은 프레임의 밝기 판정, 모델 출력, 후보 결합 결과를 재사용한다. 고속 프로필은 야간 확률 0.10 이상에서 기본 모델과 보조 모델 작업을 함께 제출한다. 기본 박스 298개 이상이면 보조 결과를 버린다. 프레임을 건너뛰거나 이전 박스를 가져오지 않는다.
- Python에서만 별도 주기 실험이 필요하면 `roadeye.detection.night_recall.ScheduledRecall(detector, 3)`처럼 영상마다 새 객체를 만든다. 이때는 보조 모델 실행 시점을 기본 결과 확인 뒤로 미루고, 대상 프레임 3개 중 첫 프레임에서만 보조 모델을 실행한다. 아래 성능 측정은 주기 조절 없이 진행했다.

### 고속 프로필 검증 결과

M4 Pro에서 고정 야간 160장을 1000×580, 10 FPS MP4로 변환해 재생 속도 제한 없이 3회씩 처리했다. 두 설정 모두 기본 YOLO26m의 576×960 패키지를 사용하였다. 예열을 마친 뒤 앱의 읽기, 탐지, 고정 경로 판정, Role2 추적, 화면 합성 및 파일 저장을 포함했다. 실제 카메라, 추가 차선·거리 모델, 화면 창은 사용하지 않았다.

| 조건 | 1회 | 2회 | 3회 | 평균 FPS |
|---|---:|---:|---:|---:|
| 최적화 전 FP32 | 10.36 | 10.28 | 10.44 | 10.36 |
| 고속 프로필 최초 측정 | 18.49 | 18.61 | 18.64 | 18.58 |
| 고속 프로필 재빌드 후 PR 코드 재검증 | 18.00 | 18.00 | 18.14 | 18.05 |

재검증에서 8개 모델이 각각 480회 Core ML로 실행됐다. MPS 대체 호출과 탐지 오류는 0건이었다. 실제 카메라의 처리량과 장시간 구동은 별도 검증이 필요하다.

| 원본 평가셋 | 4종 mAP50–95, FP32 → 고속 | 이륜차 AP50–95, FP32 → 고속 |
|---|---:|---:|
| 고정 주간 360장 | 38.009 → 38.009% | 32.465 → 32.465% |
| 고정 야간 160장 | 23.371 → 23.395% | 7.459 → 7.459% |
| 외부 야간 342장 | 21.962 → 21.933% | 24.332 → 24.332% |

고정 야간의 이륜차 정답은 8개, 외부 야간은 91개다. 원본 862장에서 차량과 이륜차의 좌표와 점수는 일치했다. 외부 야간 보행자 정탐은 268건에서 270건, 오탐은 1,689건에서 1,730건으로 늘었다. MP4는 고정 야간과 같은 장면을 사용하였다. [조건별 정밀도·재현율·F1·AP 및 정오탐](logs/night-recall-1280/fast-metrics.csv)
