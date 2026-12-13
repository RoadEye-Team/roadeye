# Core ML 기반 야간 객체 검증기의 구성과 평가

야간 검증기는 PR #67의 1280 fast 탐지 결과 중 보행자·이륜차·자전거 후보를 검토한다. 차량은 그대로 유지한다. 통합 앱은 검증과 자전거 좌표 보정을 마친 결과로 경로 진입 여부를 판정하고, 같은 결과를 추적과 충돌 예상 시간(TTC) 계산에 사용한다.

## 통합 앱에서 실행

Apple Silicon macOS 15 이상에서 프로젝트 가상 환경을 활성화한다. 팀 배포본 `RoadEye_Detection_dev_fca8275.zip`의 `weights/`를 저장소 루트의 같은 경로에 복사한다. 기본 모델과 네이티브 브리지 외에 `weights/coreml/compiled_models/night-recall-1280-fast/`와 `weights/coreml/night-verifier/`가 필요하다. 차선 기반 경로를 사용할 때는 차선 모델도 별도로 설치한다.

팀 배포본은 저장소에 등록된 SHA-256 값으로 검증한다. 같은 터미널에서 직접 빌드한 모델을 사용했다면 이전에 설정한 값이 우선 적용되어 팀 배포본을 불러오지 못할 수 있다. 두 모델을 모두 팀 배포본으로 교체할 때는 실행 전에 다음 명령으로 이전 설정을 해제한다.

```sh
unset ROADEYE_FAST_RECALL_MANIFEST_SHA256 ROADEYE_VERIFIER_MANIFEST_SHA256
```

직접 빌드한 모델을 사용할 때는 앱을 실행할 터미널에서 각 빌드가 출력한 검증값을 환경 변수로 설정한다. [고속 모델](coreml.md#야간-고속-프로필)은 `ROADEYE_FAST_RECALL_MANIFEST_SHA256`, 야간 검증기는 `ROADEYE_VERIFIER_MANIFEST_SHA256`에 지정한다. 한 모델만 팀 배포본으로 교체하는 경우 해당 변수만 해제한다.

[명령 생성 화면](../../../app-configurator.html)의 객체 탐지 항목에서 **RoadEye 2차 + 1280 Fast + 야간 검증·자전거 보정**을 선택하거나, 기존 실행 명령의 `--detection-config`에 [검증 포함 설정](../../../configs/detection-night-recall-1280-verified.json)을 지정한다. 파일과 카메라의 기본 탐지 설정은 각각 2차 통합 모델과 F1이다. 기존 `fast` 설정에서는 검증 전 결과를 확인할 수 있다.

```sh
python -m roadeye.app --input night_5.mp4 --out runs/night-verified \
  --detection-config configs/detection-night-recall-1280-verified.json

python -m roadeye.app --camera 0 \
  --detection-config configs/detection-night-recall-1280-verified.json
```

장치 옵션은 생략하거나 `--device mps`로 지정한다. 검증기 파일이 누락되거나 해시가 일치하지 않으면 초기화를 중단한다.

야간 확률이 0.10 이상인 프레임에 검증을 적용한다. 영상이나 해상도가 바뀌거나 프레임 번호가 끊기면 자전거 연속 관측 이력을 초기화한다. 주간 프레임과 탐지 오류가 발생한 프레임을 사이에 두고 이력을 이어 가지 않는다. 시각 정보가 없는 입력은 독립 이미지로 처리한다.

파일 실행 시 `frames.jsonl`의 `night_verification`에 적용 여부(`applied`), 야간 확률(`night_probability`), 후보 수(`input`), 통과 수(`kept`), 제외 수(`rejected`)와 사유별 건수(`reasons`)를 기록한다. 검증 도중 오류가 발생하면 해당 프레임에는 `detector_status=error`와 빈 탐지 목록을 기록한다.

### 검증 모델의 응답 지연과 오류 처리

통합 앱의 `verified` 설정은 FP16 검증 모델과 경계값 재검사용 FP32 모델을 각각 별도 프로세스에서 실행한다. 초기화 이후 각 추론 요청의 응답 대기 시간은 1초이다. 한 프레임에서 후보 수에 따라 여러 번 요청할 수 있으므로 프레임 전체의 처리 시간은 이보다 길 수 있다.

응답 제한 시간을 넘기면 해당 프로세스를 종료한다. 앱은 해당 프레임에 `DETECTOR ERROR`를 표시하고 검증 전 후보를 추적기에 전달하지 않는다. 카메라 화면에서는 다음 프레임을 처리하거나 `q` 또는 `Esc`로 종료할 수 있다. 종료된 검증 모델이 필요한 프레임은 계속 오류로 처리되므로 야간 검증을 다시 사용하려면 앱을 재실행한다.

## 통합 앱 적용 전후 비교

Apple M4 Pro에서 1920×1080 주행 영상 세 편을 동일한 순서로 처리하였다. 차선 기반 경로(`--path lane`), 추적(`--tracker role2`), 거리 추정(`--distance role1`, `distance-blackbox-1080p-assumed.toml`)과 TTC 진단을 켜고 탐지 설정만 변경하였다. 객체 탐지와 검증에는 Core ML을 사용하였다. 차선 인식은 컴파일된 차선 모델이 없어 `auto` 설정에 따라 ONNX Runtime의 Core ML 실행 공급자를 사용하였다.

| 영상 | 프레임 수 | 1280 fast 탐지 수 | 검증 후 탐지 수 | 경로 판정 불가 프레임 수(전후 동일) |
|---|---:|---:|---:|---:|
| day_5 | 196 | 1,563 | 1,563 | 2 |
| night_4 | 398 | 1,953 | 650 | 30 |
| night_5 | 293 | 2,723 | 1,297 | 107 |

주간 영상에서는 모든 프레임에서 검증 단계를 건너뛰었으며, 클래스와 좌표, 신뢰도가 기존 결과와 일치하였다. 야간 영상에서는 총 4,676개 중 2,729개를 제외하였다. 이는 프레임별 탐지 수를 합산한 값이다. 전체 영상에 대한 정답 라벨이 없어 제외한 후보 중 실제 오탐의 비율은 산출하지 않았다.

`night_4`의 144번 프레임에서는 트럭과 겹친 이륜차 후보를 제외하고 트럭을 유지하였다. `night_5`의 70번 프레임에서는 도로 우측 공사 구분대에 표시되던 박스가 사라졌으며, 전체 후보 9개 중 차량 4개가 남았다.

887프레임 모두에서 탐지와 추적이 정상 처리되었다. 차선이 검출되지 않거나 유효한 양쪽 경계를 찾지 못한 139프레임은 두 설정에서 일치하였다. 카메라 입력 경로에는 `night_5`의 첫 75프레임을 순서대로 공급하였다. 실제 Core ML 모델로 계산한 검증 결과는 파일 실행과 일치하였다. 실물 카메라의 영상 수집과 화면 표시는 시험 범위에서 제외하였다.

검증 모델을 별도 프로세스로 분리한 후 같은 세 영상을 다시 처리하였다. 887프레임의 탐지 결과와 검증 사유, 경로 판정, 추적 ID 및 TTC가 분리 전과 모두 일치하였다.

응답 지연 시험에서는 카메라 입력 경로로 야간 프레임과 주간 프레임을 차례로 공급하였다. FP16과 FP32 프로세스를 각각 일시 정지하고, FP32 시험에서는 경계값 재검사를 강제로 실행하였다. 두 시험 모두 응답이 없었던 야간 프레임에 `DETECTOR ERROR`가 표시되고 추적기에 전달된 탐지 수는 0개였다. 다음 주간 프레임에서 차량 8대와 보행자 1명을 탐지했으며, 모의 키 입력으로 종료할 수 있었다.

## 준비와 빌드

Apple Silicon macOS 15 이상에서 [팀 실행 패키지](coreml.md#팀-실행-패키지-설치)의 검증된 `weights/coreml/coreml_bridge.dylib`와 프로젝트 가상 환경을 사용한다. 저장소 루트에서 실행한다. 변환 시에만 coremltools가 필요하다. Torch 2.15.0은 coremltools 9.0에서 버전 경고가 나와 실제 로드와 판정 비교를 별도로 확인하였다.

```sh
python -m pip install 'coremltools==9.0'
(
  set -eu
  srcdir=$(mktemp -d)
  trap 'rm -rf "$srcdir"' EXIT
  cp scripts/night_verifier_coefficients/*.npy "$srcdir/"
  curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o "$srcdir/resnet18.pth"
  python scripts/build_night_verifier_coreml.py --source "$srcdir" --out weights/coreml/night-verifier
)
```

변환기는 공개 ResNet18의 SHA-256을 확인하고 저장소의 학습 계수 세 파일을 결합한다. 출력 경로가 이미 있으면 덮어쓰지 않는다. 빌드 마지막 줄의 `Verifier manifest SHA256` 뒤 64자리를 별도로 보관한다. 패키지마다 이 값이 달라질 수 있다. 로더는 전달받은 해시로 파일 목록을 확인한 뒤 모델별 파일을 검증한다.

## 동작 확인

장치나 모델 파일 없이 규칙과 호출 계약을 검사할 수 있다.

```sh
PYTHONPATH=src python -m unittest discover -s tests -p 'test_night_verifier.py'
```

아래 예시에서는 빌드 때 보관한 해시를 사용한다. 합성 입력에서 차량은 유지되고 트럭 하단에 겹친 오토바이는 제외되어 `1 vehicle_lower_edge`가 출력된다.

```sh
PYTHONPATH=src python - '빌드에서 출력한 64자리 해시' <<'PY'
import sys
from pathlib import Path
import numpy as np
from roadeye.detection.night_verifier import open_night_verifier

assets = Path("weights/coreml")
frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
boxes = [
    dict(class_id=0, class_name="vehicle", confidence=0.95, bbox_xyxy=[100, 10, 260, 200]),
    dict(class_id=2, class_name="motorcycle", confidence=0.45, bbox_xyxy=[125, 150, 180, 193]),
]
with open_night_verifier(assets / "night-verifier", assets / "coreml_bridge.dylib",
                         manifest_sha256=sys.argv[1]) as verifier:
    kept, rejected = verifier.apply(frame, boxes, timestamp_ms=0)
    print(len(kept), rejected[0]["reason"])
PY
```

실제 영상에서는 영상마다 검증기 인스턴스를 생성하거나 `reset()`을 호출한다. 프레임마다 원본 uint8 BGR 이미지, 탐지기가 반환한 원본 픽셀 좌표의 객체 목록과 밀리초 단위 시각을 전달한다. 이전 시각과 같거나 더 이른 시각, 또는 250 ms 초과 간격에서 이력을 초기화한다. `apply()`에서 `KeyboardInterrupt` 등 예외가 발생하면 이력을 비운 뒤 예외를 호출자에게 다시 전달한다. 검증 실패 후 같은 프레임을 다시 검증하면 연속 관측은 처음부터 센다. 독립 이미지에는 시각을 생략한다.

추적에는 `kept`만 사용한다. `rejected`에는 제외 이유가 있다. 검증에 성공한 프레임의 추적을 재시도할 때는 `apply()`를 다시 호출하지 않고 기존 `FrameContext`와 `kept`를 그대로 `SegmentTracker.update()`에 전달한다. 같은 시각으로 다시 검증하면 관측 이력이 초기화되어 복구된 자전거가 빠질 수 있다. 추적기에 저장된 같은 프레임의 탐지 결과와 달라지면 `conflicting_frame` 오류가 발생한다.

위 예시처럼 `open_night_verifier()`를 직접 호출하면 기본적으로 호출 프로세스에서 Core ML을 실행한다. 통합 앱과 동일한 방식으로 시험하려면 `isolated=True`를 지정한다.

## 학습과 판정 기준

- YOLO와 ResNet18의 가중치를 고정했다. 주변 14%를 포함한 128×128 RGB 영역의 512차원 특징을 사용한다. 개발 야간 160장과 내부 야간 249장에서 동일 종류 정답과 IoU가 0.50 이상인 양성과 0.25 이하인 음성을 사용하였다.
- `heads.npy`는 공통 표본 3,888개와 차량 하단 음성 2,103개로 학습한 세 분류기다. 외형과 함께 차량 하단 겹침, 움직임, 주황색 반사면, 직전 프레임을 확인한다. 차량 하단 표본 비중 0.38은 실험값이다. 해당 표본을 뺀 대조에서 정탐 수가 같고 오탐이 32개 더 적어 새 주행에서 추가 비교가 필요하다.
- `bike.npy`는 공통 표본 3,888개에 자전거 1,310개와 다른 종류 1,960개를 더해 학습한 전용 분류기다. 두 분류 단계는 클래스 균형을 적용한 로지스틱 회귀(C=10)를 사용하였다. 영상에서 탈락한 자전거 후보를 복구하려면 세 프레임 연속으로 겹쳐야 한다. 원래 점수를 유지하므로 새 영상에서 0% 표시가 가능하다.
- `reg.npy`는 자전거 후보 246개로 학습한 릿지 회귀(α=5)다. 긴 변 100 px 미만에 예측 이동량의 25%를 반영한다. 보정 해제와 비교해 자전거 정탐이 3개 늘고 오탐이 12개 줄었다.
- 각 배치는 후보 4개를 FP16으로 처리한다. FP16 단독에서는 502장 중 4장의 판정이 달라져 선형 점수가 경계에서 0.03 이내인 후보를 FP32로 재검사한다.

## 검증 기록

[모델별 학습 과정과 평가표](logs/night-evaluation/README.md) · [트럭·구분대 오탐 사례](logs/night-evaluation/outcomes.md) · [앞차 추적과 경로 판정](logs/night-evaluation/tracking.md)

[고정 160장과 외부 342장](logs/night-verifier/evaluation.csv)에서 #67의 1280 fast 후보를 같은 클래스의 정답과 점수순으로 IoU 0.50 이상일 때 일대일 매칭했다. pr67은 원본, v2는 공통 검증, bike는 자전거 보정까지 포함한 결과다. 비차량 세 클래스의 정탐은 509개에서 479개로, 오탐은 5,005개에서 1,937개로 줄었다. 작은 자전거 장면 한 곳에서는 40개 모두 놓쳤다. 평가 결과를 보고 규칙을 선택했으므로 독립적인 최종 시험으로 해석할 수 없다.

[실제 영상 집계](logs/night-verifier/video_counts.csv)에서 `verified`는 보정 후 결과를 의미한다. `night_4`에서는 중심이 트럭(ID 1) 하단에 위치하고 면적의 70% 이상이 트럭과 겹치는 이륜차 박스를 집계하였다. 위치 기준은 `dev`의 트럭 박스이다. `night_5`에서는 첫 120프레임에서 중심 좌표가 x > 1200, y > 650인 비차량 박스를 집계하였다. 영상 전체의 정답 라벨이 없어 지정 영역 내 후보 수의 변화만 비교하였다.

[M4 Pro 처리 시간 측정](logs/night-verifier/speed.csv)에서는 동일한 탐지 후보를 두 검증기에 입력하고 측정마다 실행 순서를 바꾸었다. 영상 691프레임에서 프레임당 평균 검증 시간은 MPS 5.62 ms, Core ML 1.41 ms였다. 초기화, 차선 인식, 추적, TTC 계산 및 영상 저장 시간은 제외하였다.

[재빌드 후 대조 기록](logs/night-verifier/audit_mixed.json)은 저장된 탐지 후보를 재생하여 MPS와 Core ML 혼합 정밀도(`mixed`)의 결과를 비교한 자료이다. `changed`는 두 결과의 클래스·점수·순서가 다르거나 박스 좌표 차이가 0.1 px를 초과한 프레임 또는 이미지의 수이다. 클래스 순서는 차량, 보행자, 이륜차, 자전거로 동일하며 입력 유형에 따라 집계 방식이 다르다.

- **주행 영상**(`night_4.mp4`, `night_5.mp4`)의 `counts`는 각 영상의 전체 프레임에서 검증 후 유지된 탐지 박스 수를 클래스별로 합산한 배열이다. 동일한 객체가 여러 프레임에서 탐지되면 프레임마다 집계한다.
- **정지 이미지**(`test` 160장, `external` 342장)의 `MPS`와 `mixed`는 각 평가 자료의 클래스별 집계표이다. 각 행에는 해당 클래스의 정답 수(GT), 정탐 수(TP), 오탐 수(FP)가 순서대로 기록되어 있다.
