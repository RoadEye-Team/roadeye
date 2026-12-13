# 차선 검출과 자차로 추정, 차로 변경 감지

RoadEye는 전방 영상에서 차선을 찾고, 차량이 달리는 차로의 좌우 경계를 선택합니다. 이 경계로 객체의 경로 진입 여부를 판단할 영역을 만들고, 연속 영상에서는 차로 변경 방향과 확정 시각을 기록합니다. [차로 문서](../../../docs/lane/README.md) · [V3 모델 결과보고서](../../../docs/lane/field-report/README.md)

| 목적 | 실행 방법 | 결과 |
| --- | --- | --- |
| 차선과 경로만 빠르게 확인 | `python -m roadeye.lane.example --video drive.mp4` | 기본값 `--lane-change keep`에서 차로 변경 판정은 꺼져 있습니다. |
| 차로 변경 과정을 분석 | 위 명령에 `--lane-change auto --diagnostics` 추가 | 관측·예측 경계, 상태, 경로 확장과 확정 시각을 확인합니다. |
| 객체 탐지와 함께 평가 | `python -m roadeye.app --input drive.mp4 --out runs/app-lane --path lane` | 차로 변경을 추적하고 경로를 안정화해 객체 안팎을 판정합니다. 앱에서 `--path`를 생략하면 고정 사다리꼴입니다. |

## 설치와 첫 실행

Python 3.11 이상에서 저장소 루트를 기준으로 실행합니다. [차로 가중치 폴더](https://drive.google.com/drive/folders/1JNrZzfBZSZEbnv2VXaQF78eJQCEq0tsJ?usp=drive_link)에서 모델을 준비하세요. 가중치와 주행 영상은 저장소에 포함되지 않습니다. 아래 `drive.mp4`는 직접 준비한 MP4 경로로 바꿉니다. [UFLDv2 예제 영상](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/blob/master/example.mp4)도 사용할 수 있습니다.

- V3 ONNX 파일을 `weights/roadeye-lane.onnx`에 둡니다. 평가에 쓴 파일의 SHA-256은 `bfa06a2d8fa1`로 시작합니다. CPU 실행과 자동 전환에 사용합니다.
- Apple Silicon에서 컴파일 모델을 사용하려면 압축을 푼 폴더를 `weights/coreml/compiled_models/roadeye-lane.mlmodelc`에 둡니다. 두 모델을 함께 쓸 때는 같은 학습본에서 변환한 파일로 맞춥니다.

```bash
python -m pip install -e '.[lane]'
mkdir -p runs
python -m roadeye.lane.example --video drive.mp4 --lane-change auto \
  --device cpu --diagnostics --no-display \
  --output-jsonl runs/lane.jsonl.gz
```

창에서 확인하려면 `--no-display`를 빼고, 결과 영상을 저장하려면 `--output-video runs/lane.mp4`를 추가합니다. 기본 영상 인코더는 `mp4v`입니다. macOS에서 FFmpeg와 하드웨어 인코더를 사용할 수 있으면 `--video-encoder videotoolbox`를 선택할 수 있습니다. 창은 `q` 또는 `Esc`로 닫습니다. `--no-display`에는 저장 경로가 하나 이상 필요합니다.

기본 미리보기에서 파란 선은 검출 차선, 노란 선은 자차로 경계, 녹색은 주행 경로입니다. `--diagnostics`는 원시 검출점, 곡선, 추적 상태와 처리 시간을 추가합니다. JSONL 파일명 끝에 `.gz`를 붙이면 압축합니다. `timestamp_ms`는 첫 프레임부터의 경과 시간이며 이후 시각을 얻지 못하면 `null`입니다.

macOS에서 FFmpeg의 VideoToolbox를 사용할 수 있으면 진단 패널이 포함된 MP4와 JSONL을 함께 저장할 수 있습니다.

```bash
mkdir -p runs
python -m roadeye.lane.example --video drive.mp4 \
  --lane-change auto --diagnostics --video-encoder videotoolbox \
  --no-display --output-video runs/lane_overlay.mp4 \
  --output-jsonl runs/lane_frames.jsonl.gz
```

## 통합 앱과 미리보기의 차이

통합 앱은 [프로젝트 실행 안내](../../../README.md)에 따라 객체 탐지 가중치도 준비합니다. `--out`에는 비어 있는 새 폴더를 지정합니다.

```bash
python -m roadeye.app --input drive.mp4 --out runs/app-lane \
  --path lane --lane-config configs/lane.toml --lane-device auto
```

- **정지 이미지**는 `PathEstimator.estimate_path(frame)`으로 한 장씩 계산합니다. 입력은 원본 BGR, 결과는 원본 픽셀 좌표입니다. 공통 관측 길이, 좌우 순서, 차로 폭과 사이에 다른 경계가 있는지 검사합니다.
- **미리보기 영상**은 기본 설정에서 `VideoPathEstimator`를 씁니다. `--lane-change auto`를 켜고 출발·공유·목표 경계를 모두 현재 관측과 연결할 수 있으면 두 차로를 합쳐 변경 방향에 여유를 둡니다. `--detection-config configs/detection.toml`과 해당 가중치를 준비하면 객체도 표시합니다. 박스 하단 중앙점이 경로 안이나 경계 위에 있으면 녹색, 밖이면 회색입니다. 경로가 없을 때 박스는 녹색으로 보이지만 `in_path` 값은 `null`입니다.
- **통합 앱 영상**은 `--path lane`에서 `IntegratedVideoPathEstimator`를 씁니다. 기본 설정에서는 LK 광류와 도색 정보로 경계를 보강하고, 목표 차로로 이동할 때 경로를 보간합니다. 프레임 간격이 250ms를 넘으면 보간 이력을 초기화하고 해당 프레임의 기본 추정 결과를 사용합니다. 경로를 얻지 못하면 고정 사다리꼴을 노란 선으로 표시하고 객체 판정에 사용합니다. 원래 실패 상태와 사유는 유지합니다. 통합 앱은 화면 가장자리에서 잘린 박스와 보닛선 설정도 [안팎 판정](../app/judge.py)에 반영합니다.

직접 연동할 때는 영상별로 추정기를 만들어 `update(frame, frame_index=..., timestamp_ms=...)`를 시간순으로 호출합니다. 다른 영상으로 바꾸거나 재생 위치를 옮길 때는 `reset()`으로 이력을 비웁니다. [앱 연결 코드](../app/lane_path.py) · [영상 안정화](integrated.py)

## 프레임 기록 읽기

[차로 설정](../../../configs/lane.toml)은 화면 가로 중앙을 차량 기준점으로 두고 영상 높이 85%에서 경계의 횡이동을 비교합니다. 일반 주행 경로에는 좌우로 각각 차로 폭의 0.5배를 더합니다. `[lane_change]`의 기본 접근 시간은 300ms, 정착 시간은 500ms입니다.

| JSONL의 필드 | 해석 |
| --- | --- |
| `path.lanes` / `path.ego_lane` | 검출·추적 차선과 그중 선택한 자차로 좌우 경계입니다. |
| `path.path_polygon` / `path.fallback_polygon` | 화면과 판정에 쓰는 경로 영역과 통합 앱의 대체 영역입니다. `status="unavailable"`이면 원래 경로는 `null`입니다. `reason`에서 원인을 확인합니다. |
| `path.observation` | 시간 추적 시 이번 관측을 반영한 `observed`, 이전 경로를 유지한 `held`, 미출력 `unavailable`을 구분합니다. |
| `path.lane_change.state` | `keep` 유지, `approaching` 접근, `changing` 변경 중, `settling` 정착 중, `unknown` 판정 보류입니다. |
| `path.lane_change.event` | 변경이 확정된 프레임에서 한 번 집계합니다. 방향은 `event.direction`, 확정 시각은 `confirmed_ms`입니다. `transition_ms`는 일반 추적의 정착 시작 또는 복구 시 통과 후 첫 관측 시각입니다. |
| `path.lane_change.recent_event` / `path.path_transition` | 앱의 확정 안내 유지와 경로 보간 정보입니다. `reacquire`는 경로를 다시 찾는 과정입니다. 두 필드는 변경 횟수 집계에서 제외합니다. |

예를 들어 미리보기 로그에서 확정된 변경만 출력하려면 다음 명령을 실행합니다.

```bash
python - <<'PY'
import gzip, json
with gzip.open("runs/lane.jsonl.gz", "rt", encoding="utf-8") as records:
    for line in records:
        row = json.loads(line)
        event = (row["path"].get("lane_change") or {}).get("event")
        if event:
            print(row["video_id"], event["direction"], event["confirmed_ms"])
PY
```

기본값 `temporal_path = true`에서는 미리보기의 변경 판정을 꺼도 시간 평활화가 동작합니다. 미리보기의 기본 추적기는 마지막 유효 관측 후 400ms 미만까지 경로를 보류합니다. 통합 앱은 한쪽 경계가 계속 관측될 때 별도 기준을 적용합니다. 변경 추적에서는 공유 경계를 최대 650ms 공백 뒤에 재연결할 수 있고, 복구 중 목표 차로 관측이 180ms 넘게 끊기면 정착 시간을 다시 셉니다. [시간 추적](temporal.py) · [재연결](change_recovery.py) · [경로 유지 조건](continuity.py)

시간 평활화를 끄면 기본 영상 추적기로 돌아갑니다. 이때는 `lane_change.state`와 방향이 남아도 `event`가 기록되지 않으므로 위 집계 방식은 기본 설정에서 사용하세요. 변경 중 출발 경계가 사라진 경우의 미리보기 합성 예시는 다음과 같습니다.

```json
{"video_id":"drive.mp4","frame_index":204,"timestamp_ms":6800,"path":{"status":"unavailable","reason":"missing_source_lane","lanes":[[[220,400],[190,720]],[[640,400],[700,720]]],"ego_lane":null,"path_polygon":null,"lane_change":{"state":"settling","direction":"left","source":"video"}},"detections":[{"class_id":0,"class_name":"vehicle","confidence":0.9,"bbox_xyxy":[520,400,600,500],"in_path":null}]}
```

## 추론 장치와 모델 교체

미리보기의 `--device`와 앱의 `--lane-device`가 차선 추론 장치를 정합니다. 앱의 `--device`는 객체 탐지용입니다.

- 기본 설정의 `auto`는 Apple Silicon에서 컴파일한 Core ML 모델을 먼저 시도합니다. 실패하면 별도 프로세스의 ONNX Runtime Core ML, 이후 ONNX Runtime CPU 순으로 전환합니다. 추론 중 전환하면 같은 프레임을 다시 처리합니다.
- `coreml`은 ONNX Runtime의 Core ML 공급자를 지정하고, `cpu`는 ONNX Runtime CPU를 사용합니다. `coreml_weights`를 생략한 `auto`는 ONNX Runtime에서 지원하는 경우 Core ML을 우선합니다.
- 미리보기의 `--weights`는 지정한 ONNX를 사용합니다. 앱에서는 별도 TOML을 `--lane-config`로 지정합니다. TOML의 상대 경로는 설정 파일 기준입니다. ONNX 모델을 비교할 때는 `--lane-device cpu` 또는 `--lane-device coreml`을 명시하세요. `auto`에서 ONNX만 바꾸면 같은 컴파일 모델이 계속 실행될 수 있습니다.

## 학습 및 라벨 검수

AI Hub 71258의 원본 차선 주석을 자차로 좌우와 양쪽 바깥 경계의 네 슬롯으로 변환합니다. V2는 여러 높이에서 경계를 배정하고, V3는 일부 슬롯을 보정하고 하단을 연장합니다. 연장한 좌표는 학습용 추정값이므로 위치 정확도를 평가할 때는 원본 관측 주석을 사용합니다.

[라벨 검수](../../../docs/lane/label-pilot.md) · [V1과 V2 비교](../../../docs/lane/label-slot-review.md) · [변환 및 Colab 학습](../../../docs/lane/colab-training.md) · [Kaggle 학습](../../../notebooks/lane/train-kaggle.ipynb) · [로컬 V3 학습](../../../docs/lane/local-training.md)
