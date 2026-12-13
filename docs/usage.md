# RoadEye 실행 옵션과 추적 API

[프로젝트 소개와 설치](../README.md) · [파일 및 폴더 분석](#파일-및-폴더-분석) · [TTC 위험 단계](#ttc-위험-단계) · [객체 추적 예제](#추적-api-사용법)

이 문서는 [카메라 입력과 영상 기반 TTC를 지원하는 버전](https://github.com/RoadEye-Team/roadeye/tree/3428097677d6b2f55621d37b875ecee0c9e89563)을 기준으로 합니다. 명령은 저장소 루트에서 가상 환경을 활성화한 뒤 실행합니다. [실행 설정 페이지](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/app-configurator.html)를 로컬 브라우저에서 열면 입력 방식과 모델에 맞는 명령을 만들 수 있습니다.

## 탐지 모델 선택

| 사용 조건 | 설정 | 준비할 파일 |
| --- | --- | --- |
| 파일 입력 기본값 | [2차 주야간 통합](../configs/detection-candidate-night-v2.json) | [배포 ZIP의 가중치와 조명 분류 파라미터](object-detection/handoffs/phase2.md) |
| 카메라 기본값 | [F1](../configs/detection-final.toml) | 위 ZIP의 `weights/f1-best.pt` |
| 사전 학습 모델로 비교 | [YOLO11n](../configs/detection.toml) | [공식 가중치와 해시 검사](../README.md#객체-탐지-개발-환경) |

Apple Silicon에서 야간 오탐 검증과 자전거 보정을 함께 사용하려면 [통합 앱 명령 생성 화면](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/app-configurator.html)에서 **RoadEye 2차 + 1280 Fast + 야간 검증·자전거 보정**을 선택합니다. 파일과 카메라 모두 같은 [검증 포함 설정](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/configs/detection-night-recall-1280-verified.json)을 사용합니다. [가중치 설치와 실행 예시](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/night-verifier.md#통합-앱에서-실행)

야간 보행자·이륜차·자전거 재현율을 우선하는 설정은 같은 2차 모델의 가중치를 설치한 뒤 파일 입력에 다음과 같이 적용합니다.

```sh
python -m roadeye.app --input night.mp4 --out runs/night-recall --detection-config configs/detection-night-recall-1280.json
```

Apple Silicon에서 **2차 통합 모델과 야간 보조 모델을 모두 Core ML로 실행**하려면 추가 모델을 설치하고 위 명령의 설정을 `configs/detection-night-recall-1280-coreml.json`으로 바꿉니다. [Core ML 보조 모델 설치 및 지원 입력](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/coreml.md#1280-야간-보조-탐지-함께-사용)

야간 확률 0.10 이상에서 YOLO26m과 quality1을 1280픽셀로 추가 실행합니다. 보행자와 이륜차는 각각 0.037, 0.033 초과를 채택합니다. 자전거는 YOLO26m에서 0.005 초과, quality1에서 0.003 초과를 채택합니다. YOLO26m의 하한만 0.003으로 낮춘 비교에서 고정 야간 160장의 자전거 정탐은 62개로 같고 오탐은 533→593개, 외부 야간 342장의 정탐은 55→57개, 오탐은 1,949→1,991개였습니다. 장치를 생략하면 2차 모델은 CPU, 보조 모델은 MPS 지원 환경에서 MPS를 사용합니다. `--device cpu`는 두 모델 경로 모두 CPU로 실행합니다. 고정 야간 테스트 160장의 클래스별 재현율은 각각 70.89%, 50.00%(4/8), 53.45%였고 네 클래스 전체에서 프레임당 평균 6.76개의 오탐이 발생했습니다. [야간 클래스별 운영 지표와 AP](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/docs/object-detection/handoffs/logs/night-recall-1280/metrics.csv)

### 탐지기 설정과 개발 환경 검사

[이미지와 영상 탐지 예제](object-detection/handoffs/issue-15.md#바로-실행하기) · [F1 검증과 호출 예제](object-detection/handoffs/issue-20.md) · [F1 시험 결과](object-detection/handoffs/issue-21.md) · [모델 비교와 오류 사례](object-detection/handoffs/issue-19.md)

기본 TOML 설정의 `weights_sha256`에는 YOLO11n 공식 배포 파일의 해시가 들어 있습니다. 자체 학습 모델로 교체할 때는 `weights` 경로와 학습 결과에 기록한 SHA-256을 함께 지정하고, `model_kind`를 `finetuned`로 바꾼 뒤 COCO 대응표를 제거합니다. 로더는 Ultralytics를 호출하기 전에 가중치를 검증합니다.

[YOLO11n 환경 검사](../README.md#객체-탐지-개발-환경) 출력에서 `task`는 `detect`, `class_count`는 80입니다. Mac GPU도 확인하려면 같은 환경 검사 명령에 `--device mps`를 붙입니다. 가중치 취득과 검사에는 프로젝트 데이터가 필요하지 않습니다. 코드 형식은 `ruff format src tests`로 맞추며 설정은 `pyproject.toml`에 있습니다.

[탐지 입출력 및 클래스 계약](object-detection/contract.md) · [기본 설정](../configs/detection.toml) · [Mac 검증 결과와 Colab 재현 절차](object-detection/handoffs/issue-14.md)

[데이터 v1.1 인수 검사와 예비 학습](object-detection/handoffs/issue-16.md) · [탐지 평가 실행과 B0 검증 결과](object-detection/handoffs/issue-17.md)

## 차로 인식 MP4 미리보기

차로 미리보기와 아래 `--path lane` 예제는 [시연 버전 차선 모델 안내](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/src/roadeye/lane/README.md)에 따라 팀 가중치에서 `weights/roadeye-lane.onnx`를 준비한 뒤 실행합니다. `main`에서 실행할 때는 [버전별 모델 경로](../README.md#차선-인식과-카메라-입력)를 확인하세요.

## 통합 실행 프로그램

### macOS 카메라 실시간 분석

iPhone의 연속성 카메라가 FaceTime의 비디오 메뉴에 나타나는지 확인한 뒤 FaceTime을 종료하고 저장소 루트에서 실행합니다. `--camera`의 기본 장치 번호는 `0`입니다. 내장 카메라가 열리면 `--camera 1`처럼 OpenCV에서 사용할 장치 번호를 지정합니다. 터미널에서 카메라 접근 권한을 요청하면 허용합니다. [Apple 연결 안내](https://support.apple.com/ko-kr/102546)

```bash
python -m roadeye.app --camera
python -m roadeye.app --camera 1 --device mps --path lane --fps 20
```

카메라 모드는 F1을 기본 탐지 모델로 사용합니다. `--fps`로 목표 처리율을 정하며 기본값은 15입니다. 화면 좌측 하단에 경로 상태, 실제/목표 FPS, 처리/예산 시간(ms), 연산 여유율을 표시합니다. 최근 약 1초 동안의 분석과 오버레이 합성 시간을 평균하고, 목표 프레임 시간 중 그 평균을 빼고 남은 비율을 여유율로 표시합니다. `--input`과 `--out`은 생략하고, 결과 영상·프레임 로그·캡처는 저장하지 않습니다. `q`, `Esc` 또는 `Ctrl+C`로 종료합니다.

### 파일 및 폴더 분석

`--input`에는 영상·이미지 파일 또는 이들이 든 폴더를, `--out`에는 비어 있는 새 폴더를 지정합니다. 기본 탐지 모델은 2차 주야간 통합 모델(`configs/detection-candidate-night-v2.json`)이며, 가중치는 [2차 모델 안내](object-detection/handoffs/phase2.md)대로 준비합니다. 기본 YOLO11n(B0)은 `--detection-config configs/detection.toml`, F1은 `--detection-config configs/detection-final.toml`로 바꿉니다. 추론 장치는 `--device cpu`처럼 바꿀 수 있습니다.

```bash
python -m roadeye.app --input /path/to/drive.mp4 --out runs/app/drive
python -m roadeye.app --input /path/to/videos --out runs/app/batch --show
```

입력 파일마다 `--out/<파일명>/` 아래에 `overlay.mp4`(이미지는 `overlay.<확장자>`)와 `frames.jsonl`이 생기고, 실행 전체 기록은 `--out/run.json`에 남습니다. `--show`는 처리 중 화면을 띄우며 `q` 또는 `Esc`로 멈춥니다. `--path none`은 판정할 경로가 없는 경우처럼 모든 객체를 회색 "경로 판정 불가"로 표시하고, `--no-track`은 추적 ID를 붙이지 않습니다.

기본 경로는 [통합 설정](../configs/app.toml)의 고정 사다리꼴입니다. 차선을 따라가는 경로는 `--path lane`으로 켭니다. [차로 설정](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/configs/lane.toml)의 `auto`는 Apple Silicon에서 컴파일된 Core ML 모델을 먼저 실행합니다. 로드나 추론이 실패하면 별도 프로세스에서 `weights/roadeye-lane.onnx`를 ONNX Runtime Core ML로 실행하고, 이 단계도 실패하면 ONNX Runtime CPU로 전환합니다. `--lane-device cpu`와 `--lane-device coreml`은 각각 ONNX Runtime의 CPU와 Core ML을 직접 선택합니다. 설치와 다른 모델의 경로 지정은 [차로 인식 안내](https://github.com/RoadEye-Team/roadeye/blob/3428097677d6b2f55621d37b875ecee0c9e89563/src/roadeye/lane/README.md)를 참고하세요.

영상은 차로 변경까지 추적하고, 이미지는 한 장씩 계산합니다. 차선을 찾지 못한 프레임(`status: "unavailable"`)은 통합 설정의 고정 사다리꼴로 대신 판정해 안은 녹색, 밖은 회색으로 표시하고, 사다리꼴은 `path.fallback_polygon`에 기록하며 화면에 노란 선으로 그립니다. 경로 모듈의 `status`·`reason`은 그대로 남아 차선 실패 구간은 문제 사례(`path_unavailable`)로도 모입니다. 0.5차로 여유는 경로 모듈이 넣은 다각형을 그대로 쓰며, 검출 차선은 결과 화면에 파란 선으로 함께 그립니다.

영상의 `--path lane`은 차선 모델과 LK·도색 복구를 사용해 현재 차로의 경계를 이어줍니다. 목표 차로의 양쪽 경계가 모델에서 여러 프레임에 걸쳐 관측되면 경로를 보간합니다. 프레임 간격이 250ms를 넘으면 보간 이력을 초기화하고 해당 프레임의 기본 차로 추정 결과를 사용합니다. 시간 스무딩과 외곽선 평활화를 거친 `path.path_polygon` 하나를 화면과 차량 안팎 판정에서 함께 씁니다. 변경 중에는 화면에 진행·확정 문구를 띄우고, 보간 중에는 `path.path_transition`에 방향과 진행률을 기록합니다.

```bash
python -m roadeye.app --input /path/to/drive.mp4 --out runs/app/drive-lane --path lane
```

| 출력 | 내용 |
| --- | --- |
| `frames.jsonl` | 프레임마다 한 줄. [통합 프레임 규격](object-detection/contract.md#통합-프레임-규격)의 `video_id`, `frame_index`, `timestamp_ms`, `detections`에 `img_w`, `img_h`, `detector_status`, `tracking_status`, `path`, `proc_ms`를 더합니다. 객체마다 `track_id`, `in_path`, `in_path_reason`, `display`와 TTC 필드(`distance_m`, `speed_status`, `closing_speed_mps`, `diagnostic_closing_speed_mps`, `ttc_s`, `risk`, `ttc_reason`, `ttc_speed_source`)를 더합니다. 필드는 모드와 상관없이 항상 기록하고, 값이 없으면 `null`입니다. `tracking_status`는 기본 추적 모드에서 `ok`(ID 제공), `clock_unavailable`(촬영시각이 없어 ID·TTC 없음, 정지 이미지 등), `error`(추적 처리 예외)이고, ByteTrack 모드는 `app_tracker`, 추적 끔은 `off`입니다. |
| `cases.jsonl`, `cases/` | 문제 사례 목록과 캡처. 경로 인식 실패(`path_unavailable`)·탐지 오류(`detector_error`)·추적 오류(`tracking_error`)·위험 경고(`risk_warning`)는 연속 구간마다 한 줄과 첫 프레임 캡처, 추적 ID가 사라졌다 다시 나타난 탐지 끊김(`detection_gap`)은 다시 나타난 프레임을 캡처합니다. 경로 밖 객체의 끊김은 목록에만 남기며, 종류마다 캡처는 30장까지입니다. `--no-cases`로 끕니다. |
| `run.json` | 실행 인자, 장비·패키지 버전, 판정 설정, 시각 취득 방식(OpenCV 디코더 시각, 첫 프레임 기준), 입력별 프레임 수·종료 사유·탐지 오류 수·문제 사례 수·처리 fps |

판정 기준점은 박스 하단 중앙 `((x1+x2)/2, y2)`이고, 경로 다각형 안이나 경계 위면 경로 안입니다. 보닛선 높이(`hood_y_ratio`)를 설정하면 기준점의 y는 `min(y2, hood_y_ratio × 프레임 높이)`가 되므로, 보닛 아래까지 내려온 박스는 설정 전후로 판정이 달라질 수 있습니다. 차선과 고정 사다리꼴 모두 쓸 수 없어 판정할 경로가 없으면 회색 "경로 판정 불가"(`display: "path_unknown"`)로 표시하고 `in_path`에 `null`을 씁니다. 화면 좌우 한쪽 끝에 닿은 잘린 박스는 경로 밖으로 처리하며, 이 거리와 최소 박스 높이, 보닛선 높이, 고정 경로 꼭짓점은 [통합 설정](../configs/app.toml)에서 바꿉니다. 탐지 예외가 난 프레임은 `detector_status`를 `error`, `detections`를 `[]`로 기록하고 다음 프레임을 처리합니다.

### TTC 위험 단계

기본 추적 모드(`--tracker role2`)에서는 프레임마다 최종 주행 경로 안에 있는 차량·보행자·오토바이·자전거의 TTC를 계산합니다. 경로에는 차선 인식 실패 시 사용하는 기본 사다리꼴도 포함됩니다. 현재 거리를 양수인 접근속도로 나눠 TTC를 계산한 경우, 1.3초 미만은 빨강, 1.3초 이상 2초 미만은 주황입니다.

거리 기반 TTC에 필요한 접근속도가 없을 때는 연속된 원본 프레임에서 객체 내부 특징점 사이의 간격 변화를 측정합니다. 좌우 이동은 팽창과 분리하고, 새로 검출한 객체는 현재 특징점을 직전 영상으로 역추적합니다. 특징점이 부족하면 확인된 동일 객체의 잘리지 않은 박스에서 폭과 높이의 변화를 여러 프레임에 걸쳐 확인합니다. 숫자 TTC는 첫 줄에 `TTC: 1.8s`, 클래스와 탐지 신뢰도는 다음 줄에 `V: 93%`처럼 표시합니다. 영상 기반 TTC의 `risk`는 비워 둡니다. 첫 관측이나 속도 준비 중에는 `TTC: ...`를 표시합니다. 측정값 만료, 거리 불일치, 입력 부족 등으로 계산할 수 없거나 접근 추세가 없으면 `TTC: N/A`를 표시합니다. 프레임 로그의 `ttc_speed_source`, `image_ttc_status`, `image_expansion`에서 계산 방법과 근거를 확인할 수 있습니다. `--no-ttc-diagnostic-continuity`로 영상 추정을 끄고, `--no-ttc-diagnostic`으로 검증된 경고용 속도만 쓸 수 있습니다.

#### 거리 추정과 TTC 산출 조건

기본 설정인 `--distance none`에서는 거리값을 입력하지 않습니다. `--distance role1 --distance-config <카메라 설정 TOML>`을 지정하면 [거리 추정 실행기](ttc/role1-distance-runner.md)가 현재 프레임의 탐지 박스를 기준으로 거리를 계산합니다. 설정 경로와 SHA-256은 `run.json`의 `ttc.distance_config`에 기록됩니다.

- KITTI 0011에는 `configs/distance-kitti-0011.toml`을 사용합니다. 국내 1920×1080 블랙박스용 `configs/distance-blackbox-1080p-assumed.toml`은 수평 화각을 100도로 가정한 미검증 설정입니다.
- `image_width`와 `image_height`는 영상 해상도와 일치해야 합니다. 단, KITTI 원본 1242×375를 MP4 1242×376으로 저장할 때 발생하는 1 px 인코딩 패딩은 허용합니다. 크기가 일치하지 않으면 추적 ID는 유지하되 거리값을 연결하지 않고 경고를 기록합니다. 영상 기반 TTC도 산출할 수 없는 경로 내 객체에는 `ttc_reason`을 `distance_size_mismatch`로 기록합니다.
- `--distance replay --distance-replay <거리 응답 JSONL> --distance-replay-requests <그 응답의 탐지 요청 JSONL>`을 지정하면 저장된 거리 응답을 동일한 프레임에 적용합니다. 각 인덱스의 클래스가 일치하고 박스 간 IoU가 0.5 이상이어야 합니다. 탐지 순서나 개수가 다르면 해당 프레임은 거리값이 없는 것으로 처리합니다.

Role2 추적 모듈은 검증된 범퍼 거리 프로필이 있는 경우에만 경고용 속도(`closing_speed_mps`)를 반환합니다. 카메라 광축 거리에는 진단용 속도만 반환합니다. 기본 설정에서는 진단용 속도로도 TTC를 계산하며 계산에 사용한 속도의 출처를 `ttc_speed_source`에 기록합니다.

Role2는 촬영 시각을 기준으로 ID와 속도 이력을 연결합니다. 디코더에서 촬영 시각을 제공하지 않는 프레임(`timestamp_ms: null`, `tracking_status: "clock_unavailable"`)에서는 기존 추적을 종료하고 다음 프레임부터 새 ID를 부여합니다. `--tracker bytetrack`은 TTC를 계산하지 않으며, 촬영 시각 누락으로 추적이 중단되지 않습니다. 두 방식의 ID 연속성을 비교할 때는 이 차이를 고려해야 합니다.

## 추적 API 사용법

`roadeye.tracking`은 실행·영상·구간마다 객체 ID를 부여합니다. 아래 두 명령은 같은 예제 영상에서 추적 결과를 프레임별 JSONL로 출력합니다. [실행 예시](../README.md#실행-방법)와 다른 위치에 압축을 풀었다면 `CLIPS`를 해당 경로로 바꿉니다. 영상 모드는 2차 모델 가중치를 사용합니다.

```bash
CLIPS=runs/RoadEye_Task4_Phase2_Clips
python -m roadeye.tracking.example --run-id demo --jsonl "$CLIPS/01_vehicle_approach_detections.jsonl"
python -m roadeye.tracking.example --run-id demo --video "$CLIPS/01_vehicle_approach_input.mp4" --device mps
```

다음 예제에서는 두 차량을 동시에 탐지한 후 거리 추정 모듈이 첫 번째 차량의 거리만 반환한 경우를 다룹니다. 거리 및 경로 모듈에 각 `observation`과 프레임 문맥을 전달하며, 응답에는 실제 처리한 관측의 토큰이 포함됩니다.

```python
from dataclasses import asdict
from roadeye.tracking import FrameContext, SegmentTracker

tracker = SegmentTracker("demo", "clip.mp4", 0)
context = FrameContext("demo", "clip.mp4", 0, 0, 0.0)
detections = [
    {"class_id": 0, "class_name": "vehicle", "confidence": 0.9, "bbox_xyxy": box}
    for box in ([10, 20, 50, 65], [200, 20, 245, 70])
]
frame = tracker.update(context, detections)  # 영상에서는 detector.detect(frame_bgr)를 전달
first, second = (a.observation for a in frame.objects)
distances = {
    **asdict(context), "source": "synthetic", "method_id": "example", "calibration_id": "v1",
    "objects": [{
        "detection_index": first.detection_index, "detection_token": first.detection_token,
        "measurement_kind": "observed", "measured_timestamp_ms": 0.0,
        "range_ref": "front_bumper_longitudinal", "distance_m": 18.0, "quality": "ok",
    }],
}
routes = [
    {"detection_token": second.detection_token, "state": "out_of_path"},
    {"detection_token": first.detection_token, "state": "in_path"},
]
rows = frame.join(distances, routes)
assert [r["track_id"] for r in rows] == [1, 2]
assert rows[0]["distance"]["distance_m"] == 18.0 and rows[1]["distance"] is None
assert [r["route"]["state"] for r in rows] == ["in_path", "out_of_path"]
```

- `association`은 현재 박스의 신원 판정입니다. `confirmed`부터 새 거리 이력을 시작할 수 있습니다. `reuse_speed_history`는 직전의 유효 이력을 이어도 되는지 나타냅니다. `frame.join()`은 현재 거리까지 확인하며, 거리 누락 시 해당 행을 `distance=None`, `reuse_speed_history=False`로 반환합니다. 잘못 연결된 배치는 예외로 거절합니다.
- 빈 탐지 배열도 `update`에 전달합니다. `frame.events`에서 첫 소실은 `track_unobserved`, 마지막 관측 후 350ms를 넘긴 트랙은 `track_ended`로 받습니다. 시각이 불명이면 `timestamp_ms=None`을 전달합니다. 이 경우 기존 ID를 종료하고 현재 박스에 새 ID를 붙입니다.
- 탐색 시 `tracker.reset("demo", "clip.mp4", 1)`처럼 새 구간을 열고 이후 프레임 문맥에도 같은 구간을 씁니다. 재시작은 새 실행 또는 구간, 영상 변경은 새 영상 문맥을 사용합니다. 동일 구간의 최근 64프레임에 대한 동일 입력 재시도는 기존 결과를 돌려줍니다.

### 객체별 상대접근속도

같은 구간에 `SegmentSpeed`를 하나 만들고 빈 프레임까지 순서대로 전달합니다. 위 예제의 첫 프레임은 신원을 확인하는 동안 속도를 보류합니다.

```python
from roadeye.tracking import SegmentSpeed

speed = SegmentSpeed(*context.scope)
rows = speed.update(frame, distances)
assert rows[0]["speed_status"] == "ambiguous_identity"
assert rows[0]["closing_speed_mps"] is None
```

확인된 관측 5개가 400ms 이상 이어지면 최근 600ms·최대 64개 거리의 모든 쌍에서 접근속도 중앙값(m/s)을 구합니다. 접근은 양수, 이탈은 음수, 정지는 0입니다. 거리 응답은 m, 시각은 ms입니다. 거리 기준·출처·방법·보정이 바뀌거나 관측이 끊기면 새 이력을 시작합니다.

| 거리 입력 | 속도 출력 |
| --- | --- |
| `range_ref="camera_optical_z"`, KITTI 정답은 `source="ground_truth"` | 광축 깊이 감소율을 `diagnostic_closing_speed_mps`에 기록합니다. |
| `range_ref="front_bumper_longitudinal"`, 합성 거리 또는 검증 프로파일이 없는 관측 | `estimate_only`와 진단값을 반환합니다. 거리 오차가 불명이면 `error_m`은 `None`입니다. |
| 같은 범퍼 축의 `source="measured"`, `measurement_kind="observed"`, 검증된 방법·보정·오차 범위 | 물리 제약을 통과하면 `valid`와 `closing_speed_mps`를 반환합니다. |
| 예측 거리·거리 누락, 모호한 신원, 이력 부족, 물리 제약 모순 | 속도는 `None`입니다. `speed_status`로 보류 사유를, 응답이 있는 경우 `range_provenance`로 출처와 기준축을 확인합니다. |

`SegmentSpeed(..., profile=validated_profile)`의 `ValidatedProfile`은 통합 코드에서 독립 검증한 방법·보정 ID, 거리 적용 범위와 오차, 속도·가속도 상한, 같은 시계에서 허용한 지연(ms)으로 구성합니다. 기본값은 `None`입니다. 관측 쌍별 속도 범위의 교집합이 비거나 연속 구간의 평균속도가 가속도 상한과 모순이면 `inconsistent_range`로 이력을 끊습니다. 경고용 점속도에는 모든 거리 오차 구간을 통과해 그 속도로 끝나는 공통 궤적도 필요합니다. 등속 또는 각 관측 간격을 절반씩 나눈 구간별 등가속도 궤적으로 이를 확인합니다. 허용된 모든 운동을 포함하는 외부 범위까지 비면 이력을 끊고, 궤적을 확인할 수 없는 경계 사례는 `trajectory_unconfirmed`로 보류합니다. 현재 가능한 속도 범위를 중앙값이 벗어나면 `changing_speed`로 보류합니다.

`speed.view(display_ms)`는 마지막 프레임을 같은 영상 시계의 표시시각으로 조회합니다. `speed_timestamp_ms`는 점속도의 관측시각이며, `speed_interval_mps`와 `distance_interval_m`은 `interval_timestamp_ms` 시점의 범위입니다. 허용 지연을 넘으면 `stale`, 거리 하한이 0 이하이면 `possible_contact`로 경고용 수치를 비웁니다.

### 프레임 확정과 현재 화면 조회

실행 중인 스트림은 하나의 `FrameDelivery`가 소유합니다. 위 예제의 차량 2대와 거리·경로 응답을 그대로 사용할 수 있습니다.

```python
from roadeye.tracking import FrameDelivery

core = FrameDelivery(*context.scope)
assert core.accept(context, detections, distances, routes) == "accepted"
assert core.accept(context, detections, distances, routes) == "replay"
view = core.view(context, display_ms=0.0)
assert [r["path_status"] for r in view["objects"]] == ["in_path", "out_of_path"]
```

거리 추정 실행기의 광축 응답은 원본 요청에 넣은 프레임 문맥과 탐지로 `optical_distance_batch(context, detections, response, method_id=..., calibration_id=...)`를 호출해 변환합니다. 실행기를 호출하기 전에 각 탐지의 `Observation.capture(context, index, detection).detection_token`을 요청에 넣습니다(`roadeye.tracking.contract.Observation`). 응답의 프레임·토큰·인덱스·클래스를 대조합니다. `valid=false`인 객체는 `distance=None`과 실행기의 `distance_reason`을 유지합니다.

거리 수집 마감에는 `distances=None`으로 한 번 확정합니다. 최근 64프레임의 동일 입력은 수신 확인만 반환합니다. 충돌·역순·종료한 구간은 예외로 거절합니다. 탐색이나 재시작 시 `core.reset(run_id, video_id, 새_구간, profile=검증_프로파일)`로 전환합니다.

표시 루프는 새 입력이 없어도 현재 화면의 `FrameContext`와 같은 재생 시계의 단조 비감소 `display_ms`로 매번 조회합니다. `speed_timestamp_ms`의 점속도와 `interval_timestamp_ms`의 거리·속도 범위를 구분합니다. 경로 기한 `valid_until_ms`를 생략하면 촬영시각에만 경로를 인정합니다. 속도 기한은 프로파일의 `max_age_ms`이며 기본 프로파일이 없으면 촬영시각 이후 만료됩니다. 소실 이벤트는 `lost_tracks`의 `kind`, 마지막 관측시각 `last_seen_ms`, 마지막으로 경고용 속도가 유효했던 관측시각 `last_valid_ms`로 전달합니다. 경로 또는 속도가 불명인 경우 경계 판정은 `unknown`입니다.

차량 박스의 하단 이동률을 함께 보려면 구간을 시작할 때 `FrameDelivery(*context.scope, image_size_px=(width, height))`를 사용합니다. 영상·탐색 위치·크롭을 바꿀 때는 새 구간의 `reset`에도 원본 ROI 크기를 지정합니다. 통제 입력과 KITTI 0011 전체 프레임을 재생하는 명령, 실제 응답 및 단위는 [통합 프로그램의 프레임 조회 예제](../examples/README.md)에 있습니다.
