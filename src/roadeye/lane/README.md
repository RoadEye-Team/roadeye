# 차로 인식 MP4 미리보기

저장소 루트에서 `python -m pip install -e '.[lane]'`을 실행합니다. 기본 설정은 `weights/roadeye-lane.onnx`와 `weights/coreml/compiled_models/roadeye-lane.mlmodelc`를 사용합니다. 모델 파일은 [차로 가중치 폴더](https://drive.google.com/drive/folders/1JNrZzfBZSZEbnv2VXaQF78eJQCEq0tsJ?usp=drive_link)에서 준비하고, `--video`로 영상 경로를 지정합니다. 다른 모델을 쓰려면 `--weights`로 ONNX 파일을 지정하거나 `--config`로 별도 설정을 선택합니다.

```bash
python -m roadeye.lane.example --video test-videos/autobahn_lane_both.mp4 \
  --lane-change auto
```

기본값 `auto`는 Apple Silicon에서 `coreml_weights`에 지정된 컴파일 모델을 먼저 사용합니다. 로드나 추론이 실패하면 별도 프로세스에서 `weights`의 ONNX 모델을 ONNX Runtime Core ML로 실행합니다. 이 단계가 실패하거나 프로세스가 종료되면 ONNX Runtime CPU로 전환합니다. 추론 중 실패하면 같은 프레임을 다음 단계에서 다시 처리합니다. `coreml_weights`를 생략한 `auto` 설정은 ONNX Runtime이 지원하는 경우 Core ML을 우선 사용합니다. `--device coreml`과 `--device cpu`는 각각 ONNX Runtime의 Core ML과 CPU를 직접 선택합니다. `--weights`로 지정한 모델도 ONNX Runtime에서 실행됩니다. 설정의 상대 경로는 TOML 파일의 위치를 기준으로 해석합니다.

파란색은 검출 차선이고 노란색은 현재 차로의 경계입니다. 녹색은 주행 경로 영역이며, 기본 설정에서는 현재 차로의 양쪽을 차로 폭의 절반씩 넓혀 표시합니다. `q` 또는 `Esc`를 눌러 종료합니다. `--output-video /path/to/overlay.mp4`와 `--output-jsonl /path/to/frames.jsonl`로 결과를 저장할 수 있으며, `--no-display`는 저장 경로를 지정해 창 없이 실행할 때 사용합니다. JSONL의 `timestamp_ms`에는 첫 프레임부터의 경과 시간을 밀리초로 기록합니다. OpenCV에서 이후 프레임의 유효한 재생 시각을 얻지 못하면 `null`을 씁니다.

영상에서 차로 변경을 자동으로 추정하려면 실행 명령에 `--lane-change auto`를 추가합니다. 변경 중에는 출발 차로와 목표 차로를 하나의 영역으로 표시합니다. 기본 여유 폭은 목표 차로 폭의 절반이며, 변경 방향 바깥쪽에 더합니다. 화면과 JSONL의 `path.lane_change`에서 접근, 변경, 정착 상태와 방향을 확인할 수 있습니다. 시간이나 경계가 불확실한 프레임에는 `unknown`을 기록합니다. 판정 기준은 [차로 설정](../../../configs/lane.toml)의 `[lane_change]` 항목에서 조정합니다.

## 상세 오버레이 저장

```bash
mkdir -p runs
python -m roadeye.lane.example --video test-videos/day_1.mp4 \
  --lane-change auto --diagnostics --video-encoder videotoolbox \
  --no-display --output-video runs/day_1_overlay.mp4 \
  --output-jsonl runs/day_1_frames.jsonl.gz
```

`--diagnostics`는 원본 영상 옆에 패널을 붙입니다. 원시 차선 점, 이번 프레임의 관측 곡선, 시간 스무딩 곡선과 예측 경계, 평활화 전후 경로를 표시합니다. 패널에는 보류 시간, 차로 폭, 경계 위치, 차선별 관측 나이·횡속도·보정 비율, 차로 변경 상태와 확정 시각이 표시됩니다. JSONL에는 좌표와 프레임별 처리 시간도 저장됩니다. 확장자가 `.gz`면 gzip으로 압축합니다.

Apple Silicon에서 위 명령은 차로 추론에 Core ML, H.264 영상 저장에 FFmpeg VideoToolbox를 사용합니다. 객체 검출과 `in_path`도 확인하려면 `--detection-config configs/detection.toml --detection-device mps`를 추가합니다. 가중치를 설정 파일과 다른 위치에 뒀다면 `--detection-weights`에 경로를 지정합니다.

통합 프로그램에서 원본 BGR 프레임을 `PathEstimator(load_config(...)).estimate_path(frame)`에 전달합니다. 후보 경계 사이에 별도의 차선이 충분한 길이와 간격을 두고 관측되면 해당 경계 쌍을 제외합니다. 결과의 차선 및 다각형은 원본 픽셀 좌표를 쓰며, 경계를 확정할 수 없는 프레임은 `status="unavailable"`과 `path_polygon=null`을 반환합니다. 차량 기준점과 경계 판정 기준은 [차로 설정](../../../configs/lane.toml)에서 조정합니다. [공식 예제 영상](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2/blob/master/example.mp4)

자동 모드를 통합할 때는 영상별 `VideoPathEstimator(config)`를 만들고 `update(frame, frame_index=..., timestamp_ms=...)`를 프레임 순서대로 호출합니다. 횡이동은 매 프레임의 같은 높이(`reference_y_ratio`)에서 비교합니다. 기준 높이에서 경계가 관측되지 않으면 해당 차로의 위치 판정을 보류합니다. 같은 인스턴스로 다른 영상을 열거나 현재 영상의 위치를 옮길 때는 `reset()`으로 추적 상태를 초기화합니다.

## 시간 스무딩과 경로 보류

기본 `configs/lane.toml`은 `temporal_path = true`로 영상의 스플라인 맞춤, 프레임 간 스무딩, 경로 외곽선 평활화를 활성화합니다. 미리보기에서 차로 변경을 끄더라도 영상의 시간 스무딩은 동작합니다. 같은 가중치에서 기존 처리를 비교하려면 이 설정을 `false`로 바꿉니다. 정지 이미지와 유효 시각이 없는 영상 프레임에는 현재 검출점으로 맞춘 곡선과 경로 외곽선 평활화를 사용합니다.

영상에서 유효한 좌우 경계를 새로 얻지 못하면 마지막 유효 관측 시각으로부터 최대 400 ms 동안 `observation="held"`와 `status="ok"`를 반환합니다. 화면과 차량 `in_path`는 모두 `path_polygon`을 사용합니다. 400 ms에 보류가 만료되면 기존 탐지 불가 및 대체 경로 처리가 적용됩니다.

차로 변경 추적에서는 같은 추론에서 얻은 약한 후보도 최근 정상 관측과 곡선 모양이 일치할 때 사용합니다. 공유 경계가 최대 650 ms 동안 끊겨도 양쪽에서 같은 경계를 재관측하고 목표 차로에 정착하면 변경을 확정합니다. 재연결 판정의 정착 시간에는 실제 관측이 이어진 구간만 더합니다. 목표 차로 관측 공백이 180 ms를 넘으면 정착 시간을 다시 셉니다. 변경 이벤트는 `path.lane_change.event`에 기록합니다. 주행 경로 추적과 400 ms 보류에는 정상 관측을 사용합니다.

## 결과와 통합 확인

- 좌·우 차로 변경 구간에서 `settling` 뒤 `keep`으로 돌아오는지 확인합니다. 시간 스무딩을 끈 방식에서 변경 도중 출발 차로 경계를 확인할 수 없으면 변경 방향과 `missing_source_lane`을 남기고 `path_polygon=null`을 반환합니다. 공유 경계를 넘은 뒤에는 목표 차로가 계속 관측되는 동안 정착을 판단할 수 있습니다.
- YOLO도 같은 원본 프레임에 실행하려면 명령에 `--detection-config configs/detection.toml`을 추가하고, 해당 설정에 맞는 가중치를 준비합니다. 박스 하단 중앙점이 경로 안이나 경계 위에 있으면 녹색, 외부는 회색으로 표시합니다. 경로를 계산하지 못한 프레임에서는 검출 박스를 녹색으로 표시하고 `detections[].in_path`에 `null`을 기록합니다.
- 정지 이미지는 `cv2.imread(..., cv2.IMREAD_COLOR)`로 읽어 `PathEstimator(config).estimate_path(frame)`에 전달합니다. `imread`가 `None`을 반환하면 파일 경로를 확인합니다.

아래는 시간 스무딩을 끈 자동 추적에서 경로를 만들 수 없고 차량은 검출된 프레임의 합성 JSONL 예입니다. `timestamp_ms`는 영상 시작 기준 밀리초입니다.

```json
{"video_id":"drive.mp4","frame_index":204,"timestamp_ms":6800,"path":{"status":"unavailable","reason":"missing_source_lane","lanes":[[[220,400],[190,720]],[[640,400],[700,720]]],"ego_lane":null,"path_polygon":null,"lane_change":{"state":"settling","direction":"left","source":"video"}},"detections":[{"class_id":0,"class_name":"vehicle","confidence":0.9,"bbox_xyxy":[520,400,600,500],"in_path":null}]}
```
