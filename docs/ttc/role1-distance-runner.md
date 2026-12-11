# 1번 거리 실행기

현재 프레임의 [원본 좌표 탐지 박스](../object-detection/contract.md)에서 객체별 거리(m)를 계산합니다. KITTI 인계본에서 검증한 식 `fy_px × 클래스 대표 높이(m) ÷ 박스 높이(px)`를 사용합니다. 추정값은 카메라 광학 중심을 기준으로 한 전방 광축 깊이입니다.

## 저장된 탐지 JSONL에 거리 붙이기

저장소를 설치한 Python 3.11 이상 환경에서 실행합니다. 거리 계산은 탐지 JSONL과 카메라 설정을 입력으로 받아 Python 표준 라이브러리로 실행합니다.

```bash
python -m roadeye.distance --config configs/distance-kitti-0011.toml --detections detections.jsonl --out distances.jsonl
```

`detections.jsonl`은 프레임당 한 줄입니다. 다음은 형식을 확인할 수 있는 합성 예시입니다.

```json
{"video_id":"front_approach.mp4","frame_index":10,"timestamp_ms":1000,"detections":[{"class_id":0,"bbox_xyxy":[100,140,160,240],"detection_index":0,"detection_token":"f10-d0"}]}
```

응답은 `video_id`, `frame_index`, `timestamp_ms`와 각 박스의 `detection_index`, `detection_id`, `detection_token`, `class_id`를 잇습니다. 입력에 순번이 없으면 배열의 0부터 시작하는 순번을 쓰고, 시각이나 식별자를 모르면 `null`로 남깁니다. 탐지 0건은 `distances: []`를 반환합니다. 프레임 누락 구간과 프레임 입력 순서를 그대로 유지하며, 출력 경로는 새 파일이어야 합니다.

CLI는 모든 줄을 저장한 뒤, 쓰기에 사용한 파일이나 임시 디렉터리의 열린 핸들로 완성 결과를 게시합니다. 출력 볼륨에서 기존 파일을 보호하는 이름 변경 또는 하드 링크를 지원해야 합니다. macOS에서 임시 디렉터리가 추가 접근 제어권한(ACL)을 상속하는 경우, 결과를 쓰기 전에 오류를 표시합니다. 결과 게시 후 임시 출력 정리에 실패하면 경고와 남은 경로를 표시하고 성공으로 종료합니다.

각 박스의 `distance_m`, `valid`, `reason`을 확인하세요. 유효한 거리에는 `valid: true`, `reason: null`이 붙습니다. 계산 불가 박스에는 `distance_m: null`, `valid: false`와 사유가 붙습니다.

| 주요 사유 | 조건 |
| --- | --- |
| `invalid_bbox` | 유한한 네 좌표, 양의 폭·높이 또는 원본 좌표 범위 조건 위반 |
| `severe_truncation` | 입력에서 `severely_truncated: true`로 표시한 박스 |
| `vertical_frame_boundary` | 박스가 보정 설정의 영상 위·아래 경계 허용 범위에 걸림 |
| `missing_class_height` | 대표 높이 없는 클래스. KITTI 프로필의 이륜차(ID 2)가 해당 |
| `invalid_distance` | 계산 결과가 유한한 양수 범위를 벗어남 |

## 4번 앱에서 현재 박스로 호출

[통합 PR #51](https://github.com/RoadEye-Team/roadeye/pull/51)의 `DistanceSource`에 실행기를 넘길 수 있습니다. 프레임마다 전달받은 박스로 계산하며 탐지 순번과 토큰은 앱이 발급한 값을 그대로 반환합니다.

```python
from roadeye.app.role2 import Role2Tracking  # PR #51에 있는 통합 코드
from roadeye.distance import HeightPriorDistance

distance = HeightPriorDistance.from_config("configs/distance-kitti-0011.toml")
role2 = Role2Tracking(distance)
```

기존 `optical_distance_batch`가 응답의 프레임 키, 순번, 토큰, 거리 정의를 검사합니다. 실행 식별자는 `role1_bbox_height_v1`, 이 보정 식별자는 `kitti_tracking_0011_p2`입니다. KITTI 연결에서 진단용 TTC 표시를 확인할 때는 앱에서 `TtcConfig(use_diagnostic_speed=True)`를 지정합니다.

## 카메라 보정과 적용 범위

- KITTI Tracking `0011` 좌측 카메라의 `P2` 수직 초점거리 721.5377px과 원본 박스 좌표 1242×375를 사용합니다. 1242×376 인계 MP4의 맨 아래 한 행은 인코딩 패딩입니다. 패딩을 제외한 원본 좌표를 그대로 사용합니다.
- 차량(ID 0) 1.5012235m, 보행자(ID 1) 1.720672m, 자전거(ID 3) 1.7333005m는 KITTI 개발 분할의 대표 높이입니다. 가림과 박스 잘림에 따라 거리 오차가 커질 수 있습니다. `valid`는 계산 가능 여부를 뜻합니다.
- 다른 카메라에는 해당 카메라와 입력 해상도의 `fy_px`, 원본 크기, 클래스 대표 높이를 확인한 뒤 별도 TOML을 지정합니다. 입력 프레임의 카메라와 좌표계 확인은 호출자가 맡습니다.
- 차 앞범퍼에서 상대 차량까지의 간격과 경고용 속도로 쓰려면 별도 기하 보정과 검증이 필요합니다. 현재 `camera_optical_z` 값은 2번 진단용 속도에 전달됩니다.

## 확인 방법

저장소의 개발 환경에서 단위 테스트를 실행합니다.

```bash
python -m unittest discover -s tests -p 'test_distance_runner.py' -v
```

팀 인계본 `RoadEye_TTC_Role1_Final_Handoff.zip`의 `integration_0011/results/decoded/detector_requests.jsonl`을 입력으로 사용하면 86프레임의 거리 응답을 재생성할 수 있습니다. 결과를 같은 폴더의 `detector_distances.jsonl`과 대조합니다. 검증 자료와 요약은 [PR #49](https://github.com/RoadEye-Team/roadeye/pull/49)에 기록되어 있습니다.
