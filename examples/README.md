# 객체 추적 결과 조회 및 상대접근속도 검증 예제

저장소 루트에서 Python 3.11 이상과 NumPy·SciPy를 사용한다. 새 환경은 `python -m pip install numpy scipy`로 준비한다. 아래 명령은 각각 한 줄에 하나의 전체 `view`를 출력한다.

**통제 입력 실험**에서는 시험용 범퍼 거리와 경로 응답 두 세트를 재생한다.

```sh
PYTHONPATH=src python examples/tracking_delivery.py
```

**KITTI 0011 재생 실험**에서는 거리 추정 모듈의 최종 배포 ZIP 경로를 지정한다. CPU에서 처리한 1242×375 입력의 탐지 배열과 거리 모듈의 응답을 사용한다. 출력에는 정상 조회 결과 86행과 지연 및 시각 반올림 예시 3행이 포함된다.

```sh
PYTHONPATH=src python examples/tracking_delivery.py --role1-zip ../RoadEye_TTC_Role1_Final_Handoff.zip
```

## 프레임별 처리 절차

하나의 `(run_id, video_id, segment_id)`에서 `FrameDelivery` 한 개를 유지한다. 탐지를 받은 순서와 숫자 표현을 보존해 원본 인덱스와 토큰을 발급한 뒤 거리 추정 모듈에 전송한다. [실행 예시](tracking_delivery.py)의 `camera_views`가 같은 절차로 저장된 응답을 연결한다.

```python
from roadeye.tracking import FrameContext, FrameDelivery, optical_distance_batch
from roadeye.tracking.contract import Observation

# 구간 시작 시 한 번
core = FrameDelivery(run_id, video_id, segment_id, image_size_px=(width, height))

# 프레임마다 원본 촬영시각(ms)을 유지한다.
ctx = FrameContext(run_id, video_id, segment_id, frame_index, timestamp_ms)
for i, det in enumerate(detections):
    det.update(
        detection_index=i,
        detection_token=Observation.capture(ctx, i, det).detection_token,
    )

# response는 이 요청의 전체 응답이며, 기한까지 도착하지 않으면 None이다.
batch = (
    None
    if response is None
    else optical_distance_batch(
        ctx, detections, response, method_id=method_id, calibration_id=calibration_id
    )
)
ack = core.accept(ctx, detections, batch)  # 경로가 있으면 네 번째 인수로 전달
view = core.view(ctx, display_ms=ctx.timestamp_ms)
```

`ack`의 `accepted`와 `replay`는 프레임 확정 상태를 나타낸다. 앱은 매 표시시각에 같은 `ctx`와 영상 시계로 조회해 `objects` 전체와 `lost_tracks`를 함께 처리한다. Role2 추적 모드에서는 화면과 기록에 제공된 `track_id`를 그대로 사용하고 ByteTrack 중복 호출을 생략한다. 프레임 안에서는 프레임 키·`detection_index`·`detection_token`으로 연결한다. 동일 ID의 연속성은 같은 구간 안에서만 유효하다. 거리 응답 행 순서는 자유이며, 불완전한 러너 응답·틀린 토큰은 변환 오류다. 기한에 확정한 프레임을 나중에 도착한 거리로 수정하면 `conflicting_frame`이다.

## KITTI 0011 추적 결과 조회 사례

공통 키는 `run_id="role1-kitti-0011-validation"`, `video_id="front_approach.mp4"`, `segment_id=0`이다. 표의 순번과 촬영시각이 나머지 프레임 키다. 객체 필드는 `view["objects"]` 각 원소에서 읽는다. 전체 토큰은 재생 출력에서 표본을 찾을 때 쓸 수 있다.

| 프레임 / 촬영 ms | 인덱스 / 트랙 ID | detection_token | 표시시각과 결과 |
| --- | --- | --- | --- |
| 0 / 0.0 | 3 / 4 | `79deee0fe7513c0adfd30c08ad171447490da1bcafe35781459122b909697afb` | 신규 ID. `speed_status`와 `box_motion.status` 모두 `ambiguous_identity`. |
| 1 / 100.0 | 3 / 4 | `e457f864a3133c969c1481453de3a235b191d1e9516fab18b0f8c60b609ba6c0` | 두 상태 모두 `warming_up`. 거리 21.35981 m, 속도와 이동률은 null. |
| 5 / 500.0 | 4 / 4 | `90672f03fd6f56126224dcd17e32e2b866160e10d09b72ceb11566e805d77d8a` | 500 ms에 `distance.distance_m=21.083777`, `speed_status=estimate_only`, `diagnostic_closing_speed_mps=+2.226754`, `box_motion.bottom_rate_per_s=+0.026723` (available). 같은 키를 501 ms에 조회하면 두 진단은 stale/null이며 촬영 거리만 남는다. |
| 5 / 500.0 | 1 / 1 | `2101acd3151d38bc68f3c8afe560c7a35d12ece29382a48e26e0958415ac4d0d` | `distance=null`, `distance_reason=vertical_frame_boundary`, `speed_status=missing_range`, `box_motion.status=invalid_box`. |
| 5 / 500.0 | 3 / 2 | `e08b84d3c739dce64cc317d89238c31f209fc408037d59b33dd13198f29e7f32` | 마지막 관측. 6번(600.0000000000001 ms)의 `lost_tracks`에 `kind=track_unobserved, track_id=2, last_seen_index=5, last_seen_ms=500.0, last_valid_ms=null`이 나온다. 소실 이벤트 자체에는 현재 탐지 토큰이 없다. |
| 7 / 700.0000000000001 | 3 / 4 | `7cd95b44689d2e9dcb41405dc91be66c50ebb11b878103c0561126d0c26719f6` | 원본 시각에 `observed`. 키의 촬영시각만 700으로 바꾸면 `frame_unavailable`, 표시시각만 700으로 바꾸면 `clock_unavailable`. 두 경우 모두 `objects=[]`. |

이 예제의 CPU 실행에서 전체 탐지 657건 중 626건에 유효한 거리값이 반환되었다. 선행차의 추적 ID는 86프레임 동안 4로 유지되었다. 첫 프레임에서 객체 대응을 보류하고 다음 4프레임에서 관측값을 누적한 후 광축 기준의 진단용 속도 81개를 산출하였다. 경고용 속도가 산출된 사례는 없었다. `range_provenance`에는 거리 기준축, 방법, 보정 정보, 출처가 각각 `camera_optical_z`, `role1_bbox_height_v1`, `kitti_tracking_0011_p2`, `measured`로 기록된다.

## 시각과 단위

- `closing_speed_mps`는 검증 프로필의 범퍼 기준 상대접근속도(m/s)다. 양수는 접근, 음수는 이탈, 유효한 0은 간격 일정, null은 보류다. `diagnostic_closing_speed_mps`는 광축 깊이 등 진단용 거리 변화율이다. 물리적 한계가 없는 광축에서는 거리 급변에도 수치가 나올 수 있다. 통제 거리열 20→19.1→18→17→16 m에서 광축 진단은 +10 m/s, 오차 0 m와 가속도 상한 4 m/s²인 시험용 범퍼 프로필은 `inconsistent_range`와 속도 null을 반환했다.
- `speed_timestamp_ms`는 점속도의 촬영시각, `interval_timestamp_ms`는 `distance_interval_m`와 `speed_interval_mps`가 유효한 표시시각이다. `last_valid_ms`는 마지막 경고용 유효 시각이다. 0011 광축 표본의 경고용 속도와 두 범위는 모두 null이다. 앱은 만료 표시에 현재 조회의 상태를 사용한다.
- `image_size_px=(W,H)`를 지정하면 `box_motion.bottom_rate_per_s`에 확인된 차량의 `y2/H` 쌍별 기울기 중앙값(영상높이/초)을 담는다. 아래쪽이 양수이고 계산된 0도 유효하다. 최근 600 ms·최대 64개에서 최소 5개·폭 400 ms가 필요하며 인접 간격은 최대 150 ms다. 유효 차량 박스에서 거리만 누락되면 시각 창은 이어진다. 신원 혼동·재등장·프레임 단절 후에는 첫 confirmed 유효 박스부터 새로 센다.
- 촬영시각의 상태는 `available`, `warming_up`, `ambiguous_identity`, `invalid_box`(ROI 밖·상하 1px 이내·심한 잘림), `not_applicable`(차량 외)이다. 늦은 표시시각에는 `stale`다. `available`만 수치를 담는다. 크기를 생략하면 필드도 생략한다. 영상·시크·크롭·좌표계 변경 시 새 구간을 시작하고 진단이 필요하면 `reset(..., image_size_px=(W,H))`로 다시 지정한다.

## 범퍼 통제 입력의 실제 반환값

아래 두 행은 시험용 거리·프로필·경로를 모사한 실행 결과다. 실제 카메라에 적용하려면 범퍼 기준의 측정 거리와 해당 방법·보정에 대한 독립 검증 프로필이 필요하다.

| 600 ms의 시험 입력 | closing_speed_mps | distance_interval_m | speed_interval_mps | path_status | threshold_1_3 / threshold_2_0 |
| --- | ---: | --- | --- | --- | --- |
| 프레임당 1 cm 감소 | +0.1 | [18.84, 19.04] | [−0.3, +0.5] | in_path | outside / outside |
| 프레임당 100 cm 감소 | +10 | [12.9, 13.1] | [9.6, 10.4] | in_path | unknown / inside |

첫 행은 속도 범위가 0을 포함해 접근 방향이 미확정이다. `outside`는 해당 TTC 임계 미만이 아님을 나타낸다. 경로 안팎은 `path_status`에서 읽는다. 둘째 행은 2초 미만만 확정되며 1.3초 미만 여부는 불명이다. 두 행 모두 박스 이동률은 +0.1 영상높이/초다. 앱의 최종 TTC와 위험 등급에는 경로와 검증된 거리·속도의 현재 유효 범위를 사용한다.

## 박스 높이 평활화에 따른 접근속도 오차 비교

KITTI 0011의 선행차에 대해 현재 프레임과 직전 두 프레임의 박스 높이를 평균하였다. 거리 모듈의 초점거리와 대표 차량 높이를 동일하게 유지한 상태에서 광축 깊이를 다시 계산하고, 5개 관측값으로 산출한 기울기를 KITTI 정답 깊이의 변화율과 비교하였다. 두 방법 모두 속도를 산출한 79개 구간은 모두 접근 상황이었다. 평균 절대 오차(MAE)는 평활화 전 0.4001 m/s에서 평활화 후 0.3579 m/s로 감소하였다. 최초 속도 출력 시점은 500 ms에서 700 ms로 늦어졌다.

별도 네 주행(0004·0008·0015·0020)의 공통 관측 구간 2,997개에서 원래 높이와 평균 높이의 MAE는 각각 2.327, 2.038 m/s였다. 평균 높이 기반 속도와 하단 이동률의 방향이 일치한 2,329개 구간 중 199개에서는 두 방법의 판정이 모두 정답과 달랐다. 0004의 44번 프레임에서 기준 차량은 −4.144 m/s로 이탈했고 하단 이동률은 +0.001823 영상높이/초였다. 수치는 겹치는 관측 창의 결과다. 운영 거리 모델과 보정은 거리 추정 모듈에서 관리한다.
