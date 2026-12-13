# RoadEye 객체 탐지 데이터 준비

AI Hub 원본에서 v1.1의 YOLO 데이터셋을 생성·검증하고, 팀에서 전달한 v1.4 보강본을 연결하는 도구입니다. 자료의 출처는 [AI Hub 597 교통사고 영상](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=597)과 [AI Hub 71932 상용 자율주행차 야간 도심도로](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71932)입니다.

아래 절차는 v1.1~v1.4 데이터셋의 구성과 검증에 해당합니다. 확대 학습에 사용한 AI Hub 71624의 구성, 외부 평가 자료, 해상도별 용량 및 정답 박스 사례는 [객체 탐지 데이터셋의 구성과 선정 근거](../../docs/object-detection/handoffs/logs/night-evaluation/datasets.md)에 기술했습니다.

## 데이터 버전

| 버전 | 학습 | 검증 | 내부 시험 | 구성 |
| --- | ---: | ---: | ---: | --- |
| v1.1 | 1,960 | 520 | 520 | AI Hub 597. 원본 영상과 유사 장면을 기준으로 분리 |
| v1.2 | 2,048 | 520 | 520 | v1.1에 야간 보강 88장 추가 |
| v1.3 | 2,445 | 520 | 520 | 누적 보강 485장. 야간 보행자와 이륜차, 주간 비교 장면 추가 |
| v1.4 | 6,023 | 520 | 520 | 누적 보강 4,063장. v1.3에 597의 367장과 71932의 3,211장 추가 |
| v1.4 focus | 4,868 | 520 | 520 | v1.4에서 일반 차량 배경 1,155장 제외 |

클래스 ID는 `0 vehicle`, `1 pedestrian`, `2 motorcycle`, `3 bicycle`입니다. 597은 원본 사각형에서 YOLO 좌표를 계산합니다. 71932는 원본 객체별 폴리곤의 최소 축 정렬 사각형을 사용합니다. 탑승자는 별도 클래스로 추가하지 않으며, 모호한 두 바퀴 분류는 보류합니다. [71932 클래스 변환 규칙](mapping_71932.json)

v1.4에 v1.2와 v1.3 보강분이 이미 포함됩니다. v1.1과 v1.4를 한 번만 연결합니다. 기존 검증·시험 분할을 그대로 사용합니다. 별도 야간 진단 9장은 학습에서 제외했습니다. [v1.4 데이터 요약](summary_v1_4.json)

## v1.1 원본 데이터 재현과 검증

Python 3.11 이상을 사용합니다. 원천 압축 파일은 AI Hub에서 확보하고, 팀 전달본 `role1_data_release_v1_1.zip`에서 고정 선택 목록과 명세를 가져옵니다. `release_v1_1/source_map.example.json`을 복사해 로컬에서 `source_map.local.json`을 만든 뒤, 원천 압축 파일 경로를 맞춥니다. 상대 경로는 이 JSON이 있는 위치를 기준으로 해석합니다.

저장소 루트에서 실행합니다. 아래 세 변수는 실제 위치로 바꿉니다. `DATASET`에는 새 출력 경로를 지정합니다.

```bash
python -m pip install -r scripts/dataset/requirements.txt
python -m unittest discover -s scripts/dataset -v

RECIPE="path/to/unpacked/release_v1_1"
SOURCES="$RECIPE/source_map.local.json"
DATASET="path/to/road_objects_v1_1"

python scripts/dataset/export_release.py \
  --source-map "$SOURCES" \
  --selection "$RECIPE/manifests/selection.csv" \
  --spec "$RECIPE/manifests/release_spec.json" \
  --groups "$RECIPE/scene_groups.json" \
  --classes "$RECIPE/classes.json" \
  --output "$DATASET"

python scripts/dataset/validate_release.py --source-map "$SOURCES" --dataset "$DATASET"
```

이미 팀에서 전달한 v1.1 학습용 묶음이 있으면 생성 단계는 건너뛸 수 있습니다. v1.1에서는 이미지 3,000장과 객체 박스 12,617개를 검증했습니다. 확인한 장면 그룹, 영상 ID, 동일 이미지 해시의 분할 간 중복은 각각 0건입니다. [v1.1 검증 기록](validation_v1_1.json)

## v1.4 보강본 연결

팀 전달본 `role2_targeted_addon_v1_4.zip`을 풀고, 적법하게 취득한 원본을 사용하는 팀 환경에서 연결합니다. 코드와 파일 경로를 분리하여 저장소 바깥의 데이터 폴더를 지정할 수 있습니다. 연결 도구는 Python 표준 라이브러리만 사용합니다.

```bash
ADDON="path/to/unpacked/release_v1_4"
python scripts/dataset/prepare_v1_4.py --base "$DATASET" --addon "$ADDON"
```

`$ADDON/ready_…`에 생성된 `data_v1_4.yaml`, `data_focus.yaml`, `data_v1_3.yaml` 중 비교할 설정을 기존 학습 코드에 지정합니다. `val_day.yaml`과 `val_night.yaml`로 주간 360장과 야간 160장을 따로 검증할 수 있습니다. 경로를 옮기면 연결 명령을 다시 실행합니다. 모델과 임계값 선택에는 검증 분할을 사용합니다.

v1.4에서 추가한 이미지 3,578장의 원본 좌표와 변환 좌표를 대조하고 기존 보강분 485장을 포함한 전체 보강 자료의 파일을 확인했습니다. [v1.4 검증 기록](validation_v1_4.json)에는 장면 유사도 검사 결과와 진단용 이미지 9장의 제외 내역이 포함되어 있습니다. AI Hub 71932는 v1.4 분할에서 학습용으로만 사용했습니다. 71932 터널 영상의 독립 시험과 v1.4 학습 성능 평가는 이 검증의 범위에 포함되지 않습니다.

## 팀 작업 연결

- 탐지 담당자는 인수한 데이터를 검사하고 기존 학습·평가 코드를 사용합니다. 현재 F1 배포 모델은 v1.1 기준입니다. [탐지 모델 인수인계](../../docs/object-detection/handoffs/issue-21.md)
- 원본 이미지·영상, 개별 라벨과 프레임별 상세 목록, ZIP, 개인 로컬 경로는 팀 전달본에서 관리합니다. 본 디렉터리에는 소스, 설정, 요약 검사 결과를 둡니다.
- 개발 영상은 모델 연결과 UI 점검에 활용합니다. 원본 영상 프레임과 이미지 정답의 시각 대응은 별도 확인이 필요합니다.
