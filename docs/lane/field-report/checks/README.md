# 평가 재현과 수치 검산

[결과보고서](../README.md) · [학습 이력](../training.md)

## 주행 영상 21편

저장소 루트에서 차로 모듈을 설치하고 [세 ONNX](../training.md#4-추론-파일-식별)를 준비한다. [평가 명세](../scores/video-10fps-manifest.json)에 해당하는 영상 21편을 `test-videos/`에 둔다. [수동 주석](lane-change-labels.md)의 목록을 사용한다. 다른 폴더는 `--videos`로 지정한다.

```bash
python -m pip install -e '.[lane]'
python docs/lane/field-report/checks/evaluate_video.py \
  --device coreml --rate 10 --out runs/lane-eval-10fps
```

`--device coreml`은 ONNX Runtime Core ML 공급자를 사용한다. 지원하지 않는 환경에서 세 모델을 다시 비교하려면 `--device cpu`로 실행하고 결과의 공급자를 기록한다. 새 실행은 비어 있는 이름을 지정한다. `--rate 0`은 원본 시각을 모두 사용한다. `--select day_5 night_6 rain_5`를 덧붙이면 세 편만 고른다.

1. 세 모델에 같은 차로 설정과 통합 영상 추정기를 적용한다. 추적기는 영상마다 초기화한다. 원본 PTS에 따라 초당 10프레임을 골라 해당 원본 번호와 시각을 기록한다. 코드·설정·가중치·입력·주석 해시와 패키지 버전을 `manifest.json`에 보존한다.
2. 동일 영상과 방향에서 `confirmed_ms`가 통과 시작~통과 끝+2,500ms에 있으면 매칭할 수 있다. 단일 통과 주석은 앞뒤 200ms로 펼친다. 시간순 일대일 매칭에서 건수를 최대화하고 동률이면 절대 지연 합을 최소화한다. `recent_event`와 경로 보간은 이벤트 집계에서 제외한다.
3. 정탐(TP)은 매칭, 미매칭 확정(FP)은 남은 모델 이벤트, 미탐(FN)은 남은 수동 주석이다. 지연은 매칭된 확정 시각과 수동 통과 구간의 중간값 차이이다. 경로 출력률은 같은 프레임에서 관측된 경로와 보류한 경로의 합을 처리 프레임 수로 나눈다.
4. `trace-*.csv`는 프레임 상태와 확정 시각이다. `events.csv`는 외부 표에 필요한 이벤트별 결과, `video.json`은 클립과 환경별 수치 및 시간 기준 민감도다. 모두 객체 검출과 고정 경로 대체 없이 경로 모듈만 평가한다. 보고서는 실행 결과의 요약과 이벤트 표를 포함한다.

## 정지영상 242장

[프레임 표](../scores/still-frames.csv)의 이미지 SHA-256으로 AI Hub 원본 묶음 `datasets/validation/V1`에서 PNG와 JSON을 찾았다. 주간 120장, 비우천 야간 82장, 우천 40장이다. 동일 모델 전처리·디코더·경계 선택을 적용했다. 관측된 원본 좌우 주석을 V2 슬롯 규칙으로 배정하고, 이미지 하단 40%에서 양쪽 주석이 유효한 행이 24개 이상이면 평가했다. 해당 행에서 예측과 정답의 교집합 면적을 합집합 면적으로 나눈다. 예측이 없는 정답 행은 교집합 0이다. 이미지별 IoU의 평균을 보고한다. 보류와 고정 경로를 사용하지 않고, 자차로 양쪽 경계로 직접 계산했다.

높이별 400장 비교는 양쪽 정답이 있는 각 행에서 좌우 가로 오차를 확인했다. 둘 다 30px 이하이면 적중이다. 각 높이의 분모는 해당 행에 좌우 원본 주석이 있는 이미지 수다. [정지영상 요약](../scores/still.json) · [높이별 집계](../scores/stage-results.json)

같은 원본 데이터가 있는 환경에서 세 모델을 다시 실행할 수 있다. 필요한 입력은 원본 V1 매니페스트 및 PNG·JSON과 보고서의 표본 목록이다. 다른 위치는 `--data`로 지정한다. `--limit 5`를 추가해 초기 동작을 확인할 수 있다.

```bash
python docs/lane/field-report/checks/evaluate_still.py --out runs/lane-still-recheck.csv
```

수동 주석 파일은 21편 실험 당시의 해시를 보존한다. 파일에 적힌 `lane_analysis/`는 영상과 함께 보관한 로컬 그리드 자료이며 채점에는 주석표와 원본 영상만 사용한다.

## 표와 그림 다시 만들기

```bash
python docs/lane/field-report/checks/verify.py
python -m pip install matplotlib
python docs/lane/field-report/checks/plot.py
```

`verify.py`는 CSV의 건수·IoU·F1과 21편의 모델별 프레임 시각 해시를 대조한다. `plot.py`는 저장된 평가 결과로 PNG를 만든다. 한글은 macOS의 Apple SD Gothic Neo를 사용했다. [사례 그림 생성기](cases.py)의 입력은 팀 로컬의 9편 원본 FPS 비교에서 보관한 `runs/lane-model-ab/{existing,trained}`의 프레임 로그와 원본 영상이다. 경로 다각형과 객체 박스를 다시 읽어 두 경로의 안팎 판정에 적용한다.
