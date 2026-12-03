# 이슈 14 인수인계

## Mac에서 검증한 내용

2026-12-04에 `dev` 커밋 `7376407`을 기반으로 별도 가상환경을 만들었다. 프로젝트 데이터 없이 공식 탐지 가중치의 로딩과 클래스 검사까지 실행했다.

| 항목 | 실행 결과 |
| --- | --- |
| 호스트 | Apple M4 Pro, arm64, macOS 27.2.1, Python 3.13.7 |
| 패키지 | Ultralytics 8.4.226, torch 2.15.0, torchvision 0.29.2, numpy 2.5.5, opencv-python 5.1.0.95 |
| 가중치 | Ultralytics assets v8.3.0의 yolo11n.pt, 5,613,764 bytes |
| SHA-256 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| CPU·MPS | 같은 가중치로 각각 성공. device는 cpu와 mps:0. 양쪽 모두 task=detect, class_count=80, mapping_version=null |
| 자동 검사 | unittest 11개 통과. 정상·누락·범위 오류, 모델 이름·순서 불일치, 프레임과 JSON 레코드 검사. Ruff 0.17.6 검사·포맷 확인, pip check 통과 |

[설치·가중치 취득 명령](../../../README.md#객체-탐지-개발-환경) · [가중치 공식 배포 파일](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [YOLO11 모델 설명](https://docs.ultralytics.com/models/yolo11/) · [검증 코드](../../../tests/test_detection.py)

## Colab GPU에서 확인할 내용

이번 작업에는 연결된 Colab GPU 런타임이 없어 CUDA 검증은 대기 중이다. GPU 런타임을 선택한 새 Colab 노트북에서 아래 셀을 실행한다. PR 병합 후에는 브랜치를 dev 또는 해당 병합 커밋으로 바꾼다. Colab에 맞는 CUDA용 torch와 torchvision을 사용한다.

```python
!git clone --branch feat/14-detection-contract https://github.com/RoadEye-Team/roadeye.git
%cd roadeye
%pip install -e .
```

```bash
%%bash
set -eu
mkdir -p weights
curl -fL --retry 2 -o weights/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
echo '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1  weights/yolo11n.pt' | sha256sum -c -
git rev-parse HEAD > /content/roadeye-14-colab.log
nvidia-smi -L >> /content/roadeye-14-colab.log
python -m roadeye.detection.check_env configs/detection.toml --device cuda:0 >> /content/roadeye-14-colab.log
python -m unittest discover -s tests -v >> /content/roadeye-14-colab.log 2>&1
cat /content/roadeye-14-colab.log
```

런타임 종료 전에 출력 파일을 회수한다. 커밋·GPU·라이브러리 버전과 device=cuda:0, class_count=80, 체크섬, 테스트 결과를 PR에 기록한다.

## 이슈 15 시작 조건

1. [탐지 계약](../contract.md)과 [기본 설정](../../../configs/detection.toml)을 기준으로 전체 프레임의 predict 호출, 원본 좌표 처리와 예외 전달을 개발할 수 있다. 미병합이면 이 PR의 실제 코드 기준으로 의존성을 확인한다.
2. 프로젝트 클래스 반환에는 데이터 구축 담당자의 data.yaml·버전·COCO 대응표와 탑승자 라벨 기준이 필요하다. 확인한 dev, 이슈, 팀 회의록과 API 명세에서 승인된 번호표나 호출 예시는 찾지 못했다. GitHub Wiki는 접근할 수 없었다.
3. 통합 프로그램 담당자와 원본 좌표 및 호출 예시를 확인한다. 이미지·영상 추론, 성능 평가와 학습은 이번 검증에 포함되지 않았다. 팀의 규격 확인과 Colab 로그가 남아 있어 이슈는 열린 상태로 인계한다.
