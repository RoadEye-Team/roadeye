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

## Colab GPU 검증 결과

2026-12-04에 프로젝트 데이터 없이 커밋 `c6d967ad3341f19c9a9f10875e0abaf5c0277b0b`을 검증했다. 공식 YOLO11n 가중치를 받은 뒤 SHA-256을 검사하고 모델을 GPU에 로드했다. [Colab 실행 로그](logs/issue-14-colab.log)

| 항목 | 실행 결과 |
| --- | --- |
| GPU와 장치 | NVIDIA Tesla T4, 드라이버 580.82.07, PyTorch CUDA 빌드 13.0, 모델 장치 `cuda:0` |
| 환경 | Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, Ultralytics 8.4.226, NumPy 2.4.6, OpenCV 5.1.0 |
| 가중치 SHA-256 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` (Mac 검증값과 일치) |
| 모델 검사 | `yolo11n.pt`, `task=detect`, COCO 클래스 80개, `mapping_version=null` |
| 계약 검사 | `python -m unittest discover -s tests -v` 실행, 11개 모두 통과 |

### 재현 방법

Colab에서 T4 GPU 런타임을 선택한 뒤 아래 셀을 실행한다.

```bash
%%bash
set -euo pipefail
exec > >(tee /content/roadeye-14-colab.log) 2>&1
nvidia-smi --query-gpu=index,name,driver_version --format=csv
workdir=$(mktemp -d /content/roadeye-14.XXXXXX)
git clone -q https://github.com/RoadEye-Team/roadeye.git "$workdir"
cd "$workdir"
git checkout -q --detach c6d967ad3341f19c9a9f10875e0abaf5c0277b0b
git rev-parse HEAD
python -m pip install -q -e .
mkdir -p weights
curl -fsSL --retry 2 -o weights/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
echo '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1  weights/yolo11n.pt' | sha256sum -c -
python -c 'import torch; print("CUDA build:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))'
python -m roadeye.detection.check_env configs/detection.toml --device cuda:0
python -m unittest discover -s tests -v
```

## 데이터 v1.1 학습 환경 추가 검증

AI Hub 원본 8개에서 고정 목록의 이미지 3,000장과 박스 12,617개를 복원했다. 원본 이미지 해시와 YOLO 좌표를 대조했고 학습·검증·내부 시험 간 장면 그룹, 영상 ID, 이미지 해시 중복은 각각 0건이었다.

Mac M4 Pro의 MPS에서 YOLO11n을 입력 크기 640, 배치 8, 시드 0으로 한 epoch 실행했다. 학습 1,960장(245배치)과 검증 520장을 처리했다. 검증 mAP50은 0.22531, mAP50–95는 0.12076이었다. 내부 시험 520장은 최종 평가용으로 보관했다. 저장한 `best.pt`와 `last.pt`를 다시 열어 네 클래스 순서를 확인했다. 두 파일의 SHA-256은 `c7e8c1b9df4d84222c5a912773b41bdcbb93638e9b4f47585d69c402dccd1c72`다.

### 반환 박스의 좌표 예시

계약 문서의 합성 예시를 도식화했다. 원본 BGR 프레임의 왼쪽 위가 원점이고, `bbox_xyxy`의 두 점은 왼쪽 위와 오른쪽 아래 모서리다. 모델 로딩과 장치 검사 결과는 당시 로그에서 확인할 수 있다. [프레임 계약](../contract.md) · [Colab 실행 로그](logs/issue-14-colab.log)

![합성 객체 레코드의 원본 픽셀 박스와 클래스·신뢰도](logs/task-1-3/frame-contract.png)

## 이슈 15 시작 조건

1. [탐지 계약](../contract.md)과 [기본 설정](../../../configs/detection.toml)을 기준으로 전체 프레임의 predict 호출, 원본 좌표 처리와 예외 전달을 개발할 수 있다. 미병합이면 이 PR의 실제 코드 기준으로 의존성을 확인한다.
2. v1.1 클래스 순서, COCO 6종 대응안과 탑승자 라벨 처리 기준을 탐지 계약과 기본 설정에 반영했다. 앞의 Mac·Colab 표는 매핑 추가 전 실행 기록이다. 변경된 설정으로 Mac MPS에서 공식 가중치의 COCO 이름 80개와 매핑 버전 `aihub597-road-objects-v1.1`을 확인했다. 저장소 테스트 12개와 Ruff, pip check가 통과했다.
3. 통합 담당자 확인 전까지 [임시 호출 규격](../contract.md#통합-담당자-확인-전-임시-규격)을 사용한다. 첫 통합 때 같은 원본 프레임에 박스와 경로를 겹쳐 그리고, 영상 ID·프레임 번호·시간을 대조한다. 현재 PR은 임시 규격을 기준으로 리뷰하며, 이슈 15도 이 규격으로 진행한다. 첫 통합에서 차이가 확인되면 후속 PR에 변경된 규격과 예시를 함께 반영한다.
