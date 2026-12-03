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

## 이슈 15 시작 조건

1. [탐지 계약](../contract.md)과 [기본 설정](../../../configs/detection.toml)을 기준으로 전체 프레임의 predict 호출, 원본 좌표 처리와 예외 전달을 개발할 수 있다. 미병합이면 이 PR의 실제 코드 기준으로 의존성을 확인한다.
2. 프로젝트 클래스 반환에는 데이터 구축 담당자의 data.yaml·버전·COCO 대응표와 탑승자 라벨 기준이 필요하다. 확인한 dev, 이슈, 팀 회의록과 API 명세에서 승인된 번호표나 호출 예시는 찾지 못했다. GitHub Wiki는 접근할 수 없었다.
3. 통합 프로그램 담당자와 원본 좌표 및 호출 예시를 확인한다. 이미지·영상 추론, 성능 평가와 학습은 이번 검증에 포함되지 않았다. 팀의 클래스·통합 규격 확인이 남아 있어 이슈는 열린 상태로 인계한다.
