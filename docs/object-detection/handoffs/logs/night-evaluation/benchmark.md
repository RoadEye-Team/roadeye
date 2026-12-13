# Core ML 야간 검증기 적용 전후의 영상 처리 성능 측정

같은 야간 영상 두 편을 대상으로 검증기 적용 전후의 처리 시간을 각각 한 차례 측정하였다. [측정 당시 버전](https://github.com/RoadEye-Team/roadeye/tree/fd7d14599f4138d05e257dd87999b9607e5b74f5)에서는 파일 입력 시 검증기가 자동으로 호출되지 않아 측정 코드에서 탐지와 추적 단계 사이에 검증기를 연결하였다. 검증 시간에는 각 영상의 시작 시점에 이전 관측 이력을 초기화하는 시간도 포함하였다.

1. 측정 당시의 코드와 팀 실행 환경, 차선 가중치, [1280 고속 패키지](../../coreml.md), [야간 검증기](https://github.com/RoadEye-Team/roadeye/blob/fd7d14599f4138d05e257dd87999b9607e5b74f5/docs/object-detection/handoffs/night-verifier.md)를 준비한다. 각 빌드에서 보관한 해시로 `ROADEYE_FAST_RECALL_MANIFEST_SHA256`과 `VERIFIER_MANIFEST` 환경 변수를 설정한다.
2. 1080p 영상 night_4.mp4(398프레임)와 night_5.mp4(293프레임)만 들어 있는 폴더를 `NIGHT_INPUT`으로 지정한다. 두 영상에는 정답 라벨이 없어 처리 시간과 박스 수를 비교하였다.
3. 아래 Python 코드를 저장소 루트의 임시 파일 bench.py로 저장하고 새 출력 경로에서 각 조건을 한 번씩 실행한다. Apple Silicon macOS 15 이상이 필요하다. 처음 측정할 때와 같이 검증기를 켠 상태부터 실행한다.

```sh
PYTHONPATH=src python bench.py verified "$NIGHT_INPUT" runs/verified weights/coreml
PYTHONPATH=src python bench.py raw "$NIGHT_INPUT" runs/raw weights/coreml
```

두 영상의 전체 프레임 수(691)를 `run.json`의 두 `elapsed_s` 값의 합으로 나누어 [초당 처리 프레임 수](speed/app-coreml.csv)를 산출한다. 두 실행에서 탐지·추적 오류가 없고, checks.csv의 프레임별 input이 일치하며 kept와 rejected의 합이 input과 같은지 확인한다. 앱은 거리 계산에 수평 화각 100도를 가정했다. 실시간 카메라 입력 지연과 경고 정확도는 측정 범위에서 제외하였다.

## 측정에 사용한 코드

```python
"""Local test adapter. Run from repo root. Arguments: raw or verified, input dir, output dir, verifier assets dir."""

from contextlib import nullcontext
from pathlib import Path
import csv, sys, os, time
from roadeye.app import cli
from roadeye.app.pipeline import FrameProcessor
from roadeye.detection.night_verifier import open_night_verifier

mode, source, dest, assets = sys.argv[1:]
assets = Path(assets)
records = []


class Adapter:
    def __init__(self, original, identity):
        self.original = original
        self.id = identity

    def detect(self, frame):
        b = self.original.detect(frame)
        t = time.perf_counter()
        if verifier:
            if self.id["frame_index"] == 0:
                verifier.reset()
            out, reject = verifier.apply(frame, b, self.id["timestamp_ms"])
        else:
            out = b
            reject = []
        records.append(
            [
                self.id["video_id"],
                self.id["frame_index"],
                len(b),
                len(out),
                len(reject),
                round((time.perf_counter() - t) * 1000, 5) if verifier else 0,
            ]
        )
        return out


orig = FrameProcessor.process


def process(self, identity, frame):
    det = self.detector
    self.detector = Adapter(det, identity)
    try:
        return orig(self, identity, frame)
    finally:
        self.detector = det


FrameProcessor.process = process
with (
    open_night_verifier(
        assets / "night-verifier",
        assets / "coreml_bridge.dylib",
        manifest_sha256=os.environ["VERIFIER_MANIFEST"],
    )
    if mode == "verified"
    else nullcontext()
) as verifier:
    cli.main(
        [
            "--input",
            source,
            "--out",
            dest,
            "--detection-config",
            "configs/detection-night-recall-1280-fast.json",
            "--path",
            "lane",
            "--lane-device",
            "coreml",
            "--tracker",
            "role2",
            "--distance",
            "role1",
            "--distance-config",
            "configs/distance-blackbox-1080p-assumed.toml",
        ]
    )
with open(Path(dest) / "checks.csv", "w") as file:
    w = csv.writer(file)
    w.writerow(["video", "frame", "input", "kept", "rejected", "verify_ms"])
    w.writerows(records)
assert len(records) == 691
```
