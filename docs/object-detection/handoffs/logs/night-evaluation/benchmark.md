# 야간 검증기 연결 시험 재현

측정한 코드 버전은 [fd7d145](https://github.com/RoadEye-Team/roadeye/tree/fd7d14599f4138d05e257dd87999b9607e5b74f5)이다. 이 버전의 파일 앱은 야간 검증기를 자동 호출하지 않는다. 아래 시험에서는 프로세스 안에서만 탐지 출력을 검사해 통과한 박스를 추적에 넘겼다. 검증기 측정 시간에는 검증과 영상 시작 시 이력 초기화가 포함된다.

1. 위 버전의 코드와 팀 실행 환경, 차선 가중치, [1280 고속 패키지](../../coreml.md), [야간 검증기](https://github.com/RoadEye-Team/roadeye/blob/fd7d14599f4138d05e257dd87999b9607e5b74f5/docs/object-detection/handoffs/night-verifier.md)를 준비한다. 각 빌드에서 보관한 해시로 `ROADEYE_FAST_RECALL_MANIFEST_SHA256`과 `VERIFIER_MANIFEST` 환경 변수를 설정한다.
2. 1080p 영상 night_4.mp4(398프레임)와 night_5.mp4(293프레임)만 들어 있는 폴더를 `NIGHT_INPUT`으로 지정한다. 두 영상은 정답 라벨 없이 처리량과 검출 수를 대조하는 데 사용했다.
3. 아래 Python 코드를 저장소 루트의 임시 파일 bench.py로 저장하고 새 출력 경로에서 각 조건을 한 번씩 실행한다. Apple Silicon macOS 15 이상이 필요하다. 원래 시험은 검증기 연결 조건부터 실행했다.

```sh
PYTHONPATH=src python bench.py verified "$NIGHT_INPUT" runs/verified weights/coreml
PYTHONPATH=src python bench.py raw "$NIGHT_INPUT" runs/raw weights/coreml
```

run.json에서 입력별 elapsed_s를 더한 뒤 691을 그 값으로 나누면 [전체 처리량](speed/app-coreml.csv)을 얻는다. 두 실행에서 탐지·추적 오류가 없고, checks.csv의 프레임별 input이 일치하며 kept와 rejected의 합이 input과 같은지 확인한다. 앱은 거리 계산에 수평 화각 100도를 가정했다. 실제 카메라 지연이나 경고 정확도를 평가한 시험은 아니다.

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
