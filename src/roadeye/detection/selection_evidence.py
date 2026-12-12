"""이슈 19에서 확정한 검증 예측과 Mac 측정 기록을 읽는다."""

import hashlib
import json
from pathlib import Path

# v1.1 검증분과 고정 가중치로 다시 추론해 대조한 실행별 JSONL (UTF-8, LF).
PREDICTIONS_SHA256 = {
    "b0": "e9541d97886324ce53f33036749f010463818120b303796e39b3912b58c62c2c",
    "f1": "4092a06a4ee799c4fbf266015a385472fa5a8151a051f58a9007ac4be824163d",
    "f1-nms60": "ff2b74107a12238a7518e422186fd36cb018bdd8841da7d2ec055d42e8ee6edd",
    "f1-nms80": "c335efb90f0a3a9ae33c40ebce865d9b9b755f3554a5c0d6064b56fe93b96883",
}
RECORDS = Path("docs/object-detection/handoffs/logs/issue-19-val")
MAC_SHA256 = "ccc22f6ca5af40043fb8e2bb0324ed2516bec67d2c97cd469519509d2afa5eaa"


def verified_prediction_bytes(folder: Path, run: dict) -> bytes:
    raw = (folder / "predictions.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != run["predictions_sha256"]:
        raise ValueError(f"{folder}: invalid raw predictions")
    raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != PREDICTIONS_SHA256.get(folder.name):
        raise ValueError(f"{folder}: predictions differ from the recorded #19 run")
    return raw


def recorded_mac(repo: Path) -> dict:
    """동률 판정과 개발 영상 사례에 사용한 원래의 측정값을 읽는다."""
    path = repo / RECORDS / "mac.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != MAC_SHA256:
        raise ValueError(f"{path}: differs from the recorded #19 benchmark")
    return json.loads(raw)
