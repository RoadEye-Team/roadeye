"""Stateful 1280 fast profile for the integrated file and camera pipelines."""

import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from .lighting import NIGHT_RECALL_THRESHOLD

TEAM_VERIFIER_SHA256 = (
    "9644ee6668ea28ea3e54c12130c5e0c6b62826dd245c30dc33ea183d94eaca32"
)


class VerifiedNightDetector:
    """Own the fast detector and verifier. Never pass raw night boxes on failure."""

    def __init__(self, config: Path):
        from .coreml import CoreMLDetector
        from .night_verifier import open_night_verifier

        assets = config.resolve().parent.parent / "weights/coreml"
        self._lock = Lock()
        self._closed = False
        self._previous = None
        with ExitStack() as stack:
            self._verifier = stack.enter_context(
                open_night_verifier(
                    assets / "night-verifier",
                    assets / "coreml_bridge.dylib",
                    isolated=True,
                    manifest_sha256=os.environ.get(
                        "ROADEYE_VERIFIER_MANIFEST_SHA256", TEAM_VERIFIER_SHA256
                    ),
                )
            )
            self._fast = CoreMLDetector(config, night_recall=True, fast_recall=True)
            self._resources = stack.pop_all()

    def close(self) -> None:
        with self._lock:
            # Block inference but allow a retry if fast shutdown is interrupted.
            self._closed = True
            try:
                self._fast.close()
            finally:
                self._close_verifier()

    def _close_verifier(self) -> None:
        try:
            self._resources.close()
        except BaseException:
            # ExitStack consumes even failed callbacks. Re-arm only unfinished workers.
            for worker in (self._verifier.model, self._verifier.reference):
                if worker.cleanup_pending:
                    self._resources.callback(worker.close)
            raise

    def detect(
        self, frame: NDArray[np.uint8], *, conf: float | None = None
    ) -> list[dict]:
        """Standalone calls use independent still-image verification."""
        boxes, _ = self.detect_frame(
            frame, video_id="", frame_index=0, timestamp_ms=None, conf=conf
        )
        return boxes

    def detect_frame(
        self,
        frame: NDArray[np.uint8],
        *,
        video_id: str,
        frame_index: int,
        timestamp_ms: float | None,
        conf: float | None = None,
    ) -> tuple[list[dict], dict]:
        """Verify before path judgement. Only consecutive night frames share evidence."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Detector has been closed")
            # Consume continuity before inference. A failed frame breaks the streak.
            previous, self._previous = self._previous, None
            key = (video_id, frame.shape[:2])
            if frame_index == 0 or previous != (key, frame_index - 1):
                self._verifier.reset()
            boxes, probability = self._fast.detect_with_lighting(frame, conf=conf)
            active = probability >= NIGHT_RECALL_THRESHOLD
            if active:
                kept, rejected = self._verifier.apply(frame, boxes, timestamp_ms)
                if timestamp_ms is not None:
                    self._previous = (key, frame_index)
            else:
                self._verifier.reset()
                kept, rejected = boxes, []
            return kept, {
                "applied": active,
                "night_probability": probability,
                "input": len(boxes),
                "kept": len(kept),
                "rejected": len(rejected),
                "reasons": dict(Counter(d["reason"] for d in rejected)),
            }
