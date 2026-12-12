"""연속 프레임에서 동일한 차선 경계를 연결해 차로 변경을 판정한다."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations, pairwise
from typing import Literal

import numpy as np

from .config import LaneConfig
from .contract import (
    Direction,
    EgoLane,
    LaneChangeEvent,
    LaneChangeState,
    PathFailure,
    Polyline,
)
from .geometry import (
    _ordered_points,
    align_lane,
    build_lane_change_polygon,
    near_lane_position,
    reference_lane_offset,
    select_ego_lane,
    select_target_lane,
)


@dataclass(frozen=True)
class LaneChangeDecision:
    state: LaneChangeState
    ego_lane: EgoLane | None
    direction: Direction | None = None
    target_lane: EgoLane | None = None
    reason: PathFailure | None = None
    event: LaneChangeEvent | None = None


@dataclass
class _Maneuver:
    direction: Direction
    outer: Polyline
    started_ms: int
    initial_progress: float
    state: Literal["approaching", "changing", "settling"] = "approaching"
    stable_since_ms: int | None = None
    target: EgoLane | None = None
    observed_approach: bool = False


def _match_boundaries(
    previous: list[Polyline],
    lanes: list[Polyline],
    reference_y: float,
    distance_limit: float,
) -> list[Polyline | None]:
    """같은 높이에서 경계 위치를 비교해 좌우 순서를 유지하며 두 프레임의 경계를 일대일로 연결한다."""
    candidates = [(lane, _ordered_points(lane)) for lane in lanes if len(lane) >= 2]
    candidates.sort(
        key=lambda candidate: np.interp(
            reference_y, candidate[1][:, 1], candidate[1][:, 0]
        )
    )
    costs = np.full((len(previous), len(candidates)), np.inf)
    for i, lane in enumerate(previous):
        before = _ordered_points(lane)
        for j, (_, after) in enumerate(candidates):
            top = max(before[0, 1], after[0, 1])
            bottom = min(before[-1, 1], after[-1, 1])
            if top >= bottom or bottom < reference_y:
                continue
            rows = np.linspace(max(top, reference_y), bottom, 3)
            distances = np.abs(
                np.interp(rows, before[:, 1], before[:, 0])
                - np.interp(rows, after[:, 1], after[:, 0])
            )
            if np.max(distances) <= distance_limit:
                costs[i, j] = distances.mean()

    matched: list[Polyline | None] = [None] * len(previous)
    for count in range(min(len(previous), len(candidates)), 0, -1):
        best = None
        best_cost = np.inf
        for old_slots in combinations(range(len(previous)), count):
            for new_slots in combinations(range(len(candidates)), count):
                cost = costs[old_slots, new_slots].sum()
                if cost < best_cost:
                    best_cost = cost
                    best = (old_slots, new_slots)
        if best is not None:
            for i, j in zip(*best, strict=True):
                matched[i] = candidates[j][0]
            break
    return matched


def _progress(offset: float, direction: Direction) -> float:
    # 공유 경계를 넘으면 양수가 된다.
    return -offset if direction == "left" else offset - 1


class LaneChangeTracker:
    def __init__(self, config: LaneConfig):
        self._config = config
        self._limits = config.lane_change
        self._offsets: deque[tuple[int, float]] = deque()
        self.reset()

    def reset(self) -> None:
        """새 영상을 열거나 재생 위치를 옮길 때 차로 변경 추적 상태를 초기화한다."""
        self._source: EgoLane | None = None
        self._maneuver: _Maneuver | None = None
        self._width_px = 0.0
        self._last_seen_ms: int | None = None
        self._last_frame: tuple[tuple[int, int], int, int] | None = None
        self._offsets.clear()

    def diagnostics(self, timestamp_ms: int) -> dict:
        maneuver = self._maneuver
        if maneuver is None:
            return {}
        return {
            "maneuver_ms": timestamp_ms - maneuver.started_ms,
            "settling_ms": (
                0 if maneuver.stable_since_ms is None
                else timestamp_ms - maneuver.stable_since_ms
            ),
            "observed_approach": maneuver.observed_approach,
        }

    def _acquire(
        self,
        lanes: list[Polyline],
        frame_shape: tuple[int, int],
        timestamp_ms: int,
        state: LaneChangeState,
    ) -> LaneChangeDecision:
        self._maneuver = None
        self._offsets.clear()
        self._source = select_ego_lane(lanes, frame_shape, self._config)
        self._last_seen_ms = timestamp_ms
        if self._source is None:
            return LaneChangeDecision("unknown", None)
        _, self._width_px = near_lane_position(
            self._source, frame_shape, self._config
        )
        offset = reference_lane_offset(self._source, frame_shape, self._config)
        if offset is None:
            return LaneChangeDecision("unknown", self._source)
        self._offsets.append((timestamp_ms, offset))
        return LaneChangeDecision(state, self._source)

    def _track(
        self,
        source: EgoLane,
        lanes: list[Polyline],
        frame_shape: tuple[int, int],
    ) -> tuple[EgoLane | None, Polyline | None]:
        boundaries = [source["left"], source["right"]]
        maneuver = self._maneuver
        if maneuver is not None:
            index = 0 if maneuver.direction == "left" else 2
            boundaries.insert(index, maneuver.outer)
        matches = _match_boundaries(
            boundaries,
            lanes,
            frame_shape[0] * self._config.reference_y_ratio,
            self._width_px * self._limits.match_distance_ratio,
        )
        outer = matches.pop(index) if maneuver is not None else None
        left, right = matches
        if left is None or right is None:
            return None, outer
        aligned = align_lane(left, right, frame_shape, self._config)
        if aligned is not None:
            self._source = {"left": left, "right": right}
        return aligned, outer

    def _approach(
        self,
        lanes: list[Polyline],
        source: EgoLane,
        frame_shape: tuple[int, int],
        offset: float,
        timestamp_ms: int,
    ) -> LaneChangeDecision:
        while (
            self._offsets
            and timestamp_ms - self._offsets[0][0] > 2 * self._limits.approach_ms
        ):
            self._offsets.popleft()
        baseline = self._offsets[0][1] if self._offsets else offset
        self._offsets.append((timestamp_ms, offset))
        direction: Direction = "left" if offset < 0.5 else "right"
        progress = _progress(offset, direction)
        baseline_progress = _progress(baseline, direction)
        if (
            progress >= -self._limits.approach_ratio
            and progress - baseline_progress >= self._limits.min_shift_ratio
        ):
            target = select_target_lane(
                lanes, source, direction, frame_shape, self._config
            )
            if target is not None:
                maneuver = _Maneuver(
                    direction, target[direction], timestamp_ms, baseline_progress
                )
                self._maneuver = maneuver
                if progress >= self._limits.crossing_margin_ratio:
                    aligned = align_lane(
                        target["left"], target["right"], frame_shape, self._config
                    )
                    if aligned is not None:
                        return self._advance(
                            maneuver, source, aligned, frame_shape, offset, timestamp_ms
                        )
                return LaneChangeDecision(
                    "approaching", source if 0 < offset < 1 else None, direction
                )
        if 0 < offset < 1:
            return LaneChangeDecision("keep", source)
        return LaneChangeDecision("unknown", None)

    def _advance_settling(
        self,
        maneuver: _Maneuver,
        target: EgoLane,
        frame_shape: tuple[int, int],
        timestamp_ms: int,
    ) -> LaneChangeDecision | None:
        """통과한 공유 경계와 목표 차로의 현재 관측만으로 정착 시간을 확인한다."""
        maneuver.target = target
        offset = reference_lane_offset(target, frame_shape, self._config)
        margin = self._limits.crossing_margin_ratio
        if offset is None or not margin <= offset <= 1 - margin:
            maneuver.stable_since_ms = None
            return None
        if maneuver.stable_since_ms is None:
            maneuver.stable_since_ms = timestamp_ms
        if timestamp_ms - maneuver.stable_since_ms < self._limits.settle_ms:
            return None
        self._source = target
        _, self._width_px = near_lane_position(target, frame_shape, self._config)
        self._maneuver = None
        self._offsets.clear()
        self._offsets.append((timestamp_ms, offset))
        return LaneChangeDecision("keep", target)

    def _recover_settling_target(
        self,
        maneuver: _Maneuver,
        lanes: list[Polyline],
        frame_shape: tuple[int, int],
        timestamp_ms: int,
        source: EgoLane | None,
    ) -> LaneChangeDecision | None:
        reference = maneuver.target
        if self._config.temporal_path or maneuver.state != "settling" or reference is None:
            return None
        height, _ = frame_shape
        _, width = near_lane_position(reference, frame_shape, self._config)
        row = height * self._config.reference_y_ratio
        limit = width * self._limits.match_distance_ratio
        left, right = _match_boundaries(
            [reference["left"], reference["right"]], lanes, row, limit
        )
        target = (
            None
            if left is None or right is None
            else align_lane(left, right, frame_shape, self._config)
        )
        if target is None:
            # UFLDv2 슬롯 전환으로 바깥 차선이 바뀌어도 공유 경계의 연결은 필요하다.
            candidate = select_ego_lane(lanes, frame_shape, self._config)
            shared = "right" if maneuver.direction == "left" else "left"
            if (
                candidate is not None
                and _match_boundaries(
                    [reference[shared]], [candidate[shared]], row, limit
                )[0]
                is not None
            ):
                _, candidate_width = near_lane_position(
                    candidate, frame_shape, self._config
                )
                if 0.5 * width <= candidate_width <= 1.5 * width:
                    target = candidate
        if target is None:
            return None

        self._last_seen_ms = timestamp_ms
        maneuver.outer = target[maneuver.direction]
        completed = self._advance_settling(maneuver, target, frame_shape, timestamp_ms)
        if completed is not None:
            return completed
        return LaneChangeDecision(
            "settling",
            source,
            maneuver.direction,
            reason="missing_source_lane" if source is None else "missing_target_lane",
        )

    def _cancel_maneuver(self, source: EgoLane, offset: float) -> LaneChangeDecision:
        self._maneuver = None
        self._offsets.clear()
        if 0 < offset < 1:
            return LaneChangeDecision("keep", source)
        return LaneChangeDecision("unknown", None)

    def _advance(
        self,
        maneuver: _Maneuver,
        source: EgoLane,
        target: EgoLane,
        frame_shape: tuple[int, int],
        offset: float,
        timestamp_ms: int,
    ) -> LaneChangeDecision:
        direction = maneuver.direction
        progress = _progress(offset, direction)
        margin = self._limits.crossing_margin_ratio
        # 출발 차로 안쪽으로 돌아오면 추적 중이던 변경을 취소한다.
        if progress < -(self._limits.approach_ratio + margin):
            return self._cancel_maneuver(source, offset)

        if maneuver.state == "approaching":
            elapsed = timestamp_ms - maneuver.started_ms
            shift = progress - maneuver.initial_progress
            while (
                self._offsets
                and timestamp_ms - self._offsets[0][0] > self._limits.approach_ms
            ):
                self._offsets.popleft()
            recent = [_progress(value, direction) for _, value in self._offsets] + [
                progress
            ]
            self._offsets.append((timestamp_ms, offset))
            moving_steps = sum(after > before for before, after in pairwise(recent))
            # 접근 중 경계가 잠시 가려져도 같은 경계를 넘은 것이 확인되면 추적을 이어간다.
            crossed = progress >= margin and shift >= self._limits.min_shift_ratio
            if (
                not crossed
                and elapsed >= self._limits.approach_ms
                and moving_steps == 0
            ):
                return self._cancel_maneuver(source, offset)
            if not crossed and (
                elapsed < self._limits.approach_ms
                or shift < self._limits.min_shift_ratio / 2
                or moving_steps < 2
                or progress - recent[0] < self._limits.min_shift_ratio / 2
            ):
                return LaneChangeDecision(
                    "approaching", source if 0 < offset < 1 else None, direction
                )
            maneuver.state = "changing"

        if progress >= margin and not self._config.temporal_path:
            maneuver.state = "settling"
        elif progress <= -margin:
            maneuver.state = "changing"

        if maneuver.state == "settling":
            completed = self._advance_settling(
                maneuver, target, frame_shape, timestamp_ms
            )
            if completed is not None:
                return completed
        else:
            maneuver.stable_since_ms = None

        return LaneChangeDecision(maneuver.state, source, direction, target)

    def _observe_change(
        self,
        maneuver: _Maneuver,
        source: EgoLane | None,
        measured: tuple[Polyline, ...],
        frame_shape: tuple[int, int],
        timestamp_ms: int,
    ) -> LaneChangeDecision | None:
        """Use prediction to locate the shared marking, then verify both sides of the crossing."""
        direction = maneuver.direction
        height, width = frame_shape
        row = height * self._config.reference_y_ratio
        assert self._source is not None
        shared = self._source[direction]
        if maneuver.target is not None:
            shared = maneuver.target["right" if direction == "left" else "left"]
        boundaries = (
            [maneuver.outer, shared] if direction == "left" else [shared, maneuver.outer]
        )
        left, right = _match_boundaries(
            boundaries, list(measured), row,
            self._width_px * self._limits.match_distance_ratio,
        )
        target = None if left is None or right is None else align_lane(
            left, right, frame_shape, self._config
        )
        if target is not None:
            _, target_width = near_lane_position(target, frame_shape, self._config)
            if not 0.5 * self._width_px <= target_width <= 1.5 * self._width_px:
                target = None

        measured_shared = right if direction == "left" else left
        if measured_shared is not None:
            points = _ordered_points(measured_shared)
            if points[0, 1] <= row <= points[-1, 1]:
                x = np.interp(row, points[:, 1], points[:, 0])
                delta = x - width * self._config.ego_x_ratio
                distance = -delta if direction == "left" else delta
                if 0 <= distance <= self._limits.approach_ratio * self._width_px:
                    maneuver.observed_approach = True

        offset = None if target is None else reference_lane_offset(
            target, frame_shape, self._config
        )
        margin = self._limits.crossing_margin_ratio
        if not (maneuver.observed_approach and offset is not None
                and margin <= offset <= 1 - margin):
            maneuver.stable_since_ms = None
            if maneuver.state == "settling":
                maneuver.state = "changing"
            return None

        maneuver.state = "settling"
        maneuver.outer = target[direction]
        complete = self._advance_settling(maneuver, target, frame_shape, timestamp_ms)
        if complete is not None:
            assert maneuver.stable_since_ms is not None
            return LaneChangeDecision(
                complete.state, complete.ego_lane,
                event={"direction": direction, "transition_ms": maneuver.stable_since_ms,
                       "confirmed_ms": timestamp_ms},
            )
        return LaneChangeDecision("settling", source, direction, target)

    def update(
        self,
        lanes: list[Polyline],
        frame_shape: tuple[int, int],
        *,
        frame_index: int,
        timestamp_ms: int | None,
        measured: tuple[Polyline, ...] = (),
    ) -> LaneChangeDecision:
        """현재 프레임의 차선으로 경계 연결과 변경 상태를 갱신한다."""
        if timestamp_ms is None or timestamp_ms < 0:
            self.reset()
            return LaneChangeDecision(
                "unknown", select_ego_lane(lanes, frame_shape, self._config)
            )
        previous = self._last_frame
        self._last_frame = (frame_shape, frame_index, timestamp_ms)
        if previous is not None:
            shape, index, time_ms = previous
            if (
                shape != frame_shape
                or frame_index <= index
                or not 0 < timestamp_ms - time_ms <= self._limits.max_gap_ms
            ):
                return self._acquire(lanes, frame_shape, timestamp_ms, "unknown")

        if self._source is None:
            return self._acquire(lanes, frame_shape, timestamp_ms, "keep")
        if (
            self._last_seen_ms is None
            or timestamp_ms - self._last_seen_ms > self._limits.max_gap_ms
        ):
            return self._acquire(lanes, frame_shape, timestamp_ms, "unknown")

        maneuver = self._maneuver
        if (
            maneuver is not None
            and timestamp_ms - maneuver.started_ms > self._limits.max_maneuver_ms
        ):
            return self._acquire(lanes, frame_shape, timestamp_ms, "unknown")
        source, outer = self._track(self._source, lanes, frame_shape)
        if maneuver is not None and self._config.temporal_path:
            observed_decision = self._observe_change(
                maneuver, source, measured, frame_shape, timestamp_ms
            )
            if observed_decision is not None:
                self._last_seen_ms = timestamp_ms
                return observed_decision
        offset = (
            reference_lane_offset(source, frame_shape, self._config)
            if source is not None
            else None
        )
        if source is None or offset is None:
            if maneuver is None:
                return self._acquire(lanes, frame_shape, timestamp_ms, "unknown")
            self._offsets.clear()
            recovered = self._recover_settling_target(
                maneuver, lanes, frame_shape, timestamp_ms, None
            )
            if recovered is not None:
                return recovered
            maneuver.stable_since_ms = None
            return LaneChangeDecision(
                "unknown", None, maneuver.direction, reason="missing_source_lane"
            )

        _, self._width_px = near_lane_position(source, frame_shape, self._config)
        if maneuver is None:
            decision = self._approach(lanes, source, frame_shape, offset, timestamp_ms)
            if self._maneuver is not None and self._config.temporal_path:
                observed_decision = self._observe_change(
                    self._maneuver, source, measured, frame_shape, timestamp_ms
                )
                if observed_decision is not None:
                    self._last_seen_ms = timestamp_ms
                    return observed_decision
            if decision.state != "unknown":
                self._last_seen_ms = timestamp_ms
            return decision

        direction = maneuver.direction
        if outer is None:
            recovered = self._recover_settling_target(
                maneuver, lanes, frame_shape, timestamp_ms, source
            )
            if recovered is not None:
                return recovered
            maneuver.stable_since_ms = None
            if maneuver.state == "approaching" and 0 < offset < 1:
                return LaneChangeDecision("unknown", source, direction)
            return LaneChangeDecision(
                "unknown", source, direction, reason="missing_target_lane"
            )
        maneuver.outer = outer
        target_bounds: EgoLane = (
            {"left": outer, "right": source["left"]}
            if direction == "left"
            else {"left": source["right"], "right": outer}
        )
        target = align_lane(
            target_bounds["left"], target_bounds["right"], frame_shape, self._config
        )
        if target is None:
            recovered = self._recover_settling_target(
                maneuver, lanes, frame_shape, timestamp_ms, source
            )
            if recovered is not None:
                return recovered
            maneuver.stable_since_ms = None
            _, reason = build_lane_change_polygon(
                source, target_bounds, direction, frame_shape, self._config
            )
            return LaneChangeDecision(
                "unknown", source, direction, reason=reason or "invalid_path_polygon"
            )
        self._last_seen_ms = timestamp_ms
        return self._advance(
            maneuver, source, target, frame_shape, offset, timestamp_ms
        )
