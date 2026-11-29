"""Composable success criteria for automated navigation evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence


ORIENTATION_DISABLED = "disabled"
ORIENTATION_ENDPOINT_YAW = "endpoint_yaw"
ORIENTATION_FACE_PLACE_POSITION = "face_place_position"
ORIENTATION_MODES = {
    ORIENTATION_DISABLED,
    ORIENTATION_ENDPOINT_YAW,
    ORIENTATION_FACE_PLACE_POSITION,
}
EVALUATION_MODES = {"full_task", "navigation_only", "grasp_segment", "place_segment"}


def parse_evaluation_mode(value: Any) -> str:
    """Validate the task-level success mode exported by eval config."""
    mode = str(value or "full_task").strip().lower()
    if mode not in EVALUATION_MODES:
        raise ValueError(
            f"BENCHMARK_EVAL_EVALUATION_MODE must be one of {sorted(EVALUATION_MODES)}; got {mode!r}"
        )
    return mode


def wrap_to_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class SuccessCriteriaResult:
    position_error_m: float | None
    position_tolerance_m: float
    position_ok: bool
    object_recognition_required: bool
    object_recognized: bool
    recognition_ok: bool
    orientation_mode: str
    orientation_required: bool
    desired_yaw_rad: float | None
    current_yaw_rad: float | None
    yaw_error_rad: float | None
    yaw_tolerance_rad: float
    orientation_ok: bool

    @property
    def success(self) -> bool:
        return self.position_ok and self.recognition_ok and self.orientation_ok

    def as_dict(self) -> dict[str, float | bool | str | None]:
        payload = asdict(self)
        payload["success"] = self.success
        return payload


def evaluation_success_reached(
    evaluation_mode: str,
    criteria: SuccessCriteriaResult,
    task_success: bool,
) -> bool:
    """Return the stop condition without conflating nav and object tasks."""
    mode = parse_evaluation_mode(evaluation_mode)
    if mode == "navigation_only":
        return bool(criteria.success)
    return bool(task_success)


@dataclass(frozen=True)
class InteractionReadinessResult:
    """Result of checking whether a pose sample is ready for an interaction."""

    available: bool
    success: bool
    target_position: tuple[float, float, float] | None
    distance_threshold_m: float
    yaw_threshold_rad: float
    use_3d_distance: bool
    matched_sample_count: int
    best_distance_m: float | None
    best_yaw_error_rad: float | None
    z_offset_min_m: float | None = None
    z_offset_max_m: float | None = None
    best_z_offset_m: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_interaction_readiness(
    samples: Sequence[dict[str, Any]],
    *,
    target_position: Sequence[float] | None,
    distance_threshold_m: float,
    yaw_threshold_rad: float,
    expected_phase: str | None = None,
    use_3d_distance: bool = True,
    z_offset_min_m: float | None = None,
    z_offset_max_m: float | None = None,
) -> InteractionReadinessResult:
    """Check historical pose samples against an interaction target.

    A sample is ready when its planar or 3D distance, optional relative-height
    interval, and projected yaw all satisfy the configured tolerances.
    ``available`` distinguishes missing data from a stage that was never ready.
    """
    target: tuple[float, float, float] | None = None
    if target_position is not None and len(target_position) >= 3:
        target = tuple(float(target_position[index]) for index in range(3))
    distance_threshold = max(float(distance_threshold_m), 0.0)
    yaw_threshold = max(float(yaw_threshold_rad), 0.0)
    if (z_offset_min_m is None) != (z_offset_max_m is None):
        raise ValueError("z_offset_min_m and z_offset_max_m must be set together")
    if z_offset_min_m is not None:
        z_offset_min_m = float(z_offset_min_m)
        z_offset_max_m = float(z_offset_max_m)
        if (
            not all(math.isfinite(value) for value in (z_offset_min_m, z_offset_max_m))
            or z_offset_min_m > z_offset_max_m
        ):
            raise ValueError("z offset interval must be finite with min <= max")
    phase = str(expected_phase or "").strip().lower()
    if target is None or not samples:
        return InteractionReadinessResult(
            available=False,
            success=False,
            target_position=target,
            distance_threshold_m=distance_threshold,
            yaw_threshold_rad=yaw_threshold,
            use_3d_distance=bool(use_3d_distance),
            matched_sample_count=0,
            best_distance_m=None,
            best_yaw_error_rad=None,
            z_offset_min_m=z_offset_min_m,
            z_offset_max_m=z_offset_max_m,
        )

    matched_sample_count = 0
    best_distance: float | None = None
    best_yaw_error: float | None = None
    best_z_offset: float | None = None
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        sample_phase = str(sample.get("phase") or "").strip().lower()
        if phase and sample_phase and sample_phase != phase:
            continue
        position = sample.get("position")
        yaw = sample.get("yaw_rad", sample.get("yaw", sample.get("current_yaw_rad")))
        if position is None or yaw in (None, ""):
            continue
        try:
            if len(position) < 3:
                continue
            current = tuple(float(position[index]) for index in range(3))
            current_yaw = float(yaw)
        except (TypeError, ValueError):
            continue

        delta = [target[index] - current[index] for index in range(3)]
        horizontal_distance = math.hypot(delta[0], delta[1])
        current_distance = (
            math.sqrt(sum(value * value for value in delta))
            if use_3d_distance
            else horizontal_distance
        )
        desired_yaw = current_yaw if horizontal_distance <= 1.0e-6 else math.atan2(delta[1], delta[0])
        yaw_error = abs(wrap_to_pi(current_yaw - desired_yaw))
        z_offset = current[2] - target[2]
        matched_sample_count += 1
        best_distance = current_distance if best_distance is None else min(best_distance, current_distance)
        best_yaw_error = yaw_error if best_yaw_error is None else min(best_yaw_error, yaw_error)
        if best_z_offset is None or abs(z_offset) < abs(best_z_offset):
            best_z_offset = z_offset
        height_ok = z_offset_min_m is None or z_offset_min_m <= z_offset <= z_offset_max_m
        if current_distance <= distance_threshold and yaw_error <= yaw_threshold and height_ok:
            return InteractionReadinessResult(
                available=True,
                success=True,
                target_position=target,
                distance_threshold_m=distance_threshold,
                yaw_threshold_rad=yaw_threshold,
                use_3d_distance=bool(use_3d_distance),
                matched_sample_count=matched_sample_count,
                best_distance_m=best_distance,
                best_yaw_error_rad=best_yaw_error,
                z_offset_min_m=z_offset_min_m,
                z_offset_max_m=z_offset_max_m,
                best_z_offset_m=best_z_offset,
            )

    return InteractionReadinessResult(
        available=True,
        success=False,
        target_position=target,
        distance_threshold_m=distance_threshold,
        yaw_threshold_rad=yaw_threshold,
        use_3d_distance=bool(use_3d_distance),
        matched_sample_count=matched_sample_count,
        best_distance_m=best_distance,
        best_yaw_error_rad=best_yaw_error,
        z_offset_min_m=z_offset_min_m,
        z_offset_max_m=z_offset_max_m,
        best_z_offset_m=best_z_offset,
    )


def evaluate_success_criteria(
    *,
    current_position: Sequence[float] | None,
    current_yaw_rad: float | None,
    goal_position: Sequence[float] | None,
    position_tolerance_m: float,
    object_recognition_required: bool,
    object_recognized: bool,
    orientation_mode: str,
    yaw_tolerance_rad: float,
    endpoint_yaw_rad: float | None = None,
    place_position: Sequence[float] | None = None,
) -> SuccessCriteriaResult:
    mode = str(orientation_mode).strip().lower()
    if mode not in ORIENTATION_MODES:
        raise ValueError(f"unsupported orientation mode: {orientation_mode!r}")

    position_error_m = None
    if current_position is not None and goal_position is not None:
        deltas = [float(current_position[index]) - float(goal_position[index]) for index in range(3)]
        position_error_m = math.sqrt(sum(delta * delta for delta in deltas))
    position_ok = position_error_m is not None and position_error_m <= position_tolerance_m

    recognition_ok = (not object_recognition_required) or bool(object_recognized)
    orientation_required = mode != ORIENTATION_DISABLED
    desired_yaw_rad = None
    if mode == ORIENTATION_ENDPOINT_YAW:
        desired_yaw_rad = endpoint_yaw_rad
    elif mode == ORIENTATION_FACE_PLACE_POSITION and current_position is not None and place_position is not None:
        dx = float(place_position[0]) - float(current_position[0])
        dy = float(place_position[1]) - float(current_position[1])
        if math.hypot(dx, dy) > 1.0e-6:
            desired_yaw_rad = math.atan2(dy, dx)

    yaw_error_rad = None
    if desired_yaw_rad is not None and current_yaw_rad is not None:
        yaw_error_rad = abs(wrap_to_pi(float(current_yaw_rad) - float(desired_yaw_rad)))
    orientation_ok = (not orientation_required) or (
        yaw_error_rad is not None and yaw_error_rad <= yaw_tolerance_rad
    )

    return SuccessCriteriaResult(
        position_error_m=position_error_m,
        position_tolerance_m=float(position_tolerance_m),
        position_ok=position_ok,
        object_recognition_required=bool(object_recognition_required),
        object_recognized=bool(object_recognized),
        recognition_ok=recognition_ok,
        orientation_mode=mode,
        orientation_required=orientation_required,
        desired_yaw_rad=None if desired_yaw_rad is None else float(desired_yaw_rad),
        current_yaw_rad=None if current_yaw_rad is None else float(current_yaw_rad),
        yaw_error_rad=yaw_error_rad,
        yaw_tolerance_rad=float(yaw_tolerance_rad),
        orientation_ok=orientation_ok,
    )
