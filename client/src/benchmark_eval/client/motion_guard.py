"""Kinematic safety checks for direct-PD StarVLA actions."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class MotionDecision:
    allowed: bool
    reason: str = ""


class DirectPDMotionGuard:
    """Reject action targets and tracking motion that violate body-frame limits."""

    def __init__(
        self,
        *,
        forward_cone_deg: float = 80.0,
        turn_threshold_deg: float = 35.0,
        turn_max_translation_m: float = 0.25,
        max_horizontal_step_m: float = 2.00,
        max_vertical_step_m: float = 0.35,
        max_roll_pitch_deg: float = 12.0,
        tracking_min_displacement_m: float = 0.05,
    ) -> None:
        values = {
            "forward_cone_deg": forward_cone_deg,
            "turn_threshold_deg": turn_threshold_deg,
            "turn_max_translation_m": turn_max_translation_m,
            "max_horizontal_step_m": max_horizontal_step_m,
            "max_vertical_step_m": max_vertical_step_m,
            "max_roll_pitch_deg": max_roll_pitch_deg,
            "tracking_min_displacement_m": tracking_min_displacement_m,
        }
        if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in values.values()):
            raise ValueError("motion guard limits must be finite and >= 0")
        if not 0.0 < float(forward_cone_deg) <= 180.0:
            raise ValueError("forward_cone_deg must be in (0, 180]")
        self.forward_cone_rad = math.radians(float(forward_cone_deg))
        self.turn_threshold_rad = math.radians(float(turn_threshold_deg))
        self.turn_max_translation_m = float(turn_max_translation_m)
        self.max_horizontal_step_m = float(max_horizontal_step_m)
        self.max_vertical_step_m = float(max_vertical_step_m)
        self.max_roll_pitch_rad = math.radians(float(max_roll_pitch_deg))
        self.tracking_min_displacement_m = float(tracking_min_displacement_m)

    def validate_action(self, action_step: np.ndarray) -> MotionDecision:
        action = np.asarray(action_step, dtype=np.float64).reshape(-1)
        if action.size < 6 or not np.all(np.isfinite(action[:6])):
            return MotionDecision(False, "action must contain six finite values")
        forward, lateral, vertical = (float(value) for value in action[:3])
        yaw_delta = float(action[5])
        horizontal = math.hypot(forward, lateral)
        if horizontal > self.max_horizontal_step_m:
            return MotionDecision(
                False,
                f"horizontal step {horizontal:.3f}m exceeds {self.max_horizontal_step_m:.3f}m",
            )
        if abs(vertical) > self.max_vertical_step_m:
            return MotionDecision(
                False,
                f"vertical step {vertical:.3f}m exceeds +/-{self.max_vertical_step_m:.3f}m",
            )
        # StarVLA horizon positions are cumulative offsets from the request
        # pose, not independent per-controller steps.  A route may therefore
        # combine a meaningful translation with a yaw change.  Treat it as an
        # in-place turn only when the translation is already small; otherwise
        # it is a normal curved/forward motion and the direction guard below
        # remains responsible for rejecting sideways/backwards movement.
        turning = (
            abs(yaw_delta) >= self.turn_threshold_rad
            and horizontal <= self.turn_max_translation_m
        )
        if not turning and horizontal >= self.tracking_min_displacement_m:
            direction = abs(math.atan2(lateral, forward))
            if direction > self.forward_cone_rad:
                return MotionDecision(
                    False,
                    f"body-frame motion angle {math.degrees(direction):.1f}deg exceeds "
                    f"forward cone +/-{math.degrees(self.forward_cone_rad):.1f}deg",
                )
        return MotionDecision(True, "turn" if turning else "forward")

    def validate_tracking(
        self,
        start_state: np.ndarray,
        current_state: np.ndarray,
        *,
        turning: bool,
    ) -> MotionDecision:
        start = np.asarray(start_state, dtype=np.float64).reshape(-1)
        current = np.asarray(current_state, dtype=np.float64).reshape(-1)
        if start.size < 6 or current.size < 6 or not np.all(np.isfinite(current[:6])):
            return MotionDecision(False, "tracking state is missing or non-finite")
        if abs(float(current[3])) > self.max_roll_pitch_rad or abs(float(current[4])) > self.max_roll_pitch_rad:
            return MotionDecision(
                False,
                f"roll/pitch exceeds {math.degrees(self.max_roll_pitch_rad):.1f}deg",
            )
        displacement = current[:3] - start[:3]
        if abs(float(displacement[2])) > self.max_vertical_step_m + self.tracking_min_displacement_m:
            return MotionDecision(False, "tracked vertical displacement exceeds action safety envelope")
        horizontal_world = displacement[:2]
        horizontal = float(np.linalg.norm(horizontal_world))
        if turning and horizontal > self.turn_max_translation_m + self.tracking_min_displacement_m:
            return MotionDecision(False, "vehicle drifted while executing a turn")
        if not turning and horizontal >= self.tracking_min_displacement_m:
            yaw = float(start[5])
            forward = math.cos(yaw) * float(horizontal_world[0]) + math.sin(yaw) * float(horizontal_world[1])
            lateral = -math.sin(yaw) * float(horizontal_world[0]) + math.cos(yaw) * float(horizontal_world[1])
            direction = abs(math.atan2(lateral, forward))
            if direction > self.forward_cone_rad:
                return MotionDecision(False, "tracked motion left the permitted forward cone")
        return MotionDecision(True, "tracking is within limits")
