"""Small, dependency-free helpers for stabilising direct-PD yaw commands."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle to the half-open interval [-pi, pi)."""

    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def angle_difference_rad(first: float, second: float) -> float:
    """Return the signed shortest rotation from ``second`` to ``first``."""

    return wrap_angle_rad(float(first) - float(second))


def smooth_yaw_targets(
    raw_yaws: Iterable[float],
    *,
    initial_yaw: float,
    max_step_rad: float = 0.35,
    ema_alpha: float = 0.65,
) -> np.ndarray:
    """Return a continuous, rate-limited sequence of yaw targets.

    StarVLA returns each action's yaw delta relative to the observation used
    for the horizon.  A single bad token can therefore turn adjacent goals
    into opposite rotations.  We unwrap each target against the previous
    filtered target, apply a small exponential filter, and cap the per-point
    change.  Position commands are intentionally untouched.

    ``max_step_rad <= 0`` disables the rate limit; ``ema_alpha <= 0`` keeps
    the previous target and ``ema_alpha >= 1`` disables the EMA component.
    """

    alpha = min(max(float(ema_alpha), 0.0), 1.0)
    limit = max(float(max_step_rad), 0.0)
    previous = wrap_angle_rad(initial_yaw)
    smoothed: list[float] = []
    for raw in raw_yaws:
        target = wrap_angle_rad(float(raw))
        delta = wrap_angle_rad(target - previous)
        step = delta * alpha
        if limit > 0.0:
            step = min(max(step, -limit), limit)
        previous = wrap_angle_rad(previous + step)
        smoothed.append(previous)
    return np.asarray(smoothed, dtype=np.float64)
