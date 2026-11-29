"""Validation for environment values consumed by the benchmark EGO launch.

The launch files use ``$(optenv EGO_...)`` for these values.  Keeping the
allowlist here makes a typo fail before ROS is started instead of silently
falling back to a different planner configuration.
"""

from __future__ import annotations

import math
from typing import Any, Mapping


# This is intentionally the union of values read by ego.sh and
# advanced_param_sim.xml, plus benchmark-only values that are consumed by the
# host/Kit bridge before ego.sh starts.
EGO_ENV_KEYS = frozenset(
    {
        "EGO_BOUNDS_MIN_Z",
        "EGO_BRANCH",
        "EGO_CLOUD_TOPIC",
        "EGO_DEPTH_FILTER_MAXDIST",
        "EGO_DEPTH_TOPIC",
        "EGO_EXPLORE_PARA_PATH",
        "EGO_GRID_MAP_FADING_TIME",
        "EGO_GRID_MAP_ODOM_TOPIC",
        "EGO_GOAL_LOOK_FORWARD",
        "EGO_LOCAL_UPDATE_RANGE_X",
        "EGO_LOCAL_UPDATE_RANGE_Y",
        "EGO_LOCAL_UPDATE_RANGE_Z",
        "EGO_LAUNCH_FILE",
        "EGO_MAP_ONLY",
        "EGO_MAX_ACC",
        "EGO_MAX_JER",
        "EGO_MAX_RAY_LENGTH",
        "EGO_MAX_SNA",
        "EGO_MAX_VEL",
        "EGO_OBS_MODE",
        "EGO_PERCEPTION_LEFT_ANGLE",
        "EGO_PERCEPTION_MAX_DIST",
        "EGO_PERCEPTION_RIGHT_ANGLE",
        "EGO_PERCEPTION_TOP_ANGLE",
        "EGO_PERCEPTION_VIS_DIST",
        "EGO_PLANNER_ODOM_TOPIC",
        "EGO_PUBLISH_FAKE_RC",
        "EGO_REPLAN_TIME",
        "EGO_SIM_ODOM_TOPIC",
        "EGO_THRESH_REPLAN1",
        "EGO_THRESH_REPLAN2",
        "EGO_THRESH_REPLAN3",
        "EGO_TRAJ_HEARTBEAT_TIMEOUT",
        "EGO_TRAJ_TIME_FORWARD",
        "EGO_VIRTUAL_CEIL",
        "EGO_VIRTUAL_GROUND",
        "EGO_VIRTUAL_GROUND_MARGIN",
        "EGO_VISUAL_INFLAT_MAP_FOLLOW_ODOM_Z",
        "EGO_VISUAL_INFLAT_MAP_HEIGHT",
        "EGO_VISUAL_INFLAT_MAP_WINDOW_Z",
        "EGO_YAW_ACCEL_LIMIT",
        "EGO_YAW_RATE_LIMIT",
        "EGO_OBSTACLES_INFLATION",
        "EGO_OBSTACLE_CLEARANCE",
        "EGO_OBSTACLE_CLEARANCE_SOFT",
    }
)

_NON_NEGATIVE = frozenset(
    {
        "EGO_DEPTH_FILTER_MAXDIST",
        "EGO_LOCAL_UPDATE_RANGE_X",
        "EGO_LOCAL_UPDATE_RANGE_Y",
        "EGO_LOCAL_UPDATE_RANGE_Z",
        "EGO_MAX_ACC",
        "EGO_MAX_JER",
        "EGO_MAX_RAY_LENGTH",
        "EGO_MAX_SNA",
        "EGO_MAX_VEL",
        "EGO_OBSTACLES_INFLATION",
        "EGO_OBSTACLE_CLEARANCE",
        "EGO_OBSTACLE_CLEARANCE_SOFT",
        "EGO_PERCEPTION_LEFT_ANGLE",
        "EGO_PERCEPTION_MAX_DIST",
        "EGO_PERCEPTION_RIGHT_ANGLE",
        "EGO_PERCEPTION_TOP_ANGLE",
        "EGO_PERCEPTION_VIS_DIST",
        "EGO_REPLAN_TIME",
        "EGO_THRESH_REPLAN1",
        "EGO_THRESH_REPLAN2",
        "EGO_THRESH_REPLAN3",
        "EGO_TRAJ_HEARTBEAT_TIMEOUT",
        "EGO_TRAJ_TIME_FORWARD",
        "EGO_VIRTUAL_CEIL",
        "EGO_VIRTUAL_GROUND_MARGIN",
        "EGO_VISUAL_INFLAT_MAP_HEIGHT",
        "EGO_VISUAL_INFLAT_MAP_WINDOW_Z",
        "EGO_YAW_ACCEL_LIMIT",
        "EGO_YAW_RATE_LIMIT",
    }
)

_FOLLOWER_LIMIT_KEYS = frozenset(
    {
        "VISUALFM_EGO_FOLLOW_BRAKE_ACCEL",
        "VISUALFM_EGO_FOLLOW_STOP_SPEED",
        "VISUALFM_EGO_FOLLOW_ARRIVAL_RADIUS",
        "VISUALFM_EGO_FOLLOW_FINAL_SPEED_CAP",
        "VISUALFM_EGO_FOLLOW_FINAL_KP_SCALE",
        "VISUALFM_EGO_FOLLOW_LOOKAHEAD",
        "VISUALFM_EGO_FOLLOW_LOOKAHEAD_SPEED_FLOOR",
        "VISUALFM_EGO_FOLLOW_CRUISE_SPEED_CAP",
        "VISUALFM_EGO_FOLLOW_CRUISE_ACCEL_CAP",
        "VISUALFM_EGO_FOLLOW_JERK_CAP",
        "VISUALFM_EGO_FOLLOW_PATH_LOOKAHEAD",
        "VISUALFM_EGO_FOLLOW_TRAIL_SPACING",
        "VISUALFM_EGO_FOLLOW_TRAIL_WARMUP_SEC",
        "VISUALFM_EGO_SNAP_DISTANCE",
        "VISUALFM_EGO_SNAP_HOLD_SEC",
        "VISUALFM_EGO_REINIT_JUMP_DISTANCE",
    }
)


def _number(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def validate_ego_environment(environment: Mapping[str, Any]) -> dict[str, str]:
    """Validate and stringify EGO environment values without mutating input."""

    values = {str(key): value for key, value in environment.items()}
    unknown = sorted(key for key in values if key.startswith("EGO_") and key not in EGO_ENV_KEYS)
    if unknown:
        raise ValueError(
            "unknown EGO environment key(s): "
            + ", ".join(unknown)
            + "; add it only with a documented ROS consumer"
        )

    parsed: dict[str, float] = {}
    for name in _NON_NEGATIVE | {
        "EGO_GRID_MAP_FADING_TIME",
        "EGO_VIRTUAL_GROUND",
        "EGO_BOUNDS_MIN_Z",
    } | _FOLLOWER_LIMIT_KEYS:
        if name not in values or values[name] in (None, ""):
            continue
        parsed[name] = _number(name, values[name])
        if name in _NON_NEGATIVE | _FOLLOWER_LIMIT_KEYS and parsed[name] < 0.0:
            raise ValueError(f"{name} must be non-negative, got {parsed[name]}")

    if "EGO_MAX_VEL" in parsed and parsed["EGO_MAX_VEL"] <= 0.0:
        raise ValueError("EGO_MAX_VEL must be greater than zero")
    for name in ("EGO_MAX_ACC", "EGO_MAX_JER", "EGO_MAX_SNA"):
        if name in parsed and parsed[name] <= 0.0:
            raise ValueError(f"{name} must be greater than zero")
    if (
        "EGO_OBSTACLE_CLEARANCE" in parsed
        and "EGO_OBSTACLE_CLEARANCE_SOFT" in parsed
        and parsed["EGO_OBSTACLE_CLEARANCE_SOFT"] < parsed["EGO_OBSTACLE_CLEARANCE"]
    ):
        raise ValueError("EGO_OBSTACLE_CLEARANCE_SOFT must be >= EGO_OBSTACLE_CLEARANCE")
    # The legacy backend controller deliberately permits follower limits
    # to differ from planner limits. HUZHOU, for example, uses extra braking
    # authority and a higher final follower speed cap. Validate each value,
    # but do not impose a cross-system ordering that changes that contract.
    if "EGO_OBS_MODE" in values and str(values["EGO_OBS_MODE"]).strip().lower() not in {"depth", "cloud"}:
        raise ValueError("EGO_OBS_MODE must be 'depth' or 'cloud'")
    for name in (
        "EGO_MAP_ONLY",
        "EGO_PUBLISH_FAKE_RC",
        "EGO_GOAL_LOOK_FORWARD",
        "EGO_VISUAL_INFLAT_MAP_FOLLOW_ODOM_Z",
        "VISUALFM_EGO_SNAP_FIRST_YAW",
        "VISUALFM_EGO_SNAP_POSITION_ON_GOAL_RESET",
        "VISUALFM_EGO_HARD_HOLD_ON_YAW_GOAL",
    ):
        valid_bool = {"0", "1", "true", "false", "yes", "no", "on", "off"}
        if name in values and str(values[name]).strip().lower() not in valid_bool:
            raise ValueError(f"{name} must be a boolean value")
    for name in ("EGO_PLANNER_ODOM_TOPIC", "EGO_GRID_MAP_ODOM_TOPIC", "EGO_SIM_ODOM_TOPIC"):
        if name in values and not str(values[name]).strip():
            raise ValueError(f"{name} must not be empty")

    return {name: str(value) for name, value in values.items()}
