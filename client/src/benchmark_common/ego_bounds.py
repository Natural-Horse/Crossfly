"""Pure helpers for deriving the EGO planner map bounds from a trajectory.

The collect and eval paths must use the same bounds calculation.  Planned
trajectories contain the legacy ``runtime_tasks`` rows, while finalized
trajectories contain normalized ``waypoints``; this module accepts both
representations without depending on either application package.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping


DEFAULT_MARGINS: dict[str, float] = {
    "x": 8.0,
    "y": 8.0,
    "z": 2.0,
}


def _finite_point(values: Any, field: str) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{field} must contain exactly x, y, z")
    try:
        point = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} has non-numeric coordinates") from exc
    if not all(math.isfinite(value) for value in point):
        raise ValueError(f"{field} coordinates must be finite")
    return point


def _runtime_task_points(spec: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    tasks = spec.get("runtime_tasks")
    if not isinstance(tasks, list):
        return []
    points: list[tuple[float, float, float]] = []
    for index, task in enumerate(tasks):
        if not isinstance(task, Mapping):
            raise ValueError(f"runtime_tasks[{index}] must be an object")
        waypoint = str(task.get("waypoint", "")).strip()
        values = tuple(task.get(axis) for axis in ("x", "y", "z"))
        if waypoint == "3":
            if values != ("/", "/", "/"):
                raise ValueError("yaw-only waypoint 3 must use '/' for x, y and z")
            continue
        if waypoint not in {"0", "1"}:
            raise ValueError(f"unsupported runtime waypoint: {waypoint!r}")
        if any(value is None for value in values):
            raise ValueError(f"movement waypoint {waypoint} requires x, y and z")
        points.append(_finite_point(values, f"runtime_tasks[{index}]"))
    return points


def _waypoint_points(spec: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    waypoints = spec.get("waypoints")
    if not isinstance(waypoints, list):
        return []
    points: list[tuple[float, float, float]] = []
    for index, waypoint in enumerate(waypoints):
        if not isinstance(waypoint, Mapping):
            raise ValueError(f"waypoints[{index}] must be an object")
        points.append(_finite_point(waypoint.get("position"), f"waypoints[{index}].position"))
    return points


def _margin(value: Any, axis: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"EGO map margin {axis} must be numeric") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"EGO map margin {axis} must be finite and positive")
    return result


def ego_map_bounds(
    trajectory_spec: Mapping[str, Any],
    margins: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Compute the six EGO global-box values without touching the filesystem."""
    points = _runtime_task_points(trajectory_spec)
    if not points:
        points = _waypoint_points(trajectory_spec)
    if not points:
        raise ValueError("trajectory has no numeric positions for EGO map bounds")
    provided = margins or {}
    resolved = {
        axis: _margin(provided.get(axis, default), axis)
        for axis, default in DEFAULT_MARGINS.items()
    }
    mins = [min(point[index] for point in points) - resolved[axis] for index, axis in enumerate(("x", "y", "z"))]
    maxs = [max(point[index] for point in points) + resolved[axis] for index, axis in enumerate(("x", "y", "z"))]
    return {
        "drone_0_box_min_x": mins[0],
        "drone_0_box_min_y": mins[1],
        "drone_0_box_min_z": mins[2],
        "drone_0_box_max_x": maxs[0],
        "drone_0_box_max_y": maxs[1],
        "drone_0_box_max_z": maxs[2],
    }


def ego_map_margins_from_env(env: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Read the existing environment names into pure numeric margin values."""
    values = env or {}
    return {
        axis: _margin(values.get(f"BENCHMARK_EGO_MAP_MARGIN_{axis.upper()}", default), axis)
        for axis, default in DEFAULT_MARGINS.items()
    }


def render_ego_explore_yaml(bounds: Mapping[str, Any]) -> str:
    required = (
        "drone_0_box_min_x",
        "drone_0_box_min_y",
        "drone_0_box_min_z",
        "drone_0_box_max_x",
        "drone_0_box_max_y",
        "drone_0_box_max_z",
    )
    values = {key: float(bounds[key]) for key in required}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("EGO map bounds must be finite")
    return "\n".join(f"{key}: {values[key]:.6f}" for key in required) + "\n"


def write_ego_explore_yaml(
    path: Path,
    trajectory_spec: Mapping[str, Any],
    env: Mapping[str, Any] | None = None,
    *,
    write: bool = True,
) -> Path:
    """Render a trajectory-specific EGO config, optionally writing it."""
    bounds = ego_map_bounds(trajectory_spec, ego_map_margins_from_env(env))
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_ego_explore_yaml(bounds), encoding="utf-8")
    return path
