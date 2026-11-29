from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
from typing import Any

from benchmark_common import resolve_scene_gauss_rotate
from benchmark_common.io import load_json

from benchmark_eval.catalog import EvalTrajectory
from benchmark_eval.job import EvalRuntime
from benchmark_eval.manipulation import apply_manipulation_mode, bind_manipulation_runtime, validate_manipulation_segment


def scene_object_name_for_eval(authored_name: str, bundle_name: str) -> str:
    """Resolve known annotation/scene prim mismatches for runtime commands."""
    name = str(authored_name or "").strip()
    # These annotations have a _01 suffix, while the Yinluyuan Isaac scene
    # contains the unsuffixed prims under /World/gauss.
    aliases = {
        ("yinluyuan_delete_float_liangzhu_03", "glass_bottle_01"): "glass_bottle",
        ("yinluyuan_delete_float_liangzhu_03", "wine_bottle_01"): "wine_bottle",
        ("yinluyuan_delete_float_liangzhu_03", "shampoo_01"): "shampoo",
        ("yinluyuan_delete_float_liangzhu_02", "cola_01"): "cola",
        ("yinluyuan_delete_float_liangzhu_04", "wooden_mug_01"): "wooden_mug",
    }
    if (bundle_name, name) in aliases:
        return aliases[(bundle_name, name)]
    return name


def validate_waypoint_roles(
    waypoints: list[dict[str, Any]], evaluation_mode: str, *, context: str = "trajectory"
) -> str:
    """Validate route ordering shared by finalized, planned and single inputs.

    Navigation-only legacy routes retain ``start/reference*/goal``.  Semantic
    navigation-only demos may use the same full route roles as full-task data;
    they exercise both router phases without mutating scene objects.
    """
    roles = [str(item.get("role", "")).strip() for item in waypoints]
    semantic = (
        ["start"]
        + ["pre_grasp_intermediate"] * roles.count("pre_grasp_intermediate")
        + ["grasp"]
        + ["post_grasp_intermediate"] * roles.count("post_grasp_intermediate")
        + ["place"]
    )
    legacy_navigation = (
        len(roles) >= 2
        and roles[0] == "start"
        and roles[-1] == "goal"
        and all(role == "reference" for role in roles[1:-1])
    )
    collected_runtime_path = (
        len(roles) >= 3
        and roles[0] == "start"
        and roles[-1] == "move"
        and all(role in {"turn", "move"} for role in roles[1:])
        and all(roles[index] != roles[index - 1] for index in range(2, len(roles)))
    )
    if evaluation_mode in {"full_task", "grasp_segment", "place_segment"}:
        if roles == semantic:
            return "semantic_full_path"
        # Finalized bundles created before annotation.v2 used point-to-point
        # roles while still carrying valid full-task targets.  Preserve that
        # compatibility without weakening modern single/planned validation:
        # callers can inspect route_kind and new producers always emit the
        # semantic sequence.
        if legacy_navigation:
            return "legacy_full_task"
        if collected_runtime_path:
            return "collected_runtime_full_task"
        else:
            raise ValueError(
                f"{context} full_task waypoint roles must be start -> "
                "pre_grasp_intermediate* -> grasp -> "
                "post_grasp_intermediate* -> place"
            )
    if evaluation_mode == "navigation_only" and (roles == semantic or legacy_navigation):
        return "semantic_full_path" if roles == semantic else "legacy_navigation"
    raise ValueError(
        f"{context} navigation_only waypoint roles must be either "
        "start -> reference* -> goal or the semantic full path"
    )


def execution_settings(raw: dict[str, Any]) -> dict[str, Any]:
    """Return the single execution policy shared by single, batch and legacy.

    New runtime files keep these switches under ``execution``.  The older
    eval-options/simulator/env locations are read only as migration fallbacks
    so existing finalized trajectory YAMLs remain runnable.
    """
    execution = raw.get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("runtime.execution must be a mapping")
    options = raw.get("eval_options", {})
    if not isinstance(options, dict):
        options = {}
    simulator = raw.get("simulator", {})
    if not isinstance(simulator, dict):
        simulator = {}
    loop = raw.get("loop", {})
    if not isinstance(loop, dict):
        loop = {}
    loop_env = loop.get("env", {})
    if not isinstance(loop_env, dict):
        loop_env = {}

    def first(name: str, *fallbacks: Any) -> Any:
        if name in execution:
            return execution[name]
        for value in fallbacks:
            if value is not None:
                return value
        return None

    use_ego = first(
        "use_ego",
        options.get("use_ego"),
        simulator.get("use_ego"),
        loop_env.get("BENCHMARK_EVAL_USE_EGO"),
        True,
    )
    transport = first(
        "transport_to_waypoint",
        options.get("transport_to_waypoint"),
        loop_env.get("BENCHMARK_EVAL_TRANSPORT_TO_WAYPOINT"),
        False,
    )
    kinematic = first(
        "kinematic_teleport",
        options.get("kinematic_teleport"),
        loop_env.get("BENCHMARK_EVAL_KINEMATIC_TELEPORT"),
        False,
    )
    horizon = first("horizon_points", loop_env.get("STARVLA_HORIZON_POINTS"), 0)
    try:
        horizon_points = int(horizon)
    except (TypeError, ValueError) as exc:
        raise ValueError("execution.horizon_points must be an integer >= 0") from exc
    if horizon_points < 0:
        raise ValueError("execution.horizon_points must be >= 0")
    kinematic_teleport = as_bool(kinematic, False)
    transport_to_waypoint = as_bool(transport, False) and not kinematic_teleport
    return {
        "use_ego": (
            as_bool(use_ego, True)
            and not transport_to_waypoint
            and not kinematic_teleport
        ),
        "transport_to_waypoint": transport_to_waypoint,
        "kinematic_teleport": kinematic_teleport,
        "horizon_points": horizon_points,
    }


def collision_guard_settings(raw: dict[str, Any]) -> dict[str, Any]:
    """Read optional direct-PD map guard settings without changing old configs."""
    execution = raw.get("execution", {})
    if not isinstance(execution, dict):
        execution = {}
    raw_guard = raw.get("collision_guard", execution.get("collision_guard", {}))
    if raw_guard is None:
        raw_guard = {}
    if not isinstance(raw_guard, dict):
        raise ValueError("runtime.collision_guard must be a mapping")
    collision_guard = {
        "enabled": as_bool(raw_guard.get("enabled", False), False),
        "map_topic": str(
            raw_guard.get(
                "map_topic", "/drone_0_ego_planner_node/grid_map/occupancy_inflate"
            )
        ),
        "map_timeout_s": float(raw_guard.get("map_timeout_s", 5.0)),
        "sample_step_m": float(raw_guard.get("sample_step_m", 0.05)),
        "clearance_m": float(raw_guard.get("clearance_m", 0.05)),
        "stop_margin_m": float(raw_guard.get("stop_margin_m", 0.15)),
        "vertical_window_m": float(raw_guard.get("vertical_window_m", 4.0)),
    }
    for name in (
        "map_timeout_s",
        "sample_step_m",
        "clearance_m",
        "stop_margin_m",
        "vertical_window_m",
    ):
        invalid = collision_guard[name] < 0.0 if name in {"clearance_m", "stop_margin_m"} else collision_guard[name] <= 0.0
        if not math.isfinite(collision_guard[name]) or invalid:
            raise ValueError(f"execution.collision_guard.{name} must be finite and valid")
    return collision_guard


def motion_guard_settings(raw: dict[str, Any]) -> dict[str, Any]:
    raw_guard = raw.get("motion_guard", {})
    if raw_guard is None:
        raw_guard = {}
    if not isinstance(raw_guard, dict):
        raise ValueError("runtime.motion_guard must be a mapping")
    settings = {
        "enabled": as_bool(raw_guard.get("enabled", False), False),
        "observation_preemption_enabled": as_bool(
            raw_guard.get("observation_preemption_enabled", False), False
        ),
        "forward_cone_deg": float(raw_guard.get("forward_cone_deg", 80.0)),
        "turn_threshold_deg": float(raw_guard.get("turn_threshold_deg", 35.0)),
        "turn_max_translation_m": float(raw_guard.get("turn_max_translation_m", 0.25)),
        "max_horizontal_step_m": float(raw_guard.get("max_horizontal_step_m", 2.00)),
        "max_vertical_step_m": float(raw_guard.get("max_vertical_step_m", 0.35)),
        "max_roll_pitch_deg": float(raw_guard.get("max_roll_pitch_deg", 12.0)),
        "observation_interval_s": float(raw_guard.get("observation_interval_s", 0.5)),
        "observation_hold_s": float(raw_guard.get("observation_hold_s", 0.2)),
    }
    positive = set(settings) - {
        "enabled",
        "observation_preemption_enabled",
        "observation_hold_s",
    }
    for name in positive:
        if not math.isfinite(settings[name]) or settings[name] <= 0.0:
            raise ValueError(f"runtime.motion_guard.{name} must be finite and > 0")
    if not math.isfinite(settings["observation_hold_s"]) or settings["observation_hold_s"] < 0.0:
        raise ValueError("runtime.motion_guard.observation_hold_s must be finite and >= 0")
    if settings["forward_cone_deg"] > 180.0:
        raise ValueError("runtime.motion_guard.forward_cone_deg must be <= 180")
    return settings


def as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def load_trajectory_spec(path: Path) -> dict[str, Any]:
    spec = load_json(path)
    forbidden = {
        "bundle_id",
        "scene",
        "scene_name",
        "scene_variant",
        "difficulty",
        "trajectory_type",
        "usda",
        "ply",
    } & set(spec)
    if forbidden:
        raise ValueError(
            f"trajectory spec contains fields owned by bundle/index/catalog: "
            f"{', '.join(sorted(forbidden))}: {path}"
        )
    schema = str(spec.get("schema_version", ""))
    if not schema.startswith("benchmark.trajectory.") or ".planned." in schema:
        raise ValueError(f"unsupported finalized trajectory schema {schema!r}: {path}")
    if not isinstance(spec.get("waypoints"), list) or not spec["waypoints"]:
        raise ValueError(f"trajectory waypoints must be a non-empty list: {path}")
    if not isinstance(spec.get("instruction"), str) or not spec["instruction"].strip():
        raise ValueError(f"trajectory instruction must be non-empty: {path}")
    evaluation_mode = spec.get("evaluation_mode", "full_task")
    if evaluation_mode not in {"full_task", "navigation_only"}:
        raise ValueError(f"unsupported evaluation_mode {evaluation_mode!r}: {path}")
    spec["evaluation_mode"] = evaluation_mode
    ground_truth = spec.get("ground_truth")
    if not isinstance(ground_truth, dict) or set(ground_truth) != {
        "start_position",
        "goal_position",
    }:
        raise ValueError(
            f"ground_truth fields must be exactly start_position/goal_position: {path}"
        )
    start_position = _vector3(ground_truth["start_position"], "ground_truth.start_position")
    goal_position = _vector3(ground_truth["goal_position"], "ground_truth.goal_position")
    reference_path = spec.get("reference_path")
    if not isinstance(reference_path, list) or len(reference_path) < 2:
        raise ValueError(f"reference_path must contain at least two positions: {path}")
    normalized_reference = [
        _vector3(item, f"reference_path[{index}]")
        for index, item in enumerate(reference_path)
    ]
    if normalized_reference[0] != start_position or normalized_reference[-1] != goal_position:
        raise ValueError(
            f"reference_path endpoints must equal ground_truth start/goal: {path}"
        )
    targets = spec.get("targets", {})
    if not isinstance(targets, dict):
        raise ValueError(f"trajectory targets must be a mapping: {path}")
    for index, waypoint in enumerate(spec["waypoints"]):
        if not isinstance(waypoint, dict):
            raise ValueError(f"waypoints[{index}] must be a mapping: {path}")
        _position(waypoint, f"waypoints[{index}]")
        _yaw_rad(waypoint)
    validate_waypoint_roles(spec["waypoints"], evaluation_mode, context=str(path))
    if evaluation_mode == "full_task":
        for field in ("grasp_name", "place_name", "delete_name"):
            if not isinstance(targets.get(field), str) or not targets[field].strip():
                raise ValueError(f"full_task trajectory requires non-empty targets.{field}: {path}")
        for field in ("grasp_object_position", "place_target_position"):
            _vector3(targets.get(field), f"targets.{field}")
    return spec


def _vector3(value: Any, field: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{field} must contain exactly x, y, z")
    result = [float(value[0]), float(value[1]), float(value[2])]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{field} coordinates must be finite")
    return result


def _position(waypoint: Any, field: str) -> list[float]:
    if not isinstance(waypoint, dict):
        raise ValueError(f"{field} must be a mapping")
    return _vector3(waypoint.get("position"), f"{field}.position")


def _yaw_rad(waypoint: dict[str, Any]) -> float:
    if waypoint.get("yaw_rad") is not None:
        result = float(waypoint["yaw_rad"])
    elif waypoint.get("yaw_deg") is not None:
        result = math.radians(float(waypoint["yaw_deg"]))
    else:
        raise ValueError("waypoint must contain yaw_rad or yaw_deg")
    if not math.isfinite(result):
        raise ValueError("waypoint yaw must be finite")
    return result


def _target_position(targets: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in targets:
            return copy.deepcopy(targets[name])
    return None


def _qwenfast_recorded_turn_yaw(spec_path: Path, waypoint_index: int) -> float:
    """Read the yaw of the final recorded RGB/odom frame in a turn segment."""
    data_path = spec_path.parent / "1" / f"1-{waypoint_index}" / "data.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"QwenFast turn segment has no recorded data: {data_path}")
    with data_path.open("r", encoding="utf-8", newline="") as stream:
        last_row = None
        for row in csv.DictReader(stream):
            last_row = row
    if last_row is None:
        raise ValueError(f"QwenFast turn segment has no frames: {data_path}")
    x, y, z, w = (float(last_row[key]) for key in ("qx", "qy", "qz", "qw"))
    if not all(math.isfinite(value) for value in (x, y, z, w)):
        raise ValueError(f"QwenFast turn segment has invalid final quaternion: {data_path}")
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-9:
        raise ValueError(f"QwenFast turn segment has zero final quaternion: {data_path}")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def split_trajectory_spec(spec: dict[str, Any], spec_path: Path, segment: str) -> dict[str, Any]:
    """Build an independent collected-route segment with original waypoint indices."""
    if segment == "full":
        return spec
    if segment not in {"grasp", "place"} or spec.get("evaluation_mode") != "full_task":
        raise ValueError(f"{segment!r} requires a collected full_task trajectory")
    waypoints = spec["waypoints"]
    if not (len(waypoints) >= 5 and waypoints[0]["role"] == "start"
            and all(w["role"] in {"turn", "move"} for w in waypoints[1:])):
        raise ValueError(f"split evaluation requires collected turn/move waypoints: {spec_path}")
    grasp_position = _vector3(spec["targets"]["grasp_object_position"], "targets.grasp_object_position")
    move_indices = [i for i, waypoint in enumerate(waypoints) if waypoint["role"] == "move"]
    if len(move_indices) < 2:
        raise ValueError(f"split evaluation needs grasp and place move waypoints: {spec_path}")
    grasp_index = min(
        move_indices,
        key=lambda i: sum((float(waypoints[i]["position"][axis]) - grasp_position[axis]) ** 2 for axis in range(3)),
    )
    if grasp_index == move_indices[-1] or grasp_index + 1 >= len(waypoints):
        raise ValueError(f"cannot locate post-grasp waypoint: {spec_path}")
    if segment == "grasp":
        selected = [dict(waypoint, source_index=i) for i, waypoint in enumerate(waypoints[:grasp_index + 1])]
    else:
        first_after = waypoints[grasp_index + 1]
        start = {
            "role": "start", "position": list(first_after["position"]),
            "yaw_rad": _qwenfast_recorded_turn_yaw(spec_path, grasp_index),
            "source_index": grasp_index,
        }
        selected = [start] + [dict(waypoint, source_index=i) for i, waypoint in enumerate(waypoints)
                              if i >= grasp_index + 1]
    result = copy.deepcopy(spec)
    result["evaluation_mode"] = f"{segment}_segment"
    result["waypoints"] = selected
    result["ground_truth"] = {
        "start_position": list(selected[0]["position"]),
        "goal_position": list(selected[-1]["position"]),
    }
    result["reference_path"] = [list(selected[0]["position"])] + [
        list(waypoint["position"]) for waypoint in selected[1:] if waypoint["role"] == "move"
    ]
    return result


def build_effective_eval_config(
    runtime: EvalRuntime,
    trajectory: EvalTrajectory,
    spec: dict[str, Any],
    results_dir: Path,
) -> dict[str, Any]:
    trajectory_id = trajectory.record.trajectory_id
    source_spec_path = getattr(trajectory, "spec_path", None)
    if str(spec.get("trajectory_id", "")) != trajectory_id:
        raise ValueError(
            f"trajectory_id mismatch: index={trajectory_id!r}, spec={spec.get('trajectory_id')!r}"
        )
    segment = str(runtime.raw.get("evaluation_segment", "full"))
    manipulation_mode = runtime.raw.get("manipulation_mode", "none")
    validate_manipulation_segment(manipulation_mode, segment)
    validate_manipulation_segment(manipulation_mode, str(spec["evaluation_mode"]))
    if segment != "full":
        if source_spec_path is None:
            raise ValueError("split evaluation requires a trajectory spec path")
        spec = split_trajectory_spec(spec, Path(source_spec_path), segment)
    waypoints = copy.deepcopy(spec["waypoints"])
    route_kind = validate_waypoint_roles(
        waypoints, str(spec["evaluation_mode"]), context=f"trajectory {trajectory_id}"
    )
    if str(dict(runtime.raw.get("server", {})).get("protocol", "")).strip().lower() == "qwenfast":
        if route_kind == "collected_runtime_full_task" and source_spec_path is not None:
            for index, waypoint in enumerate(waypoints):
                if waypoint.get("role") == "turn":
                    waypoint["turn_end_yaw_rad"] = _qwenfast_recorded_turn_yaw(
                        Path(source_spec_path), int(waypoint.get("source_index", index))
                    )
    start = next(
        (item for item in waypoints if isinstance(item, dict) and item.get("role") == "start"),
        waypoints[0],
    )
    goal = next(
        (item for item in reversed(waypoints) if isinstance(item, dict) and item.get("role") == "goal"),
        waypoints[-1],
    )
    ground_truth = spec.get("ground_truth", {})
    if not isinstance(ground_truth, dict):
        raise ValueError("trajectory ground_truth must be a mapping")
    start_position = (
        _vector3(ground_truth["start_position"], "ground_truth.start_position")
        if "start_position" in ground_truth
        else _position(start, "start waypoint")
    )
    goal_position = (
        _vector3(ground_truth["goal_position"], "ground_truth.goal_position")
        if "goal_position" in ground_truth
        else _position(goal, "goal waypoint")
    )
    if "reference_path" in spec:
        raw_reference_path = spec["reference_path"]
        if not isinstance(raw_reference_path, list) or not raw_reference_path:
            raise ValueError("trajectory reference_path must be a non-empty list")
        reference_path = [
            _vector3(item, f"reference_path[{index}]")
            for index, item in enumerate(raw_reference_path)
        ]
    else:
        reference_path = [_position(item, "waypoint") for item in waypoints]
    start_yaw = _yaw_rad(start)
    targets = spec.get("targets", {})
    if not isinstance(targets, dict):
        raise ValueError("trajectory targets must be a mapping")

    raw = copy.deepcopy(runtime.raw)
    apply_manipulation_mode(raw)
    metrics = copy.deepcopy(raw.get("metrics", {}))
    if not isinstance(metrics, dict):
        raise ValueError("runtime.metrics must be a mapping")
    metrics["start_position"] = start_position
    metrics["goal_position"] = goal_position
    metrics["reference_path"] = reference_path
    evaluation_mode = str(spec["evaluation_mode"])
    if evaluation_mode == "navigation_only":
        requested = [str(name).lower() for name in metrics.get("names", [])]
        metrics["names"] = [
            name for name in ("ne", "osr", "spl", "ndtw") if name in requested
        ]
    interaction = metrics.setdefault("interaction_readiness", {})
    if not isinstance(interaction, dict):
        raise ValueError("runtime.metrics.interaction_readiness must be a mapping")
    grasp_position = _target_position(
        targets, "grasp_object_position", "grasp_position", "pick_position"
    )
    place_position = _target_position(
        targets, "place_target_position", "place_position"
    )
    interaction["pick_position"] = grasp_position
    interaction["place_position"] = place_position

    trajectory_dir = results_dir.resolve()
    common_env = copy.deepcopy(raw.get("env", {}))
    if not isinstance(common_env, dict):
        raise ValueError("runtime.env must be a mapping")
    common_env.update(
        {
            "BENCHMARK_BUNDLE_ID": trajectory.bundle.manifest.bundle_id,
            "BENCHMARK_SCENE_NAME": trajectory.bundle.manifest.scene.name,
            "BENCHMARK_SCENE_VARIANT": trajectory.bundle.manifest.scene.variant,
            "BENCHMARK_PLY_PATH": str(getattr(trajectory.scene, "ply")),
            "SCENE_USDA_OVERRIDE": str(getattr(trajectory.scene, "usda")),
            "EGO_EXPLORE_PARA_PATH": str(trajectory_dir / "ego_explore_para.yaml"),
            "BENCHMARK_PROJECT_ROOT": str(runtime.scene_catalog_root.parent.parent),
            "BENCHMARK_STACK_PYTHON": str(runtime.python),
        }
    )
    resolved_rotation = resolve_scene_gauss_rotate(
        trajectory.bundle.manifest.scene.name,
        common_env.get("SCENE_GAUSS_ROTATE"),
    )
    if resolved_rotation is not None:
        common_env["SCENE_GAUSS_ROTATE"] = resolved_rotation
    # ROS1 master, bridge, EGO, and pose-init all run on this host.  Without
    # an explicit local advertised address, roslaunch may register a
    # hostname/unreachable interface; rostopic can then show a subscriber
    # while a real TCPROS publisher never completes its handshake.
    common_env.setdefault("ROS_MASTER_URI", "http://127.0.0.1:11311")
    common_env.setdefault("ROS_IP", "127.0.0.1")
    project_root = runtime.scene_catalog_root.parent.parent
    eval_root = project_root / "benchmark_eval"
    python_paths = [
        eval_root / "src",
        project_root / "src",
        project_root / "src",
        project_root / "backend" / "EGO-Planner-v3" / "devel" / "lib" / "python3" / "dist-packages",
        Path("/opt/ros/noetic/lib/python3/dist-packages"),
    ]
    common_env["PYTHONPATH"] = ":".join(str(path) for path in python_paths)
    common_env["ROS_PACKAGE_PATH"] = ":".join(
        [str(project_root / "backend" / "EGO-Planner-v3" / "src"), "/opt/ros/noetic/share"]
    )
    scene_runtime = trajectory_dir.parent.parent / "scene_runtime" / trajectory.bundle.manifest.scene.variant
    ready_file = scene_runtime / "simulator.ready.json"
    goal_event_file = scene_runtime / "x500_goal_event.json"
    model_state_file = scene_runtime / "x500_model_state.json"
    common_env["VISUALFM_GOAL_EVENT_FILE"] = str(goal_event_file)
    common_env["VISUALFM_MODEL_STATE_FILE"] = str(model_state_file)
    scene_object_command_file = scene_runtime / "scene_object_command.json"
    scene_object_state_file = scene_runtime / "scene_object_command_state.json"
    common_env["STARVLA_SCENE_OBJECT_COMMAND_FILE"] = str(scene_object_command_file)
    common_env["STARVLA_SCENE_OBJECT_COMMAND_STATE_FILE"] = str(scene_object_state_file)
    common_env["VISUALFM_SCENE_OBJECT_COMMAND_FILE"] = str(scene_object_command_file)
    common_env["VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE"] = str(scene_object_state_file)
    # Evaluation must reproduce benchmark_collect's per-trajectory visual
    # isolation: only the object named by delete_name is visible when the
    # policy starts.  The runner sends the isolate command before pose init.
    common_env["BENCHMARK_EVAL_SCENE_OBJECT_ROOTS"] = json.dumps(
        list(getattr(trajectory.scene, "object_roots", ())),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    # The simulator launcher forwards this to Kit so the physical model is
    # authored at the trajectory start before timeline.play().
    common_env["BENCHMARK_EVAL_INITIAL_POSE"] = ",".join(
        map(str, [*start_position, start_yaw])
    )
    eval_python = str(runtime.python)
    simulator_cfg = copy.deepcopy(raw.get("simulator", {}))
    if not isinstance(simulator_cfg, dict):
        raise ValueError("runtime.simulator must be a mapping")
    execution = execution_settings(raw)
    # ``use_ego`` is an execution policy, not a simulator launch setting.
    # Remove the legacy copy from the rendered config after reading it as a
    # migration fallback.
    simulator_cfg.pop("use_ego", None)
    simulator_cfg.setdefault("enabled", bool(simulator_cfg.get("launch_isaacsim", True)))
    simulator_cfg.setdefault("command", [eval_python, "-m", "benchmark_eval.runtime.simulator_launcher"])
    simulator_cfg["workdir"] = str(eval_root)
    simulator_cfg.setdefault("ready_command", ["test", "-f", str(ready_file)])
    simulator_cfg.setdefault("env", {})
    simulator_cfg["env"].update(
        {
            "BENCHMARK_EVAL_STACK_ROOT": str(scene_runtime),
            "BENCHMARK_SIM_READY_FILE": str(ready_file),
        }
    )
    planner_cfg = copy.deepcopy(raw.get("planner", {}))
    if not isinstance(planner_cfg, dict):
        raise ValueError("runtime.planner must be a mapping")
    planner_runtime = trajectory_dir / "runtime" / "planner"
    planner_ready = planner_runtime / "planner.ready.json"
    planner_cfg.setdefault("enabled", True)
    planner_cfg.setdefault("command", [eval_python, "-m", "benchmark_eval.runtime.planner_launcher"])
    planner_cfg["workdir"] = str(eval_root)
    planner_cfg.setdefault("ready_command", ["test", "-f", str(planner_ready)])
    planner_cfg.setdefault("ready_timeout_s", 120)
    planner_cfg.setdefault("env", {})
    # X500 needs actual task-front odometry for navigation decisions. Its
    # follower still consumes the separate ideal EGO simulation reference;
    # the model publisher converts physical base -X to task front once.
    use_ego = bool(execution["use_ego"])
    physical_manipulation = raw["manipulation_mode"] != "none"
    actual_odom = physical_manipulation or not use_ego
    odom_topic = "/drone_0_x500/odom" if actual_odom else "/drone_0_visual_slam/odom"
    # run_in_sim.xml prefixes the planner argument with
    # ``/drone_$(arg drone_id)_``.  Passing an absolute topic here creates
    # the invalid /drone_0_/drone_0_visual_slam/odom name and blocks
    # EGOReplanFSM::init before it subscribes to local_goal.
    ego_planner_odom_topic = "x500/odom" if actual_odom else "visual_slam/odom"
    ego_branch = int(actual_odom)
    collision_guard = collision_guard_settings(raw)
    collision_guard_enabled = (
        bool(collision_guard["enabled"])
        and not use_ego
        and not bool(execution["transport_to_waypoint"])
        and not bool(execution["kinematic_teleport"])
    )
    motion_guard = motion_guard_settings(raw)
    motion_guard_enabled = (
        bool(motion_guard["enabled"])
        and not use_ego
        and not bool(execution["transport_to_waypoint"])
        and not bool(execution["kinematic_teleport"])
    )
    planner_cfg["env"].update(
        {
            "BENCHMARK_PLANNER_RUNTIME_ROOT": str(planner_runtime),
            "BENCHMARK_PLANNER_READY_FILE": str(planner_ready),
            "BENCHMARK_EVAL_INITIAL_POSE": ",".join(map(str, [*start_position, start_yaw])),
            # The simulator publishes the X500 model odometry through
            # the bridge.  Explicitly select the same branch/topics in the
            # EGO child process and in planner_launcher readiness; otherwise
            # ego.sh falls back to visual_slam/odom while readiness waits on
            # x500/odom (or vice versa).
            "BENCHMARK_EGO_SCRIPT": str(project_root / "backend" / "ego.sh"),
            "X500_EGO_BRANCH": ego_branch,
            "EGO_PLANNER_ODOM_TOPIC": ego_planner_odom_topic,
            "EGO_GRID_MAP_ODOM_TOPIC": odom_topic,
            "EGO_SIM_ODOM_TOPIC": "visual_slam/odom",
            "STARVLA_ODOM_TOPIC": odom_topic,
            # Direct-PD commands target the X500 articulation root.
            # Publish the matching state_* fields instead of the offset
            # force-body fields used by the legacy data-collection odometry.
            "X500_MODEL_ODOM_USE_STATE_BODY": int(actual_odom),
            # The batch runner materializes this trajectory-specific file
            # after creating the result directory.  Keeping the path in both
            # environments makes dry-run commands auditable without writing
            # anything to disk.
            "EGO_EXPLORE_PARA_PATH": str(trajectory_dir / "ego_explore_para.yaml"),
            # Direct-PD map-only starts GridMap plus the X500 odometry
            # bridge, without constructing EGO's planner/controller FSM.
            "EGO_MAP_ONLY": int(collision_guard_enabled),
        }
    )
    if collision_guard_enabled:
        # This wider vertical slice is only for direct-PD's map-only safety
        # guard.  Keep the established EGO planner configuration untouched.
        planner_cfg["env"]["EGO_VISUAL_INFLAT_MAP_WINDOW_Z"] = float(
            collision_guard["vertical_window_m"]
        )
    pose_cfg = copy.deepcopy(raw.get("pose_init", {}))
    if not isinstance(pose_cfg, dict):
        raise ValueError("runtime.pose_init must be a mapping")
    pose_cfg.setdefault("command", [eval_python, "-m", "benchmark_eval.runtime.pose_init"])
    pose_cfg["workdir"] = str(eval_root)
    pose_cfg["pose"] = [*start_position, start_yaw]
    pose_env = pose_cfg.setdefault("env", {})
    if not isinstance(pose_env, dict):
        raise ValueError("runtime.pose_init.env must be a mapping")
    pose_connection_timeout_s = max(
        float(pose_cfg.get("goal_connection_timeout_s", 30.0)), 0.0
    )
    pose_odom_timeout_s = max(
        float(pose_cfg.get("odom_timeout_s", pose_cfg.get("timeout_s", 30.0))), 0.0
    )
    pose_model_state_timeout_s = max(
        float(pose_cfg.get("model_state_timeout_s", pose_odom_timeout_s)), 0.0
    )
    pose_stable_hold_s = max(float(pose_cfg.get("stable_hold_s", 0.5)), 0.0)
    # run_step's subprocess timeout is a total budget.  The previous config
    # used the same 30s value for the outer process and its first internal
    # wait, so a connection arriving at the deadline was killed before odom
    # confirmation could even begin.
    pose_cfg["timeout_s"] = max(
        float(pose_cfg.get("timeout_s", 0.0) or 0.0),
        pose_connection_timeout_s
        + pose_odom_timeout_s
        + pose_model_state_timeout_s
        + pose_stable_hold_s
        + 1.0,
    )
    pose_env.update(
        {
            "BENCHMARK_EVAL_POSE_INIT_ODOM_TOPIC": str(
                odom_topic
            ),
            "BENCHMARK_EVAL_POSE_INIT_POSITION_TOLERANCE_M": float(
                pose_cfg.get("position_tolerance_m", 0.08)
            ),
            "BENCHMARK_EVAL_POSE_INIT_YAW_TOLERANCE_RAD": float(
                pose_cfg.get("yaw_tolerance_rad", math.radians(5.0))
            ),
            "BENCHMARK_EVAL_POSE_INIT_STABLE_HOLD_S": float(
                pose_stable_hold_s
            ),
            "STARVLA_HOME_CONNECTION_TIMEOUT_S": float(
                pose_connection_timeout_s
            ),
            "BENCHMARK_EVAL_POSE_INIT_TIMEOUT_S": float(
                pose_odom_timeout_s
            ),
            "BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_FILE": str(model_state_file),
            "BENCHMARK_EVAL_POSE_INIT_LINEAR_VELOCITY_TOLERANCE_MPS": float(
                pose_cfg.get("linear_velocity_tolerance_mps", 0.05)
            ),
            "BENCHMARK_EVAL_POSE_INIT_ANGULAR_VELOCITY_TOLERANCE_RPS": float(
                pose_cfg.get("angular_velocity_tolerance_rps", 0.05)
            ),
            "BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_TIMEOUT_S": float(
                pose_model_state_timeout_s
            ),
            "BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_POLL_S": float(
                pose_cfg.get("model_state_poll_s", 0.05)
            ),
            "STARVLA_HOME_TELEPORT": int(bool(pose_cfg.get("teleport", True))),
            "STARVLA_HOME_TELEPORT_HOLD_SEC": float(
                pose_cfg.get("teleport_hold_sec", 1.0)
            ),
        }
    )
    client_cfg = copy.deepcopy(raw.get("client", {}))
    if not isinstance(client_cfg, dict):
        raise ValueError("runtime.client must be a mapping")
    loop_cfg = copy.deepcopy(raw.get("loop", {}))
    if not isinstance(loop_cfg, dict):
        raise ValueError("runtime.loop must be a mapping")
    policy_protocol = str(dict(raw.get("server", {})).get("protocol", "starvla")).strip().lower()
    client_module = (
        "benchmark_eval.client.qwenfast_policy_client"
        if policy_protocol == "qwenfast"
        else "benchmark_eval.client.automated_policy_client"
    )
    loop_cfg.setdefault("command", [eval_python, "-m", client_module])
    loop_cfg["workdir"] = str(eval_root)
    loop_cfg.setdefault("timeout_s", client_cfg.get("timeout_s", 960))
    loop_env = loop_cfg.setdefault("env", {})
    if policy_protocol not in {"starvla", "openpi", "qwenfast"}:
        raise ValueError("runtime.server.protocol must be starvla, openpi or qwenfast")
    loop_env.update(
        {
            "STARVLA_INSTRUCTION": spec["instruction"],
            "BENCHMARK_EVAL_TRAJECTORY_ID": trajectory_id,
            "BENCHMARK_EVAL_DIFFICULTY": trajectory.record.difficulty,
            "BENCHMARK_EVAL_CATEGORY": trajectory.record.trajectory_type,
            "BENCHMARK_EVAL_EVALUATION_MODE": evaluation_mode,
            "STARVLA_SERVER_URI": str(dict(raw.get("server", {})).get("websocket_uri", "")),
            "BENCHMARK_POLICY_PROTOCOL": policy_protocol,
            "STARVLA_TARGET_NAME": str(targets.get("grasp_name", "")),
            "STARVLA_GRASP_TARGET_NAME": str(targets.get("grasp_name", "")),
            "STARVLA_PLACE_TARGET_NAME": str(targets.get("place_name", "")),
            "STARVLA_GRASP_SCENE_OBJECT_NAME": scene_object_name_for_eval(
                str(targets.get("grasp_scene_object_name") or targets.get("delete_name", "")),
                trajectory.bundle.root.name,
            ),
            "BENCHMARK_EVAL_RESULT_PATH": str(trajectory_dir / "policy_result.json"),
            "BENCHMARK_EVAL_RUN_ID": trajectory_dir.parent.parent.name,
            "BENCHMARK_EVAL_START_POSITION": ",".join(map(str, start_position)),
            "BENCHMARK_EVAL_GOAL_POSITION": ",".join(map(str, goal_position)),
            "BENCHMARK_EVAL_ROUTE_KIND": route_kind,
            "BENCHMARK_EVAL_WAYPOINTS_JSON": json.dumps(
                waypoints, ensure_ascii=False, separators=(",", ":")
            ),
            "BENCHMARK_EVAL_TRAJECTORY_SPEC_PATH": (
                str(Path(source_spec_path).resolve()) if source_spec_path is not None else ""
            ),
            "STARVLA_ODOM_TOPIC": odom_topic,
            "BENCHMARK_DIRECT_PD_COLLISION_GUARD": int(collision_guard_enabled),
            "BENCHMARK_EGO_MAP_TOPIC": str(collision_guard["map_topic"]),
            "BENCHMARK_EGO_MAP_TIMEOUT_S": float(collision_guard["map_timeout_s"]),
            "BENCHMARK_EGO_MAP_SAMPLE_STEP_M": float(collision_guard["sample_step_m"]),
            "BENCHMARK_EGO_MAP_CLEARANCE_M": float(collision_guard["clearance_m"]),
            "BENCHMARK_EGO_MAP_STOP_MARGIN_M": float(collision_guard["stop_margin_m"]),
            "BENCHMARK_DIRECT_PD_MOTION_GUARD": int(motion_guard_enabled),
            "BENCHMARK_DIRECT_PD_OBSERVATION_PREEMPTION": int(
                motion_guard_enabled
                and bool(motion_guard["observation_preemption_enabled"])
            ),
            "BENCHMARK_DIRECT_PD_FORWARD_CONE_DEG": float(motion_guard["forward_cone_deg"]),
            "BENCHMARK_DIRECT_PD_TURN_THRESHOLD_DEG": float(motion_guard["turn_threshold_deg"]),
            "BENCHMARK_DIRECT_PD_TURN_MAX_TRANSLATION_M": float(
                motion_guard["turn_max_translation_m"]
            ),
            "BENCHMARK_DIRECT_PD_MAX_HORIZONTAL_STEP_M": float(
                motion_guard["max_horizontal_step_m"]
            ),
            "BENCHMARK_DIRECT_PD_MAX_VERTICAL_STEP_M": float(
                motion_guard["max_vertical_step_m"]
            ),
            "BENCHMARK_DIRECT_PD_MAX_ROLL_PITCH_DEG": float(
                motion_guard["max_roll_pitch_deg"]
            ),
            "BENCHMARK_DIRECT_PD_OBSERVATION_INTERVAL_S": float(
                motion_guard["observation_interval_s"]
            ),
            "BENCHMARK_DIRECT_PD_OBSERVATION_HOLD_S": float(
                motion_guard["observation_hold_s"]
            ),
            "BENCHMARK_EVAL_KINEMATIC_WAYPOINT_HOLD_S": float(
                client_cfg.get("kinematic_waypoint_hold_s", 0.05)
            ),
            "BENCHMARK_EVAL_ROUTE_WAYPOINT_TIMEOUT_S": float(
                client_cfg.get("waypoint_timeout_s", 0.0)
            ),
            "BENCHMARK_EVAL_ROUTE_WAYPOINT_POSITION_TOLERANCE_M": float(
                client_cfg.get(
                    "waypoint_position_tolerance_m",
                    dict(raw.get("metrics", {})).get("success_threshold_m", 0.4),
                )
            ),
            "BENCHMARK_EVAL_KINEMATIC_WAYPOINT_TIMEOUT_S": float(
                client_cfg.get("kinematic_waypoint_timeout_s", client_cfg.get("goal_timeout_s", 90.0))
            ),
        }
    )
    if evaluation_mode in {"full_task", "grasp_segment", "place_segment"}:
        loop_env.update(
            {
                "STARVLA_OPERATION": "put" if evaluation_mode == "place_segment" else "grasp",
                # Match benchmark_collect: reaching the grasp waypoint hides
                # the object.  Evaluation does not run the physical pickup or
                # move the object to the annotated place coordinate.
                "STARVLA_DELETE_ACTION": "hide",
                "STARVLA_GRASP_USE_BBOX_DEPTH": 0,
                "STARVLA_GRASP_REQUIRE_VISUAL_TARGET": 0,
                "STARVLA_DELETE_WAIT": 1,
            }
        )
    loop_env["BENCHMARK_EVAL_GOAL_YAW_RAD"] = _yaw_rad(goal)
    if evaluation_mode == "navigation_only":
        loop_env["BENCHMARK_EVAL_REQUIRE_OBJECT_RECOGNITION"] = 0
        loop_env["BENCHMARK_EVAL_ORIENTATION_MODE"] = "disabled"
    result = {
        "trajectory": {
            "trajectory_id": trajectory_id,
            "bundle_id": trajectory.bundle.manifest.bundle_id,
            "scene_name": trajectory.bundle.manifest.scene.name,
            "scene_variant": trajectory.bundle.manifest.scene.variant,
            "difficulty": trajectory.record.difficulty,
            "trajectory_type": trajectory.record.trajectory_type,
            "evaluation_mode": evaluation_mode,
            "instruction": spec["instruction"],
            "waypoints": waypoints,
            "route_kind": route_kind,
            "grasp_object_position": grasp_position,
            "place_target_position": place_position,
        },
        "eval_options": {
            "results_dir": str(trajectory_dir),
            "launch_isaacsim": bool(simulator_cfg["enabled"]),
            "launch_rviz": bool(simulator_cfg.get("launch_rviz", False)),
            # Kept in the generated snapshot for compatibility with legacy
            # consumers; the editable source is runtime.execution.
            "use_ego": bool(execution["use_ego"]),
            "transport_to_waypoint": bool(execution["transport_to_waypoint"]),
            "kinematic_teleport": bool(execution["kinematic_teleport"]),
        },
        "execution": copy.deepcopy(execution),
        "collision_guard": copy.deepcopy(collision_guard),
        "motion_guard": copy.deepcopy(motion_guard),
        "metrics": metrics,
        "vars": {"results_dir": str(trajectory_dir)},
        "server": copy.deepcopy(raw.get("server", {})),
        "client": client_cfg,
        "tunnel": copy.deepcopy(raw.get("tunnel", {})),
        "common_env": common_env,
        "simulator": simulator_cfg,
        "planner": planner_cfg,
        "pose_init": pose_cfg,
        "loop": loop_cfg,
    }
    result["metrics"]["result_files"] = [
        str(trajectory_dir / "policy_result.json"),
        str(trajectory_dir / "trajectory_trace.jsonl"),
    ]
    if raw["manipulation_mode"] != "none":
        result["manipulation"] = copy.deepcopy(raw["manipulation"])
    apply_manipulation_mode(result, raw.get("manipulation_mode", "none"))
    if result["manipulation_mode"] != "none":
        loop_env["BENCHMARK_EVAL_PLACE_POSITION"] = (
            ",".join(map(str, place_position)) if place_position is not None else ""
        )
        bind_manipulation_runtime(result, trajectory_dir)
    return result
