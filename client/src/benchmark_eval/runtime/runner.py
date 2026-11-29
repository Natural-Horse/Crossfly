from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from benchmark_common.io import write_json_atomic
from benchmark_eval.config import dump_yaml, load_rendered_config, load_yaml, render_value, stringify
from benchmark_common.ego_bounds import ego_map_bounds, ego_map_margins_from_env, write_ego_explore_yaml
from benchmark_eval.metrics import write_metrics, write_metrics_summary
from benchmark_eval.manipulation import (
    add_manipulation_arguments,
    apply_manipulation_mode,
    bind_manipulation_runtime,
    validate_manipulation_mode,
    validate_manipulation_segment,
)


def as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def normalize_execution_mode(config: dict[str, Any]) -> None:
    """Apply the one YAML-level execution mode to every runtime process."""
    # Keep the source of truth in runtime.execution.  Import lazily to avoid
    # config_builder <-> runner import cycles while retaining legacy fallback
    # support for pre-runtime YAMLs.
    from benchmark_eval.config_builder import execution_settings

    apply_manipulation_mode(config)
    settings = execution_settings(config)
    execution = config.setdefault("execution", {})
    execution.update(settings)
    options = config.setdefault("eval_options", {})
    loop_env = config.setdefault("loop", {}).setdefault("env", {})
    legacy_use_key = "BENCHMARK_EVAL_USE_EGO"
    legacy_transport_key = "BENCHMARK_EVAL_TRANSPORT_TO_WAYPOINT"
    kinematic_key = "BENCHMARK_EVAL_KINEMATIC_TELEPORT"

    options["use_ego"] = settings["use_ego"]
    options["transport_to_waypoint"] = settings["transport_to_waypoint"]
    options["kinematic_teleport"] = settings["kinematic_teleport"]
    loop_env["STARVLA_HORIZON_POINTS"] = settings["horizon_points"]

    # Remove copied legacy entries so a rendered per-run config also has one
    # visible source of truth, then export the values through common_env.
    for section in ("simulator", "pose_init", "loop"):
        step = config.setdefault(section, {})
        step.setdefault("env", {}).pop(legacy_use_key, None)
        step.setdefault("env", {}).pop(legacy_transport_key, None)
        step.setdefault("env", {}).pop(kinematic_key, None)
    common_env = config.setdefault("common_env", {})
    common_env[legacy_use_key] = int(options["use_ego"])
    common_env[legacy_transport_key] = int(options["transport_to_waypoint"])
    common_env[kinematic_key] = int(options["kinematic_teleport"])
    common_env["STARVLA_HORIZON_POINTS"] = settings["horizon_points"]


def _position_text(value: Any) -> str:
    if isinstance(value, dict):
        if "position" in value:
            return _position_text(value["position"])
        if all(key in value for key in ("x", "y", "z")):
            return ",".join(str(value[key]) for key in ("x", "y", "z"))
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return ",".join(str(value[index]) for index in range(3))
    if value in (None, ""):
        return ""
    return str(value)


def apply_task_success_env(config: dict[str, Any]) -> None:
    """Export YAML task-success settings to the automated client process."""
    metrics = config.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    task_success = metrics.get("task_success", {})
    if not isinstance(task_success, dict):
        task_success = {}
    interaction = metrics.get("interaction_readiness", {})
    if not isinstance(interaction, dict):
        interaction = {}
    trajectory = config.get("trajectory", {})
    if not isinstance(trajectory, dict):
        trajectory = {}
    env = config.setdefault("loop", {}).setdefault("env", {})
    client = config.get("client", {})
    if not isinstance(client, dict):
        client = {}
    two_segment_input = client.get("two_segment_input", {})
    if isinstance(two_segment_input, bool):
        two_segment_enabled = two_segment_input
        two_segment_history_offset = 20
    elif isinstance(two_segment_input, dict):
        two_segment_enabled = as_bool(two_segment_input.get("enabled"), False)
        two_segment_history_offset = int(
            two_segment_input.get("history_offset_frames", 20)
        )
    else:
        raise ValueError("client.two_segment_input must be a boolean or mapping")
    if two_segment_history_offset < 1:
        raise ValueError(
            "client.two_segment_input.history_offset_frames must be >= 1"
        )
    env["BENCHMARK_EVAL_TWO_SEGMENT_INPUT"] = int(two_segment_enabled)
    env["BENCHMARK_EVAL_TWO_SEGMENT_HISTORY_OFFSET"] = two_segment_history_offset
    qwenfast_image_input = client.get("qwenfast_image_input", {})
    if not isinstance(qwenfast_image_input, dict):
        raise ValueError("client.qwenfast_image_input must be a mapping")
    image_mode = str(qwenfast_image_input.get("mode", "keyframes")).strip().lower()
    if image_mode not in {"openfly", "orchestration", "server_contract", "keyframes", "step_history", "segment_start_history"}:
        raise ValueError("client.qwenfast_image_input.mode must be openfly, orchestration, server_contract, keyframes, step_history or segment_start_history")
    if image_mode == "orchestration":
        from benchmark_eval.client.rgb_frame_orchestration import parse_rgb_frame_plan

        frame_plan = parse_rgb_frame_plan(qwenfast_image_input.get("orchestration"))
        env["QWENFAST_RGB_ORCHESTRATION"] = json.dumps(frame_plan)
    history_offset_steps = int(qwenfast_image_input.get("history_offset_steps", 20))
    if history_offset_steps < 1:
        raise ValueError("client.qwenfast_image_input.history_offset_steps must be >= 1")
    step_rgb_timeout_s = float(qwenfast_image_input.get("step_rgb_timeout_s", 2.0))
    if not math.isfinite(step_rgb_timeout_s) or step_rgb_timeout_s <= 0:
        raise ValueError("client.qwenfast_image_input.step_rgb_timeout_s must be finite and > 0")
    env["QWENFAST_IMAGE_INPUT_MODE"] = image_mode
    env["QWENFAST_HISTORY_OFFSET_STEPS"] = history_offset_steps
    env["QWENFAST_STEP_RGB_TIMEOUT_S"] = step_rgb_timeout_s
    action_dedup = client.get("qwenfast_action_dedup", {})
    if not isinstance(action_dedup, dict):
        raise ValueError("client.qwenfast_action_dedup must be a mapping")
    max_abs_delta = action_dedup.get("max_abs_delta", [0.005] * 6)
    if (
        not isinstance(max_abs_delta, (list, tuple))
        or len(max_abs_delta) != 6
        or any(isinstance(value, bool) for value in max_abs_delta)
    ):
        raise ValueError("client.qwenfast_action_dedup.max_abs_delta must contain six numbers")
    try:
        max_abs_delta = [float(value) for value in max_abs_delta]
    except (TypeError, ValueError) as exc:
        raise ValueError("client.qwenfast_action_dedup.max_abs_delta must contain six numbers") from exc
    if any(not math.isfinite(value) or value < 0 for value in max_abs_delta):
        raise ValueError("client.qwenfast_action_dedup.max_abs_delta must contain six finite nonnegative values")
    env["QWENFAST_ACTION_DEDUP_ENABLED"] = int(as_bool(action_dedup.get("enabled", False)))
    env["QWENFAST_ACTION_DEDUP_MAX_ABS_DELTA"] = json.dumps(max_abs_delta)
    qwenfast_wire_protocol = str(client.get("qwenfast_wire_protocol", "qwenfast_deal_router_v1"))
    if qwenfast_wire_protocol not in {
        "qwenfast_deal_router_v1",
        "crossfly_qwenoft_router_v1",
        "crossfly_qwenfast_token_v1",
        "crossfly_qwenpi_token_v1",
        "crossfly_qwengr00t_token_v1",
    }:
        raise ValueError("client.qwenfast_wire_protocol is unsupported")
    env["QWENFAST_WIRE_PROTOCOL"] = qwenfast_wire_protocol
    path_deviation = client.get("qwenfast_path_deviation", {})
    if not isinstance(path_deviation, dict):
        raise ValueError("client.qwenfast_path_deviation must be a mapping")
    max_path_distance_m = float(path_deviation.get("max_distance_m", 8.0))
    if not math.isfinite(max_path_distance_m) or max_path_distance_m <= 0.0:
        raise ValueError("client.qwenfast_path_deviation.max_distance_m must be finite and > 0")
    env["QWENFAST_PATH_DEVIATION_ENABLED"] = int(as_bool(path_deviation.get("enabled", False)))
    env["QWENFAST_PATH_DEVIATION_MAX_DISTANCE_M"] = max_path_distance_m
    qwenfast_prompt_template = client.get("qwenfast_prompt_template")
    if qwenfast_prompt_template is not None:
        if not isinstance(qwenfast_prompt_template, str) or not qwenfast_prompt_template.strip():
            raise ValueError("client.qwenfast_prompt_template must be a nonempty string")
        env["QWENFAST_PROMPT_TEMPLATE"] = qwenfast_prompt_template
    qwenfast_include_subtask = as_bool(client.get("qwenfast_include_subtask", True))
    if not qwenfast_include_subtask and any(
        marker in (qwenfast_prompt_template or "").lower()
        for marker in ("{subtask}", "<|subtask|>", "subtask_text")
    ):
        raise ValueError("client.qwenfast_include_subtask=false conflicts with a prompt template containing subtask markers")
    env["QWENFAST_INCLUDE_SUBTASK"] = int(qwenfast_include_subtask)
    qwenfast_subtask = client.get("qwenfast_subtask", {})
    if not isinstance(qwenfast_subtask, dict):
        raise ValueError("client.qwenfast_subtask must be a mapping")
    for config_key, env_key, default in (
        ("turn_position_tolerance_m", "QWENFAST_TURN_POSITION_TOLERANCE_M", 0.0),
        ("turn_yaw_tolerance_rad", "QWENFAST_TURN_YAW_TOLERANCE_RAD", math.pi / 6.0),
        ("move_position_tolerance_m", "QWENFAST_MOVE_POSITION_TOLERANCE_M", 0.35),
    ):
        value = float(qwenfast_subtask.get(config_key, default))
        if not math.isfinite(value) or (value < 0 if config_key == "turn_position_tolerance_m" else value <= 0):
            comparison = ">= 0" if config_key == "turn_position_tolerance_m" else "> 0"
            raise ValueError(f"client.qwenfast_subtask.{config_key} must be finite and {comparison}")
        if config_key == "turn_yaw_tolerance_rad" and value > math.pi:
            raise ValueError("client.qwenfast_subtask.turn_yaw_tolerance_rad must be <= pi")
        env[env_key] = value
    stable_samples = int(qwenfast_subtask.get("stable_odom_samples", 3))
    if stable_samples < 1:
        raise ValueError("client.qwenfast_subtask.stable_odom_samples must be >= 1")
    env["QWENFAST_SUBTASK_STABLE_ODOM_SAMPLES"] = stable_samples
    env["BENCHMARK_EVAL_SUCCESS_THRESHOLD_M"] = metrics.get("success_threshold_m", 0.4)
    env["STARVLA_GOAL_POS_TOLERANCE_M"] = client.get(
        "goal_position_tolerance_m", task_success.get("distance_threshold_m", 0.5)
    )
    env["STARVLA_GOAL_YAW_TOLERANCE_RAD"] = client.get(
        "goal_yaw_tolerance_rad", task_success.get("yaw_threshold_rad", 0.7853981633974483)
    )
    env["BENCHMARK_EVAL_FINAL_YAW_TOLERANCE_RAD"] = client.get(
        "final_yaw_tolerance_rad", task_success.get("yaw_threshold_rad", 0.7853981633974483)
    )
    env["BENCHMARK_EVAL_PD_POSITION_TOLERANCE_M"] = client.get(
        "pd_position_tolerance_m", env["STARVLA_GOAL_POS_TOLERANCE_M"]
    )
    env["BENCHMARK_EVAL_PD_YAW_TOLERANCE_RAD"] = client.get(
        "pd_yaw_tolerance_rad", env["STARVLA_GOAL_YAW_TOLERANCE_RAD"]
    )
    # Keep every client-side completion tolerance in the generated loop
    # environment.  The runtime YAML is the sole editable source; the
    # automated client must not silently fall back to its legacy constants.
    env["STARVLA_GRASP_RETURN_POSITION_TOLERANCE_M"] = client.get(
        "grasp_return_position_tolerance_m", env["STARVLA_GOAL_POS_TOLERANCE_M"]
    )
    env["STARVLA_GRASP_RETURN_YAW_TOLERANCE_RAD"] = client.get(
        "grasp_return_yaw_tolerance_rad", env["STARVLA_GOAL_YAW_TOLERANCE_RAD"]
    )
    env["STARVLA_GRASP_RETURN_TIMEOUT_S"] = client.get("grasp_return_timeout_s", 120.0)
    env["STARVLA_SERVER_TIMEOUT_S"] = client.get("server_timeout_s", 20.0)
    env["STARVLA_KEYFRAME_YAW_THRESHOLD_DEG"] = client.get(
        "keyframe_yaw_threshold_deg", 35.0
    )
    waypoint_timeout_s = float(client.get("waypoint_timeout_s", 0.0))
    if not math.isfinite(waypoint_timeout_s) or waypoint_timeout_s < 0.0:
        raise ValueError("client.waypoint_timeout_s must be finite and >= 0")
    goal_timeout_s = float(client.get("goal_timeout_s", 90.0))
    if not math.isfinite(goal_timeout_s) or goal_timeout_s < 0.0:
        raise ValueError("client.goal_timeout_s must be finite and >= 0")
    env["BENCHMARK_EVAL_ROUTE_WAYPOINT_TIMEOUT_S"] = waypoint_timeout_s
    env["BENCHMARK_EVAL_ROUTE_WAYPOINT_POSITION_TOLERANCE_M"] = float(
        client.get(
            "waypoint_position_tolerance_m",
            metrics.get("success_threshold_m", 0.4),
        )
    )
    env["STARVLA_GOAL_TIMEOUT_S"] = goal_timeout_s
    env["BENCHMARK_EVAL_PD_GOAL_TIMEOUT_S"] = goal_timeout_s
    env["BENCHMARK_EVAL_KINEMATIC_WAYPOINT_TIMEOUT_S"] = goal_timeout_s
    env["STARVLA_GOAL_WAIT_POLL_S"] = client.get("goal_wait_poll_s", 0.10)
    env["STARVLA_DIRECT_PD_YAW_SMOOTHING"] = int(
        as_bool(client.get("direct_pd_yaw_smoothing", True), True)
    )
    env["STARVLA_DIRECT_PD_YAW_MAX_STEP_RAD"] = client.get(
        "direct_pd_yaw_max_step_rad", 0.35
    )
    env["STARVLA_DIRECT_PD_YAW_EMA_ALPHA"] = client.get(
        "direct_pd_yaw_ema_alpha", 0.65
    )
    env["STARVLA_DIRECT_PD_WAYPOINT_MIN_INTERVAL_S"] = client.get(
        "direct_pd_waypoint_min_interval_s", 0.05
    )
    env["BENCHMARK_EVAL_TIMEOUT_S"] = client.get("timeout_s", 960.0)
    if trajectory.get("evaluation_mode") != "navigation_only":
        env["BENCHMARK_EVAL_REQUIRE_OBJECT_RECOGNITION"] = int(
            as_bool(client.get("require_object_recognition"), True)
        )
        env["BENCHMARK_EVAL_ORIENTATION_MODE"] = str(
            client.get("orientation_mode", "face_place_position")
        )
    env["BENCHMARK_EVAL_GRASP_POSITION"] = _position_text(trajectory.get("grasp_object_position"))
    env["BENCHMARK_EVAL_PLACE_POSITION"] = _position_text(trajectory.get("place_target_position"))
    env["BENCHMARK_EVAL_INTERACTION_DISTANCE_THRESHOLD_M"] = interaction.get(
        "xy_threshold_m",
        interaction.get(
            "distance_threshold_m",
            task_success.get("xy_threshold_m", task_success.get("distance_threshold_m", 0.5)),
        ),
    )
    env["BENCHMARK_EVAL_INTERACTION_YAW_THRESHOLD_RAD"] = interaction.get(
        "yaw_threshold_rad", task_success.get("yaw_threshold_rad", 0.7853981633974483)
    )
    env["BENCHMARK_EVAL_INTERACTION_USE_3D_DISTANCE"] = int(
        as_bool(
            interaction.get(
                "use_3d_distance", task_success.get("use_3d_distance", True)
            ),
            True,
        )
    )
    z_min = interaction.get("z_offset_min_m")
    z_max = interaction.get("z_offset_max_m")
    if (z_min is None) != (z_max is None):
        raise ValueError(
            "metrics.interaction_readiness z_offset_min_m and z_offset_max_m must be set together"
        )
    if z_min is not None:
        z_min, z_max = float(z_min), float(z_max)
        if not math.isfinite(z_min) or not math.isfinite(z_max) or z_min > z_max:
            raise ValueError("metrics.interaction_readiness z offset interval must be finite with min <= max")
    env["BENCHMARK_EVAL_INTERACTION_Z_OFFSET_MIN_M"] = "" if z_min is None else z_min
    env["BENCHMARK_EVAL_INTERACTION_Z_OFFSET_MAX_M"] = "" if z_max is None else z_max


def _match_filter(value: str, allowed: Any) -> bool:
    if allowed in (None, "", []):
        return True
    if isinstance(allowed, str):
        allowed_values = [allowed]
    else:
        allowed_values = [str(item) for item in allowed]
    return value in allowed_values


def discover_eval_yamls(input_roots: list[str]) -> list[Path]:
    paths: list[Path] = []
    for raw_root in input_roots:
        root = Path(raw_root).expanduser()
        if root.is_file() and root.suffix in (".yaml", ".yml"):
            paths.append(root)
        elif root.is_dir():
            paths.extend(sorted(root.rglob("*.yaml")))
            paths.extend(sorted(root.rglob("*.yml")))
    unique = sorted({path.resolve() for path in paths})
    return [path for path in unique if path.is_file()]


def load_trajectory_header(path: Path) -> dict[str, Any]:
    data = load_yaml(path)
    trajectory = data.get("trajectory", {})
    if not isinstance(trajectory, dict):
        trajectory = {}
    return {
        "path": str(path),
        "trajectory_id": str(trajectory.get("trajectory_id", path.stem)),
        "scene_name": str(trajectory.get("scene_name", "")),
        "collect_date": str(trajectory.get("collect_date", "")),
        "trajectory_type": str(trajectory.get("trajectory_type", "")),
        "difficulty": str(trajectory.get("difficulty", "")),
    }


def filter_yamls(paths: list[Path], filters: dict[str, Any]) -> list[Path]:
    selected: list[Path] = []
    for path in paths:
        header = load_trajectory_header(path)
        if not _match_filter(header["trajectory_id"], filters.get("trajectory_id")):
            continue
        if not _match_filter(header["scene_name"], filters.get("scene_name")):
            continue
        if not _match_filter(header["collect_date"], filters.get("collect_date")):
            continue
        if not _match_filter(header["trajectory_type"], filters.get("trajectory_type")):
            continue
        if not _match_filter(header["difficulty"], filters.get("difficulty")):
            continue
        selected.append(path)
    return selected


def shell_line(command: list[str], cwd: str | None, env_delta: dict[str, Any] | None = None) -> str:
    parts = []
    if cwd:
        parts.append(f"cd {shlex.quote(cwd)}")
    if env_delta:
        parts.append(" ".join(f"{key}={shlex.quote(stringify(value))}" for key, value in env_delta.items()))
    parts.append(" ".join(shlex.quote(str(item)) for item in command))
    return " \\\n  ".join(part for part in parts if part)


def merged_env(config: dict[str, Any], step: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    env = os.environ.copy()
    env_delta: dict[str, Any] = {}
    for source in (config.get("common_env", {}), step.get("env", {})):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            key_text = str(key)
            rendered = stringify(value)
            # Eval configs add their package path; never discard the active ROS
            # environment, which is where rospy and generated messages live.
            if key_text == "PYTHONPATH" and env.get(key_text) and rendered:
                rendered = rendered + os.pathsep + env[key_text]
            env[key_text] = rendered
            env_delta[key_text] = rendered
    return env, env_delta


def run_step(config: dict[str, Any], step_name: str, dry_run: bool) -> int:
    aliases = {"policy-loop": "loop", "client": "loop", "pose-init": "pose_init"}
    step_key = aliases.get(step_name, step_name)
    step = config.get(step_key)
    if not isinstance(step, dict):
        raise KeyError(f"step not found in eval yaml: {step_name}")
    if step_key == "simulator" and step.get("enabled") is False:
        print("simulator disabled by config")
        return 0

    command = [str(item) for item in step.get("command", [])]
    if step_key == "pose_init" and "pose" in step and "{pose}" not in " ".join(command):
        command.extend(str(item) for item in step.get("pose", []))
    if not command:
        raise ValueError(f"{step_name}: command is empty")
    cwd = step.get("workdir")
    env, env_delta = merged_env(config, step)
    timeout_value = step.get("timeout_s", step.get("timeout_sec", 0))
    timeout_s = float(timeout_value or 0)
    if dry_run:
        print(shell_line(command, str(cwd) if cwd else None, env_delta))
        return 0
    try:
        returncode = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            env=env,
            timeout=timeout_s if timeout_s > 0 else None,
        ).returncode
    except subprocess.TimeoutExpired:
        print(f"step timed out after {timeout_s:.1f}s: {step_name}")
        return 124
    if returncode == 0 and step_key == "loop" and config.get("manipulation_mode", "none") != "none":
        # Some policy entry points exit cleanly after writing a failed task.
        # Keep that valid physical measurement, but propagate its task error
        # through every single/batch/legacy caller's existing failure path.
        result_path = env.get("BENCHMARK_EVAL_RESULT_PATH", "")
        if not result_path:
            print("physical policy loop has no BENCHMARK_EVAL_RESULT_PATH")
            return 3
        try:
            payload = json.loads(Path(result_path).read_text(encoding="utf-8"))
            manipulation = payload["manipulation"]
            if not isinstance(manipulation, dict):
                raise ValueError("result.manipulation must be a mapping")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"physical policy loop produced no readable manipulation result: {exc}")
            return 3
        if manipulation.get("error"):
            print(f"physical manipulation failed: {manipulation['error']}")
            return 1
    return returncode


def start_optional_rviz(config: dict[str, Any], results_dir: Path, dry_run: bool) -> subprocess.Popen[Any] | None:
    options = config.get("eval_options", {})
    if not as_bool(options.get("launch_rviz"), False):
        return None
    rviz = config.get("rviz", {})
    if not isinstance(rviz, dict):
        rviz = {}
    execution = config.get("execution", {})
    use_ego = as_bool(
        execution.get("use_ego") if isinstance(execution, dict) else None,
        as_bool(options.get("use_ego"), True),
    )
    eval_root = Path(__file__).resolve().parents[3]
    front_camera_command = [
        "rviz",
        "-d",
        str(eval_root / "rviz" / "front_camera_only.rviz"),
    ]
    ego_command = [
        str(eval_root / "scripts" / "launch_eval_rviz.sh"),
        str(eval_root / "rviz" / "eval_navigation.rviz"),
    ]
    if use_ego:
        # The EGO launch owns all map/planning displays (occupancy, ESDF,
        # frontier, local goals and trajectory markers).  A plain rviz -d
        # front_camera config cannot show any of those topics.
        command = [str(item) for item in rviz.get("command", ego_command)]
        mode = "ego_navigation"
    else:
        # Never execute a stale legacy rviz.command in direct-PD/transport
        # mode: old trajectory YAMLs often point it at EGO's rviz.launch.
        command = [str(item) for item in rviz.get("front_camera_command", front_camera_command)]
        mode = "front_camera"
    env, _env_delta = merged_env(config, rviz if isinstance(rviz, dict) else {})
    if dry_run:
        print(f"RViz ({mode}): " + shell_line(command, str(rviz.get("workdir", "")) or None, _env_delta))
        return None
    log_path = results_dir / "rviz.log"
    with log_path.open("w", encoding="utf-8") as log:
        return subprocess.Popen(command, cwd=rviz.get("workdir") or None, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def finish_trajectory_video(config: dict[str, Any], results_dir: Path, returncode: int,
                            dry_run: bool = False) -> int:
    """Flush only this trajectory's opt-in recorder while its Kit is alive."""
    from benchmark_eval.runtime.x500_video_recording import (
        finish_x500_video_recording, video_enabled, video_output_paths,
    )
    environment, _ = merged_env(config, config.get("loop", {}))
    if (dry_run or environment.get("BENCHMARK_EVAL_MANIPULATION_MODE", "none") == "none"
            or not video_enabled(environment.get("BENCHMARK_EVAL_RECORD_VIDEO", "0"))):
        return returncode
    results_dir = Path(results_dir).resolve()
    receipt = {"scope": "trajectory_video_finalization", "complete": False}
    try:
        state = Path(environment.get("VISUALFM_MODEL_STATE_FILE", "")).expanduser().resolve()
        stack_environment = config.get('simulator', {}).get('env', {})
        stack_root = stack_environment.get('BENCHMARK_EVAL_STACK_ROOT') or environment.get('BENCHMARK_EVAL_STACK_ROOT')
        own_scene_runtime = (results_dir.parent.name == 'trajectories' and stack_root
            and state.parent == Path(stack_root).expanduser().resolve()
            and state.parent.parent == results_dir.parent.parent / 'scene_runtime')
        if state.parent != results_dir / "runtime" and not own_scene_runtime:
            raise ValueError("Video finalization cannot access another trajectory's runtime")
        project = environment.get('BENCHMARK_PROJECT_ROOT') or config.get('vars', {}).get('project_root')
        if not project or not Path(project).is_absolute():
            raise ValueError('Video finalization requires its explicit project root')
        container = (environment.get('BENCHMARK_CONTAINER_PROJECT_ROOT') or
                     config.get('annotation', {}).get('container_project_root') or
                     '/workspace/CrossFly')  # simulator_launcher's standard mount
        output, _ = video_output_paths(project, container, state.parent, environment, require_fresh=False)
        receipt.update(runtime_dir=str(state.parent), output_dir=str(output))
        existing = results_dir / "video_result.json"
        if existing.is_file():
            previous = json.loads(existing.read_text(encoding="utf-8"))
            if (previous.get("runtime_dir") != str(state.parent)
                    or previous.get("output_dir") != str(output)):
                raise ValueError("Video receipt belongs to a different runtime/output")
            return returncode if previous.get("complete") is True else (returncode or 2)
        if not output.is_dir():
            raise RuntimeError("Requested independent video recorder did not create its output directory")
        receipt["verification"] = finish_x500_video_recording(
            state.parent, output, outer_exit_code=returncode)
        receipt["complete"] = True
    except (Exception, KeyboardInterrupt) as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        print("trajectory video finalization failed: " + receipt["error"])
        if returncode == 0:
            returncode = 130 if isinstance(exc, KeyboardInterrupt) else 2
    try:
        write_json_atomic(results_dir / "video_result.json", receipt)
    except OSError as exc:
        print(f"trajectory video receipt could not be written: {exc}")
        returncode = returncode or 2
    return returncode


def stop_process(process: subprocess.Popen[Any] | None, timeout_s: float = 8.0) -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


class _SimulatorEvalLock:
    """Serialize benchmark owners of a shared Isaac Sim Code Editor port."""

    def __init__(self, port: int) -> None:
        self.port = int(port)
        self.path = Path(f"/tmp/benchmark_eval_isaacsim_{self.port}.lock")
        self._handle: Any | None = None

    def acquire(self) -> None:
        self._handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._handle.close()
            self._handle = None
            raise RuntimeError(
                f"another benchmark evaluation already owns Isaac Sim socket port {self.port}; "
                "wait for it to finish before starting this evaluation"
            ) from exc

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None


def _simulator_socket_port(config: dict[str, Any]) -> int:
    simulator = config.get("simulator", {})
    env = simulator.get("env", {}) if isinstance(simulator, dict) else {}
    common_env = config.get("common_env", {})
    if not isinstance(env, dict):
        env = {}
    if not isinstance(common_env, dict):
        common_env = {}
    raw = env.get("BENCHMARK_ISAACSIM_SOCKET_PORT") or common_env.get(
        "BENCHMARK_ISAACSIM_SOCKET_PORT", 8226
    )
    return int(raw)


def start_optional_simulator(
    config: dict[str, Any],
    results_dir: Path,
    dry_run: bool,
    *,
    scope: str | None = None,
) -> subprocess.Popen[Any] | None:
    simulator = config.get("simulator", {})
    if not isinstance(simulator, dict) or not as_bool(simulator.get("enabled"), False):
        return None
    command = [str(item) for item in simulator.get("command", [])]
    if not command:
        raise ValueError("simulator.enabled=true but simulator.command is empty")
    scoped_config = copy.deepcopy(config)
    if scope is not None:
        if scope not in {"all", "infra", "stage"}:
            raise ValueError(f"unsupported simulator scope: {scope}")
        scoped_config.setdefault("common_env", {})["BENCHMARK_SIMULATOR_SCOPE"] = scope
        scoped_simulator = scoped_config.setdefault("simulator", {})
        scoped_ready_file = Path(results_dir) / f"{scope}.ready.json"
        scoped_simulator.setdefault("env", {})[
            "BENCHMARK_SIM_READY_FILE"
        ] = str(scoped_ready_file)
        scoped_simulator["ready_command"] = ["test", "-f", str(scoped_ready_file)]
    env, env_delta = merged_env(scoped_config, scoped_config.get("simulator", {}))
    simulator = scoped_config.get("simulator", {})
    if dry_run:
        label = f" ({scope})" if scope else ""
        print("Isaac Sim" + label + ": " + shell_line(command, str(simulator.get("workdir", "")) or None, env_delta))
        return None
    log_path = results_dir / "isaacsim.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=simulator.get("workdir") or None, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ready_command = simulator.get("ready_command", [])
    if ready_command:
        deadline = time.monotonic() + float(simulator.get("ready_timeout_s", 180))
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"simulator stack exited early; see {log_path}")
            if subprocess.run([str(item) for item in ready_command], env=env, cwd=simulator.get("workdir") or None).returncode == 0:
                return process
            time.sleep(1)
        if scope != "infra":
            finish_trajectory_video(scoped_config, results_dir, 2)
        stop_process(process)
        raise TimeoutError(f"Isaac Sim readiness timed out; see {log_path}")
    # A command without a readiness probe is allowed for existing deployments,
    # but it still gets an early-exit check rather than racing the policy loop.
    time.sleep(float(simulator.get("startup_wait_s", 3)))
    if process.poll() is not None:
        raise RuntimeError(f"simulator stack exited early; see {log_path}")
    return process


def start_planner(
    config: dict[str, Any], results_dir: Path, dry_run: bool
) -> subprocess.Popen[Any] | None:
    planner = config.get("planner")
    if not isinstance(planner, dict) or not as_bool(planner.get("enabled"), True):
        raise ValueError("trajectory planner must be enabled")
    command = [str(item) for item in planner.get("command", [])]
    if not command:
        raise ValueError("planner.command is empty")
    env, env_delta = merged_env(config, planner)
    workdir = str(planner.get("workdir", "")) or None
    if dry_run:
        print("Planner: " + shell_line(command, workdir, env_delta))
        return None
    log_path = results_dir / "logs" / "planner.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=workdir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    ready_command = [str(item) for item in planner.get("ready_command", [])]
    if not ready_command:
        stop_process(process)
        raise ValueError("planner.ready_command is empty")
    deadline = time.monotonic() + float(planner.get("ready_timeout_s", 120))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"trajectory planner exited early; see {log_path}")
        if subprocess.run(ready_command, env=env, cwd=workdir).returncode == 0:
            return process
        time.sleep(1)
    stop_process(process)
    raise TimeoutError(f"trajectory planner readiness timed out; see {log_path}")


def tunnel_command(config: dict[str, Any]) -> list[str]:
    tunnel = config["tunnel"]
    command = [
        "ssh",
        "-F",
        str(tunnel["ssh_config"]),
        "-o",
        "ExitOnForwardFailure=yes",
    ]
    for key, value in tunnel.get("options", {}).items():
        command.extend(["-o", f"{key}={value}"])
    # LocalForward is owned by the selected SSH config. OpenSSH's
    # ClearAllForwardings cannot be combined with a later -L as intended: it
    # suppresses that forwarding too and leaves a healthy-looking ssh process
    # with no listening local port.
    command.extend(["-N", str(tunnel["host"])])
    return command


def tunnel_check(config: dict[str, Any]) -> int:
    healthz_url = str(config.get("server", {}).get("healthz_url", "http://127.0.0.1:8000/healthz"))
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(healthz_url, timeout=5) as response:
            body = response.read().decode("utf-8", errors="replace")
            print(f"HTTP {response.status}: {body}")
            return 0 if response.status == 200 else 1
    except urllib.error.URLError as exc:
        print(f"healthz failed: {exc}")
        return 1


def tunnel_start(config: dict[str, Any], dry_run: bool) -> int:
    tunnel = config.get("tunnel", {})
    if not tunnel.get("ssh_config") or not tunnel.get("host"):
        print("tunnel config incomplete; skip tunnel-start")
        return 0
    log_path = Path(tunnel.get("log", "/tmp/starvla_tunnel/ssh_tunnel.log"))
    command = tunnel_command(config)
    if dry_run:
        print(f"mkdir -p {shlex.quote(str(log_path.parent))}")
        print(shell_line(command, None))
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"started tunnel pid={proc.pid}, log={log_path}")
    time.sleep(float(tunnel.get("startup_wait_s", 2)))
    rc = tunnel_check(config)
    if rc != 0 and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    return rc


def tunnel_stop(config: dict[str, Any], dry_run: bool) -> int:
    tunnel = config.get("tunnel", {})
    host = str(tunnel.get("host", ""))
    ssh_config = str(tunnel.get("ssh_config", ""))
    if not host or not ssh_config:
        print("tunnel config incomplete; skip tunnel-stop")
        return 0
    ps_output = subprocess.check_output(["ps", "-eo", "pid=,cmd="], text=True)
    targets: list[int] = []
    for line in ps_output.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_text, _, cmd = line.partition(" ")
        if "ssh " in cmd and " -N " in f" {cmd} " and host in cmd and ssh_config in cmd:
            targets.append(int(pid_text))
    if dry_run:
        print(f"would stop tunnel pids: {targets}")
        return 0
    for pid in targets:
        os.kill(pid, signal.SIGTERM)
        print(f"stopped tunnel pid={pid}")
    return 0


def prepare_run_config(
    path: Path,
    run_root: Path,
    overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    config, _context = load_rendered_config(path)
    if overrides:
        deep_merge(config, overrides)
    normalize_execution_mode(config)
    apply_task_success_env(config)
    options = config.get("eval_options", {})
    if isinstance(options, dict) and "launch_isaacsim" in options:
        config.setdefault("simulator", {})["enabled"] = as_bool(options["launch_isaacsim"])
    trajectory_id = str(config.get("trajectory", {}).get("trajectory_id", path.stem))
    results_dir = run_root / trajectory_id
    options = dict(config.get("eval_options", {}))
    options["results_dir"] = str(results_dir)
    config["eval_options"] = options
    config.setdefault("vars", {})["results_dir"] = str(results_dir)
    loop_env = config.setdefault("loop", {}).setdefault("env", {})
    save_observations = bool(options.get("save_observations", False))
    loop_env["STARVLA_SAVE_OBS"] = "1" if save_observations else "0"
    if not save_observations:
        loop_env["STARVLA_OBS_SAVE_DIR"] = ""
    loop_env["BENCHMARK_EVAL_RESULT_PATH"] = str(results_dir / "policy_result.json")
    config["loop"]["env"]["BENCHMARK_EVAL_RUN_ID"] = run_root.name
    config.setdefault("metrics", {})["result_files"] = [str(results_dir / "policy_result.json"), str(results_dir / "trajectory_trace.jsonl")]
    bind_manipulation_runtime(config, results_dir)
    return config, results_dir, run_root / f"{trajectory_id}.eval_config_used.yaml"


def run_single_eval(
    path: Path,
    steps: list[str],
    dry_run: bool,
    run_root: Path,
    overrides: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    config, results_dir, config_copy = prepare_run_config(path, run_root, overrides)
    if not dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        dump_yaml(config, config_copy)
    trajectory_id = config.get("trajectory", {}).get("trajectory_id", path.stem)
    print(f"=== eval {trajectory_id} ===")
    final_rc = 0
    simulator_process = None
    rviz_process = None
    try:
        simulator_process = start_optional_simulator(config, results_dir, dry_run)
        rviz_process = start_optional_rviz(config, results_dir, dry_run)
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        finish_trajectory_video(config, results_dir, 2, dry_run)
        stop_process(rviz_process)
        stop_process(simulator_process, timeout_s=45.0)
        print(f"runtime startup failed: {exc}")
        metrics = {} if dry_run else write_metrics(config, results_dir, returncode=2)
        return 2, metrics
    tunnel_started = False
    try:
        for step in steps:
            # The optional simulator is started before sequential steps. In a
            # dry-run its command was printed even though no process exists.
            if step == "simulator":
                continue
            if step == "tunnel-start":
                rc = tunnel_start(config, dry_run)
                tunnel_started = rc == 0
            elif step == "tunnel-check":
                rc = 0 if dry_run else tunnel_check(config)
            elif step == "tunnel-stop":
                rc = tunnel_stop(config, dry_run)
            else:
                rc = run_step(config, step, dry_run)
            if rc != 0:
                final_rc = rc
                break
    finally:
        final_rc = finish_trajectory_video(config, results_dir, final_rc, dry_run)
        if tunnel_started:
            tunnel_stop(config, dry_run)
        stop_process(rviz_process)
        stop_process(simulator_process, timeout_s=45.0)
    metrics = {} if dry_run else write_metrics(config, results_dir, returncode=final_rc)
    if not dry_run and final_rc == 0 and metrics and not metrics.get("details", {}).get("result_valid", False):
        print(f"evaluation produced no valid result: {trajectory_id}")
        final_rc = 3
        metrics = write_metrics(config, results_dir, returncode=final_rc)
    return final_rc, metrics


_LEGACY_SINGLE_TOP_LEVEL_FIELDS = {
    "trajectory",
    "eval_options",
    "metrics",
    "vars",
    "server",
    "tunnel",
    "common_env",
    "simulator",
    "rviz",
    "pose_init",
    "loop",
}


def validate_legacy_single_config(config: dict[str, Any], path: Path) -> None:
    """Validate the deliberately small, pre-bundle single-eval format."""
    missing = _LEGACY_SINGLE_TOP_LEVEL_FIELDS - set(config)
    unknown = set(config) - _LEGACY_SINGLE_TOP_LEVEL_FIELDS
    if missing:
        raise ValueError(
            f"legacy single YAML is missing fields: {', '.join(sorted(missing))}: {path}"
        )
    if unknown:
        raise ValueError(
            f"legacy single YAML has unsupported fields: {', '.join(sorted(unknown))}: {path}"
        )
    trajectory = config["trajectory"]
    if not isinstance(trajectory, dict):
        raise ValueError(f"legacy trajectory must be a mapping: {path}")
    for field in ("trajectory_id", "scene_name", "trajectory_type", "difficulty", "instruction"):
        if not isinstance(trajectory.get(field), str) or not trajectory[field].strip():
            raise ValueError(f"legacy trajectory.{field} must be non-empty: {path}")
    trajectory_id = trajectory["trajectory_id"]
    if trajectory_id in {".", ".."} or Path(trajectory_id).name != trajectory_id:
        raise ValueError(
            "legacy trajectory.trajectory_id must be one path segment: "
            f"{path}"
        )
    waypoints = trajectory.get("waypoints")
    if not isinstance(waypoints, list) or not waypoints:
        raise ValueError(f"legacy trajectory.waypoints must be a non-empty list: {path}")
    for index, waypoint in enumerate(waypoints):
        if not isinstance(waypoint, dict):
            raise ValueError(f"legacy trajectory.waypoints[{index}] must be a mapping: {path}")
        position = waypoint.get("position")
        if not isinstance(position, list) or len(position) != 3:
            raise ValueError(
                f"legacy trajectory.waypoints[{index}].position must contain exactly x,y,z: {path}"
            )
        try:
            coordinates = [float(value) for value in position]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"legacy trajectory.waypoints[{index}].position must be numeric: {path}"
            ) from exc
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(
                f"legacy trajectory.waypoints[{index}].position must be finite: {path}"
            )
        yaw_keys = {key for key in ("yaw_rad", "yaw_deg") if key in waypoint}
        if yaw_keys != {"yaw_rad"} and yaw_keys != {"yaw_deg"}:
            raise ValueError(
                f"legacy trajectory.waypoints[{index}] must contain exactly one of yaw_rad/yaw_deg: {path}"
            )
        try:
            yaw = float(waypoint[next(iter(yaw_keys))])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"legacy trajectory.waypoints[{index}] yaw must be numeric: {path}"
            ) from exc
        if not math.isfinite(yaw):
            raise ValueError(
                f"legacy trajectory.waypoints[{index}] yaw must be finite: {path}"
            )
    for field in _LEGACY_SINGLE_TOP_LEVEL_FIELDS - {"trajectory", "vars"}:
        if not isinstance(config[field], dict):
            raise ValueError(f"legacy {field} must be a mapping: {path}")
    variables = config["vars"]
    if not isinstance(variables, dict) or not str(variables.get("eval_python", "")).strip():
        raise ValueError(f"legacy vars.eval_python must be non-empty: {path}")
    pose = config["pose_init"].get("pose")
    if not isinstance(pose, list) or len(pose) != 4:
        raise ValueError(f"legacy pose_init.pose must contain x,y,z,yaw_rad: {path}")
    try:
        pose_values = [float(value) for value in pose]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"legacy pose_init.pose must be numeric: {path}") from exc
    if not all(math.isfinite(value) for value in pose_values):
        raise ValueError(f"legacy pose_init.pose must be finite: {path}")


def _legacy_planner_config(config: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    """Create the trajectory-scoped planner section for one legacy YAML.

    Legacy files already contain the complete simulator environment.  Reusing
    that exact environment keeps this compatibility branch easy to edit while
    giving the current planner launcher its explicit readiness contract.
    """
    variables = config["vars"]
    eval_python = str(variables["eval_python"])
    simulator_env = config["simulator"].get("env", {})
    if not isinstance(simulator_env, dict):
        raise ValueError("legacy simulator.env must be a mapping")
    pose = config["pose_init"].get("pose")
    if not isinstance(pose, list) or len(pose) != 4:
        raise ValueError("legacy pose_init.pose must contain x,y,z,yaw_rad")
    runtime_root = results_dir / "runtime" / "planner"
    ready_file = runtime_root / "planner.ready.json"
    planner_env = copy.deepcopy(simulator_env)
    planner_env.update(
        {
            "BENCHMARK_PLANNER_RUNTIME_ROOT": str(runtime_root),
            "BENCHMARK_PLANNER_READY_FILE": str(ready_file),
            "BENCHMARK_EVAL_INITIAL_POSE": ",".join(str(item) for item in pose),
        }
    )
    workdir = str(variables.get("eval_package_root", "")).strip()
    if not workdir:
        raise ValueError("legacy vars.eval_package_root must be non-empty")
    return {
        "enabled": True,
        "command": [eval_python, "-m", "benchmark_eval.runtime.planner_launcher"],
        "workdir": workdir,
        "ready_command": ["test", "-f", str(ready_file)],
        "ready_timeout_s": 120,
        "env": planner_env,
    }


def _prepare_legacy_single_config(
    path: Path, run_root: Path, *, manipulation_mode: str = "none"
) -> tuple[dict[str, Any], Path, Path]:
    """Render one legacy YAML and rebase its explicit output paths."""
    config, _context = load_rendered_config(path.expanduser().resolve())
    validate_legacy_single_config(config, path)
    apply_manipulation_mode(config, manipulation_mode)
    trajectory_id = str(config["trajectory"]["trajectory_id"])
    results_dir = run_root / trajectory_id
    eval_root = Path(str(config["vars"]["eval_package_root"])).expanduser().resolve()
    project_root = eval_root.parent
    modern_python_path = ":".join(
        str(item)
        for item in (
            eval_root / "src",
            project_root / "src",
            project_root / "src",
            project_root / "backend" / "EGO-Planner-v3" / "devel" / "lib" / "python3" / "dist-packages",
            Path("/opt/ros/noetic/lib/python3/dist-packages"),
        )
    )
    common_env = config["common_env"]
    common_env["PYTHONPATH"] = modern_python_path
    common_env["ROS_PACKAGE_PATH"] = ":".join(
        [str(project_root / "backend" / "EGO-Planner-v3" / "src"), "/opt/ros/noetic/share"]
    )
    common_env["BENCHMARK_PROJECT_ROOT"] = str(project_root)
    runtime_dir = results_dir / "runtime"
    common_env["VISUALFM_GOAL_EVENT_FILE"] = str(runtime_dir / "x500_goal_event.json")
    common_env["VISUALFM_MODEL_STATE_FILE"] = str(runtime_dir / "x500_model_state.json")
    common_env["BENCHMARK_EVAL_INITIAL_POSE"] = ",".join(str(item) for item in config["pose_init"]["pose"])

    options = config["eval_options"]
    options["results_dir"] = str(results_dir)
    config["vars"]["results_dir"] = str(results_dir)
    config["vars"]["trajectory_dir"] = str(results_dir)
    save_observations = options.get("save_observations", False)
    config["vars"]["obs_save_dir"] = str(results_dir / "eval_obs") if save_observations else ""
    # Every process in the old format receives the same current ROS/Python
    # contract.  The source YAML still remains the only editable input.
    for section_name in ("simulator", "loop"):
        section = config[section_name]
        section_env = section.setdefault("env", {})
        section_env["PYTHONPATH"] = modern_python_path
        section_env["BENCHMARK_PROJECT_ROOT"] = str(project_root)
    simulator_env = config["simulator"]["env"]
    simulator_env["BENCHMARK_EVAL_STACK_ROOT"] = str(results_dir)
    simulator_env["BENCHMARK_SIM_READY_FILE"] = str(runtime_dir / "simulator.ready.json")
    simulator_env["VISUALFM_MODEL_STATE_FILE"] = str(runtime_dir / "x500_model_state.json")
    simulator_env["VISUALFM_GOAL_EVENT_FILE"] = str(runtime_dir / "x500_goal_event.json")
    config["simulator"]["ready_command"] = ["test", "-f", simulator_env["BENCHMARK_SIM_READY_FILE"]]
    loop_env = config["loop"]["env"]
    loop_env["STARVLA_OBS_SAVE_DIR"] = str(results_dir / "eval_obs") if save_observations else ""
    loop_env["STARVLA_SAVE_OBS"] = "1" if save_observations else "0"
    loop_env["BENCHMARK_EVAL_RESULT_PATH"] = str(results_dir / "policy_result.json")
    loop_env["BENCHMARK_EVAL_RUN_ID"] = run_root.name
    config["metrics"]["result_files"] = [
        str(results_dir / "policy_result.json"),
        str(results_dir / "trajectory_trace.jsonl"),
    ]
    # ``apply_task_success_env`` supplies modern defaults.  A legacy file is
    # allowed to explicitly choose endpoint_yaw (and its yaw/position inputs),
    # so retain those declared values across that normalization step.
    legacy_success_env = {
        key: loop_env[key]
        for key in (
            "BENCHMARK_EVAL_ORIENTATION_MODE",
            "BENCHMARK_EVAL_GOAL_YAW_RAD",
            "BENCHMARK_EVAL_PLACE_POSITION",
            "BENCHMARK_EVAL_REQUIRE_OBJECT_RECOGNITION",
            "BENCHMARK_EVAL_FINAL_YAW_TOLERANCE_RAD",
        )
        if key in loop_env
    }
    normalize_execution_mode(config)
    apply_task_success_env(config)
    config["loop"]["env"].update(legacy_success_env)
    config["planner"] = _legacy_planner_config(config, results_dir)
    bind_manipulation_runtime(config, results_dir)
    return config, results_dir, run_root / f"{trajectory_id}.eval_config_used.yaml"


def run_legacy_single_eval(
    path: Path,
    *,
    dry_run: bool = False,
    run_root: Path,
    manipulation_mode: str = "none",
) -> int:
    """Run exactly one explicit legacy trajectory YAML.

    This is intentionally separate from both bundle evaluation and the
    explicit-keypoint navigation mode.  No directory scanning or metadata
    inference is performed here.
    """
    config, results_dir, config_copy = _prepare_legacy_single_config(
        path, run_root, manipulation_mode=manipulation_mode
    )
    trajectory_id = str(config["trajectory"]["trajectory_id"])
    if not dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        dump_yaml(config, config_copy)
    print(f"=== legacy single eval {trajectory_id} ===")
    print(f"source: {path}")
    print(f"results: {results_dir}")
    final_rc = 0
    tunnel_started = False
    simulator_process = None
    rviz_process = None
    planner_process = None
    simulator_lock = None
    try:
        if not dry_run:
            simulator_lock = _SimulatorEvalLock(_simulator_socket_port(config))
            simulator_lock.acquire()
        if tunnel_start(config, dry_run) != 0:
            return 2
        tunnel_started = True
        simulator_process = start_optional_simulator(config, results_dir, dry_run)
        rviz_process = start_optional_rviz(config, results_dir, dry_run)
        planner_process = start_planner(config, results_dir, dry_run)
        for step in ("pose_init", "loop"):
            final_rc = run_step(config, step, dry_run)
            if final_rc != 0:
                break
    except KeyboardInterrupt:
        print("legacy single evaluation interrupted")
        final_rc = 130
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"legacy single runtime failed: {exc}")
        final_rc = 2
    finally:
        final_rc = finish_trajectory_video(config, results_dir, final_rc, dry_run)
        stop_process(planner_process)
        stop_process(rviz_process)
        stop_process(simulator_process, timeout_s=45.0)
        if tunnel_started:
            tunnel_stop(config, dry_run)
        if simulator_lock is not None:
            simulator_lock.release()
    if dry_run:
        return final_rc
    metrics = write_metrics(config, results_dir, returncode=final_rc)
    if final_rc == 0 and not metrics.get("details", {}).get("result_valid", False):
        print(f"evaluation produced no valid result: {trajectory_id}")
        final_rc = 3
        write_metrics(config, results_dir, returncode=final_rc)
    return final_rc


def run_legacy_batch(
    batch_config_path: Path, *, dry_run: bool = False, manipulation_mode: str = "none"
) -> int:
    batch_config, context = load_rendered_config(batch_config_path)
    batch = batch_config.get("batch", {})
    input_roots = batch.get("input_roots", [])
    if isinstance(input_roots, str):
        input_roots = [input_roots]
    paths = discover_eval_yamls([str(item) for item in input_roots])
    selected = filter_yamls(paths, batch.get("filters", {}))
    steps = [str(item) for item in batch.get("steps", ["tunnel-check", "simulator", "pose-init", "loop"])]
    continue_on_failure = as_bool(batch.get("continue_on_failure"), True)
    overrides = batch.get("trajectory_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("batch.trajectory_overrides must be a mapping")
    overrides = copy.deepcopy(overrides)
    # Apply the mode after merging each source config so its actual original
    # navigation timeout, rather than an empty override's default, is retained.
    overrides["manipulation_mode"] = validate_manipulation_mode(manipulation_mode)
    print(f"discovered eval yamls: {len(paths)}")
    print(f"selected eval yamls: {len(selected)}")
    print(f"steps: {steps}")
    if not selected:
        print("no eval YAML matched the configured input_roots/filters")
        return 2

    run_id = str(batch.get("run_id") or time.strftime("%Y%m%d_%H%M%S"))
    base_status_dir = Path(str(batch.get("status_dir", context.get("batch_status_dir", "results")))).expanduser()
    status_path = base_status_dir / run_id
    if not dry_run:
        status_path.mkdir(parents=True, exist_ok=False)

    failures = 0
    metrics_items: list[dict[str, Any]] = []
    for path in selected:
        rc, metrics = run_single_eval(path, steps, dry_run, status_path, overrides)
        if metrics:
            metrics_items.append(metrics)
        if not dry_run:
            status = {
                "config": str(path),
                "returncode": rc,
                "metrics": metrics.get("metrics", {}) if metrics else {},
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            trajectory_id = str(load_trajectory_header(path)["trajectory_id"])
            (status_path / f"{trajectory_id}.status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if rc != 0:
            failures += 1
            print(f"failed: {path}, returncode={rc}")
            if not continue_on_failure:
                if metrics_items and not dry_run:
                    write_metrics_summary(metrics_items, status_path)
                return rc
    if metrics_items and not dry_run:
        summary = write_metrics_summary(metrics_items, status_path)
        print(f"metrics summary: {summary['averages']}")
    return 1 if failures else 0


def _trajectory_evaluation_id(trajectory: Any) -> str:
    """Return the collision-safe ID, retaining lightweight test/legacy objects."""
    return str(getattr(trajectory, "evaluation_id", trajectory.record.trajectory_id))


def _trajectory_bundle_name(trajectory: Any) -> str:
    root = getattr(trajectory.bundle, "root", None)
    return str(root.name) if root is not None else str(trajectory.bundle.manifest.bundle_id)


def prepare_trajectory_scene_visibility(
    config: dict[str, Any],
    trajectory: Any,
    trajectory_dir: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any] | None:
    """Reproduce benchmark_collect's isolate-before-trajectory contract."""
    trajectory_cfg = config.get("trajectory", {})
    evaluation_mode = str(trajectory_cfg.get("evaluation_mode", "full_task"))
    loop_env = config.get("loop", {}).get("env", {})
    common_env = config.get("common_env", {})
    object_name = str(loop_env.get("STARVLA_GRASP_SCENE_OBJECT_NAME", "")).strip()
    object_roots = tuple(
        str(value).strip()
        for value in getattr(trajectory.scene, "object_roots", ())
        if str(value).strip()
    )

    if not object_name and evaluation_mode != "place_segment":
        if evaluation_mode in {"full_task", "grasp_segment"}:
            raise ValueError(
                "full_task evaluation requires a grasp scene object name for visual isolation"
            )
        return None
    if not object_roots:
        raise ValueError("scene has no object_roots; cannot set evaluation object visibility")

    hide_all = evaluation_mode == "place_segment"
    status = {
        "enabled": True,
        "mode": "hide_all" if hide_all else "isolate",
        "target": object_name,
        "object_roots": list(object_roots),
    }
    if dry_run:
        return status

    if config.get("manipulation_mode", "none") != "none":
        # X500 isolates task props in Kit before Play and the first RGB frame.
        # Do not send the legacy pickup visibility IPC to its body controller.
        stack_root = config.get("simulator", {}).get("env", {}).get("BENCHMARK_EVAL_STACK_ROOT")
        request_file = common_env.get("BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE")
        if not stack_root or not request_file:
            raise ValueError("X500 visual isolation requires stack root and trajectory request file")
        stage_status = json.loads((Path(stack_root) / "runtime/stage_status.json").read_text())
        result = stage_status.get("runtime", {}).get("task_object_isolation", {})
        objects = result.get("object_paths", [])
        target_path = result.get("target_path")
        hidden = result.get("hidden_paths", [])
        if (stage_status.get("status") != "success" or result.get("enabled") is not True
                or result.get("mode") != "isolate" or result.get("target") != object_name
                or result.get("isolation_id") != str(request_file)
                or result.get("object_roots") != list(object_roots)
                or not objects or len(set(objects)) != len(objects)
                or target_path not in objects or result.get("visible_paths") != [target_path]
                or len(hidden) != len(objects) - 1 or set(hidden) != set(objects) - {target_path}):
            raise RuntimeError("X500 stage did not verify current-trajectory task object isolation")
        status["result"] = result
        write_json_atomic(trajectory_dir / "visibility_status.json", status)
        return status

    from benchmark_eval.infrastructure.scene_object_visibility import (
        SceneObjectVisibilityClient,
    )

    command_file_raw = str(
        common_env.get("VISUALFM_SCENE_OBJECT_COMMAND_FILE", "")
    ).strip()
    state_file_raw = str(
        common_env.get("VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE", "")
    ).strip()
    if not command_file_raw or not state_file_raw:
        raise ValueError("scene object command/state files are required for visual isolation")
    command_file = Path(command_file_raw).expanduser()
    state_file = Path(state_file_raw).expanduser()
    timeout_s = float(
        common_env.get(
            "BENCHMARK_SCENE_OBJECT_COMMAND_TIMEOUT_S",
            common_env.get("VISUALFM_SCENE_OBJECT_COMMAND_TIMEOUT_SEC", 10.0),
        )
    )
    client = SceneObjectVisibilityClient(
        command_file,
        state_file,
        timeout_s=timeout_s,
        strict=True,
    )
    result = client.hide_all(object_roots) if hide_all else client.isolate(object_name, object_roots)
    status["result"] = result
    write_json_atomic(trajectory_dir / "visibility_status.json", status)
    if not result.get("ok"):
        raise RuntimeError(
            "scene object visibility failed before evaluation: "
            f"target={object_name!r}, error={result.get('error') or result.get('status')}"
        )
    print(f"scene object {status['mode']} succeeded: target={object_name} roots={list(object_roots)}")
    return status


def run_single_trajectory(
    trajectory: Any,
    runtime: Any,
    run_root: Path,
    *,
    dry_run: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Reset and evaluate one trajectory inside an already running scene."""
    from benchmark_eval.config_builder import build_effective_eval_config, load_trajectory_spec

    evaluation_id = _trajectory_evaluation_id(trajectory)
    trajectory_dir = run_root / "trajectories" / evaluation_id
    spec = load_trajectory_spec(trajectory.spec_path)
    config = build_effective_eval_config(runtime, trajectory, spec, trajectory_dir)
    normalize_execution_mode(config)
    apply_task_success_env(config)
    if not dry_run:
        trajectory_dir.mkdir(parents=True, exist_ok=False)
    planner_env = config.setdefault("planner", {}).setdefault("env", {})
    common_env = config.setdefault("common_env", {})
    ego_path = Path(
        planner_env.get(
            "EGO_EXPLORE_PARA_PATH",
            trajectory_dir / "ego_explore_para.yaml",
        )
    )
    planner_env["EGO_EXPLORE_PARA_PATH"] = str(ego_path)
    common_env["EGO_EXPLORE_PARA_PATH"] = str(ego_path)
    ego_bounds = ego_map_bounds(spec, ego_map_margins_from_env(common_env))
    print(
        "EGO map bounds: "
        f"x=[{ego_bounds['drone_0_box_min_x']:.3f}, {ego_bounds['drone_0_box_max_x']:.3f}] "
        f"y=[{ego_bounds['drone_0_box_min_y']:.3f}, {ego_bounds['drone_0_box_max_y']:.3f}] "
        f"z=[{ego_bounds['drone_0_box_min_z']:.3f}, {ego_bounds['drone_0_box_max_z']:.3f}] "
        f"config={ego_path}"
    )
    write_ego_explore_yaml(
        ego_path,
        spec,
        common_env,
        write=not dry_run,
    )
    if not dry_run:
        dump_yaml(config, trajectory_dir / "effective_eval.yaml")
    print(f"=== eval {evaluation_id} ===")
    final_rc = 0
    planner_process = None
    try:
        prepare_trajectory_scene_visibility(
            config,
            trajectory,
            trajectory_dir,
            dry_run=dry_run,
        )
        planner_process = start_planner(config, trajectory_dir, dry_run)
        for step in ("pose_init", "loop"):
            rc = run_step(config, step, dry_run)
            if rc != 0:
                final_rc = rc
                break
    except KeyboardInterrupt:
        final_rc = 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"trajectory runtime failed: {evaluation_id}: {exc}")
        final_rc = 2
    finally:
        final_rc = finish_trajectory_video(config, trajectory_dir, final_rc, dry_run)
        stop_process(planner_process)
    metrics = {} if dry_run else write_metrics(config, trajectory_dir, returncode=final_rc)
    if not dry_run and final_rc == 0 and not metrics.get("details", {}).get("result_valid", False):
        final_rc = 3
        metrics = write_metrics(config, trajectory_dir, returncode=final_rc)
    if not dry_run:
        status = {
            "trajectory_id": trajectory.record.trajectory_id,
            "evaluation_id": evaluation_id,
            "bundle_id": trajectory.bundle.manifest.bundle_id,
            "bundle_name": _trajectory_bundle_name(trajectory),
            "returncode": final_rc,
            "state": (
                "succeeded"
                if final_rc == 0
                else "interrupted"
                if final_rc == 130
                else "failed"
            ),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (trajectory_dir / "status.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return final_rc, metrics


def run_plan(
    plan: Any, runtime: Any, run_root: Path, *, dry_run: bool = False, dashboard: Any | None = None
) -> int:
    """Execute one tunnel per run and reuse infra for adjacent equal PLYs."""
    from benchmark_eval.config_builder import build_effective_eval_config, load_trajectory_spec
    from benchmark_eval.runtime.sessions import RunSession

    continue_on_failure = as_bool(
        dict(runtime.raw.get("execution", {})).get("continue_on_failure"), True
    )
    first = plan.groups[0].trajectories[0]
    first_config = build_effective_eval_config(
        runtime,
        first,
        load_trajectory_spec(first.spec_path),
        run_root / "trajectories" / _trajectory_evaluation_id(first),
    )
    physical_manipulation = first_config.get("manipulation_mode", "none") != "none"
    tunnel_enabled = as_bool(dict(runtime.raw.get("tunnel", {})).get("enabled"), True)
    tunnel_started = False
    simulator_lock = None
    failures = 0
    metric_items: list[dict[str, Any]] = []
    current_trajectory: Any | None = None
    segment = str(runtime.raw.get("evaluation_segment", "full"))
    if dashboard is not None and not dry_run:
        metric_names = dict(runtime.raw.get("metrics", {})).get("names", [])
        dashboard.register_run(
            plan.run_id, segment,
            sum(len(group.trajectories) for group in plan.groups),
            [str(name).lower() for name in metric_names],
        )
    session = RunSession(
        start_simulator=start_optional_simulator,
        start_rviz=start_optional_rviz,
        stop_process=lambda process: stop_process(process, timeout_s=45.0),
        dry_run=dry_run,
    )

    def result_row(trajectory: Any, returncode: int) -> dict[str, Any]:
        return {
            "trajectory_id": trajectory.record.trajectory_id,
            "evaluation_id": _trajectory_evaluation_id(trajectory),
            "bundle_id": trajectory.bundle.manifest.bundle_id,
            "scene": {
                "name": trajectory.bundle.manifest.scene.name,
                "variant": trajectory.bundle.manifest.scene.variant,
            },
            "difficulty": trajectory.record.difficulty,
            "trajectory_type": trajectory.record.trajectory_type,
            "returncode": returncode,
            "metrics": {},
        }
    try:
        if not dry_run:
            simulator_lock = _SimulatorEvalLock(_simulator_socket_port(first_config))
            simulator_lock.acquire()
        if tunnel_enabled:
            rc = tunnel_start(first_config, dry_run)
            if rc != 0:
                return rc
            tunnel_started = True
        for group in plan.groups:
            scene_first = group.trajectories[0]
            scene_config = build_effective_eval_config(
                runtime,
                scene_first,
                load_trajectory_spec(scene_first.spec_path),
                run_root / "trajectories" / _trajectory_evaluation_id(scene_first),
            )
            try:
                scene_name = scene_first.bundle.manifest.scene.name
                scene_variant = scene_first.bundle.manifest.scene.variant
                scene_logs = run_root / "scene_logs" / scene_name / scene_variant
                if not dry_run:
                    scene_logs.mkdir(parents=True, exist_ok=True)
                ply_path = Path(
                    str(scene_config["common_env"]["BENCHMARK_PLY_PATH"])
                ).expanduser().resolve()
                ply_key = hashlib.sha1(str(ply_path).encode("utf-8")).hexdigest()[:10]
                infra_logs = run_root / "infra_logs" / f"{scene_name}_{ply_path.stem}_{ply_key}"
                if not dry_run:
                    infra_logs.mkdir(parents=True, exist_ok=True)
                session.scene.ensure_infrastructure(scene_config, infra_logs)
                if not physical_manipulation:
                    session.scene.start_variant(scene_config, scene_logs)
                for trajectory in group.trajectories:
                    current_trajectory = trajectory
                    if dashboard is not None and not dry_run:
                        dashboard.set_current(_trajectory_evaluation_id(trajectory))
                    try:
                        if physical_manipulation:
                            trajectory_config = build_effective_eval_config(
                                runtime, trajectory, load_trajectory_spec(trajectory.spec_path),
                                run_root / "trajectories" / _trajectory_evaluation_id(trajectory),
                            )
                            stage_logs = scene_logs / _trajectory_evaluation_id(trajectory)
                            if not dry_run:
                                stage_logs.mkdir(parents=True, exist_ok=True)
                            # A fresh stage resets the actual target, arm and
                            # retained payload state and binds this task only.
                            session.scene.start_variant(trajectory_config, stage_logs)
                        rc, metrics = run_single_trajectory(
                            trajectory, runtime, run_root, dry_run=dry_run
                        )
                    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                        if not physical_manipulation:
                            raise
                        rc, metrics = 2, {}
                        print(f"physical trajectory runtime failed: {_trajectory_evaluation_id(trajectory)}: {exc}")
                        if not dry_run:
                            trajectory_dir = run_root / "trajectories" / _trajectory_evaluation_id(trajectory)
                            write_json_atomic(trajectory_dir / "status.json", {
                                "trajectory_id": trajectory.record.trajectory_id,
                                "evaluation_id": _trajectory_evaluation_id(trajectory),
                                "returncode": rc, "state": "failed", "error": str(exc),
                            })
                    finally:
                        if physical_manipulation:
                            session.scene.stop_variant()
                    if not dry_run:
                        row = metrics or result_row(trajectory, rc)
                        metric_items.append(row)
                        if dashboard is not None:
                            dashboard.record(row, segment)
                    if rc != 0:
                        failures += 1
                        if not continue_on_failure:
                            if metric_items and not dry_run:
                                write_metrics_summary(metric_items, run_root / "summary", plan.selection)
                            return rc
                    if rc == 130:
                        raise KeyboardInterrupt
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                print(
                    "scene runtime failed: "
                    f"{scene_first.bundle.manifest.scene.name}/"
                    f"{scene_first.bundle.manifest.scene.variant}: {exc}"
                )
                failures += len(group.trajectories)
                if not dry_run:
                    for trajectory in group.trajectories:
                        evaluation_id = _trajectory_evaluation_id(trajectory)
                        trajectory_dir = run_root / "trajectories" / evaluation_id
                        if trajectory_dir.exists():
                            continue
                        trajectory_dir.mkdir(parents=True)
                        (trajectory_dir / "status.json").write_text(
                            json.dumps(
                                {
                                    "trajectory_id": trajectory.record.trajectory_id,
                                    "evaluation_id": evaluation_id,
                                    "bundle_id": trajectory.bundle.manifest.bundle_id,
                                    "bundle_name": _trajectory_bundle_name(trajectory),
                                    "returncode": 2,
                                    "state": "failed",
                                    "error": str(exc),
                                },
                                ensure_ascii=False,
                                indent=2,
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        row = result_row(trajectory, 2)
                        metric_items.append(row)
                        if dashboard is not None:
                            dashboard.record(row, segment)
                if not continue_on_failure:
                    return 2
            finally:
                session.scene.stop_variant()
    except KeyboardInterrupt:
        if not dry_run and current_trajectory is not None:
            evaluation_id = _trajectory_evaluation_id(current_trajectory)
            trajectory_dir = run_root / "trajectories" / evaluation_id
            if trajectory_dir.exists():
                write_json_atomic(
                    trajectory_dir / "status.json",
                    {
                        "trajectory_id": current_trajectory.record.trajectory_id,
                        "evaluation_id": evaluation_id,
                        "bundle_id": current_trajectory.bundle.manifest.bundle_id,
                        "bundle_name": _trajectory_bundle_name(current_trajectory),
                        "returncode": 130,
                        "state": "interrupted",
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )
        raise
    finally:
        session.close()
        if tunnel_started:
            tunnel_stop(first_config, dry_run)
        if simulator_lock is not None:
            simulator_lock.release()
    if metric_items and not dry_run:
        write_metrics_summary(metric_items, run_root / "summary", plan.selection)
    return 1 if failures else 0


def run_batch(
    job_path: Path,
    runtime_path: Path,
    *,
    dry_run: bool = False,
    validate_only: bool = False,
    plan_only: bool = False,
    selection_override: Any | None = None,
    bundle_names: tuple[str, ...] = (),
    n_traj: int | None = None,
    sample_seed: int = 42,
    task_selection_json: Path | None = None,
    policy_protocol: str | None = None,
    server_uri: str | None = None,
    no_tunnel: bool = False,
    eval_segment: str = "full",
    dashboard: Any | None = None,
    show_live_dashboard: bool = True,
    manipulation_mode: str = "none",
) -> int:
    from benchmark_common.io import write_json_atomic, write_jsonl_atomic
    from benchmark_eval.catalog import (
        build_catalog,
        sample_trajectories_per_task,
        select_trajectories,
        select_tasks_from_json,
    )
    from benchmark_eval.config_builder import load_trajectory_spec
    from benchmark_eval.execution_plan import (
        build_execution_plan,
        execution_plan_dict,
        write_execution_plan,
    )
    from benchmark_eval.job import load_eval_job, load_eval_runtime

    manipulation_mode = validate_manipulation_mode(manipulation_mode)
    validate_manipulation_segment(manipulation_mode, eval_segment)
    job = load_eval_job(job_path)
    runtime = load_eval_runtime(runtime_path)
    runtime.raw["manipulation_mode"] = validate_manipulation_mode(manipulation_mode)
    if eval_segment not in {"full", "grasp", "place"}:
        raise ValueError("eval_segment must be full, grasp or place")
    runtime.raw["evaluation_segment"] = eval_segment
    if task_selection_json is not None and (selection_override is not None or bundle_names):
        raise ValueError(
            "--task-selection-json cannot be combined with --categories, --difficulty or --bundle"
        )
    server = runtime.raw.setdefault("server", {})
    if not isinstance(server, dict):
        raise ValueError("runtime.server must be a mapping")
    if policy_protocol is not None:
        server["protocol"] = policy_protocol
    if server_uri is not None:
        server["websocket_uri"] = server_uri
    if no_tunnel:
        tunnel = runtime.raw.setdefault("tunnel", {})
        if not isinstance(tunnel, dict):
            raise ValueError("runtime.tunnel must be a mapping")
        tunnel["enabled"] = False
    catalog = build_catalog(
        job.input_roots,
        runtime.scene_catalog_root,
        exclude_bundle_globs=job.exclude_bundle_globs,
        bundle_names=bundle_names,
    )
    if task_selection_json is not None:
        from benchmark_eval.job import EvalSelection

        task_selection_json = task_selection_json.expanduser().resolve()
        selection = EvalSelection("difficulty", "all")
        selected = select_tasks_from_json(catalog, task_selection_json, default_n_traj=n_traj, seed=sample_seed)
    else:
        selection = selection_override or job.selection
        selected = select_trajectories(catalog, selection)
    selected_before_sampling = len(selected)
    if n_traj is not None and task_selection_json is None:
        selected = sample_trajectories_per_task(selected, n_traj, seed=sample_seed)
    # Specs are deliberately loaded after selection, but validate every selected
    # spec before creating processes or result directories.
    from benchmark_eval.config_builder import build_effective_eval_config

    for trajectory in selected:
        spec = load_trajectory_spec(trajectory.spec_path)
        build_effective_eval_config(
            runtime,
            trajectory,
            spec,
            runtime.results_root / ".validate" / _trajectory_evaluation_id(trajectory),
        )
    plan = build_execution_plan(selected, selection)
    print(f"discovered trajectories: {len(catalog)}")
    if bundle_names:
        print(f"bundle filter: {', '.join(bundle_names)}")
    if task_selection_json is not None:
        print(f"task selection JSON: {task_selection_json} ({len(selected)} sampled trajectories)")
    print(f"selected trajectories: {len(selected)}")
    if n_traj is not None and task_selection_json is None:
        task_count = len({item.task_id for item in selected})
        print(
            f"task sampling: {selected_before_sampling} candidates -> {len(selected)} trajectories, "
            f"tasks={task_count}, n_traj={n_traj}, seed={sample_seed}"
        )
    print(f"scene groups: {len(plan.groups)}")
    if validate_only:
        print(
            "structural validation passed; USD Stage/dependency validation requires "
            "benchmark_collect/scripts/validate_scene.py under an Isaac Sim/pxr Python"
        )
        return 0

    run_root = runtime.results_root / plan.run_id
    if not dry_run:
        run_root.mkdir(parents=True, exist_ok=False)
        selection_manifest = json.loads(task_selection_json.read_text(encoding="utf-8")) if task_selection_json else {}
        exclusion_file = selection_manifest.get("exclude_trajectory_ids_file")
        dump_yaml(
            {
                "input_roots": [str(path) for path in job.input_roots],
                "exclude_bundle_globs": list(job.exclude_bundle_globs),
                "evaluation": {
                    "dimension": selection.dimension,
                    "target": selection.target,
                    "bundle_names": list(bundle_names),
                    "n_traj": n_traj,
                    "sample_seed": sample_seed if n_traj is not None else None,
                    "task_selection_json": str(task_selection_json) if task_selection_json else None,
                    "segment": eval_segment,
                    "manipulation_mode": runtime.raw["manipulation_mode"],
                    "robot_kind": "x500" if manipulation_mode == "none" else "x500_so100",
                    "task_selection_sha256": (
                        hashlib.sha256(task_selection_json.read_bytes()).hexdigest()
                        if task_selection_json else None
                    ),
                    "excluded_trajectory_ids_sha256": (
                        hashlib.sha256(
                            (task_selection_json.parent / exclusion_file).read_bytes()
                        ).hexdigest()
                        if exclusion_file else None
                    ),
                },
                "server": {
                    "protocol": server.get("protocol", "starvla"),
                    "websocket_uri": server.get("websocket_uri", ""),
                },
            },
            run_root / "eval_config.resolved.yaml",
        )
        write_execution_plan(plan, run_root / "execution_plan.json")
        snapshot = [
            {
                "trajectory_id": item.record.trajectory_id,
                "evaluation_id": _trajectory_evaluation_id(item),
                "task_id": item.task_id,
                "bundle_id": item.bundle.manifest.bundle_id,
                "bundle_name": item.bundle.root.name,
                "scene_name": item.bundle.manifest.scene.name,
                "scene_variant": item.bundle.manifest.scene.variant,
                "difficulty": item.record.difficulty,
                "trajectory_type": item.record.trajectory_type,
                "spec": str(item.spec_path),
            }
            for item in selected
        ]
        write_jsonl_atomic(run_root / "catalog_snapshot.jsonl", snapshot)
    if plan_only:
        print(json.dumps(execution_plan_dict(plan), ensure_ascii=False, indent=2))
        return 0
    from benchmark_eval.runtime.live_dashboard import LiveEvalDashboard

    owned_dashboard = dashboard is None
    if dashboard is None:
        dashboard = LiveEvalDashboard(enabled=show_live_dashboard and not dry_run)
    try:
        rc = run_plan(plan, runtime, run_root, dry_run=dry_run, dashboard=dashboard)
    except KeyboardInterrupt:
        if not dry_run and run_root.exists():
            write_json_atomic(
                run_root / "run_status.json",
                {
                    "run_id": plan.run_id,
                    "returncode": 130,
                    "state": "interrupted",
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
        print("batch evaluation interrupted")
        return 130
    finally:
        if owned_dashboard:
            dashboard.close()
    if not dry_run:
        write_json_atomic(
            run_root / "run_status.json",
            {
                "run_id": plan.run_id,
                "returncode": rc,
                "state": "succeeded" if rc == 0 else "failed",
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description="Run benchmark eval configs in batch.")
    add_manipulation_arguments(parser)
    parser.add_argument(
        "--mode",
        choices=("batch", "single"),
        default="batch",
        help="dispatcher mode; single is handled by scripts/run_benchmark.py",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--runtime-config",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "configs" / "runtime.yaml",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--no-live-dashboard", action="store_true",
        help="disable the fixed terminal summary (enabled by default for batch evaluation)",
    )
    parser.add_argument(
        "--eval-segment", choices=("full", "grasp", "place", "both"), default="full",
        help="evaluate full trajectories, one independent segment, or both segments as separate runs",
    )
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--categories",
        choices=("indoor", "outdoor", "indoor2outdoor", "outdoor2indoor", "all"),
        help="override eval.yaml and select one trajectory category",
    )
    selection_group.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard", "all"),
        help="override eval.yaml and select one difficulty",
    )
    selection_group.add_argument(
        "--task-selection-json",
        type=Path,
        help="sample annotation tasks from a versioned JSON file; per-task n_traj overrides --n-traj",
    )
    parser.add_argument(
        "--n-traj",
        type=int,
        default=None,
        help="sample at most N successfully collected trajectories per annotation task",
    )
    parser.add_argument(
        "--bundle",
        dest="bundle_names",
        action="append",
        nargs="+",
        metavar="BUNDLE",
        help=(
            "restrict evaluation to one or more exact bundle directory names or bundle_ids; "
            "repeat --bundle or separate names with spaces/commas"
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="deterministic per-task sampling seed (default: 42)",
    )
    parser.add_argument(
        "--policy-protocol",
        choices=("starvla", "openpi", "qwenfast"),
        help="override the policy WebSocket protocol from runtime.yaml",
    )
    parser.add_argument(
        "--server-uri",
        help="override server.websocket_uri, for example ws://127.0.0.1:8000",
    )
    parser.add_argument(
        "--no-tunnel",
        action="store_true",
        help="do not start the tunnel from runtime.yaml (for an existing/manual tunnel)",
    )
    parser.add_argument(
        "--legacy-yaml-batch",
        action="store_true",
        help="run the pre-bundle YAML batch format",
    )
    args = parser.parse_args()
    try:
        validate_manipulation_segment(args.manipulation_mode, args.eval_segment)
    except ValueError as exc:
        parser.error(str(exc))
    if args.n_traj is not None and args.n_traj < 1:
        parser.error("--n-traj must be >= 1")
    if args.task_selection_json is not None and args.bundle_names:
        parser.error("--task-selection-json cannot be combined with --bundle")
    if args.legacy_yaml_batch:
        if args.validate_only or args.plan_only or args.task_selection_json is not None or args.eval_segment != "full":
            parser.error("--legacy-yaml-batch cannot be combined with validation/plan modes, task selection JSON or split evaluation")
        return run_legacy_batch(
            args.config, dry_run=args.dry_run, manipulation_mode=args.manipulation_mode
        )
    try:
        from benchmark_eval.job import EvalSelection

        bundle_names: list[str] = []
        for group in args.bundle_names or []:
            for value in group:
                bundle_names.extend(part.strip() for part in value.split(",") if part.strip())
        bundle_names = list(dict.fromkeys(bundle_names))
        if args.bundle_names and not bundle_names:
            parser.error("--bundle requires at least one non-empty bundle name")

        selection_override = None
        if args.categories is not None:
            category_targets = {
                "indoor": "Indoor",
                "outdoor": "Outdoor",
                "indoor2outdoor": "Indoor_to_Outdoor",
                "outdoor2indoor": "Outdoor_to_Indoor",
                "all": "all",
            }
            selection_override = EvalSelection("trajectory_type", category_targets[args.categories])
        elif args.difficulty is not None:
            difficulty_targets = {
                "easy": "Easy",
                "medium": "Medium",
                "hard": "Hard",
                "all": "all",
            }
            selection_override = EvalSelection("difficulty", difficulty_targets[args.difficulty])
        arguments = dict(
            dry_run=args.dry_run,
            validate_only=args.validate_only,
            plan_only=args.plan_only,
            selection_override=selection_override,
            bundle_names=tuple(bundle_names),
            n_traj=args.n_traj,
            sample_seed=args.sample_seed,
            task_selection_json=args.task_selection_json,
            policy_protocol=args.policy_protocol,
            server_uri=args.server_uri,
            no_tunnel=args.no_tunnel,
            show_live_dashboard=not args.no_live_dashboard,
            manipulation_mode=args.manipulation_mode,
        )
        if args.eval_segment == "both":
            from benchmark_eval.runtime.live_dashboard import LiveEvalDashboard

            dashboard = LiveEvalDashboard(
                enabled=not args.no_live_dashboard and not args.dry_run,
                expected_passes=2,
            )
            try:
                grasp_rc = run_batch(args.config, args.runtime_config, **arguments, eval_segment="grasp", dashboard=dashboard)
                place_rc = run_batch(args.config, args.runtime_config, **arguments, eval_segment="place", dashboard=dashboard)
                return grasp_rc or place_rc
            finally:
                dashboard.close()
        return run_batch(
            args.config,
            args.runtime_config,
            **arguments,
            eval_segment=args.eval_segment,
        )
    except KeyboardInterrupt:
        print("batch evaluation interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
