"""Host-side wiring for the opt-in X500 manipulation stack."""
from __future__ import annotations

import os
import json
import math
from pathlib import Path
from typing import Any

from benchmark_eval.runtime.x500_video_recording import video_enabled, video_output_paths
from benchmark_eval.client.manipulation_service import tcp_coordinates


def configure_x500_stack(config: dict[str, Any], environment: dict[str, str]) -> None:
    mode = environment.get("BENCHMARK_EVAL_MANIPULATION_MODE", "none")
    component_scope = environment.get('BENCHMARK_EVAL_COMPONENT_SCOPE', '')
    raw_offset = environment.get('BENCHMARK_EVAL_COMPONENT_TARGET_INITIAL_OFFSET_WORLD_M', '0,0,0')
    target_offset = tcp_coordinates([float(value) for value in raw_offset.split(',')])
    if any(target_offset) and (mode == 'none' or component_scope not in {'pick_only', 'pick_carry_place'}):
        raise ValueError('nonzero target initialization offset is permitted only in explicit component tests')
    if mode == "none":
        return
    if mode not in {"pick", "manip"}:
        raise ValueError(f"unknown manipulation mode: {mode}")
    execution_mode = environment.get("BENCHMARK_EVAL_MANIPULATION_EXECUTION_MODE", "assisted")
    if execution_mode not in {"assisted", "physical"}:
        raise ValueError(f"unknown X500 manipulation execution mode: {execution_mode}")
    project = Path(config["vars"]["project_root"]).resolve()
    backend = Path(environment.get("BENCHMARK_EVAL_X500_ROOT", str(project))).resolve()
    container = Path(config["annotation"]["container_project_root"])
    backend_container = Path(environment.get("BENCHMARK_EVAL_X500_CONTAINER_ROOT", str(container)))
    required = (
        "backend/x500_hover_controller.py",
        "backend/x500_eval_manipulation.py",
        "backend/x500_eval_assisted_manipulation.py",
        "backend/x500_curobo_plan.py",
        "assets/x500_so100/usd/official_x500_so100_aerial_manipulator.usd",
    )
    for relative in required:
        if not (backend / relative).is_file():
            raise FileNotFoundError(f"X500 backend is incomplete: {backend / relative}")
    env = config["loop"]["env"]
    env.update({
        "DATA_COLLECT_ROBOT": "x500_so100",
        "BENCHMARK_EVAL_X500_ROOT": str(backend),
        "BENCHMARK_EVAL_X500_CONTAINER_ROOT": str(backend_container),
        "ENABLE_REAL_MESH_COLLISION": "0" if execution_mode == "assisted" else "1",
        "BENCHMARK_EVAL_MANIPULATION_EXECUTION_MODE": execution_mode,
        "X500_CUROBO_PYTHON": environment.get(
            "X500_CUROBO_PYTHON",
            str(backend_container / "backend/runtime/x500_integration/curobo_environment/venv/bin/python"),
        ),
    })
    if environment.get("X500_CUROBO_URL"):
        env["X500_CUROBO_URL"] = environment["X500_CUROBO_URL"]
    state = Path(env.get("VISUALFM_MODEL_STATE_FILE", ""))
    if not state.is_absolute():
        raise ValueError("X500 evaluation requires an absolute model-state file")
    runtime_root = state.parent

    def container_path(value: str | Path) -> str:
        path = Path(value).resolve()
        try:
            return str(container / path.relative_to(project))
        except ValueError as exc:
            raise ValueError(f"evaluation runtime path must stay inside the project: {path}") from exc

    request = environment.get("BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE", str(runtime_root / "manipulation_request.json"))
    response = environment.get("BENCHMARK_EVAL_MANIPULATION_RESPONSE_FILE", str(runtime_root / "manipulation_response.json"))
    object_roots = json.loads(environment.get("BENCHMARK_EVAL_SCENE_OBJECT_ROOTS", "[]"))
    if (not isinstance(object_roots, list) or not object_roots
            or any(not isinstance(root, str) or not root.startswith("/") for root in object_roots)):
        raise ValueError("X500 evaluation requires scene catalog object_roots for visual isolation")
    stage = config["loop"]["stack"]["stage"]
    stage["runtime_script"] = str(container / "src/benchmark_eval/runtime/isaacsim_x500_runtime.py")
    stage["runtime_config"] = {
        "source_ready_prim": "/World",
        "robot_kind": "x500_so100",
        "robot_path": "/World/X500SO100",
        "backend_project_root": str(backend_container),
        "source_scene": container_path(config["annotation"]["scene_usda"]),
        "depth_mode": environment.get("X500_DEPTH_MODE", "off"),
        "depth_expected_base_camera_usd": json.loads(environment["X500_DEPTH_BASE_CAMERA_USD_JSON"]) if environment.get("X500_DEPTH_MODE", "off") == "aligned_rgb" else None,
        "record_supervision": environment.get("X500_RECORD_SUPERVISION", "0") == "1",
        "supervision_training_camera": json.loads(environment["X500_T_TRAINING_BODY_CAMERA_JSON"]) if environment.get("X500_RECORD_SUPERVISION", "0") == "1" else None,
        "demo_rigid_rear_views": environment.get("BENCHMARK_EVAL_DEMO_RIGID_REAR_VIEWS", "0") == "1",
        "object_roots": object_roots,
        "isolation_id": str(request),
        "target_name": environment.get("STARVLA_GRASP_SCENE_OBJECT_NAME", ""),
        "place_position_reference": environment.get("BENCHMARK_EVAL_PLACE_POSITION", ""),
        "manipulation_mode": mode,
        "execution_mode": execution_mode,
        "manipulation_request_file": container_path(request),
        "manipulation_response_file": container_path(response),
        "tcp_frame": "base_link" if environment.get("X500_FIXED_BASE_GRASP", "0") == "1" else "world",
        "fixed_base_grasp": environment.get("X500_FIXED_BASE_GRASP", "0") == "1",
        "relative_approach_mode": environment.get("X500_RELATIVE_APPROACH_MODE", "fixed_base"),
        "tcp_units": "m",
        "collision_radius_m": float(environment.get("X500_COLLISION_RADIUS", "0.4")),
        "camera_translate": environment.get("X500_EVAL_CAMERA_TRANSLATE", "-0.24,0.0,0.04"),
        "camera_rotate": environment.get("X500_EVAL_CAMERA_ROTATE", "0.0,0.0,180.0"),
        # This is a virtual observation rig, outside the original X500 URDF.
        # Keep its render cameras but do not add sensor-asset rigid bodies/mass.
        "strip_sensor_dynamics": True,
        "enable_real_mesh_collision": "0" if execution_mode == "assisted" else "1",
        "component_scope": component_scope,
        "component_target_initial_offset_world_m": target_offset,
        "unconditional_grasp_tcp": video_enabled(environment.get("X500_GRASP_UNCONDITIONAL_TCP", "0")),
        "unconditional_grasp_bbox_half_m": float(
            environment.get("X500_GRASP_UNCONDITIONAL_BBOX_HALF_M", "0.023")),
        "relax_grasp_collision": video_enabled(environment.get("X500_GRASP_RELAX_COLLISION", "0")),
    }
    if (not math.isfinite(stage["runtime_config"]["unconditional_grasp_bbox_half_m"])
            or stage["runtime_config"]["unconditional_grasp_bbox_half_m"] <= 0):
        raise ValueError("X500_GRASP_UNCONDITIONAL_BBOX_HALF_M must be finite and positive")
    record_video = video_enabled(environment.get("BENCHMARK_EVAL_RECORD_VIDEO", "0"))
    record_rgb = video_enabled(environment.get("BENCHMARK_EVAL_RECORD_RGB", "0"))
    rgb_interval_s = float(environment.get("BENCHMARK_EVAL_RECORD_RGB_INTERVAL_S", ".2"))
    if not math.isfinite(rgb_interval_s) or rgb_interval_s <= 0:
        raise ValueError("Raw RGB sampling interval must be finite and positive")
    if record_rgb and not record_video:
        raise ValueError("Raw RGB capture requires independent video recording to be enabled")
    stage["runtime_config"]["record_video"] = record_video
    stage["runtime_config"]["record_rgb"] = record_rgb
    stage["runtime_config"]["record_rgb_interval_s"] = rgb_interval_s
    if record_video:
        host_output, container_output = video_output_paths(project, container, runtime_root, environment)
        stage["runtime_config"]["record_video_output_dir"] = str(container_output)
        stage["runtime_config"]["record_video_output_owner"] = {"uid": os.getuid(), "gid": os.getgid()}
        env["BENCHMARK_EVAL_RECORD_VIDEO"] = "1"
        env["BENCHMARK_EVAL_RECORD_VIDEO_OUTPUT_DIR"] = str(host_output)
        for name in ("BENCHMARK_EVAL_VIDEO_HOST_ROOT", "BENCHMARK_EVAL_VIDEO_CONTAINER_ROOT"):
            if name in environment:
                env[name] = environment[name]
    relative_navigation = environment.get("X500_RELATIVE_NAVIGATION", "0") == "1"
    if relative_navigation:
        if execution_mode != 'assisted':
            raise ValueError('Relative teleport navigation requires explicit assisted execution')
        config['loop']['stack']['ply']['enabled'] = False
        stage['runtime_config']['relative_navigation'] = {
            'mode': 'teleport',
            'T_base_training_body': json.loads(environment['X500_RELATIVE_NAVIGATION_CALIBRATION_JSON']),
            'request_file': container_path(environment.get('X500_NAVIGATION_REQUEST_FILE', runtime_root / 'navigation_request.json')),
            'response_file': container_path(environment.get('X500_NAVIGATION_RESPONSE_FILE', runtime_root / 'navigation_response.json')),
            'timeout_s': float(environment.get('X500_NAVIGATION_TIMEOUT_S', '30')),
        }
    config["loop"]["stack"]["x500_planner"] = {
        "enabled": stage["enabled"],
        "ready_file": str(runtime_root / "x500_grasp_response.json"),
        "command": [
            str(config["vars"]["collect_python"]), "-m", "benchmark_eval.runtime.x500_planner_service",
            "--project-root", str(project), "--backend-root", str(backend),
            "--container-project-root", str(container), "--container-backend-root", str(backend_container),
            "--model-state-file", str(state),
            "--container", str(stage["container"]),
            "--planner-python", env["X500_CUROBO_PYTHON"],
        ],
    }
    if relative_navigation:
        config['loop']['stack']['x500_planner']['command'].append('--arm-only')
