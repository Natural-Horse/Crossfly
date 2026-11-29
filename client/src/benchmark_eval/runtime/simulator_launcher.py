"""Launch the benchmark Isaac/ROS stack without legacy collection scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import threading
from typing import Any

from benchmark_eval.infrastructure.stack_manager import EvaluationStack


STACK_ENV_PREFIXES = (
    "BENCHMARK_",
    "EGO_",
    "X500_",
    "GOAL_",
    "PLY_",
    "PUB_",
    "ROS_",
    "SCENE_",
    "STARVLA_",
    "VISUALFM_",
    "X500_",
    "DATA_COLLECT_",
)


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required")
    return value


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _stack_environment() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key.startswith(STACK_ENV_PREFIXES)
    }


def build_stack_config() -> dict[str, Any]:
    project_root = Path(_required_env("BENCHMARK_PROJECT_ROOT")).expanduser().resolve()
    scene_usda = Path(_required_env("SCENE_USDA_OVERRIDE")).expanduser().resolve()
    output_root = Path(_required_env("BENCHMARK_EVAL_STACK_ROOT")).expanduser().resolve()
    ply_path = Path(
        os.environ.get("BENCHMARK_PLY_PATH", str(scene_usda.parent / "3dgs.ply"))
    ).expanduser().resolve()
    env = _stack_environment()
    # Eval starts the PLY publisher as run/scene infrastructure before the
    # trajectory-scoped GridMap. Publish the immutable cloud eagerly and rely
    # on ROS latching; planner readiness later verifies the inflated map.
    env["PLY_SUBSCRIBER_TIMEOUT"] = "0"
    env["PLY_ODOM_TIMEOUT"] = "0"
    env["PLY_POST_ODOM_DELAY"] = "0"
    env["PLY_MAP_READY_TOPIC"] = ""
    # Match the collection profile; publishing the full ~24.5M Gaussian cloud
    # makes GridMap startup needlessly slow and memory-heavy.
    env.setdefault("PLY_MAX_POINTS", "2000000")
    # GridMap's output isn't latched. Keep refreshing the static input so the
    # policy client's later occupancy subscription receives a fresh map after
    # the planner readiness probe disconnects.
    env.setdefault("PLY_PUBLISH_RATE", "1")
    scope = os.environ.get("BENCHMARK_SIMULATOR_SCOPE", "all").strip().lower()
    if scope not in {"all", "infra", "stage"}:
        raise ValueError(
            "BENCHMARK_SIMULATOR_SCOPE must be one of: all, infra, stage"
        )
    infra_enabled = scope in {"all", "infra"}
    stage_enabled = scope in {"all", "stage"}
    config = {
        "vars": {
            "project_root": str(project_root),
            "collect_python": os.environ.get("BENCHMARK_STACK_PYTHON", os.sys.executable),
        },
        "annotation": {
            "output_root": str(output_root),
            "scene_usda": str(scene_usda),
            "camera_frame_skip": int(os.environ.get("VISUALFM_DATA_CAMERA_FRAME_SKIP", "0")),
            # Match backend/load_stage_isaacsim.sh's explicit camera
            # asset setting; the Kit runtime receives this verbatim.
            "camera_asset_path": os.environ.get("VISUALFM_DATA_CAMERA_USD", "").strip(),
            "camera_rig_name": os.environ.get("VISUALFM_DATA_CAMERA_NAME", "X500CameraRig").strip(),
            "camera_translate": os.environ.get("VISUALFM_DATA_CAMERA_TRANSLATE", "0.0,0.0,0.0"),
            "camera_rotate": os.environ.get("VISUALFM_DATA_CAMERA_ROTATE", "0.0,0.0,0.0"),
            "isaacsim_container": os.environ.get("BENCHMARK_ISAACSIM_CONTAINER", "isaac-sim"),
            "container_project_root": os.environ.get(
                "BENCHMARK_CONTAINER_PROJECT_ROOT", "/workspace/CrossFly"
            ),
            "socket_port": int(os.environ.get("BENCHMARK_ISAACSIM_SOCKET_PORT", "8226")),
        },
        "loop": {
            "ros_domain_id": int(os.environ.get("ROS_DOMAIN_ID", "38")),
            "env": env,
            "stack": {
                "enabled": True,
                "stage": {
                    "enabled": stage_enabled,
                    "headless": _env_bool("BENCHMARK_ISAACSIM_HEADLESS", False),
                    "container": os.environ.get("BENCHMARK_ISAACSIM_CONTAINER", "isaac-sim"),
                    "container_project_root": os.environ.get(
                        "BENCHMARK_CONTAINER_PROJECT_ROOT", "/workspace/CrossFly"
                    ),
                    "socket_port": int(os.environ.get("BENCHMARK_ISAACSIM_SOCKET_PORT", "8226")),
                    "socket_ready_timeout_s": float(
                        os.environ.get("BENCHMARK_ISAACSIM_SOCKET_READY_TIMEOUT_S", "120")
                    ),
                    "socket_timeout_s": float(os.environ.get("BENCHMARK_ISAACSIM_SOCKET_TIMEOUT_S", "30")),
                    "stop_app_on_exit": _env_bool("BENCHMARK_ISAACSIM_STOP_APP_ON_EXIT", False),
                    "ready_timeout_s": float(os.environ.get("BENCHMARK_STAGE_READY_TIMEOUT_S", "180")),
                    "physics_ready_timeout_s": float(
                        os.environ.get("BENCHMARK_STAGE_PHYSICS_READY_TIMEOUT_S", "60")
                    ),
                    "physics_ready_retries": int(
                        os.environ.get("BENCHMARK_STAGE_PHYSICS_READY_RETRIES", "1")
                    ),
                    "play_timeline": True,
                },
                "roscore": {
                    "enabled": infra_enabled,
                    "command": ["roscore"],
                    "ready_timeout_s": float(os.environ.get("BENCHMARK_ROSCORE_READY_TIMEOUT_S", "30")),
                },
                "bridge": {
                    "enabled": infra_enabled,
                    "container": os.environ.get("BENCHMARK_ROS1_BRIDGE_CONTAINER", "benchmark-ros1-bridge"),
                    "command": [str(project_root / "scripts/launch_ros1_bridge.sh")],
                    "workdir": str(project_root),
                    "startup_wait_s": float(os.environ.get("BENCHMARK_BRIDGE_STARTUP_WAIT_S", "5")),
                },
                "ply": {
                    "enabled": infra_enabled,
                    # Eval owns one static map publisher per resolved PLY.
                    # ``EvaluationStack`` otherwise defaults PLY to trajectory
                    # scope and its top-level start() deliberately skips it,
                    # leaving direct-PD GridMap alive but without /ply_points.
                    "scope": "collection",
                    "path": str(ply_path),
                    "ready_timeout_s": float(os.environ.get("BENCHMARK_PLY_READY_TIMEOUT_S", "180")),
                    "post_ready_delay_s": float(os.environ.get("PLY_POST_READY_DELAY", "5")),
                },
                # RViz is owned by benchmark_eval.runtime.runner so it can be
                # enabled independently and always uses front_camera_only.rviz.
                "rviz": {"enabled": False},
            },
        },
    }
    from benchmark_eval.runtime.x500_stack import configure_x500_stack
    configure_x500_stack(config, dict(os.environ))
    return config


def _write_ready(path: Path, scene_usda: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {"status": "ready", "scene_usda": scene_usda},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    ready_file = Path(_required_env("BENCHMARK_SIM_READY_FILE")).expanduser().resolve()
    ready_file.unlink(missing_ok=True)
    config = build_stack_config()
    dry_run = _env_bool("BENCHMARK_SIMULATOR_DRY_RUN", False)
    stack = EvaluationStack(config, dry_run=dry_run)
    stop_event = threading.Event()

    def request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    exit_code = 0
    try:
        stack.start()
        if dry_run:
            active = [
                name
                for name, enabled in (
                    ("stage", config["loop"]["stack"]["stage"]["enabled"]),
                    ("roscore", config["loop"]["stack"]["roscore"]["enabled"]),
                    ("bridge", config["loop"]["stack"]["bridge"]["enabled"]),
                    ("ply", config["loop"]["stack"]["ply"]["enabled"]),
                )
                if enabled
            ]
            print("scene stack: " + " ".join(active))
            return 0

        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, request_stop)
        _write_ready(ready_file, str(config["annotation"]["scene_usda"]))
        print(f"benchmark eval simulator stack ready: {ready_file}")
        while not stop_event.wait(1):
            for process in stack.processes.processes.copy():
                stack.processes.require_alive(process)
    finally:
        ready_file.unlink(missing_ok=True)
        try:
            stage = config['loop']['stack']['stage']
            environment = config['loop']['env']
            if (not dry_run and stage['enabled']
                    and _env_bool('BENCHMARK_EVAL_RECORD_VIDEO', False)
                    and environment.get('BENCHMARK_EVAL_MANIPULATION_MODE', 'none') != 'none'):
                from benchmark_eval.runtime.runner import finish_trajectory_video
                runtime = Path(environment['VISUALFM_MODEL_STATE_FILE']).parent
                request = Path(environment['BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE'])
                # The normal caller already finalized before signalling this
                # owned stack. Startup failures reach this path directly.
                exit_code = finish_trajectory_video(config, request.parent.parent, exit_code)
        finally:
            stack.stop()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
