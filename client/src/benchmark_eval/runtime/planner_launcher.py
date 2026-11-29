"""Own the trajectory-scoped EGO planner or direct-PD odometry process."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import Any

from benchmark_eval.infrastructure.process_manager import ProcessManager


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


def _initial_pose() -> tuple[float, float, float, float]:
    parts = [
        item.strip()
        for item in _required_env("BENCHMARK_EVAL_INITIAL_POSE").replace(";", ",").split(",")
        if item.strip()
    ]
    if len(parts) != 4:
        raise ValueError("BENCHMARK_EVAL_INITIAL_POSE must contain x,y,z,yaw_rad")
    return tuple(float(item) for item in parts)  # type: ignore[return-value]


def _topic_has_subscriber(topic: str) -> bool:
    try:
        result = subprocess.run(
            ["rostopic", "info", topic],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    _, separator, subscribers = result.stdout.partition("Subscribers:")
    return bool(separator and subscribers.strip() and "* None" not in subscribers)


def _topic_has_message(topic: str) -> bool:
    try:
        result = subprocess.run(
            ["rostopic", "echo", "-n", "1", topic],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _wait_ready(
    manager: ProcessManager,
    process: Any,
    stop_event: threading.Event,
    *,
    use_ego: bool,
    map_only: bool = False,
) -> None:
    goal_topic = os.environ.get(
        "STARVLA_LOCAL_GOAL_TOPIC", "/drone_0_ego_planner_node/local_goal"
    )
    odom_topic = os.environ.get("STARVLA_ODOM_TOPIC", "/drone_0_x500/odom")
    timeout_s = max(float(os.environ.get("BENCHMARK_EGO_READY_TIMEOUT_S", "90")), 0.0)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise InterruptedError("trajectory planner was asked to stop during readiness")
        manager.require_alive(process)
        ready = _topic_has_message(odom_topic)
        if use_ego:
            ready = ready and _topic_has_subscriber(goal_topic)
        if map_only and ready:
            # PointCloud2 is published only while it has a subscriber.  This
            # probe both verifies that GridMap is alive and starts its output
            # before the policy client is launched.
            map_topic = os.environ.get(
                "BENCHMARK_EGO_MAP_TOPIC",
                "/drone_0_ego_planner_node/grid_map/occupancy_inflate",
            )
            ready = _topic_has_message(map_topic)
        if ready:
            print(
                f"trajectory planner ready: mode={'ego' if use_ego else 'direct_pd'} "
                f"odom_topic={odom_topic}"
            )
            return
        time.sleep(1)
    raise TimeoutError(f"trajectory planner readiness timed out after {timeout_s:.1f}s")


def _write_ready(path: Path, use_ego: bool, pose: tuple[float, float, float, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {"status": "ready", "mode": "ego" if use_ego else "direct_pd", "initial_pose": list(pose)},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    project_root = Path(_required_env("BENCHMARK_PROJECT_ROOT")).expanduser().resolve()
    runtime_root = Path(_required_env("BENCHMARK_PLANNER_RUNTIME_ROOT")).expanduser().resolve()
    ready_file = Path(_required_env("BENCHMARK_PLANNER_READY_FILE")).expanduser().resolve()
    pose = _initial_pose()
    use_ego = _env_bool("BENCHMARK_EVAL_USE_EGO", True) and not _env_bool(
        "BENCHMARK_EVAL_TRANSPORT_TO_WAYPOINT", False
    )
    map_only = (not use_ego) and _env_bool("EGO_MAP_ONLY", False)
    manager = ProcessManager(runtime_root / "logs", {})
    stop_event = threading.Event()

    def request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    ready_file.unlink(missing_ok=True)
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, request_stop)
    try:
        if use_ego:
            ego_script = Path(
                os.environ.get("BENCHMARK_EGO_SCRIPT", str(project_root / "backend/ego.sh"))
            ).expanduser().resolve()
            if not ego_script.is_file():
                raise FileNotFoundError(f"EGO launcher not found: {ego_script}")
            command = [
                str(ego_script),
                str(pose[0]), str(pose[1]), str(pose[2]),
                "0.0", "0.0", "0.0", str(pose[3]),
            ]
            process = manager.start(
                "ego_planner",
                command,
                workdir=str(ego_script.parent),
                startup_wait_s=float(os.environ.get("BENCHMARK_EGO_STARTUP_WAIT_S", "8")),
            )
        elif map_only:
            ego_script = Path(
                os.environ.get("BENCHMARK_EGO_SCRIPT", str(project_root / "backend/ego.sh"))
            ).expanduser().resolve()
            if not ego_script.is_file():
                raise FileNotFoundError(f"EGO map-only launcher not found: {ego_script}")
            command = [
                str(ego_script),
                str(pose[0]), str(pose[1]), str(pose[2]),
                "0.0", "0.0", "0.0", str(pose[3]),
            ]
            process = manager.start(
                "ego_map_only",
                command,
                workdir=str(ego_script.parent),
                startup_wait_s=float(os.environ.get("BENCHMARK_EGO_STARTUP_WAIT_S", "8")),
            )
        else:
            backend_dir = project_root / "backend"
            odom_script = backend_dir / "x500_model_odom_publisher.py"
            if not odom_script.is_file():
                raise FileNotFoundError(f"Direct-PD odom publisher not found: {odom_script}")
            process = manager.start(
                "x500_model_odom",
                [os.environ.get("BENCHMARK_STACK_PYTHON", os.sys.executable), str(odom_script)],
                workdir=str(backend_dir),
                startup_wait_s=1.0,
            )
        _wait_ready(manager, process, stop_event, use_ego=use_ego, map_only=map_only)
        _write_ready(ready_file, use_ego, pose)
        while not stop_event.wait(1):
            manager.require_alive(process)
    finally:
        ready_file.unlink(missing_ok=True)
        manager.stop_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
