"""Shared opt-in manipulation selection for every evaluation entry point."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any


MANIPULATION_MODES = ("none", "pick", "manip")


class _TaskSelection(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, {"nav": "none", "aerialmanip": "manip"}[values])


def add_manipulation_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--task", choices=("nav", "aerialmanip"), dest="manipulation_mode",
        action=_TaskSelection,
        help="nav: original navigation evaluation; aerialmanip: X500+SO100 pickup and placement",
    )
    group.add_argument(
        "--pick", dest="manipulation_mode", action="store_const", const="pick",
        help="use X500+SO100 with assisted CuRobo pickup; keep carrying at the place gate",
    )
    group.add_argument(
        "--manip", dest="manipulation_mode", action="store_const", const="manip",
        help="use X500+SO100 with CuRobo pickup and placement",
    )
    parser.set_defaults(manipulation_mode="none")


def validate_manipulation_mode(mode: Any) -> str:
    if mode not in MANIPULATION_MODES:
        raise ValueError("manipulation_mode must be one of: none, pick, manip")
    return str(mode)


def validate_manipulation_segment(mode: str, segment: str) -> None:
    if mode != "none" and segment in {"place", "both", "place_segment"}:
        raise ValueError(
            "--pick/--manip requires full or grasp evaluation; a fresh X500 stage has no carried object for place-only evaluation"
        )


def apply_manipulation_mode(config: dict[str, Any], mode: str | None = None) -> None:
    """Export the same explicit mode to the simulator, client and snapshots.

    Assisted modes retain the runtime's navigation transport. Only the robot
    and manipulation ownership change. No source YAML is changed.
    """
    selected = validate_manipulation_mode(
        config.get("manipulation_mode", "none") if mode is None else mode
    )
    robot_kind = "x500_so100"
    config["manipulation_mode"] = selected
    config["robot_kind"] = robot_kind
    if selected != "none":
        manipulation = config.setdefault("manipulation", {})
        if not isinstance(manipulation, dict):
            raise ValueError("manipulation must be a mapping")
        manipulation['execution_mode'] = 'assisted'
        config.setdefault('collision_guard', {})['enabled'] = False
        timeout = manipulation.get("operation_timeout_s", 3600.0)
        if isinstance(timeout, bool):
            raise ValueError("manipulation.operation_timeout_s must be finite and > 0")
        timeout = float(timeout)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("manipulation.operation_timeout_s must be finite and > 0")
        manipulation["operation_timeout_s"] = timeout
        loop = config.setdefault("loop", {})
        navigation_timeout = float(manipulation.setdefault(
            "navigation_timeout_s", loop.get("timeout_s", config.get("client", {}).get("timeout_s", 960.0))
        ))
        if not math.isfinite(navigation_timeout) or navigation_timeout < 0:
            raise ValueError("manipulation.navigation_timeout_s must be finite and >= 0")
        # Zero retains the existing unlimited outer timeout. Otherwise retain
        # the original navigation allowance plus each serial operation budget.
        loop["timeout_s"] = (
            navigation_timeout + (1 if selected == "pick" else 2) * timeout
            if navigation_timeout else 0.0
        )
    environment = {
        "BENCHMARK_EVAL_MANIPULATION_MODE": selected,
        "BENCHMARK_EVAL_ROBOT_KIND": robot_kind,
        "DATA_COLLECT_ROBOT": robot_kind,
    }
    if selected != "none":
        environment['BENCHMARK_EVAL_MANIPULATION_EXECUTION_MODE'] = 'assisted'
        environment['BENCHMARK_DIRECT_PD_COLLISION_GUARD'] = 0
        environment["BENCHMARK_EVAL_MANIPULATION_TIMEOUT_S"] = timeout
        # Keep the physical controller reference distinct from its measured
        # state topic; EGO/VLA use actual task-front state, not their own plan.
        environment["VISUALFM_EGO_ODOM_TOPIC"] = "/drone_0_visual_slam/odom"
    config.setdefault("common_env", {}).update(environment)
    for section in ("simulator", "planner", "pose_init", "loop"):
        config.setdefault(section, {}).setdefault("env", {}).update(environment)


def bind_manipulation_runtime(config: dict[str, Any], results_dir: Path) -> None:
    """Bind trajectory-owned operation mailboxes without issuing any request."""
    if config.get("manipulation_mode", "none") == "none":
        return
    mailbox = {
        "BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE": str(results_dir / "runtime" / "manipulation_request.json"),
        "BENCHMARK_EVAL_MANIPULATION_RESPONSE_FILE": str(results_dir / "runtime" / "manipulation_response.json"),
    }
    config.setdefault("common_env", {}).update(mailbox)
    for section in ("simulator", "planner", "pose_init", "loop"):
        config.setdefault(section, {}).setdefault("env", {}).update(mailbox)
    # The target identity is internal scene setup. Place Position is a metric
    # reference only; neither is sent as an external CuRobo business argument.
    loop_env = config["loop"]["env"]
    binding = {
        "STARVLA_GRASP_SCENE_OBJECT_NAME": loop_env.get("STARVLA_GRASP_SCENE_OBJECT_NAME", ""),
        "BENCHMARK_EVAL_PLACE_POSITION": loop_env.get("BENCHMARK_EVAL_PLACE_POSITION", ""),
    }
    config["common_env"].update(binding)
    config["simulator"]["env"].update(binding)
