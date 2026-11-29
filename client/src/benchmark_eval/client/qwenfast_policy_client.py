"""Automated benchmark client for the CrossFly QwenFast router protocol."""

from __future__ import annotations

import asyncio
from collections import deque
import csv
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import rospy

from benchmark_eval.client.automated_policy_client import AutomatedPolicyClient
from benchmark_eval.client.rgb_frame_orchestration import parse_rgb_frame_plan, select_rgb_frames
from benchmark_eval.client.success_criteria import evaluate_interaction_readiness
from benchmark_eval.client.two_segment_input import split_two_segment_instruction


PROTOCOL = "qwenfast_deal_router_v1"
SUPPORTED_WIRE_PROTOCOLS = frozenset({
    PROTOCOL,
    "crossfly_qwenoft_router_v1",
    "crossfly_qwenfast_token_v1",
    "crossfly_qwenpi_token_v1",
    "crossfly_qwengr00t_token_v1",
})
MAX_HISTORY_FRAMES = 2
TASK_ANNOTATION = re.compile(r"(.*?)\s*Catch:\s*(.*?)\.\s*(?:Place|Put):\s*(.*)$", re.IGNORECASE)
PICK_OBJECT = re.compile(r"\b(?:pick\s+up|pickup|grasp|grab)\s+(?:the|a|an)\s+([^,.!?]+)", re.IGNORECASE)
PLACE_LOCATION = re.compile(
    r"\b(?:to|at|on|towards?)\s+(?:the|a|an)\s+(.+?)(?=\s*(?:,?\s*(?:and|then)\s+place\b|[.!?]|$))",
    re.IGNORECASE,
)
PLACE_APPROACH = re.compile(
    r"\b(?:fly|move|go|navigate|head)\s+(?:forward\s+)?(?:to|towards?|near)\s+"
    r"(?:(?:the|a|an)\s+)?(.+?)(?=\s*(?:,?\s*(?:and|then)\s+place\b|[,.!?]|$))",
    re.IGNORECASE,
)
PLACE_DIRECT_APPROACH = re.compile(
    r"\bapproach\s+(?:(?:the|a|an)\s+)?(.+?)(?=\s*(?:,?\s*(?:and|then)\s+place\b|[,.!?]|$))",
    re.IGNORECASE,
)
GENERIC_TARGETS = {"", "object", "target", "target object", "target location"}
DEFAULT_ACTION_DEDUP_DELTA = (0.005,) * 6


from benchmark_eval.client.keyframe_history import _distinct_action_indices


def _concrete_grasp_name(instruction: str, scene_object_name: str) -> str:
    """Resolve a pickup target when the instruction says "pick it up"."""
    picked = PICK_OBJECT.search(instruction)
    if picked:
        return picked.group(1).strip()
    scene_name = scene_object_name.strip().replace("_", " ")
    if scene_name.casefold() not in GENERIC_TARGETS:
        return scene_name
    approached = PLACE_APPROACH.search(instruction) or PLACE_DIRECT_APPROACH.search(instruction)
    return approached.group(1).strip() if approached else ""


class QwenFastPolicyClient(AutomatedPolicyClient):
    """Send QwenFast tasks with keyframes or action-aligned step history."""

    def __init__(self) -> None:
        super().__init__()
        if self.policy_protocol != "qwenfast":
            raise ValueError("QwenFastPolicyClient requires BENCHMARK_POLICY_PROTOCOL=qwenfast")
        self.wire_protocol = os.environ.get("QWENFAST_WIRE_PROTOCOL", PROTOCOL).strip()
        if self.wire_protocol not in SUPPORTED_WIRE_PROTOCOLS:
            raise ValueError(f"Unsupported QwenFast wire protocol: {self.wire_protocol!r}")
        include_subtask = os.environ.get("QWENFAST_INCLUDE_SUBTASK", "1").strip().lower()
        if include_subtask not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
            raise ValueError("QWENFAST_INCLUDE_SUBTASK must be a boolean")
        self.include_subtask = include_subtask in {"1", "true", "yes", "on"}
        self.prompt_template = os.environ.get("QWENFAST_PROMPT_TEMPLATE", "")
        if not self.include_subtask and any(
            marker in self.prompt_template.lower()
            for marker in ("{subtask}", "<|subtask|>", "subtask_text")
        ):
            raise ValueError("QWENFAST_INCLUDE_SUBTASK=0 but prompt template contains subtask input/output markers")
        self.image_input_mode = os.environ.get("QWENFAST_IMAGE_INPUT_MODE", "keyframes").strip().lower()
        if self.image_input_mode not in {"openfly", "orchestration", "server_contract", "keyframes", "step_history", "segment_start_history"}:
            raise ValueError("QWENFAST_IMAGE_INPUT_MODE must be openfly, orchestration, server_contract, keyframes, step_history or segment_start_history")
        raw_frame_plan = os.environ.get("QWENFAST_RGB_ORCHESTRATION", "")
        if self.image_input_mode == "orchestration" and not raw_frame_plan:
            raise ValueError("QWENFAST_RGB_ORCHESTRATION is required in orchestration mode")
        self.rgb_frame_plan = (
            parse_rgb_frame_plan(json.loads(raw_frame_plan))
            if raw_frame_plan and self.image_input_mode == "orchestration" else None
        )
        self.rgb_frame_identity: tuple[str, ...] = ()
        self.history_offset_steps = int(os.environ.get("QWENFAST_HISTORY_OFFSET_STEPS", "20"))
        if self.history_offset_steps < 1:
            raise ValueError("QWENFAST_HISTORY_OFFSET_STEPS must be >= 1")
        self.step_rgb_timeout_s = float(os.environ.get("QWENFAST_STEP_RGB_TIMEOUT_S", "2.0"))
        if not math.isfinite(self.step_rgb_timeout_s) or self.step_rgb_timeout_s <= 0.0:
            raise ValueError("QWENFAST_STEP_RGB_TIMEOUT_S must be finite and > 0")
        self.no_motion_timeout_s = float(os.environ.get("QWENFAST_NO_MOTION_TIMEOUT_S", "0"))
        self.no_motion_position_m = float(os.environ.get("QWENFAST_NO_MOTION_POSITION_M", "0.05"))
        self.no_motion_yaw_rad = float(os.environ.get("QWENFAST_NO_MOTION_YAW_RAD", "0.05"))
        self.rgb_retry_limit = int(os.environ.get("QWENFAST_RGB_RETRY_LIMIT", "3"))
        if any(
            not math.isfinite(value) or value < 0
            for value in (self.no_motion_timeout_s,)
        ) or any(
            not math.isfinite(value) or value <= 0
            for value in (self.no_motion_position_m, self.no_motion_yaw_rad)
        ):
            raise ValueError("QwenFast motion watchdog limits must be nonnegative and finite")
        if self.rgb_retry_limit < 1:
            raise ValueError("QWENFAST_RGB_RETRY_LIMIT must be >= 1")
        self.response_motion_reference: np.ndarray | None = None
        self.response_motion_started_at = 0.0
        self.response_motion_waiting = False
        self.rgb_recovery_active = False
        self.step_rgb_missing = False
        self.qwenfast_recovered_rgb = False
        self.rgb_retry_key: tuple[str, int] | None = None
        self.rgb_retry_count = 0
        self.rgb_wait_started_at = 0.0
        self.last_retry_context: dict[str, Any] | None = None
        self.sr_excluded = False
        self.failure_details: dict[str, Any] | None = None
        self.action_dedup_enabled = os.environ.get("QWENFAST_ACTION_DEDUP_ENABLED", "0") == "1"
        self.action_dedup_max_abs_delta = np.asarray(
            json.loads(os.environ.get("QWENFAST_ACTION_DEDUP_MAX_ABS_DELTA", json.dumps(DEFAULT_ACTION_DEDUP_DELTA))),
            dtype=np.float64,
        )
        if (
            self.action_dedup_max_abs_delta.shape != (6,)
            or not np.all(np.isfinite(self.action_dedup_max_abs_delta))
            or np.any(self.action_dedup_max_abs_delta < 0)
        ):
            raise ValueError("QWENFAST_ACTION_DEDUP_MAX_ABS_DELTA must contain six finite nonnegative values")

        instruction = self.instruction.strip()
        match = TASK_ANNOTATION.search(instruction)
        if match:
            instruction = match.group(1).strip()
            if self.grasp_target_name.casefold() in GENERIC_TARGETS:
                self.grasp_target_name = match.group(2).strip()
            if self.place_target_name.casefold() in GENERIC_TARGETS:
                self.place_target_name = match.group(3).strip()
        self.segment_instructions = split_two_segment_instruction(instruction)
        if self.grasp_target_name.casefold() in GENERIC_TARGETS:
            self.grasp_target_name = _concrete_grasp_name(
                self.segment_instructions[0], self.grasp_scene_object_name
            )
        if self.place_target_name.casefold() in GENERIC_TARGETS:
            locations = PLACE_LOCATION.findall(self.segment_instructions[1])
            if not locations:
                locations = PLACE_APPROACH.findall(self.segment_instructions[1])
            if not locations:
                locations = PLACE_DIRECT_APPROACH.findall(self.segment_instructions[1])
            if locations:
                self.place_target_name = locations[-1].strip()
        if self.grasp_target_name.casefold() in GENERIC_TARGETS or self.place_target_name.casefold() in GENERIC_TARGETS:
            raise ValueError(
                "QwenFast requires concrete catch/place names; provide them in trajectory targets "
                "or as Catch: ... Place: ... annotations in the instruction; "
                f"instruction={instruction!r}, catch={self.grasp_target_name!r}, place={self.place_target_name!r}"
            )
        self.target_name = self.place_target_name if self.operation == "put" else self.grasp_target_name
        self.route_steps = self._build_route_steps()
        if not self.route_steps:
            raise ValueError("QwenFast benchmark input requires annotated turn/move waypoints")
        self.route_step_index = 0
        self.path_deviation_enabled = os.environ.get("QWENFAST_PATH_DEVIATION_ENABLED", "0") == "1"
        self.path_deviation_max_distance_m = float(
            os.environ.get("QWENFAST_PATH_DEVIATION_MAX_DISTANCE_M", "8.0")
        )
        if not math.isfinite(self.path_deviation_max_distance_m) or self.path_deviation_max_distance_m <= 0.0:
            raise ValueError("QWENFAST_PATH_DEVIATION_MAX_DISTANCE_M must be finite and > 0")
        spec_path = os.environ.get("BENCHMARK_EVAL_TRAJECTORY_SPEC_PATH", "").strip()
        if self.path_deviation_enabled and not spec_path:
            raise ValueError("Path deviation guard requires BENCHMARK_EVAL_TRAJECTORY_SPEC_PATH")
        self.path_deviation_trajectory_dir = Path(spec_path).parent if spec_path else None
        self.path_deviation_cached_source_index: int | None = None
        self.path_deviation_cached_positions: np.ndarray | None = None
        self.path_deviation_details: dict[str, Any] | None = None
        self.place_step_index = self._place_step_index()
        self.turn_position_tolerance_m = float(os.environ.get("QWENFAST_TURN_POSITION_TOLERANCE_M", "0"))
        if not math.isfinite(self.turn_position_tolerance_m) or self.turn_position_tolerance_m < 0.0:
            raise ValueError("QWENFAST_TURN_POSITION_TOLERANCE_M must be finite and nonnegative")
        self.turn_yaw_tolerance_rad = float(os.environ.get("QWENFAST_TURN_YAW_TOLERANCE_RAD", str(math.pi / 6.0)))
        if not math.isfinite(self.turn_yaw_tolerance_rad) or not 0.0 < self.turn_yaw_tolerance_rad <= math.pi:
            raise ValueError("QWENFAST_TURN_YAW_TOLERANCE_RAD must be finite and in (0, pi]")
        self.move_position_tolerance_m = float(os.environ.get("QWENFAST_MOVE_POSITION_TOLERANCE_M", "0.35"))
        if not math.isfinite(self.move_position_tolerance_m) or self.move_position_tolerance_m <= 0.0:
            raise ValueError("QWENFAST_MOVE_POSITION_TOLERANCE_M must be finite and > 0")
        self.stable_odom_samples = int(os.environ.get("QWENFAST_SUBTASK_STABLE_ODOM_SAMPLES", "3"))
        if self.stable_odom_samples < 1:
            raise ValueError("QWENFAST_SUBTASK_STABLE_ODOM_SAMPLES must be >= 1")
        self.waypoint_stable_count = 0
        self.current_subtask = os.getenv("QWENFAST_SUBTASK", "").strip() or self._active_step_subtask()
        self.place_subtask = os.getenv("QWENFAST_PLACE_SUBTASK", "").strip() or self.segment_instructions[1]
        self.segment_started = False
        capture_root = os.environ.get("QWENFAST_CAPTURE_ROOT", "").strip()
        if capture_root:
            self.obs_save_dir = str(Path(capture_root).expanduser() / self.trajectory_id)
        self.max_history = None if self.image_input_mode == "openfly" else MAX_HISTORY_FRAMES
        if self.rgb_frame_plan is not None:
            self.max_history = max(self.max_history, self.rgb_frame_plan["max_keyframe_rank"])
            self.history_offset_steps = max(1, self.rgb_frame_plan["max_steps_ago"])
        with self.lock:
            self.history = deque(self.history, maxlen=self.max_history)
        self.history_keyframe_values: deque[int] = deque(maxlen=self.max_history)
        self.history_frame_times: deque[float] = deque(maxlen=self.max_history)
        self.request_frame_time = 0.0
        self.request_history_values: list[int] = []
        self.step_initial_image: np.ndarray | None = None
        self.task_initial_image: np.ndarray | None = None
        self.step_movement_images: deque[np.ndarray] = deque(maxlen=self.history_offset_steps + 1)
        self.task_movement_images: deque[np.ndarray] = deque(
            maxlen=(self.rgb_frame_plan["max_task_steps_ago"] + 1) if self.rgb_frame_plan else 1
        )
        self.step_movement_frame_times: deque[float] = deque(maxlen=self.history_offset_steps + 1)
        self.step_movement_count = 0
        self.step_history_use_final_frame = False
        self.action_waypoint_active = False
        self.pending_step_keyframes: list[str] = []
        rospy.loginfo(
            "QwenFast segments: grasp=%r place=%r catch=%r place_target=%r history=%s "
            "image_mode=%s segment_images=%s history_offset_steps=%d "
            "waypoints=%d grasp_boundary=%d rule=(turn_xyz=%.3f,turn_yaw=%.3f,move_xyz=%.3f,stable=%d)",
            self.segment_instructions[0], self.segment_instructions[1],
            self.grasp_target_name, self.place_target_name, self.max_history,
            self.image_input_mode, self.qwenfast_segment_enabled, self.history_offset_steps,
            len(self.route_steps), self.place_step_index,
            self.turn_position_tolerance_m, self.turn_yaw_tolerance_rad,
            self.move_position_tolerance_m, self.stable_odom_samples,
        )

    def _arm_response_motion_watch(self, state: np.ndarray) -> None:
        """A repeated no-op policy response must not restart the two-second clock."""
        if self.no_motion_timeout_s <= 0 or self.response_motion_waiting:
            return
        self.response_motion_reference = np.asarray(state, dtype=np.float64).copy()
        self.response_motion_started_at = time.monotonic()
        self.response_motion_waiting = True

    def _acknowledge_policy_progress(self) -> None:
        self.response_motion_waiting = False
        self.response_motion_reference = None

    def _observe_response_motion(self, state: np.ndarray) -> None:
        if not getattr(self, "response_motion_waiting", False):
            return
        reference = self.response_motion_reference
        if reference is None:
            return
        position_delta = float(np.linalg.norm(np.asarray(state[:3]) - reference[:3]))
        yaw_delta = abs(math.atan2(math.sin(float(state[5] - reference[5])), math.cos(float(state[5] - reference[5]))))
        if position_delta >= self.no_motion_position_m or yaw_delta >= self.no_motion_yaw_rad:
            self.response_motion_reference = np.asarray(state, dtype=np.float64).copy()
            self.response_motion_started_at = time.monotonic()

    def route_waypoint_timeout_reached(self) -> bool:
        if self.result_written:
            return True
        if self.rgb_recovery_active:
            return False
        if self.no_motion_timeout_s > 0:
            if self.response_motion_waiting and time.monotonic() - self.response_motion_started_at >= self.no_motion_timeout_s:
                reason = (
                    "action_step_no_motion_timeout"
                    if self.action_waypoint_active else "manipulation_no_progress_timeout"
                )
                self.failure_details = {
                    "kind": reason,
                    "timeout_s": self.no_motion_timeout_s,
                    "position_threshold_m": self.no_motion_position_m,
                    "yaw_threshold_rad": self.no_motion_yaw_rad,
                    "route_step_index": self.route_step_index,
                    "subtask": self.current_subtask,
                }
                self.write_result(reason)
                return True
            return False
        return super().route_waypoint_timeout_reached()

    def format_prompt(self, task: dict[str, Any]) -> str:
        operation = str(task.get("operation", "grasp")).strip().lower()
        gripper_state = str(task.get("x500_state", "")).strip().lower()
        if not gripper_state:
            gripper_state = "true" if operation in {"put", "place", "placing"} else "false"
        if self.prompt_template:
            template = self.prompt_template
        elif getattr(self, "include_subtask", True):
            template = (
                '{{"instruction": "{instruction}", "subtask": "{subtask}", '
                '"x500_state": "{gripper_state}", "catch": "{catch_target}", '
                '"place": "{place_target}"}}\n'
                'Decide whether manipulation should execute now. If ready, output only <|manipulation|>. '
                'Otherwise output <|pred_action|><|subtask|>SUBTASK_TEXT<|end_subtask|> '
                'followed immediately by the action tokens. Output nothing else.\n'
            )
        else:
            template = (
                '{{"instruction": "{instruction}", "x500_state": "{gripper_state}", '
                '"catch": "{catch_target}", "place": "{place_target}"}}\n'
                'Decide whether manipulation should execute now. If ready, output only <|manipulation|>. '
                'Otherwise output only <|pred_action|> followed immediately by the action tokens. '
                'Output nothing else.\n'
            )
        return template.format(
            instruction=task["instruction"],
            subtask=task.get("subtask", ""),
            gripper_state=gripper_state,
            catch_target=task["catch_target"],
            place_target=task["place_target"],
            manipulation_token="<|manipulation|>",
            pred_action_token="<|pred_action|>",
            subtask_start_token="<|subtask|>",
            subtask_end_token="<|end_subtask|>",
        )

    def save_request_obs(self, request: dict[str, Any]) -> None:
        if getattr(self, "manipulation_active", False):
            return
        super().save_request_obs(request)
        if not self.obs_save_dir:
            return
        task = request["task"]
        prompt = task.get("prompt") or self.format_prompt(task)
        out_dir = Path(self.obs_save_dir) / f"request_{int(request['request_id']):06d}"
        (out_dir / "server_prompt.txt").write_text(prompt, encoding="utf-8")
        (out_dir / "request.json").write_text(
            json.dumps(
                {
                    "protocol": request["protocol"],
                    "request_id": request["request_id"],
                    "timestamp": request["timestamp"],
                    "task": task,
                    "image_input_mode": self.image_input_mode,
                    "rgb_frame_plan": self.rgb_frame_plan,
                    "image_order": list(self.rgb_frame_identity) if self.image_input_mode in {"openfly", "orchestration", "server_contract"} else (
                        ["segment_or_task_start", "executed_steps_ago", "current"]
                        if self.image_input_mode == "step_history"
                        else ["segment_or_task_start", "executed_steps_ago"]
                        if self.image_input_mode == "segment_start_history"
                        else ["current", "keyframes_oldest_to_newest"]
                    ),
                    "saved_image_files": (
                        [f"rgb_frame_{index:02d}_{identity}.jpg" for index, identity in enumerate(self.rgb_frame_identity)]
                        if self.image_input_mode in {"openfly", "orchestration", "server_contract"} else
                        ["history_00.jpg", "history_01.jpg", "image.jpg"]
                        if self.image_input_mode == "step_history" else None
                    ),
                    "history_offset_steps": self.history_offset_steps if self.image_input_mode != "keyframes" else None,
                    "executed_action_steps": self.step_movement_count if self.image_input_mode != "keyframes" else None,
                    "history_source_action_step": (
                        max(0, self.step_movement_count - self.history_offset_steps)
                        if self.image_input_mode != "keyframes" else None
                    ),
                    "current_action_step": self.step_movement_count,
                    "history_keyframe_values": request["obs"]["history_keyframe_values"],
                    "state": request["obs"].get("state", np.array([])).tolist(),
                    "state_frame": request["obs"].get("state_frame"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def save_qwenfast_response(self, response: dict[str, Any]) -> None:
        if not self.obs_save_dir:
            return
        request_id = int(response.get("request_id", self.request_id))
        out_dir = Path(self.obs_save_dir) / f"request_{request_id:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        action = response.get("action")
        summary: dict[str, Any] = {
            "route": response.get("route"),
            "source": response.get("source"),
            "action_skipped": response.get("action_skipped"),
            "action_skip_reason": response.get("action_skip_reason"),
            "operation_at_response": self.operation,
            "route_step_index_at_response": self.route_step_index,
        }
        if isinstance(action, dict) and action.get("horizon") is not None:
            horizon = np.asarray(action["horizon"], dtype=np.float32)
            np.save(out_dir / "action_horizon.npy", horizon)
            summary["action"] = {
                "frame": action.get("frame"),
                "shape": list(horizon.shape),
                "first": horizon[0].tolist() if len(horizon) else None,
                "translation_norm_max": float(np.linalg.norm(horizon[:, :3], axis=1).max()) if len(horizon) else 0.0,
                "translation_norm_mean": float(np.linalg.norm(horizon[:, :3], axis=1).mean()) if len(horizon) else 0.0,
            }
        (out_dir / "response.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def is_big_turn_horizon(self, horizon: np.ndarray) -> bool:
        # QwenFast history consists of subtask keyframes, not turn magnitudes.
        return False

    @staticmethod
    def _instruction_clauses(text: str) -> list[str]:
        parts = re.split(r"[,.;]\s*(?:then\s+)?|\bthen\s+", text, flags=re.IGNORECASE)
        return [part.strip()[0].upper() + part.strip()[1:] + "." for part in parts if part.strip()]

    def _build_route_steps(self) -> list[dict[str, Any]]:
        steps = []
        for source_index, waypoint in enumerate(self.route_waypoints):
            if not isinstance(waypoint, dict):
                continue
            role = str(waypoint.get("role", "")).strip().lower()
            position = waypoint.get("position")
            if role not in {"turn", "move"} or not isinstance(position, (list, tuple)) or len(position) < 3:
                continue
            point = np.asarray(position[:3], dtype=np.float64)
            if not np.isfinite(point).all():
                continue
            recorded_yaw = waypoint.get("turn_end_yaw_rad") if role == "turn" else None
            steps.append({
            "source_index": int(waypoint.get("source_index", source_index)),
                "role": role,
                "position": point,
                "yaw_rad": recorded_yaw if recorded_yaw is not None else waypoint.get("yaw_rad"),
                "yaw_source": "recorded_final_frame" if recorded_yaw is not None else "waypoint_annotation",
            })
        return steps

    def _recorded_segment_positions(self, source_index: int) -> np.ndarray:
        if self.path_deviation_cached_source_index == source_index:
            if self.path_deviation_cached_positions is None:
                raise ValueError("Cached QwenFast segment positions are missing")
            return self.path_deviation_cached_positions
        if self.path_deviation_trajectory_dir is None:
            raise ValueError("QwenFast trajectory directory is missing")
        data_path = self.path_deviation_trajectory_dir / "1" / f"1-{source_index}" / "data.csv"
        positions = []
        with data_path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                position = [float(row[axis]) for axis in ("x", "y", "z")]
                if not np.isfinite(position).all():
                    raise ValueError(f"Nonfinite recorded position in {data_path}")
                positions.append(position)
        if not positions:
            raise ValueError(f"No recorded frame positions in {data_path}")
        self.path_deviation_cached_source_index = source_index
        self.path_deviation_cached_positions = np.asarray(positions, dtype=np.float64)
        return self.path_deviation_cached_positions

    def path_deviation_reached(self, position: np.ndarray) -> bool:
        """Stop before inference if odometry is too far from the active GT segment."""
        if not self.path_deviation_enabled:
            return False
        route_index = min(self.route_step_index, len(self.route_steps) - 1)
        step = self.route_steps[route_index]
        source_index = int(step["source_index"])
        data_path = self.path_deviation_trajectory_dir / "1" / f"1-{source_index}" / "data.csv"
        try:
            recorded = self._recorded_segment_positions(source_index)
            current = np.asarray(position[:3], dtype=np.float64)
            if not np.isfinite(current).all():
                raise ValueError(f"Nonfinite current odometry position: {current.tolist()}")
            distances = np.linalg.norm(recorded - current, axis=1)
            nearest_index = int(np.argmin(distances))
            distance_m = float(distances[nearest_index])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.path_deviation_details = {
                "error": str(exc), "segment_csv": str(data_path),
                "source_waypoint_index": source_index, "route_step_index": route_index,
            }
            rospy.logerr("Cannot check QwenFast path deviation: %s", self.path_deviation_details)
            self.write_result("path_deviation_data_error")
            return True
        if distance_m <= self.path_deviation_max_distance_m:
            return False
        self.path_deviation_details = {
            "distance_m": distance_m,
            "max_distance_m": self.path_deviation_max_distance_m,
            "current_position": current.tolist(),
            "nearest_recorded_position": recorded[nearest_index].tolist(),
            "nearest_frame_index": nearest_index,
            "segment_csv": str(data_path),
            "source_waypoint_index": source_index,
            "route_step_index": route_index,
            "role": step["role"],
        }
        rospy.logwarn("QwenFast path deviation exceeded: %s", self.path_deviation_details)
        self.write_result("path_deviation")
        return True

    def _place_step_index(self) -> int:
        if self.evaluation_mode == "place_segment":
            clauses = self._instruction_clauses(self.segment_instructions[1])
            for index, step in enumerate(self.route_steps):
                step["subtask"] = clauses[min(index, len(clauses) - 1)] if clauses else self.segment_instructions[1]
            return 0
        if not self.route_steps or self.grasp_object_position is None:
            return len(self.route_steps)
        move_indices = [index for index, step in enumerate(self.route_steps) if step["role"] == "move"]
        if not move_indices:
            return len(self.route_steps)
        grasp = np.asarray(self.grasp_object_position[:3], dtype=np.float64)
        closest = min(move_indices, key=lambda index: np.linalg.norm(self.route_steps[index]["position"] - grasp))
        for start, end, instruction in (
            (0, closest + 1, self.segment_instructions[0]),
            (closest + 1, len(self.route_steps), self.segment_instructions[1]),
        ):
            clauses = self._instruction_clauses(instruction)
            for offset, index in enumerate(range(start, end)):
                if not clauses:
                    self.route_steps[index]["subtask"] = instruction
                elif offset == end - start - 1 and len(clauses) > end - start:
                    self.route_steps[index]["subtask"] = " ".join(clauses[offset:])
                else:
                    self.route_steps[index]["subtask"] = clauses[min(offset, len(clauses) - 1)]
        return closest + 1

    def _active_step_subtask(self) -> str:
        if self.route_step_index < len(self.route_steps):
            return str(self.route_steps[self.route_step_index].get("subtask") or self.segment_instructions[int(self.operation == "put")])
        return self.segment_instructions[int(self.operation == "put")]

    def configure_rgb_frame_contract(self, metadata: dict[str, Any]) -> None:
        """Use the server's model contract as the source of image identities and step offset."""
        contract = metadata.get("rgb_frames")
        if not isinstance(contract, dict):
            raise RuntimeError("QwenFast server metadata is missing rgb_frames contract")
        if self.image_input_mode == "openfly":
            expected = {
                "image_mode": "openfly",
                "image_order": ["segment_initial", "all_strictly_past_keyframes", "current"],
                "history_keyframe_values": [1, 2],
                "num_frames": None,
                "request_field": "obs.rgb_frames",
                "history_boundary": "pickup_split_episode",
            }
            if any(key not in contract or contract[key] != value for key, value in expected.items()):
                raise RuntimeError(f"Unsupported OpenFly dynamic RGB contract: {contract!r}")
            return
        identities = contract.get("rgb_frame_identity")
        if not isinstance(identities, (list, tuple)) or not identities or any(
            not isinstance(item, str) or not item for item in identities
        ):
            raise RuntimeError(f"Invalid QwenFast rgb_frame_identity: {identities!r}")
        if len(set(identities)) != len(identities) or int(contract.get("num_frames", -1)) != len(identities):
            raise RuntimeError(f"Invalid QwenFast RGB frame count or duplicate identities: {contract!r}")
        if contract.get("request_field") != "obs.rgb_frames":
            raise RuntimeError(f"Unsupported QwenFast RGB request field: {contract!r}")
        if self.rgb_frame_plan is not None:
            expected = tuple(self.rgb_frame_plan["rgb_frame_identity"])
            if tuple(identities) != expected:
                raise RuntimeError(
                    f"QwenFast RGB contract differs: client YAML={list(expected)!r}, server={list(identities)!r}"
                )
            declared_steps = contract.get("history_steps", (metadata.get("history") or {}).get("history_steps"))
            history_source = self.rgb_frame_plan["frames"].get("history_frame", {})
            if history_source.get("source") == "steps_ago":
                if declared_steps is None:
                    raise RuntimeError("QwenFast server metadata is missing history_steps for steps_ago input")
                if int(declared_steps) != history_source["steps"]:
                    raise RuntimeError(
                        "QwenFast history_frame offset differs: "
                        f"client YAML={history_source['steps']}, server model={declared_steps}"
                    )
                if contract.get("history_boundary") != "clamp_to_segment_start":
                    raise RuntimeError(
                        "QwenFast history boundary differs: client clamps to segment start, "
                        f"server model={contract.get('history_boundary')!r}"
                    )
            self.rgb_frame_identity = expected
            rospy.loginfo("QwenFast client RGB orchestration: %s", self.rgb_frame_plan)
            return
        supported = {"init_frame", "history_frame", "current_frame"}
        keyframe_indices = []
        for identity in identities:
            if identity.startswith("history_keyframe_"):
                suffix = identity.removeprefix("history_keyframe_")
                if not suffix.isdigit() or int(suffix) < 1:
                    raise RuntimeError(f"Invalid QwenFast keyframe identity: {identity!r}")
                keyframe_indices.append(int(suffix))
            elif identity not in supported:
                raise RuntimeError(f"Unsupported QwenFast RGB identity: {identity!r}")
        if keyframe_indices and sorted(keyframe_indices) != list(range(1, len(keyframe_indices) + 1)):
            raise RuntimeError(f"Nonconsecutive QwenFast keyframe identities: {identities!r}")
        if "history_frame" in identities:
            history_steps = int((metadata.get("history") or {}).get("history_steps", 0))
            if history_steps < 1:
                raise RuntimeError("QwenFast history_frame requires positive history.history_steps")
            with self.lock:
                self.step_movement_images = deque(self.step_movement_images, maxlen=history_steps + 1)
                self.step_movement_frame_times = deque(self.step_movement_frame_times, maxlen=history_steps + 1)
            self.history_offset_steps = history_steps
        if keyframe_indices:
            self.max_history = len(keyframe_indices)
            with self.lock:
                self.history = deque(self.history, maxlen=self.max_history)
                self.history_keyframe_values = deque(self.history_keyframe_values, maxlen=self.max_history)
                self.history_frame_times = deque(self.history_frame_times, maxlen=self.max_history)
        self.rgb_frame_identity = tuple(identities)
        rospy.loginfo("QwenFast RGB contract: identities=%s history_steps=%d", identities, self.history_offset_steps)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]] | None:
        if not self.manipulation_observation_ready():
            return None
        now = time.monotonic()
        with self.lock:
            if self.latest_rgb is None or self.latest_state is None:
                return None
            saved_step_frame = (
                self.step_history_use_final_frame
                and bool(self.step_movement_images)
            )
            if now - self.latest_odom_time > self.obs_timeout_s or (
                not saved_step_frame and now - self.latest_rgb_time > self.obs_timeout_s
            ):
                return None
            self.request_frame_time = (
                self.step_movement_frame_times[-1] if saved_step_frame else self.latest_rgb_time
            )
            selected = [
                (image.copy(), value)
                for image, value, frame_time in zip(self.history, self.history_keyframe_values, self.history_frame_times)
                if frame_time < self.request_frame_time
            ]
            self.request_history_values = [value for _, value in selected]
            current_image = (
                self.step_movement_images[-1].copy()
                if saved_step_frame
                else self.latest_rgb.copy()
            )
            return current_image, self.latest_state.copy(), [image for image, _ in selected]

    def record_keyframe(self, image: np.ndarray, value: int, reason: str, frame_time: float | None = None) -> None:
        if getattr(self, "manipulation_active", False):
            return
        if value not in (1, 2):
            raise ValueError(f"Unexpected QwenFast keyframe value: {value}")
        selected_time = self.request_frame_time if frame_time is None else frame_time
        boundary = getattr(self, "manipulation_rgb_not_before", 0.0)
        if boundary > 0 and selected_time <= boundary:
            return
        with self.lock:
            # One source frame is one keyframe even if multiple waypoint events
            # mark it. Equal pixels at different timestamps remain distinct.
            if getattr(self, "manipulation_active", False):
                return
            if self.history_frame_times and selected_time <= self.history_frame_times[-1]:
                return
            self.history.append(np.asarray(image, dtype=np.uint8).copy())
            self.history_keyframe_values.append(value)
            self.history_frame_times.append(selected_time)
        self.qwenfast_rgb_not_before = max(self.qwenfast_rgb_not_before, selected_time)
        rospy.loginfo("QwenFast keyframe=%d after %s; history=%s", value, reason, list(self.history_keyframe_values))

    def switch_to_place_phase(self, reason: str) -> None:
        # Legacy modes retain keyframes; OpenFly starts a separate pickup-split episode.
        with self.lock:
            keyframes = list(self.history)
        super().switch_to_place_phase(reason)
        if self.qwenfast_segment_enabled or self.image_input_mode == "openfly":
            self.step_initial_image = None
            with self.lock:
                self.step_movement_images.clear()
                self.step_movement_frame_times.clear()
                self.step_movement_count = 0
                self.step_history_use_final_frame = False
                self.action_waypoint_active = False
                self.pending_step_keyframes.clear()
        with self.lock:
            if self.image_input_mode == "openfly":
                self.history.clear()
                self.history_keyframe_values.clear()
                self.history_frame_times.clear()
                self.request_history_values = []
                self.task_initial_image = None
                self.task_movement_images.clear()
            else:
                self.history.extend(keyframes[-self.max_history:])
        self.route_step_index = max(self.route_step_index, self.place_step_index)
        self.waypoint_stable_count = 0
        self.current_subtask = self.place_subtask if os.getenv("QWENFAST_PLACE_SUBTASK", "").strip() else self._active_step_subtask()
        self.segment_started = False
        rospy.loginfo("QwenFast switched to place segment after %s: %r", reason, self.current_subtask)

    def odom_callback(self, msg: Any) -> None:
        super().odom_callback(msg)
        if getattr(self, "manipulation_active", False):
            return
        motion_state = self.latest_state_snapshot()
        if motion_state is not None:
            self._observe_response_motion(motion_state)
        if getattr(self, "rgb_recovery_active", False):
            return
        if not getattr(self, "segment_started", False) or not hasattr(self, "route_steps"):
            return
        if self.operation == "grasp" and self.route_step_index >= self.place_step_index:
            return
        if self.route_step_index >= len(self.route_steps):
            return
        state = self.latest_state_snapshot()
        if state is None:
            return
        step = self.route_steps[self.route_step_index]
        position_error = float(np.linalg.norm(state[:3] - step["position"]))
        position_tolerance = self.turn_position_tolerance_m if step["role"] == "turn" else self.move_position_tolerance_m
        if position_tolerance > 0.0 and position_error > position_tolerance:
            self.waypoint_stable_count = 0
            return
        if step["role"] == "turn":
            if step["yaw_rad"] is None:
                return
            yaw_error = math.atan2(math.sin(float(state[5]) - float(step["yaw_rad"])), math.cos(float(state[5]) - float(step["yaw_rad"])))
            if abs(yaw_error) > self.turn_yaw_tolerance_rad:
                self.waypoint_stable_count = 0
                return
        self.waypoint_stable_count += 1
        if self.waypoint_stable_count < self.stable_odom_samples:
            return
        self.waypoint_stable_count = 0
        with self.lock:
            if self.latest_rgb is None:
                return
            image = self.latest_rgb.copy()
            frame_time = self.latest_rgb_time
        completed_index = self.route_step_index
        self.route_step_index += 1
        reason = f"waypoint_{completed_index}_{step['role']}"
        with self.lock:
            if self.action_waypoint_active:
                self.pending_step_keyframes.append(reason)
                keyframe_image = None
                keyframe_time = None
            elif self.step_movement_images:
                keyframe_image = self.step_movement_images[-1].copy()
                keyframe_time = self.step_movement_frame_times[-1]
            else:
                keyframe_image = image
                keyframe_time = frame_time
        if keyframe_image is not None:
            self.record_keyframe(keyframe_image, 2, reason, keyframe_time)
        if self.route_step_index < len(self.route_steps):
            if self.operation == "put" or self.route_step_index < self.place_step_index:
                self.current_subtask = self._active_step_subtask()
            if self.route_steps[self.route_step_index]["role"] == "turn" and (
                self.operation == "put" or self.route_step_index < self.place_step_index
            ):
                self.segment_started = False
        rospy.loginfo(
            "QwenFast completed route waypoint %d/%d (%s, yaw_source=%s, target_yaw=%s), next subtask=%r",
            self.route_step_index, len(self.route_steps), step["role"], step["yaw_source"], step["yaw_rad"],
            self.current_subtask,
        )

    def build_request(self, image: np.ndarray, state: np.ndarray, history: list[np.ndarray]) -> dict[str, Any]:
        self.rgb_wait_started_at = 0.0
        self.request_id += 1
        post_pickup = self.operation in {"put", "place", "placing"}
        task = {
            "instruction": self.segment_instructions[int(post_pickup)],
            "catch_target": self.grasp_target_name,
            "place_target": self.place_target_name,
            "operation": self.operation,
            "x500_state": post_pickup,
        }
        if getattr(self, "include_subtask", True):
            task["subtask"] = self.current_subtask
            task["input_mode"] = "qwenfast_route_subtask"
        if self.image_input_mode in {"openfly", "orchestration", "server_contract"}:
            task["prompt"] = self.format_prompt(task)
        current_image = np.asarray(image, dtype=np.uint8).copy()
        if self.image_input_mode in {"openfly", "orchestration", "server_contract", "step_history", "segment_start_history"}:
            if self.step_initial_image is None:
                self.step_initial_image = current_image.copy()
                self.step_movement_images.append(current_image.copy())
                self.step_movement_frame_times.append(self.request_frame_time)
            if self.task_initial_image is None:
                self.task_initial_image = current_image.copy()
                self.task_movement_images.append(current_image.copy())
            earlier_image = (
                self.step_movement_images[0].copy()
                if len(self.step_movement_images) == self.history_offset_steps + 1
                else self.step_initial_image.copy()
            )
            if self.image_input_mode == "openfly":
                self.rgb_frame_identity = (
                    "init_frame", *(f"keyframe_{index}" for index in range(len(history))), "current_frame",
                )
                obs = {
                    "rgb_frames": [self.step_initial_image.copy()]
                    + [np.asarray(item, dtype=np.uint8).copy() for item in history]
                    + [current_image],
                    "rgb_frame_identity": list(self.rgb_frame_identity),
                    "history_keyframe_values": list(self.request_history_values),
                }
            elif self.image_input_mode == "orchestration":
                obs = {
                    "rgb_frames": select_rgb_frames(
                        self.rgb_frame_plan, current_image, self.step_initial_image,
                        list(self.step_movement_images), history,
                        self.task_initial_image, list(self.task_movement_images),
                    ),
                    "rgb_frame_identity": list(self.rgb_frame_identity),
                    "history_keyframe_values": list(self.request_history_values),
                }
            elif self.image_input_mode == "server_contract":
                keyframes = [np.asarray(item, dtype=np.uint8).copy() for item in history]
                requested_keyframes = sum(identity.startswith("history_keyframe_") for identity in self.rgb_frame_identity)
                keyframes = [keyframes[0].copy() if keyframes else current_image.copy()] * max(
                    0, requested_keyframes - len(keyframes)
                ) + keyframes[-requested_keyframes:] if requested_keyframes else []
                lookup = {
                    "init_frame": self.step_initial_image,
                    "history_frame": earlier_image,
                    "current_frame": current_image,
                }
                lookup.update({f"history_keyframe_{index + 1}": item for index, item in enumerate(keyframes)})
                obs = {
                    "rgb_frames": [lookup[identity].copy() for identity in self.rgb_frame_identity],
                    "rgb_frame_identity": list(self.rgb_frame_identity),
                    "history_keyframe_values": list(self.request_history_values),
                }
            elif self.image_input_mode == "step_history":
                # The current-frame server reads these named fields and forms
                # [segment start, N executed steps ago, current]. Keep history
                # as a copy so the request recorder also saves both older views.
                obs: dict[str, Any] = {
                    "image": current_image,
                    "segment_start_image": self.step_initial_image.copy(),
                    "history_20_image": earlier_image,
                    "history": [self.step_initial_image.copy(), earlier_image.copy()],
                    "history_keyframe_values": [],
                }
            else:
                obs = {
                    "image": self.step_initial_image.copy(),
                    "history": [earlier_image],
                    "history_keyframe_values": [],
                }
        else:
            obs = {
                "image": current_image,
                "history": [np.asarray(item, dtype=np.uint8) for item in history[-self.max_history:]],
                "history_keyframe_values": list(self.request_history_values),
            }
        if self.image_input_mode == "orchestration":
            frames = obs["rgb_frames"]
            expected = len(self.rgb_frame_plan["rgb_frame_identity"])
            if len(frames) != expected or any(
                not isinstance(frame, np.ndarray)
                or frame.ndim != 3
                or frame.shape[2] != 3
                or frame.size == 0
                for frame in frames
            ):
                raise RuntimeError("QwenFast RGB request is incomplete; refusing to send it")
        if self.send_state:
            obs["state"] = np.asarray(state, dtype=np.float32)
            obs["state_frame"] = "world_rpy"
        return {
            "protocol": self.wire_protocol,
            "request_id": self.request_id,
            "timestamp": time.time(),
            "task": task,
            "obs": obs,
        }

    def on_action_waypoint_started(self) -> None:
        with self.lock:
            self.action_waypoint_active = True
        # Each executed step has its own motion wait. Start after inference,
        # immediately before its goal is sent to the simulator.
        self._acknowledge_policy_progress()
        state = self.latest_state_snapshot()
        if state is not None:
            self._arm_response_motion_watch(state)

    def _capture_retry_context(self, state: np.ndarray) -> dict[str, Any]:
        """Keep the observation and route state from the subtask that issued a chunk."""
        with self.lock:
            return {
                "state": np.asarray(state, dtype=np.float64).copy(),
                "operation": self.operation,
                "route_step_index": self.route_step_index,
                "route_waypoint_index": self.route_waypoint_index,
                "current_subtask": self.current_subtask,
                "segment_started": self.segment_started,
                "history": [image.copy() for image in self.history],
                "history_values": list(self.history_keyframe_values),
                "history_times": list(self.history_frame_times),
                "step_initial_image": None if self.step_initial_image is None else self.step_initial_image.copy(),
                "task_initial_image": None if self.task_initial_image is None else self.task_initial_image.copy(),
                "step_images": [image.copy() for image in self.step_movement_images],
                "task_images": [image.copy() for image in self.task_movement_images],
                "step_times": list(self.step_movement_frame_times),
                "step_count": self.step_movement_count,
                "pending_keyframes": list(self.pending_step_keyframes),
            }

    def _restore_retry_context(self, context: dict[str, Any]) -> None:
        self.route_step_index = context["route_step_index"]
        self.route_waypoint_index = context["route_waypoint_index"]
        self.route_waypoint_started_at = time.monotonic()
        self.current_subtask = context["current_subtask"]
        self.segment_started = context["segment_started"]
        self.waypoint_stable_count = 0
        with self.lock:
            self.history = deque((image.copy() for image in context["history"]), maxlen=self.max_history)
            self.history_keyframe_values = deque(context["history_values"], maxlen=self.max_history)
            self.history_frame_times = deque(context["history_times"], maxlen=self.max_history)
            self.step_initial_image = (
                None if context["step_initial_image"] is None else context["step_initial_image"].copy()
            )
            self.task_initial_image = (
                None if context["task_initial_image"] is None else context["task_initial_image"].copy()
            )
            self.step_movement_images = deque(
                (image.copy() for image in context["step_images"]), maxlen=self.history_offset_steps + 1
            )
            self.task_movement_images = deque(
                (image.copy() for image in context["task_images"]), maxlen=self.task_movement_images.maxlen
            )
            self.step_movement_frame_times = deque(context["step_times"], maxlen=self.history_offset_steps + 1)
            self.step_movement_count = context["step_count"]
            self.step_history_use_final_frame = False
            self.action_waypoint_active = False
            self.pending_step_keyframes = list(context["pending_keyframes"])

    async def _recover_subtask_rgb(self, context: dict[str, Any]) -> bool:
        """Rewind the current policy subtask and ask for a fresh observation."""
        key = (context["operation"], context["route_step_index"])
        if self.rgb_retry_key != key:
            self.rgb_retry_key = key
            self.rgb_retry_count = 0
        self.rgb_recovery_active = True
        try:
            while self.rgb_retry_count < self.rgb_retry_limit and not rospy.is_shutdown():
                self.rgb_retry_count += 1
                attempt = self.rgb_retry_count
                self._acknowledge_policy_progress()
                self._restore_retry_context(context)
                anchor = context["state"]
                rospy.logwarn(
                    "QwenFast RGB missing: rewind subtask %r (route step %d), retry %d/%d",
                    context["current_subtask"], context["route_step_index"], attempt, self.rgb_retry_limit,
                )
                self.write_goal_event(
                    float(anchor[0]), float(anchor[1]), float(anchor[2]), float(anchor[5]),
                    source="benchmark_eval_qwenfast_rgb_retry",
                    control_mode="kinematic_teleport" if self.kinematic_teleport else "direct_pd",
                    teleport=self.kinematic_teleport,
                    teleport_hold_sec=0.0,
                    teleport_hold_until_release=self.kinematic_teleport,
                )
                reached = await self.wait_until_goal_reached(
                    float(anchor[0]), float(anchor[1]), float(anchor[2]), float(anchor[5]),
                    position_tolerance_m=self.pd_position_tolerance_m,
                    yaw_tolerance_rad=self.pd_yaw_tolerance_rad,
                    timeout_s=min(self.kinematic_waypoint_timeout_s, self.step_rgb_timeout_s),
                    allow_skip=False,
                    goal_label="QwenFast RGB retry rollback",
                )
                self._restore_retry_context(context)
                completed_at = time.monotonic()
                self.qwenfast_rgb_not_before = completed_at
                deadline = time.monotonic() + self.step_rgb_timeout_s
                while reached and not rospy.is_shutdown() and time.monotonic() < deadline:
                    with self.lock:
                        fresh = self.latest_rgb is not None and self.latest_rgb_time > completed_at
                    if fresh:
                        self.step_rgb_missing = False
                        self.rgb_wait_started_at = 0.0
                        rospy.loginfo("QwenFast RGB recovered on subtask retry %d/%d", attempt, self.rgb_retry_limit)
                        return True
                    await asyncio.sleep(0.02)
            self.sr_excluded = True
            self.failure_details = {
                "kind": "rgb_unavailable_after_subtask_retries",
                "subtask": context["current_subtask"],
                "skipped_subtask": True,
                "route_step_index": context["route_step_index"],
                "retry_count": self.rgb_retry_count,
                "retry_limit": self.rgb_retry_limit,
                "rgb_timeout_s": self.step_rgb_timeout_s,
            }
            self.write_result("rgb_unavailable_after_subtask_retries")
            return False
        finally:
            self.rgb_recovery_active = False

    async def recover_missing_qwenfast_rgb(self, *, stale_only: bool = False) -> bool:
        """Bound the wait for an image before the next policy request."""
        if self.result_written or self.last_retry_context is None:
            return False
        now = time.monotonic()
        with self.lock:
            rgb_age = now - self.latest_rgb_time
        if stale_only and (self.step_history_use_final_frame or rgb_age <= self.obs_timeout_s):
            return False
        if self.rgb_wait_started_at <= 0.0:
            self.rgb_wait_started_at = now
            return False
        if now - self.rgb_wait_started_at < self.step_rgb_timeout_s:
            return False
        return await self._recover_subtask_rgb(self.last_retry_context)

    async def execute_action_horizon(self, base_state: np.ndarray, horizon: np.ndarray) -> bool:
        """Skip nearly repeated action targets before motion and RGB step recording."""
        context = self._capture_retry_context(base_state)
        self.last_retry_context = context
        self.step_rgb_missing = False
        if self.action_dedup_enabled:
            horizon = np.asarray(horizon, dtype=np.float64)
            if horizon.ndim != 2 or horizon.shape[0] == 0 or horizon.shape[1] < 6 or not np.all(np.isfinite(horizon)):
                rospy.logwarn("Invalid QwenFast action horizon for deduplication: shape=%s", horizon.shape)
                return False
            retained = _distinct_action_indices(horizon, self.action_dedup_max_abs_delta)
            if len(retained) != len(horizon):
                rospy.loginfo(
                    "QwenFast action dedup: retained %d/%d steps, original indices=%s",
                    len(retained), len(horizon), retained,
                )
            horizon = horizon[retained].astype(np.float32)
        handled = await super().execute_action_horizon(base_state, horizon)
        if not handled and self.step_rgb_missing and not self.result_written:
            recovered = await self._recover_subtask_rgb(context)
            self.qwenfast_recovered_rgb = recovered
            return recovered
        return handled

    async def on_action_waypoint_executed(self) -> bool:
        """Record the latest frame for this step; RGB recovery runs after the chunk."""
        with self.lock:
            image = self.latest_rgb.copy() if self.latest_rgb is not None else None
            frame_time = self.latest_rgb_time
            if image is not None:
                self.step_movement_images.append(image)
                self.task_movement_images.append(image)
                self.step_movement_frame_times.append(frame_time)
            self.step_movement_count += 1
            self.action_waypoint_active = False
            pending_keyframes = self.pending_step_keyframes[:]
            self.pending_step_keyframes.clear()
        if image is not None:
            for reason in pending_keyframes:
                self.record_keyframe(image, 2, reason, frame_time)
        else:
            self.pending_step_keyframes.extend(pending_keyframes)
        self._acknowledge_policy_progress()
        return True

    async def handle_response(
        self, response: dict[str, Any], base_state: np.ndarray,
        request_image: np.ndarray, request_id: int,
    ) -> bool:
        route_type = str((response.get("route") or {}).get("route", "unknown"))
        if route_type == "manipulation":
            self._arm_response_motion_watch(base_state)
        handled = await self._handle_response_impl(response, base_state, request_image, request_id)
        if route_type == "manipulation" and handled and not self.result_written:
            self._acknowledge_policy_progress()
            state = self.latest_state_snapshot()
            if state is not None:
                self.last_retry_context = self._capture_retry_context(state)
        return handled

    async def _handle_response_impl(
        self, response: dict[str, Any], base_state: np.ndarray,
        request_image: np.ndarray, request_id: int,
    ) -> bool:
        self.save_qwenfast_response(response)
        if response.get("protocol") != self.wire_protocol:
            rospy.logerr("Unexpected QwenFast response protocol: %r", response.get("protocol"))
            return False
        if response.get("error"):
            rospy.logwarn("QwenFast server error: %s", response["error"])
            return False
        route = response.get("route") or {}
        route_type = str(route.get("route", "unknown"))
        if route_type == "action":
            if not self.segment_started:
                # This observation becomes keyframe=1 only for later requests.
                self.record_keyframe(request_image, 1, "segment_start")
                self.segment_started = True
            return await super().handle_response(response, base_state, request_image, request_id)

        if route_type != "manipulation":
            rospy.logwarn("Unsupported QwenFast route: %s", route_type)
            return False
        self.step_history_use_final_frame = False
        token_state = self.latest_state_snapshot()
        await self._hold_direct_pd_current_pose("qwenfast_manipulation")
        phase = "pick" if self.operation == "grasp" else "place"
        gate_sample = {
            "position": [float(value) for value in base_state[:3]],
            "yaw_rad": float(base_state[5]),
            "phase": phase,
        }
        self._update_stage_success(gate_sample)
        gate = evaluate_interaction_readiness(
            [gate_sample],
            target_position=self.grasp_object_position if phase == "pick" else self.place_position,
            distance_threshold_m=self.interaction_distance_threshold_m,
            yaw_threshold_rad=self.interaction_yaw_threshold_rad,
            expected_phase=phase,
            use_3d_distance=self.interaction_use_3d_distance,
            z_offset_min_m=self.interaction_z_offset_min_m,
            z_offset_max_m=self.interaction_z_offset_max_m,
        )
        if not gate.success and getattr(self, "manipulation_mode", "none") == "none":
            rospy.logwarn("Ignoring QwenFast %s manipulation outside current-pose interaction threshold: %s", phase, gate)
            return False
        if self.operation == "grasp":
            self.object_recognized = True
            self.object_recognition_request_id = request_id
            if self.evaluation_mode in {"full_task", "grasp_segment"} or getattr(self, "manipulation_mode", "none") != "none":
                completed = await self._kinematic_pickup("benchmark_qwenfast_gate")
                if not completed:
                    return False
                # The request state drives the existing gate; this snapshot
                # records the pose when its manipulation response arrived.
                self.pick_manipulation_pose = (
                    {
                        "position": [float(value) for value in token_state[:3]],
                        "yaw_rad": float(token_state[5]),
                        "phase": "pick",
                    }
                    if token_state is not None
                    else None
                )
                if self.evaluation_mode == "grasp_segment":
                    self.record_keyframe(request_image, 2, "grasp_manipulation_completed")
                    self.write_result("grasp_completed")
                    return True
            else:
                self.switch_to_place_phase("benchmark_qwenfast_navigation_gate")
            self.record_keyframe(request_image, 2, "grasp_manipulation_completed")
            return True
        if not self._place_gate_ready("qwenfast_manipulation_gate"):
            return True
        self.place_target_recognized = True
        if self.evaluation_mode in {"full_task", "place_segment"} or getattr(self, "manipulation_mode", "none") != "none":
            completed = await self._kinematic_place("benchmark_qwenfast_gate")
            self.place_operation_completed = bool(completed) and getattr(self, "manipulation_mode", "none") != "pick"
            self.write_result("place_completed" if completed else "place_operation_failed")
            if completed:
                self.record_keyframe(request_image, 2, "place_manipulation_completed")
            return bool(completed)
        self.record_keyframe(request_image, 2, "place_manipulation_completed")
        self.write_result("qwenfast_place_stage_complete")
        return True


def main() -> int:
    rospy.init_node("benchmark_eval_qwenfast_policy_client")
    client = QwenFastPolicyClient()
    import asyncio

    asyncio.run(client.run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
