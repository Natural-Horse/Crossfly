"""Non-interactive benchmark wrapper around the centroid StarVLA client."""

from __future__ import annotations

import asyncio
from collections import deque
from functools import partial
import json
import os
from pathlib import Path
import time
from typing import Any

import msgpack
import numpy as np
import rospy

from benchmark_eval.client.centroid_policy_client import PROTOCOL, StarVLAPolicyClient
from benchmark_eval.client.collision_guard import InflatedOccupancyGuard, points_from_pointcloud2
from benchmark_eval.client.motion_guard import DirectPDMotionGuard
from benchmark_eval.client.manipulation_service import ManipulationService, parse_manipulation_mode, tcp_coordinates
from benchmark_eval.client.openpi_protocol import (
    build_openpi_observation,
    pack_openpi_message,
    parse_openpi_action_chunk,
    unpack_openpi_message,
)
from benchmark_eval.client.yaw_smoothing import angle_difference_rad, smooth_yaw_targets
from benchmark_eval.client.success_criteria import (
    ORIENTATION_ENDPOINT_YAW,
    ORIENTATION_FACE_PLACE_POSITION,
    ORIENTATION_MODES,
    evaluation_success_reached,
    InteractionReadinessResult,
    parse_evaluation_mode,
    SuccessCriteriaResult,
    evaluate_interaction_readiness,
    evaluate_success_criteria,
)
from benchmark_eval.client.two_segment_input import (
    build_two_segment_language,
    split_two_segment_instruction,
)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_position(raw: str) -> np.ndarray | None:
    parts = [part.strip() for part in raw.replace(";", ",").replace(" ", ",").split(",") if part.strip()]
    if len(parts) < 3:
        return None
    return np.asarray([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)


def _parse_optional_float(raw: str) -> float | None:
    text = str(raw).strip()
    return None if not text else float(text)


class AutomatedPolicyClient(StarVLAPolicyClient):
    def __init__(self) -> None:
        self.rynnbrain_url = os.environ.get("BENCHMARK_RYNNBRAIN_URL", "").strip()
        self.rynnbrain_frame = None
        self.rynnbrain_camera_info = None
        self.manipulation_mode = parse_manipulation_mode(
            os.environ.get("BENCHMARK_EVAL_MANIPULATION_MODE", "none")
        )
        self.manipulation_active = False
        self.manipulation_rgb_not_before = 0.0
        self.manipulation_resume_wall_ns = 0
        self.manipulation = {"mode": self.manipulation_mode, "carrying": False, "operations": []}
        self.place_navigation_completed = False
        self.manipulation_service = None
        self.manipulation_model_state_file = os.environ.get("VISUALFM_MODEL_STATE_FILE", "").strip()
        if self.manipulation_mode != "none":
            self.manipulation_service = ManipulationService(
                os.environ.get("BENCHMARK_EVAL_MANIPULATION_REQUEST_FILE", ""),
                os.environ.get("BENCHMARK_EVAL_MANIPULATION_RESPONSE_FILE", ""),
                float(os.environ.get("BENCHMARK_EVAL_MANIPULATION_TIMEOUT_S", "3600")),
            )
        self.eval_path: list[list[float]] = []
        self.eval_pose_path: list[dict[str, Any]] = []
        self.eval_started_at = time.monotonic()
        self.result_written = False
        self.trajectory_id = os.environ.get("BENCHMARK_EVAL_TRAJECTORY_ID", "").strip()
        self.trajectory_difficulty = os.environ.get("BENCHMARK_EVAL_DIFFICULTY", "").strip()
        self.trajectory_category = os.environ.get("BENCHMARK_EVAL_CATEGORY", "").strip()
        self.two_segment_input_enabled = _env_bool(
            "BENCHMARK_EVAL_TWO_SEGMENT_INPUT", False
        )
        self.two_segment_history_offset = int(
            os.environ.get("BENCHMARK_EVAL_TWO_SEGMENT_HISTORY_OFFSET", "20")
        )
        if self.two_segment_history_offset < 1:
            raise ValueError("BENCHMARK_EVAL_TWO_SEGMENT_HISTORY_OFFSET must be >= 1")
        self.two_segment_rgb_frames: deque[np.ndarray] = deque(
            maxlen=self.two_segment_history_offset + 1
        )
        self.two_segment_initial_image: np.ndarray | None = None
        self.two_segment_pending_history_image: np.ndarray | None = None
        self.two_segment_rgb_not_before = 0.0
        self.two_segment_instructions: tuple[str, str] | None = None
        super().__init__()
        if self.rynnbrain_url:
            if self.manipulation_mode == "none" or not self.camera_info_topic:
                raise ValueError("RynnBrain requires manipulation mode and STARVLA_CAMERA_INFO_TOPIC")
            import tf
            from sensor_msgs.msg import CameraInfo
            self.rynnbrain_tf = tf.TransformListener()
            self.rynnbrain_world_frame = os.environ.get("BENCHMARK_RYNNBRAIN_WORLD_FRAME", "world").strip()
            self.rynnbrain_optical_frame = os.environ.get("BENCHMARK_RYNNBRAIN_OPTICAL_FRAME", "").strip()
            if not self.rynnbrain_world_frame or not self.rynnbrain_optical_frame:
                raise ValueError("RynnBrain requires an explicit optical frame and world frame")
            rospy.Subscriber(self.camera_info_topic, CameraInfo, self._rynnbrain_camera_info_callback, queue_size=1)
        self.policy_protocol = os.environ.get("BENCHMARK_POLICY_PROTOCOL", "starvla").strip().lower()
        if self.policy_protocol not in {"starvla", "openpi", "qwenfast"}:
            raise ValueError("BENCHMARK_POLICY_PROTOCOL must be starvla, openpi or qwenfast")
        self.qwenfast_segment_enabled = self.policy_protocol == "qwenfast" and self.two_segment_input_enabled
        if self.qwenfast_segment_enabled:
            # QwenFast uses the segment flag to reset its own image context;
            # the QwenOFT request and response paths below are StarVLA-only.
            self.two_segment_input_enabled = False
        if getattr(self, "two_segment_input_enabled", False):
            if self.policy_protocol != "starvla":
                raise ValueError(
                    "client.two_segment_input is only supported with server.protocol=starvla"
                )
            self.two_segment_instructions = split_two_segment_instruction(
                self.instruction
            )
            rospy.loginfo(
                "Two-segment QwenOFT input enabled: history_offset=%d pre_instruction=%r "
                "post_instruction=%r",
                self.two_segment_history_offset,
                self.two_segment_instructions[0],
                self.two_segment_instructions[1],
            )
        self.openpi_initial_image: np.ndarray | None = None
        # After one OpenPI response has been fully executed, require a camera
        # callback newer than that completion point before the next request.
        self.openpi_rgb_not_before = 0.0
        self.qwenfast_rgb_not_before = 0.0
        self.openpi_gate_threshold = float(os.environ.get("BENCHMARK_OPENPI_GATE_THRESHOLD", "0.5"))
        if not 0.0 <= self.openpi_gate_threshold <= 1.0:
            raise ValueError("BENCHMARK_OPENPI_GATE_THRESHOLD must be in [0, 1]")
        # This is a client-side latch, independent of the textual subtask
        # phase.  It flips on the first grasp gate and remains true in every
        # subsequent OpenPI prompt for the rest of the trajectory.
        self.openpi_x500_state = False

        # Benchmark execution never reads the terminal. Route, subtask and
        # action execution stay aligned with centroid; object operations are
        # replaced by automatic stage transitions in handle_response().
        self.wait_user_between_horizons = False
        self.goal_skip_stdin = False
        self.delete_on_user_input = False

        self.eval_goal = _parse_position(os.environ.get("BENCHMARK_EVAL_GOAL_POSITION", ""))
        self.eval_start = _parse_position(os.environ.get("BENCHMARK_EVAL_START_POSITION", ""))
        self.evaluation_mode = parse_evaluation_mode(
            os.environ.get("BENCHMARK_EVAL_EVALUATION_MODE", "full_task")
        )
        if self.evaluation_mode == "place_segment" and self.manipulation_mode == "none":
            self.openpi_x500_state = True
        self.route_kind = os.environ.get("BENCHMARK_EVAL_ROUTE_KIND", "").strip()
        raw_waypoints = os.environ.get("BENCHMARK_EVAL_WAYPOINTS_JSON", "[]")
        try:
            self.route_waypoints = json.loads(raw_waypoints)
        except json.JSONDecodeError as exc:
            raise ValueError("BENCHMARK_EVAL_WAYPOINTS_JSON must be valid JSON") from exc
        if not isinstance(self.route_waypoints, list):
            raise ValueError("BENCHMARK_EVAL_WAYPOINTS_JSON must contain a list")
        self.route_roles = [str(item.get("role", "")) for item in self.route_waypoints]
        self.grasp_object_position = _parse_position(os.environ.get("BENCHMARK_EVAL_GRASP_POSITION", ""))
        self.interaction_distance_threshold_m = max(
            float(os.environ.get("BENCHMARK_EVAL_INTERACTION_DISTANCE_THRESHOLD_M", "0.5")),
            0.0,
        )
        self.interaction_yaw_threshold_rad = max(
            float(os.environ.get("BENCHMARK_EVAL_INTERACTION_YAW_THRESHOLD_RAD", str(np.pi / 4.0))),
            0.0,
        )
        self.interaction_use_3d_distance = _env_bool(
            "BENCHMARK_EVAL_INTERACTION_USE_3D_DISTANCE", True
        )
        self.interaction_z_offset_min_m = _parse_optional_float(
            os.environ.get("BENCHMARK_EVAL_INTERACTION_Z_OFFSET_MIN_M", "")
        )
        self.interaction_z_offset_max_m = _parse_optional_float(
            os.environ.get("BENCHMARK_EVAL_INTERACTION_Z_OFFSET_MAX_M", "")
        )
        self.grasp_success = False
        self.place_success = False
        self.grasp_operation_completed = False
        self.pick_manipulation_pose: dict[str, Any] | None = None
        self.place_operation_completed = False
        self.place_target_recognized = False
        # Manipulation-gate activations only mean "place" once the place
        # subtask has actually started.  Right after a successful pickup the
        # policy can keep emitting grasp frames for a few chunks, and those
        # must stay grasp frames no matter how many occur.  See
        # _place_gate_ready / _arm_place_gate_after_navigation.
        self.place_gate_armed = self.evaluation_mode == "place_segment"
        self.grasp_success_details: InteractionReadinessResult | None = None
        self.place_success_details: InteractionReadinessResult | None = None
        self.success_threshold_m = max(float(os.environ.get("BENCHMARK_EVAL_SUCCESS_THRESHOLD_M", "0.4")), 0.0)
        self.route_waypoint_timeout_s = max(
            float(os.environ.get("BENCHMARK_EVAL_ROUTE_WAYPOINT_TIMEOUT_S", "0")),
            0.0,
        )
        self.route_waypoint_position_tolerance_m = max(
            float(
                os.environ.get(
                    "BENCHMARK_EVAL_ROUTE_WAYPOINT_POSITION_TOLERANCE_M",
                    str(self.success_threshold_m),
                )
            ),
            0.0,
        )
        self.route_translation_waypoints = self._translation_route_waypoints()
        self.route_waypoint_index = 0
        self.route_waypoint_started_at = time.monotonic()
        self.route_waypoint_timed_out = False
        self.require_object_recognition = _env_bool("BENCHMARK_EVAL_REQUIRE_OBJECT_RECOGNITION", False)
        self.object_recognized = False
        self.object_recognition_request_id: int | None = None
        self.orientation_mode = os.environ.get("BENCHMARK_EVAL_ORIENTATION_MODE", "disabled").strip().lower()
        if self.orientation_mode not in ORIENTATION_MODES:
            raise ValueError(
                "BENCHMARK_EVAL_ORIENTATION_MODE must be one of "
                f"{sorted(ORIENTATION_MODES)}; got {self.orientation_mode!r}"
            )
        self.goal_yaw_rad = _parse_optional_float(os.environ.get("BENCHMARK_EVAL_GOAL_YAW_RAD", ""))
        self.place_position = _parse_position(os.environ.get("BENCHMARK_EVAL_PLACE_POSITION", ""))
        self.manipulation["trajectory_place_position_world_m"] = (
            self.place_position.tolist() if self.place_position is not None else None
        )
        self.final_yaw_tolerance_rad = max(
            float(os.environ.get("BENCHMARK_EVAL_FINAL_YAW_TOLERANCE_RAD", str(np.deg2rad(15.0)))),
            0.0,
        )
        if self.orientation_mode == ORIENTATION_ENDPOINT_YAW and self.goal_yaw_rad is None:
            raise ValueError("BENCHMARK_EVAL_GOAL_YAW_RAD is required for endpoint_yaw orientation mode")
        if self.orientation_mode == ORIENTATION_FACE_PLACE_POSITION and self.place_position is None:
            raise ValueError("BENCHMARK_EVAL_PLACE_POSITION is required for face_place_position orientation mode")
        self.eval_timeout_s = max(float(os.environ.get("BENCHMARK_EVAL_TIMEOUT_S", "300")), 0.0)
        self.max_steps = max(int(os.environ.get("BENCHMARK_EVAL_MAX_STEPS", "100")), 1)
        self.stop_on_success = _env_bool("BENCHMARK_EVAL_STOP_ON_SUCCESS", True)
        self.result_path = Path(os.environ.get("BENCHMARK_EVAL_RESULT_PATH", "policy_result.json")).expanduser()
        self.step_count = 0
        self.kinematic_teleport = _env_bool(
            "BENCHMARK_EVAL_KINEMATIC_TELEPORT", False
        )
        self.transport_to_waypoint = (
            _env_bool("BENCHMARK_EVAL_TRANSPORT_TO_WAYPOINT", False)
            and not self.kinematic_teleport
        )
        self.use_ego = (
            _env_bool("BENCHMARK_EVAL_USE_EGO", True)
            and not self.transport_to_waypoint
            and not self.kinematic_teleport
        )
        self.pd_position_tolerance_m = max(
            float(os.environ.get("BENCHMARK_EVAL_PD_POSITION_TOLERANCE_M", str(self.goal_pos_tolerance_m))),
            0.0,
        )
        self.pd_yaw_tolerance_rad = max(
            float(os.environ.get("BENCHMARK_EVAL_PD_YAW_TOLERANCE_RAD", str(self.goal_yaw_tolerance_rad))),
            0.0,
        )
        self.pd_goal_timeout_s = max(
            float(os.environ.get("BENCHMARK_EVAL_PD_GOAL_TIMEOUT_S", str(self.goal_timeout_s))),
            0.0,
        )
        self.transport_hold_s = max(float(os.environ.get("BENCHMARK_EVAL_TRANSPORT_HOLD_S", "0.3")), 0.0)
        self.kinematic_waypoint_hold_s = max(
            float(os.environ.get("BENCHMARK_EVAL_KINEMATIC_WAYPOINT_HOLD_S", "0.05")),
            0.0,
        )
        self.kinematic_waypoint_timeout_s = max(
            float(os.environ.get("BENCHMARK_EVAL_KINEMATIC_WAYPOINT_TIMEOUT_S", "10.0")),
            0.0,
        )
        self.direct_pd_yaw_smoothing = _env_bool("STARVLA_DIRECT_PD_YAW_SMOOTHING", True)
        self.direct_pd_yaw_max_step_rad = max(
            float(os.environ.get("STARVLA_DIRECT_PD_YAW_MAX_STEP_RAD", "0.35")), 0.0
        )
        self.direct_pd_yaw_ema_alpha = min(
            max(float(os.environ.get("STARVLA_DIRECT_PD_YAW_EMA_ALPHA", "0.65")), 0.0), 1.0
        )
        self.direct_pd_waypoint_min_interval_s = max(
            float(os.environ.get("STARVLA_DIRECT_PD_WAYPOINT_MIN_INTERVAL_S", "0.05")), 0.0
        )
        self.direct_pd_collision_guard_enabled = (
            not self.use_ego
            and not self.transport_to_waypoint
            and not self.kinematic_teleport
            and _env_bool("BENCHMARK_DIRECT_PD_COLLISION_GUARD", False)
        )
        self.direct_pd_collision_map_topic = os.environ.get(
            "BENCHMARK_EGO_MAP_TOPIC",
            "/drone_0_ego_planner_node/grid_map/occupancy_inflate",
        ).strip()
        self.direct_pd_collision_guard: InflatedOccupancyGuard | None = None
        if self.direct_pd_collision_guard_enabled:
            self.direct_pd_collision_guard = InflatedOccupancyGuard(
                map_timeout_s=max(float(os.environ.get("BENCHMARK_EGO_MAP_TIMEOUT_S", "5.0")), 0.05),
                sample_step_m=max(float(os.environ.get("BENCHMARK_EGO_MAP_SAMPLE_STEP_M", "0.05")), 0.01),
                clearance_m=max(float(os.environ.get("BENCHMARK_EGO_MAP_CLEARANCE_M", "0.05")), 0.0),
                stop_margin_m=max(float(os.environ.get("BENCHMARK_EGO_MAP_STOP_MARGIN_M", "0.15")), 0.0),
            )
            from sensor_msgs.msg import PointCloud2  # type: ignore

            rospy.Subscriber(
                self.direct_pd_collision_map_topic,
                PointCloud2,
                self._collision_map_callback,
                queue_size=1,
            )
            rospy.loginfo(
                "Direct-PD collision guard enabled: map=%s timeout=%.2fs sample=%.3fm "
                "clearance=%.3fm stop_margin=%.3fm",
                self.direct_pd_collision_map_topic,
                self.direct_pd_collision_guard.map_timeout_s,
                self.direct_pd_collision_guard.sample_step_m,
                self.direct_pd_collision_guard.clearance_m,
                self.direct_pd_collision_guard.stop_margin_m,
            )
        self.direct_pd_motion_guard_enabled = (
            not self.use_ego
            and not self.transport_to_waypoint
            and not self.kinematic_teleport
            and _env_bool("BENCHMARK_DIRECT_PD_MOTION_GUARD", False)
        )
        self.direct_pd_motion_guard: DirectPDMotionGuard | None = None
        self.direct_pd_observation_preemption_enabled = (
            self.direct_pd_motion_guard_enabled
            and _env_bool("BENCHMARK_DIRECT_PD_OBSERVATION_PREEMPTION", False)
        )
        self.direct_pd_observation_interval_s = max(
            float(os.environ.get("BENCHMARK_DIRECT_PD_OBSERVATION_INTERVAL_S", "0.5")),
            0.05,
        )
        self.direct_pd_observation_hold_s = max(
            float(os.environ.get("BENCHMARK_DIRECT_PD_OBSERVATION_HOLD_S", "0.2")),
            0.0,
        )
        if self.direct_pd_motion_guard_enabled:
            self.direct_pd_motion_guard = DirectPDMotionGuard(
                forward_cone_deg=float(os.environ.get("BENCHMARK_DIRECT_PD_FORWARD_CONE_DEG", "80")),
                turn_threshold_deg=float(os.environ.get("BENCHMARK_DIRECT_PD_TURN_THRESHOLD_DEG", "35")),
                turn_max_translation_m=float(
                    os.environ.get("BENCHMARK_DIRECT_PD_TURN_MAX_TRANSLATION_M", "0.25")
                ),
                max_horizontal_step_m=float(
                    os.environ.get("BENCHMARK_DIRECT_PD_MAX_HORIZONTAL_STEP_M", "2.00")
                ),
                max_vertical_step_m=float(
                    os.environ.get("BENCHMARK_DIRECT_PD_MAX_VERTICAL_STEP_M", "0.35")
                ),
                max_roll_pitch_deg=float(
                    os.environ.get("BENCHMARK_DIRECT_PD_MAX_ROLL_PITCH_DEG", "12")
                ),
            )
            rospy.loginfo(
                "Direct-PD motion guard enabled: observation_preemption=%s "
                "interval=%.2fs hold=%.2fs",
                self.direct_pd_observation_preemption_enabled,
                self.direct_pd_observation_interval_s,
                self.direct_pd_observation_hold_s,
            )

    def _collision_map_callback(self, message: Any) -> None:
        guard = self.direct_pd_collision_guard
        if guard is None:
            return
        try:
            guard.update(points_from_pointcloud2(message))
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "Ignoring invalid EGO occupancy cloud: %s", exc)

    async def _hold_direct_pd_current_pose(self, reason: str) -> bool:
        """Preempt the active direct-PD target and briefly stabilise the camera."""
        if self.use_ego or self.transport_to_waypoint or self.kinematic_teleport:
            return False
        state = self.latest_state_snapshot()
        if state is None:
            rospy.logwarn("Cannot hard-hold direct-PD motion without fresh odometry: %s", reason)
            return False
        self.write_goal_event(
            float(state[0]),
            float(state[1]),
            float(state[2]),
            float(state[5]),
            source=f"benchmark_eval_direct_pd_hold_{reason}",
            control_mode="direct_pd",
        )
        rospy.loginfo(
            "Preempted direct-PD motion for %s at (%.3f, %.3f, %.3f) yaw=%.3f",
            reason,
            state[0],
            state[1],
            state[2],
            state[5],
        )
        if self.direct_pd_observation_hold_s > 0.0:
            await asyncio.sleep(self.direct_pd_observation_hold_s)
        return True

    async def _monitor_direct_pd_waypoint(
        self,
        start_state: np.ndarray,
        goal: tuple[float, float, float, float],
        action_step: np.ndarray,
        observation_deadline: float,
    ) -> tuple[bool, bool]:
        """Return ``(ok, preempted)`` while monitoring one direct-PD target."""
        x, y, z, yaw = goal
        target = np.asarray([x, y, z], dtype=np.float64)
        motion_guard = self.direct_pd_motion_guard
        action = np.asarray(action_step, dtype=np.float64).reshape(-1)
        action_horizontal = float(np.linalg.norm(action[:2]))
        turning = bool(
            motion_guard is not None
            and abs(float(action[5])) >= motion_guard.turn_threshold_rad
            and action_horizontal <= motion_guard.turn_max_translation_m
        )
        waypoint_deadline = (
            time.monotonic() + self.pd_goal_timeout_s
            if self.pd_goal_timeout_s > 0.0
            else float("inf")
        )
        while not rospy.is_shutdown():
            if self.route_waypoint_timeout_reached():
                await self._hold_direct_pd_current_pose("route_waypoint_timeout")
                return False, True
            state = self.latest_state_snapshot()
            if state is None:
                await self._hold_direct_pd_current_pose("stale_odom")
                return False, True
            position_error = float(np.linalg.norm(state[:3] - target))
            yaw_error = abs(angle_difference_rad(float(state[5]), yaw))
            if position_error <= self.pd_position_tolerance_m and yaw_error <= self.pd_yaw_tolerance_rad:
                return True, False

            if motion_guard is not None:
                decision = motion_guard.validate_tracking(start_state, state, turning=turning)
                if not decision.allowed:
                    rospy.logwarn("Direct-PD tracking rejected: %s", decision.reason)
                    await self._hold_direct_pd_current_pose("motion_guard")
                    return True, True

            collision_guard = self.direct_pd_collision_guard
            if collision_guard is not None:
                check = collision_guard.check_segment(state[:3], target)
                if not check.ready or check.collided:
                    rospy.logwarn(
                        "Direct-PD in-flight collision check preempted motion: %s",
                        check.reason,
                    )
                    await self._hold_direct_pd_current_pose("collision_guard")
                    return True, True

            if time.monotonic() >= observation_deadline:
                await self._hold_direct_pd_current_pose("observation_checkpoint")
                rospy.loginfo(
                    "Direct-PD observation checkpoint reached; requesting a fresh StarVLA route."
                )
                return True, True
            if time.monotonic() >= waypoint_deadline:
                rospy.logwarn("Direct-PD waypoint timed out before reaching its tolerance.")
                await self._hold_direct_pd_current_pose("waypoint_timeout")
                return False, True
            await asyncio.sleep(min(self.goal_wait_poll_s, 0.1))
        return False, True

    def switch_to_place_phase(self, reason: str) -> None:
        """Disarm the place gate when the pickup flips the phase to put.

        The pickup itself does not start the place subtask: right after it the
        policy can keep emitting grasp frames, and those must stay grasp
        frames.  The gate re-arms on the first navigation chunk in the put
        phase, or on place-position proximity.
        """
        self.place_gate_armed = False
        super().switch_to_place_phase(reason)
        if getattr(self, "two_segment_input_enabled", False):
            with self.lock:
                self.two_segment_rgb_frames.clear()
                self.two_segment_initial_image = None
                self.two_segment_pending_history_image = None
                self.two_segment_rgb_not_before = time.monotonic()
            rospy.loginfo(
                "Reset two-segment QwenOFT RGB context after %s; the next RGB frame "
                "will become the post-pickup segment initial frame.",
                reason,
            )

    def rgb_callback(self, msg: Any) -> None:
        """Retain camera-rate frames for the segment-local t-20 input."""
        if not self.manipulation_camera_allowed(msg):
            return
        super().rgb_callback(msg)
        if getattr(self, "rynnbrain_url", ""):
            image = np.asarray(self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8"), dtype=np.uint8).copy()
            with self.lock:
                if not self.manipulation_active:
                    self.rynnbrain_frame = (image, msg.header.stamp, str(msg.header.frame_id), time.monotonic())
        if not getattr(self, "two_segment_input_enabled", False):
            return
        with self.lock:
            if self.latest_rgb is not None:
                self.two_segment_rgb_frames.append(self.latest_rgb.copy())

    def _rynnbrain_camera_info_callback(self, msg: Any) -> None:
        values = tuple(float(msg.K[i]) for i in (0, 4, 2, 5))
        with self.lock:
            self.rynnbrain_camera_info = (values, int(msg.width), int(msg.height), str(msg.header.frame_id))

    async def _rynnbrain_ground(self, frame, info):
        from benchmark_eval.client.rynnbrain_grounding import infer, optical_to_world
        if frame is None or info is None:
            raise RuntimeError("RynnBrain requires a stamped RGB frame and calibrated CameraInfo")
        image, stamp, frame_id, captured = frame
        intrinsics, width, height, info_frame = info
        if time.monotonic() - captured > self.obs_timeout_s or stamp.to_nsec() <= 0:
            raise RuntimeError("RynnBrain RGB frame is stale or lacks a timestamp")
        if (frame_id != self.rynnbrain_optical_frame or info_frame != frame_id or
                (width, height) != (image.shape[1], image.shape[0])):
            raise RuntimeError("RGB, CameraInfo and configured optical frame must match")
        self.rynnbrain_tf.waitForTransform(self.rynnbrain_world_frame, frame_id, stamp, rospy.Duration(2.0))
        translation, quaternion = self.rynnbrain_tf.lookupTransform(self.rynnbrain_world_frame, frame_id, stamp)
        target = str(self.grasp_target_name).strip()
        if not target or target.lower() in {"object", "target", "target object"}:
            raise RuntimeError("RynnBrain needs a concrete target description")
        call = partial(infer, self.rynnbrain_url, image, intrinsics, target,
                       float(os.environ.get("BENCHMARK_RYNNBRAIN_TIMEOUT_S", "120")))
        text, box = await asyncio.get_running_loop().run_in_executor(None, call)
        world = optical_to_world(box[:3], translation, quaternion)
        return world, {"source": "rynnbrain_1_1_2b", "target": target, "frame": "world", "units": "m",
                       "point_semantics": "predicted_3d_box_center", "camera_frame": frame_id,
                       "image_stamp_ns": stamp.to_nsec(), "intrinsics": intrinsics,
                       "world_from_optical_translation": list(translation),
                       "world_from_optical_quaternion_xyzw": list(quaternion),
                       "box_camera": box, "model_response": text}

    def manipulation_camera_allowed(self, msg: Any) -> bool:
        if getattr(self, "manipulation_active", False):
            return False
        boundary = getattr(self, "manipulation_resume_wall_ns", 0)
        stamp = getattr(getattr(msg, "header", None), "stamp", None)
        if boundary and stamp is None:
            return False
        if boundary:
            stamp_ns = int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)
            if stamp_ns <= boundary:
                return False
        return True

    def depth_callback(self, msg: Any) -> None:
        if not self.manipulation_camera_allowed(msg):
            return
        super().depth_callback(msg)

    def manipulation_observation_ready(self) -> bool:
        if getattr(self, "manipulation_active", False):
            return False
        boundary = getattr(self, "manipulation_rgb_not_before", 0.0)
        if boundary <= 0.0:
            return True
        with self.lock:
            return self.latest_rgb is not None and self.latest_rgb_time > boundary

    def standardized_manipulation_tcp(self, operation: str) -> list[float]:
        """Placement uses the trajectory anchor; pickup requires backend preparation."""
        source = {"frame": "world", "units": "m", "point_semantics": "grasp_anchor"}
        if operation == "pick":
            raise RuntimeError("Physical pickup TCP requires prepare_pick_tcp acknowledgement")
        elif operation == "place":
            if self.place_position is None:
                raise RuntimeError("Physical placement requires the trajectory Place Position")
            tcp = tcp_coordinates(np.asarray(self.place_position).tolist())
            source.update(source="trajectory_place_position")
        else:
            raise ValueError(f"Unsupported manipulation TCP operation: {operation}")
        self.manipulation.setdefault("tcp_sources", {})[operation] = source
        return tcp

    def _manipulation_cancelled(self) -> bool:
        if rospy.is_shutdown():
            return True
        path = self.manipulation_model_state_file
        if not path:
            raise RuntimeError("Physical manipulation requires X500 native model-state monitoring")
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        stamp = float(state.get("timestamp", float("nan")))
        if not np.isfinite(stamp) or not -.05 <= time.time() - stamp <= self.obs_timeout_s:
            raise RuntimeError("X500 native state is stale or invalid during physical manipulation")
        telemetry = state.get("control_telemetry") or {}
        if telemetry.get("physical_control_error"):
            raise RuntimeError("X500 physical control failed: " + str(telemetry["physical_control_error"]))
        if telemetry.get("physical_control_valid") is not True:
            raise RuntimeError("X500 physical control is invalid during physical manipulation")
        return False

    async def _physical_manipulation(self, operation: str, reason: str) -> bool:
        record: dict[str, Any] = {"operation": operation, "reason": reason}
        self.manipulation["operations"].append(record)
        try:
            if self.manipulation_active:
                raise RuntimeError("Another physical manipulation operation is already active")
            if operation == "place" and not self.manipulation["carrying"]:
                raise RuntimeError("Physical placement requires a verified carried object")
            with self.lock:
                grounding_enabled = bool(getattr(self, "rynnbrain_url", "")) and operation == "pick"
                grounding_frame = self.rynnbrain_frame if grounding_enabled else None
                grounding_info = self.rynnbrain_camera_info if grounding_enabled else None
                self.manipulation_active = True
                self.latest_rgb = None
                self.latest_rgb_time = 0.0
                self.latest_depth = None
                self.latest_depth_time = 0.0
            operation_started = time.monotonic()
            completed = False
            try:
                if operation == "pick":
                    preparation = record["preparation"] = {}
                    record["stage"] = "prepare_pick_tcp"
                    if grounding_enabled:
                        point, source = await self._rynnbrain_ground(grounding_frame, grounding_info)
                        record["grounding"] = source
                        tcp = await self.manipulation_service.prepare_pick_grounded(
                            point, record=preparation, cancelled=self._manipulation_cancelled)
                        source["generation"] = preparation["request_id"]
                    else:
                        tcp = await self.manipulation_service.prepare_pick_tcp(
                            record=preparation, cancelled=self._manipulation_cancelled)
                        source = {"source": "backend_demo_candidate_search", "frame": "world", "units": "m",
                                  "point_semantics": "grasp_anchor", "generation": preparation["request_id"]}
                    self.manipulation.setdefault("tcp_sources", {})["pick"] = source
                else:
                    tcp = self.standardized_manipulation_tcp(operation)
                record["stage"] = operation
                record["tcp_source"] = self.manipulation.get("tcp_sources", {}).get(operation)
                response = await self.manipulation_service.execute(
                    operation, tcp, record=record, cancelled=self._manipulation_cancelled
                )
                self.manipulation["records"] = response.get("records", {})
                if operation == "pick":
                    self.manipulation["carrying"] = True
                    self.grasp_operation_completed = True
                    self.openpi_x500_state = True
                    self.switch_to_place_phase(reason)
                else:
                    self.manipulation["carrying"] = False
                    self.place_operation_completed = True
                    self.openpi_x500_state = False
                completed = True
            finally:
                # Drop every cached in-operation observation.  Each adapter must
                # resume from a new camera capture after the acknowledgement.
                with self.lock:
                    boundary = time.monotonic()
                    self.manipulation_rgb_not_before = boundary
                    self.manipulation_resume_wall_ns = time.time_ns()
                    self.latest_rgb = None
                    self.latest_rgb_time = 0.0
                    self.latest_depth = None
                    self.latest_depth_time = 0.0
                    self.rynnbrain_frame = None
                    self.two_segment_rgb_frames.clear()
                    if hasattr(self, "waypoint_observation"):
                        self.waypoint_observation = None
                    if hasattr(self, "step_history_use_final_frame"):
                        self.step_history_use_final_frame = False
                    if hasattr(self, "history_rgb_not_before"):
                        self.history_rgb_not_before = boundary
                    if hasattr(self, "route_waypoint_started_at"):
                        self.route_waypoint_started_at += boundary - operation_started
                    if hasattr(self, "eval_started_at"):
                        self.eval_started_at += boundary - operation_started
                    if hasattr(self, "rgb_wait_started_at"):
                        self.rgb_wait_started_at = boundary
                    if hasattr(self, "response_motion_waiting"):
                        self.response_motion_waiting = False
                        self.response_motion_reference = None
                    # Failure is terminal: callbacks/history stay paused until
                    # process exit, including when preparation failed.
                    self.manipulation_active = not completed
            return True
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}", completed_at=time.time())
            self.manipulation["error"] = record["error"]
            self.manipulation_active = True
            rospy.logerr("Physical %s failed: %s", operation, exc)
            self.write_result(f"{operation}_operation_failed")
            return False

    def save_request_obs(self, request: dict[str, Any]) -> None:
        if getattr(self, "manipulation_active", False):
            return
        super().save_request_obs(request)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]] | None:
        """Capture a time-aligned QwenOFT current/history pair when enabled."""
        if not self.manipulation_observation_ready():
            return None
        if not getattr(self, "two_segment_input_enabled", False):
            return super().snapshot()
        now = time.monotonic()
        with self.lock:
            if self.latest_rgb is None or self.latest_state is None:
                return None
            if (
                now - self.latest_rgb_time > self.obs_timeout_s
                or now - self.latest_odom_time > self.obs_timeout_s
            ):
                return None
            image = self.latest_rgb.copy()
            state = self.latest_state.copy()
            history = [item.copy() for item in self.history]
            if self.two_segment_initial_image is None:
                selected_history = image
            elif len(self.two_segment_rgb_frames) > self.two_segment_history_offset:
                selected_history = self.two_segment_rgb_frames[
                    -(self.two_segment_history_offset + 1)
                ]
            else:
                selected_history = self.two_segment_initial_image
            self.two_segment_pending_history_image = selected_history.copy()
        return image, state, history

    def two_segment_post_chunk_rgb_ready(self) -> bool:
        """Require a camera callback after the preceding chunk or phase reset."""
        if self.two_segment_rgb_not_before <= 0.0:
            return True
        with self.lock:
            return (
                self.latest_rgb is not None
                and self.latest_rgb_time > self.two_segment_rgb_not_before
            )

    def _arm_place_gate_after_navigation(self, reason: str) -> None:
        """Arm the place interpretation after the first put-phase navigation.

        A gate-free navigation chunk after the pickup is the observable sign
        that the policy has moved on to the place subtask.
        """
        if self.operation == "put" and not self.place_gate_armed:
            self.place_gate_armed = True
            rospy.loginfo(
                "Put-phase navigation observed after %s; manipulation gate now means place.",
                reason,
            )

    def _translation_route_waypoints(self) -> list[dict[str, Any]]:
        """Return ordered annotation waypoints that require translation.

        Collected runtime trajectories use start/turn/move.  Modern semantic
        trajectories use intermediate/grasp/place roles, while legacy
        navigation trajectories use reference/goal.  Excluding start and turn
        gives all three formats the same position-only progress contract.
        """
        targets: list[dict[str, Any]] = []
        for source_index, waypoint in enumerate(self.route_waypoints):
            if not isinstance(waypoint, dict):
                continue
            role = str(waypoint.get("role", "")).strip().lower()
            if role in {"", "start", "turn"}:
                continue
            position = waypoint.get("position")
            if not isinstance(position, (list, tuple)) or len(position) < 3:
                continue
            try:
                point = [float(position[index]) for index in range(3)]
            except (TypeError, ValueError):
                continue
            if not np.all(np.isfinite(point)):
                continue
            targets.append(
                {
                    "source_index": source_index,
                    "role": role,
                    "position": point,
                }
            )
        return targets

    def update_route_waypoint_progress(self, position: np.ndarray) -> None:
        """Advance ordered annotation-waypoint progress using position only."""
        current = np.asarray(position, dtype=np.float64).reshape(-1)
        while self.route_waypoint_index < len(self.route_translation_waypoints):
            target = self.route_translation_waypoints[self.route_waypoint_index]
            error = float(
                np.linalg.norm(current[:3] - np.asarray(target["position"], dtype=np.float64))
            )
            if error > self.route_waypoint_position_tolerance_m:
                return
            self.route_waypoint_index += 1
            self.route_waypoint_started_at = time.monotonic()
            rospy.loginfo(
                "Reached annotation translation waypoint %d/%d: role=%s source_index=%d "
                "position_error=%.3f tolerance=%.3f; reset waypoint timer.",
                self.route_waypoint_index,
                len(self.route_translation_waypoints),
                target["role"],
                target["source_index"],
                error,
                self.route_waypoint_position_tolerance_m,
            )

    def route_waypoint_timeout_reached(self) -> bool:
        """Fail once the current annotation translation waypoint exceeds its budget."""
        if self.route_waypoint_timed_out:
            return True
        if self.route_waypoint_timeout_s <= 0.0:
            return False
        if self.route_waypoint_index >= len(self.route_translation_waypoints):
            return False
        elapsed = time.monotonic() - self.route_waypoint_started_at
        if elapsed < self.route_waypoint_timeout_s:
            return False
        target = self.route_translation_waypoints[self.route_waypoint_index]
        self.route_waypoint_timed_out = True
        rospy.logwarn(
            "Annotation translation waypoint timed out: waypoint=%d/%d role=%s "
            "source_index=%d target=%s elapsed=%.3fs limit=%.3fs",
            self.route_waypoint_index + 1,
            len(self.route_translation_waypoints),
            target["role"],
            target["source_index"],
            target["position"],
            elapsed,
            self.route_waypoint_timeout_s,
        )
        self.write_result("route_waypoint_timeout")
        return True

    def _place_gate_ready(self, reason: str) -> bool:
        """Return whether a put-phase manipulation signal means "place"."""
        if self.place_gate_armed:
            return True
        if self.place_success:
            # With grasp and place positions close together the policy can
            # reach the place point while every chunk still carries the gate,
            # so navigation-based arming alone would never fire.
            self.place_gate_armed = True
            rospy.loginfo("Place gate armed by place-position proximity after %s.", reason)
            return True
        rospy.logwarn(
            "Ignoring manipulation signal after %s: still in the grasp subtask "
            "(residual grasp frame after the pickup), not a place action.",
            reason,
        )
        return False

    async def handle_response(
        self,
        response: dict[str, Any],
        base_state: np.ndarray,
        request_image: np.ndarray,
        request_id: int,
    ) -> bool:
        """Advance the explicit grasp -> put state machine on bbox routes."""
        if response.get("error"):
            rospy.logwarn("StarVLA server error: %s", response.get("error"))
            return False
        route = response.get("route") or {}
        route_type = str(route.get("route", "unknown"))
        if getattr(self, "two_segment_input_enabled", False) and route_type == "action":
            action_payload = response.get("action") or {}
            if action_payload.get("normalized", True) and not self.allow_normalized_action:
                rospy.logwarn(
                    "Two-segment QwenOFT server returned normalized action; skip execution. "
                    "Start the server with action unnormalization enabled."
                )
                return False
            horizon = np.asarray(action_payload.get("horizon"), dtype=np.float32)
            if horizon.ndim != 2 or horizon.shape[0] == 0 or horizon.shape[1] < 7:
                rospy.logwarn(
                    "Two-segment QwenOFT action must have shape [horizon, >=7], got %s",
                    horizon.shape,
                )
                return False
            return await self.handle_openpi_response({"actions": horizon}, base_state)
        if route_type == "bbox":
            self.save_bbox_overlay(request_id, request_image, response.get("bbox"))
            token_state = self.latest_state_snapshot()
            await self._hold_direct_pd_current_pose("bbox")
            if self.operation == "grasp":
                self.object_recognized = True
                self.object_recognition_request_id = request_id
                if self.evaluation_mode in {"full_task", "grasp_segment"} or getattr(self, "manipulation_mode", "none") != "none":
                    if self.kinematic_teleport:
                        self._update_stage_success(
                            {
                                "position": [
                                    float(base_state[0]),
                                    float(base_state[1]),
                                    float(base_state[2]),
                                ],
                                "yaw_rad": float(base_state[5]),
                                "phase": "pick",
                            }
                        )
                    # benchmark_collect hides the selected object after the
                    # grasp waypoint.  Evaluation follows that visual contract
                    # in every flight-control mode and never runs the physical
                    # pickup controller.
                    completed = await self._kinematic_pickup(
                        "benchmark_grasp_bbox"
                    )
                    self.grasp_operation_completed = bool(completed)
                    if not completed:
                        rospy.logerr("Benchmark grasp operation failed; remain in grasp phase.")
                        return False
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
                        self.write_result("grasp_completed")
                        return True
                else:
                    # Semantic navigation-only evaluates the same instruction
                    # phases but deliberately performs no scene mutation.
                    self.switch_to_place_phase("benchmark_navigation_grasp_bbox")
            elif self.operation == "put":
                self._update_stage_success(
                    {
                        "position": [float(base_state[0]), float(base_state[1]), float(base_state[2])],
                        "yaw_rad": float(base_state[5]),
                        "phase": "place",
                    }
                )
                if not self._place_gate_ready("bbox_route"):
                    return True
                self.place_target_recognized = True
                if self.evaluation_mode in {"full_task", "place_segment"} or getattr(self, "manipulation_mode", "none") != "none":
                    completed = await self._kinematic_place("benchmark_place_bbox")
                    self.place_operation_completed = bool(completed) and getattr(self, "manipulation_mode", "none") != "pick"
                    self.write_result(
                        "place_completed" if completed else "place_operation_failed"
                    )
                else:
                    self.write_result("bbox_place_stage_complete")
            rospy.loginfo(
                "Benchmark bbox stage complete: mode=%s next operation=%s target=%s",
                self.evaluation_mode,
                self.operation,
                self.target_name,
            )
            return True
        if route_type == "action":
            self._arm_place_gate_after_navigation("starvla_action_route")
            action_payload = response.get("action") or {}
            horizon = np.asarray(action_payload.get("horizon"), dtype=np.float32)
            if horizon.ndim == 2 and horizon.shape[0] > 0 and horizon.shape[1] >= 6:
                self.log_action_chunk(horizon, base_state, first_gate_index=None)
        return await super().handle_response(response, base_state, request_image, request_id)

    def odom_callback(self, msg: Any) -> None:
        super().odom_callback(msg)
        position = msg.pose.pose.position
        self.eval_path.append([float(position.x), float(position.y), float(position.z)])
        state = self.latest_state_snapshot()
        if state is not None:
            if hasattr(self, "route_translation_waypoints") and not getattr(self, "manipulation_active", False):
                self.update_route_waypoint_progress(state[:3])
            try:
                timestamp = float(msg.header.stamp.to_sec())
            except Exception:
                timestamp = time.time()
            sample = {
                "timestamp": timestamp,
                "position": [float(state[0]), float(state[1]), float(state[2])],
                "yaw_rad": float(state[5]),
                "phase": "pick" if self.operation == "grasp" else "place",
            }
            self.eval_pose_path.append(sample)
            self._update_stage_success(sample)

    def _update_stage_success(self, sample: dict[str, Any]) -> None:
        """Latch stage success once a pose satisfies distance, height, and yaw checks."""
        phase = str(sample.get("phase") or "").strip().lower()
        if phase == "pick":
            result = evaluate_interaction_readiness(
                [sample],
                target_position=self.grasp_object_position,
                distance_threshold_m=self.interaction_distance_threshold_m,
                yaw_threshold_rad=self.interaction_yaw_threshold_rad,
                expected_phase="pick",
                use_3d_distance=self.interaction_use_3d_distance,
                z_offset_min_m=self.interaction_z_offset_min_m,
                z_offset_max_m=self.interaction_z_offset_max_m,
            )
            self.grasp_success_details = result
            self.grasp_success = self.grasp_success or result.success
        elif phase == "place":
            result = evaluate_interaction_readiness(
                [sample],
                target_position=self.place_position,
                distance_threshold_m=self.interaction_distance_threshold_m,
                yaw_threshold_rad=self.interaction_yaw_threshold_rad,
                expected_phase="place",
                use_3d_distance=self.interaction_use_3d_distance,
                z_offset_min_m=self.interaction_z_offset_min_m,
                z_offset_max_m=self.interaction_z_offset_max_m,
            )
            self.place_success_details = result
            self.place_success = self.place_success or result.success

    def elapsed_s(self) -> float:
        return time.monotonic() - self.eval_started_at

    def current_position(self) -> np.ndarray | None:
        state = self.latest_state_snapshot()
        if state is None:
            return None
        return np.asarray(state[:3], dtype=np.float64)

    def current_success_criteria(self) -> SuccessCriteriaResult:
        state = self.latest_state_snapshot()
        current_position = None if state is None else np.asarray(state[:3], dtype=np.float64)
        current_yaw = None if state is None else float(state[5])
        return evaluate_success_criteria(
            current_position=current_position,
            current_yaw_rad=current_yaw,
            goal_position=self.eval_goal,
            position_tolerance_m=self.success_threshold_m,
            object_recognition_required=self.require_object_recognition,
            object_recognized=self.object_recognized,
            orientation_mode=self.orientation_mode,
            yaw_tolerance_rad=self.final_yaw_tolerance_rad,
            endpoint_yaw_rad=self.goal_yaw_rad,
            place_position=self.place_position,
        )

    def navigation_error(self) -> float | None:
        return self.current_success_criteria().position_error_m

    def success_reached(self) -> bool:
        return evaluation_success_reached(
            self.evaluation_mode,
            self.current_success_criteria(),
            self.task_success_reached(),
        )

    def task_success_reached(self) -> bool:
        physical_mode = getattr(self, "manipulation_mode", "none")
        if physical_mode != "none":
            if self.evaluation_mode == "grasp_segment":
                return bool(self.grasp_operation_completed)
            if physical_mode == "pick":
                return bool(self.grasp_operation_completed and self.place_navigation_completed)
            return bool(self.grasp_operation_completed and self.place_operation_completed and self.place_target_recognized)
        if self.evaluation_mode == "grasp_segment":
            return bool(self.grasp_success and self.grasp_operation_completed)
        if self.evaluation_mode == "place_segment":
            return bool(self.place_success and self.place_operation_completed and self.place_target_recognized)
        return (
            self.grasp_success
            and self.place_success
            and self.grasp_operation_completed
            and self.place_operation_completed
            and self.place_target_recognized
        )

    def write_result(self, reason: str) -> None:
        if self.result_written:
            return
        self.result_written = True
        final = self.current_position()
        criteria = self.current_success_criteria()
        task_success = self.task_success_reached()
        navigation_success = evaluation_success_reached(
            self.evaluation_mode, criteria, task_success
        )
        physical_mode = getattr(self, "manipulation_mode", "none") != "none"
        if physical_mode:
            # The final physical placement criterion is deliberately undefined.
            # Completion evidence is reported separately from task success.
            navigation_success = None
        if reason in {"path_deviation", "path_deviation_data_error"} or getattr(self, "manipulation", {}).get("error"):
            navigation_success = False
        error = criteria.position_error_m
        oracle_success = False
        if self.eval_goal is not None and self.eval_path:
            oracle_success = min(
                float(np.linalg.norm(np.asarray(point, dtype=np.float64) - self.eval_goal))
                for point in self.eval_path
            ) <= self.success_threshold_m
        payload = {
            "mode": "automated_centroid_navigation",
            "policy_protocol": self.policy_protocol,
            "reason": reason,
            "sr_excluded": bool(getattr(self, "sr_excluded", False)),
            "failure_details": getattr(self, "failure_details", None),
            "path_deviation": getattr(self, "path_deviation_details", None),
            # ``success`` follows the selected evaluation mode.  The
            # interaction fields below remain primitive observations and are
            # never promoted to true for navigation-only data.
            "success": navigation_success,
            "evaluation_mode": self.evaluation_mode,
            "grasp_success": bool(self.grasp_operation_completed) if physical_mode else self.grasp_success,
            "place_success": None if physical_mode else self.place_success,
            "route_kind": self.route_kind,
            "route_roles": self.route_roles,
            "route_waypoint_progress": {
                "completed": self.route_waypoint_index,
                "total": len(self.route_translation_waypoints),
                "timeout_s": self.route_waypoint_timeout_s,
                "position_tolerance_m": self.route_waypoint_position_tolerance_m,
                "timed_out": self.route_waypoint_timed_out,
            },
            "stage_completion": {
                "grasp_operation_completed": self.grasp_operation_completed,
                "place_target_recognized": self.place_target_recognized,
                "place_operation_completed": self.place_operation_completed,
            },
            "pick_manipulation_pose": self.pick_manipulation_pose,
            "manipulation": getattr(self, "manipulation", {"mode": "none"}),
            "place_navigation_completed": getattr(self, "place_navigation_completed", False),
            "task_completed": bool(task_success) if not getattr(self, "manipulation", {}).get("error") else False,
            "success_criteria": {
                **criteria.as_dict(),
                "task_success": None if physical_mode else task_success,
                "grasp_success": bool(self.grasp_operation_completed) if physical_mode else self.grasp_success,
                "place_success": None if physical_mode else self.place_success,
                "interaction_distance_threshold_m": self.interaction_distance_threshold_m,
                "interaction_yaw_threshold_rad": self.interaction_yaw_threshold_rad,
                "interaction_use_3d_distance": self.interaction_use_3d_distance,
                "grasp": (
                    self.grasp_success_details.as_dict()
                    if self.grasp_success_details is not None
                    else None
                ),
                "place": (
                    self.place_success_details.as_dict()
                    if self.place_success_details is not None
                    else None
                ),
            },
            "oracle_success": oracle_success,
            "navigation_error_m": error,
            "start_position": self.eval_start.tolist() if self.eval_start is not None else None,
            "goal_position": self.eval_goal.tolist() if self.eval_goal is not None else None,
            "final_position": final.tolist() if final is not None else None,
            "path": self.eval_path,
            "pose_path": self.eval_pose_path,
            "inference_steps": self.step_count,
            "object_recognition_request_id": self.object_recognition_request_id,
            "final_operation": self.operation,
            "final_target_name": self.target_name,
            "place_gate_armed": self.place_gate_armed,
            "openpi_x500_state": self.openpi_x500_state,
            "two_segment_input": getattr(self, "two_segment_input_enabled", False),
            "metadata": self.metadata,
            "instruction": self.instruction,
            "execution": {
                "use_ego": self.use_ego,
                "transport_to_waypoint": self.transport_to_waypoint,
                "kinematic_teleport": self.kinematic_teleport,
                "mode": (
                    "kinematic_teleport"
                    if self.kinematic_teleport
                    else "transport"
                    if self.transport_to_waypoint
                    else "ego"
                    if self.use_ego
                    else "direct_pd"
                ),
                "direct_pd_yaw_smoothing": self.direct_pd_yaw_smoothing,
                "direct_pd_yaw_max_step_rad": self.direct_pd_yaw_max_step_rad,
                "direct_pd_yaw_ema_alpha": self.direct_pd_yaw_ema_alpha,
                "direct_pd_waypoint_min_interval_s": self.direct_pd_waypoint_min_interval_s,
            },
        }
        self.result_path.parent.mkdir(parents=True, exist_ok=True)
        self.result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rospy.loginfo("Automated benchmark finished: reason=%s success=%s result=%s", reason, payload["success"], self.result_path)

    async def execute_action_horizon(self, base_state: np.ndarray, horizon: np.ndarray) -> bool:
        """Execute a router horizon through EGO, direct PD, or teleport transport."""
        if getattr(self, "manipulation_active", False):
            raise RuntimeError("VLA navigation cannot execute during physical manipulation")
        if horizon.ndim != 2 or horizon.shape[0] == 0:
            rospy.logwarn("No action horizon point available for benchmark execution.")
            return False

        if self.kinematic_teleport:
            indices = self.select_horizon_indices(int(horizon.shape[0]))
            if not indices:
                rospy.logwarn("No kinematic action horizon point selected.")
                return False
            rospy.logdebug(
                "Executing OpenPI horizon with pinned kinematic teleports: raw_len=%d selected_indices=%s",
                horizon.shape[0],
                indices,
            )
            for sequence_index, horizon_idx in enumerate(indices, start=1):
                x, y, z, yaw = self.ego_action_to_world_goal(
                    base_state, horizon[horizon_idx]
                )
                self.on_action_waypoint_started()
                rospy.logdebug(
                    "Kinematic horizon waypoint %d/%d: horizon_idx=%d "
                    "action=%s world=(%.3f, %.3f, %.3f, %.3f)",
                    sequence_index,
                    len(indices),
                    horizon_idx,
                    np.asarray(horizon[horizon_idx, :6], dtype=np.float32).tolist(),
                    x,
                    y,
                    z,
                    yaw,
                )
                self.write_goal_event(
                    x,
                    y,
                    z,
                    yaw,
                    source="benchmark_eval_kinematic_teleport",
                    control_mode="kinematic_teleport",
                    teleport=True,
                    teleport_hold_sec=0.0,
                    teleport_hold_until_release=True,
                )
                reached = await self.wait_until_goal_reached(
                    x,
                    y,
                    z,
                    yaw,
                    position_tolerance_m=self.pd_position_tolerance_m,
                    yaw_tolerance_rad=self.pd_yaw_tolerance_rad,
                    timeout_s=self.kinematic_waypoint_timeout_s,
                    allow_skip=False,
                    goal_label="pinned kinematic waypoint",
                )
                if not reached:
                    return False
                if self.kinematic_waypoint_hold_s > 0.0:
                    await asyncio.sleep(self.kinematic_waypoint_hold_s)
                if not await self.on_action_waypoint_executed():
                    return False
            rospy.logdebug(
                "Completed pinned kinematic action chunk; requesting the next observation."
            )
            return True

        if self.transport_to_waypoint:
            horizon_idx = int(horizon.shape[0] - 1)
            x, y, z, yaw = self.ego_action_to_world_goal(base_state, horizon[horizon_idx])
            self.on_action_waypoint_started()
            self.write_goal_event(
                x,
                y,
                z,
                yaw,
                source="benchmark_eval_transport",
                control_mode="transport",
                teleport=True,
                teleport_hold_sec=self.transport_hold_s,
            )
            rospy.logdebug(
                "Transported StarVLA horizon endpoint: horizon_idx=%d pos=(%.3f, %.3f, %.3f) yaw=%.3f",
                horizon_idx,
                x,
                y,
                z,
                yaw,
            )
            reached = await self.wait_until_goal_reached(
                x,
                y,
                z,
                yaw,
                position_tolerance_m=self.pd_position_tolerance_m,
                yaw_tolerance_rad=self.pd_yaw_tolerance_rad,
                timeout_s=self.pd_goal_timeout_s,
                allow_skip=False,
                goal_label="transported StarVLA endpoint",
            )
            if reached:
                reached = await self.on_action_waypoint_executed()
            return reached

        if self.use_ego:
            return await super().execute_action_horizon(base_state, horizon)

        indices = self.select_horizon_indices(int(horizon.shape[0]))
        if not indices:
            rospy.logwarn("No direct-PD action horizon point selected.")
            return False
        rospy.logdebug(
            "Executing StarVLA horizon with direct PD: raw_len=%d selected_indices=%s",
            horizon.shape[0],
            indices,
        )
        motion_guard = self.direct_pd_motion_guard
        raw_goals = [
            self.ego_action_to_world_goal(base_state, horizon[horizon_idx])
            for horizon_idx in indices
        ]
        raw_yaws = [goal[3] for goal in raw_goals]
        if len(raw_goals) > 1:
            max_position_step = max(
                float(
                    np.linalg.norm(
                        np.asarray(raw_goals[index][:3], dtype=np.float64)
                        - np.asarray(raw_goals[index - 1][:3], dtype=np.float64)
                    )
                )
                for index in range(1, len(raw_goals))
            )
            max_yaw_step = max(
                abs(angle_difference_rad(raw_yaws[index], raw_yaws[index - 1]))
                for index in range(1, len(raw_yaws))
            )
            rospy.logdebug(
                "Direct-PD horizon raw deltas: max_position_step=%.3fm max_yaw_step=%.3frad",
                max_position_step,
                max_yaw_step,
            )
        if self.direct_pd_yaw_smoothing:
            smoothed_yaws = smooth_yaw_targets(
                raw_yaws,
                initial_yaw=float(base_state[5]),
                max_step_rad=self.direct_pd_yaw_max_step_rad,
                ema_alpha=self.direct_pd_yaw_ema_alpha,
            )
        else:
            smoothed_yaws = np.asarray(raw_yaws, dtype=np.float64)
        last_dispatch = 0.0
        observation_deadline = (
            time.monotonic() + self.direct_pd_observation_interval_s
            if motion_guard is not None
            and self.direct_pd_observation_preemption_enabled
            else float("inf")
        )
        for sequence_index, horizon_idx in enumerate(indices, start=1):
            if motion_guard is not None and time.monotonic() >= observation_deadline:
                await self._hold_direct_pd_current_pose("observation_checkpoint")
                rospy.loginfo(
                    "Direct-PD action chunk checkpoint reached before waypoint %d/%d; "
                    "requesting a fresh StarVLA route.",
                    sequence_index,
                    len(indices),
                )
                return True
            x, y, z, raw_yaw = raw_goals[sequence_index - 1]
            yaw = float(smoothed_yaws[sequence_index - 1])
            if motion_guard is not None:
                decision = motion_guard.validate_action(horizon[horizon_idx])
                if not decision.allowed:
                    rospy.logwarn(
                        "Rejected StarVLA direct-PD action at horizon_idx=%d: %s",
                        horizon_idx,
                        decision.reason,
                    )
                    await self._hold_direct_pd_current_pose("rejected_action")
                    return True
            dispatch_state = self.latest_state_snapshot()
            if dispatch_state is None:
                rospy.logwarn("Direct-PD has no fresh odometry before waypoint dispatch.")
                return False
            guard = self.direct_pd_collision_guard
            if guard is not None:
                check = guard.check_segment(dispatch_state[:3], np.asarray([x, y, z], dtype=np.float64))
                if not check.ready:
                    rospy.logwarn(
                        "Direct-PD collision guard became unavailable during inference: %s; "
                        "ending horizon without motion.",
                        check.reason,
                    )
                    return True
                if check.collided:
                    # A collision only ends this action horizon.  The caller's
                    # normal loop then requests a fresh image/action, leaving
                    # detour selection to StarVLA rather than EGO planning.
                    safe = check.last_safe
                    if safe is None:
                        rospy.logwarn(
                            "Direct-PD collision guard reports the current position occupied; "
                            "ending horizon without motion for a fresh observation."
                        )
                        return True
                    safe_goal = tuple(float(value) for value in safe)
                    rospy.logwarn(
                        "Direct-PD collision guard truncated horizon at waypoint %d/%d: "
                        "collision_index=%s safe=(%.3f, %.3f, %.3f)",
                        sequence_index,
                        len(indices),
                        check.collision_index,
                        safe_goal[0],
                        safe_goal[1],
                        safe_goal[2],
                    )
                    self.write_goal_event(
                        safe_goal[0],
                        safe_goal[1],
                        safe_goal[2],
                        yaw,
                        source="benchmark_eval_direct_pd_collision_guard",
                        control_mode="direct_pd",
                    )
                    rospy.loginfo(
                        "Submitted direct-PD safety stop; ending horizon for fresh StarVLA inference."
                    )
                    # Let the controller absorb the incoming velocity before
                    # evaluating the stop.  Without this short brake window,
                    # the first odometry sample can already be inside the
                    # tolerance even though the vehicle is still overshooting.
                    await asyncio.sleep(1.0)
                    stopped = await self.wait_until_goal_reached(
                        safe_goal[0],
                        safe_goal[1],
                        safe_goal[2],
                        yaw,
                        position_tolerance_m=min(
                            self.pd_position_tolerance_m,
                            max(guard.sample_step_m * 2.0, 0.10),
                        ),
                        yaw_tolerance_rad=self.pd_yaw_tolerance_rad,
                        timeout_s=self.pd_goal_timeout_s,
                        allow_skip=False,
                        goal_label="direct-PD collision-guard safety stop",
                    )
                    return bool(stopped)
            if last_dispatch > 0.0 and self.direct_pd_waypoint_min_interval_s > 0.0:
                remaining = self.direct_pd_waypoint_min_interval_s - (time.monotonic() - last_dispatch)
                if remaining > 0.0:
                    await asyncio.sleep(remaining)
            self.on_action_waypoint_started()
            self.write_goal_event(
                x,
                y,
                z,
                yaw,
                source="benchmark_eval_direct_pd",
                control_mode="direct_pd",
            )
            rospy.logdebug(
                "Submitted direct-PD waypoint %d/%d: horizon_idx=%d pos=(%.3f, %.3f, %.3f) yaw=%.3f",
                sequence_index,
                len(indices),
                horizon_idx,
                x,
                y,
                z,
                yaw,
            )
            yaw_filter_delta = angle_difference_rad(float(raw_yaw), yaw)
            if self.direct_pd_yaw_smoothing and abs(yaw_filter_delta) > 0.03:
                rospy.logdebug(
                    "Direct-PD yaw smoothed: horizon_idx=%d raw_yaw=%.3f target_yaw=%.3f",
                    horizon_idx,
                    raw_yaw,
                    yaw,
                )
            last_dispatch = time.monotonic()
            if motion_guard is not None:
                reached, preempted = await self._monitor_direct_pd_waypoint(
                    dispatch_state,
                    (x, y, z, yaw),
                    horizon[horizon_idx],
                    observation_deadline,
                )
                if preempted:
                    if reached:
                        reached = await self.on_action_waypoint_executed()
                    return bool(reached)
            else:
                reached = await self.wait_until_goal_reached(
                    x,
                    y,
                    z,
                    yaw,
                    position_tolerance_m=self.pd_position_tolerance_m,
                    yaw_tolerance_rad=self.pd_yaw_tolerance_rad,
                    timeout_s=self.pd_goal_timeout_s,
                    allow_skip=False,
                    goal_label="direct-PD StarVLA waypoint",
                )
            if not reached:
                return False
            if not await self.on_action_waypoint_executed():
                return False
        return True

    def on_action_waypoint_started(self) -> None:
        """Optional hook called immediately before dispatching one action waypoint."""

    async def on_action_waypoint_executed(self) -> bool:
        """Optional hook for policy-specific history counted in executed waypoints."""
        return True

    async def _kinematic_pickup(self, reason: str) -> bool:
        """Match collect: hide the object at pickup without moving any scene prim."""
        if getattr(self, "manipulation_mode", "none") != "none":
            return await self._physical_manipulation("pick", reason)
        if not self.grasp_success:
            rospy.logwarn(
                "Rejected kinematic pickup after %s: manipulation gate is outside the "
                "configured grasp distance/yaw thresholds.",
                reason,
            )
            return False
        token_state = self.latest_state_snapshot()
        token_pose = None
        if token_state is not None:
            token_pose = {
                "position": [float(value) for value in token_state[:3]],
                "yaw_rad": float(token_state[5]),
                "phase": "pick",
            }
        completed = await self.set_target_object_visibility(
            False, f"{reason}_kinematic_pickup"
        )
        self.grasp_operation_completed = bool(completed)
        if completed:
            self.pick_manipulation_pose = token_pose
        return bool(completed)

    async def _kinematic_place(self, reason: str) -> bool:
        """Record a valid place gate while leaving the grasped object hidden.

        benchmark_collect never moves the object to the annotated place pose;
        that coordinate is an interaction-readiness target for navigation.
        """
        if getattr(self, "manipulation_mode", "none") == "pick":
            self.place_navigation_completed = True
            return True
        if getattr(self, "manipulation_mode", "none") == "manip":
            return await self._physical_manipulation("place", reason)
        if not self.place_success:
            rospy.logwarn(
                "Rejected kinematic placement after %s: manipulation gate is outside the "
                "configured place distance/yaw thresholds.",
                reason,
            )
            return False
        self.place_operation_completed = True
        rospy.loginfo(
            "Recorded collect-compatible placement after %s: scene object %s "
            "remains hidden and its pose is unchanged.",
            reason,
            self.scene_object_name,
        )
        return True

    def build_openpi_request(self, image: np.ndarray, state: np.ndarray) -> dict[str, Any]:
        """Build the native OpenPI U2Bench observation used during training."""
        if self.openpi_initial_image is None:
            self.openpi_initial_image = np.asarray(image, dtype=np.uint8).copy()
        return build_openpi_observation(
            initial_image=self.openpi_initial_image,
            current_image=image,
            state=state,
            instruction=self.instruction,
            x500_state=self.openpi_x500_state,
        )

    def build_request(
        self, image: np.ndarray, state: np.ndarray, history: list[np.ndarray]
    ) -> dict[str, Any]:
        """Build either the legacy request or the two-segment QwenOFT request."""
        if not getattr(self, "two_segment_input_enabled", False):
            return super().build_request(image, state, history)
        if self.two_segment_instructions is None:
            raise RuntimeError("Two-segment instructions were not initialized")

        current_image = np.asarray(image, dtype=np.uint8).copy()
        with self.lock:
            if self.two_segment_initial_image is None:
                self.two_segment_initial_image = current_image.copy()
                self.two_segment_rgb_frames.clear()
                self.two_segment_rgb_frames.append(current_image.copy())
            initial_image = self.two_segment_initial_image.copy()
            buffered_frames = list(self.two_segment_rgb_frames)
            pending_history_image = self.two_segment_pending_history_image
            self.two_segment_pending_history_image = None

        if pending_history_image is not None:
            history_image = pending_history_image.copy()
        elif len(buffered_frames) > self.two_segment_history_offset:
            history_image = buffered_frames[-(self.two_segment_history_offset + 1)].copy()
        else:
            history_image = initial_image.copy()

        post_pickup = self.operation == "put"
        segment_instruction = self.two_segment_instructions[1 if post_pickup else 0]
        language = build_two_segment_language(segment_instruction, post_pickup)
        self.request_id += 1
        task = {
            "instruction": segment_instruction,
            "prompt": language,
            "target_name": self.target_name,
            "operation": self.operation,
            "input_mode": "two_segment_qwenoft",
        }
        obs: dict[str, Any] = {
            # The StarVLA server forms model images as [obs.image] + obs.history.
            # This layout therefore yields the training order
            # [segment_initial, max(segment_start,t-20), current].
            "image": initial_image,
            "history": [history_image, current_image],
        }
        if self.send_state:
            obs["state"] = np.asarray(state, dtype=np.float32)
            obs["state_frame"] = "world_rpy"
        return {
            "protocol": PROTOCOL,
            "request_id": self.request_id,
            "timestamp": time.time(),
            "task": task,
            "obs": obs,
        }

    def log_policy_request(self, request: dict[str, Any]) -> None:
        """Log one compact, complete summary for an outbound inference request."""
        if self.policy_protocol == "openpi":
            prompt = str(request.get("prompt", ""))
            images = [
                request.get("image_initial"),
                request.get("image_current"),
            ]
            task_parameters: dict[str, Any] = {
                "phase": self.operation,
                "x500_state": self.openpi_x500_state,
            }
            state = request.get("state")
        else:
            task = request.get("task") if isinstance(request.get("task"), dict) else {}
            obs = request.get("obs") if isinstance(request.get("obs"), dict) else {}
            prompt = str(task.get("prompt") or task.get("instruction") or "")
            history = obs.get("history")
            if not isinstance(history, (list, tuple)):
                history = []
            if self.policy_protocol == "qwenfast" and "rgb_frames" in obs:
                images = obs["rgb_frames"]
            elif self.policy_protocol == "qwenfast" and "segment_start_image" in obs:
                images = [obs.get("segment_start_image"), obs.get("history_20_image"), obs.get("image")]
            else:
                images = [obs.get("image"), *history]
            task_parameters = {
                "phase": task.get("operation", self.operation),
                "target_name": task.get("target_name", self.target_name),
                "input_mode": task.get("input_mode", "legacy"),
            }
            if "rgb_frame_identity" in obs:
                task_parameters["rgb_frame_identity"] = obs["rgb_frame_identity"]
            if self.policy_protocol == "qwenfast" and not getattr(self, "step_history_use_final_frame", False):
                task_parameters.update(
                    {
                        "subtask": task.get("subtask"),
                        "catch_target": task.get("catch_target"),
                        "place_target": task.get("place_target"),
                        "x500_state": task.get("x500_state"),
                        "history_keyframe_values": obs.get("history_keyframe_values", []),
                    }
                )
            state = obs.get("state")

        image_shapes = [
            list(np.asarray(item).shape) if item is not None else None
            for item in images
        ]
        parameters = {
            "protocol": self.policy_protocol,
            "request_id": request.get("request_id", self.step_count + 1),
            **task_parameters,
            "image_count": len(images),
            "image_shapes": image_shapes,
            "history_buffer_frames": len(self.two_segment_rgb_frames)
            if self.two_segment_input_enabled
            else len(images) - 1,
            "history_offset_frames": self.two_segment_history_offset
            if self.two_segment_input_enabled
            else None,
            "state": np.asarray(state, dtype=np.float32).reshape(-1).tolist()
            if state is not None
            else None,
        }
        rospy.loginfo(
            "Submitting policy request:\n"
            "trajectory_id=%s\n"
            "difficulty=%s\n"
            "category=%s\n"
            "full_prompt=%s\n"
            "parameters=%s",
            self.trajectory_id or "<unknown>",
            self.trajectory_difficulty or "<unknown>",
            self.trajectory_category or "<unknown>",
            prompt,
            json.dumps(parameters, ensure_ascii=False, separators=(",", ":")),
        )

    def log_action_chunk(
        self,
        actions: np.ndarray,
        base_state: np.ndarray,
        *,
        first_gate_index: int | None,
    ) -> None:
        """Print only the final horizon row and its decoded world target."""
        action_chunk = np.asarray(actions, dtype=np.float32)
        if action_chunk.ndim != 2 or action_chunk.shape[0] == 0 or action_chunk.shape[1] < 6:
            rospy.logwarn("Cannot log invalid action chunk shape: %s", action_chunk.shape)
            return
        final_index = int(action_chunk.shape[0] - 1)
        final_action = action_chunk[final_index]
        x, y, z, yaw = self.ego_action_to_world_goal(base_state, final_action[:6])
        rospy.loginfo(
            "Received action chunk: shape=%s first_gate_index=%s gate_threshold=%.3f\n"
            "final_horizon=%02d action=%s world=[%.6f,%.6f,%.6f,%.6f]",
            list(action_chunk.shape),
            first_gate_index,
            self.openpi_gate_threshold,
            final_index + 1,
            json.dumps(final_action.tolist(), separators=(",", ":")),
            x,
            y,
            z,
            yaw,
        )

    def openpi_post_chunk_rgb_ready(self) -> bool:
        """Return whether RGB is strictly newer than the completed action chunk."""
        if self.openpi_rgb_not_before <= 0.0:
            return True
        with self.lock:
            return self.latest_rgb is not None and self.latest_rgb_time > self.openpi_rgb_not_before

    async def handle_openpi_response(self, response: dict[str, Any], base_state: np.ndarray) -> bool:
        """Execute a native OpenPI 16x7 body-delta/gate response."""
        try:
            horizon, _gate, first_gate_index = parse_openpi_action_chunk(
                response, self.openpi_gate_threshold
            )
        except ValueError as exc:
            rospy.logwarn("Invalid OpenPI response: %s", exc)
            return False
        actions = np.asarray(response.get("actions"), dtype=np.float32)
        self.log_action_chunk(
            actions,
            base_state,
            first_gate_index=first_gate_index,
        )
        if first_gate_index is None:
            self._arm_place_gate_after_navigation("openpi_navigation_chunk")
            return await self.execute_action_horizon(base_state, horizon)

        # Each action row contains both a pose target and the manipulation
        # gate.  Execute through the first gated row, then discard every later
        # row in this chunk so repeated padded grasp frames cannot be mistaken
        # for a second manipulation phase.
        executable_horizon = horizon[: first_gate_index + 1]
        discarded_count = int(horizon.shape[0] - executable_horizon.shape[0])
        rospy.loginfo(
            "OpenPI manipulation gate first appeared at horizon_idx=%d; "
            "executing %d row(s) and discarding %d trailing row(s).",
            first_gate_index,
            executable_horizon.shape[0],
            discarded_count,
        )
        if not await self.execute_action_horizon(base_state, executable_horizon):
            return False

        interaction_state = self.latest_state_snapshot()
        if interaction_state is None:
            rospy.logwarn(
                "No fresh odometry after the gated OpenPI prefix; using its request-time state "
                "for interaction-readiness metrics."
            )
            interaction_state = base_state

        if (self.operation == "grasp" and not self.openpi_x500_state
                and getattr(self, "manipulation_mode", "none") == "none"):
            self.openpi_x500_state = True
            rospy.loginfo(
                "Latched OpenPI x500_state=true after the first grasp gate; "
                "all subsequent prompts will report the gripper as holding the object."
            )

        await self._hold_direct_pd_current_pose("openpi_manipulation_gate")
        sample = {
            "position": [
                float(interaction_state[0]),
                float(interaction_state[1]),
                float(interaction_state[2]),
            ],
            "yaw_rad": float(interaction_state[5]),
            "phase": "pick" if self.operation == "grasp" else "place",
        }
        self._update_stage_success(sample)
        if self.operation == "grasp":
            self.object_recognized = True
            if self.evaluation_mode in {"full_task", "grasp_segment"} or getattr(self, "manipulation_mode", "none") != "none":
                completed = await self._kinematic_pickup("benchmark_openpi_gate")
                self.grasp_operation_completed = bool(completed)
                if completed:
                    self.pick_manipulation_pose = sample.copy()
                if completed and self.evaluation_mode == "grasp_segment":
                    self.write_result("grasp_completed")
                return bool(completed)
            self.switch_to_place_phase("benchmark_openpi_navigation_gate")
            return True

        if not self._place_gate_ready("openpi_manipulation_gate"):
            # Residual grasp frame right after the pickup: hold (already done
            # above) and re-observe without placing and without ending the run.
            return True
        self.place_target_recognized = True
        if self.evaluation_mode in {"full_task", "place_segment"} or getattr(self, "manipulation_mode", "none") != "none":
            completed = await self._kinematic_place("benchmark_openpi_gate")
            self.place_operation_completed = bool(completed) and getattr(self, "manipulation_mode", "none") != "pick"
            self.write_result("place_completed" if completed else "place_operation_failed")
            return bool(completed)
        self.write_result("openpi_place_stage_complete")
        return True

    async def run_once_connected(self, websocket: Any) -> None:
        raw_metadata = await asyncio.wait_for(websocket.recv(), timeout=self.server_timeout_s)
        if self.policy_protocol == "openpi":
            self.metadata = unpack_openpi_message(raw_metadata)
        else:
            self.metadata = msgpack.unpackb(raw_metadata, raw=False)
        if self.policy_protocol == "qwenfast":
            if not isinstance(self.metadata, dict) or self.metadata.get("protocol") != self.wire_protocol:
                raise RuntimeError(f"Connected endpoint is not a QwenFast server: {self.metadata!r}")
            if self.wire_protocol in {
                "crossfly_qwenoft_router_v1",
                "crossfly_qwenfast_token_v1",
                "crossfly_qwenpi_token_v1",
                "crossfly_qwengr00t_token_v1",
            }:
                action_cfg = self.metadata.get("action") or {}
                if (
                    action_cfg.get("frame") != "ego"
                    or int(action_cfg.get("horizon", -1)) != 36
                    or int(action_cfg.get("dim", -1)) != 6
                    or action_cfg.get("normalized") is not False
                    or action_cfg.get("use_delta_action") is not False
                ):
                    raise RuntimeError(f"Unsupported CrossFly action contract: {action_cfg!r}")
            history_cfg = self.metadata.get("history") or {}
            if getattr(self, "image_input_mode", None) in {"openfly", "orchestration", "server_contract"}:
                self.configure_rgb_frame_contract(self.metadata)
            elif getattr(self, "image_input_mode", None) == "step_history":
                if history_cfg.get("order") != "segment_start_then_history_then_current":
                    raise RuntimeError(f"QwenFast server does not use current-frame history: {history_cfg!r}")
                if int(history_cfg.get("history_steps", -1)) != self.history_offset_steps:
                    raise RuntimeError(f"QwenFast history step offset differs from client: {history_cfg!r}")
        router_metadata = self.metadata.get("router", {}) if isinstance(self.metadata, dict) else {}
        if self.wire_protocol in {
            "crossfly_qwenoft_router_v1",
            "crossfly_qwenfast_token_v1",
            "crossfly_qwenpi_token_v1",
            "crossfly_qwengr00t_token_v1",
        } and router_metadata.get("action_route_format") != "token":
            raise RuntimeError(f"Unsupported CrossFly route contract: {router_metadata!r}")
        self.server_action_route_format = str(router_metadata.get("action_route_format", "unknown"))
        rospy.loginfo("Policy server metadata (%s): %s", self.policy_protocol, self.metadata)

        while not rospy.is_shutdown():
            if self.route_waypoint_timeout_reached():
                return
            if self.stop_on_success and self.success_reached():
                self.write_result("success")
                return
            if self.step_count >= self.max_steps:
                self.write_result("max_steps")
                return
            if self.eval_timeout_s > 0 and self.elapsed_s() >= self.eval_timeout_s:
                self.write_result("timeout")
                return

            if not self.manipulation_observation_ready():
                await asyncio.sleep(0.02)
                continue

            # GridMap publishes the inflated cloud only while it has a
            # subscriber, and building the first visualization cloud can take
            # longer than one policy cycle in a large scene.  Do not consume a
            # StarVLA request until the client itself has received a non-empty,
            # fresh map.  The per-waypoint check below remains as the race-safe
            # final gate if the map becomes stale during inference.
            guard = self.direct_pd_collision_guard
            if guard is not None and not guard.is_fresh():
                rospy.logwarn_throttle(
                    2.0,
                    "Waiting for a non-empty fresh EGO occupancy map before StarVLA request.",
                )
                await asyncio.sleep(0.2)
                continue

            if self.policy_protocol == "openpi" and not self.openpi_post_chunk_rgb_ready():
                rospy.loginfo_throttle(
                    2.0,
                    "Waiting for an RGB frame captured after the completed OpenPI action chunk.",
                )
                await asyncio.sleep(0.02)
                continue
            if self.policy_protocol == "qwenfast":
                with self.lock:
                    fresh_rgb = (
                        self.latest_rgb is not None
                        and self.latest_rgb_time > self.qwenfast_rgb_not_before
                    )
                if not fresh_rgb:
                    recover_rgb = getattr(self, "recover_missing_qwenfast_rgb", None)
                    if callable(recover_rgb):
                        await recover_rgb()
                        if self.result_written:
                            return
                    rospy.loginfo_throttle(2.0, "Waiting for a new QwenFast RGB frame after the previous request.")
                    await asyncio.sleep(0.02)
                    continue
            if (
                self.two_segment_input_enabled
                and not self.two_segment_post_chunk_rgb_ready()
            ):
                rospy.loginfo_throttle(
                    2.0,
                    "Waiting for an RGB frame captured after the completed two-segment "
                    "QwenOFT action chunk.",
                )
                await asyncio.sleep(0.02)
                continue

            snap = self.snapshot()
            if snap is None:
                if self.policy_protocol == "qwenfast":
                    recover_rgb = getattr(self, "recover_missing_qwenfast_rgb", None)
                    if callable(recover_rgb):
                        await recover_rgb(stale_only=True)
                        if self.result_written:
                            return
                rospy.logwarn_throttle(2.0, "Waiting for fresh RGB and odom before StarVLA request.")
                await asyncio.sleep(0.2)
                continue

            image, state, history = snap
            path_deviation_guard = getattr(self, "path_deviation_reached", None)
            if path_deviation_guard is not None and path_deviation_guard(state[:3]):
                return
            if self.policy_protocol == "openpi":
                request = self.build_openpi_request(image, state)
                request_id = self.step_count + 1
            else:
                request = self.build_request(image, state, history)
                request_id = int(request.get("request_id", 0))
            self.log_policy_request(request)
            self.capture_visual_context(request_id, image, state)
            if self.policy_protocol in {"starvla", "qwenfast"}:
                self.save_request_obs(request)
            if self.policy_protocol == "openpi":
                await websocket.send(pack_openpi_message(request))
            else:
                await websocket.send(msgpack.packb(request, use_bin_type=True))
            raw_response = await asyncio.wait_for(websocket.recv(), timeout=self.server_timeout_s)
            if isinstance(raw_response, str):
                raise RuntimeError(f"Policy server inference failed:\n{raw_response}")
            if self.policy_protocol == "openpi":
                response = unpack_openpi_message(raw_response)
            else:
                response = msgpack.unpackb(raw_response, raw=False)
            if not isinstance(response, dict):
                rospy.logwarn("Unexpected StarVLA response type: %s", type(response).__name__)
                continue
            if self.route_waypoint_timeout_reached():
                return

            self.step_count += 1
            if self.policy_protocol == "openpi":
                handled = await self.handle_openpi_response(response, state)
                if handled:
                    self.openpi_rgb_not_before = time.monotonic()
            else:
                handled = await self.handle_response(response, state, image, request_id)
                if self.policy_protocol == "qwenfast":
                    if getattr(self, "qwenfast_recovered_rgb", False):
                        self.qwenfast_recovered_rgb = False
                    elif handled:
                        # RGB for the next prompt must arrive after the entire
                        # action chunk; step-level motion waits are independent.
                        self.step_history_use_final_frame = False
                        self.qwenfast_rgb_not_before = time.monotonic()
                        self.rgb_wait_started_at = self.qwenfast_rgb_not_before
                if handled and self.two_segment_input_enabled:
                    self.two_segment_rgb_not_before = time.monotonic()
            if self.result_written:
                return
            route_type = str((response.get("route") or {}).get("route", "unknown"))
            action_response = self.policy_protocol == "openpi" or route_type == "action"
            if action_response and not handled:
                self.write_result("waypoint_failed")
                return
            # No input()/Enter/n gate here. The next observation is requested
            # immediately unless the GT success condition has been reached.

        self.write_result("ros_shutdown")

    async def run(self) -> None:
        while not rospy.is_shutdown():
            if self.eval_timeout_s > 0 and self.elapsed_s() >= self.eval_timeout_s:
                self.write_result("timeout")
                return
            websocket = None
            try:
                rospy.loginfo("Connecting automated benchmark client to %s", self.server_uri)
                websocket = await self.open_websocket()
                await self.run_once_connected(websocket)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if rospy.is_shutdown():
                    break
                rospy.logwarn("StarVLA connection/inference failed: %s", exc)
                await asyncio.sleep(self.reconnect_delay_s)
            finally:
                if websocket is not None:
                    try:
                        await websocket.close()
                    except Exception:
                        pass
        self.write_result("ros_shutdown")


def main() -> int:
    rospy.init_node("benchmark_eval_automated_policy_client")
    client = AutomatedPolicyClient()
    asyncio.run(client.run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
