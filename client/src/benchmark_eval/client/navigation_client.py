from __future__ import annotations

import asyncio
from collections import deque
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np


PROTOCOL = "starvla_router_v1"
class EvaluationTimeout(Exception):
    pass


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def parse_position(raw: str) -> np.ndarray | None:
    parts = [part.strip() for part in raw.replace(";", ",").replace(" ", ",").split(",") if part.strip()]
    if len(parts) < 3:
        return None
    return np.asarray([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)


def normalize_topic(value: str | None, default: str) -> str:
    topic = str(value or default).strip() or default
    return topic if topic.startswith("/") else f"/{topic}"


def wrap_to_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def rotation_matrix_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cx = math.cos(roll)
    sx = math.sin(roll)
    cy = math.cos(pitch)
    sy = math.sin(pitch)
    cz = math.cos(yaw)
    sz = math.sin(yaw)
    return np.asarray(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


class NavigationPolicyClient:
    def __init__(self) -> None:
        import rospy  # type: ignore
        from cv_bridge import CvBridge  # type: ignore
        from nav_msgs.msg import Odometry  # type: ignore
        from quadrotor_msgs.msg import EgoGoalSet  # type: ignore
        from sensor_msgs.msg import Image  # type: ignore

        self.rospy = rospy
        self.Odometry = Odometry
        self.Image = Image
        self.EgoGoalSet = EgoGoalSet
        self.bridge = CvBridge()

        self.server_uri = os.environ.get("STARVLA_SERVER_URI", "ws://127.0.0.1:8000").strip()
        self.rgb_topic = normalize_topic(os.environ.get("STARVLA_RGB_TOPIC"), "/x500_camera/image/rgb/raw")
        self.odom_topic = normalize_topic(os.environ.get("STARVLA_ODOM_TOPIC"), "/drone_0_x500/odom")
        self.local_goal_topic = normalize_topic(
            os.environ.get("STARVLA_LOCAL_GOAL_TOPIC"),
            "/drone_0_ego_planner_node/local_goal",
        )
        self.instruction = os.environ.get("STARVLA_INSTRUCTION", "").strip()
        self.target_name = (
            os.environ.get("STARVLA_TARGET_NAME")
            or os.environ.get("STARVLA_PLACE_TARGET_NAME")
            or "target"
        ).strip()
        self.operation = os.environ.get("STARVLA_OPERATION", "navigate").strip() or "navigate"
        self.server_timeout_s = max(env_float("STARVLA_SERVER_TIMEOUT_S", 20.0), 0.1)
        self.reconnect_delay_s = max(env_float("STARVLA_RECONNECT_DELAY_S", 2.0), 0.1)
        self.obs_timeout_s = max(env_float("STARVLA_OBS_TIMEOUT_S", 2.0), 0.1)
        # 0 means execute every waypoint in the returned action chunk.
        self.horizon_points = max(env_int("STARVLA_HORIZON_POINTS", 0), 0)
        self.max_history = max(env_int("STARVLA_MAX_HISTORY", 2), 0)
        self.goal_pos_tolerance_m = max(env_float("STARVLA_GOAL_POS_TOLERANCE_M", 0.4), 0.0)
        self.goal_yaw_tolerance_rad = max(env_float("STARVLA_GOAL_YAW_TOLERANCE_RAD", 0.087266463), 0.0)
        self.goal_timeout_s = max(env_float("STARVLA_GOAL_TIMEOUT_S", 30.0), 0.0)
        self.goal_wait_poll_s = max(env_float("STARVLA_GOAL_WAIT_POLL_S", 0.10), 0.02)
        self.send_state = env_bool("STARVLA_SEND_STATE", False)
        self.goal_look_forward = env_bool("EGO_GOAL_LOOK_FORWARD", False)
        self.stop_on_invalid_response = env_bool("BENCHMARK_EVAL_STOP_ON_INVALID_RESPONSE", True)
        self.repeat_count = max(env_int("STARVLA_GOAL_REPEAT_COUNT", 1), 1)
        self.repeat_interval_s = max(env_float("STARVLA_GOAL_REPEAT_INTERVAL", 0.05), 0.0)
        self.disable_ws_proxy = env_bool("STARVLA_DISABLE_WS_PROXY", True)
        self.stop_on_success = env_bool("BENCHMARK_EVAL_STOP_ON_SUCCESS", True)
        self.max_steps = max(env_int("BENCHMARK_EVAL_MAX_STEPS", 100), 1)
        self.eval_timeout_s = max(env_float("BENCHMARK_EVAL_TIMEOUT_S", 300.0), 0.0)
        self.success_threshold_m = max(env_float("BENCHMARK_EVAL_SUCCESS_THRESHOLD_M", self.goal_pos_tolerance_m), 0.0)
        self.result_path = Path(os.environ.get("BENCHMARK_EVAL_RESULT_PATH", "policy_result.json")).expanduser()
        self.goal_position = parse_position(os.environ.get("BENCHMARK_EVAL_GOAL_POSITION", ""))
        self.start_position = parse_position(os.environ.get("BENCHMARK_EVAL_START_POSITION", ""))

        self.lock = threading.Lock()
        self.latest_rgb: np.ndarray | None = None
        self.latest_rgb_time = 0.0
        self.latest_state: np.ndarray | None = None
        self.latest_odom_time = 0.0
        self.history: deque[np.ndarray] = deque(maxlen=self.max_history)
        self.request_id = 0
        self.executed_waypoints: list[dict[str, Any]] = []
        self.path: list[list[float]] = []
        self.metadata: dict[str, Any] = {}
        self.step_count = 0

        self.goal_pub = rospy.Publisher(self.local_goal_topic, EgoGoalSet, queue_size=1)
        rospy.Subscriber(self.rgb_topic, Image, self.rgb_callback, queue_size=1, buff_size=2**24)
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        rospy.loginfo(
            "benchmark_eval navigation client: server=%s rgb=%s odom=%s local_goal=%s max_steps=%d timeout=%.1fs action_frame=ego_delta",
            self.server_uri,
            self.rgb_topic,
            self.odom_topic,
            self.local_goal_topic,
            self.max_steps,
            self.eval_timeout_s,
        )

    def elapsed_s(self, started_at: float) -> float:
        return time.monotonic() - started_at

    def is_eval_timed_out(self, started_at: float) -> bool:
        return bool(self.eval_timeout_s > 0 and self.elapsed_s(started_at) >= self.eval_timeout_s)

    def bounded_timeout_s(self, started_at: float, fallback_s: float) -> float:
        timeout = max(float(fallback_s), 0.1)
        if self.eval_timeout_s <= 0:
            return timeout
        remaining = self.eval_timeout_s - self.elapsed_s(started_at)
        if remaining <= 0:
            raise EvaluationTimeout()
        return max(min(timeout, remaining), 0.1)

    def rgb_callback(self, msg: Any) -> None:
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            arr = np.asarray(rgb)
            rgb = arr[:, :, :3] if arr.ndim == 3 and arr.shape[-1] >= 3 else arr
        with self.lock:
            self.latest_rgb = np.asarray(rgb, dtype=np.uint8).copy()
            self.latest_rgb_time = time.monotonic()

    def odom_callback(self, msg: Any) -> None:
        import tf.transformations  # type: ignore

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll, pitch, yaw = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
        state = np.asarray([p.x, p.y, p.z, roll, pitch, yaw], dtype=np.float64)
        with self.lock:
            self.latest_state = state
            self.latest_odom_time = time.monotonic()
            self.path.append([float(state[0]), float(state[1]), float(state[2])])

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]] | None:
        now = time.monotonic()
        with self.lock:
            if self.latest_rgb is None or self.latest_state is None:
                return None
            if now - self.latest_rgb_time > self.obs_timeout_s or now - self.latest_odom_time > self.obs_timeout_s:
                return None
            return self.latest_rgb.copy(), self.latest_state.copy(), [item.copy() for item in self.history]

    def latest_state_snapshot(self) -> np.ndarray | None:
        now = time.monotonic()
        with self.lock:
            if self.latest_state is None or now - self.latest_odom_time > self.obs_timeout_s:
                return None
            return self.latest_state.copy()

    def build_request(self, image: np.ndarray, state: np.ndarray, history: list[np.ndarray]) -> dict[str, Any]:
        self.request_id += 1
        obs: dict[str, Any] = {
            "image": np.asarray(image, dtype=np.uint8),
            "history": [np.asarray(item, dtype=np.uint8) for item in history],
        }
        if self.send_state:
            obs["state"] = np.asarray(state, dtype=np.float32)
            obs["state_frame"] = "world_rpy"
        return {
            "protocol": PROTOCOL,
            "request_id": self.request_id,
            "timestamp": time.time(),
            "task": {
                "instruction": self.instruction,
                "target_name": self.target_name,
                "operation": self.operation,
            },
            "expected_response": {
                "type": "action_horizon",
                "frame": "ego_delta",
            },
            "obs": obs,
        }

    def select_horizon_indices(self, horizon_len: int) -> list[int]:
        if horizon_len <= 0:
            return []
        if self.horizon_points == 0 or self.horizon_points >= horizon_len:
            return list(range(horizon_len))
        if self.horizon_points == 1:
            return [horizon_len - 1]
        values = np.linspace(0, horizon_len - 1, self.horizon_points + 1, dtype=np.float32)[1:]
        indices = [min(max(int(round(float(value))), 0), horizon_len - 1) for value in values]
        indices[-1] = horizon_len - 1
        deduped: list[int] = []
        for idx in indices:
            if not deduped or deduped[-1] != idx:
                deduped.append(idx)
        return deduped

    def ego_action_to_world_goal(self, base_state: np.ndarray, action_step: np.ndarray) -> tuple[float, float, float, float]:
        action = np.asarray(action_step, dtype=np.float64).reshape(-1)
        if action.size < 6:
            raise ValueError(f"expected at least 6D action step, got shape={action.shape}")
        current_pos = base_state[:3]
        roll, pitch, yaw = [float(value) for value in base_state[3:6]]
        delta_world = action[:3] @ rotation_matrix_from_rpy(roll, pitch, yaw).T
        goal_pos = current_pos + delta_world
        goal_yaw = wrap_to_pi(yaw + float(action[5]))
        return float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2]), float(goal_yaw)

    def publish_goal(self, x: float, y: float, z: float, yaw: float) -> None:
        msg = self.EgoGoalSet()
        msg.drone_id = 0
        msg.goal[0] = x
        msg.goal[1] = y
        msg.goal[2] = z
        msg.yaw = yaw
        msg.look_forward = self.goal_look_forward
        msg.goal_to_follower = False
        for idx in range(self.repeat_count):
            self.goal_pub.publish(msg)
            if idx + 1 < self.repeat_count and self.repeat_interval_s > 0:
                self.rospy.sleep(self.repeat_interval_s)

    async def wait_until_goal_reached(self, x: float, y: float, z: float, yaw: float, started_at: float) -> bool:
        target = np.asarray([x, y, z], dtype=np.float64)
        start = time.monotonic()
        while not self.rospy.is_shutdown():
            if self.is_eval_timed_out(started_at):
                raise EvaluationTimeout()
            state = self.latest_state_snapshot()
            if state is None:
                await asyncio.sleep(self.goal_wait_poll_s)
                continue
            pos_err = float(np.linalg.norm(state[:3] - target))
            yaw_err = abs(wrap_to_pi(float(state[5]) - yaw))
            if pos_err <= self.goal_pos_tolerance_m and yaw_err <= self.goal_yaw_tolerance_rad:
                return True
            if self.goal_timeout_s > 0 and time.monotonic() - start >= self.goal_timeout_s:
                self.rospy.logwarn("waypoint timeout: pos_err=%.3f yaw_err=%.3f", pos_err, yaw_err)
                return False
            await asyncio.sleep(self.goal_wait_poll_s)
        return False

    def distance_to_goal(self, state: np.ndarray | None = None) -> float | None:
        if self.goal_position is None:
            return None
        if state is None:
            state = self.latest_state_snapshot()
        if state is None:
            return None
        return float(np.linalg.norm(np.asarray(state[:3], dtype=np.float64) - self.goal_position))

    def success_reached(self, state: np.ndarray | None = None) -> bool:
        distance = self.distance_to_goal(state)
        return bool(distance is not None and distance <= self.success_threshold_m)

    async def execute_action_horizon(self, base_state: np.ndarray, horizon: np.ndarray, started_at: float) -> bool:
        indices = self.select_horizon_indices(int(horizon.shape[0]))
        if not indices:
            return False
        for seq_idx, horizon_idx in enumerate(indices, start=1):
            if self.is_eval_timed_out(started_at):
                raise EvaluationTimeout()
            x, y, z, yaw = self.ego_action_to_world_goal(base_state, horizon[horizon_idx])
            self.publish_goal(x, y, z, yaw)
            reached = await self.wait_until_goal_reached(x, y, z, yaw, started_at)
            self.executed_waypoints.append(
                {
                    "request_id": self.request_id,
                    "sequence_index": seq_idx,
                    "horizon_index": int(horizon_idx),
                    "goal": [x, y, z, yaw],
                    "reached": reached,
                }
            )
            if not reached:
                return False
            if self.stop_on_success and self.success_reached():
                return True
        return True

    async def handle_response(self, response: dict[str, Any], base_state: np.ndarray, started_at: float) -> bool | None:
        if response.get("error"):
            self.rospy.logwarn("server error: %s", response.get("error"))
            return None if self.stop_on_invalid_response else False
        action_payload = response.get("action")
        if not isinstance(action_payload, dict):
            self.rospy.logwarn("server response has no action horizon; keys=%s", list(response))
            return None if self.stop_on_invalid_response else False
        frame = str(action_payload.get("frame", "ego_delta")).strip().lower()
        if frame != "ego_delta":
            self.rospy.logwarn("unsupported action horizon frame: %s", frame)
            return None if self.stop_on_invalid_response else False
        if action_payload.get("normalized", True) and not env_bool("STARVLA_ALLOW_NORMALIZED_ACTION", False):
            self.rospy.logwarn("server returned normalized action horizon")
            return None if self.stop_on_invalid_response else False
        horizon = np.asarray(action_payload.get("horizon"), dtype=np.float32)
        if horizon.ndim != 2 or horizon.shape[0] == 0:
            self.rospy.logwarn("invalid action horizon shape: %s", horizon.shape)
            return False
        return await self.execute_action_horizon(base_state, horizon, started_at)

    async def open_websocket(self) -> Any:
        import websockets  # type: ignore

        kwargs = {"max_size": None, "compression": None, "ping_interval": None, "ping_timeout": None}
        if self.disable_ws_proxy:
            no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
            merged = [item.strip() for item in no_proxy.split(",") if item.strip()]
            for item in ("127.0.0.1", "localhost"):
                if item not in merged:
                    merged.append(item)
            os.environ["NO_PROXY"] = ",".join(merged)
            os.environ["no_proxy"] = os.environ["NO_PROXY"]
            try:
                return await websockets.connect(self.server_uri, proxy=None, **kwargs)
            except TypeError as exc:
                if "proxy" not in str(exc):
                    raise
        return await websockets.connect(self.server_uri, **kwargs)

    async def run_once_connected(self, websocket: Any, started_at: float) -> None:
        import msgpack  # type: ignore
        import msgpack_numpy as msgpack_numpy  # type: ignore

        msgpack_numpy.patch()
        raw_metadata = await asyncio.wait_for(websocket.recv(), timeout=self.bounded_timeout_s(started_at, self.server_timeout_s))
        self.metadata = msgpack.unpackb(raw_metadata, raw=False)
        action_metadata = self.metadata.get("action", {}) if isinstance(self.metadata, dict) else {}
        if isinstance(action_metadata, dict) and action_metadata:
            frame = str(action_metadata.get("frame", "")).strip().lower()
            if frame and frame != "ego_delta":
                raise ValueError(f"unsupported server action frame: {frame}")
            if not action_metadata.get("unnormalized", False) and not env_bool(
                "STARVLA_ALLOW_NORMALIZED_ACTION", False
            ):
                raise ValueError("server advertises normalized action horizon; world waypoints cannot be reconstructed safely")
        while not self.rospy.is_shutdown():
            if self.is_eval_timed_out(started_at):
                self.write_result("timeout")
                return
            if self.step_count >= self.max_steps:
                self.write_result("max_steps")
                return
            if self.stop_on_success and self.success_reached():
                self.write_result("success")
                return
            snap = self.snapshot()
            if snap is None:
                self.rospy.logwarn_throttle(2.0, "waiting for fresh RGB and odom")
                await asyncio.sleep(0.2)
                continue
            image, state, history = snap
            request = self.build_request(image, state, history)
            await websocket.send(msgpack.packb(request, use_bin_type=True))
            raw_response = await asyncio.wait_for(websocket.recv(), timeout=self.bounded_timeout_s(started_at, self.server_timeout_s))
            response = msgpack.unpackb(raw_response, raw=False)
            if isinstance(response, dict):
                self.step_count += 1
                handled = await self.handle_response(response, state, started_at)
                if handled is None:
                    self.write_result("invalid_response")
                    return
            else:
                self.rospy.logwarn("unexpected response type: %s", type(response).__name__)
        self.write_result("ros_shutdown")

    async def run(self) -> None:
        started_at = time.monotonic()
        while not self.rospy.is_shutdown():
            if self.is_eval_timed_out(started_at):
                self.write_result("timeout")
                return
            websocket = None
            try:
                websocket = await self.open_websocket()
                await self.run_once_connected(websocket, started_at)
                return
            except asyncio.CancelledError:
                raise
            except EvaluationTimeout:
                self.write_result("timeout")
                return
            except Exception as exc:
                if self.rospy.is_shutdown():
                    break
                if self.is_eval_timed_out(started_at):
                    self.write_result("timeout")
                    return
                self.rospy.logwarn("navigation client connection/inference failed: %s", exc)
                try:
                    delay_s = min(self.reconnect_delay_s, self.bounded_timeout_s(started_at, self.reconnect_delay_s))
                except EvaluationTimeout:
                    self.write_result("timeout")
                    return
                await asyncio.sleep(delay_s)
            finally:
                if websocket is not None:
                    try:
                        await websocket.close()
                    except Exception:
                        pass
        self.write_result("ros_shutdown")

    def write_result(self, reason: str) -> None:
        state = self.latest_state_snapshot()
        final_position = [float(value) for value in state[:3]] if state is not None else None
        ne = self.distance_to_goal(state)
        success = self.success_reached(state)
        oracle_success = False
        if self.goal_position is not None and self.path:
            oracle_success = min(float(np.linalg.norm(np.asarray(pos) - self.goal_position)) for pos in self.path) <= self.success_threshold_m
        payload = {
            "mode": "navigation",
            "reason": reason,
            "success": success,
            "oracle_success": oracle_success,
            "navigation_error_m": ne,
            "start_position": self.start_position.tolist() if self.start_position is not None else None,
            "goal_position": self.goal_position.tolist() if self.goal_position is not None else None,
            "final_position": final_position,
            "path": self.path,
            "waypoints": self.executed_waypoints,
            "metadata": self.metadata,
            "instruction": self.instruction,
        }
        self.result_path.parent.mkdir(parents=True, exist_ok=True)
        self.result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.rospy.loginfo("wrote benchmark navigation result: %s reason=%s success=%s", self.result_path, reason, success)


def main() -> int:
    import rospy  # type: ignore

    rospy.init_node("benchmark_eval_navigation_client")
    client = NavigationPolicyClient()
    asyncio.run(client.run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
