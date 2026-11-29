#!/usr/bin/env python3
"""ROS client for StarVLA router closed-loop control.

用户参数速查:
STARVLA_SERVER_URI: server websocket 地址，默认 ws://127.0.0.1:8000
STARVLA_SERVER_TIMEOUT_S: server 响应超时，默认 20s
STARVLA_RECONNECT_DELAY_S: 断线重连间隔，默认 2s
STARVLA_RGB_TOPIC: RGB 图像话题，默认 /x500_camera/image/rgb/raw
STARVLA_DEPTH_TOPIC: depth 图像话题，默认 /x500_camera/image/depth/raw
STARVLA_DEPTH_EXTRINSIC_TOPIC: depth 相机 body 外参 Odometry，默认 /vins_estimator/extrinsic
STARVLA_ODOM_TOPIC: odom 话题，默认 /drone_0_x500/odom
STARVLA_OBS_TIMEOUT_S: RGB/odom 过期时间，默认 2s
STARVLA_LOCAL_GOAL_TOPIC: EGO local_goal 发布话题
STARVLA_PUBLISH_UAV_ACTIONS: 是否额外发布 /uav_actions，默认 0
STARVLA_TASK_PROMPT: 完整 prompt；非空时覆盖 server YAML 模板拼接，一般不建议设置
STARVLA_INSTRUCTION: prompt 里的 instruction，默认空
STARVLA_TARGET_NAME: 兼容旧参数；默认作为抓取目标
STARVLA_GRASP_TARGET_NAME: 抓取阶段目标物体名；默认读取 STARVLA_TARGET_NAME
STARVLA_PLACE_TARGET_NAME: 放置阶段目标物体/位置名；默认读取 STARVLA_TARGET_NAME
STARVLA_GRASP_SCENE_OBJECT_NAME: 抓取阶段需要隐藏/删除的场景物体名；默认读取抓取目标名
STARVLA_OPERATION: 当前阶段，grasp 或 put，默认 grasp
STARVLA_SEND_STATE: 是否把 state 发给 server，默认 0
STARVLA_MAX_HISTORY: history/keyframe 最大数量，默认 2
STARVLA_HORIZON_POINTS: 每段 action horizon 降采样点数，默认 1；显式 0 执行全部点
STARVLA_GOAL_POS_TOLERANCE_M: 到点位置阈值，默认 0.10m
STARVLA_GOAL_YAW_TOLERANCE_RAD: 到点 yaw 阈值，默认 0.20rad
STARVLA_GOAL_TIMEOUT_S: 单点等待超时，默认 0 表示不超时
STARVLA_GOAL_WAIT_POLL_S: 到点检查周期，默认 0.10s
STARVLA_GRASP_RETURN_TIMEOUT_S: 抓取后返回输入3时位姿的超时，默认120s；0表示不超时
STARVLA_GRASP_RETURN_POSITION_TOLERANCE_M: 抓取后直接归位位置阈值，默认0.08m
STARVLA_GRASP_RETURN_YAW_TOLERANCE_RAD: 抓取后直接归位 yaw 阈值，默认5度
STARVLA_GRASP_RETURN_SPEED_MPS: 抓取后直接归位速度，默认0.08m/s
STARVLA_GRASP_RETURN_STOP_SPEED_MPS: 抓取后直接归位停止速度阈值，默认0.10m/s
STARVLA_GOAL_SKIP_STDIN: 等到点时是否允许输入跳过，默认 1
STARVLA_GOAL_SKIP_KEYS: 到点等待跳过关键词，默认 n,skip,s
STARVLA_WAIT_USER_BETWEEN_HORIZONS: 每段执行完是否等 Enter，默认 0
STARVLA_KEYFRAME_YAW_THRESHOLD_DEG: 大转弯关键帧阈值，默认 35 度
STARVLA_OBS_SAVE_DIR: 保存发送 obs 的目录，默认空不保存
STARVLA_DELETE_ON_BBOX: bbox route 后是否隐藏/删除目标，默认 1
STARVLA_DELETE_ON_USER_INPUT: 等 Enter 时是否允许手动隐藏/显示/抓取目标，默认 1
STARVLA_DELETE_ACTION: 删除动作，hide 或 pickup，默认 hide
STARVLA_DELETE_WAIT: 删除命令是否等待完成，默认 1
STARVLA_DELETE_TIMEOUT_S: 删除命令等待超时，默认 60s
STARVLA_GRASP_USE_BBOX_DEPTH: 输入 3 抓取时是否优先使用 bbox+depth 目标坐标，默认 1
STARVLA_GRASP_REQUIRE_VISUAL_TARGET: 输入 3 抓取时是否要求必须有 bbox+depth 坐标，默认 0
STARVLA_CAMERA_FX/FY/CX/CY: bbox+depth 反投影内参，默认 464/464/图像中心
STARVLA_CENTROID_MODEL_ENABLE: 是否优先用质心模型估计 bbox 目标，默认 0
STARVLA_CENTROID_MODEL_CHECKPOINT: 质心模型 checkpoint 路径
STARVLA_CENTROID_MODEL_DEVICE: 推理设备，默认 cuda:0；无 CUDA 时 adapter 会回退 CPU
STARVLA_CENTROID_MODEL_INPUT: 输入模式，当前 pct50 模型使用 rgb_bbox
STARVLA_CENTROID_MODEL_TARGET_NAME: 训练类别名，例如 drink_bottle；为空时尝试从目标名推断
STARVLA_CENTROID_MODEL_FALLBACK: 模型失败后 bbox_depth 或 none，默认 bbox_depth
STARVLA_SCENE_OBJECT_COMMAND_FILE: 场景物体命令文件
STARVLA_SCENE_OBJECT_COMMAND_STATE_FILE: 场景物体命令状态文件
STARVLA_ALLOW_NORMALIZED_ACTION: 是否允许执行未反归一化 action，默认 0
STARVLA_DISABLE_WS_PROXY: 是否绕过 websocket 代理，默认 1
STARVLA_GOAL_REPEAT_COUNT: 每个 waypoint 重复发布次数，默认 1
STARVLA_GOAL_REPEAT_INTERVAL: 重复发布间隔，默认 0.05s
EGO_GOAL_LOOK_FORWARD: EgoGoalSet.look_forward，默认 0
VISUALFM_GOAL_EVENT_FILE: goal event 文件路径
"""

from __future__ import annotations

import asyncio
from collections import deque
import importlib
import json
import math
import os
from pathlib import Path
import select
import sys
import threading
import time
from typing import Any, List, Optional, Tuple
import uuid

import numpy as np

import rospy
import tf.transformations
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import EgoGoalSet
from sensor_msgs.msg import CameraInfo, Image

import websockets

from benchmark_eval.client.horizon import select_horizon_indices

try:
    import msgpack
    import msgpack_numpy as msgpack_numpy

    msgpack_numpy.patch()
except ImportError as exc:  # pragma: no cover - checked at runtime on sim machine.
    raise RuntimeError("msgpack and msgpack_numpy are required for StarVLA policy client") from exc

try:
    import cv2
except ImportError:  # pragma: no cover - npz saving still works without OpenCV.
    cv2 = None


PROTOCOL = "starvla_router_v1"
GRASP_RETURN_POSITION_TOLERANCE_M = 0.08
GRASP_RETURN_YAW_TOLERANCE_RAD = math.radians(5.0)
GRASP_RETURN_SPEED_MPS = 0.08
GRASP_RETURN_STOP_SPEED_MPS = 0.10
DEFAULT_CAMERA_FX = 464.0
DEFAULT_CAMERA_FY = 464.0
DEFAULT_CAMERA_WIDTH = 640.0
DEFAULT_CAMERA_HEIGHT = 480.0
DEFAULT_CAMERA_TO_BODY_ROT = np.asarray(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def env_nonnegative_float(name: str, default: float) -> float:
    value = env_float(name, default)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")
    return value


def env_optional_float(name: str) -> Optional[float]:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def normalize_topic(value: Optional[str], default: str) -> str:
    topic = str(value or default).strip() or default
    return topic if topic.startswith("/") else f"/{topic}"


def normalize_optional_topic(value: Optional[str]) -> str:
    topic = str(value or "").strip()
    if not topic:
        return ""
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
        dtype=np.float32,
    )


def rotation_matrix_from_quat_xyzw(quat_xyzw: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)
    if quat.size != 4 or not np.all(np.isfinite(quat)):
        return np.eye(3, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm < 1.0e-12:
        return np.eye(3, dtype=np.float64)
    quat = quat / norm
    return np.asarray(tf.transformations.quaternion_matrix(quat)[:3, :3], dtype=np.float64)


class StarVLAPolicyClient:
    def __init__(self) -> None:
        self.server_uri = os.getenv("STARVLA_SERVER_URI", "ws://127.0.0.1:8000").strip()
        self.rgb_topic = normalize_topic(
            os.getenv("STARVLA_RGB_TOPIC", os.getenv("VISUALFM_DATA_CAMERA_TOPIC")),
            "/x500_camera/image/rgb/raw",
        )
        self.depth_topic = normalize_topic(
            os.getenv("STARVLA_DEPTH_TOPIC", os.getenv("VISUALFM_DATA_CAMERA_DEPTH_TOPIC")),
            "/x500_camera/image/depth/raw",
        )
        self.camera_info_topic = normalize_optional_topic(os.getenv("STARVLA_CAMERA_INFO_TOPIC", ""))
        self.depth_extrinsic_topic = normalize_topic(
            os.getenv("STARVLA_DEPTH_EXTRINSIC_TOPIC", os.getenv("X500_DEPTH_EXTRINSIC_TOPIC")),
            "/vins_estimator/extrinsic",
        )
        self.odom_topic = normalize_topic(
            os.getenv("STARVLA_ODOM_TOPIC", os.getenv("X500_MODEL_ODOM_TOPIC")),
            "/drone_0_x500/odom",
        )
        self.local_goal_topic = normalize_topic(
            os.getenv("STARVLA_LOCAL_GOAL_TOPIC", os.getenv("EGO_LOCAL_GOAL_TOPIC")),
            "/drone_0_ego_planner_node/local_goal",
        )
        self.publish_uav_actions = env_bool("STARVLA_PUBLISH_UAV_ACTIONS", False)
        self.goal_event_file = os.getenv(
            "VISUALFM_GOAL_EVENT_FILE",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), ".x500_goal_event.json"),
        ).strip()

        self.server_timeout_s = max(env_float("STARVLA_SERVER_TIMEOUT_S", 20.0), 0.1)
        self.obs_timeout_s = max(env_float("STARVLA_OBS_TIMEOUT_S", 2.0), 0.1)
        self.reconnect_delay_s = max(env_float("STARVLA_RECONNECT_DELAY_S", 2.0), 0.1)
        self.max_history = max(int(os.getenv("STARVLA_MAX_HISTORY", "2")), 0)
        # Zero explicitly means execute every point in the returned horizon;
        # the default remains one point for fast closed-loop evaluation.
        self.horizon_points = max(int(os.getenv("STARVLA_HORIZON_POINTS", "1")), 0)
        self.goal_pos_tolerance_m = max(env_float("STARVLA_GOAL_POS_TOLERANCE_M", 0.10), 0.0)
        self.goal_yaw_tolerance_rad = max(env_float("STARVLA_GOAL_YAW_TOLERANCE_RAD", 0.20), 0.0)
        self.goal_timeout_s = max(env_float("STARVLA_GOAL_TIMEOUT_S", 0.0), 0.0)
        self.goal_wait_poll_s = max(env_float("STARVLA_GOAL_WAIT_POLL_S", 0.10), 0.02)
        self.grasp_return_timeout_s = env_nonnegative_float("STARVLA_GRASP_RETURN_TIMEOUT_S", 120.0)
        self.grasp_return_position_tolerance_m = env_nonnegative_float(
            "STARVLA_GRASP_RETURN_POSITION_TOLERANCE_M",
            GRASP_RETURN_POSITION_TOLERANCE_M,
        )
        self.grasp_return_yaw_tolerance_rad = env_nonnegative_float(
            "STARVLA_GRASP_RETURN_YAW_TOLERANCE_RAD",
            GRASP_RETURN_YAW_TOLERANCE_RAD,
        )
        self.grasp_return_speed_mps = env_nonnegative_float(
            "STARVLA_GRASP_RETURN_SPEED_MPS",
            GRASP_RETURN_SPEED_MPS,
        )
        self.grasp_return_stop_speed_mps = env_nonnegative_float(
            "STARVLA_GRASP_RETURN_STOP_SPEED_MPS",
            GRASP_RETURN_STOP_SPEED_MPS,
        )
        self.goal_skip_stdin = env_bool("STARVLA_GOAL_SKIP_STDIN", True)
        self.goal_skip_keys = {
            item.strip().lower()
            for item in os.getenv("STARVLA_GOAL_SKIP_KEYS", "n,skip,s").split(",")
            if item.strip()
        }
        self.wait_user_between_horizons = env_bool("STARVLA_WAIT_USER_BETWEEN_HORIZONS", False)
        self.keyframe_yaw_threshold_rad = math.radians(env_float("STARVLA_KEYFRAME_YAW_THRESHOLD_DEG", 35.0))
        self.obs_save_dir = os.getenv("STARVLA_OBS_SAVE_DIR", "").strip()
        self.send_state = env_bool("STARVLA_SEND_STATE", False)
        self.allow_normalized_action = env_bool("STARVLA_ALLOW_NORMALIZED_ACTION", False)
        self.disable_ws_proxy = env_bool("STARVLA_DISABLE_WS_PROXY", True)
        self.goal_look_forward = env_bool("EGO_GOAL_LOOK_FORWARD", False)
        self.repeat_count = max(int(os.getenv("STARVLA_GOAL_REPEAT_COUNT", "1")), 1)
        self.repeat_interval_s = max(env_float("STARVLA_GOAL_REPEAT_INTERVAL", 0.05), 0.0)
        self.delete_on_bbox = env_bool("STARVLA_DELETE_ON_BBOX", True)
        self.delete_on_user_input = env_bool("STARVLA_DELETE_ON_USER_INPUT", True)
        self.delete_action = os.getenv("STARVLA_DELETE_ACTION", "hide").strip().lower() or "hide"
        if self.delete_action not in {"hide", "pickup"}:
            rospy.logwarn("Unsupported STARVLA_DELETE_ACTION=%s; fallback to hide.", self.delete_action)
            self.delete_action = "hide"
        self.delete_wait = env_bool("STARVLA_DELETE_WAIT", True)
        self.delete_timeout_s = max(env_float("STARVLA_DELETE_TIMEOUT_S", 60.0), 0.0)
        self.grasp_use_bbox_depth = env_bool("STARVLA_GRASP_USE_BBOX_DEPTH", True)
        self.grasp_require_visual_target = env_bool("STARVLA_GRASP_REQUIRE_VISUAL_TARGET", False)
        self.depth_timeout_s = max(env_float("STARVLA_DEPTH_TIMEOUT_S", self.obs_timeout_s), 0.1)
        self.depth_scale = max(env_float("STARVLA_DEPTH_SCALE", 1000.0), 1.0e-9)
        self.depth_min_m = max(env_float("STARVLA_DEPTH_MIN_M", 0.05), 0.0)
        self.depth_max_m = max(env_float("STARVLA_DEPTH_MAX_M", 8.0), self.depth_min_m)
        self.bbox_depth_inner_ratio = min(max(env_float("STARVLA_BBOX_DEPTH_INNER_RATIO", 0.80), 0.05), 1.0)
        self.bbox_depth_percentile = min(max(env_float("STARVLA_BBOX_DEPTH_PERCENTILE", 35.0), 0.0), 100.0)
        self.bbox_depth_target_offset_m = env_float("STARVLA_BBOX_DEPTH_TARGET_OFFSET_M", 0.0)
        self.bbox_depth_anchor_x = min(max(env_float("STARVLA_BBOX_DEPTH_ANCHOR_X", 0.5), 0.0), 1.0)
        self.bbox_depth_anchor_y = min(max(env_float("STARVLA_BBOX_DEPTH_ANCHOR_Y", 0.5), 0.0), 1.0)
        self.bbox_depth_point_mode = os.getenv("STARVLA_BBOX_DEPTH_POINT_MODE", "component").strip().lower()
        if self.bbox_depth_point_mode not in {"component", "anchor"}:
            rospy.logwarn("Unsupported STARVLA_BBOX_DEPTH_POINT_MODE=%s; fallback to component.", self.bbox_depth_point_mode)
            self.bbox_depth_point_mode = "component"
        self.bbox_depth_component_pad_ratio = max(env_float("STARVLA_BBOX_DEPTH_COMPONENT_PAD_RATIO", 2.0), 0.0)
        self.bbox_depth_component_near_m = max(env_float("STARVLA_BBOX_DEPTH_COMPONENT_NEAR_M", 0.05), 0.0)
        self.bbox_depth_component_far_m = max(env_float("STARVLA_BBOX_DEPTH_COMPONENT_FAR_M", 0.12), 0.0)
        self.bbox_depth_component_min_pixels = max(int(os.getenv("STARVLA_BBOX_DEPTH_COMPONENT_MIN_PIXELS", "20")), 1)
        self.visual_target_max_age_s = max(env_float("STARVLA_VISUAL_TARGET_MAX_AGE_S", 60.0), 0.0)
        self.camera_fx = env_optional_float("STARVLA_CAMERA_FX")
        self.camera_fy = env_optional_float("STARVLA_CAMERA_FY")
        self.camera_cx = env_optional_float("STARVLA_CAMERA_CX")
        self.camera_cy = env_optional_float("STARVLA_CAMERA_CY")
        repo_root = Path(
            os.getenv("BENCHMARK_PROJECT_ROOT", str(Path(__file__).resolve().parents[3]))
        ).expanduser().resolve()
        self.centroid_model_enable = env_bool("STARVLA_CENTROID_MODEL_ENABLE", False)
        self.centroid_model_checkpoint = os.getenv(
            "STARVLA_CENTROID_MODEL_CHECKPOINT",
            str(repo_root / "centroid_estimation" / "checkpoints" / "centroid_model_pct50_best.pt"),
        ).strip()
        self.centroid_model_device = os.getenv("STARVLA_CENTROID_MODEL_DEVICE", "cuda:0").strip() or "cuda:0"
        self.centroid_model_input = os.getenv("STARVLA_CENTROID_MODEL_INPUT", "rgb_bbox").strip() or "rgb_bbox"
        self.centroid_model_output_frame = (
            os.getenv("STARVLA_CENTROID_MODEL_OUTPUT_FRAME", "body").strip() or "body"
        )
        self.centroid_model_min_conf = env_float("STARVLA_CENTROID_MODEL_MIN_CONF", 0.2)
        self.centroid_model_fallback = (
            os.getenv("STARVLA_CENTROID_MODEL_FALLBACK", "bbox_depth").strip().lower() or "bbox_depth"
        )
        if self.centroid_model_fallback not in {"bbox_depth", "none"}:
            rospy.logwarn(
                "Unsupported STARVLA_CENTROID_MODEL_FALLBACK=%s; fallback to bbox_depth.",
                self.centroid_model_fallback,
            )
            self.centroid_model_fallback = "bbox_depth"
        self.centroid_model_target_name = os.getenv("STARVLA_CENTROID_MODEL_TARGET_NAME", "").strip()
        self.centroid_model_save_debug = env_bool("STARVLA_CENTROID_MODEL_SAVE_DEBUG", False)
        self.centroid_model_adapter = None
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.scene_object_command_file = os.getenv(
            "STARVLA_SCENE_OBJECT_COMMAND_FILE",
            os.getenv("VISUALFM_SCENE_OBJECT_COMMAND_FILE", os.path.join(script_dir, ".scene_object_command.json")),
        ).strip()
        self.scene_object_command_state_file = os.getenv(
            "STARVLA_SCENE_OBJECT_COMMAND_STATE_FILE",
            os.getenv(
                "VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE",
                os.path.join(script_dir, ".scene_object_command_state.json"),
            ),
        ).strip()

        self.task_prompt = os.getenv("STARVLA_TASK_PROMPT", "").strip()
        self.instruction = os.getenv("STARVLA_INSTRUCTION", "").strip()
        legacy_target_name = os.getenv("STARVLA_TARGET_NAME", "target object").strip() or "target object"
        self.grasp_target_name = os.getenv("STARVLA_GRASP_TARGET_NAME", legacy_target_name).strip() or legacy_target_name
        self.place_target_name = os.getenv("STARVLA_PLACE_TARGET_NAME", legacy_target_name).strip() or legacy_target_name
        self.grasp_scene_object_name = (
            os.getenv("STARVLA_GRASP_SCENE_OBJECT_NAME", self.grasp_target_name).strip() or self.grasp_target_name
        )
        self.operation = os.getenv("STARVLA_OPERATION", "grasp").strip() or "grasp"
        self.target_name = self.place_target_name if self.operation == "put" else self.grasp_target_name
        self.scene_object_name = self.grasp_scene_object_name
        self.deleted_targets: set[str] = set()

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_rgb: Optional[np.ndarray] = None
        self.latest_rgb_time = 0.0
        self.latest_depth: Optional[np.ndarray] = None
        self.latest_depth_time = 0.0
        self.latest_camera_info: Optional[tuple[float, float, float, float]] = None
        self.latest_camera_info_time = 0.0
        self.latest_depth_extrinsic: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.latest_depth_extrinsic_time = 0.0
        self.latest_state: Optional[np.ndarray] = None
        self.latest_odom_time = 0.0
        self.history: deque[np.ndarray] = deque(maxlen=self.max_history)
        self.request_visual_context: dict[int, dict[str, Any]] = {}
        self.latest_visual_target: Optional[dict[str, Any]] = None
        self.request_id = 0
        self.metadata: dict[str, Any] = {}
        self.server_action_route_format = "unknown"
        if self.centroid_model_enable:
            self.centroid_model_adapter = self.load_centroid_model_adapter(repo_root)

        self.local_goal_pub = rospy.Publisher(self.local_goal_topic, EgoGoalSet, queue_size=1)
        self.uav_action_pub = rospy.Publisher("/uav_actions", PoseStamped, queue_size=1) if self.publish_uav_actions else None
        rospy.Subscriber(self.rgb_topic, Image, self.rgb_callback, queue_size=1, buff_size=2**24)
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        if self.grasp_use_bbox_depth or (self.centroid_model_enable and "depth" in self.centroid_model_input):
            rospy.Subscriber(self.depth_topic, Image, self.depth_callback, queue_size=1, buff_size=2**24)
            rospy.Subscriber(self.depth_extrinsic_topic, Odometry, self.depth_extrinsic_callback, queue_size=1)
            if self.camera_info_topic:
                rospy.Subscriber(self.camera_info_topic, CameraInfo, self.camera_info_callback, queue_size=1)

        rospy.loginfo(
            "StarVLA policy client: server=%s rgb=%s depth=%s odom=%s local_goal=%s horizon_points=%d "
            "operation=%s target=%s scene_object=%s grasp_target=%s place_target=%s "
            "grasp_scene_object=%s visual_grasp=%s extrinsic=%s camera_info=%s "
            "bbox_depth_inner_ratio=%.2f bbox_depth_percentile=%.1f bbox_depth_point_mode=%s "
            "bbox_depth_anchor=(%.2f, %.2f) "
            "bbox_depth_target_offset_m=%.3f",
            self.server_uri,
            self.rgb_topic,
            self.depth_topic,
            self.odom_topic,
            self.local_goal_topic,
            self.horizon_points,
            self.operation,
            self.target_name,
            self.scene_object_name,
            self.grasp_target_name,
            self.place_target_name,
            self.grasp_scene_object_name,
            self.grasp_use_bbox_depth,
            self.depth_extrinsic_topic,
            self.camera_info_topic or "<env/default intrinsics>",
            self.bbox_depth_inner_ratio,
            self.bbox_depth_percentile,
            self.bbox_depth_point_mode,
            self.bbox_depth_anchor_x,
            self.bbox_depth_anchor_y,
            self.bbox_depth_target_offset_m,
        )
        if self.goal_look_forward and self.goal_yaw_tolerance_rad > 0.0:
            rospy.logwarn(
                "EGO_GOAL_LOOK_FORWARD=1 makes EGO Planner face the waypoint direction and ignore the requested "
                "StarVLA yaw while the XY goal is farther than 0.1m. Set EGO_GOAL_LOOK_FORWARD=0 when waiting on "
                "STARVLA_GOAL_YAW_TOLERANCE_RAD."
            )
        if self.publish_uav_actions and self.goal_yaw_tolerance_rad > 0.0:
            rospy.logwarn(
                "STARVLA_PUBLISH_UAV_ACTIONS=1 also feeds /uav_actions; mission_fsm currently republishes that path "
                "with look_forward=true, which can conflict with StarVLA yaw waiting."
            )
        if self.task_prompt:
            rospy.logwarn(
                "STARVLA_TASK_PROMPT is set and will override server YAML prompt templates. "
                "For models trained with the new prompts, prefer sending instruction/target/operation only."
            )
        if self.centroid_model_enable:
            rospy.loginfo(
                "Centroid model enabled: checkpoint=%s device=%s input=%s output_frame=%s fallback=%s "
                "target_name=%s save_debug=%s",
                self.centroid_model_checkpoint,
                self.centroid_model_device,
                self.centroid_model_input,
                self.centroid_model_output_frame,
                self.centroid_model_fallback,
                self.centroid_model_target_name or "<use StarVLA target>",
                self.centroid_model_save_debug,
            )

    def load_centroid_model_adapter(self, repo_root: Path) -> Any:
        checkpoint_path = Path(self.centroid_model_checkpoint).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"STARVLA_CENTROID_MODEL_CHECKPOINT not found: {checkpoint_path}")
        repo_root_text = str(repo_root)
        if repo_root_text not in sys.path:
            sys.path.insert(0, repo_root_text)
        module = importlib.import_module("centroid_estimation.centroid_pipeline.model_adapter")
        adapter_cls = getattr(module, "CentroidModelAdapter")
        return adapter_cls(
            checkpoint=checkpoint_path,
            device=self.centroid_model_device,
            input_mode=self.centroid_model_input,
            output_frame=self.centroid_model_output_frame,
            min_conf=self.centroid_model_min_conf,
        )

    def rgb_callback(self, msg: Image) -> None:
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            arr = np.asarray(rgb)
            if arr.ndim == 3 and arr.shape[-1] >= 3:
                rgb = arr[:, :, :3]
            else:
                raise
        with self.lock:
            if getattr(self, "manipulation_active", False):
                return
            self.latest_rgb = np.asarray(rgb, dtype=np.uint8).copy()
            self.latest_rgb_time = time.monotonic()

    def depth_callback(self, msg: Image) -> None:
        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "Failed decoding StarVLA depth image: %s", exc)
            return

        arr = np.asarray(depth)
        if arr.ndim == 3 and arr.shape[-1] >= 1:
            arr = arr[:, :, 0]
        if arr.ndim != 2:
            rospy.logwarn_throttle(2.0, "Ignoring depth image with unsupported shape: %s", arr.shape)
            return

        if np.issubdtype(arr.dtype, np.floating):
            depth_m = arr.astype(np.float64, copy=False)
        else:
            depth_m = arr.astype(np.float64) / getattr(self, "depth_scale", 1000.0)

        with self.lock:
            if getattr(self, "manipulation_active", False):
                return
            self.latest_depth = np.asarray(depth_m, dtype=np.float64).copy()
            self.latest_depth_time = time.monotonic()

    def camera_info_callback(self, msg: CameraInfo) -> None:
        fx = float(msg.K[0])
        fy = float(msg.K[4])
        cx = float(msg.K[2])
        cy = float(msg.K[5])
        if not all(math.isfinite(value) and value > 0.0 for value in (fx, fy)):
            rospy.logwarn_throttle(5.0, "Ignoring invalid CameraInfo intrinsics: fx=%s fy=%s", fx, fy)
            return
        with self.lock:
            self.latest_camera_info = (fx, fy, cx, cy)
            self.latest_camera_info_time = time.monotonic()

    def depth_extrinsic_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        translation_body_camera = np.asarray([p.x, p.y, p.z], dtype=np.float64)
        rotation_body_camera = rotation_matrix_from_quat_xyzw(np.asarray([q.x, q.y, q.z, q.w], dtype=np.float64))
        if not np.all(np.isfinite(translation_body_camera)) or not np.all(np.isfinite(rotation_body_camera)):
            rospy.logwarn_throttle(5.0, "Ignoring invalid depth camera extrinsic.")
            return
        with self.lock:
            self.latest_depth_extrinsic = (translation_body_camera.copy(), rotation_body_camera.copy())
            self.latest_depth_extrinsic_time = time.monotonic()

    def odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll, pitch, yaw = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
        state = np.asarray([p.x, p.y, p.z, roll, pitch, yaw], dtype=np.float32)
        with self.lock:
            self.latest_state = state
            self.latest_odom_time = time.monotonic()

    def snapshot(self) -> Optional[Tuple[np.ndarray, np.ndarray, List[np.ndarray]]]:
        now = time.monotonic()
        with self.lock:
            if self.latest_rgb is None or self.latest_state is None:
                return None
            if now - self.latest_rgb_time > self.obs_timeout_s or now - self.latest_odom_time > self.obs_timeout_s:
                return None
            image = self.latest_rgb.copy()
            state = self.latest_state.copy()
            history = [item.copy() for item in self.history]
        return image, state, history

    def camera_intrinsics(self, image_shape: tuple[int, int]) -> tuple[float, float, float, float]:
        h, w = image_shape
        lock = getattr(self, "lock", None)
        if lock is None:
            camera_info = getattr(self, "latest_camera_info", None)
        else:
            with lock:
                camera_info = getattr(self, "latest_camera_info", None)
        if camera_info is not None:
            fx, fy, cx, cy = camera_info
        else:
            camera_fx = getattr(self, "camera_fx", None)
            camera_fy = getattr(self, "camera_fy", None)
            camera_cx = getattr(self, "camera_cx", None)
            camera_cy = getattr(self, "camera_cy", None)
            fx = DEFAULT_CAMERA_FX if camera_fx is None else float(camera_fx)
            fy = DEFAULT_CAMERA_FY if camera_fy is None else float(camera_fy)
            cx = (float(w) * 0.5) if camera_cx is None else float(camera_cx)
            cy = (float(h) * 0.5) if camera_cy is None else float(camera_cy)
        if not all(math.isfinite(value) for value in (fx, fy, cx, cy)) or fx <= 0.0 or fy <= 0.0:
            raise ValueError(f"invalid camera intrinsics fx={fx} fy={fy} cx={cx} cy={cy}")
        return fx, fy, cx, cy

    def capture_visual_context(self, request_id: int, image: np.ndarray, state: np.ndarray) -> None:
        if not (getattr(self, "grasp_use_bbox_depth", False) or getattr(self, "centroid_model_enable", False)):
            return

        now = time.monotonic()
        lock = getattr(self, "lock", None)
        if lock is None:
            latest_depth = getattr(self, "latest_depth", None)
            latest_depth_extrinsic = getattr(self, "latest_depth_extrinsic", None)
            depth = None if latest_depth is None else latest_depth.copy()
            depth_time = getattr(self, "latest_depth_time", 0.0)
            extrinsic = (
                None
                if latest_depth_extrinsic is None
                else (latest_depth_extrinsic[0].copy(), latest_depth_extrinsic[1].copy())
            )
            extrinsic_time = getattr(self, "latest_depth_extrinsic_time", 0.0)
            camera_info = getattr(self, "latest_camera_info", None)
        else:
            with lock:
                latest_depth = getattr(self, "latest_depth", None)
                latest_depth_extrinsic = getattr(self, "latest_depth_extrinsic", None)
                depth = None if latest_depth is None else latest_depth.copy()
                depth_time = getattr(self, "latest_depth_time", 0.0)
                extrinsic = (
                    None
                    if latest_depth_extrinsic is None
                    else (latest_depth_extrinsic[0].copy(), latest_depth_extrinsic[1].copy())
                )
                extrinsic_time = getattr(self, "latest_depth_extrinsic_time", 0.0)
                camera_info = getattr(self, "latest_camera_info", None)

        if not hasattr(self, "request_visual_context"):
            self.request_visual_context = {}
        self.request_visual_context[int(request_id)] = {
            "monotonic_time": now,
            "image_shape": tuple(int(value) for value in image.shape[:2]),
            "image": np.asarray(image, dtype=np.uint8).copy(),
            "state": np.asarray(state, dtype=np.float64).copy(),
            "depth": depth,
            "depth_age_s": (now - depth_time) if depth_time > 0.0 else math.inf,
            "extrinsic": extrinsic,
            "extrinsic_age_s": (now - extrinsic_time) if extrinsic_time > 0.0 else math.inf,
            "camera_info": camera_info,
        }
        while len(self.request_visual_context) > 12:
            oldest_key = min(self.request_visual_context)
            self.request_visual_context.pop(oldest_key, None)

    def extract_bbox_xyxy_image(
        self,
        bbox_payload: Any,
        image_shape: tuple[int, int],
    ) -> Optional[np.ndarray]:
        if not isinstance(bbox_payload, dict):
            return None

        key = "xyxy_image" if bbox_payload.get("xyxy_image") is not None else "xyxy_model"
        bbox = bbox_payload.get(key)
        if bbox is None:
            return None

        try:
            box = np.asarray(bbox, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        if box.size != 4 or not np.all(np.isfinite(box)):
            return None

        h, w = image_shape
        if np.nanmax(np.abs(box)) <= 1.5:
            box = box * np.asarray([w, h, w, h], dtype=np.float64)
        elif key == "xyxy_model":
            model_w = bbox_payload.get("model_width", bbox_payload.get("input_width", bbox_payload.get("width")))
            model_h = bbox_payload.get("model_height", bbox_payload.get("input_height", bbox_payload.get("height")))
            try:
                model_w = float(model_w)
                model_h = float(model_h)
            except (TypeError, ValueError):
                model_w = model_h = math.nan
            if math.isfinite(model_w) and math.isfinite(model_h) and model_w > 0.0 and model_h > 0.0:
                box = box * np.asarray([w / model_w, h / model_h, w / model_w, h / model_h], dtype=np.float64)

        x1, x2 = sorted((float(box[0]), float(box[2])))
        y1, y2 = sorted((float(box[1]), float(box[3])))
        x1 = float(np.clip(x1, 0.0, max(float(w - 1), 0.0)))
        y1 = float(np.clip(y1, 0.0, max(float(h - 1), 0.0)))
        x2 = float(np.clip(x2, 0.0, max(float(w - 1), 0.0)))
        y2 = float(np.clip(y2, 0.0, max(float(h - 1), 0.0)))
        if x2 <= x1 or y2 <= y1:
            return None
        return np.asarray([x1, y1, x2, y2], dtype=np.float64)

    def centroid_model_target_candidates(self) -> list[str]:
        raw_candidates = [
            self.centroid_model_target_name,
            self.scene_object_name,
            self.grasp_scene_object_name,
            self.target_name,
            self.grasp_target_name,
        ]
        candidates: list[str] = []
        for raw in raw_candidates:
            text = str(raw or "").strip()
            if not text:
                continue
            variants = {
                text,
                text.lower(),
                text.replace(" ", "_"),
                text.lower().replace(" ", "_"),
                text.replace("-", "_"),
                text.lower().replace("-", "_").replace(" ", "_"),
            }
            for variant in variants:
                if variant and variant not in candidates:
                    candidates.append(variant)

        alias_map = {
            "glass_bottle": ["drink_bottle", "wine_bottle"],
            "glass bottle": ["drink_bottle", "wine_bottle"],
            "bottle": ["drink_bottle", "wine_bottle"],
            "beer mug": ["beer_mug"],
            "soda can": ["soda_can"],
            "drink bottle": ["drink_bottle"],
            "wine bottle": ["wine_bottle"],
        }
        for candidate in list(candidates):
            for alias in alias_map.get(candidate, []):
                if alias not in candidates:
                    candidates.append(alias)
        return candidates

    def select_centroid_model_target_name(self) -> str:
        adapter = getattr(self, "centroid_model_adapter", None)
        object_to_id = getattr(adapter, "object_to_id", {}) if adapter is not None else {}
        candidates = self.centroid_model_target_candidates()
        if not object_to_id:
            return candidates[0] if candidates else self.target_name
        for candidate in candidates:
            if candidate in object_to_id:
                return candidate
        raise ValueError(
            "No centroid model target_name matched checkpoint classes. "
            f"candidates={candidates}, available={sorted(object_to_id)}. "
            "Set STARVLA_CENTROID_MODEL_TARGET_NAME explicitly."
        )

    def estimate_visual_target_from_centroid_model(
        self,
        request_id: int,
        bbox_payload: Any,
    ) -> Optional[dict[str, Any]]:
        if not getattr(self, "centroid_model_enable", False):
            return None
        adapter = getattr(self, "centroid_model_adapter", None)
        if adapter is None:
            rospy.logwarn("Centroid model is enabled but adapter is not loaded.")
            return None

        context = getattr(self, "request_visual_context", {}).get(int(request_id))
        if context is None:
            rospy.logwarn("Cannot run centroid model: no visual context for request_id=%s", request_id)
            return None

        image = context.get("image")
        if image is None:
            rospy.logwarn("Cannot run centroid model: visual context has no RGB image for request_id=%s", request_id)
            return None
        image = np.asarray(image, dtype=np.uint8)
        image_shape = tuple(int(value) for value in image.shape[:2])
        bbox = self.extract_bbox_xyxy_image(bbox_payload, image_shape)
        if bbox is None:
            rospy.logwarn("Cannot run centroid model: invalid bbox payload=%s", bbox_payload)
            return None

        try:
            target_name = self.select_centroid_model_target_name()
        except ValueError as exc:
            rospy.logwarn("%s", exc)
            return None

        state = np.asarray(context["state"], dtype=np.float64).reshape(-1)
        if state.size < 6:
            rospy.logwarn("Cannot run centroid model: invalid state shape=%s", state.shape)
            return None

        camera_info = context.get("camera_info")
        if camera_info is None:
            try:
                fx, fy, cx, cy = self.camera_intrinsics(image_shape)
            except (TypeError, ValueError):
                fx = fy = cx = cy = math.nan
        else:
            fx, fy, cx, cy = (float(value) for value in camera_info)

        extrinsic = context.get("extrinsic")
        if extrinsic is None:
            trans_body_camera = np.zeros(3, dtype=np.float64)
            rot_body_camera = DEFAULT_CAMERA_TO_BODY_ROT
        else:
            trans_body_camera, rot_body_camera = extrinsic

        sample = {
            "rgb": image,
            "depth": context.get("depth"),
            "bbox": [float(value) for value in bbox],
            "history": [],
            "odom": state.copy(),
            "camera_intrinsic": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "depth_extrinsic": {
                "R_body_camera": np.asarray(rot_body_camera, dtype=np.float64).copy(),
                "t_body_camera": np.asarray(trans_body_camera, dtype=np.float64).copy(),
            },
            "target_name": target_name,
            "operation": self.operation,
        }
        result = adapter.predict(sample)
        if not isinstance(result, dict) or not result.get("ok"):
            error = result.get("error") if isinstance(result, dict) else result
            rospy.logwarn("Centroid model prediction failed: %s", error)
            return None

        frame = str(result.get("frame", "body")).strip().lower()
        position = np.asarray(result.get("position"), dtype=np.float64).reshape(-1)
        if position.size != 3 or not np.all(np.isfinite(position)):
            rospy.logwarn("Centroid model returned invalid position: %s", result.get("position"))
            return None

        point_body: Optional[np.ndarray]
        point_camera: Optional[np.ndarray]
        if frame == "body":
            point_body = position
            point_camera = None
        elif frame == "camera":
            point_camera = position
            point_body = np.asarray(rot_body_camera @ point_camera + trans_body_camera, dtype=np.float64)
        elif frame == "world":
            rot_world_body = rotation_matrix_from_rpy(float(state[3]), float(state[4]), float(state[5])).astype(np.float64)
            point_body = np.asarray(rot_world_body.T @ (position - state[:3]), dtype=np.float64)
            point_camera = None
        else:
            rospy.logwarn("Centroid model returned unsupported frame=%s", frame)
            return None

        rot_world_body = rotation_matrix_from_rpy(float(state[3]), float(state[4]), float(state[5])).astype(np.float64)
        point_world = np.asarray(state[:3] + rot_world_body @ point_body, dtype=np.float64)
        if not all(np.all(np.isfinite(arr)) for arr in (point_body, point_world)):
            rospy.logwarn("Centroid model transformed point is non-finite.")
            return None

        estimate = {
            "request_id": int(request_id),
            "wall_time": time.time(),
            "monotonic_time": time.monotonic(),
            "source": "centroid_model",
            "model_checkpoint": self.centroid_model_checkpoint,
            "model_input_mode": self.centroid_model_input,
            "model_target_name": target_name,
            "model_confidence": float(result.get("confidence", 1.0)),
            "bbox_xyxy_image": [float(value) for value in bbox],
            "target_position_body": [float(value) for value in point_body],
            "target_position_world": [float(value) for value in point_world],
            "target_position_camera": [] if point_camera is None else [float(value) for value in point_camera],
            "camera_intrinsics": [float(fx), float(fy), float(cx), float(cy)],
            "depth_age_s": float(context.get("depth_age_s", math.inf)),
            "extrinsic_age_s": float(context.get("extrinsic_age_s", math.inf)),
            "debug": result.get("debug", {}),
        }
        self.latest_visual_target = estimate
        rospy.loginfo(
            "Estimated grasp target from centroid model: request_id=%d target=%s bbox=(%.1f, %.1f, %.1f, %.1f) "
            "body=(%.3f, %.3f, %.3f) world=(%.3f, %.3f, %.3f) conf=%.3f",
            int(request_id),
            target_name,
            float(bbox[0]),
            float(bbox[1]),
            float(bbox[2]),
            float(bbox[3]),
            float(point_body[0]),
            float(point_body[1]),
            float(point_body[2]),
            float(point_world[0]),
            float(point_world[1]),
            float(point_world[2]),
            float(estimate["model_confidence"]),
        )
        self.save_visual_target_estimate(int(request_id), estimate)
        return estimate

    def estimate_visual_target_from_bbox(self, request_id: int, bbox_payload: Any) -> Optional[dict[str, Any]]:
        self.latest_visual_target = None
        model_estimate = self.estimate_visual_target_from_centroid_model(request_id, bbox_payload)
        if model_estimate is not None:
            return model_estimate
        if getattr(self, "centroid_model_enable", False) and self.centroid_model_fallback == "none":
            return None
        if not getattr(self, "grasp_use_bbox_depth", False):
            return None

        context = getattr(self, "request_visual_context", {}).get(int(request_id))
        if context is None:
            rospy.logwarn("Cannot estimate grasp target from bbox: no visual context for request_id=%s", request_id)
            return None

        depth = context.get("depth")
        if depth is None:
            rospy.logwarn(
                "Cannot estimate grasp target from bbox: no depth image yet on %s",
                getattr(self, "depth_topic", "/x500_camera/image/depth/raw"),
            )
            return None
        depth_age_s = float(context.get("depth_age_s", math.inf))
        depth_timeout_s = getattr(self, "depth_timeout_s", getattr(self, "obs_timeout_s", 2.0))
        if depth_age_s > depth_timeout_s:
            rospy.logwarn(
                "Cannot estimate grasp target from bbox: depth is stale age=%.3fs timeout=%.3fs topic=%s",
                depth_age_s,
                depth_timeout_s,
                getattr(self, "depth_topic", "/x500_camera/image/depth/raw"),
            )
            return None

        depth = np.asarray(depth, dtype=np.float64)
        image_shape = tuple(int(value) for value in context["image_shape"])
        bbox = self.extract_bbox_xyxy_image(bbox_payload, image_shape)
        if bbox is None:
            rospy.logwarn("Cannot estimate grasp target from bbox: invalid bbox payload=%s", bbox_payload)
            return None

        img_h, img_w = image_shape
        depth_h, depth_w = depth.shape[:2]
        scale_x = float(depth_w) / max(float(img_w), 1.0)
        scale_y = float(depth_h) / max(float(img_h), 1.0)
        depth_box = bbox * np.asarray([scale_x, scale_y, scale_x, scale_y], dtype=np.float64)
        x1, y1, x2, y2 = depth_box.tolist()
        cx_depth = 0.5 * (x1 + x2)
        cy_depth = 0.5 * (y1 + y2)
        bbox_depth_inner_ratio = getattr(self, "bbox_depth_inner_ratio", 0.80)
        half_w = max(0.5 * (x2 - x1) * bbox_depth_inner_ratio, 0.5)
        half_h = max(0.5 * (y2 - y1) * bbox_depth_inner_ratio, 0.5)
        ix1 = int(np.clip(math.floor(cx_depth - half_w), 0, max(depth_w - 1, 0)))
        iy1 = int(np.clip(math.floor(cy_depth - half_h), 0, max(depth_h - 1, 0)))
        ix2 = int(np.clip(math.ceil(cx_depth + half_w), 0, depth_w))
        iy2 = int(np.clip(math.ceil(cy_depth + half_h), 0, depth_h))
        if ix2 <= ix1 or iy2 <= iy1:
            rospy.logwarn("Cannot estimate grasp target from bbox: empty depth crop bbox=%s", bbox.tolist())
            return None

        crop = depth[iy1:iy2, ix1:ix2]
        depth_min_m = getattr(self, "depth_min_m", 0.05)
        depth_max_m = getattr(self, "depth_max_m", 8.0)
        valid = crop[np.isfinite(crop) & (crop >= depth_min_m) & (crop <= depth_max_m)]
        if valid.size == 0:
            rospy.logwarn(
                "Cannot estimate grasp target from bbox: no valid depth values in crop=%s depth_range=[%.3f, %.3f]",
                (ix1, iy1, ix2, iy2),
                depth_min_m,
                depth_max_m,
            )
            return None

        bbox_depth_percentile = getattr(self, "bbox_depth_percentile", 35.0)
        depth_m = float(np.percentile(valid, bbox_depth_percentile))
        try:
            camera_info = context.get("camera_info")
            if camera_info is None:
                fx, fy, cx, cy = self.camera_intrinsics(image_shape)
            else:
                fx, fy, cx, cy = (float(value) for value in camera_info)
                if not all(math.isfinite(value) for value in (fx, fy, cx, cy)) or fx <= 0.0 or fy <= 0.0:
                    raise ValueError(f"invalid captured CameraInfo fx={fx} fy={fy} cx={cx} cy={cy}")
        except (TypeError, ValueError) as exc:
            rospy.logwarn("Cannot estimate grasp target from bbox: %s", exc)
            return None
        bbox_depth_anchor_x = min(max(float(getattr(self, "bbox_depth_anchor_x", 0.5)), 0.0), 1.0)
        bbox_depth_anchor_y = min(max(float(getattr(self, "bbox_depth_anchor_y", 0.5)), 0.0), 1.0)
        depth_point_mode = str(getattr(self, "bbox_depth_point_mode", "component")).strip().lower()
        if depth_point_mode not in {"component", "anchor"}:
            depth_point_mode = "component"
        u = float(np.clip(bbox[0] + (bbox[2] - bbox[0]) * bbox_depth_anchor_x, 0.0, max(float(img_w - 1), 0.0)))
        v = float(np.clip(bbox[1] + (bbox[3] - bbox[1]) * bbox_depth_anchor_y, 0.0, max(float(img_h - 1), 0.0)))
        component_info: Optional[dict[str, Any]] = None
        if depth_point_mode == "component":
            component_info = self.estimate_depth_component_anchor(
                depth=depth,
                depth_box=(x1, y1, x2, y2),
                seed_depth_m=depth_m,
                depth_min_m=depth_min_m,
                depth_max_m=depth_max_m,
            )
            if component_info is not None:
                u = float(component_info["u_image"])
                v = float(component_info["v_image"])
                depth_m = float(component_info["depth_m"])
            else:
                depth_point_mode = "anchor"
        point_camera = np.asarray(
            [
                (u - cx) * depth_m / fx,
                (v - cy) * depth_m / fy,
                depth_m,
            ],
            dtype=np.float64,
        )
        point_camera_raw = point_camera.copy()
        bbox_depth_target_offset_m = getattr(self, "bbox_depth_target_offset_m", 0.0)
        if bbox_depth_target_offset_m != 0.0:
            ray = point_camera / max(float(np.linalg.norm(point_camera)), 1.0e-9)
            point_camera = point_camera + ray * float(bbox_depth_target_offset_m)

        extrinsic = context.get("extrinsic")
        if extrinsic is None:
            trans_body_camera = np.zeros(3, dtype=np.float64)
            rot_body_camera = DEFAULT_CAMERA_TO_BODY_ROT
            extrinsic_source = "default"
            rospy.logwarn_throttle(
                5.0,
                "Using default depth camera extrinsic; waiting for %s for exact camera->body transform.",
                getattr(self, "depth_extrinsic_topic", "/vins_estimator/extrinsic"),
            )
        else:
            trans_body_camera, rot_body_camera = extrinsic
            extrinsic_source = getattr(self, "depth_extrinsic_topic", "/vins_estimator/extrinsic")

        point_body = np.asarray(rot_body_camera @ point_camera + trans_body_camera, dtype=np.float64)
        state = np.asarray(context["state"], dtype=np.float64).reshape(-1)
        if state.size < 6:
            rospy.logwarn("Cannot estimate grasp target world position: invalid state shape=%s", state.shape)
            return None
        rot_world_body = rotation_matrix_from_rpy(float(state[3]), float(state[4]), float(state[5])).astype(np.float64)
        point_world = np.asarray(state[:3] + rot_world_body @ point_body, dtype=np.float64)

        if not all(np.all(np.isfinite(arr)) for arr in (point_camera, point_body, point_world)):
            rospy.logwarn("Cannot estimate grasp target from bbox: non-finite transformed point.")
            return None

        estimate = {
            "request_id": int(request_id),
            "wall_time": time.time(),
            "monotonic_time": time.monotonic(),
            "source": "bbox_depth",
            "bbox_xyxy_image": [float(value) for value in bbox],
            "depth_crop_xyxy": [int(ix1), int(iy1), int(ix2), int(iy2)],
            "depth_m": float(depth_m),
            "depth_percentile": float(bbox_depth_percentile),
            "valid_depth_count": int(valid.size),
            "camera_intrinsics": [float(fx), float(fy), float(cx), float(cy)],
            "depth_point_mode": depth_point_mode,
            "bbox_anchor_xy": [float(bbox_depth_anchor_x), float(bbox_depth_anchor_y)],
            "bbox_anchor_pixel_image": [float(u), float(v)],
            "depth_component_pixel_count": int(component_info["pixel_count"]) if component_info is not None else 0,
            "depth_component_roi_xyxy": component_info["roi_xyxy"] if component_info is not None else None,
            "depth_component_depth_window_m": (
                component_info["depth_window_m"] if component_info is not None else None
            ),
            "target_offset_m": float(bbox_depth_target_offset_m),
            "target_position_camera_raw": [float(value) for value in point_camera_raw],
            "target_position_camera": [float(value) for value in point_camera],
            "target_position_body": [float(value) for value in point_body],
            "target_position_world": [float(value) for value in point_world],
            "extrinsic_source": extrinsic_source,
            "depth_age_s": float(context.get("depth_age_s", math.inf)),
            "extrinsic_age_s": float(context.get("extrinsic_age_s", math.inf)),
        }
        self.latest_visual_target = estimate
        rospy.loginfo(
            "Estimated grasp target from bbox+depth: request_id=%d bbox=(%.1f, %.1f, %.1f, %.1f) "
            "depth=%.3f camera=(%.3f, %.3f, %.3f) body=(%.3f, %.3f, %.3f) world=(%.3f, %.3f, %.3f)",
            int(request_id),
            float(bbox[0]),
            float(bbox[1]),
            float(bbox[2]),
            float(bbox[3]),
            depth_m,
            float(point_camera[0]),
            float(point_camera[1]),
            float(point_camera[2]),
            float(point_body[0]),
            float(point_body[1]),
            float(point_body[2]),
            float(point_world[0]),
            float(point_world[1]),
            float(point_world[2]),
        )
        self.save_visual_target_estimate(int(request_id), estimate)
        return estimate

    def estimate_depth_component_anchor(
        self,
        *,
        depth: np.ndarray,
        depth_box: tuple[float, float, float, float],
        seed_depth_m: float,
        depth_min_m: float,
        depth_max_m: float,
    ) -> Optional[dict[str, Any]]:
        depth_h, depth_w = depth.shape[:2]
        x1, y1, x2, y2 = depth_box
        box_w = max(float(x2 - x1), 1.0)
        box_h = max(float(y2 - y1), 1.0)
        pad_ratio = max(float(getattr(self, "bbox_depth_component_pad_ratio", 0.75)), 0.0)
        rx1 = int(np.clip(math.floor(x1 - box_w * pad_ratio), 0, max(depth_w - 1, 0)))
        ry1 = int(np.clip(math.floor(y1 - box_h * pad_ratio), 0, max(depth_h - 1, 0)))
        rx2 = int(np.clip(math.ceil(x2 + box_w * pad_ratio), 0, depth_w))
        ry2 = int(np.clip(math.ceil(y2 + box_h * pad_ratio), 0, depth_h))
        if rx2 <= rx1 or ry2 <= ry1:
            return None

        roi = np.asarray(depth[ry1:ry2, rx1:rx2], dtype=np.float64)
        near_m = max(float(getattr(self, "bbox_depth_component_near_m", 0.05)), 0.0)
        far_m = max(float(getattr(self, "bbox_depth_component_far_m", 0.12)), 0.0)
        low = max(float(seed_depth_m) - near_m, float(depth_min_m))
        high = min(float(seed_depth_m) + far_m, float(depth_max_m))
        mask = np.isfinite(roi) & (roi >= low) & (roi <= high)
        if not np.any(mask):
            return None

        largest = self.largest_mask_component(mask)
        min_pixels = max(int(getattr(self, "bbox_depth_component_min_pixels", 20)), 1)
        if largest is None or int(largest.shape[0]) < min_pixels:
            return None

        ys = largest[:, 0].astype(np.float64)
        xs = largest[:, 1].astype(np.float64)
        depths = roi[largest[:, 0], largest[:, 1]].astype(np.float64)
        if depths.size == 0:
            return None

        return {
            "u_image": float(rx1 + np.median(xs)),
            "v_image": float(ry1 + np.median(ys)),
            "depth_m": float(np.median(depths)),
            "pixel_count": int(largest.shape[0]),
            "roi_xyxy": [int(rx1), int(ry1), int(rx2), int(ry2)],
            "depth_window_m": [float(low), float(high)],
        }

    @staticmethod
    def largest_mask_component(mask: np.ndarray) -> Optional[np.ndarray]:
        mask = np.asarray(mask, dtype=bool)
        if not np.any(mask):
            return None
        if cv2 is not None:
            labels_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
                mask.astype(np.uint8),
                connectivity=8,
            )
            if labels_count <= 1:
                return None
            areas = stats[1:, cv2.CC_STAT_AREA]
            component_id = int(np.argmax(areas) + 1)
            coords = np.argwhere(labels == component_id)
            return coords.astype(np.int64, copy=False)

        visited = np.zeros(mask.shape, dtype=bool)
        best: list[tuple[int, int]] = []
        height, width = mask.shape
        for start_y, start_x in np.argwhere(mask):
            start_y = int(start_y)
            start_x = int(start_x)
            if visited[start_y, start_x]:
                continue
            stack = [(start_y, start_x)]
            visited[start_y, start_x] = True
            current: list[tuple[int, int]] = []
            while stack:
                y, x = stack.pop()
                current.append((y, x))
                for ny in range(max(0, y - 1), min(height, y + 2)):
                    for nx in range(max(0, x - 1), min(width, x + 2)):
                        if visited[ny, nx] or not mask[ny, nx]:
                            continue
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if len(current) > len(best):
                best = current
        if not best:
            return None
        return np.asarray(best, dtype=np.int64)

    def save_visual_target_estimate(self, request_id: int, estimate: dict[str, Any]) -> None:
        out_dir = self.request_save_dir(request_id)
        if out_dir is None:
            return
        source = str(estimate.get("source", "visual_target")).strip().lower() or "visual_target"
        safe_source = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in source)
        with open(out_dir / f"visual_target_{safe_source}.json", "w", encoding="utf-8") as f:
            json.dump(estimate, f, ensure_ascii=False, indent=2)

    def recent_visual_target_for_grasp(self) -> Optional[dict[str, Any]]:
        estimate = getattr(self, "latest_visual_target", None)
        if not estimate:
            return None
        visual_target_max_age_s = getattr(self, "visual_target_max_age_s", 60.0)
        if visual_target_max_age_s <= 0.0:
            return estimate
        age_s = time.monotonic() - float(estimate.get("monotonic_time", 0.0))
        if age_s > visual_target_max_age_s:
            rospy.logwarn(
                "Latest bbox+depth grasp target is stale: age=%.3fs max=%.3fs",
                age_s,
                visual_target_max_age_s,
            )
            return None
        return estimate

    def append_keyframe(self, image: np.ndarray) -> None:
        if self.max_history <= 0:
            return
        with self.lock:
            self.history.append(np.asarray(image, dtype=np.uint8).copy())
        rospy.loginfo("Added current observation as next keyframe. history_count=%d", len(self.history))

    def clear_history(self, reason: str) -> None:
        with self.lock:
            cleared = len(self.history)
            self.history.clear()
        rospy.loginfo("Cleared StarVLA history frames after %s: cleared=%d", reason, cleared)

    def switch_to_place_phase(self, reason: str) -> None:
        previous_target = self.target_name
        self.operation = "put"
        self.target_name = self.place_target_name
        self.clear_history(reason)
        rospy.loginfo(
            "StarVLA phase switched to put after %s: target %s -> %s. Scene object deletion is disabled in put phase.",
            reason,
            previous_target,
            self.target_name,
        )

    def build_request(self, image: np.ndarray, state: np.ndarray, history: list[np.ndarray]) -> dict[str, Any]:
        self.request_id += 1
        task: dict[str, Any] = {
            "instruction": self.instruction,
            "target_name": self.target_name,
            "operation": self.operation,
        }
        if self.task_prompt:
            task["prompt"] = self.task_prompt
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
            "task": task,
            "obs": obs,
        }

    def save_request_obs(self, request: dict[str, Any]) -> None:
        if not self.obs_save_dir:
            return

        request_id = int(request.get("request_id", 0))
        out_dir = Path(self.obs_save_dir).expanduser() / f"request_{request_id:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        obs = request.get("obs", {})
        rgb_frames = obs.get("rgb_frames")
        identities = obs.get("rgb_frame_identity", [])
        if rgb_frames is not None:
            if not isinstance(rgb_frames, (list, tuple)) or not rgb_frames:
                raise ValueError("obs.rgb_frames must be a nonempty ordered list")
            current_index = identities.index("current_frame") if "current_frame" in identities else len(rgb_frames) - 1
            image = np.asarray(rgb_frames[current_index], dtype=np.uint8)
        else:
            image = np.asarray(obs.get("image"), dtype=np.uint8)
        history = obs.get("history", [])
        arrays = {"image": image}
        if rgb_frames is not None:
            for idx, frame in enumerate(rgb_frames):
                arrays[f"rgb_frame_{idx:02d}"] = np.asarray(frame, dtype=np.uint8)
        if "state" in obs:
            arrays["state"] = np.asarray(obs.get("state"), dtype=np.float32)
        for idx, hist_image in enumerate(history):
            arrays[f"history_{idx:02d}"] = np.asarray(hist_image, dtype=np.uint8)
        np.savez_compressed(out_dir / "obs.npz", **arrays)
        if cv2 is not None:
            cv2.imwrite(str(out_dir / "image.jpg"), image[:, :, ::-1])
            if rgb_frames is not None:
                for idx, frame in enumerate(rgb_frames):
                    identity = identities[idx] if idx < len(identities) else "unknown"
                    frame_arr = np.asarray(frame, dtype=np.uint8)
                    cv2.imwrite(str(out_dir / f"rgb_frame_{idx:02d}_{identity}.jpg"), frame_arr[:, :, ::-1])
            for idx, hist_image in enumerate(history):
                hist_arr = np.asarray(hist_image, dtype=np.uint8)
                cv2.imwrite(str(out_dir / f"history_{idx:02d}.jpg"), hist_arr[:, :, ::-1])

        metadata = {
            "protocol": request.get("protocol"),
            "request_id": request_id,
            "timestamp": request.get("timestamp"),
            "task": request.get("task"),
            "image_shape": list(image.shape),
            "history_count": len(history),
            "rgb_frame_identity": identities if rgb_frames is not None else None,
            "rgb_frame_count": len(rgb_frames) if rgb_frames is not None else None,
            "send_state": "state" in obs,
        }
        with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def request_save_dir(self, request_id: int) -> Optional[Path]:
        obs_save_dir = getattr(self, "obs_save_dir", "")
        if not obs_save_dir:
            return None
        out_dir = Path(obs_save_dir).expanduser() / f"request_{int(request_id):06d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def save_bbox_overlay(self, request_id: int, image: np.ndarray, bbox_payload: Any) -> None:
        out_dir = self.request_save_dir(request_id)
        if out_dir is None:
            rospy.loginfo("BBox returned but STARVLA_OBS_SAVE_DIR is empty; skip bbox overlay save.")
            return

        if cv2 is None:
            rospy.logwarn("BBox returned but OpenCV is unavailable; cannot save bbox overlay jpg.")
            return

        if not isinstance(bbox_payload, dict):
            rospy.logwarn("BBox payload is invalid: %s", type(bbox_payload).__name__)
            return

        bbox = bbox_payload.get("xyxy_image")
        if bbox is None:
            bbox = bbox_payload.get("xyxy_model")
        if bbox is None:
            rospy.logwarn("BBox payload has no xyxy_image/xyxy_model.")
            return

        box = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if box.size != 4:
            rospy.logwarn("Invalid bbox shape: %s", box.shape)
            return

        overlay = np.asarray(image, dtype=np.uint8).copy()
        h, w = overlay.shape[:2]
        x1, y1, x2, y2 = box.tolist()
        x1 = int(np.clip(round(x1), 0, max(w - 1, 0)))
        y1 = int(np.clip(round(y1), 0, max(h - 1, 0)))
        x2 = int(np.clip(round(x2), 0, max(w - 1, 0)))
        y2 = int(np.clip(round(y2), 0, max(h - 1, 0)))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 3)
        cv2.putText(
            overlay,
            f"{self.target_name}: [{x1},{y1},{x2},{y2}]",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(out_dir / "bbox_overlay.jpg"), overlay[:, :, ::-1])

    def ego_action_to_world_goal(self, base_state: np.ndarray, action_step: np.ndarray) -> tuple[float, float, float, float]:
        action_step = np.asarray(action_step, dtype=np.float32).reshape(-1)
        if action_step.size < 6:
            raise ValueError(f"Expected 6D action, got shape={action_step.shape}")

        current_pos = base_state[:3].astype(np.float32)
        roll, pitch, yaw = [float(x) for x in base_state[3:6]]
        delta_ego = action_step[:3].astype(np.float32)

        rot = rotation_matrix_from_rpy(roll, pitch, yaw)
        delta_world = delta_ego @ rot.T
        goal_pos = current_pos + delta_world
        goal_yaw = wrap_to_pi(yaw + float(action_step[5]))

        return float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2]), float(goal_yaw)

    def select_horizon_indices(self, horizon_len: int) -> list[int]:
        return select_horizon_indices(horizon_len, self.horizon_points)

    def is_big_turn_horizon(self, horizon: np.ndarray) -> bool:
        horizon = np.asarray(horizon, dtype=np.float32)
        if horizon.ndim != 2 or horizon.shape[0] < 2 or horizon.shape[1] < 6:
            return False
        yaw_delta = abs(wrap_to_pi(float(horizon[-1, 5]) - float(horizon[0, 5])))
        return yaw_delta > self.keyframe_yaw_threshold_rad

    def latest_state_snapshot(self) -> Optional[np.ndarray]:
        now = time.monotonic()
        with self.lock:
            if self.latest_state is None:
                return None
            if now - self.latest_odom_time > self.obs_timeout_s:
                return None
            return self.latest_state.copy()

    def read_goal_wait_command(self) -> str:
        if not self.goal_skip_stdin or not self.goal_skip_keys:
            return ""
        if sys.stdin is None or not sys.stdin.isatty():
            return ""
        try:
            readable, _, _ = select.select([sys.stdin], [], [], 0.0)
        except Exception as exc:
            rospy.logwarn_throttle(5.0, "Goal wait stdin polling unavailable: %s", exc)
            return ""
        if not readable:
            return ""
        return sys.stdin.readline().strip()

    async def wait_until_goal_reached(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        *,
        position_tolerance_m: Optional[float] = None,
        yaw_tolerance_rad: Optional[float] = None,
        timeout_s: Optional[float] = None,
        allow_skip: bool = True,
        goal_label: str = "StarVLA goal",
    ) -> bool:
        position_tolerance_m = (
            self.goal_pos_tolerance_m if position_tolerance_m is None else float(position_tolerance_m)
        )
        yaw_tolerance_rad = (
            self.goal_yaw_tolerance_rad if yaw_tolerance_rad is None else float(yaw_tolerance_rad)
        )
        timeout_s = self.goal_timeout_s if timeout_s is None else float(timeout_s)
        wait_parameters = (position_tolerance_m, yaw_tolerance_rad, timeout_s)
        if any(not math.isfinite(value) or value < 0.0 for value in wait_parameters):
            raise ValueError("Goal tolerances and timeout must be finite and >= 0")

        start = time.monotonic()
        target_pos = np.asarray([x, y, z], dtype=np.float32)
        skip_hint = ",".join(sorted(self.goal_skip_keys))
        while not rospy.is_shutdown():
            route_waypoint_timeout_reached = getattr(
                self, "route_waypoint_timeout_reached", None
            )
            if callable(route_waypoint_timeout_reached) and route_waypoint_timeout_reached():
                return False
            task_success_reached = getattr(self, "task_success_reached", None)
            if callable(task_success_reached) and task_success_reached():
                rospy.loginfo("Task-level success criteria reached while waiting for %s.", goal_label)
                return True
            state = self.latest_state_snapshot()
            if state is None:
                if timeout_s > 0.0 and time.monotonic() - start >= timeout_s:
                    rospy.logwarn("Timed out waiting fresh odom for %s.", goal_label)
                    return False
                rospy.logwarn_throttle(2.0, "Waiting for fresh odom while executing %s.", goal_label)
                await asyncio.sleep(self.goal_wait_poll_s)
                continue

            pos_err = float(np.linalg.norm(state[:3] - target_pos))
            yaw_err = abs(wrap_to_pi(float(state[5]) - yaw))
            if pos_err <= position_tolerance_m and yaw_err <= yaw_tolerance_rad:
                return True

            if allow_skip:
                command = self.read_goal_wait_command()
                if command:
                    normalized = command.lower()
                    if normalized in self.goal_skip_keys:
                        rospy.logwarn(
                            "Skipped waiting %s by user input '%s': pos_err=%.3f yaw_err=%.3f",
                            goal_label,
                            command,
                            pos_err,
                            yaw_err,
                        )
                        return True
                    rospy.loginfo(
                        "Ignored goal-wait input '%s'. Use one of [%s] to skip current waypoint.",
                        command,
                        skip_hint,
                    )

            if timeout_s > 0.0 and time.monotonic() - start >= timeout_s:
                rospy.logwarn(
                    "Timed out waiting %s: pos_err=%.3f yaw_err=%.3f target=(%.3f, %.3f, %.3f, %.3f)",
                    goal_label,
                    pos_err,
                    yaw_err,
                    x,
                    y,
                    z,
                    yaw,
                )
                return False

            skip_suffix = f"; type {skip_hint}+Enter to skip" if allow_skip and skip_hint else ""
            rospy.loginfo_throttle(
                2.0,
                "Waiting %s: pos_err=%.3f/%.3f yaw_err=%.3f/%.3f%s",
                goal_label,
                pos_err,
                position_tolerance_m,
                yaw_err,
                yaw_tolerance_rad,
                skip_suffix,
            )
            await asyncio.sleep(self.goal_wait_poll_s)
        return False

    def write_goal_event(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        *,
        source: str = "starvla_policy_client",
        control_mode: str | None = None,
        teleport: bool = False,
        teleport_hold_sec: float | None = None,
        teleport_hold_until_release: bool = False,
    ) -> None:
        if not self.goal_event_file:
            return
        payload = {
            "event_id": 1,
            "wall_time": time.time(),
            "goal": {"position": [x, y, z], "rpy": [0.0, 0.0, yaw]},
            "source": source,
        }
        if control_mode:
            payload["control_mode"] = control_mode
        if teleport:
            payload["teleport"] = True
            payload["teleport_hold_until_release"] = bool(
                teleport_hold_until_release
            )
            if teleport_hold_sec is not None:
                payload["teleport_hold_sec"] = max(float(teleport_hold_sec), 0.0)
        try:
            if os.path.isfile(self.goal_event_file):
                with open(self.goal_event_file, "r", encoding="utf-8") as f:
                    prev = json.load(f)
                payload["event_id"] = int(prev.get("event_id", 0)) + 1
        except Exception:
            payload["event_id"] = int(time.time() * 1000)

        os.makedirs(os.path.dirname(self.goal_event_file), exist_ok=True)
        tmp = f"{self.goal_event_file}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, self.goal_event_file)

    def write_scene_object_command(
        self,
        action: str,
        object_name: str,
        *,
        pose: Optional[list[float]] = None,
        extra_payload: Optional[dict[str, Any]] = None,
        speed_mps: Optional[float] = None,
        position_tolerance_m: Optional[float] = None,
        yaw_tolerance_rad: Optional[float] = None,
        stop_speed_mps: Optional[float] = None,
        timeout_s: Optional[float] = None,
    ) -> Optional[str]:
        object_name = str(object_name or "").strip()
        if not object_name:
            rospy.logwarn("Scene object command skipped: empty object name.")
            return None
        if not self.scene_object_command_file:
            rospy.logwarn("Scene object command skipped: command file is empty.")
            return None

        command_id = f"{int(time.time() * 1000)}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        payload = {
            "command_id": command_id,
            "action": action,
            "name": object_name,
        }
        if pose is not None:
            payload["pose"] = [float(value) for value in pose]
        if extra_payload:
            payload.update(extra_payload)
        for key, value in (
            ("speed_mps", speed_mps),
            ("position_tolerance_m", position_tolerance_m),
            ("yaw_tolerance_rad", yaw_tolerance_rad),
            ("stop_speed_mps", stop_speed_mps),
            ("timeout_s", timeout_s),
        ):
            if value is not None:
                payload[key] = float(value)
        command_path = Path(self.scene_object_command_file).expanduser()
        command_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = command_path.with_suffix(command_path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(str(tmp_path), str(command_path))
        rospy.loginfo("Sent scene object command: action=%s name=%s command_id=%s", action, object_name, command_id)
        return command_id

    async def wait_scene_object_command(
        self,
        command_id: str,
        *,
        require_confirmation: bool = False,
        timeout_s: Optional[float] = None,
    ) -> bool:
        if not self.delete_wait and not require_confirmation:
            return True
        if not self.scene_object_command_state_file:
            if require_confirmation:
                rospy.logwarn(
                    "Cannot confirm scene object command: state file is empty. command_id=%s",
                    command_id,
                )
                return False
            return True

        wait_timeout_s = self.delete_timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(wait_timeout_s) or wait_timeout_s < 0.0:
            raise ValueError("scene object command timeout must be finite and >= 0")

        state_path = Path(self.scene_object_command_state_file).expanduser()
        start = time.monotonic()
        logged_visual_truth_comparison = False
        while not rospy.is_shutdown():
            if state_path.is_file():
                try:
                    with open(state_path, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                    if str(payload.get("command_id", "")).strip() == command_id:
                        status = str(payload.get("status", "")).strip().lower()
                        message = str(payload.get("message", "")).strip()
                        error = str(payload.get("error", "")).strip()
                        if not logged_visual_truth_comparison:
                            comparison = payload.get("visual_vs_truth")
                            if isinstance(comparison, dict):
                                visual_world = comparison.get("visual_target_world")
                                truth_world = comparison.get("truth_bbox_center_world")
                                delta_world = comparison.get("delta_world")
                                visual_body = comparison.get("visual_target_body")
                                truth_body = comparison.get("truth_bbox_center_body")
                                delta_body = comparison.get("delta_body")
                                try:
                                    error_world_m = float(comparison.get("error_world_m"))
                                    error_body_m = float(comparison.get("error_body_m"))
                                except (TypeError, ValueError):
                                    error_world_m = error_body_m = math.nan
                                rospy.loginfo(
                                    "Visual target vs simulator truth: "
                                    "visual_world=%s truth_world=%s delta_world=%s error_world=%.3fm "
                                    "visual_body=%s truth_body=%s delta_body=%s error_body=%.3fm",
                                    visual_world,
                                    truth_world,
                                    delta_world,
                                    error_world_m,
                                    visual_body,
                                    truth_body,
                                    delta_body,
                                    error_body_m,
                                )
                                logged_visual_truth_comparison = True
                        if status == "success":
                            rospy.loginfo("Scene object command completed: %s", message or command_id)
                            return True
                        if status == "error":
                            rospy.logwarn("Scene object command failed: %s", error or message or command_id)
                            return False
                        if status == "running":
                            try:
                                pos_err = float(payload["position_error_m"])
                                pos_tol = float(payload["position_tolerance_m"])
                                yaw_err = float(payload["yaw_error_rad"])
                                yaw_tol = float(payload["yaw_tolerance_rad"])
                            except (KeyError, TypeError, ValueError):
                                pos_err = pos_tol = yaw_err = yaw_tol = math.nan
                            if all(math.isfinite(value) for value in (pos_err, pos_tol, yaw_err, yaw_tol)):
                                label = str(payload.get("progress_label", "")).strip() or "scene object command"
                                elapsed_suffix = ""
                                try:
                                    elapsed_s = float(payload.get("elapsed_s", math.nan))
                                    running_timeout_s = float(payload.get("timeout_s", math.nan))
                                except (TypeError, ValueError):
                                    elapsed_s = running_timeout_s = math.nan
                                if math.isfinite(elapsed_s):
                                    if math.isfinite(running_timeout_s) and running_timeout_s > 0.0:
                                        elapsed_suffix = f" elapsed={elapsed_s:.1f}/{running_timeout_s:.1f}s"
                                    else:
                                        elapsed_suffix = f" elapsed={elapsed_s:.1f}s"
                                rospy.loginfo_throttle(
                                    2.0,
                                    "Waiting %s: pos_err=%.3f/%.3f yaw_err=%.3f/%.3f%s",
                                    label,
                                    pos_err,
                                    pos_tol,
                                    yaw_err,
                                    yaw_tol,
                                    elapsed_suffix,
                                )
                except Exception as exc:
                    rospy.logwarn_throttle(2.0, "Failed reading scene object command state: %s", exc)

            if wait_timeout_s > 0 and time.monotonic() - start > wait_timeout_s:
                rospy.logwarn("Timed out waiting scene object command: command_id=%s", command_id)
                return False
            await asyncio.sleep(0.2)
        return False

    async def handle_target_object(
        self,
        action: str,
        reason: str,
        *,
        require_confirmation: bool = False,
        visual_target: Optional[dict[str, Any]] = None,
    ) -> bool:
        if self.operation != "grasp":
            rospy.loginfo(
                "Skip scene object action=%s after %s because operation=%s target=%s.",
                action,
                reason,
                self.operation,
                self.target_name,
            )
            return False

        object_name = self.scene_object_name.strip()
        if not object_name:
            rospy.logwarn("Cannot handle target object: scene_object_name is empty.")
            return False
        if object_name in self.deleted_targets:
            self.switch_to_place_phase(reason)
            rospy.loginfo(
                "Target object already handled after %s: requested_action=%s scene_object=%s; operation=%s target=%s.",
                reason,
                action,
                object_name,
                self.operation,
                self.target_name,
            )
            return True

        extra_payload = None
        if visual_target:
            extra_payload = {
                "visual_target_source": str(visual_target.get("source", "bbox_depth")),
                "visual_target_request_id": int(visual_target.get("request_id", 0) or 0),
                "visual_target_position_world": [
                    float(value) for value in visual_target.get("target_position_world", [])
                ],
                "visual_target_position_body": [
                    float(value) for value in visual_target.get("target_position_body", [])
                ],
                "visual_target_position_camera": [
                    float(value) for value in visual_target.get("target_position_camera", [])
                ],
                "visual_target_bbox_xyxy_image": [
                    float(value) for value in visual_target.get("bbox_xyxy_image", [])
                ],
                "visual_target_depth_m": float(visual_target.get("depth_m", math.nan)),
                "visual_target_wall_time": float(visual_target.get("wall_time", time.time())),
            }
        if extra_payload is None:
            command_id = self.write_scene_object_command(action, object_name)
        else:
            command_id = self.write_scene_object_command(action, object_name, extra_payload=extra_payload)
        if command_id is None:
            return False
        ok = await self.wait_scene_object_command(command_id, require_confirmation=require_confirmation)
        if ok:
            self.deleted_targets.add(object_name)
            self.switch_to_place_phase(reason)
            rospy.loginfo(
                "Target object handled after %s: action=%s scene_object=%s; operation=%s target=%s.",
                reason,
                action,
                object_name,
                self.operation,
                self.target_name,
            )
        return ok

    async def delete_target_object(self, reason: str) -> bool:
        return await self.handle_target_object(self.delete_action, reason)

    async def grasp_target_object(self, reason: str, *, visual_target: Optional[dict[str, Any]] = None) -> bool:
        return await self.handle_target_object(
            "pickup",
            reason,
            require_confirmation=True,
            visual_target=visual_target,
        )

    async def place_target_object(self, position: np.ndarray, reason: str) -> bool:
        """Release the currently carried object at the annotated place target."""
        target = np.asarray(position, dtype=np.float64).reshape(-1)
        if target.size != 3 or not np.all(np.isfinite(target)):
            rospy.logerr("Cannot place target after %s: invalid target position %s", reason, position)
            return False
        object_name = self.scene_object_name.strip()
        if not object_name:
            rospy.logerr("Cannot place target after %s: scene object name is empty", reason)
            return False
        command_id = self.write_scene_object_command(
            "place", object_name, pose=[float(target[0]), float(target[1]), float(target[2]), 0.0, 0.0, 0.0]
        )
        if command_id is None:
            return False
        return await self.wait_scene_object_command(command_id, require_confirmation=True)

    async def set_target_object_visibility(self, visible: bool, reason: str) -> bool:
        object_name = self.scene_object_name.strip()
        if not object_name:
            rospy.logwarn("Cannot set target object visibility: scene_object_name is empty.")
            return False

        action = "show" if visible else "hide"
        command_id = self.write_scene_object_command(action, object_name)
        if command_id is None:
            return False

        ok = await self.wait_scene_object_command(command_id)
        if not ok:
            return False

        if visible:
            self.deleted_targets.discard(object_name)
            rospy.loginfo(
                "Target object shown after %s: scene_object=%s; operation=%s target=%s.",
                reason,
                object_name,
                self.operation,
                self.target_name,
            )
            return True

        self.deleted_targets.add(object_name)
        if self.operation == "grasp":
            self.switch_to_place_phase(reason)
        rospy.loginfo(
            "Target object hidden after %s: scene_object=%s; operation=%s target=%s.",
            reason,
            object_name,
            self.operation,
            self.target_name,
        )
        return True

    def publish_goal(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        *,
        look_forward: Optional[bool] = None,
        publish_uav_action: bool = True,
    ) -> None:
        local_goal = EgoGoalSet()
        local_goal.drone_id = 0
        local_goal.goal[0] = x
        local_goal.goal[1] = y
        local_goal.goal[2] = z
        local_goal.yaw = yaw
        local_goal.look_forward = self.goal_look_forward if look_forward is None else bool(look_forward)
        local_goal.goal_to_follower = False

        pose_goal = None
        if publish_uav_action and self.uav_action_pub is not None:
            pose_goal = PoseStamped()
            pose_goal.header.frame_id = "world"
            pose_goal.pose.position.x = x
            pose_goal.pose.position.y = y
            pose_goal.pose.position.z = z
            q = tf.transformations.quaternion_from_euler(0.0, 0.0, yaw)
            pose_goal.pose.orientation.x = q[0]
            pose_goal.pose.orientation.y = q[1]
            pose_goal.pose.orientation.z = q[2]
            pose_goal.pose.orientation.w = q[3]

        self.write_goal_event(x, y, z, yaw)
        for idx in range(self.repeat_count):
            self.local_goal_pub.publish(local_goal)
            if pose_goal is not None:
                pose_goal.header.stamp = rospy.Time.now()
                self.uav_action_pub.publish(pose_goal)
            if idx + 1 < self.repeat_count and self.repeat_interval_s > 0:
                rospy.sleep(self.repeat_interval_s)

    async def return_to_grasp_origin(self, return_pose: np.ndarray) -> bool:
        pose = np.asarray(return_pose, dtype=np.float64).reshape(-1)
        if pose.size != 4 or not np.all(np.isfinite(pose)):
            raise ValueError("return_pose must contain exactly 4 finite values [x, y, z, yaw]")

        x, y, z, yaw = (float(value) for value in pose)
        rospy.loginfo(
            "Returning to StarVLA grasp origin: target=(%.3f, %.3f, %.3f, %.3f) timeout=%.3fs",
            x,
            y,
            z,
            yaw,
            self.grasp_return_timeout_s,
        )
        try:
            object_name = str(self.grasp_scene_object_name or "").strip()
            if not object_name:
                raise ValueError("STARVLA_GRASP_SCENE_OBJECT_NAME is required for direct grasp return")
            command_id = self.write_scene_object_command(
                "direct_return",
                object_name,
                pose=[x, y, z, yaw],
                speed_mps=self.grasp_return_speed_mps,
                position_tolerance_m=self.grasp_return_position_tolerance_m,
                yaw_tolerance_rad=self.grasp_return_yaw_tolerance_rad,
                stop_speed_mps=self.grasp_return_stop_speed_mps,
                timeout_s=self.grasp_return_timeout_s,
            )
            if command_id is None:
                raise RuntimeError("failed to write direct grasp return command")
            reached = await self.wait_scene_object_command(
                command_id,
                require_confirmation=True,
                timeout_s=self.grasp_return_timeout_s,
            )
        except Exception as exc:
            rospy.logerr("Failed returning to the manual grasp origin: %s", exc)
            if not rospy.is_shutdown():
                rospy.signal_shutdown("Failed returning to the manual grasp origin")
            return False
        if reached:
            rospy.loginfo("Reached the StarVLA grasp origin by direct return.")
            return True
        if rospy.is_shutdown():
            return False

        rospy.logerr(
            "Timed out returning to the manual grasp origin: target=(%.3f, %.3f, %.3f, %.3f) timeout=%.3fs",
            x,
            y,
            z,
            yaw,
            self.grasp_return_timeout_s,
        )
        rospy.signal_shutdown("Timed out returning to the manual grasp origin")
        return False

    async def execute_action_horizon(self, base_state: np.ndarray, horizon: np.ndarray) -> bool:
        indices = self.select_horizon_indices(int(horizon.shape[0]))
        if not indices:
            rospy.logwarn("No action horizon point selected.")
            return False

        rospy.logdebug("Executing StarVLA horizon: raw_len=%d selected_indices=%s", horizon.shape[0], indices)
        for seq_idx, horizon_idx in enumerate(indices, start=1):
            x, y, z, yaw = self.ego_action_to_world_goal(base_state, horizon[horizon_idx])
            waypoint_start_hook = getattr(self, "on_action_waypoint_started", None)
            if waypoint_start_hook is not None:
                waypoint_start_hook()
            self.publish_goal(x, y, z, yaw)
            rospy.logdebug(
                "Published StarVLA waypoint %d/%d: horizon_idx=%d pos=(%.3f, %.3f, %.3f) yaw=%.3f",
                seq_idx,
                len(indices),
                horizon_idx,
                x,
                y,
                z,
                yaw,
            )
            reached = await self.wait_until_goal_reached(x, y, z, yaw)
            if not reached:
                return False
            waypoint_hook = getattr(self, "on_action_waypoint_executed", None)
            if waypoint_hook is not None and not await waypoint_hook():
                return False
        return True

    async def handle_response(
        self,
        response: dict[str, Any],
        base_state: np.ndarray,
        request_image: np.ndarray,
        request_id: int,
    ) -> bool:
        if response.get("error"):
            rospy.logwarn("StarVLA server error: %s", response.get("error"))
            return False

        route = response.get("route") or {}
        route_type = str(route.get("route", "unknown"))
        if route_type != "action":
            bbox = response.get("bbox")
            rospy.loginfo("StarVLA route=%s; no navigation goal published. bbox=%s", route_type, bbox)
            if route_type == "bbox":
                visual_target = self.estimate_visual_target_from_bbox(request_id, bbox)
                self.save_bbox_overlay(request_id, request_image, bbox)
                if getattr(self, "delete_on_bbox", True):
                    if getattr(self, "delete_action", "hide") == "pickup":
                        if visual_target is None and getattr(self, "grasp_require_visual_target", False):
                            rospy.logerr(
                                "Cannot run bbox-route pickup: STARVLA_GRASP_REQUIRE_VISUAL_TARGET=1 "
                                "but bbox+depth target estimation failed."
                            )
                        elif visual_target is None:
                            rospy.logwarn(
                                "Running bbox-route pickup without bbox+depth target; falling back to simulator object truth."
                            )
                            await self.grasp_target_object("bbox_route")
                        else:
                            await self.grasp_target_object("bbox_route", visual_target=visual_target)
                    else:
                        await self.delete_target_object("bbox_route")
            return False

        action_payload = response.get("action") or {}
        if action_payload.get("normalized", True) and not self.allow_normalized_action:
            rospy.logwarn("Server returned normalized action; skip publish. Start server with --unnormalize_actions.")
            return False

        horizon = np.asarray(action_payload.get("horizon"), dtype=np.float32)
        if horizon.ndim != 2 or horizon.shape[0] == 0:
            rospy.logwarn("Invalid action horizon shape: %s", horizon.shape)
            return False

        if self.is_big_turn_horizon(horizon):
            self.append_keyframe(request_image)

        rospy.loginfo(
            "Received StarVLA action horizon: route_conf=%.3f subtask=%r shape=%s big_turn_keyframe=%s",
            float(route.get("route_confidence", 0.0) or 0.0),
            route.get("subtask_text"),
            horizon.shape,
            self.is_big_turn_horizon(horizon),
        )
        return await self.execute_action_horizon(base_state, horizon)

    async def wait_for_user_before_next_request(self) -> None:
        if not self.wait_user_between_horizons or rospy.is_shutdown():
            return
        loop = asyncio.get_running_loop()
        user_text = await loop.run_in_executor(
            None,
            input,
            "StarVLA horizon finished. Enter=next, 1=hide target, 2=show target, 3=grasp target: ",
        )
        command = str(user_text).strip()
        if not command:
            return
        if not self.delete_on_user_input:
            rospy.loginfo("Ignored user object command '%s' because STARVLA_DELETE_ON_USER_INPUT=0.", command)
            return
        if command == "1":
            await self.set_target_object_visibility(False, "user_input_hide")
            return
        if command == "2":
            await self.set_target_object_visibility(True, "user_input_show")
            return
        if command == "3":
            state = self.latest_state_snapshot()
            if state is None:
                rospy.logerr("Cannot grasp target from menu command 3: no fresh odom is available.")
                return
            try:
                state_array = np.asarray(state, dtype=np.float64)
            except (TypeError, ValueError):
                rospy.logerr("Cannot grasp target from menu command 3: fresh odom state is unreadable.")
                return
            if state_array.ndim != 1:
                rospy.logerr(
                    "Cannot grasp target from menu command 3: odom state must be one-dimensional, got %dD.",
                    state_array.ndim,
                )
                return
            if state_array.size < 6:
                rospy.logerr(
                    "Cannot grasp target from menu command 3: expected at least 6 odom values, got %d.",
                    state_array.size,
                )
                return

            return_pose = np.asarray(
                [state_array[0], state_array[1], state_array[2], state_array[5]],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(return_pose)):
                rospy.logerr("Cannot grasp target from menu command 3: grasp origin contains non-finite values.")
                return
            rospy.loginfo(
                "Saved StarVLA manual grasp origin: (%.3f, %.3f, %.3f, %.3f)",
                float(return_pose[0]),
                float(return_pose[1]),
                float(return_pose[2]),
                float(return_pose[3]),
            )

            visual_target = None
            if getattr(self, "grasp_use_bbox_depth", False):
                visual_target = self.recent_visual_target_for_grasp()
                if visual_target is None:
                    message = (
                        "Cannot use bbox+depth grasp target: no recent visual target. "
                        "Make sure the model has returned a bbox route and depth is available on "
                        f"{getattr(self, 'depth_topic', '/x500_camera/image/depth/raw')}."
                    )
                    if getattr(self, "grasp_require_visual_target", False):
                        rospy.logerr("%s", message)
                        return
                    rospy.logwarn("%s Falling back to simulator object truth.", message)
                else:
                    rospy.loginfo(
                        "Using bbox+depth target for manual grasp: request_id=%s world=%s body=%s depth=%.3f",
                        visual_target.get("request_id"),
                        visual_target.get("target_position_world"),
                        visual_target.get("target_position_body"),
                        float(visual_target.get("depth_m", math.nan)),
                    )

            if visual_target is None:
                grasped = await self.grasp_target_object("user_input_grasp")
            else:
                grasped = await self.grasp_target_object("user_input_grasp", visual_target=visual_target)
            if not grasped:
                return
            try:
                await self.return_to_grasp_origin(return_pose)
            except Exception as exc:
                rospy.logerr("Failed returning to the manual grasp origin: %s", exc)
                if not rospy.is_shutdown():
                    rospy.signal_shutdown("Failed returning to the manual grasp origin")
            return
        rospy.loginfo("Ignored user input '%s'. Use Enter, 1=hide target, 2=show target, or 3=grasp target.", command)

    async def run_once_connected(self, websocket: Any) -> None:
        raw_metadata = await asyncio.wait_for(websocket.recv(), timeout=self.server_timeout_s)
        self.metadata = msgpack.unpackb(raw_metadata, raw=False)
        rospy.loginfo("StarVLA server metadata: %s", self.metadata)
        router_metadata = self.metadata.get("router", {}) if isinstance(self.metadata, dict) else {}
        self.server_action_route_format = str(router_metadata.get("action_route_format", "unknown"))
        rospy.loginfo("StarVLA server action_route_format=%s", self.server_action_route_format)
        if self.task_prompt and self.server_action_route_format == "route_subtask":
            rospy.logwarn(
                "Connected to a route_subtask server while STARVLA_TASK_PROMPT is set. "
                "The client prompt override must include the subtask output format, or inference will be mismatched."
            )

        while not rospy.is_shutdown():
            snap = self.snapshot()
            if snap is None:
                rospy.logwarn_throttle(2.0, "Waiting for fresh RGB and odom before StarVLA request.")
                await asyncio.sleep(0.2)
                continue

            image, state, history = snap
            request = self.build_request(image, state, history)
            self.capture_visual_context(int(request.get("request_id", 0)), image, state)
            self.save_request_obs(request)
            await websocket.send(msgpack.packb(request, use_bin_type=True))
            raw_response = await asyncio.wait_for(websocket.recv(), timeout=self.server_timeout_s)
            response = msgpack.unpackb(raw_response, raw=False)
            if isinstance(response, dict):
                await self.handle_response(response, state, image, int(request.get("request_id", 0)))
                await self.wait_for_user_before_next_request()
            else:
                rospy.logwarn("Unexpected StarVLA response type: %s", type(response).__name__)

    async def open_websocket(self) -> Any:
        kwargs = {
            "max_size": None,
            "compression": None,
            "ping_interval": None,
            "ping_timeout": None,
        }
        if self.disable_ws_proxy:
            no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
            required = ["127.0.0.1", "localhost"]
            merged = [item.strip() for item in no_proxy.split(",") if item.strip()]
            for item in required:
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

    async def run(self) -> None:
        while not rospy.is_shutdown():
            websocket = None
            try:
                rospy.loginfo("Connecting to StarVLA server: %s", self.server_uri)
                websocket = await self.open_websocket()
                await self.run_once_connected(websocket)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if rospy.is_shutdown():
                    break
                rospy.logwarn(
                    "StarVLA connection/inference failed: %s. "
                    "Check: curl -v http://127.0.0.1:18000/healthz and ssh -vvv -N -L 127.0.0.1:18000:127.0.0.1:8000 USER@SERVER.",
                    exc,
                )
                await asyncio.sleep(self.reconnect_delay_s)
            finally:
                if websocket is not None:
                    try:
                        await websocket.close()
                    except Exception:
                        pass


def main() -> None:
    rospy.init_node("starvla_policy_client")
    client = StarVLAPolicyClient()
    asyncio.run(client.run())


if __name__ == "__main__":
    main()
